//! 外部插件本地仓库与安全生命周期管理（原生动态库 `.dll`/`.dylib`/`.so` 与 WASM 沙箱）。
//!
//! 关键工程不变量：
//! - **按需惰性加载**：`state.json` 中不存在任何已启用外部插件时，零目录遍历、零动态库加载、零 WASM 初始化；
//! - **严格信任校验**：仅加载显式启用且入口产物 SHA-256 与清单及受信任指纹完全一致的插件；
//! - **版本槽位隔离与安全卸载**：每个版本安装在 `packages/<id>/<version>/`，活跃 [`NativePluginTask`] 持有
//!   `Arc<LoadedNativePlugin>`；停用、升级、回滚或卸载仅切换槽位指针，旧会话持有旧版直至自然结束。

#![cfg(not(target_arch = "wasm32"))]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use libloading::Library;
use nncoss_core::sha256::sha256_file;
use nncoss_nn::device::{Array, DeviceKind};
use nncoss_nn::extension::{CustomOp, EXTENSION_API_VERSION, OpSpec};
use nncoss_nn::task::{Options, Output, Task};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::abi::{
    NNCOSS_PLUGIN_ABI_V1, NNCOSS_PLUGIN_ENTRY_SYMBOL_V1, NNCOSS_PLUGIN_OK, NncossPluginBuffer,
    NncossPluginV1, PluginEntryV1Fn,
};
use crate::manifest::{PluginKind, PluginManifest, SemVer, VersionReq};
use crate::registry::{LoadTiming, TimedTask};
use crate::sdk::WireOpSpec;
#[cfg(feature = "wasm-plugins")]
use crate::wasm::LoadedWasmPlugin;

/// 持久化于 `<plugin_root>/state.json` 的安装记录。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstalledPluginRecord {
    pub id: String,
    pub active_version: String,
    #[serde(default)]
    pub previous_versions: Vec<String>,
    pub enabled: bool,
    pub trusted_sha256: String,
    pub installed_unix_secs: u64,
    pub manifest: PluginManifest,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PluginStateFile {
    schema_version: u32,
    plugins: BTreeMap<String, InstalledPluginRecord>,
}

/// 面向 CLI 与 Studio 的插件摘要视图。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginSummary {
    pub id: String,
    pub name: String,
    pub version: String,
    pub kind: PluginKind,
    pub enabled: bool,
    pub loaded: bool,
    pub trusted_sha256: String,
    pub previous_versions: Vec<String>,
    pub tasks: Vec<String>,
    pub ops: Vec<String>,
    pub capabilities: Vec<String>,
    pub dependencies: BTreeMap<String, String>,
    pub description: String,
}

/// 已加载的原生动态库句柄；由活跃会话与缓存共享 `Arc`，直至最后一个会话释放才卸载库。
pub struct LoadedNativePlugin {
    pub id: String,
    pub version: String,
    pub sha256: String,
    // 必须保留 Library 字段存活于整个 vtable 生命周期内，Drop 时自动释放动态库。
    _library: Library,
    vtable: &'static NncossPluginV1,
    op_specs: Vec<OpSpec>,
}

// Safety: C ABI 函数表指针在 `_library` 存活期间固定不变，任务句柄与算子调用均遵守线程安全约定。
unsafe impl Send for LoadedNativePlugin {}
unsafe impl Sync for LoadedNativePlugin {}

impl LoadedNativePlugin {
    pub fn load(
        manifest: &PluginManifest,
        entry_path: &Path,
        expected_sha256: &str,
    ) -> Result<Arc<Self>, String> {
        Self::load_timed(manifest, entry_path, expected_sha256).map(|(lib, _, _)| lib)
    }

    /// 加载原生动态库并返回 `(插件句柄, integrity_ms, dlopen_ms)`；始终执行完整 SHA-256 校验。
    pub fn load_timed(
        manifest: &PluginManifest,
        entry_path: &Path,
        expected_sha256: &str,
    ) -> Result<(Arc<Self>, f64, f64), String> {
        let t_integrity = Instant::now();
        let actual = sha256_file(entry_path)
            .map_err(|e| format!("计算插件 '{}' 产物 SHA-256 失败：{e}", manifest.id))?;
        if !actual.eq_ignore_ascii_case(expected_sha256) {
            return Err(format!(
                "插件 '{}' 入口产物 SHA-256 校验失败（期望 {}，实际 {}），拒绝加载不受信任或被篡改的二进制",
                manifest.id, expected_sha256, actual
            ));
        }
        let integrity_ms = t_integrity.elapsed().as_secs_f64() * 1e3;

        let t_dlopen = Instant::now();
        let library = unsafe { Library::new(entry_path) }.map_err(|e| {
            format!(
                "加载原生插件 '{}' ({}) 失败：{e}",
                manifest.id,
                entry_path.display()
            )
        })?;

        let vtable_ptr = unsafe {
            let entry: libloading::Symbol<'_, PluginEntryV1Fn> =
                library.get(NNCOSS_PLUGIN_ENTRY_SYMBOL_V1).map_err(|e| {
                    format!(
                        "插件 '{}' 缺少入口符号 nncoss_plugin_entry_v1：{e}",
                        manifest.id
                    )
                })?;
            entry()
        };
        if vtable_ptr.is_null() {
            return Err(format!("插件 '{}' 返回空函数表指针", manifest.id));
        }
        let vtable: &'static NncossPluginV1 = unsafe { &*vtable_ptr };
        if vtable.abi_version != NNCOSS_PLUGIN_ABI_V1 {
            return Err(format!(
                "插件 '{}' 动态库 ABI 版本 {} 与宿主 {NNCOSS_PLUGIN_ABI_V1} 不兼容",
                manifest.id, vtable.abi_version
            ));
        }
        if vtable.struct_size != std::mem::size_of::<NncossPluginV1>() {
            return Err(format!(
                "插件 '{}' 函数表大小 {} 与宿主期望 {} 不一致",
                manifest.id,
                vtable.struct_size,
                std::mem::size_of::<NncossPluginV1>()
            ));
        }

        // 读取动态库自报清单并核对 ID/版本一致性
        let mut m_buf = NncossPluginBuffer::EMPTY;
        let rc = unsafe { (vtable.manifest_json)(&mut m_buf) };
        if rc != NNCOSS_PLUGIN_OK {
            return Err(format!(
                "插件 '{}' manifest_json 返回错误码 {rc}",
                manifest.id
            ));
        }
        let m_bytes = unsafe { NncossPluginBuffer::take_and_free(m_buf, vtable.free_buffer) };
        let m_str = std::str::from_utf8(&m_bytes)
            .map_err(|_| format!("插件 '{}' 自报清单不是合法 UTF-8", manifest.id))?;
        let reported = PluginManifest::from_json_str(m_str)?;
        if reported.id != manifest.id || reported.version != manifest.version {
            return Err(format!(
                "插件 '{}' 动态库自报 ({}@{}) 与清单 ({}@{}) 不一致",
                manifest.id, reported.id, reported.version, manifest.id, manifest.version
            ));
        }

        // 若导出自定义算子，读取算子规格
        let mut op_specs = Vec::new();
        if let Some(specs_fn) = vtable.op_specs_json {
            let mut s_buf = NncossPluginBuffer::EMPTY;
            let src = unsafe { specs_fn(&mut s_buf) };
            if src != NNCOSS_PLUGIN_OK {
                return Err(format!(
                    "插件 '{}' op_specs_json 返回错误码 {src}",
                    manifest.id
                ));
            }
            let s_bytes = unsafe { NncossPluginBuffer::take_and_free(s_buf, vtable.free_buffer) };
            if !s_bytes.is_empty() {
                let wire: Vec<WireOpSpec> = serde_json::from_slice(&s_bytes)
                    .map_err(|e| format!("解析插件 '{}' 算子声明失败：{e}", manifest.id))?;
                for w in wire {
                    let devices = w
                        .supported_devices
                        .iter()
                        .filter_map(|d| DeviceKind::parse(d).ok())
                        .collect::<Vec<_>>();
                    op_specs.push(OpSpec {
                        name: w.name,
                        api_version: w.api_version.max(EXTENSION_API_VERSION),
                        min_inputs: w.min_inputs,
                        max_inputs: w.max_inputs,
                        outputs: w.outputs,
                        supported_devices: if devices.is_empty() {
                            vec![DeviceKind::Cpu]
                        } else {
                            devices
                        },
                        description: w.description,
                    });
                }
            }
        }

        let dlopen_ms = t_dlopen.elapsed().as_secs_f64() * 1e3;
        Ok((
            Arc::new(Self {
                id: manifest.id.clone(),
                version: manifest.version.clone(),
                sha256: actual,
                _library: library,
                vtable,
                op_specs,
            }),
            integrity_ms,
            dlopen_ms,
        ))
    }

    pub fn open_task(
        self: &Arc<Self>,
        kind: &str,
        model_path: &Path,
        options: &Options,
    ) -> Result<Box<dyn Task>, String> {
        let create = self
            .vtable
            .create_task
            .ok_or_else(|| format!("插件 '{}' 未实现任务工厂 create_task", self.id))?;
        let info_fn = self
            .vtable
            .task_info
            .ok_or_else(|| format!("插件 '{}' 未实现 task_info", self.id))?;
        let run_fn = self
            .vtable
            .run_task
            .ok_or_else(|| format!("插件 '{}' 未实现 run_task", self.id))?;
        let destroy_fn = self
            .vtable
            .destroy_task
            .ok_or_else(|| format!("插件 '{}' 未实现 destroy_task", self.id))?;

        let opt_json = serde_json::json!({
            "device": match options.device {
                DeviceKind::Cpu => "cpu",
                DeviceKind::Gpu => "gpu",
                DeviceKind::Hybrid => "hybrid",
            },
            "gpu_precision": match options.gpu_precision {
                nncoss_nn::GpuPrecision::Exact => "exact",
                nncoss_nn::GpuPrecision::Approximate => "approximate",
            },
            "gpu_preference": match options.gpu_preference {
                nncoss_nn::GpuPreference::Discrete => "discrete",
                nncoss_nn::GpuPreference::Integrated => "integrated",
            },
        })
        .to_string();
        let path_str = model_path.to_string_lossy();
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err_buf = NncossPluginBuffer::EMPTY;
        let rc = unsafe {
            create(
                kind.as_ptr(),
                kind.len(),
                path_str.as_ptr(),
                path_str.len(),
                opt_json.as_ptr(),
                opt_json.len(),
                &mut handle,
                &mut err_buf,
            )
        };
        if rc != NNCOSS_PLUGIN_OK || handle.is_null() {
            let err_bytes =
                unsafe { NncossPluginBuffer::take_and_free(err_buf, self.vtable.free_buffer) };
            let msg = String::from_utf8_lossy(&err_bytes).to_string();
            return Err(format!(
                "插件 '{}@{}' 创建任务 '{kind}' 失败（rc={rc}）：{msg}",
                self.id, self.version
            ));
        }

        Ok(Box::new(NativePluginTask {
            _lib: Arc::clone(self),
            kind: kind.to_string(),
            handle,
            info: OnceLock::new(),
            info_fn,
            run_fn,
            destroy_fn,
            free_fn: self.vtable.free_buffer,
        }))
    }

    pub fn custom_ops(self: &Arc<Self>) -> Vec<Arc<dyn CustomOp>> {
        let Some(run_op) = self.vtable.run_op else {
            return Vec::new();
        };
        self.op_specs
            .iter()
            .cloned()
            .map(|spec| {
                Arc::new(NativeCustomOp {
                    lib: Arc::clone(self),
                    spec,
                    run_op,
                    free_fn: self.vtable.free_buffer,
                }) as Arc<dyn CustomOp>
            })
            .collect()
    }
}

/// 外部原生插件任务会话：内部持有 `Arc<LoadedNativePlugin>`，确保插件停用／升级／卸载期间旧会话安全存活。
struct NativePluginTask {
    _lib: Arc<LoadedNativePlugin>,
    kind: String,
    handle: *mut c_void,
    // 按需惰性缓存 info，避免加载阶段为未查询 info 的调用支付额外 FFI + JSON 往返。
    info: OnceLock<Value>,
    info_fn: crate::abi::PluginTaskInfoFn,
    run_fn: crate::abi::PluginRunTaskFn,
    destroy_fn: crate::abi::PluginDestroyTaskFn,
    free_fn: crate::abi::PluginFreeBufferFn,
}

unsafe impl Send for NativePluginTask {}
unsafe impl Sync for NativePluginTask {}

impl Drop for NativePluginTask {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy_fn)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl Task for NativePluginTask {
    fn kind(&self) -> &str {
        &self.kind
    }

    fn info(&self) -> Value {
        self.info
            .get_or_init(|| {
                let mut info_buf = NncossPluginBuffer::EMPTY;
                let mut info_err = NncossPluginBuffer::EMPTY;
                let irc = unsafe { (self.info_fn)(self.handle, &mut info_buf, &mut info_err) };
                if irc == NNCOSS_PLUGIN_OK {
                    let bytes =
                        unsafe { NncossPluginBuffer::take_and_free(info_buf, self.free_fn) };
                    serde_json::from_slice(&bytes)
                        .unwrap_or_else(|_| serde_json::json!({"kind": self.kind}))
                } else {
                    let _ = unsafe { NncossPluginBuffer::take_and_free(info_err, self.free_fn) };
                    serde_json::json!({"kind": self.kind})
                }
            })
            .clone()
    }

    fn run_bytes(&self, request_json: &[u8], input: &[u8]) -> Result<(Vec<u8>, Vec<u8>), String> {
        let mut out_json = NncossPluginBuffer::EMPTY;
        let mut out_bytes = NncossPluginBuffer::EMPTY;
        let mut err_buf = NncossPluginBuffer::EMPTY;
        let rc = unsafe {
            (self.run_fn)(
                self.handle,
                if request_json.is_empty() {
                    std::ptr::null()
                } else {
                    request_json.as_ptr()
                },
                request_json.len(),
                if input.is_empty() {
                    std::ptr::null()
                } else {
                    input.as_ptr()
                },
                input.len(),
                &mut out_json,
                &mut out_bytes,
                &mut err_buf,
            )
        };
        if rc != NNCOSS_PLUGIN_OK {
            let _ = unsafe { NncossPluginBuffer::take_and_free(out_json, self.free_fn) };
            let _ = unsafe { NncossPluginBuffer::take_and_free(out_bytes, self.free_fn) };
            let err_bytes = unsafe { NncossPluginBuffer::take_and_free(err_buf, self.free_fn) };
            let msg = String::from_utf8_lossy(&err_bytes);
            return Err(format!(
                "插件任务 '{}' 执行失败（rc={rc}）：{msg}",
                self.kind
            ));
        }
        let j_bytes = unsafe { NncossPluginBuffer::take_and_free(out_json, self.free_fn) };
        let bytes = unsafe { NncossPluginBuffer::take_and_free(out_bytes, self.free_fn) };
        Ok((j_bytes, bytes))
    }

    fn run(&self, request: &Value, input: &[u8]) -> Result<Output, String> {
        let req_bytes = serde_json::to_vec(request).map_err(|e| format!("序列化请求失败：{e}"))?;
        let (j_bytes, bytes) = self.run_bytes(&req_bytes, input)?;
        let json: Value = if j_bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&j_bytes).map_err(|e| format!("插件返回无效 JSON：{e}"))?
        };
        Ok(Output { json, bytes })
    }
}

struct NativeCustomOp {
    lib: Arc<LoadedNativePlugin>,
    spec: OpSpec,
    run_op: crate::abi::PluginRunOpFn,
    free_fn: crate::abi::PluginFreeBufferFn,
}

unsafe impl Send for NativeCustomOp {}
unsafe impl Sync for NativeCustomOp {}

impl CustomOp for NativeCustomOp {
    fn spec(&self) -> &OpSpec {
        &self.spec
    }

    fn run(&self, inputs: &[&Array], attrs_json: &str) -> Result<Vec<Array>, String> {
        let host_inputs: Vec<Vec<f32>> = inputs
            .iter()
            .map(|a| a.to_vec())
            .collect::<Result<Vec<_>, _>>()?;
        let ptrs: Vec<*const f32> = host_inputs.iter().map(|v| v.as_ptr()).collect();
        let lens: Vec<usize> = host_inputs.iter().map(Vec::len).collect();
        let mut out_buf = NncossPluginBuffer::EMPTY;
        let mut err_buf = NncossPluginBuffer::EMPTY;
        let rc = unsafe {
            (self.run_op)(
                self.spec.name.as_ptr(),
                self.spec.name.len(),
                attrs_json.as_ptr(),
                attrs_json.len(),
                ptrs.len(),
                ptrs.as_ptr(),
                lens.as_ptr(),
                &mut out_buf,
                &mut err_buf,
            )
        };
        if rc != NNCOSS_PLUGIN_OK {
            let _ = unsafe { NncossPluginBuffer::take_and_free(out_buf, self.free_fn) };
            let err_bytes = unsafe { NncossPluginBuffer::take_and_free(err_buf, self.free_fn) };
            return Err(format!(
                "原生插件 '{}' 算子 '{}' 失败（rc={rc}）：{}",
                self.lib.id,
                self.spec.name,
                String::from_utf8_lossy(&err_bytes)
            ));
        }
        let raw = unsafe { NncossPluginBuffer::take_and_free(out_buf, self.free_fn) };
        if !raw.len().is_multiple_of(4) {
            return Err(format!(
                "原生插件 '{}' 算子 '{}' 返回非 4 字节对齐的 f32 缓冲区",
                self.lib.id, self.spec.name
            ));
        }
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let device = inputs[0].device();
        Ok(vec![device.array(vals)?])
    }
}

enum LoadedRuntime {
    Native(Arc<LoadedNativePlugin>),
    #[cfg(feature = "wasm-plugins")]
    Wasm(Arc<LoadedWasmPlugin>),
}

/// 本地受信任插件仓库与热插拔宿主。
pub struct PluginStore {
    root: PathBuf,
    loaded: RwLock<BTreeMap<String, LoadedRuntime>>,
}

impl PluginStore {
    pub fn default_root() -> PathBuf {
        if let Ok(dir) = std::env::var("NNCOSS_PLUGIN_DIR")
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir);
        }
        PathBuf::from(".nncoss").join("plugins")
    }

    pub fn open(root: PathBuf) -> Self {
        Self {
            root,
            loaded: RwLock::new(BTreeMap::new()),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn state_path(&self) -> PathBuf {
        self.root.join("state.json")
    }

    fn version_dir(&self, id: &str, version: &str) -> PathBuf {
        self.root.join("packages").join(id).join(version)
    }

    /// 零开销检查：若 `state.json` 不存在，不创建目录、不扫描磁盘，直接返回空状态。
    fn read_state(&self) -> Result<PluginStateFile, String> {
        let p = self.state_path();
        if !p.is_file() {
            return Ok(PluginStateFile {
                schema_version: 1,
                plugins: BTreeMap::new(),
            });
        }
        let text = fs::read_to_string(&p)
            .map_err(|e| format!("读取插件状态文件 {} 失败：{e}", p.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("解析插件状态文件 {} 失败：{e}", p.display()))
    }

    fn write_state(&self, state: &PluginStateFile) -> Result<(), String> {
        fs::create_dir_all(&self.root)
            .map_err(|e| format!("创建插件目录 {} 失败：{e}", self.root.display()))?;
        let text =
            serde_json::to_string_pretty(state).map_err(|e| format!("序列化插件状态失败：{e}"))?;
        let tmp = self.root.join("state.json.tmp");
        fs::write(&tmp, text.as_bytes()).map_err(|e| format!("写入临时插件状态失败：{e}"))?;
        fs::rename(&tmp, self.state_path()).map_err(|e| format!("原子替换插件状态失败：{e}"))
    }

    /// 从本地目录或清单路径安装／升级插件（默认安装后处于停用态，须显式 `enable` 才可加载）。
    pub fn install(
        &self,
        source_path: &Path,
        builtin_kinds: &[&str],
        auto_enable: bool,
    ) -> Result<InstalledPluginRecord, String> {
        let (src_dir, manifest_path) = if source_path.is_dir() {
            (
                source_path.to_path_buf(),
                source_path.join("nncoss-plugin.json"),
            )
        } else {
            let parent = source_path
                .parent()
                .ok_or_else(|| format!("无效插件路径：{}", source_path.display()))?;
            (parent.to_path_buf(), source_path.to_path_buf())
        };
        let raw = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("读取插件清单 {} 失败：{e}", manifest_path.display()))?;
        let mut manifest = PluginManifest::from_json_str(&raw)?;
        if manifest.kind == PluginKind::Static {
            return Err("static 类型插件为编译期内建，不支持外部安装".into());
        }
        let entry_src = src_dir.join(&manifest.entry);
        if !entry_src.is_file() {
            return Err(format!(
                "插件 '{}' 缺少入口产物：{}",
                manifest.id,
                entry_src.display()
            ));
        }

        // 禁止与内置模型种类重名冲突
        for kind in &manifest.provides.tasks {
            if builtin_kinds.contains(&kind.as_str()) {
                return Err(format!(
                    "插件 '{}' 声明的任务种类 '{kind}' 与内置模型冲突，拒绝安装",
                    manifest.id
                ));
            }
        }

        let actual_sha =
            sha256_file(&entry_src).map_err(|e| format!("计算插件产物 SHA-256 失败：{e}"))?;
        if !manifest.sha256.is_empty() && !manifest.sha256.eq_ignore_ascii_case(&actual_sha) {
            return Err(format!(
                "插件 '{}' 产物 SHA-256 与清单不一致（清单 {}，实际 {}）",
                manifest.id, manifest.sha256, actual_sha
            ));
        }
        manifest.sha256 = actual_sha.clone();

        let mut state = self.read_state()?;

        // 检查同版本是否已安装（升级必须是新版本或不同指纹；重复安装同版本显式拒绝，避免静默覆盖）
        let mut previous_versions = Vec::new();
        let was_enabled = if let Some(existing) = state.plugins.get(&manifest.id) {
            if existing.active_version == manifest.version {
                return Err(format!(
                    "插件 '{}@{}' 已安装；如需升级请提升版本号，或先执行 plugin remove {}",
                    manifest.id, manifest.version, manifest.id
                ));
            }
            previous_versions = existing.previous_versions.clone();
            previous_versions.push(existing.active_version.clone());
            existing.enabled
        } else {
            false
        };

        // 复制到独立版本目录，确保 Windows 下旧版 DLL 被活跃会话占用时仍可无中断安装新版。
        let dst_dir = self.version_dir(&manifest.id, &manifest.version);
        fs::create_dir_all(&dst_dir).map_err(|e| format!("创建插件版本目录失败：{e}"))?;
        let dst_entry = dst_dir.join(&manifest.entry);
        if let Some(p) = dst_entry.parent() {
            fs::create_dir_all(p).map_err(|e| format!("创建入口子目录失败：{e}"))?;
        }
        fs::copy(&entry_src, &dst_entry)
            .map_err(|e| format!("复制插件产物到 {} 失败：{e}", dst_entry.display()))?;
        let normalized_manifest = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("序列化规范清单失败：{e}"))?;
        fs::write(
            dst_dir.join("nncoss-plugin.json"),
            normalized_manifest.as_bytes(),
        )
        .map_err(|e| format!("写入插件清单副本失败：{e}"))?;

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let record = InstalledPluginRecord {
            id: manifest.id.clone(),
            active_version: manifest.version.clone(),
            previous_versions,
            enabled: false,
            trusted_sha256: actual_sha,
            installed_unix_secs: now,
            manifest,
        };
        let id = record.id.clone();
        state.plugins.insert(id.clone(), record.clone());
        self.write_state(&state)?;

        // 若此前已加载旧版，移出活跃槽位（旧会话仍持有 Arc 直到释放）
        self.unload_active_slot(&id);

        if auto_enable || was_enabled {
            self.enable(&id, builtin_kinds)?;
            let updated = self.read_state()?;
            return Ok(updated.plugins[&id].clone());
        }
        Ok(record)
    }

    /// 校验依赖与冲突后显式启用插件。
    pub fn enable(&self, id: &str, builtin_kinds: &[&str]) -> Result<(), String> {
        let mut state = self.read_state()?;
        let target = state
            .plugins
            .get(id)
            .cloned()
            .ok_or_else(|| format!("未安装插件 '{id}'"))?;
        target.manifest.validate()?;

        // 1. 检查内置冲突
        for k in &target.manifest.provides.tasks {
            if builtin_kinds.contains(&k.as_str()) {
                return Err(format!("插件 '{id}' 的任务种类 '{k}' 与内置模型冲突"));
            }
        }
        // 2. 检查与其他已启用插件的任务/算子冲突
        for (other_id, other) in &state.plugins {
            if other_id == id || !other.enabled {
                continue;
            }
            for k in &target.manifest.provides.tasks {
                if other.manifest.provides.tasks.contains(k) {
                    return Err(format!(
                        "插件 '{id}' 的任务种类 '{k}' 与已启用插件 '{other_id}' 冲突"
                    ));
                }
            }
            for op in &target.manifest.provides.ops {
                if other.manifest.provides.ops.contains(op) {
                    return Err(format!(
                        "插件 '{id}' 的自定义算子 '{op}' 与已启用插件 '{other_id}' 冲突"
                    ));
                }
            }
        }
        // 3. 检查依赖是否已安装、已启用且满足 SemVer 约束
        for (dep_id, req_str) in &target.manifest.dependencies {
            let dep = state
                .plugins
                .get(dep_id)
                .ok_or_else(|| format!("插件 '{id}' 缺少必需依赖 '{dep_id}' ({req_str})"))?;
            if !dep.enabled {
                return Err(format!(
                    "插件 '{id}' 依赖的插件 '{dep_id}' 尚未启用，请先执行 plugin enable {dep_id}"
                ));
            }
            let req = VersionReq::parse(req_str)?;
            let dep_ver = SemVer::parse(&dep.active_version)?;
            if !req.matches(dep_ver) {
                return Err(format!(
                    "插件 '{id}' 需要依赖 '{dep_id}' {req_str}，当前已安装版本为 {}",
                    dep.active_version
                ));
            }
        }
        // 4. 校验磁盘入口文件 SHA-256 与受信任指纹一致
        let entry = self
            .version_dir(id, &target.active_version)
            .join(&target.manifest.entry);
        let actual =
            sha256_file(&entry).map_err(|e| format!("校验插件 '{id}' 入口文件失败：{e}"))?;
        if !actual.eq_ignore_ascii_case(&target.trusted_sha256) {
            return Err(format!(
                "插件 '{id}' 入口产物指纹不匹配（受信任 {}，实际 {}），禁止启用",
                target.trusted_sha256, actual
            ));
        }

        if let Some(rec) = state.plugins.get_mut(id) {
            rec.enabled = true;
        }
        self.write_state(&state)
    }

    /// 停用插件：从活跃加载槽位移除，旧会话持有旧库直到结束。
    pub fn disable(&self, id: &str, force: bool) -> Result<(), String> {
        let mut state = self.read_state()?;
        if !state.plugins.contains_key(id) {
            return Err(format!("未安装插件 '{id}'"));
        }
        if !force {
            for (other_id, other) in &state.plugins {
                if other_id != id && other.enabled && other.manifest.dependencies.contains_key(id) {
                    return Err(format!(
                        "无法停用插件 '{id}'：已启用插件 '{other_id}' 依赖它（传 --force 可强制停用）"
                    ));
                }
            }
        }
        if let Some(rec) = state.plugins.get_mut(id) {
            rec.enabled = false;
        }
        self.write_state(&state)?;
        self.unload_active_slot(id);
        Ok(())
    }

    /// 回滚到上一个已安装版本。
    pub fn rollback(
        &self,
        id: &str,
        builtin_kinds: &[&str],
    ) -> Result<InstalledPluginRecord, String> {
        let mut state = self.read_state()?;
        let rec = state
            .plugins
            .get_mut(id)
            .ok_or_else(|| format!("未安装插件 '{id}'"))?;
        let prev = rec
            .previous_versions
            .pop()
            .ok_or_else(|| format!("插件 '{id}' 没有可回滚的历史版本"))?;
        let prev_dir = self.version_dir(id, &prev);
        let raw = fs::read_to_string(prev_dir.join("nncoss-plugin.json"))
            .map_err(|e| format!("读取历史版本 {id}@{prev} 清单失败：{e}"))?;
        let manifest = PluginManifest::from_json_str(&raw)?;
        let entry = prev_dir.join(&manifest.entry);
        let sha =
            sha256_file(&entry).map_err(|e| format!("校验历史版本 {id}@{prev} 产物失败：{e}"))?;
        if !sha.eq_ignore_ascii_case(&manifest.sha256) {
            return Err(format!("历史版本 {id}@{prev} 产物已损坏，拒绝回滚"));
        }
        let was_enabled = rec.enabled;
        rec.active_version = prev;
        rec.trusted_sha256 = sha;
        rec.manifest = manifest;
        rec.enabled = false;
        let out = rec.clone();
        self.write_state(&state)?;
        self.unload_active_slot(id);
        if was_enabled {
            self.enable(id, builtin_kinds)?;
            let updated = self.read_state()?;
            return Ok(updated.plugins[id].clone());
        }
        Ok(out)
    }

    /// 安全卸载插件：停用并移出活跃槽位；若活跃旧会话仍占着 Windows DLL 句柄，延迟忽略文件删除错误不崩溃。
    pub fn remove(&self, id: &str, force: bool) -> Result<(), String> {
        self.disable(id, force)?;
        let mut state = self.read_state()?;
        state
            .plugins
            .remove(id)
            .ok_or_else(|| format!("未安装插件 '{id}'"))?;
        self.write_state(&state)?;
        let pkg_dir = self.root.join("packages").join(id);
        if pkg_dir.exists() {
            let _ = fs::remove_dir_all(&pkg_dir);
        }
        Ok(())
    }

    pub fn unload_active_slot(&self, id: &str) {
        let mut guard = self.loaded.write().unwrap_or_else(|e| e.into_inner());
        guard.remove(id);
    }

    pub fn list(&self) -> Result<Vec<PluginSummary>, String> {
        let state = self.read_state()?;
        let loaded = self.loaded.read().unwrap_or_else(|e| e.into_inner());
        Ok(state
            .plugins
            .values()
            .map(|r| PluginSummary {
                id: r.id.clone(),
                name: r.manifest.name.clone(),
                version: r.active_version.clone(),
                kind: r.manifest.kind,
                enabled: r.enabled,
                loaded: loaded.contains_key(&r.id),
                trusted_sha256: r.trusted_sha256.clone(),
                previous_versions: r.previous_versions.clone(),
                tasks: r.manifest.provides.tasks.clone(),
                ops: r.manifest.provides.ops.clone(),
                capabilities: r.manifest.capabilities.clone(),
                dependencies: r.manifest.dependencies.clone(),
                description: r.manifest.description.clone(),
            })
            .collect())
    }

    pub fn info(&self, id: &str) -> Result<PluginSummary, String> {
        self.list()?
            .into_iter()
            .find(|p| p.id == id)
            .ok_or_else(|| format!("未安装插件 '{id}'"))
    }

    /// 列出已启用外部插件提供的所有任务种类名（若无已启用插件则快速返回空）。
    pub fn enabled_task_kinds(&self) -> Vec<String> {
        let Ok(state) = self.read_state() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for rec in state.plugins.values() {
            if rec.enabled {
                out.extend(rec.manifest.provides.tasks.iter().cloned());
            }
        }
        out
    }

    fn ensure_loaded_native(
        &self,
        rec: &InstalledPluginRecord,
    ) -> Result<Arc<LoadedNativePlugin>, String> {
        self.ensure_loaded_native_timed(rec).map(|(lib, _, _)| lib)
    }

    fn ensure_loaded_native_timed(
        &self,
        rec: &InstalledPluginRecord,
    ) -> Result<(Arc<LoadedNativePlugin>, f64, f64), String> {
        {
            let guard = self.loaded.read().unwrap_or_else(|e| e.into_inner());
            if let Some(LoadedRuntime::Native(lib)) = guard.get(&rec.id)
                && lib.version == rec.active_version
                && lib.sha256.eq_ignore_ascii_case(&rec.trusted_sha256)
            {
                return Ok((Arc::clone(lib), 0.0, 0.0));
            }
        }
        let entry = self
            .version_dir(&rec.id, &rec.active_version)
            .join(&rec.manifest.entry);
        let (lib, integrity_ms, dlopen_ms) =
            LoadedNativePlugin::load_timed(&rec.manifest, &entry, &rec.trusted_sha256)?;
        let mut guard = self.loaded.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(rec.id.clone(), LoadedRuntime::Native(Arc::clone(&lib)));
        Ok((lib, integrity_ms, dlopen_ms))
    }

    #[cfg(feature = "wasm-plugins")]
    fn ensure_loaded_wasm(
        &self,
        rec: &InstalledPluginRecord,
    ) -> Result<Arc<LoadedWasmPlugin>, String> {
        {
            let guard = self.loaded.read().unwrap_or_else(|e| e.into_inner());
            if let Some(LoadedRuntime::Wasm(w)) = guard.get(&rec.id)
                && w.version == rec.active_version
            {
                return Ok(Arc::clone(w));
            }
        }
        let entry = self
            .version_dir(&rec.id, &rec.active_version)
            .join(&rec.manifest.entry);
        let actual = sha256_file(&entry)
            .map_err(|e| format!("校验 WASM 插件 '{}' 指纹失败：{e}", rec.id))?;
        if !actual.eq_ignore_ascii_case(&rec.trusted_sha256) {
            return Err(format!(
                "WASM 插件 '{}' 指纹不匹配（期望 {}，实际 {}），拒绝加载",
                rec.id, rec.trusted_sha256, actual
            ));
        }
        let bytes = fs::read(&entry)
            .map_err(|e| format!("读取 WASM 插件 '{}' 失败：{e}", entry.display()))?;
        let wasm = LoadedWasmPlugin::load_bytes(
            &rec.id,
            &rec.active_version,
            &bytes,
            rec.manifest.wasm_limits,
            &rec.manifest.capabilities,
        )?;
        let mut guard = self.loaded.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(rec.id.clone(), LoadedRuntime::Wasm(Arc::clone(&wasm)));
        Ok(wasm)
    }

    /// 校验目标插件及其全部传递依赖均已启用且满足版本约束。
    fn check_deps_ready(
        state: &PluginStateFile,
        id: &str,
        seen: &mut BTreeSet<String>,
    ) -> Result<(), String> {
        if !seen.insert(id.to_string()) {
            return Err(format!("检测到插件依赖环：'{id}'"));
        }
        let rec = state
            .plugins
            .get(id)
            .ok_or_else(|| format!("缺少插件 '{id}'"))?;
        if !rec.enabled {
            return Err(format!("插件 '{id}' 未启用"));
        }
        for (dep_id, req_str) in &rec.manifest.dependencies {
            let dep = state
                .plugins
                .get(dep_id)
                .ok_or_else(|| format!("插件 '{id}' 缺少依赖 '{dep_id}'"))?;
            if !dep.enabled {
                return Err(format!("插件 '{id}' 的依赖 '{dep_id}' 未启用"));
            }
            let req = VersionReq::parse(req_str)?;
            let ver = SemVer::parse(&dep.active_version)?;
            if !req.matches(ver) {
                return Err(format!(
                    "插件 '{id}' 要求依赖 '{dep_id}' {req_str}，实际为 {}",
                    dep.active_version
                ));
            }
            Self::check_deps_ready(state, dep_id, seen)?;
        }
        seen.remove(id);
        Ok(())
    }

    /// 按需打开提供指定 `kind` 的外部插件任务（仅检索已启用插件）。
    pub fn open_task(
        &self,
        kind: &str,
        model_path: &Path,
        options: &Options,
    ) -> Result<Option<Box<dyn Task>>, String> {
        self.open_task_timed(kind, model_path, options)
            .map(|opt| opt.map(|(task, _)| task))
    }

    /// 与 [`Self::open_task`] 语义完全一致，同时返回四阶段加载耗时分解（查找、完整性校验、动态加载、模型打开）。
    pub fn open_task_timed(
        &self,
        kind: &str,
        model_path: &Path,
        options: &Options,
    ) -> Result<Option<TimedTask>, String> {
        let t_discover = Instant::now();
        let state = self.read_state()?;
        let Some(rec) = state
            .plugins
            .values()
            .find(|r| r.enabled && r.manifest.provides.tasks.iter().any(|t| t == kind))
        else {
            return Ok(None);
        };
        let mut seen = BTreeSet::new();
        Self::check_deps_ready(&state, &rec.id, &mut seen)?;
        let discover_ms = t_discover.elapsed().as_secs_f64() * 1e3;
        match rec.manifest.kind {
            PluginKind::Native => {
                let (lib, integrity_ms, dlopen_ms) = self.ensure_loaded_native_timed(rec)?;
                let t_open = Instant::now();
                let task = lib.open_task(kind, model_path, options)?;
                let model_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
                Ok(Some((
                    task,
                    LoadTiming {
                        discover_ms,
                        integrity_ms,
                        dlopen_ms,
                        model_open_ms,
                    },
                )))
            }
            PluginKind::Wasm => Err(format!(
                "WASM 插件 '{}' 当前仅支持自定义算子（ops），暂不支持整模型文件任务加载",
                rec.id
            )),
            PluginKind::Static => Ok(None),
        }
    }

    /// 按需加载提供指定自定义算子 `op_name` 的外部插件并返回 [`CustomOp`]。
    pub fn load_op(&self, op_name: &str) -> Result<Option<Arc<dyn CustomOp>>, String> {
        let state = self.read_state()?;
        let Some(rec) = state
            .plugins
            .values()
            .find(|r| r.enabled && r.manifest.provides.ops.iter().any(|o| o == op_name))
        else {
            return Ok(None);
        };
        let mut seen = BTreeSet::new();
        Self::check_deps_ready(&state, &rec.id, &mut seen)?;
        match rec.manifest.kind {
            PluginKind::Native => {
                let lib = self.ensure_loaded_native(rec)?;
                Ok(lib
                    .custom_ops()
                    .into_iter()
                    .find(|op| op.spec().name == op_name))
            }
            PluginKind::Wasm => {
                #[cfg(feature = "wasm-plugins")]
                {
                    let wasm = self.ensure_loaded_wasm(rec)?;
                    Ok(wasm
                        .custom_ops()
                        .into_iter()
                        .find(|op| op.spec().name == op_name))
                }
                #[cfg(not(feature = "wasm-plugins"))]
                {
                    Err("当前构建未启用 wasm-plugins 特性".into())
                }
            }
            PluginKind::Static => Ok(None),
        }
    }

    /// 将所有已启用外部插件声明的算子按需绑定到给定的 [`nncoss_nn::extension::ExtensionRegistry`]。
    pub fn bind_enabled_ops(
        &self,
        registry: &nncoss_nn::extension::ExtensionRegistry,
    ) -> Result<usize, String> {
        let state = self.read_state()?;
        let mut bound = 0usize;
        for rec in state.plugins.values() {
            if !rec.enabled || rec.manifest.provides.ops.is_empty() {
                continue;
            }
            let mut seen = BTreeSet::new();
            Self::check_deps_ready(&state, &rec.id, &mut seen)?;
            let ops = match rec.manifest.kind {
                PluginKind::Native => self.ensure_loaded_native(rec)?.custom_ops(),
                PluginKind::Wasm => {
                    #[cfg(feature = "wasm-plugins")]
                    {
                        self.ensure_loaded_wasm(rec)?.custom_ops()
                    }
                    #[cfg(not(feature = "wasm-plugins"))]
                    {
                        Vec::new()
                    }
                }
                PluginKind::Static => Vec::new(),
            };
            for op in ops {
                registry.register(op)?;
                bound += 1;
            }
        }
        Ok(bound)
    }
}

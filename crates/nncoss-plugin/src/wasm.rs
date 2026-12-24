//! 沙箱化 WASM 插件执行器（基于纯 Rust `wasmi`，受内存上限与燃料上限双重约束）。
//!
//! WASM 算子插件导出约定：
//! - `memory`：线性内存；
//! - `nncoss_wasm_abi_version() -> u32`（必须等于 `NNCOSS_PLUGIN_ABI_V1 = 1`）；
//! - `nncoss_wasm_alloc(len: i32) -> i32`、`nncoss_wasm_free(ptr: i32, len: i32)`；
//! - `nncoss_wasm_op_specs() -> i64`：高 32 位为指针，低 32 位为 UTF-8 JSON（`Vec<WireOpSpec>`）长度；
//! - `nncoss_wasm_run_op(name_ptr, name_len, attrs_ptr, attrs_len, in_ptr, in_f32_len, out_ptr, out_f32_cap) -> i32`：
//!   返回写入的 `f32` 元素个数（`>= 0`），负值表示错误。
//!
//! 宿主导入仅开放受能力门控的 `nncoss_plugin_host.log(ptr, len)`，默认零文件／零网络权限。

#![cfg(all(feature = "wasm-plugins", not(target_arch = "wasm32")))]

use std::sync::Arc;

use nncoss_nn::device::{Array, DeviceKind};
use nncoss_nn::extension::{CustomOp, EXTENSION_API_VERSION, OpSpec};
use wasmi::{Caller, Config, Engine, Linker, Module, Store, StoreLimits, StoreLimitsBuilder};

use crate::abi::NNCOSS_PLUGIN_ABI_V1;
use crate::manifest::WasmLimits;
use crate::sdk::WireOpSpec;

struct HostState {
    limits: StoreLimits,
    allow_log: bool,
}

/// 已校验且预编译的 WASM 插件模块（无状态线程安全共享，每次调用在独立受限 Store 中执行）。
pub struct LoadedWasmPlugin {
    pub plugin_id: String,
    pub version: String,
    engine: Engine,
    module: Module,
    limits: WasmLimits,
    allow_log: bool,
    specs: Vec<OpSpec>,
}

impl LoadedWasmPlugin {
    pub fn load_bytes(
        plugin_id: &str,
        version: &str,
        wasm_bytes: &[u8],
        limits: WasmLimits,
        capabilities: &[String],
    ) -> Result<Arc<Self>, String> {
        let mut cfg = Config::default();
        cfg.consume_fuel(true);
        let engine = Engine::new(&cfg);
        let module = Module::new(&engine, wasm_bytes)
            .map_err(|e| format!("WASM 插件 '{plugin_id}' 模块解析失败：{e}"))?;
        let allow_log = capabilities.iter().any(|c| c == "log");

        let mut tmp = Self {
            plugin_id: plugin_id.to_string(),
            version: version.to_string(),
            engine,
            module,
            limits,
            allow_log,
            specs: Vec::new(),
        };
        let specs = tmp.probe_and_read_specs()?;
        tmp.specs = specs;
        Ok(Arc::new(tmp))
    }

    fn new_store(&self) -> Result<(Store<HostState>, wasmi::Instance), String> {
        let store_limits = StoreLimitsBuilder::new()
            .memory_size(self.limits.max_memory_bytes)
            .instances(1)
            .tables(4)
            .build();
        let mut store = Store::new(
            &self.engine,
            HostState {
                limits: store_limits,
                allow_log: self.allow_log,
            },
        );
        store.limiter(|s| &mut s.limits);
        store
            .set_fuel(self.limits.max_fuel)
            .map_err(|e| format!("设置 WASM 燃料上限失败：{e}"))?;

        let mut linker = Linker::<HostState>::new(&self.engine);
        linker
            .func_wrap(
                "nncoss_plugin_host",
                "log",
                |caller: Caller<'_, HostState>, ptr: i32, len: i32| {
                    if !caller.data().allow_log || ptr < 0 || len <= 0 || len > 4096 {
                        return;
                    }
                    if let Some(wasmi::Extern::Memory(mem)) = caller.get_export("memory") {
                        let mut buf = vec![0u8; len as usize];
                        if mem.read(&caller, ptr as usize, &mut buf).is_ok()
                            && let Ok(text) = std::str::from_utf8(&buf)
                        {
                            eprintln!("[wasm-plugin] {text}");
                        }
                    }
                },
            )
            .map_err(|e| format!("注册 WASM 宿主导入失败：{e}"))?;

        let instance = linker
            .instantiate(&mut store, &self.module)
            .map_err(|e| format!("实例化 WASM 插件 '{}' 失败：{e}", self.plugin_id))?
            .start(&mut store)
            .map_err(|e| format!("启动 WASM 插件 '{}' 失败：{e}", self.plugin_id))?;
        Ok((store, instance))
    }

    fn probe_and_read_specs(&self) -> Result<Vec<OpSpec>, String> {
        let (mut store, instance) = self.new_store()?;
        let abi_fn = instance
            .get_typed_func::<(), u32>(&store, "nncoss_wasm_abi_version")
            .map_err(|e| {
                format!(
                    "WASM 插件 '{}' 缺少 nncoss_wasm_abi_version：{e}",
                    self.plugin_id
                )
            })?;
        let abi = abi_fn
            .call(&mut store, ())
            .map_err(|e| format!("调用 nncoss_wasm_abi_version 失败：{e}"))?;
        if abi != NNCOSS_PLUGIN_ABI_V1 {
            return Err(format!(
                "WASM 插件 '{}' ABI 版本 {abi} 不兼容（期望 {NNCOSS_PLUGIN_ABI_V1}）",
                self.plugin_id
            ));
        }

        let Some(spec_fn) = instance
            .get_typed_func::<(), i64>(&store, "nncoss_wasm_op_specs")
            .ok()
        else {
            return Ok(Vec::new());
        };
        let packed = spec_fn
            .call(&mut store, ())
            .map_err(|e| format!("调用 nncoss_wasm_op_specs 失败：{e}"))?
            as u64;
        let ptr = (packed >> 32) as usize;
        let len = (packed & 0xffff_ffff) as usize;
        if len == 0 {
            return Ok(Vec::new());
        }
        let mem = instance
            .get_memory(&store, "memory")
            .ok_or_else(|| format!("WASM 插件 '{}' 缺少导出 memory", self.plugin_id))?;
        let mut buf = vec![0u8; len];
        mem.read(&store, ptr, &mut buf)
            .map_err(|e| format!("读取 WASM 算子声明内存越界：{e}"))?;
        let raw_specs: Vec<WireOpSpec> = serde_json::from_slice(&buf)
            .map_err(|e| format!("解析 WASM 算子声明 JSON 失败：{e}"))?;
        Ok(raw_specs
            .into_iter()
            .map(|w| OpSpec {
                name: w.name,
                api_version: w.api_version.max(EXTENSION_API_VERSION),
                min_inputs: w.min_inputs,
                max_inputs: w.max_inputs,
                outputs: w.outputs,
                supported_devices: vec![DeviceKind::Cpu],
                description: w.description,
            })
            .collect())
    }

    pub fn op_specs(&self) -> &[OpSpec] {
        &self.specs
    }

    pub fn custom_ops(self: &Arc<Self>) -> Vec<Arc<dyn CustomOp>> {
        self.specs
            .iter()
            .cloned()
            .map(|spec| {
                Arc::new(WasmCustomOp {
                    plugin: Arc::clone(self),
                    spec,
                }) as Arc<dyn CustomOp>
            })
            .collect()
    }

    fn invoke_op(
        &self,
        op_name: &str,
        input: &[f32],
        attrs_json: &str,
    ) -> Result<Vec<f32>, String> {
        let (mut store, instance) = self.new_store()?;
        let mem = instance
            .get_memory(&store, "memory")
            .ok_or_else(|| format!("WASM 插件 '{}' 缺少导出 memory", self.plugin_id))?;
        let alloc = instance
            .get_typed_func::<i32, i32>(&store, "nncoss_wasm_alloc")
            .map_err(|e| format!("WASM 插件 '{}' 缺少 nncoss_wasm_alloc：{e}", self.plugin_id))?;
        let free = instance
            .get_typed_func::<(i32, i32), ()>(&store, "nncoss_wasm_free")
            .ok();
        let run_op = instance
            .get_typed_func::<(i32, i32, i32, i32, i32, i32, i32, i32), i32>(
                &store,
                "nncoss_wasm_run_op",
            )
            .map_err(|e| {
                format!(
                    "WASM 插件 '{}' 缺少 nncoss_wasm_run_op：{e}",
                    self.plugin_id
                )
            })?;

        let name_bytes = op_name.as_bytes();
        let attrs_bytes = attrs_json.as_bytes();
        let in_bytes_len = std::mem::size_of_val(input);
        let out_cap = input.len().max(1);
        let out_bytes_len = out_cap * std::mem::size_of::<f32>();

        let name_ptr = alloc
            .call(&mut store, name_bytes.len() as i32)
            .map_err(|e| format!("WASM 分配 name 内存失败：{e}"))?;
        let attrs_ptr = alloc
            .call(&mut store, attrs_bytes.len().max(1) as i32)
            .map_err(|e| format!("WASM 分配 attrs 内存失败：{e}"))?;
        let in_ptr = alloc
            .call(&mut store, in_bytes_len.max(4) as i32)
            .map_err(|e| format!("WASM 分配输入张量内存失败：{e}"))?;
        let out_ptr = alloc
            .call(&mut store, out_bytes_len.max(4) as i32)
            .map_err(|e| format!("WASM 分配输出张量内存失败：{e}"))?;

        mem.write(&mut store, name_ptr as usize, name_bytes)
            .map_err(|e| format!("写入 WASM name 失败：{e}"))?;
        if !attrs_bytes.is_empty() {
            mem.write(&mut store, attrs_ptr as usize, attrs_bytes)
                .map_err(|e| format!("写入 WASM attrs 失败：{e}"))?;
        }
        let mut in_raw = Vec::with_capacity(in_bytes_len);
        for &v in input {
            in_raw.extend_from_slice(&v.to_le_bytes());
        }
        if !in_raw.is_empty() {
            mem.write(&mut store, in_ptr as usize, &in_raw)
                .map_err(|e| format!("写入 WASM 输入张量失败：{e}"))?;
        }

        let written = run_op
            .call(
                &mut store,
                (
                    name_ptr,
                    name_bytes.len() as i32,
                    attrs_ptr,
                    attrs_bytes.len() as i32,
                    in_ptr,
                    input.len() as i32,
                    out_ptr,
                    out_cap as i32,
                ),
            )
            .map_err(|e| format!("WASM 算子 '{op_name}' 执行中止（可能超燃料或内存上限）：{e}"))?;
        if written < 0 || (written as usize) > out_cap {
            return Err(format!(
                "WASM 算子 '{op_name}' 返回错误码或越界长度：{written}"
            ));
        }

        let mut out_raw = vec![0u8; (written as usize) * 4];
        if !out_raw.is_empty() {
            mem.read(&store, out_ptr as usize, &mut out_raw)
                .map_err(|e| format!("读回 WASM 输出张量失败：{e}"))?;
        }
        if let Some(free_fn) = free {
            let _ = free_fn.call(&mut store, (name_ptr, name_bytes.len() as i32));
            let _ = free_fn.call(&mut store, (attrs_ptr, attrs_bytes.len().max(1) as i32));
            let _ = free_fn.call(&mut store, (in_ptr, in_bytes_len.max(4) as i32));
            let _ = free_fn.call(&mut store, (out_ptr, out_bytes_len.max(4) as i32));
        }
        let mut out = Vec::with_capacity(written as usize);
        for chunk in out_raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
}

struct WasmCustomOp {
    plugin: Arc<LoadedWasmPlugin>,
    spec: OpSpec,
}

impl CustomOp for WasmCustomOp {
    fn spec(&self) -> &OpSpec {
        &self.spec
    }

    fn run(&self, inputs: &[&Array], attrs_json: &str) -> Result<Vec<Array>, String> {
        let host_in = inputs
            .first()
            .ok_or_else(|| format!("WASM 算子 '{}' 缺少输入张量", self.spec.name))?
            .to_vec()?;
        let out = self
            .plugin
            .invoke_op(&self.spec.name, &host_in, attrs_json)?;
        Ok(vec![inputs[0].device().array(out)?])
    }
}

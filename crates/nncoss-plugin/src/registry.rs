//! 统一插件与任务注册表：静态内置零开销快路径 + 外部动态库／WASM 按需绑定。

use std::sync::{Arc, OnceLock, RwLock};

use nncoss_nn::Source;
use nncoss_nn::extension::{CustomOp, ExtensionRegistry};
use nncoss_nn::task::{Options, Task};

#[cfg(not(target_arch = "wasm32"))]
use crate::host::PluginStore;

/// 内置静态模型加载函数签名（与 `nncoss_runtime::Loader` 完全一致）。
pub type StaticTaskLoader = fn(&Source, &Options) -> Result<Box<dyn Task>, String>;

/// 静态任务提供者描述。
#[derive(Clone, Copy)]
pub struct StaticTaskProvider {
    pub kind: &'static str,
    pub loader: StaticTaskLoader,
}

/// 动态注册的静态闭包加载器别名。
type DynTaskLoader = Arc<dyn Fn(&Source, &Options) -> Result<Box<dyn Task>, String> + Send + Sync>;

/// 进程级或独立实例化的可扩展插件注册表。
///
/// 热路径设计保证：
/// - `open_with_builtins` 先对内置 `builtins` 切片做零锁、零分配直线匹配；命中内置模型时
///   **完全不接触文件系统或外部插件加载器**，确保内置推理路径零退化；
/// - 仅在内置表中未命中（或显式通过外部插件种类请求）时，才按需查询 [`PluginStore`] 并加载受信任插件；
/// - 自定义算子复用 `nncoss_nn::extension::ExtensionRegistry`，在加载／建图期一次性绑定。
pub struct PluginRegistry {
    static_tasks: RwLock<Vec<(String, DynTaskLoader)>>,
    ops: ExtensionRegistry,
    #[cfg(not(target_arch = "wasm32"))]
    store: PluginStore,
}

impl PluginRegistry {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_store(store: PluginStore) -> Self {
        Self {
            static_tasks: RwLock::new(Vec::new()),
            ops: ExtensionRegistry::new(),
            store,
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn new() -> Self {
        Self {
            static_tasks: RwLock::new(Vec::new()),
            ops: ExtensionRegistry::new(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Self {
        Self::with_store(PluginStore::open(PluginStore::default_root()))
    }

    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<PluginRegistry> = OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn store(&self) -> &PluginStore {
        &self.store
    }

    pub fn ops(&self) -> &ExtensionRegistry {
        &self.ops
    }

    /// 注册进程内静态 Rust 任务插件（支持原生与 WASM，拒绝重名冲突）。
    pub fn register_static_task<F>(
        &self,
        kind: impl Into<String>,
        builtin_kinds: &[&str],
        loader: F,
    ) -> Result<(), String>
    where
        F: Fn(&Source, &Options) -> Result<Box<dyn Task>, String> + Send + Sync + 'static,
    {
        let kind = kind.into();
        if kind.trim().is_empty() {
            return Err("任务种类名不能为空".into());
        }
        if builtin_kinds.contains(&kind.as_str()) {
            return Err(format!("静态插件任务种类 '{kind}' 与内置模型冲突"));
        }
        let mut guard = self.static_tasks.write().unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(|(k, _)| k == &kind) {
            return Err(format!("静态插件任务种类 '{kind}' 已注册，拒绝重复注册"));
        }
        guard.push((kind, Arc::new(loader)));
        Ok(())
    }

    /// 注册静态 Rust 自定义算子（直接复用 `nncoss_nn::extension::ExtensionRegistry`）。
    pub fn register_static_op(&self, op: Arc<dyn CustomOp>) -> Result<(), String> {
        self.ops.register(op)
    }

    /// 列出全部可用任务种类（内置 + 进程内静态插件 + 已启用外部插件）。
    pub fn all_kinds(&self, builtins: &[(&str, StaticTaskLoader)]) -> Vec<String> {
        let mut out: Vec<String> = builtins.iter().map(|(k, _)| (*k).to_string()).collect();
        {
            let guard = self.static_tasks.read().unwrap_or_else(|e| e.into_inner());
            for (k, _) in guard.iter() {
                if !out.contains(k) {
                    out.push(k.clone());
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            for k in self.store.enabled_task_kinds() {
                if !out.contains(&k) {
                    out.push(k);
                }
            }
        }
        out
    }

    /// 统一打开模型任务：
    /// 1. 优先直线匹配 `builtins`（零锁、零磁盘 IO、零插件初始化，保证内置路径零退化）；
    /// 2. 未命中时查询进程内静态插件；
    /// 3. 仍未命中时按需查询外部受信任插件仓库并加载。
    #[inline]
    pub fn open_with_builtins(
        &self,
        builtins: &[(&str, StaticTaskLoader)],
        source: &Source,
        kind: &str,
        options: &Options,
    ) -> Result<Box<dyn Task>, String> {
        // 快路径：静态表直线扫描，零锁零堆分配零磁盘访问。
        for &(name, loader) in builtins {
            if name == kind {
                return loader(source, options);
            }
        }

        // 进程内静态注册插件
        let static_loader = {
            let guard = self.static_tasks.read().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .find(|(k, _)| k == kind)
                .map(|(_, f)| Arc::clone(f))
        };
        if let Some(loader) = static_loader {
            return loader(source, options);
        }

        // 外部动态库 / WASM 插件按需加载
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(task) = self.store.open_task(kind, source.path(), options)? {
                return Ok(task);
            }
        }

        Err(format!(
            "不支持种类为 {kind} 的模型（支持：{}）",
            self.all_kinds(builtins).join("、")
        ))
    }

    /// 按需解析并绑定自定义算子（先查已注册内存表，未命中再从已启用外部插件惰性加载）。
    pub fn resolve_op(&self, op_name: &str) -> Result<bool, String> {
        if self.ops.list().iter().any(|s| s.name == op_name) {
            return Ok(true);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(op) = self.store.load_op(op_name)? {
                self.ops.register(op)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl Default for PluginRegistry {
    fn default() -> Self {
        Self::new()
    }
}

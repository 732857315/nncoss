//! nncoss-runtime：统一的模型运行接口与可扩展插件宿主。
//!
//! 每种内置模型在自己的 crate 里实现 [`Task`]（nncoss_nn::task），固定 [`MODELS`] 表保留零锁、零分配、
//! 零磁盘 IO 的直线快路径以保证插件化零性能退化；未命中内置种类时按需经 `nncoss-plugin` 的
//! [`PluginRegistry`](nncoss_plugin::PluginRegistry) 加载进程内静态插件或受信任外部原生动态库插件。
//! 加载后的模型经同一请求接口（JSON + 可选二进制字节，支持流式回调）及 [`abi`] C ABI（`ABI_VERSION = 1`）
//! 在原生与 `wasm32-unknown-unknown` 上统一调用；同时保留可选 feature 裁剪以支持静态精简构建。

pub mod abi;
#[cfg(feature = "llm")]
mod llm_abi;

use std::path::Path;

use serde_json::Value;

use nncoss_nn::Source;
pub use nncoss_nn::task::{Options, Output, Task};

#[cfg(feature = "plugins")]
pub use nncoss_plugin::{LoadTiming, PluginRegistry, StaticTaskLoader};

/// 加载函数：由模型的来源与选项得到 [`Task`]。
pub type Loader = fn(&Source, &Options) -> Result<Box<dyn Task>, String>;

/// 内置编译期注册的模型种类与加载函数（保留为静态表以支撑零开销直线分派与静态精简构建）。
pub const MODELS: &[(&str, Loader)] = &[
    #[cfg(feature = "llm")]
    (nncoss_llm::KIND, nncoss_llm::load_task),
    #[cfg(feature = "asr")]
    (nncoss_asr::KIND, nncoss_asr::load_task),
    #[cfg(feature = "tts")]
    (nncoss_tts::KIND, nncoss_tts::load_task),
    #[cfg(feature = "vision")]
    (nncoss_vision::KIND, nncoss_vision::load_task),
    #[cfg(feature = "diffusion")]
    (nncoss_diffusion::KIND, nncoss_diffusion::load_task),
    #[cfg(feature = "encoder")]
    (nncoss_encoder::KIND, nncoss_encoder::load_task),
];

/// 内置已注册的种类（向后兼容旧签名，零堆分配来源）。
pub fn kinds() -> Vec<&'static str> {
    MODELS.iter().map(|(kind, _)| *kind).collect()
}

/// 全部可用种类（内置 + 进程内静态插件 + 已启用外部插件）。
pub fn all_kinds() -> Vec<String> {
    #[cfg(feature = "plugins")]
    {
        PluginRegistry::global().all_kinds(MODELS)
    }
    #[cfg(not(feature = "plugins"))]
    {
        kinds().into_iter().map(str::to_string).collect()
    }
}

/// 访问全局插件与算子注册表（开启 `plugins` 特性时可用）。
#[cfg(feature = "plugins")]
pub fn registry() -> &'static PluginRegistry {
    PluginRegistry::global()
}

/// 按 `kind` 加载；`kind` 为 None 时用模型包清单中的种类（Hugging Face 目录没有记录种类，
/// 必须给出）。
///
/// 性能保证：命中内置 [`MODELS`] 时走零锁直线快路径，完全不触碰文件系统或外部插件仓库。
pub fn open(
    source: &Source,
    kind: Option<&str>,
    options: &Options,
) -> Result<Box<dyn Task>, String> {
    #[cfg(feature = "plugins")]
    {
        open_with_registry(PluginRegistry::global(), source, kind, options)
    }
    #[cfg(not(feature = "plugins"))]
    {
        let kind = match (kind, source.kind()) {
            (Some(kind), _) => {
                source.expect_kind(kind)?;
                kind
            }
            (None, Some(kind)) => kind,
            (None, None) => {
                return Err(format!(
                    "{} 是 Hugging Face 目录，没有记录模型的种类：请给出种类（{}），或先用 nncoss pack 生成模型包",
                    source.path().display(),
                    kinds().join("、")
                ));
            }
        };
        let (_, load) = MODELS
            .iter()
            .find(|(name, _)| *name == kind)
            .ok_or_else(|| format!("不支持种类为 {kind} 的模型（支持：{}）", kinds().join("、")))?;
        load(source, options)
    }
}

/// 在显式给定的 [`PluginRegistry`] 上打开任务（用于隔离测试与多租户插件仓库）。
#[cfg(feature = "plugins")]
pub fn open_with_registry(
    reg: &PluginRegistry,
    source: &Source,
    kind: Option<&str>,
    options: &Options,
) -> Result<Box<dyn Task>, String> {
    let resolved_kind = match (kind, source.kind()) {
        (Some(explicit), _) => {
            // 显式指定内置种类时维持严格包种类核对；外部插件种类（如 chestnut-quality）可包装通用底层模型包。
            if MODELS.iter().any(|(name, _)| *name == explicit) {
                source.expect_kind(explicit)?;
            }
            explicit
        }
        (None, Some(pkg_kind)) => pkg_kind,
        (None, None) => {
            return Err(format!(
                "{} 是 Hugging Face 目录，没有记录模型的种类：请给出种类（{}），或先用 nncoss pack 生成模型包",
                source.path().display(),
                reg.all_kinds(MODELS).join("、")
            ));
        }
    };
    reg.open_with_builtins(MODELS, source, resolved_kind, options)
}

/// 与 [`open_with_registry`] 语义完全一致，同时返回四阶段加载耗时分解（查找、完整性校验、动态加载、模型打开）。
#[cfg(feature = "plugins")]
pub fn open_with_registry_timed(
    reg: &PluginRegistry,
    source: &Source,
    kind: Option<&str>,
    options: &Options,
) -> Result<(Box<dyn Task>, LoadTiming), String> {
    let resolved_kind = match (kind, source.kind()) {
        (Some(explicit), _) => {
            if MODELS.iter().any(|(name, _)| *name == explicit) {
                source.expect_kind(explicit)?;
            }
            explicit
        }
        (None, Some(pkg_kind)) => pkg_kind,
        (None, None) => {
            return Err(format!(
                "{} 是 Hugging Face 目录，没有记录模型的种类：请给出种类（{}），或先用 nncoss pack 生成模型包",
                source.path().display(),
                reg.all_kinds(MODELS).join("、")
            ));
        }
    };
    reg.open_with_builtins_timed(MODELS, source, resolved_kind, options)
}

/// 按路径在显式给定的 [`PluginRegistry`] 上打开任务并返回四阶段加载耗时；
/// 当显式 `kind` 命中外部插件时，宿主不预先打开 `Source`，消除双重模型头解析开销。
#[cfg(feature = "plugins")]
pub fn open_path_with_registry_timed(
    reg: &PluginRegistry,
    path: &Path,
    kind: Option<&str>,
    options: &Options,
) -> Result<(Box<dyn Task>, LoadTiming), String> {
    reg.open_path_with_builtins_timed(MODELS, path, kind, options)
}

/// 打开路径（模型包或 Hugging Face 目录）并加载。
pub fn open_path(
    path: &Path,
    kind: Option<&str>,
    options: &Options,
) -> Result<Box<dyn Task>, String> {
    #[cfg(feature = "plugins")]
    {
        open_path_with_registry_timed(PluginRegistry::global(), path, kind, options)
            .map(|(task, _)| task)
    }
    #[cfg(not(feature = "plugins"))]
    {
        open(&Source::open(path)?, kind, options)
    }
}

/// 加载选项的 JSON：`{"kind": "asr", "precision": "int8", "device": "gpu"}`，字段都可以省略；kind 之外的字段
/// 交给 [`Options::from_json`]。
pub fn parse_options(value: &Value) -> Result<(Option<String>, Options), String> {
    let mut value = value.clone();
    let kind = match &mut value {
        Value::Object(object) => match object.remove("kind") {
            Some(Value::String(kind)) => Some(kind),
            Some(Value::Null) | None => None,
            Some(_) => return Err("kind 必须是字符串".into()),
        },
        Value::Null => None,
        _ => return Err("加载选项必须是 JSON 对象".into()),
    };
    Ok((kind, Options::from_json(&value)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn registry_and_options() {
        #[cfg(all(
            feature = "llm",
            feature = "asr",
            feature = "tts",
            feature = "vision",
            feature = "diffusion",
            feature = "encoder"
        ))]
        assert_eq!(
            kinds(),
            ["llm", "asr", "tts", "vision", "diffusion", "encoder"]
        );
        let (kind, options) = parse_options(&json!({"kind": "asr", "precision": "f32"})).unwrap();
        assert_eq!(kind.as_deref(), Some("asr"));
        assert_eq!(options.precision, Some(nncoss_nn::WritePrecision::F32));
        let (_, options) = parse_options(&json!({"device": "gpu"})).unwrap();
        assert_eq!(options.device, nncoss_nn::DeviceKind::Gpu);
        assert_eq!(parse_options(&Value::Null).unwrap().0, None);
        assert!(parse_options(&json!({"kind": 1})).is_err());
        assert!(parse_options(&json!([1])).is_err());
    }
}

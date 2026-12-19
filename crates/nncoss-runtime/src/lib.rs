//! nncoss-runtime：统一的模型运行接口。
//!
//! 每种模型在自己的 crate 里实现 [`Task`]（nncoss_nn::task），这里只有一张注册表：模型包
//! 清单中的种类（kind）→ 加载函数。加载后的模型都用同一个请求接口调用（请求是 JSON 加可选的
//! 输入字节，结果是 JSON 加可选的输出字节，支持流式回调），并经 [`abi`] 的 C ABI 开放：编译成
//! 原生动态库与静态库供任意语言调用，编译成 `wasm32-unknown-unknown` 的模块供 WASM 宿主调用
//! （模型包的字节由宿主按位置提供，见 [`abi`]）。新的模型 crate 实现 [`Task`] 并在 [`MODELS`] 中
//! 加一行，就在所有目标上可用。

pub mod abi;
mod llm_abi;

use std::path::Path;

use serde_json::Value;

use nncoss_nn::Source;
pub use nncoss_nn::task::{Options, Output, Task};

/// 加载函数：由模型的来源与选项得到 [`Task`]。
pub type Loader = fn(&Source, &Options) -> Result<Box<dyn Task>, String>;

/// 已注册的模型种类与加载函数。
pub const MODELS: &[(&str, Loader)] = &[
    (nncoss_llm::KIND, nncoss_llm::load_task),
    (nncoss_asr::KIND, nncoss_asr::load_task),
    (nncoss_tts::KIND, nncoss_tts::load_task),
    (nncoss_vision::KIND, nncoss_vision::load_task),
    (nncoss_diffusion::KIND, nncoss_diffusion::load_task),
];

/// 已注册的种类。
pub fn kinds() -> Vec<&'static str> {
    MODELS.iter().map(|(kind, _)| *kind).collect()
}

/// 按 `kind` 加载；`kind` 为 None 时用模型包清单中的种类（Hugging Face 目录没有记录种类，
/// 必须给出）。
pub fn open(
    source: &Source,
    kind: Option<&str>,
    options: &Options,
) -> Result<Box<dyn Task>, String> {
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

/// 打开路径（模型包或 Hugging Face 目录）并加载。
pub fn open_path(
    path: &Path,
    kind: Option<&str>,
    options: &Options,
) -> Result<Box<dyn Task>, String> {
    open(&Source::open(path)?, kind, options)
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
        assert_eq!(kinds(), ["llm", "asr", "tts", "vision", "diffusion"]);
        let (kind, options) = parse_options(&json!({"kind": "asr", "precision": "f32"})).unwrap();
        assert_eq!(kind.as_deref(), Some("asr"));
        assert_eq!(options.precision, Some(nncoss_llm::WritePrecision::F32));
        let (_, options) = parse_options(&json!({"device": "gpu"})).unwrap();
        assert_eq!(options.device, nncoss_nn::DeviceKind::Gpu);
        assert_eq!(parse_options(&Value::Null).unwrap().0, None);
        assert!(parse_options(&json!({"kind": 1})).is_err());
        assert!(parse_options(&json!([1])).is_err());
    }
}

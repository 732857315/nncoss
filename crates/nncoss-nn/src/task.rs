//! 统一的模型调用接口。每一种模型（对话、语音识别、语音合成……）都实现 [`Task`]：一次请求是
//! JSON 加上可选的输入字节（例如 WAV），结果是 JSON 加上可选的输出字节。nncoss-runtime 按模型包
//! 清单中的种类（kind）选出加载函数，经同一套 C ABI 开放给原生程序与 WASM 宿主，命令行的
//! `nncoss run` 也走这里。新的模型只要实现 [`Task`]、在 nncoss-runtime 的注册表中加一行，
//! 就能在 CPU、WASM 与 GPU 上用同一个接口调用，不需要另写绑定：模型的前向用
//! [`Array`](crate::Array) 与各层的 `run`、解码器用 [`Decoder`](crate::Decoder) 写一次，设备由
//! 加载选项 [`Options::device`] 决定。

use serde_json::{Value, json};

use nncoss_llm::WritePrecision;

use crate::device::DeviceKind;

/// 一次调用的结果。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Output {
    pub json: Value,
    /// 二进制结果（例如 WAV）；没有时为空。
    pub bytes: Vec<u8>,
}

impl Output {
    pub fn json(json: Value) -> Self {
        Self {
            json,
            bytes: Vec::new(),
        }
    }
}

/// 一个加载好的模型。
pub trait Task: Send + Sync {
    /// 模型的种类，与模型包清单中的 kind 相同（llm、asr、tts……）。
    fn kind(&self) -> &str;

    /// 模型的说明：请求的字段、输入与输出的格式、所在的设备等（JSON 对象）。
    fn info(&self) -> Value;

    /// 处理一次请求。
    fn run(&self, request: &Value, input: &[u8]) -> Result<Output, String>;
}

/// 加载选项。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Options {
    /// 由 Hugging Face 目录加载时解码器的精度；None 时模型包按包中的，目录按 INT8。
    pub precision: Option<WritePrecision>,
    /// 在哪个设备上运行（默认 CPU；WASM 上只有 CPU）。
    pub device: DeviceKind,
}

impl Options {
    /// 由 JSON 读选项：`{"precision": "int8" | "f32", "device": "cpu" | "gpu"}`，字段都可以省略。
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let mut options = Self::default();
        if value.is_null() {
            return Ok(options);
        }
        let object = value.as_object().ok_or("加载选项必须是 JSON 对象")?;
        for (key, field) in object {
            match key.as_str() {
                "precision" => {
                    let name = field.as_str().ok_or("precision 必须是字符串")?;
                    options.precision = Some(crate::package::parse_precision(name)?);
                }
                "device" => {
                    let name = field.as_str().ok_or("device 必须是字符串")?;
                    options.device = DeviceKind::parse(name)?;
                }
                other => return Err(format!("未知的加载选项 {other}")),
            }
        }
        Ok(options)
    }
}

/// 请求中的字段。所有模型用同样的读法与报错，字段写错时明确指出。
pub struct Request<'a> {
    value: &'a Value,
}

impl<'a> Request<'a> {
    /// `allowed` 之外的字段报错（防止拼错的字段被悄悄忽略）。
    pub fn new(value: &'a Value, allowed: &[&str]) -> Result<Self, String> {
        match value {
            Value::Null => {}
            Value::Object(map) => {
                if let Some(key) = map.keys().find(|key| !allowed.contains(&key.as_str())) {
                    return Err(format!(
                        "请求中有未知的字段 {key}（可用：{}）",
                        allowed.join("、")
                    ));
                }
            }
            _ => return Err("请求必须是 JSON 对象".into()),
        }
        Ok(Self { value })
    }

    fn field(&self, key: &str) -> Option<&'a Value> {
        self.value.get(key).filter(|value| !value.is_null())
    }

    pub fn string(&self, key: &str) -> Result<Option<&'a str>, String> {
        self.field(key)
            .map(|value| value.as_str().ok_or(format!("{key} 必须是字符串")))
            .transpose()
    }

    pub fn usize(&self, key: &str) -> Result<Option<usize>, String> {
        self.field(key)
            .map(|value| {
                value
                    .as_u64()
                    .map(|value| value as usize)
                    .ok_or(format!("{key} 必须是非负整数"))
            })
            .transpose()
    }

    pub fn u64(&self, key: &str) -> Result<Option<u64>, String> {
        self.field(key)
            .map(|value| value.as_u64().ok_or(format!("{key} 必须是非负整数")))
            .transpose()
    }

    pub fn f32(&self, key: &str) -> Result<Option<f32>, String> {
        self.field(key)
            .map(|value| {
                value
                    .as_f64()
                    .map(|value| value as f32)
                    .ok_or(format!("{key} 必须是数"))
            })
            .transpose()
    }

    pub fn bool(&self, key: &str) -> Result<Option<bool>, String> {
        self.field(key)
            .map(|value| value.as_bool().ok_or(format!("{key} 必须是 true 或 false")))
            .transpose()
    }

    pub fn tokens(&self, key: &str) -> Result<Option<Vec<u32>>, String> {
        self.field(key)
            .map(|value| {
                value
                    .as_array()
                    .and_then(|items| {
                        items
                            .iter()
                            .map(|item| item.as_u64().and_then(|id| u32::try_from(id).ok()))
                            .collect::<Option<Vec<u32>>>()
                    })
                    .ok_or(format!("{key} 必须是 token 编号的数组"))
            })
            .transpose()
    }
}

/// 说明中常用的一项：字段名 → 说明。
pub fn describe_fields(fields: &[(&str, &str)]) -> Value {
    Value::Object(
        fields
            .iter()
            .map(|(name, text)| (name.to_string(), json!(text)))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_fields_are_checked() {
        let value = json!({"text": "你好", "max": 3, "t": 0.5, "on": true, "ids": [1, 2]});
        let request = Request::new(&value, &["text", "max", "t", "on", "ids", "unused"]).unwrap();
        assert_eq!(request.string("text").unwrap(), Some("你好"));
        assert_eq!(request.usize("max").unwrap(), Some(3));
        assert_eq!(request.f32("t").unwrap(), Some(0.5));
        assert_eq!(request.bool("on").unwrap(), Some(true));
        assert_eq!(request.tokens("ids").unwrap(), Some(vec![1, 2]));
        assert_eq!(request.string("unused").unwrap(), None);
        assert!(request.usize("text").is_err());
        assert!(request.tokens("text").is_err());
        assert!(Request::new(&value, &["text"]).is_err());
        assert!(Request::new(&json!([1]), &[]).is_err());
        assert!(Request::new(&Value::Null, &[]).is_ok());
    }

    #[test]
    fn options_parse_precision() {
        assert_eq!(
            Options::from_json(&Value::Null).unwrap(),
            Options::default()
        );
        assert_eq!(
            Options::from_json(&json!({"precision": "f32"}))
                .unwrap()
                .precision,
            Some(WritePrecision::F32)
        );
        assert!(Options::from_json(&json!({"precision": "q2"})).is_err());
        assert_eq!(
            Options::from_json(&json!({"device": "gpu"}))
                .unwrap()
                .device,
            DeviceKind::Gpu
        );
        assert!(Options::from_json(&json!({"device": "tpu"})).is_err());
        assert!(Options::from_json(&json!({"speed": 1})).is_err());
    }
}

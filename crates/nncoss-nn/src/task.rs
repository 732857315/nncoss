//! 统一的模型调用接口。每一种模型（对话、语音识别、语音合成……）都实现 [`Task`]：一次请求是
//! JSON 加上可选的输入字节（例如 WAV），结果是 JSON 加上可选的输出字节。nncoss-runtime 按模型包
//! 清单中的种类（kind）选出加载函数，经同一套 C ABI 开放给原生程序与 WASM 宿主，命令行的
//! `nncoss run` 也走这里。新的模型只要实现 [`Task`]、在 nncoss-runtime 的注册表中加一行，
//! 就能在 CPU、WASM 与 GPU 上用同一个接口调用，不需要另写绑定：模型的前向用
//! [`Array`](crate::Array) 与各层的 `run` 写一次，设备由加载选项 [`Options::device`] 决定。

use serde_json::{Value, json};

use nncoss_core::WritePrecision;

use crate::device::{DeviceKind, DeviceOptions, GpuPrecision, GpuPreference};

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

/// 流式调用中的一段增量输出（如一个文本片段或一句合成的音频）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamChunk {
    pub json: Value,
    pub bytes: Vec<u8>,
}

impl StreamChunk {
    pub fn json(json: Value) -> Self {
        Self {
            json,
            bytes: Vec::new(),
        }
    }
}

/// 一个加载好的模型。
pub trait Task: Send + Sync {
    /// 可选进程内类型化直达钩子：仅限同进程内置或静态注册任务实现，供加载期一次性绑定
    /// 零序列化热路径；外部动态库插件（跨 C ABI）始终返回 `None`，绝不跨库暴露 Rust 类型。
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// 模型的种类，与模型包清单中的 kind 相同（llm、asr、tts……）。
    fn kind(&self) -> &str;

    /// 模型的说明：请求的字段、输入与输出的格式、所在的设备等（JSON 对象）。
    fn info(&self) -> Value;

    /// 处理一次请求。
    fn run(&self, request: &Value, input: &[u8]) -> Result<Output, String>;

    /// 零中间 JSON DOM 批处理入口：直接收发 UTF-8 JSON 字节与二进制输入输出，
    /// 供注册表直达与外部原生插件 C ABI 消除每帧 `serde_json::Value` 树构造与重复编组。
    /// 默认退化至 [`Self::run`]；具体任务与原生插件可覆写以直连强类型反序列化与流式写出。
    fn run_bytes(&self, request_json: &[u8], input: &[u8]) -> Result<(Vec<u8>, Vec<u8>), String> {
        let req: Value = if request_json.iter().all(u8::is_ascii_whitespace) {
            Value::Object(Default::default())
        } else {
            serde_json::from_slice(request_json).map_err(|e| format!("请求 JSON 无效：{e}"))?
        };
        let out = self.run(&req, input)?;
        let json_bytes =
            serde_json::to_vec(&out.json).map_err(|e| format!("序列化结果 JSON 失败：{e}"))?;
        Ok((json_bytes, out.bytes))
    }

    /// 流式处理一次请求：每产生一段增量结果回调 `on_chunk`，回调返回 false 时提前停止。
    /// 未覆写的模型退化为一次性 [`Self::run`]。
    fn run_stream(
        &self,
        request: &Value,
        input: &[u8],
        on_chunk: &mut dyn FnMut(&StreamChunk) -> bool,
    ) -> Result<Output, String> {
        let _ = on_chunk;
        self.run(request, input)
    }
}

/// 加载选项。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Options {
    /// 由 Hugging Face 目录加载时解码器的精度；None 时模型包按包中的，目录按 INT8。
    pub precision: Option<WritePrecision>,
    /// 在哪个设备上运行（默认 CPU；WASM 上只有 CPU）。
    pub device: DeviceKind,
    /// GPU 浮点精度模式：默认与 CPU 逐位相同，可选近似模式以解锁非精确舍入设备。
    pub gpu_precision: GpuPrecision,
    /// GPU 设备偏好：默认优先独立显卡。
    pub gpu_preference: GpuPreference,
    /// 可选伴随多模态投影器（如 GGUF `mmproj*.gguf`）路径。
    pub mmproj: Option<String>,
}

impl Options {
    /// 组合成供 [`Device::open_with`](crate::Device::open_with) 使用的设备选项。
    pub fn device_options(&self) -> DeviceOptions {
        DeviceOptions {
            kind: self.device,
            precision: self.gpu_precision,
            preference: self.gpu_preference,
        }
    }

    /// 由 JSON 读选项：`{"precision": "int8"|"f32", "device": "cpu"|"gpu"|"hybrid", "gpu_precision": "exact"|"approximate",
    /// "gpu_preference": "discrete"|"integrated", "approximate": true|false}`，字段都可以省略。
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
                "gpu_precision" => {
                    let name = field.as_str().ok_or("gpu_precision 必须是字符串")?;
                    options.gpu_precision = GpuPrecision::parse(name)?;
                }
                "gpu_preference" => {
                    let name = field.as_str().ok_or("gpu_preference 必须是字符串")?;
                    options.gpu_preference = GpuPreference::parse(name)?;
                }
                "approximate" => {
                    let enabled = field.as_bool().ok_or("approximate 必须是 true 或 false")?;
                    options.gpu_precision = if enabled {
                        GpuPrecision::Approximate
                    } else {
                        GpuPrecision::Exact
                    };
                }
                "mmproj" => {
                    let path = field.as_str().ok_or("mmproj 必须是字符串")?;
                    options.mmproj = Some(path.to_string());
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
                    .and_then(|v| usize::try_from(v).ok())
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

    pub fn messages(
        &self,
        key: &str,
    ) -> Result<Option<Vec<crate::chat_template::ChatMessage>>, String> {
        self.field(key)
            .map(|value| {
                let items = value
                    .as_array()
                    .ok_or_else(|| format!("{key} 必须是消息对象数组"))?;
                let mut messages = Vec::with_capacity(items.len());
                for item in items {
                    let obj = item
                        .as_object()
                        .ok_or_else(|| format!("{key} 中的每一项必须是 JSON 对象"))?;
                    let role = obj
                        .get("role")
                        .and_then(Value::as_str)
                        .ok_or_else(|| format!("{key} 的消息缺少字符串字段 role"))?;
                    let content = obj
                        .get("content")
                        .and_then(Value::as_str)
                        .ok_or_else(|| format!("{key} 的消息缺少字符串字段 content"))?;
                    messages.push(crate::chat_template::ChatMessage::new(role, content));
                }
                Ok(messages)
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
        let approx = Options::from_json(&json!({
            "device": "gpu",
            "approximate": true,
            "gpu_preference": "integrated"
        }))
        .unwrap();
        assert_eq!(approx.gpu_precision, GpuPrecision::Approximate);
        assert_eq!(approx.gpu_preference, GpuPreference::Integrated);
        assert_eq!(
            Options::from_json(&json!({"gpu_precision": "exact"}))
                .unwrap()
                .gpu_precision,
            GpuPrecision::Exact
        );
        assert!(Options::from_json(&json!({"gpu_precision": "fast"})).is_err());
        assert!(Options::from_json(&json!({"gpu_preference": "any"})).is_err());
        assert!(Options::from_json(&json!({"speed": 1})).is_err());
    }

    #[test]
    fn request_messages_parse_and_validate() {
        let value = json!({
            "messages": [
                {"role": "system", "content": "你是助手"},
                {"role": "user", "content": "你好"}
            ]
        });
        let request = Request::new(&value, &["messages"]).unwrap();
        let messages = request.messages("messages").unwrap().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[1].content, "你好");

        let bad = json!({"messages": [{"role": "user"}]});
        let request = Request::new(&bad, &["messages"]).unwrap();
        assert!(request.messages("messages").is_err());
    }
}

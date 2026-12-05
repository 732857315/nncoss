//! Hugging Face 的 JSON 配置：读文件与按键取值（缺少或类型不对时给出带键名的错误）。

use std::path::Path;

pub use serde_json::Value;

pub fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("读取 {} 失败：{error}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("{} 不是有效的 JSON：{error}", path.display()))
}

pub fn usize_of(value: &Value, key: &str) -> Result<usize, String> {
    value[key]
        .as_u64()
        .map(|value| value as usize)
        .ok_or_else(|| format!("配置缺少整数 {key}"))
}

pub fn u32_of(value: &Value, key: &str) -> Result<u32, String> {
    value[key]
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| format!("配置缺少 id {key}"))
}

pub fn f32_of(value: &Value, key: &str) -> Result<f32, String> {
    value[key]
        .as_f64()
        .map(|value| value as f32)
        .ok_or_else(|| format!("配置缺少数值 {key}"))
}

pub fn usizes_of(value: &Value, key: &str) -> Result<Vec<usize>, String> {
    value[key]
        .as_array()
        .and_then(|values| {
            values
                .iter()
                .map(|value| value.as_u64().map(|value| value as usize))
                .collect()
        })
        .ok_or_else(|| format!("配置缺少整数数组 {key}"))
}

pub fn str_of<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value[key]
        .as_str()
        .ok_or_else(|| format!("配置缺少字符串 {key}"))
}

/// 一个 id 或 id 数组（例如 `eos_token_id` 可以是二者之一）。
pub fn ids_of(value: &Value, key: &str) -> Vec<u32> {
    match &value[key] {
        Value::Array(values) => values
            .iter()
            .filter_map(|value| value.as_u64().and_then(|value| u32::try_from(value).ok()))
            .collect(),
        other => other
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .into_iter()
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_typed_values_with_named_errors() {
        let value: Value =
            serde_json::from_str(r#"{"a": 3, "b": 1e-6, "c": [1, 2], "d": "x", "e": [7, 8]}"#)
                .unwrap();
        assert_eq!(usize_of(&value, "a").unwrap(), 3);
        assert_eq!(f32_of(&value, "b").unwrap(), 1e-6);
        assert_eq!(usizes_of(&value, "c").unwrap(), [1, 2]);
        assert_eq!(str_of(&value, "d").unwrap(), "x");
        assert_eq!(ids_of(&value, "e"), [7, 8]);
        assert_eq!(ids_of(&value, "a"), [3]);
        assert!(ids_of(&value, "missing").is_empty());
        assert!(usize_of(&value, "missing").unwrap_err().contains("missing"));
    }
}

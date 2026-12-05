//! 只读一个 safetensors 文件：解析头部，按名字读出张量（bf16、f16 或 f32，统一还原成 f32），
//! 或只读张量中的若干行。按需定位读取，不把整个文件读进内存。多个文件（分片）见
//! [`crate::weights::Weights`]；nncoss 模型包中的张量也用同样的表读取（见 [`crate::package`]）。

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// 头部 JSON 的长度上限：真实文件只有几十 KB，防止损坏的文件申请过大内存。
const MAX_HEADER: u64 = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }

    /// safetensors 中的名字（F32、F16、BF16）。
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// 数据在文件中的起始位置（已加上头部长度）。
    pub(crate) offset: u64,
    pub bytes: usize,
}

#[derive(Debug)]
pub struct SafeTensors {
    path: PathBuf,
    file: Mutex<File>,
    tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self, String> {
        let fail = |message: String| format!("{}：{message}", path.display());
        let mut file = File::open(path).map_err(|error| fail(error.to_string()))?;
        let total = file
            .metadata()
            .map_err(|error| fail(error.to_string()))?
            .len();
        let mut length = [0; 8];
        file.read_exact(&mut length)
            .map_err(|error| fail(format!("读取头部长度失败：{error}")))?;
        let length = u64::from_le_bytes(length);
        if length > MAX_HEADER || 8 + length > total {
            return Err(fail("头部长度无效".into()));
        }
        let mut header = vec![0; length as usize];
        file.read_exact(&mut header)
            .map_err(|error| fail(format!("读取头部失败：{error}")))?;
        let header: serde_json::Value = serde_json::from_slice(&header)
            .map_err(|error| fail(format!("头部不是 JSON：{error}")))?;
        let entries = header
            .as_object()
            .ok_or_else(|| fail("头部不是 JSON 对象".into()))?;
        let data_start = 8 + length;
        let mut tensors = HashMap::new();
        for (name, entry) in entries {
            if name == "__metadata__" {
                continue;
            }
            // 其他类型的张量（例如整数缓冲区）用不到，跳过。
            let Some(dtype) = entry["dtype"].as_str().and_then(Dtype::from_name) else {
                continue;
            };
            let shape: Vec<usize> = entry["shape"]
                .as_array()
                .ok_or_else(|| fail(format!("{name} 缺少 shape")))?
                .iter()
                .map(|value| value.as_u64().map(|value| value as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| fail(format!("{name} 的 shape 无效")))?;
            let offsets = entry["data_offsets"]
                .as_array()
                .and_then(|offsets| Some((offsets.first()?.as_u64()?, offsets.get(1)?.as_u64()?)))
                .ok_or_else(|| fail(format!("{name} 缺少 data_offsets")))?;
            let elements = shape
                .iter()
                .try_fold(1usize, |product, value| product.checked_mul(*value))
                .ok_or_else(|| fail(format!("{name} 的尺寸溢出")))?;
            let bytes = elements * dtype.size();
            if offsets.1 < offsets.0
                || offsets.1 - offsets.0 != bytes as u64
                || data_start + offsets.1 > total
            {
                return Err(fail(format!("{name} 的数据范围无效")));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    offset: data_start + offsets.0,
                    bytes,
                },
            );
        }
        Ok(Self {
            path: path.to_path_buf(),
            file: Mutex::new(file),
            tensors,
        })
    }

    /// 已知位置的张量表（例如 nncoss 模型包中的一组张量）。
    pub(crate) fn from_table(
        path: &Path,
        tensors: HashMap<String, TensorInfo>,
    ) -> Result<Self, String> {
        let file = File::open(path).map_err(|error| format!("{}：{error}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            file: Mutex::new(file),
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 张量的原始字节（不转换类型）。
    pub fn raw(&self, name: &str) -> Result<Vec<u8>, String> {
        let info = self.info(name)?;
        let mut bytes = vec![0; info.bytes];
        let mut file = self.file.lock().unwrap_or_else(|error| error.into_inner());
        file.seek(SeekFrom::Start(info.offset))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|error| format!("读取张量 {name} 失败：{error}"))?;
        Ok(bytes)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// 全部浮点张量的名字（顺序不定）。
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// 读出整个张量（还原成 f32），形状取自文件。
    pub fn read_tensor(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let info = self.info(name)?;
        let values = self
            .read(info, 0, info.bytes)
            .map_err(|error| format!("读取张量 {name} 失败：{error}"))?;
        Ok((values, info.shape.clone()))
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("{} 中没有张量 {name}", self.path.display()))
    }

    /// 读出整个张量（还原成 f32），并检查形状。
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let info = self.info(name)?;
        if info.shape != shape {
            return Err(format!(
                "张量 {name} 的形状为 {:?}，应为 {shape:?}",
                info.shape
            ));
        }
        self.read(info, 0, info.bytes)
            .map_err(|error| format!("读取张量 {name} 失败：{error}"))
    }

    /// 只读二维张量的第 `row` 行。
    pub fn row(&self, name: &str, row: usize) -> Result<Vec<f32>, String> {
        let info = self.info(name)?;
        let [rows, columns] = info.shape[..] else {
            return Err(format!("张量 {name} 不是二维的"));
        };
        if row >= rows {
            return Err(format!("张量 {name} 没有第 {row} 行"));
        }
        let width = columns * info.dtype.size();
        self.read(info, row * width, width)
            .map_err(|error| format!("读取张量 {name} 失败：{error}"))
    }

    fn read(&self, info: &TensorInfo, start: usize, length: usize) -> std::io::Result<Vec<f32>> {
        let mut bytes = vec![0; length];
        {
            let mut file = self.file.lock().unwrap_or_else(|error| error.into_inner());
            file.seek(SeekFrom::Start(info.offset + start as u64))?;
            file.read_exact(&mut bytes)?;
        }
        let values: Vec<f32> = match info.dtype {
            Dtype::F32 => bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
            Dtype::BF16 => bytes
                .chunks_exact(2)
                .map(|chunk| {
                    f32::from_bits((u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16)
                })
                .collect(),
            Dtype::F16 => bytes
                .chunks_exact(2)
                .map(|chunk| f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])))
                .collect(),
        };
        if values.iter().any(|value| !value.is_finite()) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "包含非有限值",
            ));
        }
        Ok(values)
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x3ff) as u32;
    let value = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            // 非规格化数：值为 mantissa · 2^-24。
            let magnitude = mantissa as f32 * (1.0 / 16_777_216.0);
            return if sign != 0 { -magnitude } else { magnitude };
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(value)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn write(path: &Path, header: &str, data: &[u8]) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn reads_tensors_rows_and_dtypes() {
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-nn-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.safetensors");
        let mut data = Vec::new();
        for value in [1.0f32, -2.0, 3.5, 0.25] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        for value in [1.5f32, -0.5, 2.0, 8.0, 0.0, -1.0] {
            data.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        // f16: 1.0 = 0x3c00, -2.0 = 0xc000
        data.extend_from_slice(&0x3c00u16.to_le_bytes());
        data.extend_from_slice(&0xc000u16.to_le_bytes());
        let header = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"BF16","shape":[3,2],"data_offsets":[16,28]},"c":{"dtype":"F16","shape":[2],"data_offsets":[28,32]}}"#;
        write(&path, header, &data);
        let file = SafeTensors::open(&path).unwrap();
        assert_eq!(file.tensor("a", &[2, 2]).unwrap(), [1.0, -2.0, 3.5, 0.25]);
        assert!(file.tensor("a", &[4]).is_err());
        assert_eq!(file.row("b", 1).unwrap(), [2.0, 8.0]);
        assert!(file.row("b", 3).is_err());
        assert_eq!(file.tensor("c", &[2]).unwrap(), [1.0, -2.0]);
        assert!(file.tensor("missing", &[1]).is_err());
        let bad = dir.join("bad.safetensors");
        write(
            &bad,
            r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            &[0; 8],
        );
        assert!(SafeTensors::open(&bad).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn half_precision_values_round_trip() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x0001), 1.0 / 16_777_216.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
    }
}

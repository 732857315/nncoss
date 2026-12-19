//! 零外部依赖的纯 Rust ONNX（Protobuf Wire Format）只读解析器。
//!
//! 无需 `protoc` / `prost` / C++ 运行时，即可在 CPU 与 WASM 上解析 `.onnx` 的
//! `ModelProto`、`GraphProto`、`TensorProto`（初始权重）与 `NodeProto`（算子图），
//! 提取张量元信息、拓扑节点并将权重解码为 `f32`（支持 `FLOAT`、`FLOAT16`、`BFLOAT16`、
//! `DOUBLE`、`INT8`、`UINT8`、`INT32`、`INT64`，含 `raw_data` 与标量重复字段）。

use std::fs;
use std::path::Path;

use nncoss_core::math::f16_to_f32;

/// ONNX `TensorProto.DataType` 枚举值。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DataType {
    Undefined = 0,
    Float = 1,
    Uint8 = 2,
    Int8 = 3,
    Uint16 = 4,
    Int16 = 5,
    Int32 = 6,
    Int64 = 7,
    Bool = 9,
    Float16 = 10,
    Double = 11,
    BFloat16 = 16,
}

impl DataType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Float,
            2 => Self::Uint8,
            3 => Self::Int8,
            4 => Self::Uint16,
            5 => Self::Int16,
            6 => Self::Int32,
            7 => Self::Int64,
            9 => Self::Bool,
            10 => Self::Float16,
            11 => Self::Double,
            16 => Self::BFloat16,
            _ => Self::Undefined,
        }
    }
}

/// ONNX 算子节点摘要。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OnnxNode {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// ONNX 权重张量（`TensorProto`）。
#[derive(Clone, Debug)]
pub struct OnnxTensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub data_type: DataType,
    pub raw_data: Vec<u8>,
    pub float_data: Vec<f32>,
    pub int32_data: Vec<i32>,
    pub int64_data: Vec<i64>,
}

impl OnnxTensor {
    pub fn element_count(&self) -> usize {
        if self.dims.is_empty() {
            1
        } else {
            self.dims.iter().product()
        }
    }

    /// 将张量数据转换为 `Vec<f32>`。
    pub fn to_f32(&self) -> Result<Vec<f32>, String> {
        if !self.raw_data.is_empty() {
            return decode_raw_f32(&self.raw_data, self.data_type, &self.name);
        }
        match self.data_type {
            DataType::Float => Ok(self.float_data.clone()),
            DataType::Int32
            | DataType::Int8
            | DataType::Uint8
            | DataType::Int16
            | DataType::Uint16
            | DataType::Bool => Ok(self.int32_data.iter().map(|&v| v as f32).collect()),
            DataType::Int64 => Ok(self.int64_data.iter().map(|&v| v as f32).collect()),
            DataType::Float16 => Ok(self
                .int32_data
                .iter()
                .map(|&v| f16_to_f32(v as u16))
                .collect()),
            DataType::BFloat16 => Ok(self
                .int32_data
                .iter()
                .map(|&v| f32::from_bits((v as u32) << 16))
                .collect()),
            other => Err(format!("ONNX 张量 {} 不支持的类型 {other:?}", self.name)),
        }
    }
}

fn decode_raw_f32(raw: &[u8], ty: DataType, name: &str) -> Result<Vec<f32>, String> {
    let exact = |width: usize| -> Result<(), String> {
        if !raw.len().is_multiple_of(width) {
            Err(format!(
                "ONNX 张量 {name} 的 raw_data 长度 {} 不是 {width} 的倍数",
                raw.len()
            ))
        } else {
            Ok(())
        }
    };
    match ty {
        DataType::Float => {
            exact(4)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        DataType::Float16 => {
            exact(2)?;
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        DataType::BFloat16 => {
            exact(2)?;
            Ok(raw
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect())
        }
        DataType::Double => {
            exact(8)?;
            Ok(raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect())
        }
        DataType::Int8 => Ok(raw.iter().map(|&b| (b as i8) as f32).collect()),
        DataType::Uint8 | DataType::Bool => Ok(raw.iter().map(|&b| f32::from(b)).collect()),
        DataType::Int32 => {
            exact(4)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect())
        }
        DataType::Int64 => {
            exact(8)?;
            Ok(raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect())
        }
        other => Err(format!("ONNX 张量 {name} 不支持的 raw_data 类型 {other:?}")),
    }
}

/// 解析后的 ONNX 模型图摘要。
#[derive(Clone, Debug, Default)]
pub struct OnnxModel {
    pub ir_version: i64,
    pub producer_name: String,
    pub graph_name: String,
    pub opset_versions: Vec<(String, i64)>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub nodes: Vec<OnnxNode>,
    pub initializers: Vec<OnnxTensor>,
}

impl OnnxModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("读取 ONNX 文件 {} 失败：{e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let mut model = Self::default();
        while !r.eof() {
            let (field, wire) = r.tag()?;
            match (field, wire) {
                (1, 0) => model.ir_version = r.varint()? as i64,
                (2, 2) => model.producer_name = r.string()?,
                (7, 2) => {
                    let sub = r.bytes()?;
                    parse_graph(sub, &mut model)?;
                }
                (8, 2) => {
                    let sub = r.bytes()?;
                    model.opset_versions.push(parse_opset(sub)?);
                }
                _ => r.skip(wire)?,
            }
        }
        Ok(model)
    }

    pub fn initializer(&self, name: &str) -> Option<&OnnxTensor> {
        self.initializers.iter().find(|t| t.name == name)
    }
}

fn parse_opset(bytes: &[u8]) -> Result<(String, i64), String> {
    let mut r = Reader::new(bytes);
    let mut domain = String::new();
    let mut version = 0i64;
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => domain = r.string()?,
            (2, 0) => version = r.varint()? as i64,
            _ => r.skip(wire)?,
        }
    }
    Ok((domain, version))
}

fn parse_value_info_name(bytes: &[u8]) -> Result<String, String> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => name = r.string()?,
            _ => r.skip(wire)?,
        }
    }
    Ok(name)
}

fn parse_graph(bytes: &[u8], model: &mut OnnxModel) -> Result<(), String> {
    let mut r = Reader::new(bytes);
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => model.nodes.push(parse_node(r.bytes()?)?),
            (2, 2) => model.graph_name = r.string()?,
            (5, 2) => model.initializers.push(parse_tensor(r.bytes()?)?),
            (11, 2) => model.inputs.push(parse_value_info_name(r.bytes()?)?),
            (12, 2) => model.outputs.push(parse_value_info_name(r.bytes()?)?),
            _ => r.skip(wire)?,
        }
    }
    Ok(())
}

fn parse_node(bytes: &[u8]) -> Result<OnnxNode, String> {
    let mut r = Reader::new(bytes);
    let mut node = OnnxNode::default();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => node.inputs.push(r.string()?),
            (2, 2) => node.outputs.push(r.string()?),
            (3, 2) => node.name = r.string()?,
            (4, 2) => node.op_type = r.string()?,
            _ => r.skip(wire)?,
        }
    }
    Ok(node)
}

fn parse_tensor(bytes: &[u8]) -> Result<OnnxTensor, String> {
    let mut r = Reader::new(bytes);
    let mut t = OnnxTensor {
        name: String::new(),
        dims: Vec::new(),
        data_type: DataType::Undefined,
        raw_data: Vec::new(),
        float_data: Vec::new(),
        int32_data: Vec::new(),
        int64_data: Vec::new(),
    };
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 0) => t
                .dims
                .push(usize::try_from(r.varint()? as i64).map_err(|_| "ONNX 维度为负")?),
            (1, 2) => {
                let mut pr = Reader::new(r.bytes()?);
                while !pr.eof() {
                    t.dims
                        .push(usize::try_from(pr.varint()? as i64).map_err(|_| "ONNX 维度为负")?);
                }
            }
            (2, 0) => t.data_type = DataType::from_u32(r.varint()? as u32),
            (4, 5) => t.float_data.push(f32::from_le_bytes(r.fixed4()?)),
            (4, 2) => {
                let sub = r.bytes()?;
                if !sub.len().is_multiple_of(4) {
                    return Err("ONNX packed float_data 长度无效".into());
                }
                t.float_data.extend(
                    sub.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            }
            (5, 0) => t.int32_data.push(r.varint()? as i32),
            (5, 2) => {
                let mut pr = Reader::new(r.bytes()?);
                while !pr.eof() {
                    t.int32_data.push(pr.varint()? as i32);
                }
            }
            (7, 0) => t.int64_data.push(r.varint()? as i64),
            (7, 2) => {
                let mut pr = Reader::new(r.bytes()?);
                while !pr.eof() {
                    t.int64_data.push(pr.varint()? as i64);
                }
            }
            (8, 2) => t.name = r.string()?,
            (9, 2) => t.raw_data = r.bytes()?.to_vec(),
            _ => r.skip(wire)?,
        }
    }
    Ok(t)
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn varint(&mut self) -> Result<u64, String> {
        let mut out = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = *self.data.get(self.pos).ok_or("ONNX protobuf varint 截断")?;
            self.pos += 1;
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
        }
        Err("ONNX protobuf varint 超过 10 字节".into())
    }

    fn tag(&mut self) -> Result<(u32, u8), String> {
        let v = self.varint()?;
        let wire = (v & 7) as u8;
        let field = (v >> 3) as u32;
        if field == 0 {
            return Err("ONNX protobuf 字段号为 0".into());
        }
        Ok((field, wire))
    }

    fn fixed4(&mut self) -> Result<[u8; 4], String> {
        let slice = self
            .data
            .get(self.pos..self.pos + 4)
            .ok_or("ONNX protobuf fixed32 截断")?;
        self.pos += 4;
        Ok([slice[0], slice[1], slice[2], slice[3]])
    }

    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let len = usize::try_from(self.varint()?).map_err(|_| "ONNX 字段长度溢出")?;
        let end = self.pos.checked_add(len).ok_or("ONNX 字段偏移溢出")?;
        let slice = self.data.get(self.pos..end).ok_or("ONNX 字段字节截断")?;
        self.pos = end;
        Ok(slice)
    }

    fn string(&mut self) -> Result<String, String> {
        let b = self.bytes()?;
        String::from_utf8(b.to_vec()).map_err(|_| "ONNX UTF-8 字符串无效".into())
    }

    fn skip(&mut self, wire: u8) -> Result<(), String> {
        match wire {
            0 => {
                self.varint()?;
                Ok(())
            }
            1 => {
                if self.pos + 8 > self.data.len() {
                    return Err("ONNX fixed64 截断".into());
                }
                self.pos += 8;
                Ok(())
            }
            2 => {
                self.bytes()?;
                Ok(())
            }
            5 => {
                self.fixed4()?;
                Ok(())
            }
            other => Err(format!("ONNX 不支持的 wire type {other}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            buf.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        buf.push(v as u8);
    }

    fn push_len(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
        push_varint(buf, u64::from(field << 3) | 2);
        push_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    #[test]
    fn parses_minimal_onnx_model() {
        let mut tensor = Vec::new();
        push_varint(&mut tensor, 1 << 3);
        push_varint(&mut tensor, 2);
        push_varint(&mut tensor, 2 << 3);
        push_varint(&mut tensor, DataType::Float as u64);
        push_len(&mut tensor, 8, b"w");
        let raw: Vec<u8> = [1.5f32, -2.25f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        push_len(&mut tensor, 9, &raw);

        let mut node = Vec::new();
        push_len(&mut node, 1, b"x");
        push_len(&mut node, 1, b"w");
        push_len(&mut node, 2, b"y");
        push_len(&mut node, 4, b"MatMul");

        let mut graph = Vec::new();
        push_len(&mut graph, 1, &node);
        push_len(&mut graph, 2, b"tiny");
        push_len(&mut graph, 5, &tensor);

        let mut model = Vec::new();
        push_varint(&mut model, 1 << 3);
        push_varint(&mut model, 9);
        push_len(&mut model, 2, b"nncoss-test");
        push_len(&mut model, 7, &graph);

        let parsed = OnnxModel::from_bytes(&model).unwrap();
        assert_eq!(parsed.ir_version, 9);
        assert_eq!(parsed.producer_name, "nncoss-test");
        assert_eq!(parsed.graph_name, "tiny");
        assert_eq!(parsed.nodes.len(), 1);
        assert_eq!(parsed.nodes[0].op_type, "MatMul");
        let w = parsed.initializer("w").unwrap();
        assert_eq!(w.dims, vec![2]);
        assert_eq!(w.to_f32().unwrap(), vec![1.5, -2.25]);
    }
}

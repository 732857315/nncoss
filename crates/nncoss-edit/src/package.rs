//! 通用 `.nncoss` 模型包张量级检查与改写（适用于 MoE / `quant_tensors` / 视觉 / ASR / TTS 等所有不含或不仅含单一稠密 `.nncossllm` 解码器的模型包）。

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use nncoss_core::math::{f16_to_f32, f32_to_f16};
use nncoss_core::q8::blocks as q8_blocks;
use nncoss_nn::package::{
    Content, Package, PackageBuilder, QuantEncoding, copy_storage_decoder, copy_storage_range,
};
use nncoss_nn::safetensors::Dtype;
use serde::{Deserialize, Serialize};

use crate::{f32_to_bf16, read_bf16, read_f32, write_bf16, write_f32};

/// 对通用 `.nncoss` 模型包中单个张量执行标量缩放的改动描述。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackageTensorEdit {
    pub group: String,
    pub name: String,
    pub factor: f32,
}

/// 将任意 `.nncoss` 模型包的清单与全部张量／量化张量／专家页／解码器信息格式化写入 `out`。
pub fn format_package_summary(package: &Package, out: &mut dyn Write) -> Result<(), String> {
    let fail = |e: std::io::Error| e.to_string();
    let format = package.format().unwrap_or("-");
    let files: Vec<&str> = package.files().collect();
    writeln!(
        out,
        "kind={} format={} files={}",
        package.kind(),
        format,
        files.len()
    )
    .map_err(fail)?;
    for name in &files {
        let len = package.file_span(name).map_or(0, |(_, l)| l);
        writeln!(out, "  file   {name:<48} bytes={len}").map_err(fail)?;
    }
    for group in package.groups() {
        writeln!(out, "group {group}:").map_err(fail)?;
        for (prefix, entry) in package.group_decoders(group) {
            writeln!(
                out,
                "  decoder {:<47} format={} offset={} bytes={}",
                if prefix.is_empty() { "<root>" } else { prefix },
                entry.format,
                entry.offset(),
                entry.length()
            )
            .map_err(fail)?;
        }
        for (name, dtype, shape, offset, length) in package.group_tensors(group) {
            let dims = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("x");
            writeln!(
                out,
                "  tensor {:<48} {} {:<18} offset={} bytes={}",
                name,
                dtype.name(),
                dims,
                offset,
                length
            )
            .map_err(fail)?;
        }
        for (name, entry) in package.group_quant_tensors(group) {
            writeln!(
                out,
                "  quant  {:<48} {} {}x{} offset={} bytes={}",
                name,
                entry.encoding.name(),
                entry.rows,
                entry.cols,
                entry.offset(),
                entry.length()
            )
            .map_err(fail)?;
        }
        for (name, entry) in package.group_expert_pages(group) {
            let s = &entry.spec;
            let layout = if s.up_encoding.is_some() {
                "split"
            } else {
                "fused"
            };
            writeln!(
                out,
                "  expert {:<48} {layout} n={} {}x{} gate={} down={} page={} bytes={}",
                name,
                s.num_experts,
                s.hidden,
                s.intermediate,
                s.gate_encoding.name(),
                s.down_encoding.name(),
                s.page_bytes,
                entry.length()
            )
            .map_err(fail)?;
        }
    }
    Ok(())
}

/// 当未指定 `--group` 时，按张量名在所有权重组中唯一解析其所属组名。
pub fn resolve_tensor_group(package: &Package, name: &str) -> Result<String, String> {
    let mut matches = Vec::new();
    for group in package.groups() {
        let in_tensor = package
            .group_tensors(group)
            .iter()
            .any(|(n, ..)| *n == name);
        let in_quant = package.quant_tensor(group, name).is_some();
        if in_tensor || in_quant {
            matches.push(group.to_string());
        }
    }
    match matches.len() {
        0 => Err(format!("模型包中找不到张量 {name}")),
        1 => Ok(matches.pop().expect("len == 1")),
        _ => Err(format!(
            "张量 {name} 同时存在于多个权重组（{}），请用 --group 指定",
            matches.join(", ")
        )),
    }
}

fn scale_raw_tensor(dtype: Dtype, bytes: &mut [u8], factor: f32) -> Result<usize, String> {
    let elem = dtype.size();
    let count = bytes.len() / elem;
    match dtype {
        Dtype::F32 => {
            for i in 0..count {
                let off = i * 4;
                let v = read_f32(bytes, off) * factor;
                if !v.is_finite() {
                    return Err(format!("第 {i} 个 f32 元素缩放后溢出或为 NaN"));
                }
                write_f32(bytes, off, v);
            }
        }
        Dtype::BF16 => {
            for i in 0..count {
                let off = i * 2;
                let v = read_bf16(bytes, off) * factor;
                if !v.is_finite() || (f32_to_bf16(v) & 0x7f80) == 0x7f80 {
                    return Err(format!("第 {i} 个 bf16 元素缩放后溢出或为 NaN"));
                }
                write_bf16(bytes, off, v);
            }
        }
        Dtype::F16 => {
            for i in 0..count {
                let off = i * 2;
                let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                let v = f16_to_f32(bits) * factor;
                if !v.is_finite() {
                    return Err(format!("第 {i} 个 f16 元素缩放后溢出或为 NaN"));
                }
                let encoded = f32_to_f16(v);
                if (encoded & 0x7c00) == 0x7c00 {
                    return Err(format!("第 {i} 个 f16 元素缩放后超出 f16 范围"));
                }
                bytes[off..off + 2].copy_from_slice(&encoded.to_le_bytes());
            }
        }
    }
    Ok(count)
}

fn scale_quant_tensor(
    encoding: QuantEncoding,
    rows: usize,
    cols: usize,
    bytes: &mut [u8],
    factor: f32,
) -> Result<usize, String> {
    if !factor.is_finite() {
        return Err("量化张量缩放因子必须是有限数".into());
    }
    if matches!(encoding, QuantEncoding::Q4) && factor < 0.0 {
        return Err("Q4 量化张量的缩放因子必须是非负数".into());
    }
    let (scale_count, int8_block) = match encoding {
        QuantEncoding::Q8_32 => (
            rows.checked_mul(q8_blocks(cols, 32))
                .ok_or("Q8_32 scale 数量溢出")?,
            Some(32usize),
        ),
        QuantEncoding::Q8_64 => (
            rows.checked_mul(q8_blocks(cols, 64))
                .ok_or("Q8_64 scale 数量溢出")?,
            Some(64usize),
        ),
        QuantEncoding::Q4 => (rows, None),
        QuantEncoding::Ggml(ty) => {
            return Err(format!(
                "暂不支持直接缩放 GGML {} 量化张量（请先转换为原生 Q4/Q8 或 f32 模型包）",
                ty.name()
            ));
        }
    };
    let scale_bytes = scale_count.checked_mul(4).ok_or("量化 scale 字节数溢出")?;
    if scale_bytes > bytes.len() {
        return Err("量化张量字节数不足以容纳全部 scale".into());
    }
    let scale_factor = if int8_block.is_some() {
        factor.abs()
    } else {
        factor
    };
    // 原子预检：先确认全部 scale 有限后再修改任何字节。
    for i in 0..scale_count {
        let off = i * 4;
        let v = read_f32(bytes, off) * scale_factor;
        if !v.is_finite() {
            return Err(format!("第 {i} 个量化 scale 缩放后溢出或为 NaN"));
        }
    }
    for i in 0..scale_count {
        let off = i * 4;
        let v = read_f32(bytes, off) * scale_factor;
        write_f32(bytes, off, v);
    }
    if int8_block.is_some() {
        let codes = &mut bytes[scale_bytes..];
        if factor == 0.0 {
            codes.fill(0);
        } else if factor < 0.0 {
            for b in codes.iter_mut() {
                *b = (*b as i8).saturating_neg() as u8;
            }
        }
    }
    Ok(scale_count)
}

struct ScaledTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

struct ScaledQuant {
    encoding: QuantEncoding,
    rows: usize,
    cols: usize,
    bytes: Vec<u8>,
}

/// 按张量名缩放 `.nncoss` 包内的 `F32`/`BF16`/`F16` 张量或 `Q8_32`/`Q8_64`/`Q4` 量化张量，
/// 其余文件、张量、解码器与专家页均以流式分块原样保留（不缓冲整个模型包）。
pub fn scale_package_tensors(
    input: &Path,
    output: Option<&Path>,
    edits: &[PackageTensorEdit],
    dry_run: bool,
) -> Result<usize, String> {
    if edits.is_empty() {
        return Err("没有指定任何张量改动".into());
    }
    for edit in edits {
        if !edit.factor.is_finite() {
            return Err(format!("张量 {} 的缩放系数不是有限数值", edit.name));
        }
    }
    if let Some(out) = output
        && !dry_run
        && let (Ok(ci), Ok(co)) = (std::fs::canonicalize(input), std::fs::canonicalize(out))
        && ci == co
    {
        return Err("输出路径不能与输入路径相同".into());
    }
    let package = Package::open(input)?;
    let storage = package.storage();

    // 合并同一 (group, name) 的多次缩放系数（顺序相乘）。
    let mut factors: BTreeMap<(&str, &str), f32> = BTreeMap::new();
    for edit in edits {
        let key = (edit.group.as_str(), edit.name.as_str());
        let entry = factors.entry(key).or_insert(1.0);
        *entry *= edit.factor;
        if !entry.is_finite() {
            return Err(format!("张量 {} 合并后的缩放系数溢出", edit.name));
        }
    }

    let mut matched = 0usize;
    let mut modified_tensors: BTreeMap<(String, String), ScaledTensor> = BTreeMap::new();
    let mut modified_quants: BTreeMap<(String, String), ScaledQuant> = BTreeMap::new();
    let mut changed_total = 0usize;

    for (&(group, name), &factor) in &factors {
        if let Some((_, dtype, shape, offset, length)) = package
            .group_tensors(group)
            .into_iter()
            .find(|(n, ..)| *n == name)
        {
            let len = usize::try_from(length).map_err(|_| "张量长度超出平台寻址范围")?;
            let mut bytes = storage.read_vec(offset, len)?;
            changed_total += scale_raw_tensor(dtype, &mut bytes, factor)?;
            modified_tensors.insert(
                (group.to_string(), name.to_string()),
                ScaledTensor {
                    dtype,
                    shape: shape.to_vec(),
                    bytes,
                },
            );
            matched += 1;
        } else if let Some(entry) = package.quant_tensor(group, name) {
            let len =
                usize::try_from(entry.length()).map_err(|_| "量化张量长度超出平台寻址范围")?;
            let mut bytes = storage.read_vec(entry.offset(), len)?;
            changed_total +=
                scale_quant_tensor(entry.encoding, entry.rows, entry.cols, &mut bytes, factor)?;
            modified_quants.insert(
                (group.to_string(), name.to_string()),
                ScaledQuant {
                    encoding: entry.encoding,
                    rows: entry.rows,
                    cols: entry.cols,
                    bytes,
                },
            );
            matched += 1;
        } else {
            return Err(format!("权重组 {group} 中不存在张量或量化张量 {name}"));
        }
    }
    debug_assert_eq!(matched, factors.len());

    if dry_run {
        return Ok(changed_total);
    }
    let output = output.ok_or("缺少输出路径")?;

    let mut builder = PackageBuilder::new(package.kind());
    if let Some(label) = package.format_label() {
        builder.format_label(label);
    }
    for name in package.files() {
        if name == "edits.json" {
            continue;
        }
        let (offset, length) = package.file_span(name).expect("file listed");
        builder.file(name, copy_storage_range(storage.clone(), offset, length))?;
    }
    let provenance = serde_json::json!({
        "source": input.display().to_string(),
        "changed_values": changed_total,
        "tensor_edits": edits,
    });
    builder.file(
        "edits.json",
        Content::Bytes(serde_json::to_vec_pretty(&provenance).unwrap_or_default()),
    )?;

    for group in package.groups() {
        for (name, dtype, shape, offset, length) in package.group_tensors(group) {
            let key = (group.to_string(), name.to_string());
            if let Some(scaled) = modified_tensors.remove(&key) {
                builder.tensor(
                    group,
                    name,
                    scaled.dtype,
                    &scaled.shape,
                    Content::Bytes(scaled.bytes),
                )?;
            } else {
                builder.tensor(
                    group,
                    name,
                    dtype,
                    shape,
                    copy_storage_range(storage.clone(), offset, length),
                )?;
            }
        }
        for (name, entry) in package.group_quant_tensors(group) {
            let key = (group.to_string(), name.to_string());
            if let Some(scaled) = modified_quants.remove(&key) {
                builder.quant_tensor(
                    group,
                    name,
                    scaled.encoding,
                    scaled.rows,
                    scaled.cols,
                    Content::Bytes(scaled.bytes),
                )?;
            } else {
                builder.quant_tensor(
                    group,
                    name,
                    entry.encoding,
                    entry.rows,
                    entry.cols,
                    copy_storage_range(storage.clone(), entry.offset(), entry.length()),
                )?;
            }
        }
        for (name, entry) in package.group_expert_pages(group) {
            builder.expert_pages(
                group,
                name,
                entry.spec,
                copy_storage_range(storage.clone(), entry.offset(), entry.length()),
            )?;
        }
        for (prefix, entry) in package.group_decoders(group) {
            let content = copy_storage_decoder(
                storage.clone(),
                entry.offset(),
                entry.length(),
                &entry.format,
            )?;
            builder.decoder(group, prefix, content)?;
        }
    }
    builder.finish(output)?;
    Ok(changed_total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nncoss_core::q8::encode as encode_q8;

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/nncoss-edit-tests");
        let _ = std::fs::create_dir_all(&dir);
        dir.join(format!("{tag}-{}.nncoss", std::process::id()))
    }

    #[test]
    fn inspect_and_scale_generic_nncoss_package() {
        let src = temp_path("generic-src");
        let dst = temp_path("generic-dst");
        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);

        let f32_vals = [1.0_f32, -2.0, 3.5, 4.0];
        let bf16_bytes: Vec<u8> = [2.0_f32, -4.0]
            .into_iter()
            .flat_map(|v| f32_to_bf16(v).to_le_bytes())
            .collect();
        let f16_bytes: Vec<u8> = [1.5_f32, -3.0]
            .into_iter()
            .flat_map(|v| f32_to_f16(v).to_le_bytes())
            .collect();
        let q8_src = vec![1.0_f32; 64];
        let q8_bytes = encode_q8(&q8_src, 2, 32, 32);

        let mut builder = PackageBuilder::new("vision");
        builder.format_label("f32");
        builder
            .file("config.json", Content::Bytes(br#"{"ok":true}"#.to_vec()))
            .unwrap();
        builder
            .tensor_f32("model.safetensors", "head.weight", &[2, 2], &f32_vals)
            .unwrap();
        builder
            .tensor(
                "model.safetensors",
                "norm.bf16",
                Dtype::BF16,
                &[2],
                Content::Bytes(bf16_bytes),
            )
            .unwrap();
        builder
            .tensor(
                "model.safetensors",
                "norm.f16",
                Dtype::F16,
                &[2],
                Content::Bytes(f16_bytes),
            )
            .unwrap();
        builder
            .quant_tensor(
                "model.safetensors",
                "proj.q8",
                QuantEncoding::Q8_32,
                2,
                32,
                Content::Bytes(q8_bytes),
            )
            .unwrap();
        builder.finish(&src).unwrap();

        let pkg = Package::open(&src).unwrap();
        let mut summary = Vec::new();
        format_package_summary(&pkg, &mut summary).unwrap();
        let summary_text = String::from_utf8(summary).unwrap();
        assert!(summary_text.contains("kind=vision"));
        assert!(summary_text.contains("head.weight"));
        assert!(summary_text.contains("proj.q8"));
        assert_eq!(
            resolve_tensor_group(&pkg, "head.weight").unwrap(),
            "model.safetensors"
        );

        let edits = vec![
            PackageTensorEdit {
                group: "model.safetensors".into(),
                name: "head.weight".into(),
                factor: 0.5,
            },
            PackageTensorEdit {
                group: "model.safetensors".into(),
                name: "norm.f16".into(),
                factor: 2.0,
            },
            PackageTensorEdit {
                group: "model.safetensors".into(),
                name: "proj.q8".into(),
                factor: 0.25,
            },
        ];
        let changed = scale_package_tensors(&src, Some(&dst), &edits, false).unwrap();
        assert_eq!(changed, 4 + 2 + 2);

        let out_pkg = Package::open(&dst).unwrap();
        assert_eq!(out_pkg.read("config.json").unwrap(), br#"{"ok":true}"#);
        assert!(out_pkg.contains("edits.json"));
        let (_, _, _, off, len) = out_pkg
            .group_tensors("model.safetensors")
            .into_iter()
            .find(|(n, ..)| *n == "head.weight")
            .unwrap();
        let raw = out_pkg.storage().read_vec(off, len as usize).unwrap();
        let got: Vec<f32> = (0..4).map(|i| read_f32(&raw, i * 4)).collect();
        assert_eq!(got, vec![0.5, -1.0, 1.75, 2.0]);

        let (_, _, _, off_bf, len_bf) = out_pkg
            .group_tensors("model.safetensors")
            .into_iter()
            .find(|(n, ..)| *n == "norm.bf16")
            .unwrap();
        let raw_bf = out_pkg.storage().read_vec(off_bf, len_bf as usize).unwrap();
        assert_eq!(read_bf16(&raw_bf, 0), 2.0);

        let q8_after = out_pkg
            .read_quant_f32("model.safetensors", "proj.q8")
            .unwrap();
        for v in q8_after {
            assert!((v - 0.25).abs() < 1e-2, "unexpected q8 value {v}");
        }

        // 溢出必须被拒绝且不写出。
        let bad = vec![PackageTensorEdit {
            group: "model.safetensors".into(),
            name: "head.weight".into(),
            factor: f32::MAX,
        }];
        assert!(scale_package_tensors(&src, Some(&dst), &bad, true).is_err());

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn scale_quant_tensor_rejects_negative_q4_and_negates_q8_codes() {
        let mut q4 = vec![0u8; 8 + 16];
        q4[0..4].copy_from_slice(&1.5f32.to_le_bytes());
        q4[4..8].copy_from_slice(&2.0f32.to_le_bytes());
        let before = q4.clone();
        assert!(scale_quant_tensor(QuantEncoding::Q4, 2, 32, &mut q4, -1.0).is_err());
        assert_eq!(q4, before);

        let mut q8 = vec![0u8; 4 + 32];
        q8[0..4].copy_from_slice(&0.5f32.to_le_bytes());
        q8[4] = 10u8;
        q8[5] = (-128i8) as u8;
        scale_quant_tensor(QuantEncoding::Q8_32, 1, 32, &mut q8, -2.0).unwrap();
        assert!((read_f32(&q8, 0) - 1.0).abs() < 1e-6);
        assert_eq!(q8[4] as i8, -10);
        assert_eq!(q8[5] as i8, 127);
    }
}

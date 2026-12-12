//! 训练断点（checkpoint）：原子保存与恢复可训练权重（全参数或 LoRA）、AdamW 一阶／二阶矩、
//! 步数、采样器状态与训练历史，支持中断后逐位续训。
//!
//! 目录结构：
//! - `meta.json`：版本、步数、方法、采样器顺序与 RNG 状态，以及调用方附加的训练记录；
//! - `state.bin`：小端 f32 张量流，依次存放可训练参数、AdamW 一阶矩与二阶矩。

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde_json::{Value, json};

use crate::params::TARGETS;
use crate::{Method, Sampler, SamplerSnapshot, Trainer};

const MAGIC: &[u8; 12] = b"NNCOSSCKPT01";
const VERSION: u64 = 1;
const META_FILE: &str = "meta.json";
const STATE_FILE: &str = "state.bin";

/// 原子写入：先写 `.tmp` 并刷盘，再重命名覆盖目标文件，避免中断破坏已有断点。
fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<(), String>,
) -> Result<(), String> {
    let tmp = path.with_extension(format!(
        "{}.tmp",
        path.extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("part")
    ));
    {
        let file =
            File::create(&tmp).map_err(|error| format!("无法创建 {}：{error}", tmp.display()))?;
        let mut writer = BufWriter::new(file);
        write(&mut writer)?;
        writer
            .flush()
            .map_err(|error| format!("写入 {} 失败：{error}", tmp.display()))?;
    }
    std::fs::rename(&tmp, path).map_err(|error| format!("替换 {} 失败：{error}", path.display()))
}

fn write_u32(writer: &mut impl Write, value: u32) -> Result<(), String> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| format!("写入断点失败：{error}"))
}

fn write_u64(writer: &mut impl Write, value: u64) -> Result<(), String> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| format!("写入断点失败：{error}"))
}

fn write_group(writer: &mut impl Write, tensors: &[&[f32]]) -> Result<(), String> {
    let count = u32::try_from(tensors.len()).map_err(|_| "张量数量超出断点格式上限")?;
    write_u32(writer, count)?;
    let mut bytes = Vec::new();
    for tensor in tensors {
        write_u64(writer, tensor.len() as u64)?;
        bytes.clear();
        bytes.reserve(tensor.len() * 4);
        for value in *tensor {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        writer
            .write_all(&bytes)
            .map_err(|error| format!("写入断点张量失败：{error}"))?;
    }
    Ok(())
}

fn read_u32(reader: &mut impl Read) -> Result<u32, String> {
    let mut bytes = [0u8; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("读取断点失败：{error}"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> Result<u64, String> {
    let mut bytes = [0u8; 8];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("读取断点失败：{error}"))?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_group(
    reader: &mut impl Read,
    expected_lengths: &[usize],
    label: &str,
) -> Result<Vec<Vec<f32>>, String> {
    let count = read_u32(reader)? as usize;
    if count != expected_lengths.len() {
        return Err(format!(
            "断点中的{label}张量数（{count}）与当前模型（{}）不符",
            expected_lengths.len()
        ));
    }
    let mut tensors = Vec::with_capacity(count);
    let mut bytes = Vec::new();
    for (index, &expected) in expected_lengths.iter().enumerate() {
        let len = read_u64(reader)? as usize;
        if len != expected {
            return Err(format!(
                "断点中第 {index} 个{label}张量长度（{len}）与当前模型（{expected}）不符"
            ));
        }
        bytes.resize(len * 4, 0);
        reader
            .read_exact(&mut bytes)
            .map_err(|error| format!("读取断点{label}失败：{error}"))?;
        let values = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        tensors.push(values);
    }
    Ok(tensors)
}

fn method_json(method: Method) -> Value {
    match method {
        Method::Full => json!({"kind": "full"}),
        Method::Lora {
            rank,
            alpha,
            targets,
        } => json!({
            "kind": "lora",
            "rank": rank,
            "alpha": alpha,
            "targets": TARGETS
                .iter()
                .zip(targets)
                .filter(|(_, on)| *on)
                .map(|(name, _)| *name)
                .collect::<Vec<_>>(),
        }),
    }
}

fn validate_method(expected: Method, stored: &Value) -> Result<(), String> {
    let kind = stored["kind"].as_str().unwrap_or("");
    match (expected, kind) {
        (Method::Full, "full") => Ok(()),
        (Method::Lora { rank, targets, .. }, "lora") => {
            let stored_rank = stored["rank"].as_u64().unwrap_or(0) as usize;
            if stored_rank != rank {
                return Err(format!("断点的 LoRA 秩是 {stored_rank}，当前设置为 {rank}"));
            }
            let mut stored_targets = [false; 7];
            if let Some(items) = stored["targets"].as_array() {
                for item in items {
                    if let Some(name) = item.as_str()
                        && let Some(pos) = TARGETS.iter().position(|target| *target == name)
                    {
                        stored_targets[pos] = true;
                    }
                }
            }
            if stored_targets != targets {
                return Err("断点的 LoRA 目标投影与当前设置不一致".into());
            }
            Ok(())
        }
        (Method::Full, other) => Err(format!("断点是 {other} 训练，不能恢复到全参数训练")),
        (Method::Lora { .. }, other) => Err(format!("断点是 {other} 训练，不能恢复到 LoRA 训练")),
    }
}

/// 保存训练断点到 `dir`（目录不存在时自动创建）。
pub fn save(dir: &Path, trainer: &Trainer, sampler: &Sampler, extra: &Value) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|error| format!("无法创建断点目录 {}：{error}", dir.display()))?;

    let state_path = dir.join(STATE_FILE);
    write_atomic(&state_path, |writer| {
        writer
            .write_all(MAGIC)
            .map_err(|error| format!("写入断点失败：{error}"))?;
        write_u32(writer, 3)?;
        let weights = trainer.trainable_tensors();
        let first: Vec<&[f32]> = trainer
            .optimizer()
            .first()
            .iter()
            .map(Vec::as_slice)
            .collect();
        let second: Vec<&[f32]> = trainer
            .optimizer()
            .second()
            .iter()
            .map(Vec::as_slice)
            .collect();
        write_group(writer, &weights)?;
        write_group(writer, &first)?;
        write_group(writer, &second)?;
        Ok(())
    })?;

    let snapshot = sampler.snapshot();
    let meta = json!({
        "version": VERSION,
        "step": trainer.steps_done(),
        "adam_steps": trainer.optimizer().steps(),
        "method": method_json(trainer.options().method),
        "sampler": {
            "order": snapshot.order,
            "next": snapshot.next,
            "rng_state": snapshot.rng_state,
            "epoch": snapshot.epoch,
        },
        "extra": extra,
    });
    let meta_bytes = serde_json::to_vec_pretty(&meta)
        .map_err(|error| format!("序列化断点元数据失败：{error}"))?;
    let meta_path = dir.join(META_FILE);
    write_atomic(&meta_path, |writer| {
        writer
            .write_all(&meta_bytes)
            .map_err(|error| format!("写入断点元数据失败：{error}"))
    })
}

/// 从 `dir` 恢复训练断点：先完整校验元数据与全部张量形状，再一次性写入 `trainer`。
pub fn load(dir: &Path, trainer: &mut Trainer) -> Result<(Sampler, Value), String> {
    let meta_path = dir.join(META_FILE);
    let meta_text = std::fs::read_to_string(&meta_path)
        .map_err(|error| format!("无法读取断点元数据 {}：{error}", meta_path.display()))?;
    let meta: Value = serde_json::from_str(&meta_text).map_err(|error| {
        format!(
            "断点元数据 {} 不是有效的 JSON：{error}",
            meta_path.display()
        )
    })?;
    let version = meta["version"].as_u64().unwrap_or(0);
    if version != VERSION {
        return Err(format!("不支持的断点版本 {version}（支持 {VERSION}）"));
    }
    validate_method(trainer.options().method, &meta["method"])?;

    let step = meta["step"].as_u64().ok_or("断点缺少 step")? as usize;
    let adam_steps = meta["adam_steps"].as_u64().ok_or("断点缺少 adam_steps")? as u32;
    let sampler_val = &meta["sampler"];
    let order: Vec<usize> = sampler_val["order"]
        .as_array()
        .ok_or("断点缺少 sampler.order")?
        .iter()
        .map(|item| {
            item.as_u64()
                .map(|v| v as usize)
                .ok_or("sampler.order 含非整数")
        })
        .collect::<Result<_, _>>()?;
    let next = sampler_val["next"]
        .as_u64()
        .ok_or("断点缺少 sampler.next")? as usize;
    let rng_state = sampler_val["rng_state"]
        .as_u64()
        .ok_or("断点缺少 sampler.rng_state")?;
    let epoch = sampler_val["epoch"]
        .as_u64()
        .ok_or("断点缺少 sampler.epoch")? as usize;
    let sampler = Sampler::from_snapshot(SamplerSnapshot {
        order,
        next,
        rng_state,
        epoch,
    })?;

    let lengths: Vec<usize> = trainer
        .trainable_tensors()
        .iter()
        .map(|tensor| tensor.len())
        .collect();
    let state_path = dir.join(STATE_FILE);
    let file = File::open(&state_path)
        .map_err(|error| format!("无法打开断点权重 {}：{error}", state_path.display()))?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 12];
    reader
        .read_exact(&mut magic)
        .map_err(|error| format!("读取断点头部失败：{error}"))?;
    if &magic != MAGIC {
        return Err(format!(
            "{} 不是有效的 nncoss 训练断点",
            state_path.display()
        ));
    }
    let groups = read_u32(&mut reader)?;
    if groups != 3 {
        return Err(format!("断点张量组数异常：{groups}"));
    }
    let weights = read_group(&mut reader, &lengths, "参数")?;
    let first = read_group(&mut reader, &lengths, "一阶矩")?;
    let second = read_group(&mut reader, &lengths, "二阶矩")?;

    trainer.restore_state(weights, first, second, step, adam_steps)?;
    Ok((sampler, meta["extra"].clone()))
}

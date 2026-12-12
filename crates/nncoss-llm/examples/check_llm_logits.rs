//! 通用因果语言模型对拍工具：用统一 `nncoss_llm::load_any_decoder` 运行任意模型（稠密或混合/MoE），
//! 将每个位置的 f32 logits 写成小端原始二进制，供 `tools/check_qwen4.py` 等脚本与 PyTorch 逐位核对。

use std::path::PathBuf;

use nncoss_llm::{WritePrecision, load_any_decoder};
use nncoss_nn::{Device, Source};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut model_path: Option<PathBuf> = None;
    let mut tokens_str: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut step_by_step = false;
    let mut use_gpu = false;
    let mut precision = Some(WritePrecision::F32);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_path = Some(PathBuf::from(args.next().ok_or("缺少 --model 参数")?)),
            "--tokens" => tokens_str = Some(args.next().ok_or("缺少 --tokens 参数")?),
            "--out" => out_path = Some(PathBuf::from(args.next().ok_or("缺少 --out 参数")?)),
            "--step-by-step" => step_by_step = true,
            "--gpu" => use_gpu = true,
            "--precision" => {
                let name = args.next().ok_or("缺少 --precision 参数")?;
                precision = match name.as_str() {
                    "auto" => None,
                    other => Some(nncoss_nn::package::parse_precision(other)?),
                };
            }
            other => return Err(format!("未知参数：{other}")),
        }
    }

    let model_path = model_path.ok_or("必须指定 --model")?;
    let tokens_str = tokens_str.ok_or("必须指定 --tokens")?;
    let out_path = out_path.ok_or("必须指定 --out")?;
    let tokens: Vec<u32> = tokens_str
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<u32>()
                .map_err(|e| format!("无效 token {s}：{e}"))
        })
        .collect::<Result<_, _>>()?;
    if tokens.is_empty() {
        return Err("--tokens 不能为空".into());
    }

    let source = Source::open(&model_path)?;
    let decoder = load_any_decoder(&source, precision)?;
    let device = if use_gpu { Device::gpu()? } else { Device::Cpu };
    let mut session = decoder.session(&device, tokens.len() + 16)?;

    let all_logits = if step_by_step {
        let mut all = Vec::with_capacity(tokens.len() * decoder.config().vocab_size);
        for &tok in &tokens {
            session.decode(tok)?;
            all.extend_from_slice(session.last_logits()?);
        }
        all
    } else if let Some(modular) = session.as_modular_mut() {
        modular.prefill_all_logits(&tokens)?
    } else {
        // 稠密 Session 的 prefill 只返回最后一个位置；逐前缀回放等价。
        let mut all = Vec::with_capacity(tokens.len() * decoder.config().vocab_size);
        for &tok in &tokens {
            session.decode(tok)?;
            all.extend_from_slice(session.last_logits()?);
        }
        all
    };

    let mut bytes = Vec::with_capacity(all_logits.len() * 4);
    for value in all_logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(&out_path, bytes)
        .map_err(|e| format!("写出 {} 失败：{e}", out_path.display()))?;
    Ok(())
}

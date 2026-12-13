//! 纯 Rust Q4 蒸馏（替代原 `tools/distill_q4_llm.py`）。
//!
//! 以 f32 原模型为教师，在校准文本上最小化 `KL(f32 ‖ Q4)`，只优化 Q4 模型中本来就以 f32 保存的
//! 行 scale（`scale = base * exp(log_scale)`）、RMSNorm 权重与 QKV bias；4-bit 量化码与组倍率
//! 保持逐字节不变。直接复用 `nncoss-train::network` 前／反向引擎，零 Python／PyTorch 依赖。

use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use nncoss_llm::{self as llm, Model, WritePrecision, tensor_layout};
use nncoss_nn::Source;
use nncoss_nn::tokenizer::load_tokenizer;

use crate::network::{self, Batch, Rope};
use crate::params::Params;

pub const USAGE: &str = "\
用法: nncoss train distill --teacher <f32模型或目录> --student <Q4模型包> --data <文本...> --out <输出.nncoss> [选项]

以 f32 原模型为教师，在纯 Rust CPU 上最小化 KL(f32 ‖ Q4)，仅更新 Q4 模型中的行 scale、
RMSNorm 权重与 QKV bias，4-bit 权重码与组倍率保持逐字节不变。

选项:
  --teacher <路径>      原始 f32 模型（Hugging Face 目录或 f32 .nncoss）
  --student <路径>      待蒸馏的 Q4 .nncoss 模型包（分词器取自它）
  --data <文件>         校准文本（UTF-8，可多次指定）
  --out <文件>          输出蒸馏后的 Q4 .nncoss 模型包
  --steps <数量>        蒸馏步数（默认 300）
  --length <数量>       每步窗口 token 数（默认 256，最小 32）
  --scale-lr <值>       行 scale 的 Adam 学习率（默认 1e-3）
  --norm-lr <值>        Norm 与 bias 的 Adam 学习率（默认 2e-4）
  --seed <值>           随机种子（默认 0）
  -h, --help            显示帮助";

#[derive(Debug, Clone)]
pub struct DistillOptions {
    pub teacher: PathBuf,
    pub student: PathBuf,
    pub data: Vec<PathBuf>,
    pub out: PathBuf,
    pub steps: usize,
    pub length: usize,
    pub scale_lr: f32,
    pub norm_lr: f32,
    pub seed: u64,
}

struct AdamState {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamState {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(&mut self, param: &mut [f32], grad: &[f32], lr: f32, step: u32) {
        let (b1, b2, eps) = (0.9_f32, 0.999_f32, 1e-8_f32);
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        for ((p, &g), (m, v)) in param
            .iter_mut()
            .zip(grad)
            .zip(self.m.iter_mut().zip(self.v.iter_mut()))
        {
            *m = b1 * *m + (1.0 - b1) * g;
            *v = b2 * *v + (1.0 - b2) * g * g;
            let m_hat = *m / bc1;
            let v_hat = *v / bc2;
            *p -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

/// 单个 Q4 矩阵的行 scale 状态（保留原始 `base_weights` 与 `base_scales`，保证 4-bit 码逐位不变）。
struct Q4ScaleTarget {
    rows: usize,
    cols: usize,
    base_scales: Vec<f32>,
    base_weights: Vec<f32>,
    log_scales: Vec<f32>,
    adam: AdamState,
    /// 在 Q4 `.nncossllm` 字节流中该矩阵行 scale 区域的起始字节偏移。
    byte_offset: usize,
}

impl Q4ScaleTarget {
    fn new(rows: usize, cols: usize, q4_bytes: &[u8], byte_offset: usize, weights: &[f32]) -> Self {
        let mut base_scales = Vec::with_capacity(rows);
        for r in 0..rows {
            let off = byte_offset + r * 4;
            base_scales.push(f32::from_le_bytes([
                q4_bytes[off],
                q4_bytes[off + 1],
                q4_bytes[off + 2],
                q4_bytes[off + 3],
            ]));
        }
        Self {
            rows,
            cols,
            base_scales,
            base_weights: weights.to_vec(),
            log_scales: vec![0.0; rows],
            adam: AdamState::new(rows),
            byte_offset,
        }
    }

    fn update_from_grad(&mut self, weight: &mut [f32], grad_w: &[f32], lr: f32, step: u32) {
        let mut g_log = vec![0.0_f32; self.rows];
        for (r, g_slot) in g_log.iter_mut().enumerate() {
            let w_row = &weight[r * self.cols..(r + 1) * self.cols];
            let g_row = &grad_w[r * self.cols..(r + 1) * self.cols];
            *g_slot = w_row.iter().zip(g_row).map(|(&w, &g)| w * g).sum();
        }
        self.adam.step(&mut self.log_scales, &g_log, lr, step);
        for (r, &ls) in self.log_scales.iter().enumerate() {
            let factor = ls.clamp(-4.0, 4.0).exp();
            let dst = &mut weight[r * self.cols..(r + 1) * self.cols];
            let base = &self.base_weights[r * self.cols..(r + 1) * self.cols];
            for (d, &b) in dst.iter_mut().zip(base) {
                *d = b * factor;
            }
        }
    }

    fn patch_scales(&self, q4_bytes: &mut [u8]) -> Result<(), String> {
        for (r, (&bs, &ls)) in self.base_scales.iter().zip(&self.log_scales).enumerate() {
            let val = bs * ls.clamp(-4.0, 4.0).exp();
            if !val.is_finite() || val < 0.0 {
                return Err(format!("蒸馏后行 scale 无效：{val}"));
            }
            let off = self.byte_offset + r * 4;
            q4_bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        Ok(())
    }
}

/// 在内存中执行 Q4 行 scale / Norm / Bias 的纯 Rust KL 蒸馏，返回修补后的 Q4 解码器字节流与首／末 KL。
pub fn distill_q4_bytes(
    teacher: &Params,
    q4_bytes: &[u8],
    windows: &[Vec<u32>],
    steps: usize,
    scale_lr: f32,
    norm_lr: f32,
    seed: u64,
) -> Result<(Vec<u8>, f64, f64), String> {
    if windows.is_empty() {
        return Err("蒸馏窗口为空".into());
    }
    let (q4_cfg, layouts) =
        tensor_layout(q4_bytes).map_err(|e| format!("解析 Q4 布局失败：{e}"))?;
    if !q4_cfg.quantized {
        return Err("student 模型不是 Q4 格式".into());
    }
    let t_cfg = &teacher.config;
    if (
        q4_cfg.vocab_size,
        q4_cfg.hidden_size,
        q4_cfg.intermediate_size,
        q4_cfg.layer_count,
        q4_cfg.head_count,
        q4_cfg.kv_head_count,
        q4_cfg.head_dim,
        q4_cfg.tied_embeddings,
    ) != (
        t_cfg.vocab_size,
        t_cfg.hidden_size,
        t_cfg.intermediate_size,
        t_cfg.layer_count,
        t_cfg.head_count,
        t_cfg.kv_head_count,
        t_cfg.head_dim,
        t_cfg.tied_embeddings,
    ) {
        return Err("student Q4 模型与 teacher 结构不一致".into());
    }

    let student_model = Model::from_bytes(q4_bytes).map_err(|e| format!("加载 Q4 失败：{e}"))?;
    let mut student = Params::from_model(&student_model);
    drop(student_model);
    let mut grads = student.zeros_like();

    let find_offset = |kind: &str, layer: Option<usize>| -> Result<usize, String> {
        layouts
            .iter()
            .find(|l| l.kind == kind && l.layer == layer)
            .map(|l| l.offset)
            .ok_or_else(|| format!("Q4 布局中缺少 {kind}（层 {layer:?}）"))
    };

    let (vocab, h, inner, q_dim, kv_dim) = (
        q4_cfg.vocab_size,
        q4_cfg.hidden_size,
        q4_cfg.intermediate_size,
        q4_cfg.q_dim(),
        q4_cfg.kv_dim(),
    );
    let mut emb_scale = Q4ScaleTarget::new(
        vocab,
        h,
        q4_bytes,
        find_offset("embed_tokens", None)?,
        &student.embedding,
    );
    let mut head_scale = if let Some(head) = &student.lm_head {
        Some(Q4ScaleTarget::new(
            vocab,
            h,
            q4_bytes,
            find_offset("lm_head", None)?,
            head,
        ))
    } else {
        None
    };

    let mut layer_scales = Vec::with_capacity(q4_cfg.layer_count);
    let mut layer_vec_adams = Vec::with_capacity(q4_cfg.layer_count);
    for li in 0..q4_cfg.layer_count {
        let lp = &student.layers[li];
        let scales = [
            Q4ScaleTarget::new(q_dim, h, q4_bytes, find_offset("q_proj", Some(li))?, &lp.q),
            Q4ScaleTarget::new(kv_dim, h, q4_bytes, find_offset("k_proj", Some(li))?, &lp.k),
            Q4ScaleTarget::new(kv_dim, h, q4_bytes, find_offset("v_proj", Some(li))?, &lp.v),
            Q4ScaleTarget::new(h, q_dim, q4_bytes, find_offset("o_proj", Some(li))?, &lp.o),
            Q4ScaleTarget::new(
                inner,
                h,
                q4_bytes,
                find_offset("gate_proj", Some(li))?,
                &lp.gate,
            ),
            Q4ScaleTarget::new(
                inner,
                h,
                q4_bytes,
                find_offset("up_proj", Some(li))?,
                &lp.up,
            ),
            Q4ScaleTarget::new(
                h,
                inner,
                q4_bytes,
                find_offset("down_proj", Some(li))?,
                &lp.down,
            ),
        ];
        layer_scales.push(scales);
        layer_vec_adams.push((
            AdamState::new(lp.attn_norm.len()),
            AdamState::new(lp.ffn_norm.len()),
            lp.q_norm.as_ref().map(|v| AdamState::new(v.len())),
            lp.k_norm.as_ref().map(|v| AdamState::new(v.len())),
            lp.q_bias.as_ref().map(|v| AdamState::new(v.len())),
            lp.k_bias.as_ref().map(|v| AdamState::new(v.len())),
            lp.v_bias.as_ref().map(|v| AdamState::new(v.len())),
        ));
    }
    let mut final_norm_adam = AdamState::new(student.final_norm.len());

    let max_len = windows.iter().map(Vec::len).max().unwrap_or(2).max(2);
    let rope = Rope::new(&student.config, max_len);
    let mut rng_state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next_idx = |n: usize| -> usize {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        (rng_state as usize) % n
    };

    let started = Instant::now();
    let mut first_kl = 0.0;
    let mut last_kl = 0.0;
    let mut avg_kl = None;

    for step in 0..steps {
        let win = &windows[next_idx(windows.len())];
        let mut batch = Batch::default();
        batch.push(win, &vec![1.0_f32; win.len()]);
        let teacher_logits = network::logits(teacher, None, &batch, &rope);
        for t in grads.tensors_mut() {
            t.fill(0.0);
        }
        let kl = network::run_kl_distill(&student, &batch, &rope, &teacher_logits, &mut grads);
        if step == 0 {
            first_kl = kl;
        }
        last_kl = kl;
        avg_kl = Some(match avg_kl {
            None => kl,
            Some(prev) => 0.9 * prev + 0.1 * kl,
        });

        let factor = (0.5 * (1.0 + (PI * step as f64 / steps.max(1) as f64).cos())) as f32;
        let slr = scale_lr * factor;
        let nlr = norm_lr * factor;
        let adam_step = (step + 1) as u32;

        emb_scale.update_from_grad(&mut student.embedding, &grads.embedding, slr, adam_step);
        if let (Some(hs), Some(hw), Some(hg)) =
            (&mut head_scale, &mut student.lm_head, &grads.lm_head)
        {
            hs.update_from_grad(hw, hg, slr, adam_step);
        }
        final_norm_adam.step(&mut student.final_norm, &grads.final_norm, nlr, adam_step);

        for (((lp, lg), ls), va) in student
            .layers
            .iter_mut()
            .zip(&grads.layers)
            .zip(&mut layer_scales)
            .zip(&mut layer_vec_adams)
        {
            ls[0].update_from_grad(&mut lp.q, &lg.q, slr, adam_step);
            ls[1].update_from_grad(&mut lp.k, &lg.k, slr, adam_step);
            ls[2].update_from_grad(&mut lp.v, &lg.v, slr, adam_step);
            ls[3].update_from_grad(&mut lp.o, &lg.o, slr, adam_step);
            ls[4].update_from_grad(&mut lp.gate, &lg.gate, slr, adam_step);
            ls[5].update_from_grad(&mut lp.up, &lg.up, slr, adam_step);
            ls[6].update_from_grad(&mut lp.down, &lg.down, slr, adam_step);

            va.0.step(&mut lp.attn_norm, &lg.attn_norm, nlr, adam_step);
            va.1.step(&mut lp.ffn_norm, &lg.ffn_norm, nlr, adam_step);
            if let (Some(a), Some(p), Some(g)) = (&mut va.2, &mut lp.q_norm, &lg.q_norm) {
                a.step(p, g, nlr, adam_step);
            }
            if let (Some(a), Some(p), Some(g)) = (&mut va.3, &mut lp.k_norm, &lg.k_norm) {
                a.step(p, g, nlr, adam_step);
            }
            if let (Some(a), Some(p), Some(g)) = (&mut va.4, &mut lp.q_bias, &lg.q_bias) {
                a.step(p, g, nlr, adam_step);
            }
            if let (Some(a), Some(p), Some(g)) = (&mut va.5, &mut lp.k_bias, &lg.k_bias) {
                a.step(p, g, nlr, adam_step);
            }
            if let (Some(a), Some(p), Some(g)) = (&mut va.6, &mut lp.v_bias, &lg.v_bias) {
                a.step(p, g, nlr, adam_step);
            }
        }

        if step % 25 == 0 || step + 1 == steps {
            eprintln!(
                "step {:3}/{}: KL={:.4} 平均={:.4}  {:.1}s",
                step + 1,
                steps,
                kl,
                avg_kl.unwrap_or(kl),
                started.elapsed().as_secs_f64()
            );
        }
    }

    // 仅覆写 Q4 字节流中的 f32 行 scale、Norm 与 bias；全部 4-bit 码与组倍率保持逐字节不变
    let mut patched = q4_bytes.to_vec();
    let patch_vec = |buf: &mut [u8], offset: usize, vals: &[f32]| -> Result<(), String> {
        for (i, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("蒸馏后向量含非有限值：{v}"));
            }
            buf[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    };
    emb_scale.patch_scales(&mut patched)?;
    if let Some(hs) = &head_scale {
        hs.patch_scales(&mut patched)?;
    }
    patch_vec(
        &mut patched,
        find_offset("norm", None)?,
        &student.final_norm,
    )?;
    for (li, (scales, lp)) in layer_scales.iter().zip(&student.layers).enumerate() {
        for s in scales {
            s.patch_scales(&mut patched)?;
        }
        patch_vec(
            &mut patched,
            find_offset("input_layernorm", Some(li))?,
            &lp.attn_norm,
        )?;
        patch_vec(
            &mut patched,
            find_offset("post_attention_layernorm", Some(li))?,
            &lp.ffn_norm,
        )?;
        if let Some(v) = &lp.q_norm {
            patch_vec(&mut patched, find_offset("q_norm", Some(li))?, v)?;
        }
        if let Some(v) = &lp.k_norm {
            patch_vec(&mut patched, find_offset("k_norm", Some(li))?, v)?;
        }
        if let Some(v) = &lp.q_bias {
            patch_vec(&mut patched, find_offset("q_bias", Some(li))?, v)?;
        }
        if let Some(v) = &lp.k_bias {
            patch_vec(&mut patched, find_offset("k_bias", Some(li))?, v)?;
        }
        if let Some(v) = &lp.v_bias {
            patch_vec(&mut patched, find_offset("v_bias", Some(li))?, v)?;
        }
    }
    Model::from_bytes(&patched).map_err(|e| format!("蒸馏后 Q4 校验失败：{e}"))?;
    Ok((patched, first_kl, last_kl))
}

pub fn run_distill(opts: &DistillOptions) -> Result<(), String> {
    if opts.steps == 0 || opts.length < 32 {
        return Err("--steps 需大于 0，--length 至少为 32".into());
    }
    if opts.data.is_empty() {
        return Err("至少需要通过 --data 提供一份校准文本".into());
    }
    let student_src = Source::open(&opts.student)?;
    let tokenizer = load_tokenizer(&student_src, None)?;
    let mut windows = Vec::new();
    for path in &opts.data {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("读取校准文本 {} 失败：{e}", path.display()))?;
        let enc = tokenizer
            .encode(text, false)
            .map_err(|e| format!("分词失败：{e}"))?;
        let ids = enc.get_ids();
        for chunk in ids.chunks(opts.length) {
            if chunk.len() >= 32 {
                windows.push(chunk.to_vec());
            }
        }
    }
    if windows.is_empty() {
        return Err("训练文本过短（至少需要 32 个 token）".into());
    }
    eprintln!(
        "纯 Rust Q4 蒸馏：{} 段，{} 个 token，{} 步",
        windows.len(),
        windows.iter().map(Vec::len).sum::<usize>(),
        opts.steps
    );

    let teacher_src = Source::open(&opts.teacher)?;
    let teacher_model = llm::load_decoder(&teacher_src, Some(WritePrecision::F32))?;
    let teacher = Params::from_model(&teacher_model);
    drop(teacher_model);

    let q4_bytes = llm::decoder_bytes(&opts.student)?;
    let (patched, first_kl, last_kl) = distill_q4_bytes(
        &teacher,
        &q4_bytes,
        &windows,
        opts.steps,
        opts.scale_lr,
        opts.norm_lr,
        opts.seed,
    )?;
    llm::replace_decoder(&opts.student, patched, &opts.out)?;
    println!(
        "已完成纯 Rust Q4 蒸馏（KL {:.4} → {:.4}）：{}",
        first_kl,
        last_kl,
        opts.out.display()
    );
    Ok(())
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    let mut teacher = None;
    let mut student = None;
    let mut out = None;
    let mut data = Vec::new();
    let mut steps = 300usize;
    let mut length = 256usize;
    let mut scale_lr = 1e-3_f32;
    let mut norm_lr = 2e-4_f32;
    let mut seed = 0_u64;
    let mut iter = arguments.into_iter();
    while let Some(arg) = iter.next() {
        let mut next = || iter.next().ok_or_else(|| format!("{arg} 缺少参数值"));
        let res: Result<(), String> = (|| {
            match arg.as_str() {
                "-h" | "--help" => {
                    println!("{USAGE}");
                    return Err(String::new());
                }
                "--teacher" | "--model" => teacher = Some(PathBuf::from(next()?)),
                "--student" | "--input" => student = Some(PathBuf::from(next()?)),
                "--out" | "--output" => out = Some(PathBuf::from(next()?)),
                "--data" | "--calibration" => data.push(PathBuf::from(next()?)),
                "--steps" => steps = next()?.parse().map_err(|_| "--steps 无效".to_string())?,
                "--length" => length = next()?.parse().map_err(|_| "--length 无效".to_string())?,
                "--scale-lr" => {
                    scale_lr = next()?.parse().map_err(|_| "--scale-lr 无效".to_string())?
                }
                "--norm-lr" => {
                    norm_lr = next()?.parse().map_err(|_| "--norm-lr 无效".to_string())?
                }
                "--seed" => seed = next()?.parse().map_err(|_| "--seed 无效".to_string())?,
                other if !other.starts_with('-') => data.push(PathBuf::from(other)),
                other => return Err(format!("未知参数：{other}")),
            }
            Ok(())
        })();
        if let Err(msg) = res {
            if msg.is_empty() {
                return ExitCode::SUCCESS;
            }
            eprintln!("nncoss train distill：{msg}");
            return ExitCode::from(2);
        }
    }
    let (Some(teacher), Some(student), Some(out)) = (teacher, student, out) else {
        eprintln!(
            "nncoss train distill：必须提供 --teacher、--student 与 --out（--help 查看用法）"
        );
        return ExitCode::from(2);
    };
    match run_distill(&DistillOptions {
        teacher,
        student,
        data,
        out,
        steps,
        length,
        scale_lr,
        norm_lr,
        seed,
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("nncoss train distill：{err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Shape;

    #[test]
    fn pure_rust_q4_distill_reduces_kl_and_preserves_4bit_nibbles() {
        let shape = Shape {
            hidden: 32,
            intermediate: 64,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            head_dim: 16,
        };
        let cfg = shape.config(24, 32);
        let mut teacher = Params::init(cfg, 7);
        for t in teacher.tensors_mut() {
            for v in t.iter_mut() {
                *v *= 6.0;
            }
        }
        let mut q4_bytes = Vec::new();
        teacher.write(WritePrecision::Q4, &mut q4_bytes).unwrap();
        let (_, layouts) = tensor_layout(&q4_bytes).unwrap();

        let windows = vec![
            vec![1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 2, 4],
            vec![2, 6, 10, 14, 18, 20, 1, 5, 9, 13, 17, 21],
        ];
        let (patched, first_kl, last_kl) =
            distill_q4_bytes(&teacher, &q4_bytes, &windows, 25, 2e-2, 5e-3, 42).unwrap();
        assert!(
            last_kl < first_kl,
            "KL 应下降：first={first_kl} last={last_kl}"
        );
        // 核对全部 Q4 矩阵的 group code 与 4-bit nibble 区域逐字节未改动
        for entry in layouts {
            if entry.quantized {
                let scale_end = entry.offset + entry.rows * 4;
                let end = entry.offset + entry.byte_count;
                assert_eq!(
                    &q4_bytes[scale_end..end],
                    &patched[scale_end..end],
                    "Q4 矩阵 {} 的 4-bit 码不应被改动",
                    entry.kind
                );
            }
        }
    }
}

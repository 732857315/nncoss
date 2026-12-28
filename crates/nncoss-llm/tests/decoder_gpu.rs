//! 统一解码器（`Decoder`）的 GPU 与 CPU+GPU 协同集成测试。
//!
//! 放在 `tests/` 作为集成测试编译，确保 `nncoss-llm` 的注意力分块大小使用生产常量
//! `ATTENTION_CHUNK = 256`（而非库内单元测试用于覆盖多段合并的 `8`），与预编译 SPIR-V 内核逐位对齐。

#![cfg(all(nncoss_gpu, feature = "synthetic"))]

use nncoss_llm::synthetic::{SyntheticEmbeddings, SyntheticSpec, SyntheticWeights};
use nncoss_llm::{Decoder, DecoderSession, RopeMode};
use nncoss_nn::Device;

const SPEC: SyntheticSpec = SyntheticSpec {
    vocab: 300,
    hidden: 128,
    intermediate: 256,
    layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 32,
    max_context: 1024,
    tied: false,
    qkv_bias: false,
    qk_norm: true,
    rope_mode: RopeMode::HalfSplit,
    rope_theta: 1_000_000.0,
    seed: 0x5e55,
};

fn greedy(session: &mut DecoderSession, prompt: &[u32], steps: usize) -> Vec<Vec<f32>> {
    greedy_checked(session, prompt, steps, |_, _| {})
}

fn greedy_checked(
    session: &mut DecoderSession,
    prompt: &[u32],
    steps: usize,
    check: impl Fn(&DecoderSession, usize),
) -> Vec<Vec<f32>> {
    session.prefill(prompt).unwrap();
    check(session, 0);
    let mut all = Vec::new();
    for decoded in 1..=steps {
        let logits = session.last_logits().unwrap().to_vec();
        let best = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap();
        all.push(logits);
        session.decode(best as u32).unwrap();
        check(session, decoded);
    }
    all.push(session.last_logits().unwrap().to_vec());
    all
}

fn compare_logits(expected: &[Vec<f32>], got: &[Vec<f32>], exact: bool) {
    assert_eq!(expected.len(), got.len());
    for (step, (a, b)) in expected.iter().zip(got).enumerate() {
        if exact {
            if let Some((idx, (x, y))) = a
                .iter()
                .zip(b)
                .enumerate()
                .find(|(_, (x, y))| x.to_bits() != y.to_bits())
            {
                panic!(
                    "第 {step} 步的 logits[{idx}] 与 CPU 不同：cpu={x} ({:#010x}) other={y} ({:#010x})",
                    x.to_bits(),
                    y.to_bits()
                );
            }
        } else {
            let peak = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            let error = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(error <= 0.05 * peak, "第 {step} 步的 logits 相差 {error}");
        }
    }
}

#[test]
fn gpu_sessions_are_reused_from_a_clean_state() {
    let device = match Device::gpu() {
        Ok(device) => device,
        Err(error) => {
            assert!(
                std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(),
                "要求 GPU：{error}"
            );
            return;
        }
    };
    let exact = device.bit_exact();
    assert!(exact || std::env::var_os("NNCOSS_GPU_REQUIRED").is_none());
    let decoder = Decoder::from(SPEC.model(SyntheticWeights::Q4));
    let prompt = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46];
    let mut cpu = decoder.session(&Device::Cpu, 64).unwrap();
    let expected = greedy(&mut cpu, &prompt, 6);

    let mut first = decoder.session_strict(&device, 64).unwrap();
    assert!(first.is_gpu());
    assert_eq!(first.capacity(), 256);
    first.set_capture_hidden(true);
    first.set_compute_logits(false);
    first.prefill(&prompt[..4]).unwrap();
    drop(first);

    let mut second = decoder.session_strict(&device, 30).unwrap();
    assert_eq!(second.position(), 0);
    assert_eq!(second.capacity(), 256);
    compare_logits(&expected, &greedy(&mut second, &prompt, 6), exact);

    let mut third = decoder.session_strict(&device, 300).unwrap();
    assert_eq!(third.capacity(), 512);
    compare_logits(&expected, &greedy(&mut third, &prompt, 6), exact);

    let fourth = decoder.session_strict(&device, 10).unwrap();
    drop((second, third, fourth));
    let largest = decoder.session_strict(&device, 400).unwrap();
    assert_eq!(largest.capacity(), 512);
    drop(largest);

    // 扩到 1024 时旧会话都过小。下一次短请求应复用刚扩容的会话。
    let mut longer = decoder.session_strict(&device, 800).unwrap();
    assert_eq!(longer.capacity(), 1024);
    compare_logits(&expected, &greedy(&mut longer, &prompt, 6), exact);
    drop(longer);
    let mut shorter = decoder.session_strict(&device, 64).unwrap();
    assert_eq!(shorter.capacity(), 1024);
    assert_eq!(shorter.position(), 0);
    compare_logits(&expected, &greedy(&mut shorter, &prompt, 6), exact);
}

#[test]
fn hybrid_session_matches_cpu_bit_for_bit() {
    let device = match Device::hybrid() {
        Ok(device) => device,
        Err(error) => {
            assert!(
                std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(),
                "要求 GPU：{error}"
            );
            return;
        }
    };
    let exact = device.bit_exact();
    assert!(exact || std::env::var_os("NNCOSS_GPU_REQUIRED").is_none());
    let prompt = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46];
    for weights in [
        SyntheticWeights::Q4,
        SyntheticWeights::Int8 {
            block: 64,
            embeddings: SyntheticEmbeddings::Int8,
        },
        SyntheticWeights::Int8 {
            block: 32,
            embeddings: SyntheticEmbeddings::Int8,
        },
    ] {
        let decoder = Decoder::from(SPEC.model(weights));
        let mut cpu = decoder.session(&Device::Cpu, 64).unwrap();
        let expected = greedy(&mut cpu, &prompt, 4);
        // CI 用 NNCOSS_HYBRID_SPLIT=0.5 为微型模型开启分片。
        let mut hybrid = decoder.session_strict(&device, 64).unwrap();
        assert!(matches!(&hybrid, DecoderSession::Cpu(session) if session.is_hybrid()));
        let required = std::env::var_os("NNCOSS_GPU_REQUIRED").is_some();
        let actual = greedy_checked(&mut hybrid, &prompt, 4, |session, decoded| {
            if !required {
                return;
            }
            let DecoderSession::Cpu(cpu) = session else {
                unreachable!();
            };
            // 本提示一次预填充。末层只保留末行，已走一次单行 up。
            // 之后每次解码都应成功收回每层的 up 和一次输出投影。
            let (heads, up) = cpu.hybrid_dispatches();
            assert_eq!(heads, 1 + decoded, "输出投影，步 {decoded}");
            assert_eq!(up, 1 + decoded * SPEC.layers, "up，步 {decoded}");
        });
        compare_logits(&expected, &actual, exact);
    }
}

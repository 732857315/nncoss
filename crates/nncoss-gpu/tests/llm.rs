//! GPU 的 decode 与 prefill 与 nncoss-llm 的 CPU 推理逐位对拍（合成的 INT8、Q4 与 f32 模型，不需要下载）。
//! 没有 Vulkan 时跳过；设置 NNCOSS_GPU_REQUIRED=1 时改为失败。

use std::sync::Arc;

use nncoss_gpu::{Gpu, GpuModel, GpuSession, Preference, SMALL_PREFILL};
use nncoss_llm::synthetic::{SyntheticEmbeddings, SyntheticSpec, SyntheticWeights};
use nncoss_llm::{RopeMode, Session};

fn gpu() -> Option<Gpu> {
    match Gpu::new(Preference::Discrete) {
        Ok(gpu) => {
            assert!(gpu.bit_exact() || std::env::var_os("NNCOSS_GPU_REQUIRED").is_none());
            eprintln!("GPU：{}，逐位相同：{}", gpu.name(), gpu.bit_exact());
            Some(gpu)
        }
        Err(error) if std::env::var_os("NNCOSS_GPU_REQUIRED").is_some_and(|value| value == "1") => {
            panic!("NNCOSS_GPU_REQUIRED=1 但没有可用的 Vulkan 设备：{error}")
        }
        Err(error) => {
            eprintln!("跳过：{error}");
            None
        }
    }
}

const BASE: SyntheticSpec = SyntheticSpec {
    vocab: 500,
    hidden: 256,
    // 不是 64 的倍数：覆盖激活与权重的补齐。
    intermediate: 720,
    layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 64,
    max_context: 320,
    tied: false,
    qkv_bias: false,
    qk_norm: true,
    rope_mode: RopeMode::HalfSplit,
    rope_theta: 1_000_000.0,
    seed: 0x5eed,
};

/// 两组 logits 是否一致：bit_exact 的设备上逐位相同；其他设备
/// 上最大误差不超过最大 logit 的 5%（INT8 激活的取整会放大细小的差别），仍能发现下标与布局的错误。
fn agree(gpu: &Gpu, cpu: &[f32], other: &[f32]) -> Result<(), String> {
    assert_eq!(cpu.len(), other.len());
    if gpu.bit_exact() {
        return match (0..cpu.len()).find(|&index| cpu[index].to_bits() != other[index].to_bits()) {
            None => Ok(()),
            Some(first) => Err(format!(
                "第一个不同的是 {first}：CPU {} GPU {}",
                cpu[first], other[first]
            )),
        };
    }
    let peak = cpu.iter().fold(0.0f32, |peak, value| peak.max(value.abs()));
    let error = cpu
        .iter()
        .zip(other)
        .fold(0.0f32, |error, (a, b)| error.max((a - b).abs()));
    if error <= 0.05 * peak {
        Ok(())
    } else {
        Err(format!("最大误差 {error}，最大 logit {peak}"))
    }
}

/// 逐个 token 解码 `steps` 次（超过 256 个位置时注意力分成多段并合并），每一步比较全部 logits。
fn compare(gpu: &Gpu, spec: SyntheticSpec, weights: SyntheticWeights, steps: usize) {
    let gpu_device = gpu;
    let model = Arc::new(spec.model(weights));
    let gpu_model = std::sync::Arc::new(GpuModel::new(gpu, &model).unwrap());
    let mut on_gpu = GpuSession::new(gpu_model.clone(), spec.max_context).unwrap();
    let mut on_cpu = Session::new(model.clone(), spec.max_context).unwrap();
    let mut state = spec.seed;
    for position in 0..steps {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let token = ((state >> 33) % spec.vocab as u64) as u32;
        on_cpu.decode(token).unwrap();
        on_gpu.decode(token).unwrap();
        let (cpu, gpu) = (on_cpu.last_logits().unwrap(), on_gpu.last_logits().unwrap());
        if let Err(message) = agree(gpu_device, cpu, gpu) {
            panic!("{weights:?} 第 {position} 个位置的 logits 不一致：{message}");
        }
    }
}

#[test]
fn int8_block64_with_bf16_embeddings_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    let weights = SyntheticWeights::Int8 {
        block: 64,
        embeddings: SyntheticEmbeddings::Bf16,
    };
    compare(&gpu, BASE, weights, 300);
}

#[test]
fn int8_block32_with_int8_tied_embeddings_bias_and_interleaved_rope() {
    let Some(gpu) = gpu() else { return };
    let spec = SyntheticSpec {
        heads: 8,
        kv_heads: 2,
        head_dim: 32,
        tied: true,
        qkv_bias: true,
        qk_norm: false,
        rope_mode: RopeMode::Interleaved,
        max_context: 64,
        seed: 0xabcd,
        ..BASE
    };
    let weights = SyntheticWeights::Int8 {
        block: 32,
        embeddings: SyntheticEmbeddings::Int8,
    };
    compare(&gpu, spec, weights, 40);
}

#[test]
fn wide_heads_with_f32_embeddings_and_bf16_head() {
    let Some(gpu) = gpu() else { return };
    let spec = SyntheticSpec {
        hidden: 512,
        intermediate: 1024,
        heads: 4,
        kv_heads: 1,
        head_dim: 128,
        max_context: 48,
        seed: 0x1234,
        ..BASE
    };
    // 嵌入为 bf16、LM Head 不共享：两者都上传为 bf16。
    let weights = SyntheticWeights::Int8 {
        block: 64,
        embeddings: SyntheticEmbeddings::Bf16,
    };
    compare(&gpu, spec, weights, 30);
}

/// 除法与开方换成整数修正的实现之后，整个模型仍与 CPU 相同：NVIDIA、Intel 等设备走这条路，
/// 这里在任何设备上都强制启用。INT8 与 f32、decode 与 prefill 覆盖全部有除法或开方的内核。
#[test]
fn corrected_rounding_matches_the_cpu_bit_for_bit() {
    let Some(mut gpu) = gpu() else { return };
    gpu.force_corrected_rounding(0);
    let spec = SyntheticSpec {
        max_context: 80,
        ..BASE
    };
    let int8 = |block, embeddings| SyntheticWeights::Int8 { block, embeddings };
    for weights in [
        int8(64, SyntheticEmbeddings::Bf16),
        int8(32, SyntheticEmbeddings::Int8),
        SyntheticWeights::Q4,
        SyntheticWeights::F32,
    ] {
        compare(&gpu, spec, weights, 20);
        compare_prefill(&gpu, spec, weights, 70);
    }
}

/// 用整数点积指令的 INT8 内核与 CPU 相同：设备没有硬件加速时默认不用，这里在任何支持的设备上都打开。
#[test]
fn integer_dot_kernels_match_the_cpu_bit_for_bit() {
    let Some(mut gpu) = gpu() else { return };
    if !gpu.set_integer_dot(true) {
        assert!(
            std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(),
            "CI 设备缺少整数点积支持"
        );
        eprintln!("跳过：设备不支持整数点积");
        return;
    }
    let int8 = |block, embeddings| SyntheticWeights::Int8 { block, embeddings };
    // 共享的 INT8 嵌入用作 LM Head（matvec_loaded）；块长 64 的 bf16 嵌入跨过一个注意力段。
    let spec = SyntheticSpec {
        tied: true,
        qkv_bias: true,
        ..BASE
    };
    for block in [64, 32] {
        compare(&gpu, spec, int8(block, SyntheticEmbeddings::Int8), 20);
        compare_prefill(&gpu, spec, int8(block, SyntheticEmbeddings::Int8), 70);
        compare_prefill(&gpu, BASE, int8(block, SyntheticEmbeddings::Bf16), 290);
    }
    // Q4：共享的嵌入用作 LM Head（matvec_q4_loaded）。
    compare(&gpu, spec, SyntheticWeights::Q4, 20);
    compare_prefill(&gpu, spec, SyntheticWeights::Q4, 70);
    // 与除法、开方的修正同时使用。
    gpu.force_corrected_rounding(0);
    compare_prefill(&gpu, BASE, int8(32, SyntheticEmbeddings::Int8), 70);
    compare_prefill(&gpu, BASE, SyntheticWeights::Q4, 70);
}

/// Q4 模型：全部矩阵为 Q4，f16 KV Cache。intermediate（720）与 hidden（200）不是 32 的倍数，
/// 覆盖不满的组；300 步跨过一个注意力段。
#[test]
fn q4_model_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    compare(&gpu, BASE, SyntheticWeights::Q4, 300);
    let spec = SyntheticSpec {
        hidden: 200,
        heads: 8,
        kv_heads: 2,
        head_dim: 32,
        tied: true,
        qkv_bias: true,
        qk_norm: false,
        rope_mode: RopeMode::Interleaved,
        max_context: 64,
        seed: 0xabcd,
        ..BASE
    };
    compare(&gpu, spec, SyntheticWeights::Q4, 40);
}

#[test]
fn q4_batched_prefill_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    compare_prefill(&gpu, BASE, SyntheticWeights::Q4, 290);
    let spec = SyntheticSpec {
        hidden: 200,
        intermediate: 1360,
        heads: 4,
        kv_heads: 1,
        head_dim: 128,
        tied: true,
        qkv_bias: true,
        max_context: 48,
        seed: 0x1234,
        ..BASE
    };
    compare_prefill(&gpu, spec, SyntheticWeights::Q4, 40);
}

#[test]
fn unsupported_models_are_rejected() {
    let Some(gpu) = gpu() else { return };
    // f32 矩阵乘按 16 列一步，hidden 不是 16 的倍数时不支持。
    let spec = SyntheticSpec {
        hidden: 200,
        ..BASE
    };
    let model = spec.model(SyntheticWeights::F32);
    assert!(GpuModel::new(&gpu, &model).is_err());
}

/// f32 模型：投影矩阵与嵌入为 f32，f32 KV Cache，LM Head 读嵌入（不共享时读自己的 f32 表）。
#[test]
fn f32_model_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    compare(&gpu, BASE, SyntheticWeights::F32, 300);
    let spec = SyntheticSpec {
        heads: 8,
        kv_heads: 2,
        head_dim: 32,
        tied: true,
        qkv_bias: true,
        qk_norm: false,
        rope_mode: RopeMode::Interleaved,
        max_context: 64,
        seed: 0xabcd,
        ..BASE
    };
    compare(&gpu, spec, SyntheticWeights::F32, 40);
}

#[test]
fn f32_batched_prefill_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    compare_prefill(&gpu, BASE, SyntheticWeights::F32, 290);
    let spec = SyntheticSpec {
        hidden: 512,
        intermediate: 1360,
        heads: 4,
        kv_heads: 1,
        head_dim: 128,
        tied: true,
        qkv_bias: true,
        max_context: 48,
        seed: 0x1234,
        ..BASE
    };
    compare_prefill(&gpu, spec, SyntheticWeights::F32, 40);
}

/// INT8 模型共享 f32 的嵌入：LM Head 用 f32 的矩阵乘向量。
#[test]
fn int8_with_tied_f32_embeddings_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    let spec = SyntheticSpec {
        tied: true,
        max_context: 48,
        seed: 0x77,
        ..BASE
    };
    let weights = SyntheticWeights::Int8 {
        block: 64,
        embeddings: SyntheticEmbeddings::F32,
    };
    compare(&gpu, spec, weights, 20);
    compare_prefill(&gpu, spec, weights, 40);
}

/// 批量 prefill（整批与不满的尾批，跨过一个注意力段）与 CPU 的 prefill
/// 逐位相同，之后的 decode 也相同。
fn compare_prefill(gpu: &Gpu, spec: SyntheticSpec, weights: SyntheticWeights, prompt: usize) {
    let model = Arc::new(spec.model(weights));
    let gpu_model = std::sync::Arc::new(GpuModel::new(gpu, &model).unwrap());
    let mut on_gpu = GpuSession::new(gpu_model.clone(), spec.max_context).unwrap();
    let mut on_cpu = Session::new(model.clone(), spec.max_context).unwrap();
    let tokens: Vec<u32> = (0..prompt)
        .map(|i| ((i * 7919 + 13) % spec.vocab) as u32)
        .collect();
    on_cpu.prefill(&tokens).unwrap();
    on_gpu.prefill(&tokens).unwrap();
    if let Err(message) = agree(
        gpu,
        on_cpu.last_logits().unwrap(),
        on_gpu.last_logits().unwrap(),
    ) {
        panic!("{weights:?} prefill 之后的 logits 不一致：{message}");
    }
    for step in 0..5u32 {
        let token = (step * 31 + 7) % spec.vocab as u32;
        on_cpu.decode(token).unwrap();
        on_gpu.decode(token).unwrap();
        let (cpu, other) = (on_cpu.last_logits().unwrap(), on_gpu.last_logits().unwrap());
        if let Err(message) = agree(gpu, cpu, other) {
            panic!("{weights:?} prefill 之后第 {step} 步 decode 的 logits 不一致：{message}");
        }
    }
}

#[test]
fn prefill_grid_matches_the_cpu_across_sixteen_chunks() {
    let Some(gpu) = gpu() else { return };
    // 17 段与 3 个查询块，最后一块仅一个查询。f32 和 f16 的 x、z 轴顺序不同。
    for max_context in [4096, 4097] {
        let spec = SyntheticSpec {
            vocab: 64,
            hidden: 128,
            intermediate: 256,
            layers: 1,
            max_context,
            ..BASE
        };
        for kind in [
            SyntheticWeights::Int8 {
                block: 64,
                embeddings: SyntheticEmbeddings::Bf16,
            },
            SyntheticWeights::Q4,
            SyntheticWeights::F32,
        ] {
            compare_prefill(&gpu, spec, kind, 17);
        }
    }
}

#[test]
fn batched_prefill_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    let weights = SyntheticWeights::Int8 {
        block: 64,
        embeddings: SyntheticEmbeddings::Bf16,
    };
    compare_prefill(&gpu, BASE, weights, 290);
    // 256 维头绕过批量注意力，仍需按相同的 K 布局跨段续写。奇数容量检查向量步长。
    let wide = SyntheticSpec {
        head_dim: 256,
        max_context: 273,
        layers: 1,
        ..BASE
    };
    compare_prefill(&gpu, wide, weights, 263);
    let spec = SyntheticSpec {
        heads: 8,
        kv_heads: 2,
        head_dim: 32,
        tied: true,
        qkv_bias: true,
        qk_norm: false,
        rope_mode: RopeMode::Interleaved,
        max_context: 160,
        seed: 0xabcd,
        ..BASE
    };
    let weights = SyntheticWeights::Int8 {
        block: 32,
        embeddings: SyntheticEmbeddings::Int8,
    };
    compare_prefill(&gpu, spec, weights, 150);
}

/// 很短的 prompt 逐个按 decode 处理（少于 SMALL_PREFILL 个），与批量 prefill 的分界两侧都与 CPU
/// 逐位相同。
#[test]
fn short_prompts_match_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    let int8 = SyntheticWeights::Int8 {
        block: 32,
        embeddings: SyntheticEmbeddings::Int8,
    };
    for weights in [int8, SyntheticWeights::Q4, SyntheticWeights::F32] {
        for prompt in [2, SMALL_PREFILL - 1, SMALL_PREFILL] {
            compare_prefill(&gpu, BASE, weights, prompt);
        }
    }
    let model = Arc::new(BASE.model(SyntheticWeights::Q4));
    let gpu_model = Arc::new(GpuModel::new(&gpu, &model).unwrap());
    let mut session = GpuSession::new(gpu_model, BASE.max_context).unwrap();
    assert!(session.prefill(&[]).is_err(), "空的 prefill 应当报错");
}

/// 一步之后 logits（或关闭 logits 时没有 logits）与隐藏状态与 CPU 一致。
fn check_step(
    gpu: &Gpu,
    label: &str,
    what: &str,
    on_cpu: &Session,
    on_gpu: &mut GpuSession,
    logits: bool,
) {
    if logits {
        if let Err(message) = agree(
            gpu,
            on_cpu.last_logits().unwrap(),
            on_gpu.last_logits().unwrap(),
        ) {
            panic!("{label} {what}的 logits 不一致：{message}");
        }
    } else {
        assert!(
            on_gpu.last_logits().is_err(),
            "{what}：关闭 logits 后不应有 logits"
        );
    }
    let cpu = on_cpu.hidden_state().unwrap().to_vec();
    if let Err(message) = agree(gpu, &cpu, on_gpu.hidden_state().unwrap()) {
        panic!("{label} {what}的隐藏状态不一致：{message}");
    }
}

/// 在短上下文内反复复用同一条批量命令，切换尾部调度（包含不需要尾部调度的情况）。
#[test]
fn reused_prefill_with_optional_outputs_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let weights = SyntheticWeights::Int8 {
        block: 32,
        embeddings: SyntheticEmbeddings::Int8,
    };
    let model = Arc::new(BASE.model(weights));
    let gpu_model = Arc::new(GpuModel::new(&gpu, &model).unwrap());
    const BATCH: usize = 17;
    let mut on_gpu = GpuSession::new(gpu_model, 4 * BATCH).unwrap();
    let mut on_cpu = Session::new(model, 4 * BATCH).unwrap();
    for (logits, hidden) in [(true, false), (false, true), (false, false), (true, true)] {
        let start = on_gpu.position();
        let tokens: Vec<_> = (start..start + BATCH).map(|i| (7 * i) as u32).collect();
        on_cpu.set_compute_logits(logits);
        on_gpu.set_compute_logits(logits);
        on_gpu.set_capture_hidden(hidden);
        on_cpu.prefill(&tokens).unwrap();
        on_gpu.prefill(&tokens).unwrap();
        assert_eq!(on_gpu.position(), start + BATCH);
        check_step(&gpu, "INT8", "分批 prefill", &on_cpu, &mut on_gpu, logits);
    }
    on_gpu.reset();
    on_cpu.reset();
    let full = [9; 4 * BATCH];
    on_cpu.prefill(&full).unwrap();
    on_gpu.prefill(&full).unwrap();
    check_step(&gpu, "INT8", "满容量 prefill", &on_cpu, &mut on_gpu, true);
}

/// 以嵌入为输入的 prefill 与 decode、读回隐藏状态与关闭 logits（语音识别与语音合成的解码器这样用）
/// 与 CPU 逐位相同；每一步都读回隐藏状态与需要时另算两种方式都检查。
fn compare_embeddings(gpu: &Gpu, spec: SyntheticSpec, weights: SyntheticWeights, prompt: usize) {
    let model = Arc::new(spec.model(weights));
    let gpu_model = std::sync::Arc::new(GpuModel::new(gpu, &model).unwrap());
    let hidden = spec.hidden;
    let embedding = |index: usize| -> Vec<f32> {
        (0..hidden)
            .map(|i| (((index * 131 + i * 17) % 97) as f32 / 48.5 - 1.0) * 0.05)
            .collect()
    };
    let rows: Vec<f32> = (0..prompt).flat_map(embedding).collect();
    for capture in [false, true] {
        let mut on_gpu = GpuSession::new(gpu_model.clone(), spec.max_context).unwrap();
        let mut on_cpu = Session::new(model.clone(), spec.max_context).unwrap();
        on_gpu.set_capture_hidden(capture);
        let label = format!("{weights:?}（capture {capture}）");
        on_cpu.prefill_embeddings(&rows).unwrap();
        on_gpu.prefill_embeddings(&rows).unwrap();
        check_step(gpu, &label, "嵌入 prefill 之后", &on_cpu, &mut on_gpu, true);
        on_cpu.decode_embedding(&embedding(prompt)).unwrap();
        on_gpu.decode_embedding(&embedding(prompt)).unwrap();
        check_step(gpu, &label, "嵌入 decode 之后", &on_cpu, &mut on_gpu, true);
        on_cpu.set_compute_logits(false);
        on_gpu.set_compute_logits(false);
        on_cpu.decode(7).unwrap();
        on_gpu.decode(7).unwrap();
        check_step(
            gpu,
            &label,
            "关闭 logits 的 decode 之后",
            &on_cpu,
            &mut on_gpu,
            false,
        );
        on_cpu.reset();
        on_gpu.reset();
        on_cpu.prefill_embeddings(&rows[..2 * hidden]).unwrap();
        on_gpu.prefill_embeddings(&rows[..2 * hidden]).unwrap();
        check_step(
            gpu,
            &label,
            "reset 后关闭 logits 的 prefill 之后",
            &on_cpu,
            &mut on_gpu,
            false,
        );
    }
}

#[test]
fn embedding_inputs_and_hidden_states_match_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    let int8 = SyntheticWeights::Int8 {
        block: 64,
        embeddings: SyntheticEmbeddings::Bf16,
    };
    compare_embeddings(&gpu, BASE, int8, 40);
    compare_embeddings(&gpu, BASE, SyntheticWeights::Q4, 20);
    compare_embeddings(&gpu, BASE, SyntheticWeights::F32, 20);
}

fn synthetic_tokens(vocab: usize, count: usize, salt: usize) -> Vec<u32> {
    let mut state = (salt as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5eed_cafe_1234_5678;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % vocab as u64) as u32
        })
        .collect()
}

fn prefill_and_check(
    gpu: &Gpu,
    label: &str,
    what: &str,
    on_cpu: &mut Session,
    on_gpu: &mut GpuSession,
    tokens: &[u32],
) {
    let expected = on_gpu.position() + tokens.len();
    on_cpu.prefill(tokens).unwrap();
    on_gpu.prefill(tokens).unwrap();
    assert_eq!(on_gpu.position(), expected, "{label} {what}后位置错误");
    check_step(gpu, label, what, on_cpu, on_gpu, true);
}

fn decode_and_check(
    gpu: &Gpu,
    label: &str,
    what: &str,
    on_cpu: &mut Session,
    on_gpu: &mut GpuSession,
    tokens: &[u32],
) {
    for (step, &token) in tokens.iter().enumerate() {
        let expected = on_gpu.position() + 1;
        on_cpu.decode(token).unwrap();
        on_gpu.decode(token).unwrap();
        assert_eq!(
            on_gpu.position(),
            expected,
            "{label} {what}第 {step} 步 decode 后位置错误"
        );
        check_step(gpu, label, what, on_cpu, on_gpu, true);
    }
}

#[test]
fn adaptive_prefill_survives_profiling_and_embedding_reuse() {
    let Some(gpu) = gpu() else { return };
    let spec = SyntheticSpec {
        vocab: 64,
        hidden: 128,
        intermediate: 256,
        layers: 1,
        heads: 16,
        kv_heads: 2,
        head_dim: 128,
        max_context: 8192,
        ..BASE
    };
    let model = Arc::new(spec.model(SyntheticWeights::Int8 {
        block: 32,
        embeddings: SyntheticEmbeddings::Bf16,
    }));
    let gpu_model = Arc::new(GpuModel::new(&gpu, &model).unwrap());
    let tokens = synthetic_tokens(spec.vocab, 259, 87);
    let mut previous = GpuSession::new(gpu_model, 512).unwrap();
    previous.prefill(&tokens[..129]).unwrap();
    previous.set_compute_logits(false);
    previous.set_capture_hidden(true);
    let mut on_gpu = previous.recreate(4096).unwrap();
    assert_eq!(on_gpu.position(), 0);
    let mut on_cpu = Session::new(model, spec.max_context).unwrap();
    let label = "adaptive prefill";
    prefill_and_check(
        &gpu,
        label,
        "128+128+1",
        &mut on_cpu,
        &mut on_gpu,
        &tokens[..257],
    );
    decode_and_check(
        &gpu,
        label,
        "tail",
        &mut on_cpu,
        &mut on_gpu,
        &tokens[257..],
    );

    // 先分配 128 行，再为指定的 256 行分析扩容，最后重用会话处理嵌入和非零起点。
    on_gpu.reset();
    on_cpu.reset();
    on_gpu.profile_prefill(&tokens[..129], 1).unwrap();
    on_gpu.reset();
    on_gpu.profile_prefill(&tokens[..256], 1).unwrap();
    on_gpu.reset();
    let rows: Vec<f32> = (0..129 * spec.hidden)
        .map(|i| (i % 127) as f32 / 64.0 - 1.0)
        .collect();
    on_cpu.prefill_embeddings(&rows).unwrap();
    on_gpu.prefill_embeddings(&rows).unwrap();
    assert_eq!(on_gpu.position(), 129);
    check_step(&gpu, label, "embedding", &on_cpu, &mut on_gpu, true);
    prefill_and_check(
        &gpu,
        label,
        "reuse",
        &mut on_cpu,
        &mut on_gpu,
        &tokens[..129],
    );

    // 再扩到 32 段，批量降到 64 行。两次用不同的输入，避免陈旧 KV 蒙混过关。
    let mut on_gpu = on_gpu.recreate(spec.max_context).unwrap();
    for start in [0, 128] {
        on_cpu.reset();
        on_gpu.reset();
        prefill_and_check(
            &gpu,
            label,
            "64+64+2",
            &mut on_cpu,
            &mut on_gpu,
            &tokens[start..start + 130],
        );
        decode_and_check(
            &gpu,
            label,
            "8k tail",
            &mut on_cpu,
            &mut on_gpu,
            &tokens[start + 130..start + 131],
        );
    }
}

/// 4096 容量长上下文 Exact prefill 逐位对拍：覆盖 256 注意力段边界（255/256/257/512/768/1024）、
/// 非零起始、跨多批超过 1024 个位置，以及 reset 后用不同输入复用同一 4096 容量会话。
#[test]
fn long_context_prefill_chunk_boundaries_and_reset_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    const CAPACITY: usize = 4096;
    let spec = SyntheticSpec {
        vocab: 64,
        hidden: 128,
        // 不是 32 或 64 的倍数，覆盖权重行与激活块补齐。
        intermediate: 144,
        layers: 2,
        heads: 2,
        kv_heads: 1,
        head_dim: 128,
        max_context: CAPACITY,
        tied: false,
        qkv_bias: false,
        qk_norm: true,
        rope_mode: RopeMode::HalfSplit,
        rope_theta: 1_000_000.0,
        seed: 0x4096,
    };
    let weights = SyntheticWeights::Int8 {
        block: 32,
        embeddings: SyntheticEmbeddings::Bf16,
    };
    let label = "INT8(block=32,cap=4096)";
    let model = Arc::new(spec.model(weights));
    let gpu_model = Arc::new(GpuModel::new(&gpu, &model).unwrap());
    let mut on_gpu = GpuSession::new(gpu_model, CAPACITY).unwrap();
    let mut on_cpu = Session::new(model, CAPACITY).unwrap();
    assert_eq!(on_gpu.capacity(), CAPACITY);
    assert!(on_gpu.profile_prefill(&[], 1).is_err());
    assert!(on_gpu.profile_prefill(&[spec.vocab as u32], 1).is_err());
    assert!(on_gpu.profile_prefill(&[0; 257], 1).is_err());
    assert_eq!(on_gpu.position(), 0);

    // 先到 255，从非零起点跨 256、512，再以 256 + 256 + 17 跨到第 5 段。
    // reset 后换 token，确保旧 KV 不影响段数回落、恰好对齐边界和从段界起步。
    for (salt, batches) in [
        (1, &[238, 17, 17, 256, 529][..]),
        (101, &[17, 33, 206, 32][..]),
    ] {
        on_cpu.reset();
        on_gpu.reset();
        assert_eq!(on_gpu.position(), 0);
        for (index, &count) in batches.iter().enumerate() {
            let tokens = synthetic_tokens(spec.vocab, count, salt + index);
            let what = format!("从 {} 预填充 {count} 个 token", on_gpu.position());
            prefill_and_check(&gpu, label, &what, &mut on_cpu, &mut on_gpu, &tokens);
        }
        let next = synthetic_tokens(spec.vocab, 2, salt + batches.len());
        decode_and_check(&gpu, label, "续写", &mut on_cpu, &mut on_gpu, &next);
    }
}

fn check_int8_unaligned_batches(
    gpu: &Gpu,
    spec: SyntheticSpec,
    weights: SyntheticWeights,
    label: &str,
    salt_base: usize,
) {
    let model = Arc::new(spec.model(weights));
    let gpu_model = Arc::new(GpuModel::new(gpu, &model).unwrap());
    let mut on_gpu = GpuSession::new(gpu_model, spec.max_context).unwrap();
    let mut on_cpu = Session::new(model, spec.max_context).unwrap();

    // 独立与非零起始的小批：覆盖 16/17 切换点、32 整块与 33 跨 32 块不齐尾批。
    for (index, (count, what)) in [
        (17, "0..17 尾批"),
        (16, "17..33 整 16 批"),
        (32, "33..65 整 32 批"),
        (33, "65..98 跨 32 尾批"),
    ]
    .into_iter()
    .enumerate()
    {
        let tokens = synthetic_tokens(spec.vocab, count, salt_base + index + 1);
        prefill_and_check(gpu, label, what, &mut on_cpu, &mut on_gpu, &tokens);
    }

    // 224 / 225 验证残差投影开始重排的边界，再覆盖跨 256 的三种尾批。
    for (index, count) in [224usize, 225, 256 + 17, 256 + 32, 256 + 33]
        .into_iter()
        .enumerate()
    {
        on_cpu.reset();
        on_gpu.reset();
        assert_eq!(on_gpu.position(), 0, "{label} reset 后位置未清零");
        let tokens = synthetic_tokens(spec.vocab, count, salt_base + 10 * (index + 1));
        let what = format!("reset 后 {count} 个 token");
        prefill_and_check(gpu, label, &what, &mut on_cpu, &mut on_gpu, &tokens);
    }
    let tail_decode = synthetic_tokens(spec.vocab, 2, salt_base + 99);
    decode_and_check(
        gpu,
        label,
        "256+33 后 decode",
        &mut on_cpu,
        &mut on_gpu,
        &tail_decode,
    );
}

/// 奇数中间宽度让 up 从 64 行组中部开始，解码与预填充共用权重，词表仍走旧布局。
#[test]
fn int8_shared_projections_cover_split_gate_up_and_tail_groups() {
    let Some(mut gpu) = gpu() else { return };
    for dot in [false, true] {
        if !gpu.set_integer_dot(dot) && dot {
            continue;
        }
        // gate/up 分别用 128、64 和 32 行解码，覆盖跨组、整组和半组。
        for (hidden, intermediate, block, tied) in [
            (144, 131, 32, true),
            (1120, 67, 64, false),
            (1120, 67, 32, true),
        ] {
            let spec = SyntheticSpec {
                vocab: 97,
                hidden,
                intermediate,
                layers: 1,
                heads: 3,
                kv_heads: 1,
                max_context: 32,
                tied,
                qkv_bias: true,
                ..BASE
            };
            let weights = SyntheticWeights::Int8 {
                block,
                embeddings: SyntheticEmbeddings::Int8,
            };
            compare_prefill(&gpu, spec, weights, 19);
        }
    }
}

/// INT8 块长 32 与 64 在不满行组、偏置、不齐尾批（17/32/33）及跨 256 满批尾批下的逐位对拍。
#[test]
fn int8_prefill_blocks_and_unaligned_tail_batches_match_the_cpu() {
    let Some(mut gpu) = gpu() else { return };
    let spec = SyntheticSpec {
        vocab: 80,
        hidden: 144,
        // 144 与 208 均不是 32 或 64 的倍数，同时覆盖残差加与偏置写出的不满行组。
        intermediate: 208,
        layers: 2,
        heads: 2,
        kv_heads: 1,
        head_dim: 64,
        max_context: 320,
        tied: true,
        qkv_bias: true,
        qk_norm: false,
        rope_mode: RopeMode::Interleaved,
        rope_theta: 10_000.0,
        seed: 0x3264,
    };
    let variants = [
        (
            SyntheticWeights::Int8 {
                block: 32,
                embeddings: SyntheticEmbeddings::Int8,
            },
            "INT8(block=32)",
            1_000,
        ),
        (
            SyntheticWeights::Int8 {
                block: 64,
                embeddings: SyntheticEmbeddings::Bf16,
            },
            "INT8(block=64)",
            2_000,
        ),
    ];
    // 支持加速的设备默认可能已经使用整数点积，先显式覆盖通用路径。
    gpu.set_integer_dot(false);
    for (weights, label, salt) in variants {
        check_int8_unaligned_batches(&gpu, spec, weights, label, salt);
    }
    // 强制启用整数点积路径（覆盖 GEMM32/64_DOT32 的 2×8 寄存器分块 32-token 尾批）。
    if gpu.set_integer_dot(true) {
        for (weights, label, salt) in variants {
            let dot_label = format!("{label}+dot");
            check_int8_unaligned_batches(&gpu, spec, weights, &dot_label, salt + 500);
        }
    }
}

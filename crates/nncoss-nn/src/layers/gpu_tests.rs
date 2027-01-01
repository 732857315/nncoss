//! 各种层在 GPU 上（`run` 收到显存中的数组）与 CPU 上的结果比较：在除法、开方与乘加逐位
//! 相同的设备上要求逐位相同，其他设备上允许很小的误差。
//!
//! 没有 GPU 时跳过；设置 `NNCOSS_GPU_REQUIRED=1` 时没有 GPU 算失败。

use std::path::{Path, PathBuf};

use super::*;
use crate::device::{Array, Device};
use crate::layers::test_values;
use crate::weights::Weights;

/// 测试用的 GPU 与它是否逐位精确。
fn gpu() -> Option<(Device, bool)> {
    let pair = open_gpu(Device::gpu())?;
    assert!(pair.1 || std::env::var_os("NNCOSS_GPU_REQUIRED").is_none());
    Some(pair)
}

pub(super) fn open_gpu(result: Result<Device, String>) -> Option<(Device, bool)> {
    match result {
        Ok(device) => {
            let exact = device.bit_exact();
            eprintln!(
                "{}：{}",
                device.name(),
                if exact {
                    "要求逐位相同"
                } else {
                    "允许很小的误差"
                }
            );
            Some((device, exact))
        }
        Err(error) => {
            assert!(
                std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(),
                "要求 GPU：{error}"
            );
            eprintln!("跳过：{error}");
            None
        }
    }
}

/// GPU 的结果与 CPU 的相同（逐位，或在不精确的设备上相差很小）。
fn check(what: &str, on_cpu: &[f32], on_gpu: &Array, exact: bool) {
    let on_gpu = on_gpu.to_vec().unwrap();
    assert_eq!(on_cpu.len(), on_gpu.len(), "{what}：长度不同");
    for (index, (cpu, gpu)) in on_cpu.iter().zip(&on_gpu).enumerate() {
        let same = if exact {
            cpu.to_bits() == gpu.to_bits() || (cpu.is_subnormal() && *gpu == 0.0)
        } else {
            (cpu - gpu).abs() <= 1e-4 * (1.0 + cpu.abs())
        };
        assert!(same, "{what}：第 {index} 个，CPU {cpu:e}，GPU {gpu:e}");
    }
}

/// 写一个 safetensors 文件（f32 张量，值来自 test_values）并打开。
struct Fixture {
    dir: PathBuf,
    weights: Weights,
}

impl Fixture {
    fn new(name: &str, tensors: &[(&str, Vec<usize>)]) -> Self {
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-nn-gpu-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (index, (tensor, shape)) in tensors.iter().enumerate() {
            let count: usize = shape.iter().product();
            let start = data.len();
            for value in test_values(count, 11 + index as u32) {
                // 偏置、缩放等也取 [−0.5, 0.5]，权重按输入个数缩小，激活不会太大。
                let scale = if shape.len() > 1 { 0.3 } else { 0.5 };
                data.extend_from_slice(&(value * scale).to_le_bytes());
            }
            header.insert(
                tensor.to_string(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let path = dir.join("model.safetensors");
        crate::safetensors::tests::write(
            &path,
            &serde_json::Value::Object(header).to_string(),
            &data,
        );
        let weights = Weights::open(&path).unwrap();
        Self { dir, weights }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn linear_and_norms_match_the_cpu() {
    let Some((device, exact)) = gpu() else { return };
    // k 跨过 256（矩阵乘分段累加），m、n 不是 64 的倍数。
    for (rows, inputs, outputs, bias) in
        [(70, 600, 100, true), (3, 8, 5, false), (130, 257, 64, true)]
    {
        let weight = test_values(outputs * inputs, 1);
        let bias = bias.then(|| test_values(outputs, 2));
        let layer = Linear::new(weight, bias, outputs, inputs).unwrap();
        let x = test_values(rows * inputs, 3);
        let on_gpu = layer.run(&device.array(x.clone()).unwrap()).unwrap();
        check("线性层", &layer.forward(&x), &on_gpu, exact);
    }
    for width in [37, 1024] {
        let x: Vec<f32> = test_values(9 * width, 4)
            .iter()
            .map(|v| v * 3.0 + 0.5)
            .collect();
        let weight = test_values(width, 5);
        let bias = test_values(width, 6);
        let norms = [
            LayerNorm::new(Some(weight.clone()), Some(bias.clone()), width, 1e-5).unwrap(),
            LayerNorm::new(Some(weight.clone()), None, width, 1e-6).unwrap(),
            LayerNorm::new(None, Some(bias.clone()), width, 1e-5).unwrap(),
            LayerNorm::new(None, None, width, 1e-5).unwrap(),
        ];
        for norm in &norms {
            let on_gpu = norm.run(device.array(x.clone()).unwrap()).unwrap();
            check("LayerNorm", &norm.forward(&x), &on_gpu, exact);
        }
        let rms = RmsNorm::new(weight, 1e-6).unwrap();
        let on_gpu = rms.run(device.array(x.clone()).unwrap()).unwrap();
        check("RMSNorm", &rms.forward(&x), &on_gpu, exact);
    }
}

#[test]
fn activations_and_array_operations_match_the_cpu() {
    let Some((device, exact)) = gpu() else { return };
    let mut x: Vec<f32> = test_values(3000, 7).iter().map(|v| v * 12.0).collect();
    x.extend([0.0, -0.0, 30.0, -30.0, 100.0, -100.0, 1e-30, -1e-30]);
    for activation in [
        Activation::Identity,
        Activation::Relu,
        Activation::Gelu,
        Activation::GeluTanh,
        Activation::Silu,
        Activation::Sigmoid,
    ] {
        let mut on_cpu = x.clone();
        activation.apply(&mut on_cpu);
        let on_gpu = activation.run(device.array(x.clone()).unwrap()).unwrap();
        check(&format!("{activation:?}"), &on_cpu, &on_gpu, exact);
    }
    let on_device = |values: &[f32]| device.array(values.to_vec()).unwrap();
    let (width, rows) = (24, 50);
    let a = test_values(width * rows, 8);
    let b = test_values(width * rows, 9);
    let row = test_values(width, 10);
    let mut sum = a.clone();
    crate::tensor::add_parallel(&mut sum, &b);
    check(
        "相加",
        &sum,
        &on_device(&a).add(&on_device(&b)).unwrap(),
        exact,
    );
    let mut rows_added = a.clone();
    crate::tensor::add_rows(&mut rows_added, &row);
    check(
        "按行相加",
        &rows_added,
        &on_device(&a).add(&on_device(&row)).unwrap(),
        exact,
    );
    let mut scaled = a.clone();
    crate::tensor::add_scaled(&mut scaled, &b, &row);
    let scale = crate::device::Param::from(row.clone());
    check(
        "层缩放残差",
        &scaled,
        &on_device(&a).add_scaled(&on_device(&b), &scale).unwrap(),
        exact,
    );
    let clamped: Vec<f32> = x.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    check(
        "限幅",
        &clamped,
        &on_device(&x).clamp(-1.0, 1.0).unwrap(),
        exact,
    );
    check(
        "切片",
        &a[30..100],
        &on_device(&a).slice(30, 70).unwrap(),
        exact,
    );
    let joined = Array::concat(&[
        on_device(&a[..10]),
        Array::Host(b[..5].to_vec()),
        on_device(&row),
    ])
    .unwrap();
    assert!(matches!(joined, Array::Gpu(_)), "接在第一个数组的设备上");
    check(
        "拼接",
        &[&a[..10], &b[..5], &row[..]].concat(),
        &joined,
        exact,
    );
}

#[test]
fn convolutions_match_the_cpu() {
    let Some((device, exact)) = gpu() else { return };
    // (inputs, outputs, kernel, groups, stride, dilation, padding, frames)
    let cases = [
        (5, 7, 7, 1, 1, 3, Padding::Causal, 700),
        (3, 4, 1, 1, 1, 1, Padding::Causal, 50),
        (6, 1, 7, 1, 1, 1, Padding::Causal, 40),
        (2, 9, 3, 1, 1, 1, Padding::Causal, 1),
        (4, 6, 3, 1, 2, 1, Padding::symmetric(1), 33),
        (4, 4, 7, 4, 1, 1, Padding::Causal, 60),
        (6, 4, 3, 2, 2, 2, Padding::Fixed(2, 1), 25),
        (3, 5, 4, 1, 3, 1, Padding::Fixed(0, 0), 2),
        (96, 80, 7, 1, 1, 9, Padding::Causal, 300),
    ];
    for (inputs, outputs, kernel, groups, stride, dilation, padding, frames) in cases {
        let weight = test_values(outputs * inputs / groups * kernel, 1);
        let conv = Conv1d::new(
            &weight,
            Some(test_values(outputs, 2)),
            inputs,
            outputs,
            kernel,
            groups,
        )
        .unwrap()
        .stride(stride)
        .dilation(dilation)
        .padding(padding);
        let x = test_values(frames * inputs, 3);
        let on_gpu = conv.run(&device.array(x.clone()).unwrap()).unwrap();
        check("一维卷积", &conv.forward(&x), &on_gpu, exact);
    }
    // (inputs, outputs, kernel, stride, padding, frames, 有偏置)
    let cases = [
        (4, 3, 6, 3, Padding::Causal, 600, true),
        (2, 5, 4, 2, Padding::Fixed(1, 1), 9, false),
        (3, 2, 2, 2, Padding::Causal, 1, true),
        (6, 4, 7, 3, Padding::Fixed(2, 4), 40, true),
        (64, 32, 16, 8, Padding::Causal, 130, true),
    ];
    for (inputs, outputs, kernel, stride, padding, frames, bias) in cases {
        let weight = test_values(inputs * outputs * kernel, 4);
        let bias = bias.then(|| test_values(outputs, 5));
        let conv = ConvTranspose1d::new(&weight, bias, inputs, outputs, kernel)
            .unwrap()
            .stride(stride)
            .padding(padding);
        let x = test_values(frames * inputs, 6);
        let on_gpu = conv.run(&device.array(x.clone()).unwrap()).unwrap();
        check("转置卷积", &conv.forward(&x), &on_gpu, exact);
    }
    // (inputs, outputs, kernel, stride, padding, dilation, height, width, 交换空间轴)
    let cases = [
        (1, 8, (3, 3), (2, 2), (1, 1), (1, 1), 37, 128, true),
        (8, 16, (3, 3), (2, 2), (1, 1), (1, 1), 19, 64, false),
        (3, 4, (2, 5), (1, 2), (0, 2), (2, 1), 9, 11, false),
    ];
    for (inputs, outputs, kernel, stride, padding, dilation, height, width, swap) in cases {
        let weight = test_values(outputs * inputs * kernel.0 * kernel.1, 7);
        let mut conv = Conv2d::new(
            &weight,
            Some(test_values(outputs, 8)),
            inputs,
            outputs,
            kernel,
        )
        .unwrap()
        .stride(stride)
        .padding(padding)
        .dilation(dilation);
        if swap {
            conv = conv.swap_axes();
        }
        let x = test_values(height * width * inputs, 9);
        let (on_cpu, h, w) = conv.forward(&x, height, width);
        let (on_gpu, gh, gw) = conv.run(&device.array(x).unwrap(), height, width).unwrap();
        assert_eq!((h, w), (gh, gw));
        check("二维卷积", &on_cpu, &on_gpu, exact);
    }
}

#[test]
fn snake_and_mlps_match_the_cpu() {
    let Some((device, exact)) = gpu() else { return };
    let (hidden, inner, rows) = (48, 80, 33);
    let fixture = Fixture::new(
        "mlp",
        &[
            ("snake.alpha", vec![hidden]),
            ("snake.beta", vec![hidden]),
            ("gate_proj.weight", vec![inner, hidden]),
            ("up_proj.weight", vec![inner, hidden]),
            ("down_proj.weight", vec![hidden, inner]),
            ("fc1.weight", vec![inner, hidden]),
            ("fc1.bias", vec![inner]),
            ("fc2.weight", vec![hidden, inner]),
            ("fc2.bias", vec![hidden]),
        ],
    );
    let scope = fixture.weights.scope("");
    let x: Vec<f32> = test_values(rows * hidden, 12)
        .iter()
        .map(|v| v * 4.0)
        .collect();
    let input = device.array(x.clone()).unwrap();
    for log_scale in [true, false] {
        let snake = Snake::load(&scope, "snake", log_scale).unwrap();
        check(
            "Snake",
            &snake.forward(&x),
            &snake.run(&input).unwrap(),
            exact,
        );
    }
    for activation in [
        Activation::Silu,
        Activation::Gelu,
        Activation::Identity,
        Activation::Sigmoid,
    ] {
        let gated =
            Mlp::load_gated(&scope, "gate_proj", "up_proj", "down_proj", activation).unwrap();
        check(
            "门控 MLP",
            &gated.forward(&x),
            &gated.run(&input).unwrap(),
            exact,
        );
        let plain = Mlp::load_plain(&scope, "fc1", "fc2", activation).unwrap();
        check(
            "两层 MLP",
            &plain.forward(&x),
            &plain.run(&input).unwrap(),
            exact,
        );
    }
}

#[test]
fn attention_and_blocks_match_the_cpu() {
    let Some((device, exact)) = gpu() else { return };
    let (hidden, heads, kv_heads, head_dim) = (32, 4, 2, 8);
    let (q_dim, kv_dim) = (heads * head_dim, kv_heads * head_dim);
    let mut tensors: Vec<(&str, Vec<usize>)> = vec![
        ("input_layernorm.weight", vec![hidden]),
        ("post_attention_layernorm.weight", vec![hidden]),
        ("self_attn.q_proj.weight", vec![q_dim, hidden]),
        ("self_attn.q_proj.bias", vec![q_dim]),
        ("self_attn.k_proj.weight", vec![kv_dim, hidden]),
        ("self_attn.k_proj.bias", vec![kv_dim]),
        ("self_attn.v_proj.weight", vec![kv_dim, hidden]),
        ("self_attn.v_proj.bias", vec![kv_dim]),
        ("self_attn.o_proj.weight", vec![hidden, q_dim]),
        ("self_attn.q_norm.weight", vec![head_dim]),
        ("self_attn.k_norm.weight", vec![head_dim]),
        ("self_attn_layer_scale.scale", vec![hidden]),
        ("mlp_layer_scale.scale", vec![hidden]),
        ("mlp.gate_proj.weight", vec![64, hidden]),
        ("mlp.up_proj.weight", vec![64, hidden]),
        ("mlp.down_proj.weight", vec![hidden, 64]),
    ];
    // Whisper 的命名：LayerNorm 带偏置，out_proj，fc1、fc2。
    tensors.extend([
        ("whisper.self_attn_layer_norm.weight", vec![hidden]),
        ("whisper.self_attn_layer_norm.bias", vec![hidden]),
        ("whisper.self_attn.q_proj.weight", vec![hidden, hidden]),
        ("whisper.self_attn.q_proj.bias", vec![hidden]),
        ("whisper.self_attn.k_proj.weight", vec![hidden, hidden]),
        ("whisper.self_attn.v_proj.weight", vec![hidden, hidden]),
        ("whisper.self_attn.v_proj.bias", vec![hidden]),
        ("whisper.self_attn.out_proj.weight", vec![hidden, hidden]),
        ("whisper.self_attn.out_proj.bias", vec![hidden]),
        ("whisper.final_layer_norm.weight", vec![hidden]),
        ("whisper.final_layer_norm.bias", vec![hidden]),
        ("whisper.fc1.weight", vec![64, hidden]),
        ("whisper.fc1.bias", vec![64]),
        ("whisper.fc2.weight", vec![hidden, 64]),
        ("whisper.fc2.bias", vec![hidden]),
    ]);
    let fixture = Fixture::new("attention", &tensors);
    let root = fixture.weights.scope("");
    let attention = Attention::load(
        &root.scope("self_attn"),
        &AttentionNames::llama(),
        heads,
        kv_heads,
        1e-6,
    )
    .unwrap();
    let frames = 150;
    let x = test_values(frames * hidden, 13);
    let input = device.array(x.clone()).unwrap();
    let masks = [
        Mask::Full,
        Mask::Causal,
        Mask::SlidingWindow(72),
        Mask::Blocks(vec![104, 30]),
    ];
    for mask in &masks {
        for rope in [Rope::HalfSplit, Rope::Interleaved] {
            let table = RopeTable::new(frames, head_dim, 10_000.0, rope);
            let on_gpu = attention.run(&input, mask, Some(&table)).unwrap();
            check(
                &format!("注意力 {mask:?} {rope:?}"),
                &attention.forward(&x, mask, Some(&table)),
                &on_gpu,
                exact,
            );
        }
        let on_gpu = attention.run(&input, mask, None).unwrap();
        check(
            "注意力（无 RoPE）",
            &attention.forward(&x, mask, None),
            &on_gpu,
            exact,
        );
    }
    let config = BlockConfig {
        norm: NormKind::Rms,
        norm_eps: 1e-6,
        heads,
        kv_heads,
        activation: Activation::Silu,
    };
    let block = Block::load(&root, &BlockNames::llama(), &config).unwrap();
    let table = RopeTable::new(frames, head_dim, 10_000.0, Rope::HalfSplit);
    let mut on_cpu = x.clone();
    block.forward(&mut on_cpu, &Mask::SlidingWindow(72), Some(&table));
    let on_gpu = block
        .run(input.clone(), &Mask::SlidingWindow(72), Some(&table))
        .unwrap();
    check("Llama 块（层缩放）", &on_cpu, &on_gpu, exact);
    let config = BlockConfig {
        norm: NormKind::Layer,
        norm_eps: 1e-5,
        heads: 4,
        kv_heads: 4,
        activation: Activation::Gelu,
    };
    let block = Block::load(&root.scope("whisper"), &BlockNames::whisper(), &config).unwrap();
    let mut on_cpu = x.clone();
    let mask = Mask::Blocks(vec![104, 46]);
    block.forward(&mut on_cpu, &mask, None);
    check(
        "Whisper 块",
        &on_cpu,
        &block.run(input, &mask, None).unwrap(),
        exact,
    );
}

#[test]
fn long_attention_spans_fall_back_to_the_cpu() {
    let Some((device, exact)) = gpu() else { return };
    let hidden = 8;
    let fixture = Fixture::new(
        "long",
        &[
            ("q_proj.weight", vec![hidden, hidden]),
            ("k_proj.weight", vec![hidden, hidden]),
            ("v_proj.weight", vec![hidden, hidden]),
            ("o_proj.weight", vec![hidden, hidden]),
        ],
    );
    let attention = Attention::load(
        &fixture.weights.scope(""),
        &AttentionNames::llama(),
        1,
        1,
        1e-6,
    )
    .unwrap();
    // 超出内核的 4096 个位置的部分在 CPU 上算。
    let frames = 4200;
    let x = test_values(frames * hidden, 14);
    let on_gpu = attention
        .run(&device.array(x.clone()).unwrap(), &Mask::Causal, None)
        .unwrap();
    check(
        "长注意力",
        &attention.forward(&x, &Mask::Causal, None),
        &on_gpu,
        exact,
    );
}

#[test]
fn q8_quant_linear_and_grouped_gated_norms_match_the_cpu() {
    let Some((device, exact)) = gpu() else { return };
    for (block, rows, inputs, outputs, has_bias) in [
        (32, 1, 80, 70, true),
        (32, 19, 128, 64, false),
        (64, 1, 100, 65, true),
        (64, 17, 192, 130, true),
    ] {
        let w = test_values(outputs * inputs, 21 + block as u32);
        let b = has_bias.then(|| test_values(outputs, 29));
        let layer = Linear::new(w, b, outputs, inputs)
            .unwrap()
            .quantize_q8(block)
            .unwrap();
        let x: Vec<f32> = test_values(rows * inputs, 31)
            .into_iter()
            .map(|v| v * 4.0)
            .collect();
        let on_gpu = layer.run(&device.array(x.clone()).unwrap()).unwrap();
        assert!(matches!(on_gpu, Array::Gpu(_)));
        check(
            &format!("Q8(block={block}) {rows}x{inputs}->{outputs}"),
            &layer.forward(&x),
            &on_gpu,
            exact,
        );
    }
    // GroupedRmsNorm（多组权重）
    let (group_size, groups, rows) = (16, 4, 7);
    let gw = test_values(group_size * groups, 41);
    let gnorm = GroupedRmsNorm::new(gw, group_size, 1e-6).unwrap();
    let gx = test_values(rows * group_size * groups, 42);
    check(
        "GroupedRmsNorm",
        &gnorm.forward(&gx),
        &gnorm.run(device.array(gx.clone()).unwrap()).unwrap(),
        exact,
    );
    // RmsNormGated（SiLU / Sigmoid / Identity）
    let width = 32;
    let rw = test_values(width, 43);
    let rx = test_values(rows * width, 44);
    let rg = test_values(rows * width, 45);
    for act in [Activation::Silu, Activation::Sigmoid, Activation::Identity] {
        let rnorm = RmsNormGated::new(rw.clone(), 1e-6, act).unwrap();
        let out = rnorm
            .run(
                &device.array(rx.clone()).unwrap(),
                &device.array(rg.clone()).unwrap(),
            )
            .unwrap();
        assert!(matches!(out, Array::Gpu(_)));
        check(
            &format!("RmsNormGated({act:?})"),
            &rnorm.forward(&rx, &rg).unwrap(),
            &out,
            exact,
        );
    }
}

#[test]
fn vision_kquant_group_norm_and_causal_conv_match_cpu() {
    let Some((device, exact)) = gpu() else {
        return;
    };
    // Depthwise & Grouped Conv2d
    let (h, w, c) = (7, 9, 6);
    let x2 = test_values(h * w * c, 61);
    let x2_gpu = device.array(x2.clone()).unwrap();
    let dw_w = test_values(c * 3 * 3, 62);
    let dw_b = test_values(c, 63);
    let dw = Conv2d::new_grouped(&dw_w, Some(dw_b), c, c, (3, 3), c)
        .unwrap()
        .stride((1, 2))
        .padding((1, 1));
    let (dw_cpu, _, _) = dw.forward(&x2, h, w);
    let (dw_gpu, _, _) = dw.run(&x2_gpu, h, w).unwrap();
    assert!(matches!(dw_gpu, Array::Gpu(_)));
    check("Conv2d depthwise", &dw_cpu, &dw_gpu, exact);

    let g_w = test_values(8 * (c / 2) * 3 * 3, 64);
    let g_b = test_values(8, 65);
    let gc2 = Conv2d::new_grouped(&g_w, Some(g_b), c, 8, (3, 3), 2)
        .unwrap()
        .padding((1, 0));
    let (gc2_cpu, _, _) = gc2.forward(&x2, h, w);
    let (gc2_gpu, _, _) = gc2.run(&x2_gpu, h, w).unwrap();
    assert!(matches!(gc2_gpu, Array::Gpu(_)));
    check("Conv2d grouped", &gc2_cpu, &gc2_gpu, exact);

    // Grouped Conv1d
    let (frames, c1_in, c1_out) = (13, 6, 8);
    let x1 = test_values(frames * c1_in, 66);
    let x1_gpu = device.array(x1.clone()).unwrap();
    let c1_w = test_values(c1_out * (c1_in / 2) * 3, 67);
    let c1_b = test_values(c1_out, 68);
    let gc1 = Conv1d::new(&c1_w, Some(c1_b), c1_in, c1_out, 3, 2)
        .unwrap()
        .padding(Padding::Fixed(1, 1));
    let gc1_gpu = gc1.run(&x1_gpu).unwrap();
    assert!(matches!(gc1_gpu, Array::Gpu(_)));
    check("Conv1d grouped", &gc1.forward(&x1), &gc1_gpu, exact);

    // Pool2d / GlobalAvgPool2d / Upsample2d / concat_channels / RoIAlign2d
    let mp = MaxPool2d::new((2, 3)).stride((2, 1)).padding((0, 1));
    let (mp_cpu, _, _) = mp.forward(&x2, h, w, c);
    let (mp_gpu, _, _) = mp.run(&x2_gpu, h, w, c).unwrap();
    check("MaxPool2d", &mp_cpu, &mp_gpu, exact);

    for include_pad in [false, true] {
        let ap = AvgPool2d::new((2, 2))
            .stride((2, 2))
            .padding((1, 0))
            .count_include_pad(include_pad);
        let (ap_cpu, _, _) = ap.forward(&x2, h, w, c);
        let (ap_gpu, _, _) = ap.run(&x2_gpu, h, w, c).unwrap();
        check(
            &format!("AvgPool2d(pad={include_pad})"),
            &ap_cpu,
            &ap_gpu,
            exact,
        );
    }
    check(
        "GlobalAvgPool2d",
        &GlobalAvgPool2d::forward(&x2, h, w, c),
        &GlobalAvgPool2d::run(&x2_gpu, h, w, c).unwrap(),
        exact,
    );
    let up = Upsample2d::new((2, 3));
    let (up_cpu, _, _) = up.forward(&x2, h, w, c);
    let (up_gpu, _, _) = up.run(&x2_gpu, h, w, c).unwrap();
    check("Upsample2d", &up_cpu, &up_gpu, exact);

    let extra = test_values(h * w * 4, 69);
    let extra_gpu = device.array(extra.clone()).unwrap();
    let cc_cpu = concat_channels(
        &[(&Array::Host(x2.clone()), c), (&Array::Host(extra), 4)],
        h * w,
    )
    .unwrap()
    .to_vec()
    .unwrap();
    let cc_gpu = concat_channels(&[(&x2_gpu, c), (&extra_gpu, 4)], h * w).unwrap();
    check("concat_channels", &cc_cpu, &cc_gpu, exact);

    let rois = [
        RoiBox {
            x1: -0.5,
            y1: 0.2,
            x2: 4.7,
            y2: 5.3,
        },
        RoiBox {
            x1: 2.0,
            y1: 1.5,
            x2: 8.8,
            y2: 6.9,
        },
    ];
    for ratio in [0, 2] {
        let r_cpu = roi_align2d(&x2, h, w, c, &rois, 3, 2, ratio);
        let r_gpu = roi_align2d_array(&x2_gpu, h, w, c, &rois, 3, 2, ratio).unwrap();
        check(
            &format!("roi_align2d(ratio={ratio})"),
            &r_cpu,
            &r_gpu,
            exact,
        );
    }

    // GroupNorm（带/不带权重与偏置，spatial * group_c > 64）
    let (gn_spatial, gn_c, gn_g) = (19, 12, 3);
    let gn_x = test_values(gn_spatial * gn_c, 70);
    for (has_w, has_b) in [(true, true), (true, false), (false, true), (false, false)] {
        let gn = GroupNorm::new(
            has_w.then(|| test_values(gn_c, 71)),
            has_b.then(|| test_values(gn_c, 72)),
            gn_c,
            gn_g,
            1e-5,
        )
        .unwrap();
        let gn_gpu = gn.run(device.array(gn_x.clone()).unwrap()).unwrap();
        assert!(matches!(gn_gpu, Array::Gpu(_)));
        check(
            &format!("GroupNorm(w={has_w},b={has_b})"),
            &gn.forward(&gn_x),
            &gn_gpu,
            exact,
        );
    }

    // CausalDepthwiseConv1d（含增量状态与膨胀）
    for (dilation, act) in [(1, Activation::Silu), (2, Activation::Identity)] {
        let cc = CausalDepthwiseConv1d::new(
            test_values(8 * 4, 73),
            Some(test_values(8, 74)),
            8,
            4,
            dilation,
            act,
        )
        .unwrap();
        let seq = test_values(5 * 8, 75);
        let mut s_cpu = cc.new_state();
        let mut s_gpu = cc.new_state();
        let o_cpu = cc.forward(&seq, Some(&mut s_cpu)).unwrap();
        let o_gpu = cc
            .run(&device.array(seq).unwrap(), Some(&mut s_gpu))
            .unwrap();
        check(
            &format!("CausalDepthwiseConv1d(d={dilation},{act:?})"),
            &o_cpu,
            &o_gpu,
            exact,
        );
        assert_eq!(s_cpu.as_slice(), s_gpu.as_slice(), "CausalConvState 应一致");
    }

    // 原生 GGUF K-Quant（Q4_K / Q5_K / Q6_K）GPU 逐位对拍
    for ty in [
        nncoss_core::GgmlType::Q4K,
        nncoss_core::GgmlType::Q5K,
        nncoss_core::GgmlType::Q6K,
    ] {
        let (rows, cols) = (7, 512);
        let n_blocks = cols / 256;
        let blk_bytes = ty.row_bytes(256).unwrap();
        let mut raw = vec![0u8; rows * n_blocks * blk_bytes];
        for (i, byte) in raw.iter_mut().enumerate() {
            *byte = ((i.wrapping_mul(131) ^ (i >> 3) ^ (ty as usize * 17)) & 0xff) as u8;
        }
        // 写入有限且非次正规的 f16 缩放系数，避免随机字节命中 NaN/Inf/次正规数。
        let f16_bits = |k: usize| -> [u8; 2] {
            let v = if k.is_multiple_of(2) {
                0.03125_f32
            } else {
                0.0625_f32
            };
            nncoss_core::math::f32_to_f16(v).to_le_bytes()
        };
        for r in 0..rows {
            for b in 0..n_blocks {
                let off = (r * n_blocks + b) * blk_bytes;
                match ty {
                    nncoss_core::GgmlType::Q4K | nncoss_core::GgmlType::Q5K => {
                        raw[off..off + 2].copy_from_slice(&f16_bits(r + b));
                        raw[off + 2..off + 4].copy_from_slice(&f16_bits(r + b + 1));
                    }
                    nncoss_core::GgmlType::Q6K => {
                        raw[off + 208..off + 210].copy_from_slice(&f16_bits(r + b));
                    }
                    _ => unreachable!(),
                }
            }
        }
        let mat = nncoss_core::GgufMatrix::new(ty, rows, cols, raw).unwrap();
        let bias = Some(test_values(rows, 81));
        let layer = Linear::from_weight(nncoss_core::Weight::Gguf(mat), bias, rows, cols).unwrap();
        for tokens in [1, 3] {
            let x: Vec<f32> = test_values(tokens * cols, 82 + tokens as u32)
                .into_iter()
                .map(|v| v * 3.0)
                .collect();
            let on_gpu = layer.run(&device.array(x.clone()).unwrap()).unwrap();
            assert!(matches!(on_gpu, Array::Gpu(_)));
            check(
                &format!("{}({tokens}x{cols}->{rows})", ty.name()),
                &layer.forward(&x),
                &on_gpu,
                exact,
            );
        }
    }
}

#[test]
fn approximate_fast_kernels_match_cpu() {
    let Some((device, _)) = open_gpu(Device::gpu_with(
        crate::device::GpuPreference::Discrete,
        crate::device::GpuPrecision::Approximate,
    )) else {
        return;
    };
    let (rows, width) = (17usize, 384usize);
    let x = test_values(rows * width, 91);
    let w = test_values(width, 92);
    let b = test_values(width, 93);
    let ln = LayerNorm::new(Some(w.clone()), Some(b), width, 1e-6).unwrap();
    let ln_gpu = ln.run(device.array(x.clone()).unwrap()).unwrap();
    check("近似 LayerNorm", &ln.forward(&x), &ln_gpu, false);

    let rn = RmsNorm::new(w, 1e-6).unwrap();
    let rn_gpu = rn.run(device.array(x.clone()).unwrap()).unwrap();
    check("近似 RMSNorm", &rn.forward(&x), &rn_gpu, false);

    // 覆盖 NN_GEMM_FAST（64x64 硬件 FMA 低寄存器路径，含非对齐 m/n/k 与有/无偏置）。
    for (m, n, k, with_bias) in [
        (137usize, 192usize, 128usize, true),
        (129, 131, 131, false),
        (105, 384, 384, false),
    ] {
        let weight = test_values(n * k, 95 + m as u32);
        let bias = with_bias.then(|| test_values(n, 96 + n as u32));
        let linear = Linear::new(weight, bias, n, k).unwrap();
        let lx: Vec<f32> = test_values(m * k, 97 + k as u32)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let g = linear.run(&device.array(lx.clone()).unwrap()).unwrap();
        check(
            &format!("近似 Linear({m}x{k}->{n},bias={with_bias})"),
            &linear.forward(&lx),
            &g,
            false,
        );
    }

    // 覆盖 NN_GEMM_CONV2D_FAST（二维卷积硬件 FMA 快速路径）。
    let cw = test_values(48 * 24 * 9, 98);
    let cb = Some(test_values(48, 99));
    let conv2 = Conv2d::new(&cw, cb, 24, 48, (3, 3))
        .unwrap()
        .stride((2, 2))
        .padding((1, 1));
    let cx: Vec<f32> = test_values(32 * 32 * 24, 100)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let (ccpu, ch, cw_out) = conv2.forward(&cx, 32, 32);
    let (cgpu, gh, gw_out) = conv2.run(&device.array(cx).unwrap(), 32, 32).unwrap();
    assert_eq!((ch, cw_out), (gh, gw_out));
    check("近似 Conv2d", &ccpu, &cgpu, false);

    let (heads, kv_heads, head_dim, seq) = (6usize, 6usize, 64usize, 105usize);
    let dim = heads * head_dim;
    let fixture = Fixture::new(
        "approx_attn",
        &[
            ("q_proj.weight", vec![dim, dim]),
            ("k_proj.weight", vec![dim, dim]),
            ("v_proj.weight", vec![dim, dim]),
            ("o_proj.weight", vec![dim, dim]),
        ],
    );
    let attn = Attention::load(
        &fixture.weights.scope(""),
        &AttentionNames::llama(),
        heads,
        kv_heads,
        1e-6,
    )
    .unwrap();
    // 按 1/sqrt(dim) 尺度缩放输入，与真实 LayerNorm 输出幅值一致，避免未归一化随机权重放大到 160+。
    let ax: Vec<f32> = test_values(seq * dim, 94)
        .into_iter()
        .map(|v| v * 0.125)
        .collect();
    let on_cpu = attn.forward(&ax, &Mask::Full, None);
    let on_gpu = attn
        .run(&device.array(ax).unwrap(), &Mask::Full, None)
        .unwrap();
    check("近似 Attention", &on_cpu, &on_gpu, false);
}

#[test]
fn exact_optimized_paths_match_gpu_bit_for_bit() {
    let Some((device, exact)) = gpu() else { return };

    // 1) Linear::forward_pair / forward_triple（跨过 SERIAL_WORK 并命中 SHARED_PACKED_A 并行路径）
    let (m, k) = (96usize, 257usize);
    let l1 = Linear::new(test_values(64 * k, 111), Some(test_values(64, 112)), 64, k).unwrap();
    let l2 = Linear::new(test_values(80 * k, 113), Some(test_values(80, 114)), 80, k).unwrap();
    let l3 = Linear::new(test_values(96 * k, 115), None, 96, k).unwrap();
    let lx: Vec<f32> = test_values(m * k, 116)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let lx_gpu = device.array(lx.clone()).unwrap();
    let (p1, p2) = Linear::forward_pair(&l1, &l2, &lx);
    let (t1, t2, t3) = Linear::forward_triple(&l1, &l2, &l3, &lx);
    let g1 = l1.run(&lx_gpu).unwrap();
    let g2 = l2.run(&lx_gpu).unwrap();
    let g3 = l3.run(&lx_gpu).unwrap();
    check("SHARED_PACKED_A pair[0]", &p1, &g1, exact);
    check("SHARED_PACKED_A pair[1]", &p2, &g2, exact);
    check("SHARED_PACKED_A triple[0]", &t1, &g1, exact);
    check("SHARED_PACKED_A triple[1]", &t2, &g2, exact);
    check("SHARED_PACKED_A triple[2]", &t3, &g3, exact);

    // 2) Attention head_dim=64（命中 attend_head_avx2 8-key 64 维快路径 + 非 8 倍数尾部 seq=73）
    let (heads, kv_heads, head_dim, seq) = (2usize, 2usize, 64usize, 73usize);
    let dim = heads * head_dim;
    let fixture = Fixture::new(
        "exact_attn64",
        &[
            ("q_proj.weight", vec![dim, dim]),
            ("q_proj.bias", vec![dim]),
            ("k_proj.weight", vec![dim, dim]),
            ("v_proj.weight", vec![dim, dim]),
            ("o_proj.weight", vec![dim, dim]),
            ("o_proj.bias", vec![dim]),
        ],
    );
    let attn64 = Attention::load(
        &fixture.weights.scope(""),
        &AttentionNames::llama(),
        heads,
        kv_heads,
        1e-6,
    )
    .unwrap();
    let ax: Vec<f32> = test_values(seq * dim, 117)
        .into_iter()
        .map(|v| v * 0.15)
        .collect();
    let ax_gpu = device.array(ax.clone()).unwrap();
    for mask in [
        Mask::Full,
        Mask::Causal,
        Mask::SlidingWindow(25),
        Mask::Blocks(vec![37, 36]),
    ] {
        check(
            &format!("Exact Attention(hd=64,{mask:?})"),
            &attn64.forward(&ax, &mask, None),
            &attn64.run(&ax_gpu, &mask, None).unwrap(),
            exact,
        );
    }

    // 3) LayerNorm 8 行转置并行路径 + 尾行（width=384 对齐与 width=389 非对齐）
    for width in [384usize, 389usize] {
        let rows = 25usize; // 3 * 8 + 1 尾行
        let x: Vec<f32> = test_values(rows * width, 118 + width as u32)
            .into_iter()
            .map(|v| v * 2.5 + 0.3)
            .collect();
        let ln = LayerNorm::new(
            Some(test_values(width, 120)),
            Some(test_values(width, 121)),
            width,
            1e-6,
        )
        .unwrap();
        check(
            &format!("Exact LayerNorm(25x{width})"),
            &ln.forward(&x),
            &ln.run(device.array(x).unwrap()).unwrap(),
            exact,
        );
    }

    // 4) Conv2d 1x1 直通 + 多块 3x3 快速内部 im2col + dilation=(2,2) 非连续内部 + depthwise C=19(>=8 AVX2)
    let c1x1 = Conv2d::new(
        &test_values(48 * 32, 122),
        Some(test_values(48, 123)),
        32,
        48,
        (1, 1),
    )
    .unwrap();
    let x1x1: Vec<f32> = test_values(19 * 23 * 32, 124)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let (o_cpu, _, _) = c1x1.forward(&x1x1, 19, 23);
    let (o_gpu, _, _) = c1x1.run(&device.array(x1x1).unwrap(), 19, 23).unwrap();
    check("Exact Conv2d 1x1 direct", &o_cpu, &o_gpu, exact);

    let cdil = Conv2d::new(
        &test_values(24 * 16 * 9, 125),
        Some(test_values(24, 126)),
        16,
        24,
        (3, 3),
    )
    .unwrap()
    .padding((2, 2))
    .dilation((2, 2));
    let xdil: Vec<f32> = test_values(27 * 29 * 16, 127)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let (o_cpu, _, _) = cdil.forward(&xdil, 27, 29);
    let (o_gpu, _, _) = cdil.run(&device.array(xdil).unwrap(), 27, 29).unwrap();
    check("Exact Conv2d dilation=(2,2)", &o_cpu, &o_gpu, exact);

    let cdw = Conv2d::new_grouped(
        &test_values(19 * 9, 128),
        Some(test_values(19, 129)),
        19,
        19,
        (3, 3),
        19,
    )
    .unwrap()
    .padding((1, 1));
    let xdw: Vec<f32> = test_values(23 * 25 * 19, 130)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let (o_cpu, _, _) = cdw.forward(&xdw, 23, 25);
    let (o_gpu, _, _) = cdw.run(&device.array(xdw).unwrap(), 23, 25).unwrap();
    check("Exact Conv2d depthwise C=19(AVX2)", &o_cpu, &o_gpu, exact);
}

#[test]
fn exact_new_batch_tiled_row_kernels_match_cpu_bit_for_bit() {
    let Some((device, exact)) = gpu() else { return };

    // 1) Conv2d::run_batch_flat (nn_gemm_conv2d_batch)：batch=1, 3, 14 对拍逐图 forward 严格 0-ULP
    for (batch, h, w, cin, cout, k, stride, pad) in [
        (
            3usize,
            14usize,
            14usize,
            16usize,
            32usize,
            (3, 3),
            (1, 1),
            (1, 1),
        ),
        (14, 16, 16, 3, 24, (3, 3), (2, 2), (1, 1)),
        (5, 9, 11, 24, 48, (1, 1), (1, 1), (0, 0)),
    ] {
        let conv = Conv2d::new(
            &test_values(cout * cin * k.0 * k.1, 140 + batch as u32),
            Some(test_values(cout, 141 + batch as u32)),
            cin,
            cout,
            k,
        )
        .unwrap()
        .stride(stride)
        .padding(pad);
        let img_in = h * w * cin;
        let x: Vec<f32> = test_values(batch * img_in, 142 + batch as u32)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let mut expected = Vec::new();
        let (mut eh, mut ew) = (0, 0);
        for b in 0..batch {
            let (o, oh, ow) = conv.forward(&x[b * img_in..(b + 1) * img_in], h, w);
            eh = oh;
            ew = ow;
            expected.extend_from_slice(&o);
        }
        let (cpu_b, ch, cw) = conv
            .run_batch_flat(&Array::Host(x.clone()), batch, h, w)
            .unwrap();
        assert_eq!((eh, ew), (ch, cw));
        check(
            &format!("Conv2d batch CPU b={batch}"),
            &expected,
            &cpu_b,
            true,
        );
        let (gpu_b, gh, gw) = conv
            .run_batch_flat(&device.array(x).unwrap(), batch, h, w)
            .unwrap();
        assert_eq!((eh, ew), (gh, gw));
        check(
            &format!("Conv2d batch GPU b={batch}"),
            &expected,
            &gpu_b,
            exact,
        );
    }

    // 2) nn_layer_norm_rows & nn_rms_norm_rows（rows >= 64 行并行精确核，0-ULP）
    for width in [384usize, 389usize] {
        let rows = 97usize;
        let x: Vec<f32> = test_values(rows * width, 160 + width as u32)
            .into_iter()
            .map(|v| v * 2.0 + 0.15)
            .collect();
        let ln = LayerNorm::new(
            Some(test_values(width, 161)),
            Some(test_values(width, 162)),
            width,
            1e-6,
        )
        .unwrap();
        check(
            &format!("LayerNorm rows(97x{width})"),
            &ln.forward(&x),
            &ln.run(device.array(x.clone()).unwrap()).unwrap(),
            exact,
        );
        let ln_nobias = LayerNorm::new(None, None, width, 1e-6).unwrap();
        check(
            &format!("LayerNorm rows no-wb(97x{width})"),
            &ln_nobias.forward(&x),
            &ln_nobias.run(device.array(x.clone()).unwrap()).unwrap(),
            exact,
        );
        let rms = RmsNorm::new(test_values(width, 163), 1e-6).unwrap();
        check(
            &format!("RmsNorm rows(97x{width})"),
            &rms.forward(&x),
            &rms.run(device.array(x).unwrap()).unwrap(),
            exact,
        );
    }

    // 3) nn_attention_tiled（head_dim=64 & 128，Full / Blocks / GQA / 非整除 Q_TILE 尾块，严格 0-ULP）
    for (heads, kv_heads, head_dim, seq, masks) in [
        (
            2usize,
            2usize,
            64usize,
            207usize,
            vec![Mask::Full, Mask::Blocks(vec![69, 69, 69])],
        ),
        (
            4usize,
            2usize,
            128usize,
            37usize,
            vec![Mask::Full, Mask::Blocks(vec![19, 18])],
        ),
    ] {
        let dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let fixture = Fixture::new(
            &format!("tiled_attn_{head_dim}"),
            &[
                ("q_proj.weight", vec![dim, dim]),
                ("q_proj.bias", vec![dim]),
                ("k_proj.weight", vec![kv_dim, dim]),
                ("v_proj.weight", vec![kv_dim, dim]),
                ("o_proj.weight", vec![dim, dim]),
                ("o_proj.bias", vec![dim]),
            ],
        );
        let attn = Attention::load(
            &fixture.weights.scope(""),
            &AttentionNames::llama(),
            heads,
            kv_heads,
            1e-6,
        )
        .unwrap();
        let ax: Vec<f32> = test_values(seq * dim, 170 + head_dim as u32)
            .into_iter()
            .map(|v| v * 0.12)
            .collect();
        let ax_gpu = device.array(ax.clone()).unwrap();
        for mask in masks {
            check(
                &format!("Tiled Attention(hd={head_dim},kv={kv_heads},{mask:?})"),
                &attn.forward(&ax, &mask, None),
                &attn.run(&ax_gpu, &mask, None).unwrap(),
                exact,
            );
        }
    }
}

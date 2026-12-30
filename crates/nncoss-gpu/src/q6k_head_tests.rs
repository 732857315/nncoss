//! Q6_K 头投影，和原始压缩块上的 CPU 标量点积逐位对拍。
use super::Context;
use crate::{Gpu, NN_MATVEC_Q6K, Preference, Q6K_HEAD, Q6K_HEAD_DOT, bytes_of, floats};
use nncoss_core::gguf::{GgmlType, GgufMatrix, Q8KActivation, dot_row_q8k_scalar};

fn open() -> Option<Gpu> {
    match Gpu::new(Preference::Discrete) {
        Ok(gpu) => Some(gpu),
        Err(e) if std::env::var("NNCOSS_GPU_REQUIRED").as_deref() == Ok("1") => panic!("{e}"),
        Err(_) => None,
    }
}

fn fixture(rows: usize, blocks: usize) -> (GgufMatrix, Vec<f32>, Vec<f32>) {
    let mut data = vec![0u8; rows * blocks * 210];
    let mut seed = 0x4df2b761u32;
    for (i, block) in data.chunks_exact_mut(210).enumerate() {
        for byte in &mut block[..208] {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (seed >> 24) as u8;
        }
        let scale = [0x2211u16, 0x9c23, 0x0001, 0x0000, 0x3c00][i % 5];
        block[208..210].copy_from_slice(&scale.to_le_bytes());
    }
    let columns = blocks * 256;
    let x = (0..columns)
        .map(|i| ((i * 37 % 253) as f32 - 126.0) * (i / 256 + 1) as f32 / 47.0)
        .collect();
    let bias = (0..rows).map(|i| (i % 31) as f32 / 13.0).collect();
    (
        GgufMatrix::new(GgmlType::Q6K, rows, columns, data).unwrap(),
        x,
        bias,
    )
}

fn reference(mat: &GgufMatrix, input: &[f32], bias: &[f32]) -> Vec<u32> {
    let mut acts = Q8KActivation::default();
    acts.quantize(input);
    mat.bytes
        .chunks_exact(mat.row_bytes)
        .zip(bias)
        .map(|(row, &b)| (dot_row_q8k_scalar(mat.ty, row, &acts.blocks) + b).to_bits())
        .collect()
}

fn compare(expected: &[u32], output: &[f32]) {
    assert_eq!(expected.len(), output.len());
    for (i, (&a, &b)) in expected.iter().zip(output).enumerate() {
        assert_eq!(a, b.to_bits(), "row {i}: CPU={} GPU={b}", f32::from_bits(a));
    }
}

#[test]
fn large_head_single_token_exact() {
    let Some(mut gpu) = open() else { return };
    // 3 块不能整除每组 16 块，末尾行数也不能整除组宽。
    let (mat, x, bias) = fixture(16_387, 3);
    let expected = reference(&mat, &x, &bias);
    for dot in [false, true] {
        if gpu.set_integer_dot(dot) != dot {
            continue;
        }
        let ctx = Context::new(gpu.clone());
        let weight = ctx.upload_kquant(&mat).unwrap().unwrap();
        let values = ctx.upload(&x).unwrap();
        let extra = ctx.upload(&bias).unwrap();
        let y = ctx
            .quant_linear(&values, &weight, Some(&extra))
            .unwrap()
            .unwrap();
        compare(&expected, &y.download().unwrap());
        let entry = if dot {
            Q6K_HEAD_DOT.entry
        } else {
            Q6K_HEAD.entry
        };
        assert_eq!(ctx.completed_kernels().get(entry), Some(&1));
        let pair = ctx.upload(&x.repeat(2)).unwrap();
        let y = ctx
            .quant_linear(&pair, &weight, Some(&extra))
            .unwrap()
            .unwrap();
        compare(&expected.repeat(2), &y.download().unwrap());
        assert_eq!(ctx.completed_kernels().get(NN_MATVEC_Q6K.entry), Some(&1));
    }
}

// 重放同一组权重与量化激活，计时只含 Vulkan 提交与等待。强制缩小网格 X 以覆盖跨行组号。
fn exercise(gpu: &Gpu, rows: usize, blocks: usize, samples: usize) {
    let (mut mat, x, _) = fixture(rows, blocks);
    let expected = reference(&mat, &x, &vec![0.0; rows]);
    mat.bytes.resize(mat.bytes.len().next_multiple_of(4), 0);
    let weights = gpu.upload(&mat.bytes).unwrap();
    let mut acts = Q8KActivation::default();
    acts.quantize(&x);
    let q: Vec<_> = acts.blocks.iter().flat_map(|b| b.qs).collect();
    let sums: Vec<_> = acts.blocks.iter().flat_map(|b| b.bsums).collect();
    let d: Vec<_> = acts.blocks.iter().map(|b| b.d).collect();
    let qs = gpu.upload(bytes_of(&q)).unwrap();
    let bs = gpu.upload(bytes_of(&sums)).unwrap();
    let sc = gpu.upload(bytes_of(&d)).unwrap();
    let output = gpu.buffer(rows * 4).unwrap();
    let bias = gpu.zeroed(4).unwrap();
    let mut available = gpu.clone();
    for kernel in [NN_MATVEC_Q6K, Q6K_HEAD, Q6K_HEAD_DOT] {
        if kernel.entry == Q6K_HEAD_DOT.entry && !available.set_integer_dot(true) {
            continue;
        }
        let num_groups = rows.div_ceil(16 / blocks);
        let gx = if samples > 1 {
            num_groups.min(65535)
        } else {
            3
        };
        let fast = kernel.entry != NN_MATVEC_Q6K.entry;
        let groups = if fast {
            [gx as u32, num_groups.div_ceil(gx) as u32, 1]
        } else {
            [rows.div_ceil(64) as u32, 1, 1]
        };
        let stride = if fast { gx } else { rows };
        let params = [rows as u32, blocks as u32, 0, stride as u32];
        let args = gpu.upload(bytes_of(&params)).unwrap();
        let pipeline = gpu.cached_pipeline(kernel).unwrap();
        let buffers = [&weights, &qs, &bs, &sc, &output, &bias, &args];
        let recording = gpu
            .record(1, |r| r.dispatch(&pipeline, &buffers, groups))
            .unwrap();
        gpu.run(&recording).unwrap();
        compare(&expected, &floats(&gpu.download(&output).unwrap()));
        if samples > 1 {
            let mut times: Vec<_> = (0..samples).map(|_| gpu.run(&recording).unwrap()).collect();
            times.sort_by(f64::total_cmp);
            let p50 = times[samples / 2];
            eprintln!(
                "{} rows={rows} cols={} n={samples} median={:.4} ms {:.2} GB/s",
                kernel.entry,
                blocks * 256,
                p50 * 1e3,
                mat.bytes.len() as f64 / p50 / 1e9
            );
        }
    }
}

#[test]
fn q6k_head_grid_and_block_edges() {
    let Some(gpu) = open() else { return };
    for blocks in [1, 5, 8, 16] {
        exercise(&gpu, 53, blocks, 1);
    }
}

#[test]
#[ignore = "GPU 输出头核性能对比，约 26 MiB 权重"]
fn q6k_head_throughput() {
    let gpu = open().expect("需要 GPU");
    exercise(&gpu, 16_385, 8, 21);
}

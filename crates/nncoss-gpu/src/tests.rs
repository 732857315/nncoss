use crate::*;

/// 没有 Vulkan 时跳过；设置 NNCOSS_GPU_REQUIRED=1（CI 用 Mesa lavapipe）时改为失败。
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

#[test]
fn vector_add_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    let count = 10_000usize;
    let a: Vec<f32> = (0..count).map(|i| i as f32 * 0.25 - 7.0).collect();
    let b: Vec<f32> = (0..count).map(|i| (i % 77) as f32 * 0.125).collect();
    let buffers = [
        gpu.upload(bytes_of(&a)).unwrap(),
        gpu.upload(bytes_of(&b)).unwrap(),
        gpu.buffer(count * 4).unwrap(),
        gpu.upload(bytes_of(&[count as u32])).unwrap(),
    ];
    let pipeline = gpu.pipeline(VECTOR_ADD).unwrap();
    let references: Vec<&Buffer> = buffers.iter().collect();
    gpu.dispatch(
        &pipeline,
        &references,
        [(count as u32).div_ceil(VECTOR_ADD.threads), 1, 1],
        1,
    )
    .unwrap();
    let out = gpu.download(&buffers[2]).unwrap();
    for (index, chunk) in out.as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_le_bytes(*chunk);
        assert_eq!(
            value.to_bits(),
            (a[index] + b[index]).to_bits(),
            "第 {index} 个"
        );
    }
}

#[test]
fn q8_matvec_matches_the_reference() {
    let Some(gpu) = gpu() else { return };
    // 行数不是 8 的倍数，覆盖最后一组不满的情况。
    let (rows, columns) = (203usize, 320usize);
    let codes: Vec<i8> = (0..rows * columns)
        .map(|i| ((i * 37 + 11) % 255) as i32 as i8)
        .collect();
    let descales: Vec<f32> = (0..rows * columns / 64)
        .map(|i| (i % 13) as f32 * 1e-3 + 1e-4)
        .collect();
    let x: Vec<f32> = (0..columns).map(|i| (i % 19) as f32 * 0.1 - 0.9).collect();
    let matvec = Q8Matvec::new(&gpu, rows, columns, &codes, &descales).unwrap();
    let actual = matvec.run(&x).unwrap();
    let expected = q8_matvec_reference(&codes, &descales, &x, rows, columns);
    let peak = expected
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()));
    for (row, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        // Metal 的快速数学可能把乘加合并，逐位一致只在关闭时成立（见 docs/gpu.md），这里允许舍入误差。
        assert!(
            (actual - expected).abs() <= peak * 1e-5,
            "第 {row} 行：{actual} 与 {expected}"
        );
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// nncoss-llm 的 `ops::exp`（照抄，用来核对 GPU 上的移植）。
fn cpu_exp(value: f32) -> f32 {
    use std::f32::consts::LOG2_E;
    const LN2_HIGH: f32 = 0.693_359_4;
    const LN2_LOW: f32 = -2.121_944_4e-4;
    let clamped = value.clamp(-87.0, 88.0);
    let clamped = if value.is_nan() { -87.0 } else { clamped };
    let exponent = (clamped * LOG2_E).round_ties_even();
    let reduced = clamped - exponent * LN2_HIGH - exponent * LN2_LOW;
    let mut series = 1.987_569_1e-4_f32;
    series = series * reduced + 1.398_199_9e-3;
    series = series * reduced + 8.333_452e-3;
    series = series * reduced + 4.166_579_6e-2;
    series = series * reduced + 1.666_666_5e-1;
    series = series * reduced + 5.0e-1;
    let result = series * (reduced * reduced) + reduced + 1.0;
    let power = f32::from_bits(((exponent as i32 + 127) as u32) << 23);
    result * power + value * 0.0
}

fn cpu_f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let magnitude = match exponent {
        0 => (mantissa as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        0x1f if mantissa == 0 => 0x7f80_0000,
        0x1f => 0x7fc0_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

fn cpu_f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = bits & 0x7f80_0000;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0x7f80_0000 {
        let quiet = if mantissa == 0 { 0 } else { 0x0200 };
        return (sign | 0x7c00 | quiet | (mantissa >> 13)) as u16;
    }
    let half_exponent = (exponent >> 23) as i32 - 127 + 15;
    if half_exponent >= 0x1f {
        return (sign | 0x7c00) as u16;
    }
    if half_exponent <= 0 {
        if 14 - half_exponent > 24 {
            return sign as u16;
        }
        let mantissa = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        let mut half = mantissa >> shift;
        let round = 1 << (shift - 1);
        if mantissa & round != 0 && mantissa & (3 * round - 1) != 0 {
            half += 1;
        }
        return (sign | half) as u16;
    }
    let half = sign | ((half_exponent as u32) << 10) | (mantissa >> 13);
    let round = 0x1000;
    if mantissa & round != 0 && mantissa & (3 * round - 1) != 0 {
        (half + 1) as u16
    } else {
        half as u16
    }
}

#[test]
fn device_math_matches_the_cpu_bit_for_bit() {
    let Some(gpu) = gpu() else { return };
    check_device_math(&gpu);
}

/// 设备的除法或开方不是正确舍入时用的整数修正：在任何设备上都强制启用，并让设备的近似值再偏
/// 几个 ULP，结果都必须与 CPU 相同。
#[test]
fn corrected_division_and_square_root_match_the_cpu_bit_for_bit() {
    let Some(mut gpu) = gpu() else { return };
    for offset in [0, 2, -2] {
        eprintln!("近似值偏移 {offset} ULP");
        gpu.force_corrected_rounding(offset);
        check_device_math(&gpu);
    }
}

#[test]
fn approximate_precision_changes_no_kernel() {
    if gpu().is_none() {
        return;
    }
    let gpu = Gpu::with_precision(Preference::Discrete, Precision::Approximate).unwrap();
    assert!(!gpu.exact() && !gpu.corrects_rounding());
}

fn check_device_math(gpu: &Gpu) {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // 一半是任意位模式（含次正规数与极值），一半是推理中常见的量级。
    let count = 1 << 20;
    let mut a = Vec::with_capacity(count);
    let mut b = Vec::with_capacity(count);
    for index in 0..count {
        let (x, y) = if index % 2 == 0 {
            (f32::from_bits(next() as u32), f32::from_bits(next() as u32))
        } else {
            let scale = [1e-6_f32, 1e-3, 1.0, 30.0, 1e4][index / 2 % 5];
            (
                ((next() % 2_000_001) as f32 / 1e6 - 1.0) * scale,
                ((next() % 2_000_000) as f32 / 1e6 + 1e-6) * scale,
            )
        };
        a.push(x);
        b.push(y);
    }
    let buffers = [
        gpu.upload(bytes_of(&a)).unwrap(),
        gpu.upload(bytes_of(&b)).unwrap(),
        gpu.buffer(count * 12 * 4).unwrap(),
        gpu.upload(bytes_of(&[count as u32])).unwrap(),
    ];
    let pipeline = gpu.pipeline(PROBE_MATH).unwrap();
    let references: Vec<&Buffer> = buffers.iter().collect();
    gpu.dispatch(
        &pipeline,
        &references,
        [(count as u32).div_ceil(64), 1, 1],
        1,
    )
    .unwrap();
    let out = floats(&gpu.download(&buffers[2]).unwrap());
    let names = [
        "a/b", "sqrt", "1/a", "exp", "silu", "round", "f16", "half.lo", "half.hi", "127/a",
        "a*b+a", "max",
    ];
    let mut mismatches = [0usize; 12];
    let mut subnormals = [0usize; 12];
    let mut examples: Vec<String> = Vec::new();
    for index in 0..count {
        let (x, y) = (a[index], b[index]);
        let expected = [
            x / y,
            x.abs().sqrt(),
            1.0 / x,
            cpu_exp(x),
            x / (1.0 + cpu_exp(-x)),
            x.round(),
            f32::from_bits(u32::from(cpu_f32_to_f16(x))),
            cpu_f16_to_f32(x.to_bits() as u16),
            cpu_f16_to_f32((x.to_bits() >> 16) as u16),
            127.0 / x,
            x * y + x,
            x.max(y),
        ];
        // GPU 把次正规数当作零（输入、中间结果与结果都是），只核对不涉及次正规数的情况。
        let subnormal = |value: f32| value != 0.0 && !value.is_normal() && value.is_finite();
        let involved = subnormal(x) || subnormal(y) || subnormal(x * y);
        for (slot, expected) in expected.iter().enumerate() {
            let actual = out[index * 12 + slot];
            let same =
                actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan());
            if !same && (involved || subnormal(*expected)) {
                subnormals[slot] += 1;
                continue;
            }
            // exp 与 SiLU 的输入为 NaN 或无穷大时不比较：推理中不会出现；lavapipe 把 `x × 0` 当作 0，
            // exp(NaN) 不是 NaN。
            if [3, 4].contains(&slot) && !x.is_finite() {
                continue;
            }
            if !same {
                mismatches[slot] += 1;
                if examples.len() < 12 {
                    examples.push(format!(
                        "{} x={x:e} ({:#010x}) y={y:e}: GPU {actual:e} ({:#010x})，CPU {expected:e} ({:#010x})",
                        names[slot], x.to_bits(), actual.to_bits(), expected.to_bits()
                    ));
                }
            }
        }
    }
    let report: Vec<String> = names
        .iter()
        .zip(mismatches)
        .map(|(name, count)| format!("{name}={count}"))
        .collect();
    eprintln!("逐位不同：{}", report.join(" "));
    eprintln!("只因次正规数不同（不计）：{subnormals:?}");
    for example in &examples {
        eprintln!("  {example}");
    }
    // 除法、开方、取整、f16 转换与 max 在任何设备上都必须相同；exp、silu、乘加在 bit_exact 的设备上相同。
    for (slot, count) in mismatches.iter().enumerate() {
        if [3, 4, 10].contains(&slot) && !gpu.bit_exact() {
            continue;
        }
        assert_eq!(*count, 0, "{} 有 {count} 个结果与 CPU 不同", names[slot]);
    }
}

/// 子组的实际大小由各线程编号之和推出：MoltenVK 在 AMD 上报告 32，实际是 64。
/// 内核因此不依赖报告的大小，跨线程的归约都经共享内存。
#[test]
fn subgroups_report_their_layout() {
    let Some(gpu) = gpu() else { return };
    let out = gpu.buffer(64 * 4 * 4).unwrap();
    let pipeline = gpu.pipeline(PROBE_SUBGROUP).unwrap();
    gpu.dispatch(&pipeline, &[&out], [1, 1, 1], 1).unwrap();
    let words = words(&gpu.download(&out).unwrap());
    let reported = words[1];
    let sum = words[2];
    let actual = (1..=64u32)
        .find(|size| size * (size - 1) / 2 == sum)
        .unwrap();
    eprintln!("子组：报告 {reported}，实际 {actual}");
    for thread in 0..64 {
        let (lane, local) = (words[thread * 4], words[thread * 4 + 3]);
        assert_eq!(local as usize, thread);
        assert_eq!(lane, local % actual);
        assert_eq!(words[thread * 4 + 2], sum);
    }
}

#[test]
fn q8_matvec_rejects_unsupported_shapes() {
    let Some(gpu) = gpu() else { return };
    assert!(Q8Matvec::new(&gpu, 4, 100, &[0; 400], &[0.0; 4]).is_err());
    assert!(Q8Matvec::new(&gpu, 4, 2048, &[0; 8192], &[0.0; 128]).is_err());
}

#[test]
fn hybrid_runners_match_cpu_bit_exact() {
    let Some(gpu) = gpu() else { return };
    let (rows, cols) = (195usize, 128usize);
    let raw: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 23 + 7) % 53) as f32 - 26.0) * 0.04)
        .collect();
    let bias: Vec<f32> = (0..rows).map(|i| (i % 11) as f32 * 0.05 - 0.25).collect();

    // 1. Q4 行切片异步运行器
    let q4 = match nncoss_core::Weight::quantize_q4(&raw, rows, cols).unwrap() {
        nncoss_core::Weight::Q4(m) => m,
        _ => unreachable!(),
    };
    let cpu_q4 = nncoss_core::q4::linear(
        &nncoss_core::Weight::Q4(q4.clone()),
        rows,
        cols,
        &x,
        Some(&bias),
    );
    let runner_q4 = nn::GpuMatvecRunner::from_q4_rows(&gpu, &q4, 64..rows, Some(&bias)).unwrap();
    let mut gpu_q4 = vec![0.0_f32; rows - 64];
    runner_q4
        .launch_async(&x)
        .unwrap()
        .collect(&mut gpu_q4)
        .unwrap();
    for (i, (&c, &g)) in cpu_q4[64..].iter().zip(&gpu_q4).enumerate() {
        if gpu.bit_exact() {
            assert_eq!(c.to_bits(), g.to_bits(), "Q4 runner[{i}]: cpu={c} gpu={g}");
        } else {
            assert!((c - g).abs() <= 1e-4, "Q4 runner[{i}]: cpu={c} gpu={g}");
        }
    }

    // 2. Q8(32) 与 Q8(64) 行切片异步运行器
    for block in [32usize, 64] {
        let q8 = match nncoss_core::Weight::quantize_q8(&raw, rows, cols, block).unwrap() {
            nncoss_core::Weight::Q8(m) => m,
            _ => unreachable!(),
        };
        let cpu_q8 = nncoss_core::q4::linear(
            &nncoss_core::Weight::Q8(q8.clone()),
            rows,
            cols,
            &x,
            Some(&bias),
        );
        let runner_q8 =
            nn::GpuMatvecRunner::from_q8_rows(&gpu, &q8, 64..rows, Some(&bias)).unwrap();
        let mut gpu_q8 = vec![0.0_f32; rows - 64];
        runner_q8
            .launch_async(&x)
            .unwrap()
            .collect(&mut gpu_q8)
            .unwrap();
        for (i, (&c, &g)) in cpu_q8[64..].iter().zip(&gpu_q8).enumerate() {
            if gpu.bit_exact() {
                assert_eq!(
                    c.to_bits(),
                    g.to_bits(),
                    "Q8({block}) runner[{i}]: cpu={c} gpu={g}"
                );
            } else {
                assert!(
                    (c - g).abs() <= 1e-4,
                    "Q8({block}) runner[{i}]: cpu={c} gpu={g}"
                );
            }
        }
    }

    // 3. GpuSwiGluRunner(Q8(32)) 端到端异步 MLP
    let (h, inter) = (128usize, 64usize);
    let gate_up_raw: Vec<f32> = (0..2 * inter * h)
        .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02)
        .collect();
    let down_raw: Vec<f32> = (0..h * inter)
        .map(|i| (((i * 41 + 9) % 79) as f32 - 39.0) * 0.02)
        .collect();
    let gate_q8 =
        match nncoss_core::Weight::quantize_q8(&gate_up_raw[..inter * h], inter, h, 32).unwrap() {
            nncoss_core::Weight::Q8(m) => m,
            _ => unreachable!(),
        };
    let up_q8 =
        match nncoss_core::Weight::quantize_q8(&gate_up_raw[inter * h..], inter, h, 32).unwrap() {
            nncoss_core::Weight::Q8(m) => m,
            _ => unreachable!(),
        };
    let gu_q8 = match nncoss_core::Weight::quantize_q8(&gate_up_raw, 2 * inter, h, 32).unwrap() {
        nncoss_core::Weight::Q8(m) => m,
        _ => unreachable!(),
    };
    let dn_q8 = match nncoss_core::Weight::quantize_q8(&down_raw, h, inter, 32).unwrap() {
        nncoss_core::Weight::Q8(m) => m,
        _ => unreachable!(),
    };
    let gate_cpu = nncoss_core::q4::linear(&nncoss_core::Weight::Q8(gate_q8), inter, h, &x, None);
    let up_cpu = nncoss_core::q4::linear(&nncoss_core::Weight::Q8(up_q8), inter, h, &x, None);
    let mut mid = gate_cpu;
    for (g, &u) in mid.iter_mut().zip(&up_cpu) {
        *g = (*g / (1.0 + cpu_exp(-*g))) * u;
    }
    let expected = nncoss_core::q4::linear(
        &nncoss_core::Weight::Q8(dn_q8.clone()),
        h,
        inter,
        &mid,
        None,
    );

    let (gu_codes, gu_desc) = gu_q8.row_major();
    let (dn_codes, dn_desc) = dn_q8.row_major();
    let swiglu = nn::GpuSwiGluRunner::from_q8_raw(
        &gpu, &gu_codes, &gu_desc, &dn_codes, &dn_desc, h, inter, 32,
    )
    .unwrap();
    let mut actual = vec![0.0_f32; h];
    swiglu
        .launch_async(&x)
        .unwrap()
        .collect(&mut actual)
        .unwrap();
    for (i, (&c, &g)) in expected.iter().zip(&actual).enumerate() {
        if gpu.bit_exact() {
            assert_eq!(c.to_bits(), g.to_bits(), "SwiGLU[{i}]: cpu={c} gpu={g}");
        } else {
            assert!((c - g).abs() <= 1e-4, "SwiGLU[{i}]: cpu={c} gpu={g}");
        }
    }
}

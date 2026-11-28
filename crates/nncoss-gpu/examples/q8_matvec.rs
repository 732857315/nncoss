//! INT8 矩阵乘向量的速度与正确性：Qwen3-0.6B 的 FFN（3072×1024）与 LM Head（151936×1024）。
//!
//! 用法：cargo run --release -p nncoss-gpu --example q8_matvec [discrete|integrated]
//! macOS 上的环境变量见 docs/gpu.md。

use nncoss_gpu::{Gpu, Preference, Q8Matvec, q8_matvec_reference};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let preference = match std::env::args().nth(1).as_deref() {
        Some("integrated") => Preference::Integrated,
        _ => Preference::Discrete,
    };
    let gpu = Gpu::new(preference)?;
    println!("GPU：{}", gpu.name());
    for (label, rows) in [
        ("FFN 3072×1024", 3072usize),
        ("LM Head 151936×1024", 151_936),
    ] {
        let columns = 1024usize;
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ rows as u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let codes: Vec<i8> = (0..rows * columns).map(|_| next() as i8).collect();
        let descales: Vec<f32> = (0..rows * columns / 64)
            .map(|_| (next() % 1000) as f32 * 1e-5 + 1e-4)
            .collect();
        let x: Vec<f32> = (0..columns)
            .map(|i| ((i * 7919 % 2001) as f32 - 1000.0) * 1e-3)
            .collect();
        let matvec = Q8Matvec::new(&gpu, rows, columns, &codes, &descales)?;
        let actual = matvec.run(&x)?;
        let expected = q8_matvec_reference(&codes, &descales, &x, rows, columns);
        let same = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() == b.to_bits())
            .count();
        let peak = expected
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        let error = actual
            .iter()
            .zip(&expected)
            .fold(0.0f32, |error, (a, b)| error.max((a - b).abs()))
            / peak;
        let repeat = if rows > 100_000 { 100 } else { 1000 };
        // macOS 会给闲置的独立显卡降频，先跑一轮让它升到高频。
        matvec.time(repeat)?;
        let seconds = matvec.time(repeat)?;
        println!(
            "  {label}：{:.3} ms，权重 {:.1} GB/s，最大相对误差 {error:.2e}，逐位相同 {same}/{rows}",
            seconds * 1e3,
            matvec.weight_bytes() as f64 / seconds / 1e9,
        );
    }
    Ok(())
}

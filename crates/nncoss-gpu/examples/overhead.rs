//! 每次调度的固定开销：同一个极小的内核录制 N 次，有无内存屏障各测一次。
//! 用法：cargo run --release -p nncoss-gpu --example overhead [discrete|integrated]

use nncoss_gpu::{Gpu, Preference, VECTOR_ADD, bytes_of};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let preference = match std::env::args().nth(1).as_deref() {
        Some("integrated") => Preference::Integrated,
        _ => Preference::Discrete,
    };
    let gpu = Gpu::new(preference)?;
    println!("GPU：{}", gpu.name());
    let count = 64usize;
    let a = gpu.upload(bytes_of(&vec![1.0f32; count]))?;
    let b = gpu.upload(bytes_of(&vec![2.0f32; count]))?;
    let out = gpu.buffer(count * 4)?;
    let params = gpu.upload(bytes_of(&[count as u32]))?;
    let pipeline = gpu.pipeline(VECTOR_ADD)?;
    for dispatches in [1usize, 100, 300] {
        for ordered in [true, false] {
            let recording = gpu.record(dispatches, |r| {
                for _ in 0..dispatches {
                    if ordered {
                        r.dispatch(&pipeline, &[&a, &b, &out, &params], [1, 1, 1])?;
                    } else {
                        r.dispatch_unordered(&pipeline, &[&a, &b, &out, &params], [1, 1, 1])?;
                    }
                }
                Ok(())
            })?;
            gpu.run(&recording)?;
            let mut best = f64::INFINITY;
            for _ in 0..20 {
                best = best.min(gpu.run(&recording)?);
            }
            println!(
                "{dispatches:4} 次调度，{}：{:8.3} ms，每次 {:6.1} µs",
                if ordered {
                    "每次之后加屏障"
                } else {
                    "不加屏障    "
                },
                best * 1e3,
                best * 1e6 / dispatches as f64
            );
        }
    }
    Ok(())
}

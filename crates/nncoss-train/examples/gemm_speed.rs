//! 训练用矩阵乘的速度：0.6B 模型的几种典型形状（前向、对输入与对权重的反向）。
//! cargo run --release -p nncoss-train --example gemm_speed

use std::time::Instant;

use nncoss_train::gemm::{backward_input, backward_weight, forward};

fn main() {
    let rows = 512;
    for (name, inputs, outputs) in [
        ("q/o 2048×1024", 1024, 2048),
        ("gate/up 3072×1024", 1024, 3072),
        ("down 1024×3072", 3072, 1024),
    ] {
        let x = vec![0.5f32; rows * inputs];
        let w = vec![0.25f32; outputs * inputs];
        let dy = vec![0.125f32; rows * outputs];
        let mut y = vec![0.0; rows * outputs];
        let mut dx = vec![0.0; rows * inputs];
        let mut dw = vec![0.0; outputs * inputs];
        let flops = 2.0 * (rows * inputs * outputs) as f64;
        for (kind, run) in [
            (
                "前向",
                &mut (|| forward(&x, &w, rows, inputs, outputs, &mut y, false))
                    as &mut dyn FnMut(),
            ),
            ("dX", &mut || {
                backward_input(&dy, &w, rows, outputs, inputs, &mut dx, false)
            }),
            ("dW", &mut || {
                backward_weight(&dy, &x, rows, outputs, inputs, &mut dw, true)
            }),
        ] {
            run();
            let started = Instant::now();
            let repeats = 10;
            for _ in 0..repeats {
                run();
            }
            let seconds = started.elapsed().as_secs_f64() / repeats as f64;
            println!("{name:>18} {kind:>4}: {:.1} GFLOPS", flops / seconds / 1e9);
        }
    }
}

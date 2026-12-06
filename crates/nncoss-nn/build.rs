//! `cfg(nncoss_gpu)`：目标平台可以用 GPU（Vulkan）时为真。wasm32 上没有 GPU，nncoss-gpu 不参与编译，
//! 各种层只在 CPU 上运行。

fn main() {
    println!("cargo:rustc-check-cfg=cfg(nncoss_gpu)");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("wasm32") {
        println!("cargo:rustc-cfg=nncoss_gpu");
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(nncoss_gpu)");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("wasm32") {
        println!("cargo:rustc-cfg=nncoss_gpu");
    }
}

//! 命令行：
//!
//! - `nncoss-gpuc build [--check | 内核名…]`：编译全部或指定 SPIR-V 内核并校验／更新 `manifest.json`；
//! - `nncoss-gpuc kernel <rustc 的 .ll> <内核名> <每组线程数> <输出.ll>`：opt 之前的改写；
//! - `nncoss-gpuc shared <opt 之后的 .ll> <输出.ll>`：opt 之后改写共享内存访问；
//! - `nncoss-gpuc merges <llc 输出的 .spv> <输出.spv>`：把合并指令移到分支之前；
//! - `nncoss-gpuc wasm <输入.wasm> <输出.ll>`：把标量数值核 WebAssembly 二进制编译为 LLVM IR。
//!
//! `nncoss_gpuc::forbid_contraction` 给浮点乘、加、减加上 NoContraction，`nncoss_gpuc::correct_rounding` 把
//! 除法与开方换成正确舍入的实现；两者都由 nncoss-gpu 在运行时按设备决定是否使用（见 docs/gpu.md）。

mod build;

use std::process::ExitCode;

fn run(arguments: &[String]) -> Result<(), String> {
    let read =
        |path: &str| std::fs::read_to_string(path).map_err(|error| format!("读取 {path}：{error}"));
    let write = |path: &str, text: String| {
        std::fs::write(path, text).map_err(|error| format!("写入 {path}：{error}"))
    };
    match arguments {
        [command, rest @ ..] if command == "build" => build::run(rest),
        [command, input, kernel, threads, output] if command == "kernel" => {
            let threads = threads.parse().map_err(|_| format!("每组线程数无效：{threads}"))?;
            write(output, nncoss_gpuc::lower_kernel(&read(input)?, kernel, threads)?)
        }
        [command, input, output] if command == "shared" => write(output, nncoss_gpuc::lower_shared(&read(input)?)?),
        [command, input, output] if command == "merges" => {
            let bytes = std::fs::read(input).map_err(|error| format!("读取 {input}：{error}"))?;
            let (chunks, remainder) = bytes.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(format!("SPIR-V 文件 {input} 长度 {} 不是 4 的倍数", bytes.len()));
            }
            let words: Vec<u32> = chunks.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect();
            let fixed: Vec<u8> = nncoss_gpuc::fix_merges(&words)?
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            std::fs::write(output, fixed).map_err(|error| format!("写入 {output}：{error}"))
        }
        [command, input, output] if command == "wasm" => {
            let bytes = std::fs::read(input).map_err(|error| format!("读取 {input}：{error}"))?;
            write(output, nncoss_gpuc::lower_wasm(&bytes)?)
        }
        _ => Err("用法：nncoss-gpuc build [--check | 内核名…]\n      nncoss-gpuc kernel <输入.ll> <内核名> <每组线程数> <输出.ll>\n      nncoss-gpuc shared <输入.ll> <输出.ll>\n      nncoss-gpuc merges <输入.spv> <输出.spv>\n      nncoss-gpuc wasm <输入.wasm> <输出.ll>".into()),
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("nncoss-gpuc：{message}");
            ExitCode::FAILURE
        }
    }
}

//! 命令行：
//!
//! - `nncoss-gpuc kernel <rustc 的 .ll> <内核名> <每组线程数> <输出.ll>`：opt 之前的改写；
//! - `nncoss-gpuc shared <opt 之后的 .ll> <输出.ll>`：opt 之后改写共享内存访问。
//!
//! 完整流程见 tools/build_gpu_kernels.py。

use std::process::ExitCode;

fn run(arguments: &[String]) -> Result<(), String> {
    let read =
        |path: &str| std::fs::read_to_string(path).map_err(|error| format!("读取 {path}：{error}"));
    let write = |path: &str, text: String| {
        std::fs::write(path, text).map_err(|error| format!("写入 {path}：{error}"))
    };
    match arguments {
        [command, input, kernel, threads, output] if command == "kernel" => {
            let threads = threads.parse().map_err(|_| format!("每组线程数无效：{threads}"))?;
            write(output, nncoss_gpuc::lower_kernel(&read(input)?, kernel, threads)?)
        }
        [command, input, output] if command == "shared" => write(output, nncoss_gpuc::lower_shared(&read(input)?)?),
        _ => Err("用法：nncoss-gpuc kernel <输入.ll> <内核名> <每组线程数> <输出.ll>\n      nncoss-gpuc shared <输入.ll> <输出.ll>".into()),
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

//! nncoss-chat：命令行对话（同 `nncoss chat`，见 [`nncoss_chat::cli`]）。

fn main() -> std::process::ExitCode {
    nncoss_chat::cli::main(std::env::args().skip(1).collect())
}

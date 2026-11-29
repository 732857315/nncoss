//! nncoss-tui：全屏的终端对话界面（同 `nncoss tui`，见 [`nncoss_chat::tui`]）。

fn main() -> std::process::ExitCode {
    nncoss_chat::tui::main(std::env::args().skip(1).collect())
}

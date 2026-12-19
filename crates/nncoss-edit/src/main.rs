fn main() -> std::process::ExitCode {
    nncoss_edit::cli::main(std::env::args().skip(1).collect())
}

fn main() {
    if let Err(error) = nncoss_web::run_from_args(std::env::args().skip(1)) {
        eprintln!("nncoss-web：{error}");
        std::process::exit(2);
    }
}

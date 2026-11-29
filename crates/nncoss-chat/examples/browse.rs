//! 用浏览器工具打开一个网址，把 HTML 写到文件（调试搜索结果页的解析用）。
//! 用法：cargo run -p nncoss-chat --example browse -- <网址> <输出文件>

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [url, output] = arguments.as_slice() else {
        eprintln!("用法：browse <网址> <输出文件>");
        std::process::exit(2);
    };
    let mut browser = nncoss_chat::browser::Browser::launch().expect("启动浏览器");
    let page = browser
        .fetch(url, std::time::Duration::from_secs(15))
        .expect("打开网页");
    std::fs::write(output, &page.html).expect("写文件");
    println!(
        "{} → {}，{} 字节，要求验证：{}",
        url,
        page.url,
        page.html.len(),
        nncoss_chat::browser::needs_verification(&page)
    );
}

//! Two read-only MediaWiki queries. Remote strings never become request parameters.
#[cfg(not(target_arch = "wasm32"))]
use nncoss_chat::search::Searcher;
use serde::Deserialize;

const LINKS: usize = 48;

#[derive(Debug)]
pub struct Article {
    pub id: u64,
    pub title: String,
    pub text: String,
    pub links: Vec<(u64, String)>,
}

#[derive(Deserialize)]
struct Response {
    query: Option<Query>,
    error: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Query {
    pages: Vec<Page>,
}

#[derive(Deserialize)]
struct Page {
    pageid: Option<u64>,
    ns: i32,
    title: String,
    extract: Option<String>,
    #[serde(default)]
    missing: bool,
    #[serde(default)]
    redirect: bool,
    #[serde(default)]
    invalid: bool,
}

impl Page {
    fn id(&self) -> Option<u64> {
        if self.ns != 0
            || self.missing
            || self.redirect
            || self.invalid
            || self.title.trim().is_empty()
            || self.title.len() > 255
            || self.title.chars().any(char::is_control)
        {
            return None;
        }
        self.pageid.filter(|&id| id != 0)
    }
}

fn pages(body: &str, limit: usize) -> Result<Vec<Page>, String> {
    if body.len() > 128 * 1024 {
        return Err("百科响应超限".into());
    }
    let response: Response = serde_json::from_str(body).map_err(|_| "百科响应格式无效")?;
    if response.error.is_some() {
        return Err("百科接口暂时无法提供资料".into());
    }
    let pages = response.query.ok_or("百科缺少查询结果")?.pages;
    if pages.is_empty() || pages.len() > limit {
        return Err("百科页数异常".into());
    }
    Ok(pages)
}

#[cfg(target_arch = "wasm32")]
pub fn fetch(_: bool, _: u64) -> Result<Article, String> {
    Err("联网读取需要原生宿主".into())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn fetch(english: bool, page_id: u64) -> Result<Article, String> {
    let client = Searcher::with_http();
    request(english, page_id, |url| client.public_json(url))
}

fn request(
    english: bool,
    page_id: u64,
    mut get: impl FnMut(&str) -> Result<String, String>,
) -> Result<Article, String> {
    let lang = if english { "en" } else { "zh" };
    let base = format!(
        "https://{lang}.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&maxlag=5"
    );
    // Resolve the fixed simplified title 语言 to its canonical article 語言 inside the API.
    // This does not enable HTTP redirects.
    let selector = match (page_id, english) {
        (0, false) => "redirects=1&titles=%E8%AF%AD%E8%A8%80".to_owned(),
        (0, true) => "redirects=1&titles=Conversation".to_owned(),
        _ => format!("pageids={page_id}"),
    };
    let url = format!("{base}&prop=extracts&exintro=1&explaintext=1&exchars=1000&{selector}");
    let page = pages(&get(&url)?, 1)?.pop().ok_or("百科缺少正文")?;
    let id = page.id().ok_or("百科主条目无效")?;
    if page_id != 0 && page_id != id {
        return Err("百科条目编号不匹配".into());
    }
    let text = page.extract.as_deref().unwrap_or_default().trim();
    if text.is_empty()
        || text.chars().count() > 1200
        || text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        return Err("百科简介缺失或无效".into());
    }
    // prop=links only returns titles. generator=links exposes the target page IDs.
    // Chinese articles can start with long runs of uncreated, Latin-script titles.
    let order = if english { "" } else { "&gpldir=descending" };
    let url = format!(
        "{base}&generator=links&gplnamespace=0&gpllimit={LINKS}{order}&prop=info&pageids={id}"
    );
    let mut links = Vec::new();
    for target in pages(&get(&url)?, LINKS)? {
        if let Some(next) = target.id()
            && next != id
            && !links.iter().any(|(seen, _)| *seen == next)
        {
            links.push((next, target.title));
        }
    }
    if links.is_empty() {
        return Err("百科条目无可用主空间链接".into());
    }
    Ok(Article {
        id,
        title: page.title,
        text: text.to_owned(),
        links,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn response(pages: serde_json::Value) -> String {
        json!({"query":{"pages":pages}}).to_string()
    }

    #[test]
    fn only_numeric_ids_or_fixed_entry_points_enter_the_url() {
        for (english, page_id, selector) in [
            (true, 0, "redirects=1&titles=Conversation"),
            (false, 0, "redirects=1&titles=%E8%AF%AD%E8%A8%80"),
            (true, 9, "pageids=9"),
        ] {
            let lang = if english { "en" } else { "zh" };
            let mut urls = Vec::new();
            let article = request(english, page_id, |url| {
                urls.push(url.to_owned());
                assert!(url.starts_with(&format!("https://{lang}.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&maxlag=5&")));
                assert!(!url.contains("untrusted"));
                if urls.len() == 1 {
                    assert!(url.ends_with(&format!("prop=extracts&exintro=1&explaintext=1&exchars=1000&{selector}")));
                    Ok(response(json!([{"pageid":9,"ns":0,"title":"untrusted&titles=X","extract":" A. B. "}])))
                } else {
                    assert!(url.contains("generator=links&gplnamespace=0&gpllimit=48&"));
                    assert_eq!(url.contains("&gpldir=descending&"), !english);
                    assert!(url.ends_with("&prop=info&pageids=9"));
                    Ok(response(json!([
                        {"ns":0,"title":"missing","missing":true},
                        {"ns":1,"title":"talk","pageid":8},
                        {"ns":0,"title":"redirect","pageid":7,"redirect":true},
                        {"ns":0,"title":"self","pageid":9},
                        {"ns":0,"title":"valid","pageid":6},
                        {"ns":0,"title":"duplicate","pageid":6}
                    ])))
                }
            }).unwrap();
            assert_eq!(urls.len(), 2);
            assert_eq!(article.id, 9);
            assert_eq!(article.text, "A. B.");
            assert_eq!(article.links, [(6, "valid".to_owned())]);
        }
    }

    #[test]
    fn reject_invalid_source_before_requesting_links() {
        for body in [
            "<html>".to_owned(),
            json!({"error":{"code":"maxlag"}}).to_string(),
            response(json!([])),
            response(json!([{"pageid":41,"ns":0,"title":"Wrong ID","extract":"A."}])),
            response(json!([{"pageid":42,"ns":1,"title":"Talk","extract":"A."}])),
            response(json!([{"pageid":42,"ns":0,"title":"Blank","extract":" "} ])),
            response(json!([{"pageid":42,"ns":0,"title":"Large","extract":"x".repeat(1201)}])),
        ] {
            let mut count = 0;
            assert!(
                request(true, 42, |_| {
                    count += 1;
                    Ok(body.clone())
                })
                .is_err()
            );
            assert_eq!(count, 1);
        }
    }

    #[test]
    fn reject_linkless_articles_and_oversized_results() {
        assert!(
            request(false, 1, |url| {
                if url.contains("generator=") {
                    Ok(response(json!([{"ns":0,"title":"Missing","missing":true}])))
                } else {
                    Ok(response(
                        json!([{"pageid":1,"ns":0,"title":"页","extract":"正文。"}]),
                    ))
                }
            })
            .is_err()
        );
        assert!(pages(&" ".repeat(128 * 1024 + 1), LINKS).is_err());
    }
}

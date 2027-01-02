use nncoss_encoder::{Brain, explorations, load_task};
use nncoss_nn::{
    Source,
    task::{Options, Task},
};
use serde_json::json;
use std::path::Path;

fn open() -> Box<dyn Task> {
    let src = Source::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("preset")).unwrap();
    load_task(&src, &Options::default()).unwrap()
}

#[test]
fn no_builtin_answers_and_context_is_external() {
    let m = open();
    let req = json!({"chat":"你好"});
    assert_eq!(m.run(&req, &[]).unwrap().json["status"], "abstain");
    let bytes = serde_json::to_vec(&json!([["你好", "春天到了。"]])).unwrap();
    let out = m.run(&json!({"chat":"ni3 hao3"}), &bytes).unwrap().json;
    assert_eq!(out["reply"], out["pronunciation"]["output"]);
    assert_eq!(out["reply"], "chun1 tian1 dao4 le5");
    assert_eq!(m.run(&req, &[]).unwrap().json["reply"], "");
    assert!(
        m.run(&json!({"chat":"test","brain":{"cells":[]}}), &[])
            .is_err()
    );
    assert!(m.run(&json!({"chat":"test","verify":true}), &[]).is_err());
    assert!(m.run(&req, br#"[["oops"]]"#).is_err());
}

#[test]
fn novel_bidirectional_projection_from_two_turns() {
    let m = open();
    let book = serde_json::to_vec(&json!([
        [
            "我把帽子放在柜子里。",
            "我还带了雨伞。",
            "复述一下。",
            "你把帽子放在柜子里，还带了雨伞。"
        ],
        ["I bought an orange.", "Who gets the orange?"]
    ]))
    .unwrap();
    let mut context = json!({});
    let mut ask = |s: &str| {
        let o = m
            .run(&json!({"chat":s,"context":context}), &book)
            .unwrap()
            .json;
        context = o["context"].clone();
        o["reply"].as_str().unwrap().to_owned()
    };
    assert_eq!(ask("复述一下。"), "");
    ask("我把围巾放在书包里。");
    ask("我还带了水壶。");
    assert_eq!(ask("复述一下。"), "你把围巾放在书包里，还带了水壶。");
    assert_eq!(
        ask("I bought an electric piano."),
        "Who gets the electric piano?"
    );
}

#[test]
fn preference_changes_a_held_out_ranking_without_new_text() {
    let m = open();
    let book = serde_json::to_vec(&json!([
        ["我今天有点累。", "歇会儿吗？"],
        ["我今天有点高兴。", "有什么好消息？"]
    ]))
    .unwrap();
    let mut b = Brain::default();
    let ask = |b: &Brain, s: &str| m.run(&json!({"chat":s,"brain":b}), &book).unwrap().json;
    let probe = "我今天有点累可我很高兴。";
    let old = ask(&b, probe);
    let r = ask(&b, "我今天有点累但也很高兴。");
    let row = |i: usize| serde_json::from_value(r["choices"][i]["row"].clone()).unwrap();
    b.prefer(row(1), row(0)).unwrap();
    assert!(b.reflect().unwrap().is_some());
    assert_eq!(old["reply"], "歇会儿吗？");
    assert_eq!(ask(&b, probe)["reply"], "有什么好消息？");
    assert_eq!(ask(&b, "我今天有点累。")["reply"], "歇会儿吗？");
    assert!(!serde_json::to_string(&b).unwrap().contains("今天"));
}

#[test]
fn creates_unseen_probes_from_the_available_material() {
    let records: Vec<Vec<String>> = serde_json::from_value::<Vec<Vec<String>>>(json!([
        ["我喜欢看海。", "好。"],
        ["她喜欢喝茶。", "是吗？"]
    ]))
    .unwrap();
    let p = explorations(&records).unwrap();
    assert!(p.contains(&"我喜欢喝茶。".to_string()));
    assert!(p.contains(&"她喜欢看海。".to_string()));
    assert!(p.iter().all(|s| !records.iter().flatten().any(|q| s == q)));
}

#[test]
fn replay_uses_observed_corrections_and_keeps_unmarked_alternatives() {
    let m = open();
    let mut records = json!([
        ["我叫小雨。", "Who am I?", "你叫小雨。"],
        ["更正一下，我叫小北。", "Who am I?", "你是小北。"]
    ]);
    let before = serde_json::to_vec(&records).unwrap();
    let mut question = json!({"chat":"Who am I?","context":{"heard":["我叫小雨。","更正一下，我叫阿澄。"]},"structured":false});
    let old = m.run(&question, &before).unwrap().json;
    assert_eq!(old["reply"], "你叫小雨。");
    assert_eq!(old["choices"].as_array().unwrap().len(), 2);
    let reflect = json!({"chat":"Hello","adapt":true});
    assert!(m.run(&reflect, &before).unwrap().json["change"].is_null());
    // 用另一个话题中的纠正经历做自主回放。复查时撤掉这条经历，只有数值投影变化。
    records.as_array_mut().unwrap().push(json!([
        "我住在湖州。",
        "更正一下，我住在宁波。",
        "你现在住哪儿？",
        "我住在宁波。"
    ]));
    let replay = m
        .run(&reflect, &serde_json::to_vec(&records).unwrap())
        .unwrap()
        .json;
    assert!(!replay["change"].is_null());
    question["brain"] = replay["brain"].clone();
    assert_eq!(
        m.run(&question, &before).unwrap().json["reply"],
        "你是阿澄。"
    );
}

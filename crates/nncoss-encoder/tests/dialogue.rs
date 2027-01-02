use nncoss_encoder::load_task;
use nncoss_nn::{
    Source,
    task::{Options, Task},
};
use serde_json::{Value, json};
use std::path::Path;

fn open() -> Box<dyn Task> {
    let src = Source::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("preset")).unwrap();
    load_task(&src, &Options::default()).unwrap()
}

fn say(model: &dyn Task, c: &mut Value, text: &str) -> String {
    let out = model
        .run(
            &json!({"structured":true,"chat":text,"context":c,"evolve":{"version":1,"links":[]}}),
            &[],
        )
        .unwrap();
    assert!(out.bytes.is_empty());
    assert_eq!(out.json["status"], "chat");
    assert!(
        !out.json["pronunciation"]["input"]
            .as_str()
            .unwrap()
            .is_empty()
    );
    assert!(
        !out.json["pronunciation"]["output"]
            .as_str()
            .unwrap()
            .is_empty()
    );
    *c = out.json["context"].clone();
    out.json["reply"].as_str().unwrap().into()
}

#[test]
fn remembers_only_the_supplied_conversation() {
    let m = open();
    let mut a = json!({});
    let mut b = json!({});
    let ask = |c: &mut Value, t: &str| say(&*m, c, t);
    assert!(ask(&mut a, "你好").contains("怎么称呼"));
    assert!(ask(&mut a, "小雨").contains("小雨"));
    assert_eq!(ask(&mut a, "What's my name?"), "Your name is 小雨.");
    assert!(ask(&mut b, "What is my name?").contains("don't know"));
    ask(&mut b, "My name is Sage.");
    assert_eq!(ask(&mut b, "我叫什么名字？"), "你叫Sage。");
    ask(&mut a, "我叫小云，喜欢喝茶。");
    assert_eq!(ask(&mut a, "What do I like?"), "You like drinking tea.");
    assert_eq!(ask(&mut a, "我是谁？"), "你叫小云。");
    ask(&mut a, "I live in Shanghai.");
    assert_eq!(ask(&mut a, "我住在哪里？"), "你住在上海。");
    ask(&mut a, "清空记忆");
    assert!(ask(&mut a, "我是谁？").contains("还不知道"));
    assert_eq!(
        ask(&mut b, "Do you remember my name?"),
        "Your name is Sage."
    );
}

#[test]
fn distinct_names_and_pending_questions() {
    let m = open();
    let mut c = json!({});
    let mut ask = |t: &str| say(&*m, &mut c, t);
    ask("小明喜欢茶。小鸣喜欢音乐。");
    assert_eq!(ask("小明喜欢什么？"), "小明喜欢茶。");
    assert_eq!(ask("小鸣呢？"), "小鸣喜欢音乐。");
    assert_eq!(ask("What does 小明 like?"), "小明 likes tea.");
    let which = ask("xiao3 ming2喜欢什么？");
    assert!(which.contains("小明") && which.contains("小鸣"));
    assert_eq!(ask("小明"), "小明喜欢茶。");
    assert_eq!(ask("Who likes music?"), "小鸣 likes music.");
    ask("Alex likes coffee.");
    assert_eq!(ask("她喜欢什么？"), "Alex喜欢咖啡。");
    assert!(ask("Does she like tea?").contains("not sure"));
    ask("No");
    assert_eq!(ask("Alex喜欢茶吗？"), "不是，Alex不喜欢茶。");
    assert!(ask("Where does Alex live?").contains("don't know"));
    ask("北京");
    assert_eq!(ask("Where does she live?"), "Alex lives in Beijing.");
}

#[test]
fn implications_are_recomputed_after_correction() {
    let m = open();
    let mut c = json!({});
    let mut ask = |t: &str| say(&*m, &mut c, t);
    ask("如果下雨，地面就会湿。");
    assert!(ask("地面会湿吗？").contains("不能确定"));
    ask("下雨了");
    assert_eq!(ask("地面会湿吗？"), "是的，地面会湿。");
    assert!(ask("为什么？").contains("如果下雨"));
    ask("If Luna likes tea, then Luna is happy.");
    ask("If Luna is happy then Luna likes music.");
    ask("Luna喜欢茶。");
    assert_eq!(ask("Does Luna like music?"), "Yes. Luna likes music.");
    assert!(ask("Why?").contains("Luna is happy"));
    assert!(ask("Luna does not like music.").contains("conflicts"));
    assert_eq!(ask("Luna喜欢音乐吗？"), "是的，Luna喜欢音乐。");
    ask("Luna不喜欢茶。");
    assert!(ask("Is Luna happy?").contains("not sure"));
    assert_eq!(ask("Does Luna like tea?"), "No. Luna does not like tea.");
}

#[test]
fn user_defined_concepts_can_be_queried_in_either_language() {
    let m = open();
    let mut c = json!({});
    let mut ask = |t: &str| say(&*m, &mut c, t);
    ask("Orchid means a weekend project");
    assert_eq!(ask("什么是Orchid？"), "Orchid是a weekend project。");
    ask("白鹭是指一个项目");
    assert_eq!(ask("What does 白鹭 mean?"), "白鹭 is 一个项目.");
    assert_eq!(ask("Who likes music?"), "I don't know who yet.");
    assert!(!ask("What do you remember?").contains("Who"));
}

#[test]
fn uses_pronunciation_and_rejects_mixed_protocols() {
    let m = open();
    let req = |text: &str| {
        m.run(&json!({"structured":true,"chat":text}), &[])
            .unwrap()
            .json
    };
    let cn = req("你好");
    let py = req("ni3 hao3");
    assert_eq!(cn["pronunciation"]["input"], "ni3 hao3");
    assert_eq!(cn["pronunciation"], py["pronunciation"]);
    assert_eq!(py["reply"], cn["pronunciation"]["output"]);
    assert_eq!(req("Hello")["pronunciation"]["input"], "HH-AH0-L-OW1");
    for q in [
        json!({"structured":true,"chat":"hello","verify":true}),
        json!({"structured":true,"chat":"a\nb"}),
        json!({"structured":true,"chat":"你","context":{"focus":"x".repeat(161)}}),
        json!({"structured":true,"chat":"hello","evolve":{"version":1,"links":[[6,6,6]]}}),
    ] {
        assert!(m.run(&q, &[]).is_err());
    }
}

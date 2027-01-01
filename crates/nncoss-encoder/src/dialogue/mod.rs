//! 有界文字会话。调用者持有会话记忆，模型不保留用户输入。
mod grammar;
pub(crate) mod phones;

use super::{Encoder, Session, Structure};
use grammar::Turn;
use nncoss_nn::task::Output;
use phones::{Span, read, sound};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Rel {
    Name,
    Like,
    Live,
    Learn,
    Want,
    Have,
    Is,
    Event,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Atom {
    subject: String,
    rel: Rel,
    object: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Claim {
    atom: Atom,
    yes: bool,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Context {
    facts: Vec<Claim>,
    rules: Vec<[Claim; 2]>,
    focus: String,
    topic: Option<Rel>,
    last: Option<Claim>,
    pending: Option<Claim>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    chat: String,
    #[serde(default)]
    context: Context,
    evolve: Option<Structure>,
}

// 只转换已知的双语概念。姓名和未知词按原样读回。
const CONCEPTS: &[(&str, &str)] = &[
    ("茶", "tea"),
    ("咖啡", "coffee"),
    ("喝茶", "drinking tea"),
    ("喝咖啡", "drinking coffee"),
    ("苹果", "apples"),
    ("猫", "cats"),
    ("狗", "dogs"),
    ("音乐", "music"),
    ("读书", "reading"),
    ("编程", "programming"),
    ("跑步", "running"),
    ("旅行", "traveling"),
    ("数学", "math"),
    ("中文", "Chinese"),
    ("英语", "English"),
    ("北京", "Beijing"),
    ("上海", "Shanghai"),
    ("深圳", "Shenzhen"),
    ("杭州", "Hangzhou"),
    ("成都", "Chengdu"),
    ("重庆", "Chongqing"),
    ("开心", "happy"),
    ("红色", "red"),
    ("蓝色", "blue"),
    ("绿色", "green"),
];

fn localize(s: &str, zh: bool) -> &str {
    CONCEPTS
        .iter()
        .find(|(cn, en)| s == *cn || s.eq_ignore_ascii_case(en))
        .map(|(cn, en)| if zh { *cn } else { *en })
        .unwrap_or(s)
}

impl Atom {
    fn matches(&self, b: &Self) -> bool {
        self.rel == b.rel
            && self.subject.eq_ignore_ascii_case(&b.subject)
            && (self.object.eq_ignore_ascii_case(&b.object)
                || self.rel != Rel::Name
                    && localize(&self.object, true) == localize(&b.object, true))
    }

    fn valid(&self, allow_blank: bool) -> bool {
        (self.subject.is_empty() == (self.rel == Rel::Event))
            && (allow_blank || !self.object.is_empty())
            && [&self.subject, &self.object]
                .iter()
                .all(|v| v.len() <= 160 && !v.chars().any(char::is_control))
    }

    fn owner(&self, zh: bool) -> &str {
        if self.subject == "@me" {
            if zh { "你" } else { "You" }
        } else {
            &self.subject
        }
    }

    fn describe(&self, zh: bool, yes: bool) -> String {
        let s = self.owner(zh);
        let v = if self.rel == Rel::Name {
            self.object.as_str()
        } else {
            localize(&self.object, zh)
        };
        if self.rel == Rel::Event {
            return if yes {
                v.to_owned()
            } else if zh {
                format!("并非“{v}”")
            } else {
                format!("not “{v}”")
            };
        }
        if self.rel == Rel::Name && !zh && yes {
            return if self.subject == "@me" {
                format!("Your name is {v}")
            } else {
                format!("{s}’s name is {v}")
            };
        }
        let (cn, en, third) = match self.rel {
            Rel::Name => ("叫", "are called", "is called"),
            Rel::Like => ("喜欢", "like", "likes"),
            Rel::Live => ("住在", "live in", "lives in"),
            Rel::Learn => ("在学习", "are learning", "is learning"),
            Rel::Want => ("想要", "want", "wants"),
            Rel::Have => ("有", "have", "has"),
            Rel::Is => ("是", "are", "is"),
            Rel::Event => unreachable!(),
        };
        if zh {
            if self.rel == Rel::Is && matches!(v, "开心" | "难过") {
                return format!("{s}{}{v}", if yes { "很" } else { "不" });
            }
            let neg = if yes {
                ""
            } else if matches!(self.rel, Rel::Have | Rel::Learn) {
                "没"
            } else {
                "不"
            };
            return format!("{s}{neg}{cn}{v}");
        }
        let me = self.subject == "@me";
        let verb = if me { en } else { third };
        if yes {
            format!("{s} {verb} {v}")
        } else if let Some(rest) = verb.strip_prefix("is") {
            format!("{s} is not{rest} {v}")
        } else if let Some(rest) = verb.strip_prefix("are") {
            format!("{s} are not{rest} {v}")
        } else {
            format!("{s} {} not {en} {v}", if me { "do" } else { "does" })
        }
    }
}

impl Context {
    fn atoms(&self) -> impl Iterator<Item = &Atom> {
        self.facts
            .iter()
            .chain(self.rules.iter().flatten())
            .map(|c| &c.atom)
    }

    fn validate(&self) -> Result<(), String> {
        if self.facts.len() > 64
            || self.rules.len() > 32
            || self.focus.len() > 160
            || self.focus.chars().any(char::is_control)
            || self.atoms().any(|a| !a.valid(false))
            || self.last.as_ref().is_some_and(|v| !v.atom.valid(false))
            || self.pending.as_ref().is_some_and(|v| !v.atom.valid(true))
        {
            return Err(
                "会话最多 64 条事实和 32 条条件，每个成分最多 160 字节，不能为空或含控制字符"
                    .into(),
            );
        }
        Ok(())
    }

    fn name(&self) -> Option<&str> {
        self.facts
            .iter()
            .find(|c| c.yes && c.atom.subject == "@me" && c.atom.rel == Rel::Name)
            .map(|c| c.atom.object.as_str())
    }
}

// 将每个命题分配到一个未知布尔节点。事实、蕴含及其逆否都由同一组投影计算。
// 12 是左投影，11 是蕴含。对负前提或负结论，分别翻转相应真值表的索引位。
struct Inference {
    answers: Vec<(Atom, Option<bool>)>,
    evolution: Option<Value>,
}

impl Inference {
    fn answer(&self, a: &Atom) -> Option<bool> {
        self.answers
            .iter()
            .find(|(v, _)| v.matches(a))
            .and_then(|(_, v)| *v)
    }
}

impl Context {
    fn infer(
        &self,
        model: &Encoder,
        state: Option<Structure>,
    ) -> Result<Option<Inference>, String> {
        self.validate()?;
        let mut s = Session::new();
        let mut nodes: Vec<(Atom, usize)> = Vec::new();
        for a in self.atoms() {
            if !nodes.iter().any(|(v, _)| v.matches(a)) {
                nodes.push((a.clone(), s.graph.node(3)));
            }
        }
        let id = |a: &Atom| nodes.iter().find(|(v, _)| v.matches(a)).unwrap().1;
        let observe = s.graph.node(1 << 12);
        for fact in &self.facts {
            s.graph
                .edge([id(&fact.atom), 1, usize::from(fact.yes), observe])?;
        }
        for [a, b] in &self.rules {
            let forbidden = 2 * usize::from(a.yes) + usize::from(!b.yes);
            let op = s.graph.node(1 << (15 ^ (1 << forbidden)));
            s.graph.edge([id(&a.atom), id(&b.atom), 1, op])?;
        }
        let report = model.encode(&mut s.graph, state.is_some())?;
        if report.conflict.is_some() {
            return Ok(None);
        }
        if !report.converged {
            return Err("会话推理未收敛".into());
        }
        let evolution = if let Some(state) = state {
            let (detail, conflict) = s.grow(model, state, &report.pairs)?;
            if conflict {
                return Ok(None);
            }
            Some(detail)
        } else {
            None
        };
        let answers = nodes
            .into_iter()
            .map(|(a, i)| {
                (
                    a,
                    match s.graph.domains[i] {
                        1 => Some(false),
                        2 => Some(true),
                        _ => None,
                    },
                )
            })
            .collect();
        Ok(Some(Inference { answers, evolution }))
    }
}

fn say(zh: bool, cn: &str, en: &str) -> String {
    if zh { cn.into() } else { en.into() }
}

impl Context {
    fn explain(&self, zh: bool, inference: &Inference) -> String {
        let mut steps = Vec::new();
        let mut target = self.last.clone();
        for _ in 0..=self.rules.len() {
            let Some(goal) = target.take() else { break };
            if self
                .facts
                .iter()
                .any(|f| f.yes == goal.yes && f.atom.matches(&goal.atom))
            {
                let fact = goal.atom.describe(zh, goal.yes);
                steps.push(say(
                    zh,
                    &format!("你告诉过我，{fact}。"),
                    &format!("You told me “{fact}”."),
                ));
                steps.reverse();
                return steps.join(if zh { "" } else { " " });
            }
            for [a, b] in &self.rules {
                if b.yes == goal.yes
                    && b.atom.matches(&goal.atom)
                    && inference.answer(&a.atom) == Some(a.yes)
                {
                    target = Some(a.clone());
                } else if a.yes != goal.yes
                    && a.atom.matches(&goal.atom)
                    && inference.answer(&b.atom) == Some(!b.yes)
                {
                    target = Some(Claim {
                        atom: b.atom.clone(),
                        yes: !b.yes,
                    });
                } else {
                    continue;
                }
                let (x, y) = (a.atom.describe(zh, a.yes), b.atom.describe(zh, b.yes));
                steps.push(say(
                    zh,
                    &format!("按你的条件，如果{x}，那么{y}。"),
                    &format!("Your rule says that if {x}, then {y}."),
                ));
                break;
            }
        }
        say(
            zh,
            "我还没有足够的依据来解释。",
            "I don't have enough evidence to explain that yet.",
        )
    }

    fn ask(&mut self, mut q: Claim, zh: bool, inf: &Inference) -> String {
        // 姓名按读音召回，优先使用明确的拼写。纯读音撞名时不合并两个人。
        if !q.atom.subject.is_empty()
            && q.atom.subject != "@me"
            && !inf
                .answers
                .iter()
                .any(|(a, _)| a.subject.eq_ignore_ascii_case(&q.atom.subject))
        {
            let key = sound(&q.atom.subject);
            let mut names: Vec<_> = inf
                .answers
                .iter()
                .filter(|(a, _)| a.subject != "@me" && sound(&a.subject) == key)
                .map(|(a, _)| a.subject.clone())
                .collect();
            names.sort();
            names.dedup();
            if names.len() > 1 {
                let options = names.join(" / ");
                q.atom.subject = "@choice".into();
                self.pending = Some(q);
                return say(
                    zh,
                    &format!("你指的是哪一位？{options}"),
                    &format!("Which one did you mean? {options}"),
                );
            }
            if let [name] = names.as_slice()
                && Span(&read(&q.atom.subject)).numbered()
            {
                q.atom.subject = name.clone()
            }
        }
        self.focus = q.atom.subject.clone();
        self.topic = Some(q.atom.rel);
        let who = q.atom.subject == "@who";
        let open = q.atom.object.is_empty() || who;
        let mut answers = Vec::new();
        for (a, truth) in &inf.answers {
            if let Some(v) = truth
                && (if who {
                    *v == q.yes
                        && a.rel == q.atom.rel
                        && localize(&a.object, true) == localize(&q.atom.object, true)
                } else if open {
                    *v && a.rel == q.atom.rel && a.subject.eq_ignore_ascii_case(&q.atom.subject)
                } else {
                    a.matches(&q.atom)
                })
            {
                answers.push(a.describe(zh, *v));
                self.focus = a.subject.clone();
                self.last = Some(Claim {
                    atom: a.clone(),
                    yes: *v,
                });
            }
        }
        if answers.is_empty() {
            self.last = None;
            if who {
                self.focus.clear();
                return say(zh, "还没有人告诉我这一点。", "I don't know who yet.");
            }
            self.pending = Some(q.clone());
            if open {
                let owner = q.atom.owner(zh);
                let (cn, en) = match q.atom.rel {
                    Rel::Name => ("叫什么名字", "name"),
                    Rel::Like => ("喜欢什么", "preferences"),
                    Rel::Live => ("住在哪里", "location"),
                    Rel::Learn => ("在学什么", "studies"),
                    Rel::Want => ("想要什么", "plans"),
                    Rel::Have => ("有什么", "possessions"),
                    Rel::Is | Rel::Event => ("是什么", "description"),
                };
                let who = if q.atom.subject == "@me" {
                    "your".into()
                } else {
                    format!("{owner}'s")
                };
                return say(
                    zh,
                    &format!("我还不知道。{owner}{cn}？"),
                    &format!("I don't know yet. Could you tell me {who} {en}?"),
                );
            }
            let what = q.atom.describe(zh, q.yes);
            return say(
                zh,
                &format!("我还不能确定。“{what}”这件事是真的吗？"),
                &format!("I'm not sure yet. Is “{what}” true?"),
            );
        }
        let answer = answers.join(if zh { "，" } else { ". " });
        if open {
            say(zh, &format!("{answer}。"), &format!("{answer}."))
        } else {
            let agreed = inf.answer(&q.atom) == Some(q.yes);
            if agreed {
                say(zh, &format!("是的，{answer}。"), &format!("Yes. {answer}."))
            } else {
                say(zh, &format!("不是，{answer}。"), &format!("No. {answer}."))
            }
        }
    }

    fn turn(
        &mut self,
        model: &Encoder,
        turn: Turn,
        zh: bool,
        state: Option<Structure>,
    ) -> Result<(String, Option<Value>), String> {
        let mut updated = self.clone();
        updated.pending = None;
        let mut changed = false;
        match &turn {
            Turn::Reset => updated = Self::default(),
            Turn::Tell(c) => {
                let a = &c.atom;
                updated.facts.retain(|old| {
                    !(old.atom.matches(a)
                        || (c.yes
                            && a.rel == old.atom.rel
                            && matches!(a.rel, Rel::Name | Rel::Live)
                            && a.subject.eq_ignore_ascii_case(&old.atom.subject)))
                });
                changed = updated.facts.len() != self.facts.len();
                updated.facts.push(c.clone());
                updated.last = Some(c.clone());
                updated.focus = a.subject.clone();
                updated.topic = Some(a.rel);
            }
            Turn::Rule(a, b)
                if !updated.rules.iter().any(|[x, y]| {
                    x.atom.matches(&a.atom)
                        && x.yes == a.yes
                        && y.atom.matches(&b.atom)
                        && y.yes == b.yes
                }) =>
            {
                updated.rules.push([a.clone(), b.clone()]);
            }
            _ => {}
        }
        let Some(inf) = updated.infer(model, state)? else {
            return Ok((
                say(
                    zh,
                    "这和已有条件矛盾。我保留了之前的记录。",
                    "That conflicts with the existing rules. I kept the earlier information.",
                ),
                None,
            ));
        };
        let reply = match turn {
            Turn::Hello => {
                if let Some(name) = updated.name() {
                    say(
                        zh,
                        &format!("你好，{name}！今天想聊什么？"),
                        &format!("Hi, {name}! What's on your mind?"),
                    )
                } else {
                    updated.pending = Some(Claim {
                        atom: Atom {
                            subject: "@me".into(),
                            rel: Rel::Name,
                            object: String::new(),
                        },
                        yes: true,
                    });
                    say(
                        zh,
                        "你好！我是吻灵枢。怎么称呼你？",
                        "Hello! I'm Ling. What should I call you?",
                    )
                }
            }
            Turn::Say(text) => text,
            Turn::Why => updated.explain(zh, &inf),
            Turn::Reset => say(
                zh,
                "这次对话的记忆已清空。",
                "I've cleared this conversation.",
            ),
            Turn::Ask(q) => updated.ask(q, zh, &inf),
            Turn::Summary => {
                let mut lines: Vec<_> = updated
                    .facts
                    .iter()
                    .map(|f| f.atom.describe(zh, f.yes))
                    .collect();
                for [a, b] in &updated.rules {
                    let (x, y) = (a.atom.describe(zh, a.yes), b.atom.describe(zh, b.yes));
                    lines.push(say(
                        zh,
                        &format!("如果{x}，那么{y}"),
                        &format!("If {x}, then {y}"),
                    ));
                }
                if lines.is_empty() {
                    say(
                        zh,
                        "我还没有记下任何事。",
                        "I haven't recorded anything yet.",
                    )
                } else {
                    let stop = if zh { "。" } else { ". " };
                    lines.join(stop) + stop.trim_end()
                }
            }
            Turn::Tell(c) => {
                let text = c.atom.describe(zh, c.yes);
                if changed {
                    say(
                        zh,
                        &format!("已更正。{text}。"),
                        &format!("Updated. {text}."),
                    )
                } else if c.atom.rel == Rel::Name && c.atom.subject == "@me" && c.yes {
                    let name = c.atom.object;
                    say(
                        zh,
                        &format!("很高兴认识你，{name}！"),
                        &format!("Nice to meet you, {name}!"),
                    )
                } else {
                    say(
                        zh,
                        &format!("记住了，{text}。"),
                        &format!("Got it. {text}."),
                    )
                }
            }
            Turn::Rule(a, b) => {
                let (x, y) = (a.atom.describe(zh, a.yes), b.atom.describe(zh, b.yes));
                say(
                    zh,
                    &format!("记住了。如果{x}，那么{y}。"),
                    &format!("Got it. If {x}, then {y}."),
                )
            }
        };
        updated.validate()?;
        *self = updated;
        Ok((reply, inf.evolution))
    }
}

pub(super) fn run(model: &Encoder, req: &Value, input: &[u8]) -> Result<Output, String> {
    if !input.is_empty() {
        return Err("文字对话使用 context 传递会话，不接收知识字节".into());
    }
    let Request {
        chat,
        mut context,
        evolve,
    } = serde_json::from_value(req.clone()).map_err(|e| e.to_string())?;
    if chat.trim().is_empty() || chat.len() > 2048 || chat.chars().any(char::is_control) {
        return Err("消息须为非空单行，最多 2048 字节".into());
    }
    context.validate()?;
    if let Some(s) = &evolve {
        s.validate()?;
    }
    let mut replies = Vec::new();
    let mut evolution = None;
    let mut numbered = false;
    for sentence in chat.split_inclusive(['。', '！', '？', '!', '?', '.', '；', ';']) {
        let sentence = sentence.trim();
        if sentence.is_empty() {
            continue;
        }
        let rule = ["如果", "假如", "只要"]
            .iter()
            .any(|p| sentence.starts_with(p))
            || sentence.to_ascii_lowercase().starts_with("if ");
        let mut parts = Vec::new();
        if rule {
            if let Some((a, b)) = sentence.split_once(['，', ',']) {
                let b = b.trim();
                let link = if b.starts_with("那么")
                    || b.starts_with('就')
                    || b.to_ascii_lowercase().starts_with("then ")
                {
                    " "
                } else if a.is_ascii() {
                    " then "
                } else {
                    "那么"
                };
                parts.push(format!("{a}{link}{b}"))
            } else {
                parts.push(sentence.to_owned())
            }
        } else {
            parts.extend(sentence.split(['，', ',']).map(str::to_owned));
        }
        for part in parts {
            let words = read(&part);
            let s = Span(&words);
            if s.empty() {
                continue;
            }
            if replies.len() >= 8 {
                return Err("一条消息最多八个分句".into());
            }
            numbered = s.numbered() && !s.chinese();
            let zh = numbered
                || (s.chinese()
                    && s.after("what|where|why|who|how|is|does|do|did|my|I|if|can")
                        .is_none());
            let question = part.trim_end().ends_with(['?', '？']);
            let turn = grammar::parse(s, &context, question, zh, !replies.is_empty());
            let (text, detail) = context.turn(
                model,
                turn,
                zh,
                if evolution.is_none() {
                    evolve.clone()
                } else {
                    None
                },
            )?;
            if detail.is_some() {
                evolution = detail
            }
            replies.push(text);
        }
    }
    if replies.is_empty() {
        return Err("没有识别到文字".into());
    }
    let reply = replies.join(" ");
    let output = sound(&reply);
    let mut result = json!({"status":"chat","reply":if numbered && !reply.contains(" / ") {&output}else{&reply},
        "pronunciation":{"input":sound(&chat),"output":output},"context":context});
    if let Some(e) = evolution {
        result["evolution"] = e;
    }
    Ok(Output::json(result))
}

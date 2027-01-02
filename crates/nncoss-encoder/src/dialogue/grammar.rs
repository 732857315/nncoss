//! 把读音片段映射为语言无关的关系。未识别的问句不作为事实写入。
use super::{Atom, Claim, Context, Rel, phones::Span};

pub(super) enum Turn {
    Hello,
    Say(String),
    Reset,
    Summary,
    Why,
    Rule(Claim, Claim),
    Tell(Claim),
    Ask(Claim),
}

fn subject(s: Span<'_>, ctx: &Context) -> String {
    if s.is("谁|who") {
        return "@who".into();
    }
    if s.is("我|我的|I|me|my|I'm") {
        return "@me".into();
    }
    if s.is("他|她|它|he|she|it|his|her|they") && !ctx.focus.is_empty() && ctx.focus != "@me" {
        return ctx.focus.clone();
    }
    s.text()
}

fn slot(subject: String, rel: Rel, object: String, yes: bool) -> Claim {
    Claim {
        atom: Atom {
            subject,
            rel,
            object,
        },
        yes,
    }
}

fn value(s: Span<'_>) -> String {
    if s.is("什么|什么名字|哪里|哪儿|谁|what|where|who") {
        String::new()
    } else {
        s.text()
    }
}

fn atom(s: Span<'_>, ctx: &Context) -> Claim {
    let neg = s.after("并非|不是说|not");
    let s = neg.unwrap_or(s);
    if let Some(v) = s.after("我叫|我的名字叫|我的名字是|my name is|call me|叫我") {
        return slot("@me".into(), Rel::Name, value(v), neg.is_none());
    }
    if let Some((a, b)) = s.split("的意思是|是指|means|stands for")
        && !a.empty()
        && !b.empty()
    {
        return slot(subject(a, ctx), Rel::Is, b.text(), neg.is_none());
    }
    for (rel, forms) in [
        (Rel::Like, "最喜欢|喜欢|likes|like|love|loves"),
        (Rel::Live, "住在|lives in|live in"),
        (
            Rel::Learn,
            "正在学习|在学习|学习|is learning|am learning|studies|study|learn|learning",
        ),
        (Rel::Want, "想要|想|wants|want"),
        (Rel::Have, "拥有|有|has|have"),
        (Rel::Name, "的名字是|叫"),
        (Rel::Is, "是|is|are|am"),
    ] {
        if let Some((a, b)) = s.split(forms) {
            let before = a.before("并不|不|没|does not|do not|don't|doesn't");
            let after = b.after("not");
            let a = before.unwrap_or(a);
            let b = after.unwrap_or(b);
            if !a.empty() {
                return slot(
                    subject(a, ctx),
                    rel,
                    value(b),
                    neg.is_none() ^ (before.is_some() || after.is_some()),
                );
            }
        }
    }
    let s = s.before("了").unwrap_or(s);
    let event = s.text().replace("就会", "会");
    slot(String::new(), Rel::Event, event, neg.is_none())
}

fn lookup(s: Span<'_>, ctx: &Context) -> Option<Claim> {
    let ask = |owner: String, rel| slot(owner, rel, String::new(), true);
    if s.is("我是谁|我叫什么|我叫什么名字|我的名字是什么|我的名字是啥|你知道我是谁吗|你知道我叫什么吗|what's my name|what is my name|who am I|do you remember my name") {
        return Some(ask("@me".into(),Rel::Name))
    }
    if let Some(name) = s.before("呢").or_else(|| s.after("how about|what about"))
        && !name.empty()
    {
        return Some(ask(subject(name, ctx), ctx.topic.unwrap_or(Rel::Is)));
    }
    if let Some(a) = s
        .after("where does|where do")
        .and_then(|a| a.before("live"))
    {
        return Some(ask(subject(a, ctx), Rel::Live));
    }
    if let Some(a) = s.after("what does").and_then(|a| a.before("mean")) {
        return Some(ask(subject(a, ctx), Rel::Is));
    }
    if let Some(a) = s.after("what does|what do|what is|what am|what are") {
        for (rel, forms) in [
            (Rel::Like, "like|love"),
            (Rel::Want, "want"),
            (Rel::Have, "have"),
            (Rel::Learn, "learning|study|learn"),
        ] {
            if let Some(name) = a.before(forms) {
                return Some(ask(subject(name, ctx), rel));
            }
        }
    }
    if let Some(a) = s.after("什么是|什么叫|who is|what is|what's|who's") {
        return Some(ask(subject(a, ctx), Rel::Is));
    }
    if let Some(a) = s.before("是什么意思|指的是什么") {
        return Some(ask(subject(a, ctx), Rel::Is));
    }
    if let Some(a) = s.after("does|do|did") {
        return Some(atom(a, ctx));
    }
    if let Some(a) = s.after("is|are|am") {
        // 问句倒装。优先匹配已知的多词主语。
        let (mut left, mut right) = a.first();
        for owner in ctx.atoms().map(|c| &c.subject) {
            if !owner.is_empty() && owner != "@me" {
                let n = owner.split_whitespace().count();
                if n > left.0.len()
                    && n < a.0.len()
                    && Span(&a.0[..n]).text().eq_ignore_ascii_case(owner)
                {
                    left = Span(&a.0[..n]);
                    right = Span(&a.0[n..]);
                }
            }
        }
        let positive = right.after("not").is_none();
        return Some(slot(
            subject(left, ctx),
            Rel::Is,
            value(right.after("not").unwrap_or(right)),
            positive,
        ));
    }
    None
}

pub(super) fn parse(
    s: Span<'_>,
    ctx: &Context,
    question: bool,
    zh: bool,
    continuation: bool,
) -> Turn {
    use Turn::*;
    let say = |cn: &str, en: &str| Say((if zh { cn } else { en }).to_string());
    if s.is("你好|您好|嗨|早上好|晚上好|hello|hi|hey|good morning|good evening") {
        return Hello;
    }
    if s.is("你是谁|你叫什么|你叫什么名字|你的名字是什么|介绍一下你自己|自我介绍|你叫什么呢|你是哪个模型|introduce yourself|who are you|what is your name|what's your name"){
        return say("我是吻灵枢。我们可以用中文或英文聊。","I'm Ling. We can talk in English or Chinese.")
    }
    if s.is("谢谢|谢谢你|thanks|thank you") {
        return say("不客气！", "You're welcome!");
    }
    if s.is("再见|bye|goodbye") {
        return say("再见！", "Goodbye!");
    }
    if s.is("你好吗|最近怎么样|how are you|how are you doing") {
        return say("我在听。你今天过得怎么样？", "I'm here. How was your day?");
    }
    if s.is("帮助|你会什么|你能做什么|你会做什么|你能干什么|你能干啥|help|what can you do")
    {
        return say(
            "我能记住这次聊天里的人和事，也能按条件推理。试试说“如果下雨，那么路湿”。",
            "I can remember things you tell me and follow rules. Try 'If it is raining, then the road is wet.'",
        );
    }
    if s.is("忘掉刚才的对话|清空记忆|忘掉所有事|reset|forget everything|clear memory")
    {
        return Reset;
    }
    if s.is("你记得什么|我们聊了什么|你还记得什么|what do you remember|summarize|recap")
    {
        return Summary;
    }
    if s.is("为什么|为什么呢|怎么知道的|你怎么知道的|why|why not|how do you know")
    {
        return Why;
    }
    if s.is("我很开心|我很高兴|I'm happy|I am happy") {
        return say(
            "听起来不错！是什么让你开心？",
            "That's good to hear. What made you happy?",
        );
    }
    if s.is("我很难过|我不开心|I'm sad|I am sad") {
        return say(
            "听上去今天不太顺利。愿意说说发生了什么吗？",
            "That sounds hard. Want to tell me what happened?",
        );
    }
    if s.is("你喜欢什么|你喜欢做什么|what do you like") {
        return say(
            "我没有自己的喜好。你最近喜欢做什么？",
            "I don't have personal preferences. What have you been enjoying lately?",
        );
    }
    if let Some(p) = &ctx.pending
        && p.atom.subject == "@choice"
    {
        let name = s.text();
        if ctx.atoms().any(|a| a.subject.eq_ignore_ascii_case(&name)) {
            let mut q = p.clone();
            q.atom.subject = name;
            return Ask(q);
        }
    }
    if let Some(p) = ctx.pending.as_ref()
        && !p.atom.object.is_empty()
        && s.is("是|是的|对|不是|不对|否|yes|no|correct")
    {
        let mut c = p.clone();
        if s.is("不是|不对|否|no") {
            c.yes = !c.yes
        }
        return Tell(c);
    }
    let s = s
        .after("请问|我想知道|你还记得|你记得|do you remember|can you tell me")
        .unwrap_or(s);
    if let Some(rule) = s.after("如果|假如|只要|if") {
        if let Some((a, b)) = rule.split("那么|就|则|then")
            && !a.empty()
            && !b.empty()
        {
            return Rule(atom(a, ctx), atom(b, ctx));
        }
        return say(
            "请补全“如果……那么……”。",
            "What's the consequence? Try 'If … then …'.",
        );
    }
    if s.is("my name|我的名字|我的名字是什么|我叫什么名字吗|我叫什么吗") {
        return Ask(slot("@me".into(), Rel::Name, String::new(), true));
    }
    let suffix = s.before("吗|么");
    // “什么”的末字不能被当作疑问语气词。
    let s = if s.before("什么").is_some() {
        s
    } else {
        suffix.unwrap_or(s)
    };
    let s = s
        .after("请记住|记住|其实|更正一下|更正|actually|remember that|remember")
        .unwrap_or(s);
    if let Some(q) = lookup(s, ctx)
        && !q.atom.subject.is_empty()
    {
        return Ask(q);
    }
    let mut claim = atom(s, ctx);
    if claim.atom.rel == Rel::Event
        && (continuation || s.after("也|还|and").is_some())
        && !ctx.focus.is_empty()
    {
        let tail = s.after("也|还|and").unwrap_or(s);
        let words = super::read(&format!("I {}", tail.text()));
        let mut next = atom(Span(&words), ctx);
        if next.atom.subject == "@me" {
            next.atom.subject = ctx.focus.clone();
            claim = next;
        }
    }
    if claim.atom.subject == "@who" || question || suffix.is_some() || claim.atom.object.is_empty()
    {
        return Ask(claim);
    }
    if s.split("怎么样|为什么|怎么回事|what|why|where|when|how")
        .is_some()
    {
        return say(
            "我还不清楚。可以先告诉我相关的事实或条件吗？",
            "I don't know yet. Can you give me a fact or a rule to work from?",
        );
    }
    if claim.atom.rel != Rel::Event || ctx.atoms().any(|a| a.matches(&claim.atom)) {
        return Tell(claim);
    }
    if let Some(p) = ctx.pending.as_ref().filter(|c| c.atom.object.is_empty())
        && s.0.len() <= 8
        && !s.is("不知道|不清楚|算了|I don't know|skip")
    {
        let mut c = p.clone();
        c.atom.object = s.text();
        return Tell(c);
    }
    say(
        "我还没听懂。你能换个说法，告诉我是谁、做了什么吗？",
        "I'm not sure I understood. Could you tell me who or what you mean?",
    )
}

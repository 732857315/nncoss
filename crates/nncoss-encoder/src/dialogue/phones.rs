//! 中文音节与英文单词的读音序列。保留字形用于显示和区分同音专名。
use pinyin::ToPinyin;
use std::{cell::RefCell, collections::BTreeMap, sync::OnceLock};
use text_to_phonemes::G2p;

pub(crate) struct Word {
    pub(crate) raw: String,
    pub(crate) phone: String,
    han: bool,
}

fn english(s: &str) -> String {
    static G2P: OnceLock<G2p> = OnceLock::new();
    let engine = G2P.get_or_init(G2p::new);
    let reading = engine.arpabet(s).join("-");
    if reading.is_empty() {
        s.to_ascii_lowercase()
    } else {
        reading
    }
}

pub(crate) fn read(text: &str) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(p) = c.to_pinyin() {
            let mut phone = p.with_tone_num_end().to_owned();
            // 常见的口语轻声及词组读音。未覆盖的多音字沿用单字表默认音。
            match (c, chars.peek()) {
                ('乐', _) if words.last().is_some_and(|w| w.raw == "音") => phone = "yue4".into(),
                ('行', _) if words.last().is_some_and(|w| w.raw == "银") => {
                    phone = "hang2".into()
                }
                ('么', _) => phone = "me5".into(),
                ('吗', _) => phone = "ma5".into(),
                ('呢', _) => phone = "ne5".into(),
                ('了', _) => phone = "le5".into(),
                ('的', _) => phone = "de5".into(),
                ('重', Some('庆')) => phone = "chong2".into(),
                _ => {}
            }
            words.push(Word {
                raw: c.to_string(),
                phone,
                han: true,
            });
        } else if c.is_ascii_alphabetic() {
            let mut raw = String::from(c);
            while let Some(ch) =
                chars.next_if(|x| x.is_ascii_alphabetic() || matches!(x, '\'' | '’'))
            {
                raw.push(if ch == '’' { '\'' } else { ch });
            }
            let phone = if let Some(tone) = chars.next_if(|v| ('1'..='5').contains(v)) {
                raw.push(tone);
                raw.to_ascii_lowercase()
            } else {
                english(&raw)
            };
            words.push(Word {
                raw,
                phone,
                han: false,
            });
        } else if c.is_alphanumeric() || matches!(c, '+' | '#' | '_' | '-') {
            words.push(Word {
                raw: c.to_string(),
                phone: c.to_string(),
                han: false,
            });
        }
    }
    words
}

#[derive(Clone, Copy)]
pub(crate) struct Span<'a>(pub &'a [Word]);

type Patterns = BTreeMap<&'static str, Vec<Vec<String>>>;
thread_local! {
    // 只有编译进程序的语法片段进入缓存，不存用户输入。
    static PATTERNS: RefCell<Patterns> = const { RefCell::new(BTreeMap::new()) };
}

impl<'a> Span<'a> {
    pub fn empty(self) -> bool {
        self.0.is_empty()
    }
    pub fn chinese(self) -> bool {
        self.0.iter().any(|w| w.han)
    }
    pub fn numbered(self) -> bool {
        self.0.iter().any(|w| {
            w.raw.starts_with(|c: char| c.is_ascii_alphabetic())
                && w.raw.ends_with(|c: char| c.is_ascii_digit())
        })
    }
    pub fn phones(self) -> String {
        self.0
            .iter()
            .map(|w| w.phone.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
    pub fn text(self) -> String {
        let mut out = String::new();
        let mut separated = false;
        for w in self.0 {
            if separated && !w.han {
                out.push(' ');
            }
            out.push_str(&w.raw);
            separated = !w.han;
        }
        out
    }
    fn find(self, forms: &'static str, start: bool, end: bool) -> Option<(Self, Self)> {
        PATTERNS.with(|cache| {
            let mut cache = cache.borrow_mut();
            let variants = cache.entry(forms).or_insert_with(|| {
                forms
                    .split('|')
                    .map(|form| read(form).into_iter().map(|w| w.phone).collect())
                    .collect()
            });
            for pattern in variants {
                let n = pattern.len();
                if n == 0 || n > self.0.len() {
                    continue;
                }
                for i in 0..=self.0.len() - n {
                    if start && i != 0 {
                        break;
                    }
                    if end && i + n != self.0.len() {
                        continue;
                    }
                    if self.0[i..i + n]
                        .iter()
                        .zip(pattern.iter())
                        .all(|(w, p)| w.phone == *p)
                    {
                        return Some((Self(&self.0[..i]), Self(&self.0[i + n..])));
                    }
                }
            }
            None
        })
    }
    pub fn is(self, forms: &'static str) -> bool {
        self.find(forms, true, true).is_some()
    }
    pub fn after(self, forms: &'static str) -> Option<Self> {
        self.find(forms, true, false).map(|(_, b)| b)
    }
    pub fn before(self, forms: &'static str) -> Option<Self> {
        self.find(forms, false, true).map(|(a, _)| a)
    }
    pub fn split(self, forms: &'static str) -> Option<(Self, Self)> {
        self.find(forms, false, false)
    }
    pub fn first(self) -> (Self, Self) {
        let (a, b) = self.0.split_at(self.0.len().min(1));
        (Self(a), Self(b))
    }
}

pub(crate) fn sound(text: &str) -> String {
    Span(&read(text)).phones()
}

//! Reviewed local scenes for both hosts. These records stay separate from
//! conversational demonstrations and never enter a network search.
use super::materials;
use nncoss_encoder::validate_turn;
use std::{collections::BTreeMap, io, path::Path};

pub type Position = (String, usize);
pub type Passage = (Position, Vec<String>);
pub type Snapshot = BTreeMap<String, Vec<u8>>;

pub fn blocked(s: &str) -> bool {
    let compact: String = s
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    [
        "高考题",
        "高考试题",
        "高考原题",
        "高考卷",
        "高考答案",
        "高考语文卷",
        "高考数学卷",
        "高考英语卷",
        "高考模拟",
        "高考作文题",
        "高等学校招生",
        "中考",
        "模拟卷",
        "试卷",
        "参考答案",
        "题库",
        "真题",
        "gaokaoquestion",
        "gaokaopaper",
        "gaokaoanswer",
        "gaokaotest",
        "collegeentranceexampaper",
        "examquestions",
        "answersheet",
    ]
    .iter()
    .any(|w| compact.contains(w))
}

pub fn separate(
    path: &Path,
    feed: Option<&Path>,
    conversations: Option<&Path>,
) -> Result<(), String> {
    let root = path.canonicalize().map_err(|e| e.to_string())?;
    if feed.is_some_and(|p| p.canonicalize().is_ok_and(|v| v == root))
        || conversations.is_some_and(|p| {
            p.canonicalize()
                .is_ok_and(|v| v.parent() == Some(root.as_path()))
        })
    {
        return Err("--listening 需要与对话示范分开的独立目录".into());
    }
    Ok(())
}

pub fn scan(dir: &Path) -> io::Result<(Snapshot, usize)> {
    let (mut files, errors) = materials::scan(dir)?;
    files.retain(|name, _| name.to_ascii_lowercase().ends_with(".json"));
    Ok((files, errors))
}

#[derive(Default)]
pub struct Catalog {
    pub files: Vec<String>,
    pub passages: Vec<Passage>,
    pub invalid: usize,
}

impl Catalog {
    pub fn from_files(snapshot: &Snapshot) -> Self {
        let mut catalog = Self::default();
        for (name, bytes) in snapshot {
            let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
            let Ok(groups) = serde_json::from_slice::<Vec<Vec<String>>>(bytes) else {
                catalog.invalid += 1;
                continue;
            };
            if name.chars().any(char::is_control)
                || blocked(name)
                || groups.is_empty()
                || groups.iter().any(|lines| {
                    !(2..=8).contains(&lines.len())
                        || blocked(&lines.concat())
                        || lines.iter().any(|line| {
                            line.trim_start().starts_with('/') || validate_turn(line).is_err()
                        })
                })
            {
                catalog.invalid += 1;
                continue;
            }
            catalog.files.push(name.clone());
            for (i, lines) in groups.into_iter().enumerate() {
                catalog.passages.push(((name.clone(), i + 1), lines));
            }
        }
        catalog
    }

    pub fn lines(&self) -> Vec<&[String]> {
        self.passages
            .iter()
            .map(|(_, lines)| lines.as_slice())
            .collect()
    }
}

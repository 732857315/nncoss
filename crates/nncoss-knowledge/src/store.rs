use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use std::collections::{HashMap, HashSet};

use crate::index::{Index, terms};

const PASSAGES: &str = "passages.jsonl";
const NOTES: &str = "notes.jsonl";
const NOTE_BOOST: f32 = 1.5;
const SOURCE_FIELD_WEIGHT: f32 = 2.0;
const QUESTION_FIELD_WEIGHT: f32 = 1.5;
/// 课后练习／习题段落在检索概念时适度降权，避免纯题目挤占正文知识点。
const EXERCISE_PENALTY: f32 = 0.72;
const NEAR_DUP_JACCARD: f32 = 0.75;
const RRF_K: f32 = 60.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Passage {
    pub id: String,
    pub source: String,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Note {
    pub id: u64,
    pub text: String,
    #[serde(default)]
    pub sources: Vec<String>,
    #[serde(default)]
    pub question: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Passage,
    Note,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub kind: Kind,
    pub id: String,
    pub source: String,
    pub text: String,
    pub score: f32,
}

pub struct KnowledgeBase {
    directory: PathBuf,
    passages: Vec<Passage>,
    /// `passage.id` → `passages` 下标，用于 O(1) 去重导入与 O(1) 来源查证。
    id_to_index: HashMap<String, usize>,
    notes: Vec<Note>,
    entries: Vec<(Kind, usize)>,
    index: Index,
}

fn read_lines<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Vec<T>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let file = File::open(path).map_err(|error| format!("无法打开 {}: {error}", path.display()))?;
    let mut items = Vec::new();
    for (number, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|error| format!("读取 {} 失败: {error}", path.display()))?;
        if line.trim().is_empty() {
            continue;
        }
        let item = serde_json::from_str(&line)
            .map_err(|error| format!("{} 第 {} 行格式错误: {error}", path.display(), number + 1))?;
        items.push(item);
    }
    Ok(items)
}

fn append_lines<T: Serialize>(path: &Path, items: &[T]) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| format!("无法写入 {}: {error}", path.display()))?;
    for item in items {
        let line = serde_json::to_string(item).map_err(|error| error.to_string())?;
        writeln!(file, "{line}")
            .map_err(|error| format!("写入 {} 失败: {error}", path.display()))?;
    }
    file.flush().map_err(|error| error.to_string())
}

fn normalized(text: &str) -> String {
    text.chars().filter(|ch| !ch.is_whitespace()).collect()
}

impl KnowledgeBase {
    pub fn open(directory: &Path) -> Result<Self, String> {
        fs::create_dir_all(directory)
            .map_err(|error| format!("无法创建 {}: {error}", directory.display()))?;
        let mut base = Self {
            directory: directory.to_path_buf(),
            passages: Vec::new(),
            id_to_index: HashMap::new(),
            notes: Vec::new(),
            entries: Vec::new(),
            index: Index::new(),
        };
        for passage in read_lines::<Passage>(&directory.join(PASSAGES))? {
            base.insert_passage(passage);
        }
        for note in read_lines::<Note>(&directory.join(NOTES))? {
            base.insert_note(note);
        }
        Ok(base)
    }

    pub fn passages(&self) -> &[Passage] {
        &self.passages
    }

    pub fn notes(&self) -> &[Note] {
        &self.notes
    }

    fn insert_passage(&mut self, passage: Passage) {
        let position = self.passages.len();
        self.index
            .add_fields(&[(&passage.source, SOURCE_FIELD_WEIGHT), (&passage.text, 1.0)]);
        self.entries.push((Kind::Passage, position));
        self.id_to_index.insert(passage.id.clone(), position);
        self.passages.push(passage);
    }

    fn insert_note(&mut self, note: Note) {
        let question = note.question.as_deref().unwrap_or("");
        self.index
            .add_fields(&[(question, QUESTION_FIELD_WEIGHT), (&note.text, 1.0)]);
        self.entries.push((Kind::Note, self.notes.len()));
        self.notes.push(note);
    }

    pub fn import(&mut self, input: &Path) -> Result<usize, String> {
        let passages = read_lines::<Passage>(input)?;
        if let Some(bad) = passages
            .iter()
            .find(|passage| passage.id.is_empty() || passage.text.trim().is_empty())
        {
            return Err(format!("段落缺少 id 或正文：{}", bad.id));
        }
        // 按 id 去重，避免重复导入同一份语料导致倒排表膨胀。
        let mut fresh = Vec::with_capacity(passages.len());
        let mut batch_ids = HashSet::new();
        for passage in passages {
            if !self.id_to_index.contains_key(&passage.id) && batch_ids.insert(passage.id.clone()) {
                fresh.push(passage);
            }
        }
        if fresh.is_empty() {
            return Ok(0);
        }
        append_lines(&self.directory.join(PASSAGES), &fresh)?;
        let count = fresh.len();
        for passage in fresh {
            self.insert_passage(passage);
        }
        Ok(count)
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<Hit> {
        self.search_filtered(query, limit, None)
    }

    /// 按来源前缀可选过滤，并对习题段落适度降权、对近重复结果做去重。
    pub fn search_filtered(
        &self,
        query: &str,
        limit: usize,
        source_prefix: Option<&str>,
    ) -> Vec<Hit> {
        if limit == 0 {
            return Vec::new();
        }
        let asks_exercise =
            query.contains("习题") || query.contains("练习") || query.contains("例题");
        let pool = limit.saturating_mul(8).max(24);
        let mut hits: Vec<Hit> = self
            .index
            .search(query, pool)
            .into_iter()
            .filter_map(|(document, score)| {
                let mut hit = match self.entries[document as usize] {
                    (Kind::Passage, position) => {
                        let passage = &self.passages[position];
                        if let Some(prefix) = source_prefix
                            && !passage.source.contains(prefix)
                        {
                            return None;
                        }
                        let penalty = if !asks_exercise && is_exercise_passage(passage) {
                            EXERCISE_PENALTY
                        } else {
                            1.0
                        };
                        Hit {
                            kind: Kind::Passage,
                            id: passage.id.clone(),
                            source: passage.source.clone(),
                            text: passage.text.clone(),
                            score: score * penalty,
                        }
                    }
                    (Kind::Note, position) => {
                        if let Some(prefix) = source_prefix
                            && !"笔记".contains(prefix)
                        {
                            return None;
                        }
                        let note = &self.notes[position];
                        Hit {
                            kind: Kind::Note,
                            id: format!("note-{}", note.id),
                            source: "笔记".to_string(),
                            text: note.text.clone(),
                            score: score * NOTE_BOOST,
                        }
                    }
                };
                if hit.score <= 0.0 {
                    return None;
                }
                hit.score = hit.score.max(0.0);
                Some(hit)
            })
            .collect();
        hits.sort_by(|left, right| right.score.total_cmp(&left.score));
        dedup_hits(hits, limit)
    }

    /// 多子查询 Reciprocal Rank Fusion（RRF）：融合题干与各选项的检索排名，再做近重复去重。
    pub fn search_rrf(&self, queries: &[String], limit: usize) -> Vec<Hit> {
        if limit == 0 || queries.is_empty() {
            return Vec::new();
        }
        if queries.len() == 1 {
            return self.search(&queries[0], limit);
        }
        let per_query = limit.saturating_mul(5).max(16);
        let mut fused: HashMap<String, (Hit, f32)> = HashMap::new();
        for (q_idx, query) in queries.iter().enumerate() {
            if query.trim().is_empty() {
                continue;
            }
            // 主查询（完整题干）权重 1.4×，选项／补充查询权重 1.0×。
            let q_weight = if q_idx == 0 { 1.4 } else { 1.0 };
            for (rank, hit) in self
                .search_filtered(query, per_query, None)
                .into_iter()
                .enumerate()
            {
                let contrib = q_weight / (RRF_K + (rank + 1) as f32);
                fused
                    .entry(hit.id.clone())
                    .and_modify(|(_, total)| *total += contrib)
                    .or_insert((hit, contrib));
            }
        }
        let mut hits: Vec<Hit> = fused
            .into_values()
            .map(|(mut hit, score)| {
                hit.score = score;
                hit
            })
            .collect();
        hits.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then(left.id.cmp(&right.id))
        });
        dedup_hits(hits, limit)
    }

    pub fn support(&self, text: &str, sources: &[String]) -> f32 {
        let wanted: HashSet<String> = terms(text).into_iter().collect();
        if wanted.is_empty() {
            return 0.0;
        }
        let mut available = HashSet::new();
        for id in sources {
            if let Some(&position) = self.id_to_index.get(id) {
                available.extend(terms(&self.passages[position].text));
            }
        }
        // 大语料下按 IDF 加权，让实词（专业术语）比虚词占比更重；小语料退化为等权计数。
        let use_idf = self.index.len() >= 10;
        let (mut matched_weight, mut total_weight) = (0.0f32, 0.0f32);
        for term in &wanted {
            let weight = if use_idf {
                self.index.idf(term).max(0.1)
            } else {
                1.0
            };
            total_weight += weight;
            if available.contains(term) {
                matched_weight += weight;
            }
        }
        if total_weight > 0.0 {
            matched_weight / total_weight
        } else {
            0.0
        }
    }

    pub fn add_note(
        &mut self,
        text: &str,
        sources: Vec<String>,
        question: Option<String>,
    ) -> Result<Option<u64>, String> {
        let text = text.trim();
        if text.chars().count() < 4 {
            return Ok(None);
        }
        let key = normalized(text);
        if self.notes.iter().any(|note| normalized(&note.text) == key) {
            return Ok(None);
        }
        let id = self.notes.iter().map(|note| note.id).max().unwrap_or(0) + 1;
        let note = Note {
            id,
            text: text.to_string(),
            sources,
            question,
        };
        append_lines(&self.directory.join(NOTES), std::slice::from_ref(&note))?;
        self.insert_note(note);
        Ok(Some(id))
    }
}

fn is_exercise_passage(passage: &Passage) -> bool {
    let head: String = passage.text.chars().take(48).collect();
    ["习题", "练习", "课后作业", "复习参考题", "随堂练习"]
        .iter()
        .any(|tag| passage.source.contains(tag) || head.contains(tag))
}

fn dedup_hits(candidates: Vec<Hit>, limit: usize) -> Vec<Hit> {
    let mut kept: Vec<(Hit, HashSet<String>)> = Vec::with_capacity(limit);
    for hit in candidates {
        if kept.len() >= limit {
            break;
        }
        let set: HashSet<String> = terms(&hit.text).into_iter().collect();
        let duplicate = kept.iter().any(|(_, existing)| {
            if set.is_empty() || existing.is_empty() {
                return false;
            }
            let inter = set.intersection(existing).count();
            let union = set.len() + existing.len() - inter;
            union > 0 && (inter as f32 / union as f32) >= NEAR_DUP_JACCARD
        });
        if !duplicate {
            kept.push((hit, set));
        }
    }
    kept.into_iter().map(|(hit, _)| hit).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn scratch() -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "nncoss-knowledge-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        path
    }

    #[test]
    fn imported_passages_and_notes_survive_reopening() {
        let directory = scratch();
        let input = directory.with_extension("jsonl");
        fs::write(
            &input,
            "{\"id\":\"p1\",\"source\":\"高中/物理\",\"text\":\"牛顿第二定律：F = ma。\"}\n{\"id\":\"p2\",\"source\":\"初中/化学\",\"text\":\"水的化学式是 H2O。\"}\n",
        )
        .unwrap();
        let mut base = KnowledgeBase::open(&directory).unwrap();
        assert_eq!(base.import(&input).unwrap(), 2);
        let id = base
            .add_note(
                "加速度与合力成正比，与质量成反比。",
                vec!["p1".into()],
                Some("牛顿第二定律是什么".into()),
            )
            .unwrap();
        assert_eq!(id, Some(1));
        assert_eq!(
            base.add_note("加速度与合力成正比，与质量成反比。", Vec::new(), None)
                .unwrap(),
            None
        );
        assert_eq!(base.add_note("短", Vec::new(), None).unwrap(), None);
        let reopened = KnowledgeBase::open(&directory).unwrap();
        assert_eq!(reopened.passages().len(), 2);
        assert_eq!(reopened.notes().len(), 1);
        assert_eq!(reopened.notes()[0].sources, ["p1"]);
        let hits = reopened.search("合力 加速度", 2);
        assert_eq!(hits[0].kind, Kind::Note);
        assert_eq!(reopened.search("化学式", 1)[0].id, "p2");
        fs::remove_dir_all(&directory).unwrap();
        fs::remove_file(&input).unwrap();
    }

    #[test]
    fn support_measures_how_much_of_a_note_comes_from_its_sources() {
        let directory = scratch();
        let input = directory.with_extension("jsonl");
        fs::write(
            &input,
            "{\"id\":\"p1\",\"source\":\"初中/化学\",\"text\":\"不能用手接触药品，不要把鼻孔凑到容器口去闻药品的气味，不得尝任何药品的味道。\"}\n",
        )
        .unwrap();
        let mut base = KnowledgeBase::open(&directory).unwrap();
        base.import(&input).unwrap();
        let sources = vec!["p1".to_string()];
        assert!(base.support("取用药品时不能用手接触药品，不得尝药品的味道", &sources) > 0.65);
        assert!(base.support("三不原则是不碰眼睛、不留下残留", &sources) < 0.6);
        assert_eq!(base.support("不能用手接触药品", &[]), 0.0);
        assert_eq!(base.support("，。", &sources), 0.0);
        fs::remove_dir_all(&directory).unwrap();
        fs::remove_file(&input).unwrap();
    }

    #[test]
    fn import_rejects_passages_without_text() {
        let directory = scratch();
        let input = directory.with_extension("jsonl");
        fs::write(&input, "{\"id\":\"p1\",\"source\":\"x\",\"text\":\"  \"}\n").unwrap();
        let mut base = KnowledgeBase::open(&directory).unwrap();
        assert!(base.import(&input).is_err());
        assert!(base.passages().is_empty());
        fs::remove_dir_all(&directory).unwrap();
        fs::remove_file(&input).unwrap();
    }
}

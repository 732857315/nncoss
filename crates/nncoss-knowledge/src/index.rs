use std::collections::HashMap;

const K1: f32 = 1.2;
const B: f32 = 0.75;
/// 语料达到该文档数后，过滤出现在超过 25% 文档中的超高频套话词项。
const PRUNE_MIN_DOCS: usize = 20;
const PRUNE_MAX_DF_RATIO: f32 = 0.25;

const CJK_STOPWORDS: &str =
    "的了是在和有与不这那为也以之其对中上下来出到说就都要会可以或及等则把被让从于而但并如所者";

fn is_cjk(ch: char) -> bool {
    matches!(ch, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}')
}

fn is_greek(ch: char) -> bool {
    matches!(ch, '\u{0370}'..='\u{03ff}')
}

/// 统一全角 ASCII 与 Unicode 上下标数字（如 `H₂O` → `h2o`、`Ａ` → `a`），保留希腊数学符号。
fn normalize_char(ch: char) -> char {
    match ch {
        '\u{ff01}'..='\u{ff5e}' => char::from_u32(ch as u32 - 0xfee0).unwrap_or(ch),
        '₀' | '⁰' => '0',
        '₁' | '¹' => '1',
        '₂' | '²' => '2',
        '₃' | '³' => '3',
        '₄' | '⁴' => '4',
        '₅' | '⁵' => '5',
        '₆' | '⁶' => '6',
        '₇' | '⁷' => '7',
        '₈' | '⁸' => '8',
        '₉' | '⁹' => '9',
        '⁺' => '+',
        '⁻' => '-',
        _ => ch,
    }
}

fn flush_run(run: &mut Vec<char>, output: &mut Vec<String>) {
    match run.len() {
        0 => {}
        1 => output.push(run[0].to_string()),
        _ => output.extend(run.windows(2).map(|pair| pair.iter().collect::<String>())),
    }
    run.clear();
}

fn flush_word(word: &mut String, output: &mut Vec<String>) {
    if !word.is_empty() {
        output.push(std::mem::take(word));
    }
}

/// 兼容的基础词项切分：全角／上下标归一化，中文二元词、ASCII 词与希腊字母符号。
pub fn terms(text: &str) -> Vec<String> {
    let mut output = Vec::new();
    let mut run = Vec::new();
    let mut word = String::new();
    for ch in text
        .chars()
        .map(normalize_char)
        .flat_map(char::to_lowercase)
    {
        if is_cjk(ch) {
            flush_word(&mut word, &mut output);
            run.push(ch);
        } else if ch.is_ascii_alphanumeric() || is_greek(ch) {
            flush_run(&mut run, &mut output);
            word.push(ch);
        } else {
            flush_word(&mut word, &mut output);
            flush_run(&mut run, &mut output);
        }
    }
    flush_word(&mut word, &mut output);
    flush_run(&mut run, &mut output);
    output
}

fn flush_weighted_run(run: &mut Vec<char>, output: &mut Vec<(String, f32)>) {
    match run.len() {
        0 => {}
        1 => {
            let ch = run[0];
            if !CJK_STOPWORDS.contains(ch) {
                output.push((ch.to_string(), 0.7));
            }
        }
        _ => {
            // 三元词精确短语权重最高，二元词为主干，高区分度单字补充召回。
            for tri in run.windows(3) {
                output.push((tri.iter().collect(), 1.5));
            }
            for pair in run.windows(2) {
                output.push((pair.iter().collect(), 1.0));
            }
            for &ch in run.iter() {
                if !CJK_STOPWORDS.contains(ch) {
                    output.push((ch.to_string(), 0.35));
                }
            }
        }
    }
    run.clear();
}

fn flush_weighted_word(word: &mut String, output: &mut Vec<(String, f32)>) {
    if !word.is_empty() {
        output.push((std::mem::take(word), 1.2));
    }
}

/// 多粒度加权词项：中文三元词（1.5×）+ 二元词（1.0×）+ 非停用单字（0.35×）+ ASCII／希腊词（1.2×）。
pub fn weighted_terms(text: &str) -> Vec<(String, f32)> {
    let mut output = Vec::new();
    let mut run = Vec::new();
    let mut word = String::new();
    for ch in text
        .chars()
        .map(normalize_char)
        .flat_map(char::to_lowercase)
    {
        if is_cjk(ch) {
            flush_weighted_word(&mut word, &mut output);
            run.push(ch);
        } else if ch.is_ascii_alphanumeric() || is_greek(ch) {
            flush_weighted_run(&mut run, &mut output);
            word.push(ch);
        } else {
            flush_weighted_word(&mut word, &mut output);
            flush_weighted_run(&mut run, &mut output);
        }
    }
    flush_weighted_word(&mut word, &mut output);
    flush_weighted_run(&mut run, &mut output);
    output
}

#[derive(Default)]
pub struct Index {
    vocabulary: HashMap<String, u32>,
    /// 每个词项的倒排表：(文档编号, 跨字段加权词频)。
    postings: Vec<Vec<(u32, f32)>>,
    lengths: Vec<f32>,
    total: f64,
}

impl Index {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    /// 单个词项的 BM25 IDF（未出现过时返回默认高 IDF）。
    pub fn idf(&self, term: &str) -> f32 {
        let count = self.lengths.len() as f32;
        if count == 0.0 {
            return 1.0;
        }
        let frequency = self
            .vocabulary
            .get(term)
            .map(|&id| self.postings[id as usize].len() as f32)
            .unwrap_or(0.0);
        ((count - frequency + 0.5) / (frequency + 0.5) + 1.0).ln()
    }

    pub fn add(&mut self, text: &str) -> u32 {
        self.add_fields(&[(text, 1.0)])
    }

    /// BM25F 多字段索引：按字段权重累加词频（例如标题／来源 2.0×、正文 1.0×）。
    pub fn add_fields(&mut self, fields: &[(&str, f32)]) -> u32 {
        let document = self.lengths.len() as u32;
        let mut counts: HashMap<u32, f32> = HashMap::new();
        let mut length = 0.0f32;
        for &(text, field_weight) in fields {
            if text.is_empty() || field_weight <= 0.0 {
                continue;
            }
            let list = weighted_terms(text);
            length += list.len() as f32;
            for (term, term_weight) in list {
                let next = self.vocabulary.len() as u32;
                let id = *self.vocabulary.entry(term).or_insert(next);
                if id as usize == self.postings.len() {
                    self.postings.push(Vec::new());
                }
                *counts.entry(id).or_default() += field_weight * term_weight;
            }
        }
        for (term, count) in counts {
            self.postings[term as usize].push((document, count));
        }
        self.lengths.push(length);
        self.total += f64::from(length);
        document
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<(u32, f32)> {
        if self.lengths.is_empty() || limit == 0 {
            return Vec::new();
        }
        let doc_count = self.lengths.len();
        let count = doc_count as f32;
        let average = (self.total as f32 / count).max(1.0);
        let mut scores: HashMap<u32, f32> = HashMap::new();
        let mut seen: HashMap<String, f32> = HashMap::new();
        for (term, weight) in weighted_terms(query) {
            seen.entry(term)
                .and_modify(|existing| *existing = existing.max(weight))
                .or_insert(weight);
        }
        for (term, query_weight) in seen {
            let Some(&id) = self.vocabulary.get(&term) else {
                continue;
            };
            let list = &self.postings[id as usize];
            let frequency = list.len() as f32;
            if doc_count >= PRUNE_MIN_DOCS && frequency / count > PRUNE_MAX_DF_RATIO {
                continue;
            }
            let idf = ((count - frequency + 0.5) / (frequency + 0.5) + 1.0).ln();
            for &(document, tf) in list {
                let length = self.lengths[document as usize];
                let score = query_weight * idf * tf * (K1 + 1.0)
                    / (tf + K1 * (1.0 - B + B * length / average));
                *scores.entry(document).or_default() += score;
            }
        }
        let mut ranked: Vec<(u32, f32)> = scores.into_iter().collect();
        ranked.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
        ranked.truncate(limit);
        ranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terms_split_chinese_into_bigrams_and_keep_ascii_words() {
        assert_eq!(
            terms("牛顿第二定律 F=ma"),
            ["牛顿", "顿第", "第二", "二定", "定律", "f", "ma"]
        );
        assert_eq!(terms("水"), ["水"]);
        assert_eq!(terms("Python3 的 list"), ["python3", "的", "list"]);
        assert!(terms("，。!?").is_empty());
        // 全角、上下标与希腊字母归一化。
        assert_eq!(terms("Ｈ₂Ｏ 与 Δθ"), ["h2o", "与", "δθ"]);
    }

    #[test]
    fn search_ranks_the_matching_document_first() {
        let mut index = Index::new();
        index.add("光合作用是绿色植物利用光能把二氧化碳和水转化为有机物的过程。");
        index.add("牛顿第二定律指出物体的加速度与所受合力成正比。");
        index.add("二分查找每次把搜索区间缩小一半。");
        let hits = index.search("什么是牛顿第二定律", 3);
        assert_eq!(hits[0].0, 1);
        assert!(index.search("量子纠缠", 3).is_empty());
        assert_eq!(index.search("二分查找", 1).len(), 1);
    }

    #[test]
    fn multi_field_boosts_source_headings_over_body_mentions() {
        let mut index = Index::new();
        index.add_fields(&[
            ("高中/生物/呼吸作用", 2.0),
            ("细胞吸收氧气并释放能量，与光合作用相反。", 1.0),
        ]);
        index.add_fields(&[
            ("高中/生物/光合作用", 2.0),
            ("叶绿体将光能转化为化学能。", 1.0),
        ]);
        let hits = index.search("光合作用", 2);
        assert_eq!(hits[0].0, 1);
    }

    #[test]
    fn empty_index_returns_nothing() {
        let index = Index::new();
        assert!(index.is_empty());
        assert!(index.search("任何问题", 5).is_empty());
    }
}

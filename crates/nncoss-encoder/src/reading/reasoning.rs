//! Shared encoder recurrence. The question stays fixed while the evidence
//! mixture changes. Neither the state nor a candidate answer is a new fact.
use super::{Device, Line, Passage, Reader, Turn};
use crate::{conversation::features, dialogue::phones::read};
use serde_json::{Value, json};

pub(super) struct Focus {
    pub scores: Vec<i32>,
    pub trace: Value,
}

fn cosine(a: &[f32], b: &[f32]) -> i16 {
    let product = a.iter().zip(b).map(|(u, v)| u * v).sum::<f32>();
    (32.0 * product.clamp(0., 1.)).round() as i16
}

// Parallel clauses often share part of a name. A character that distinguishes
// two answers need not be the whole answer. Look for the nearest question
// boundary in the source, keeping the complete clause if it is ambiguous.
fn complete_span(source: &Line, query: &Line, span: &str) -> String {
    if span.is_ascii() || span.chars().count() != 1 {
        return span.to_owned();
    }
    let Some(at) = source.words.iter().position(|w| w == span) else {
        return span.to_owned();
    };
    let mut start = at;
    let mut end = at + 1;
    while start > 0 && !query.words.contains(&source.words[start - 1]) {
        start -= 1;
    }
    while end < source.words.len() && !query.words.contains(&source.words[end]) {
        end += 1;
    }
    let left = start == 0
        || (start >= 2 && super::contains(&query.words, &source.words[start - 2..start]));
    let right = end == source.words.len()
        || (end + 2 <= source.words.len()
            && super::contains(&query.words, &source.words[end..end + 2]));
    // Only repair an immediate neighbour. With a larger gap the boundary
    // may cross a relation in the source, so retain its complete wording.
    if left && right && end - start <= 2 && source.words.iter().filter(|w| *w == span).count() == 1
    {
        source.fragment(&(start..end)).to_owned()
    } else {
        source.raw.clone()
    }
}

impl Reader {
    pub(super) fn has_semantic(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.semantic.is_some()
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }
    pub(super) fn attend(
        &self,
        query: &str,
        evidence: &[&str],
        device: &Device,
    ) -> Result<Focus, String> {
        if evidence.is_empty() || evidence.len() > 8 {
            return Err("复核证据数量越界".into());
        }
        let words = read(query);
        let mut rows = evidence
            .iter()
            .map(|s| {
                let mut row = features(&words, &read(s));
                row[6..].fill(0);
                row
            })
            .collect::<Vec<_>>();
        #[cfg(not(target_arch = "wasm32"))]
        let (anchor, vectors, parameters) = if let Some(net) = &self.semantic {
            let anchor = net.encode(query, device)?;
            let mut all = Vec::new();
            for &s in evidence {
                let x = if s == query {
                    anchor.clone()
                } else {
                    net.encode(s, device)?
                };
                all.push(x);
            }
            (anchor, all, net.parameters())
        } else {
            (vec![], vec![], (0usize, 0usize))
        };
        #[cfg(target_arch = "wasm32")]
        let (anchor, vectors, parameters): (Vec<f32>, Vec<Vec<f32>>, _) =
            (vec![], vec![], (0usize, 0usize));
        for (r, v) in rows.iter_mut().zip(&vectors) {
            r[3] = cosine(&anchor, v);
        }
        let mut state = anchor.clone();
        let mut rounds = 0;
        let mut old = Vec::new();
        let mut stop = "budget";
        let scores = loop {
            rounds += 1;
            for (row, v) in rows.iter_mut().zip(&vectors) {
                row[5] = cosine(&state, v);
            }
            let values = self
                .dialogue
                .run(device, &rows)?
                .into_iter()
                .map(|x| x as i32)
                .collect::<Vec<_>>();
            if vectors.is_empty() {
                stop = "lexical";
                break values;
            }
            if old == values {
                stop = "stable";
                break values;
            }
            if rounds == 5 {
                break values;
            }
            // The shared projection selects a mixture over evidence, not
            // over the model's vocabulary. Keep the question as an anchor.
            let min = values.iter().copied().min().unwrap();
            let mass = values.iter().map(|v| (v - min + 1) as f32).sum::<f32>();
            state.clone_from(&anchor);
            for (v, &score) in vectors.iter().zip(&values) {
                let w = 0.5 * (score - min + 1) as f32 / mass;
                for (x, y) in state.iter_mut().zip(v) {
                    *x += w * y;
                }
            }
            let scale = state
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(f32::EPSILON);
            for x in &mut state {
                *x /= scale;
            }
            old = values;
        };
        let trace = json!({"passes":rounds,"stop":stop,"candidates":scores.len(),
            "attention_parameters":parameters.0,"embedding_table":parameters.1,
            "width":self.dialogue.width()});
        Ok(Focus { scores, trace })
    }

    // Score in the original passage so contrasts and bridge features are
    // preserved. Do not disturb answers that depend on a second source.
    pub(super) fn focused_span(
        &self,
        doc: &Passage,
        q: &Line,
        index: usize,
        device: &Device,
    ) -> Result<Option<String>, String> {
        let mut origins = vec![];
        let choices = doc.options_with_sources(&q.raw, |i| origins.push(i))?;
        let Some(top) = self.policy.choose(Some(device), &choices.rows)? else {
            return Ok(None);
        };
        if choices.rows[top][3] > 0 {
            return Ok(None);
        }
        let source = &doc.lines[index];
        let min_link = choices.rows[top][1];
        let mut rows = vec![];
        let mut spans = vec![];
        for ((row, span), origin) in choices.rows.into_iter().zip(choices.spans).zip(origins) {
            if origin == index && row[1] >= min_link {
                rows.push(row);
                spans.push(span);
            }
        }
        Ok(self
            .policy
            .choose(Some(device), &rows)?
            .map(|i| complete_span(source, q, &spans[i])))
    }

    // A contrast within one sentence is invisible to a sentence-level
    // reader. Use parallel parts as a temporary passage. Selection still
    // needs an unambiguous textual anchor and a listener-verified span.
    pub(super) fn refocus(
        &self,
        doc: &Passage,
        q: &Line,
        device: &Device,
    ) -> Result<Option<Turn>, String> {
        let mut resolved = None;
        for (index, source) in doc.lines.iter().enumerate() {
            if source.raw.contains(['“', '”', '「', '」', '"', '？', '?']) {
                continue;
            }
            let mut parts = vec![];
            for part in source.raw.split(['，', ',', '；', ';']).map(str::trim) {
                if let Ok(l) = Line::new(part)
                    && l.words.len() >= 3
                {
                    parts.push(part.to_owned())
                }
            }
            if !(2..=6).contains(&parts.len()) {
                continue;
            }
            let passage = Passage::new(&parts)?;
            if !passage.pairs.iter().any(|(_, _, p)| p.len() >= 2) {
                continue;
            }
            let Some(span) = self.answer(&parts, &q.raw, device)? else {
                continue;
            };
            let valid = passage
                .lines
                .iter()
                .enumerate()
                .filter(|(_, line)| line.raw.contains(&span) && super::exchange::supported(line, q))
                .collect::<Vec<_>>();
            let [(k, line)] = valid.as_slice() else {
                continue;
            };
            let Some(meaning) = passage.pairs.iter().find_map(|(i, j, p)| {
                if p.len() < 2 || (*i != *k && *j != *k) {
                    return None;
                }
                let changed = p
                    .iter()
                    .map(|a| if *i == *k { &a.left } else { &a.right })
                    .collect::<Vec<_>>();
                let anchor = changed
                    .iter()
                    .any(|s| super::contains(&q.words, &line.words[(*s).clone()]));
                let new = changed.iter().any(|s| line.fragment(s) == span);
                (anchor && new && !q.raw.contains(&span)).then(|| complete_span(line, q, &span))
            }) else {
                continue;
            };
            let refs = parts.iter().map(String::as_str).collect::<Vec<_>>();
            let focus = self.attend(&q.raw, &refs, device)?;
            if focus
                .scores
                .iter()
                .enumerate()
                .any(|(id, &v)| id != *k && v >= focus.scores[*k])
            {
                continue;
            }
            if resolved.is_some() {
                return Ok(None);
            }
            resolved = Some(Turn {
                reply: Some(meaning),
                expression: Some(
                    json!({"mode":"contrast","source":index,"part":k,"encoder":focus.trace}),
                ),
                ..Default::default()
            });
        }
        Ok(resolved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn focused_selection_only_uses_the_winning_source() {
        let passage =
            Passage::new(&["东边树下有蓝伞".to_string(), "西边树下有红伞".to_string()]).unwrap();
        let q = Line::new("树下有什么？").unwrap();
        let reader = Reader::default();
        for i in 0..2 {
            let answer = reader
                .focused_span(&passage, &q, i, &Device::Cpu)
                .unwrap()
                .unwrap();
            assert!(passage.lines[i].raw.contains(&answer));
            assert!(!passage.lines[1 - i].raw.contains(&answer));
        }
    }
    #[test]
    fn partial_contrasts_recover_shared_name_boundaries() {
        let s = Line::new("红帽子给了小雅").unwrap();
        assert_eq!(
            complete_span(&s, &Line::new("红帽子给了谁？").unwrap(), "雅"),
            "小雅"
        );
        assert_eq!(
            complete_span(&s, &Line::new("红帽子呢？").unwrap(), "雅"),
            s.raw
        );
        let s = Line::new("青岩路通向东港").unwrap();
        assert_eq!(
            complete_span(&s, &Line::new("哪条路通向东港？").unwrap(), "青"),
            "青岩"
        );
    }
}

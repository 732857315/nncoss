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
                (anchor && new && !q.raw.contains(&span)).then_some(span.clone())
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

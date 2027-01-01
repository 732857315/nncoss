//! Only the native host has a network client. The learner chooses an index
//! among links returned by a public article, never a URL, command or free-form query.
use super::{feed, wiki};
use nncoss_encoder::reading::Study;
use nncoss_nn::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::thread::{self, JoinHandle};

#[derive(Default, Serialize, Deserialize)]
pub struct History {
    attempts: u64,
    pages: u64,
    experiments: u64,
    errors: u64,
    streak: u32,
    retry_at: u64,
    next: [Vec<(u64, String)>; 2],
    recent: Vec<(bool, u64)>,
    last: Value,
    error: Option<String>,
}

#[derive(Default)]
pub struct Online {
    pending: Option<JoinHandle<Result<wiki::Article, String>>>,
}

impl History {
    fn complete(
        &mut self,
        english: bool,
        article: wiki::Article,
        study: &mut Study,
        device: &Device,
    ) -> Result<bool, String> {
        if super::explore::blocked(&article.title) || super::explore::blocked(&article.text) {
            return Err("跳过考试资料".into());
        }
        let lane = usize::from(english);
        let domain = if english { "en" } else { "zh" };
        let url = format!("https://{domain}.wikipedia.org/?curid={}", article.id);
        self.pages += 1;
        self.recent.push((english, article.id));
        if self.recent.len() > 128 {
            self.recent.remove(0);
        }
        let mut paragraphs = feed::passages(&article.text);
        if paragraphs.is_empty() {
            // Long introductory sentences may have no full stops in the budget.
            paragraphs = feed::passages(&article.text.replace(['；', ';', '，', ','], "\n"));
        }
        let lines = paragraphs.into_iter().next().unwrap_or_default();
        let mut experiment = Value::Null;
        if !lines.is_empty() {
            study.investigate(&lines, device)?;
            let log = &study.summary()["inquiry"];
            if log["last"]["attempt"] == log["attempts"] {
                experiment = log["last"].clone();
                self.experiments += 1;
            }
        }
        let missing = if experiment["recorded"] == 2 && experiment["both_correct"] == false {
            (0..2)
                .find(|&i| experiment["predictions"][i] != experiment["evidence"][i])
                .and_then(|i| experiment["evidence"][i].as_str())
        } else {
            None
        };
        let mut choices = article
            .links
            .into_iter()
            .filter(|(_, title)| !super::explore::blocked(title))
            .filter(|(id, _)| *id != 0 && !self.recent.contains(&(english, *id)))
            .take(48)
            .collect::<Vec<_>>();
        let count = choices.len();
        let titles = choices.iter().map(|(_, t)| t.clone()).collect::<Vec<_>>();
        let selected = study
            .reader()
            .select_topic(&titles, &lines, missing, device)?;
        let queue = &mut self.next[lane];
        // Preserve a few unused alternatives in case a link leads to a dead end.
        if let Some(i) = selected {
            let chosen = choices.swap_remove(i);
            queue.retain(|(id, _)| *id != chosen.0 && !self.recent.contains(&(english, *id)));
            queue.truncate(12);
            for candidate in choices.into_iter().take(3) {
                if !queue.iter().any(|(id, _)| *id == candidate.0) {
                    queue.push(candidate);
                }
            }
            queue.push(chosen);
        }
        self.last = json!({"source":url,"title":article.title,"sentences":lines.len(),
            "choices":count,"selected":selected,"next":queue.last(),"experiment":experiment});
        self.streak = 0;
        self.error = None;
        Ok(!lines.is_empty())
    }

    fn failure(&mut self, now: u64, message: String) {
        self.errors += 1;
        self.streak = (self.streak + 1).min(6);
        self.retry_at = now.saturating_add(60 << self.streak);
        self.error = Some(
            message
                .chars()
                .filter(|c| !c.is_control())
                .take(240)
                .collect(),
        );
    }

    pub fn summary(&self, enabled: bool, worker: &Online) -> Value {
        json!({"enabled":enabled,"in_flight":worker.pending.is_some(),"attempts":self.attempts,
            "pages":self.pages,"experiments":self.experiments,"errors":self.errors,
            "retry_at":self.retry_at,"error":self.error,"last":self.last})
    }
}

impl Online {
    pub fn tick(&mut self, now: u64, h: &mut History, study: &mut Study, device: &Device) -> bool {
        if let Some(handle) = self.pending.as_ref() {
            if !handle.is_finished() {
                return false;
            }
            let english = h.attempts.is_multiple_of(2);
            let result = self
                .pending
                .take()
                .unwrap()
                .join()
                .map_err(|_| "网页线程意外结束".to_string())
                .and_then(|x| x)
                .and_then(|a| h.complete(english, a, study, device));
            return match result {
                Ok(used) => used,
                Err(e) => {
                    h.failure(now, e);
                    false
                }
            };
        }
        if now < h.retry_at {
            return false;
        }
        let english = h.attempts % 2 == 1;
        let id = h.next[usize::from(english)].pop().map_or(0, |v| v.0);
        h.attempts += 1;
        h.retry_at = now.saturating_add(60);
        match thread::Builder::new()
            .name("nncoss-reading".into())
            .spawn(move || wiki::fetch(english, id))
        {
            Ok(handle) => self.pending = Some(handle),
            Err(e) => h.failure(now, e.to_string()),
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn article_transfer_keeps_source_and_uses_only_unseen_ids() {
        let mut h = History::default();
        let mut study = Study::default();
        let page = wiki::Article {
            id: 42,
            title: "记录".into(),
            text: "北岸记录钟声。南岸记录笛声。钟声在清晨响起。笛声在傍晚响起。".into(),
            links: vec![
                (42, "记录".into()),
                (79, "钟声".into()),
                (88, "笛声".into()),
            ],
        };
        assert!(h.complete(false, page, &mut study, &Device::Cpu).unwrap());
        assert_eq!(h.pages, 1);
        assert_eq!(h.experiments, 1);
        assert!(h.last["source"].as_str().unwrap().ends_with("curid=42"));
        assert_eq!(h.last["choices"], 2);
        let saved = serde_json::to_vec(&h).unwrap();
        let mut h: History = serde_json::from_slice(&saved).unwrap();
        assert!(matches!(h.next[0].pop().unwrap().0, 79 | 88));
        assert!(h.next[1].is_empty());
        h.failure(17, "offline".into());
        assert_eq!(h.retry_at, 137);
        assert!(!Online::default().tick(18, &mut h, &mut study, &Device::Cpu));
        assert_eq!(h.attempts, 0);
    }
}

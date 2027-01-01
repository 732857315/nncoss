//! Opt-in teacher material only. Nothing reads a chat window, transcript or network
//! response here. Keep the passages out of the ordinary reply library.
use super::scenes::{self, Passage, Position};
use nncoss_encoder::reading::Study;
use nncoss_nn::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

// Only a cursor and counts survive restart. Resolve the next file by name and
// paragraph so deleting a file cannot make a stale utterance reappear.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Progress {
    last: Option<Position>,
    processed: u64,
    failures: u64,
}

#[derive(Default)]
pub struct Listening {
    dir: Option<PathBuf>,
    refreshed: Option<Instant>,
    snapshot: scenes::Snapshot,
    catalog: scenes::Catalog,
    updates: u64,
    scan_errors: usize,
}

fn source((name, number): &Position) -> String {
    format!("{name}#{number}")
}

impl Listening {
    pub fn new(
        dir: Option<PathBuf>,
        feed: Option<&Path>,
        conversations: Option<&Path>,
    ) -> Result<Self, String> {
        if let Some(path) = &dir {
            fs::create_dir_all(path).map_err(|e| e.to_string())?;
            scenes::separate(path, feed, conversations)?;
        }
        Ok(Self {
            dir,
            ..Self::default()
        })
    }

    // The reader keeps its learned numerical projection across reloads, but
    // its external language evidence must track the entire active directory.
    pub fn refresh(&mut self) -> Option<Vec<&[String]>> {
        let dir = self.dir.as_deref()?;
        if self
            .refreshed
            .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
        {
            return None;
        }
        self.refreshed = Some(Instant::now());
        let (files, errors) = scenes::scan(dir).unwrap_or_else(|_| (scenes::Snapshot::new(), 1));
        self.scan_errors = errors;
        if self.updates > 0 && files == self.snapshot {
            return None;
        }
        self.snapshot = files;
        self.updates += 1;
        self.catalog = scenes::Catalog::from_files(&self.snapshot);
        Some(self.catalog.lines())
    }

    fn next(&self, progress: &Progress) -> Option<&Passage> {
        let index = progress.last.as_ref().map_or(0, |last| {
            self.catalog
                .passages
                .partition_point(|(key, _)| key <= last)
        });
        self.catalog
            .passages
            .get(index)
            .or_else(|| self.catalog.passages.first())
    }

    pub fn summary(&self, progress: &Progress) -> Value {
        json!({
            "enabled": self.dir.is_some(), "files":self.catalog.files, "segments":self.catalog.passages.len(),
            "updates":self.updates, "processed":progress.processed,
            "errors":progress.failures.saturating_add((self.catalog.invalid + self.scan_errors) as u64),
            "last_source":progress.last.as_ref().map(source),
            "next_source":self.next(progress).map(|(key,_)|source(key))
        })
    }

    pub fn tick(&self, progress: &mut Progress, study: &mut Study, device: &Device) -> bool {
        let Some((key, lines)) = self.next(progress) else {
            return false;
        };
        progress.last = Some(key.clone());
        if study.relay(lines, device).is_err() {
            progress.failures = progress.failures.saturating_add(1);
            return false;
        }
        progress.processed = progress.processed.saturating_add(1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);
    impl TestDir {
        fn new(tag: &str) -> Self {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
            fs::create_dir_all(&root).unwrap();
            let path = root.join(format!("listening-{tag}-{}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn scan(&self) -> Listening {
            let mut input = Listening::new(Some(self.0.clone()), None, None).unwrap();
            input.refresh().unwrap();
            input
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn reject_unreviewed_sources_and_malformed_groups() {
        let dir = TestDir::new("boundary");
        let good = r#"[["小犬在门口等我。","我推开了门。"]]"#;
        let path = dir.0.join("walk.JSON");
        fs::write(&path, format!("\u{feff}{good}")).unwrap();
        fs::write(dir.0.join("ignore.txt"), good).unwrap();
        fs::create_dir(dir.0.join("private")).unwrap();
        fs::write(dir.0.join("private/ignore.json"), good).unwrap();
        for (name, data) in [
            ("blocked.json", r#"[["高 考","招生说明"]]"#),
            ("试卷.json", good),
            ("command.json", r#"[["你好。"," /open something"]]"#),
            ("single.json", r#"[["一句。"]]"#),
            ("bad.json", r#"[["甲","乙"],["甲",""]]"#),
            ("trace.json", r#"{"reply":"甲","question":"乙"}"#),
        ] {
            fs::write(dir.0.join(name), data).unwrap();
        }
        assert!(Listening::new(Some(dir.0.clone()), Some(&dir.0), None).is_err());
        assert!(Listening::new(Some(dir.0.clone()), None, Some(&path)).is_err());
        let input = dir.scan();
        let status = input.summary(&Progress::default());
        assert_eq!(status["files"], json!(["walk.JSON"]));
        assert_eq!(status["segments"], 1);
        assert_eq!(status["errors"], 6);
        assert!(!status.to_string().contains("小犬"));
    }

    #[test]
    fn scene_refresh_replaces_the_full_set_only_on_changes() {
        let dir = TestDir::new("reload");
        let mut input = Listening::new(Some(dir.0.clone()), None, None).unwrap();
        assert!(input.refresh().unwrap().is_empty());
        let path = dir.0.join("room.json");
        fs::write(
            &path,
            r#"[["小禾只好推开窗。","小禾不得不推开窗。"],["小宁只好跑着上学。","小宁不得不跑着上学。"]]"#,
        )
        .unwrap();
        input.refreshed = None;
        let lines = input.refresh().unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], ["小禾只好推开窗。", "小禾不得不推开窗。"]);
        let mut study = Study::default();
        let projection = json!(study.reader());
        study.set_scenes(&lines).unwrap();
        assert_eq!(projection, json!(study.reader()));
        input.refreshed = None;
        assert!(input.refresh().is_none());
        fs::remove_file(path).unwrap();
        input.refreshed = None;
        let cleared = input.refresh().unwrap();
        assert!(cleared.is_empty());
        study.set_scenes(&cleared).unwrap();
        assert!(input.refresh().is_none());
    }

    #[test]
    fn rotation_resumes_and_drops_removed_material() {
        let dir = TestDir::new("resume");
        let a = dir.0.join("a.json");
        let b = dir.0.join("b.json");
        fs::write(&b, r#"[["Mira opens a box.","The box holds a flute."]]"#).unwrap();
        fs::write(
            &a,
            r#"[["晨风吹动纸船。","纸船穿过石桥。"],["沙滩上落着羽毛。","羽毛沾了水。"]]"#,
        )
        .unwrap();
        let mut study = Study::default();
        let mut cursor = Progress::default();
        assert!(!Listening::default().tick(&mut cursor, &mut study, &Device::Cpu));
        let input = dir.scan();
        assert!(input.tick(&mut cursor, &mut study, &Device::Cpu));
        assert_eq!(input.summary(&cursor)["last_source"], "a.json#1");
        let mut saved: Progress = serde_json::from_value(json!(cursor)).unwrap();
        let mut resumed = dir.scan();
        assert_eq!(resumed.summary(&saved)["next_source"], "a.json#2");
        fs::remove_file(&a).unwrap();
        resumed.refreshed = None;
        resumed.refresh().unwrap();
        assert!(resumed.tick(&mut saved, &mut study, &Device::Cpu));
        let status = resumed.summary(&saved);
        assert_eq!(status["last_source"], "b.json#1");
        assert_eq!(status["next_source"], "b.json#1");
        assert_eq!(status["processed"], 2);
        fs::write(&b, b"invalid").unwrap();
        resumed.refreshed = None;
        resumed.refresh().unwrap();
        assert!(!resumed.tick(&mut saved, &mut study, &Device::Cpu));
        assert!(resumed.summary(&saved)["next_source"].is_null());
        assert_eq!(study.summary()["dialogue"]["attempts"], 0);
        assert_eq!(study.summary()["inquiry"]["attempts"], 0);
    }

    #[test]
    fn only_the_second_mixed_slot_uses_teacher_material_even_across_restart() {
        use super::super::{Options, run};
        let dir = TestDir::new("slots");
        let lessons = dir.0.join("listening");
        fs::create_dir(&lessons).unwrap();
        fs::write(
            lessons.join("room.json"),
            r#"[["星河在阳台看星星。","小禾在客厅画星星。"],["松鼠跳上了木桥。","木桥搭在溪流上。"]]"#,
        ).unwrap();
        let book = dir.0.join("practice.json");
        fs::write(&book, json!([
            {"context":["南山有松树。","北山有竹子。"],"question":"南山有什么？","answer":"松树"},
            {"context":["东边吹暖风。","西边吹冷风。"],"question":"西边吹什么？","answer":"冷风"}
        ]).to_string()).unwrap();
        let state = dir.0.join("state");
        let run_for = |ticks| {
            run(Options {
                dir: state.clone(),
                records: dir.0.join("logs"),
                reading: Some(book.clone()),
                listening: Some(lessons.clone()),
                interval: Duration::ZERO,
                limit: Some(ticks),
                policy: None,
                conversations: None,
                feed: None,
                articles: None,
                web: false,
                explore: None,
            })
            .unwrap();
            serde_json::from_slice::<Value>(&fs::read(state.join("status.json")).unwrap()).unwrap()
        };
        assert_eq!(run_for(1)["listening"]["processed"], 0);
        let first = run_for(1);
        assert_eq!(first["listening"]["last_source"], "room.json#1");
        assert_eq!(first["conversations_enabled"], false);
        assert_eq!(first["feed"]["processed"], 0);
        assert_eq!(run_for(3)["listening"]["processed"], 1);
        let second = run_for(1);
        assert_eq!(second["listening"]["processed"], 2);
        assert_eq!(second["listening"]["last_source"], "room.json#2");
    }
}

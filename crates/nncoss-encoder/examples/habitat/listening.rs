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

// Reuse the reviewed-scene loader with an independent snapshot and clock.
// Ambient conversations never have a lesson cursor or an ordinary reading slot.
pub struct Ambient(Listening);

impl Ambient {
    pub fn new(
        dir: Option<PathBuf>,
        lessons: &Listening,
        feed: Option<&Path>,
        conversations: Option<&Path>,
    ) -> Result<Self, String> {
        let input = Listening::new(dir, None, None)?;
        if let Some(path) = &input.dir {
            scenes::separate(path, lessons.dir.as_deref(), None)
                .and_then(|()| scenes::separate(path, feed, conversations))
                .map_err(
                    |_| "--ambient 需要与 --listening、--feed 和 --conversations 分开的独立目录",
                )?;
        }
        Ok(Self(input))
    }

    pub fn refresh(&mut self, study: &mut Study) -> Result<(), String> {
        if let Some(scenes) = self.0.refresh() {
            study.set_ambient(&scenes)?;
        }
        Ok(())
    }

    pub fn summary(&self) -> Value {
        let input = &self.0;
        json!({
            "enabled":input.dir.is_some(), "files":input.catalog.files.len(),
            "segments":input.catalog.passages.len(), "updates":input.updates,
            "errors":input.catalog.invalid + input.scan_errors
        })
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
    fn a_reference_to_an_exam_is_not_an_exam_paper() {
        for line in [
            "终于，高考结束。",
            "高考之后，她坐火车去看海。",
            "After the Gaokao we walked home.",
        ] {
            assert!(!scenes::blocked(line));
        }
        for title in [
            "数学高考题",
            "高 考 试 题",
            "Gaokao questions",
            "高考英语卷",
            "参考答案",
        ] {
            assert!(scenes::blocked(title));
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
            ("blocked.json", r#"[["高 考","试题"]]"#),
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
    fn ambient_rejects_shared_directories() {
        let lessons = TestDir::new("main");
        let input = lessons.scan();
        let dir = TestDir::new("nearby");
        let noise = Some(dir.0.clone());
        let file = dir.0.join("conversations.json");
        fs::write(&file, "[]").unwrap();
        assert!(Ambient::new(Some(lessons.0.join(".")), &input, None, None).is_err());
        assert!(Ambient::new(noise.clone(), &input, Some(&dir.0.join(".")), None).is_err());
        assert!(Ambient::new(noise, &input, None, Some(&file)).is_err());
    }

    #[test]
    fn ambient_reloads_independently_and_drops_invalid_or_removed_data() {
        let dir = TestDir::new("ambient");
        let lessons = TestDir::new("ambient-main");
        let mut input = lessons.scan();
        let mut ambient = Ambient::new(Some(dir.0.clone()), &input, None, None).unwrap();
        let mut study = Study::default();
        let reader = json!(study.reader());
        let path = dir.0.join("chat.json");
        fs::write(
            &path,
            r#"[["伞放哪儿了？","在门旁。"],["谢谢。","不客气。"]]"#,
        )
        .unwrap();
        ambient.refresh(&mut study).unwrap();
        let status = ambient.summary();
        assert_eq!(status["files"], 1);
        assert_eq!(status["segments"], 2);
        assert_eq!(status["errors"], 0);
        assert!(!status.to_string().contains("伞"));
        assert_eq!(reader, json!(study.reader()));
        assert!(input.next(&Progress::default()).is_none());
        assert_eq!(study.summary()["dialogue"]["attempts"], 0);
        assert_eq!(study.summary()["inquiry"]["attempts"], 0);
        input.refreshed = None;
        assert!(input.refresh().is_none());
        ambient.0.refreshed = None;
        ambient.refresh(&mut study).unwrap();
        assert_eq!(ambient.summary()["updates"], 1);

        fs::write(&path, r#"[["有空吗？","/open something"]]"#).unwrap();
        ambient.0.refreshed = None;
        ambient.refresh(&mut study).unwrap();
        assert_eq!(ambient.summary()["segments"], 0);
        assert_eq!(ambient.summary()["errors"], 1);
        fs::write(&path, r#"[["好久不见。","最近还好吗？"]]"#).unwrap();
        ambient.0.refreshed = None;
        ambient.refresh(&mut study).unwrap();
        assert_eq!(ambient.summary()["segments"], 1);
        fs::remove_file(&path).unwrap();
        ambient.0.refreshed = None;
        ambient.refresh(&mut study).unwrap();
        assert_eq!(ambient.summary()["segments"], 0);
        assert_eq!(ambient.summary()["errors"], 0);
        assert_eq!(ambient.summary()["updates"], 4);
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
        let noise = dir.0.join("ambient");
        fs::create_dir(&noise).unwrap();
        fs::write(
            noise.join("street.json"),
            r#"[["晚饭吃什么？","面条吧。"]]"#,
        )
        .unwrap();
        let options = |ticks| Options {
            dir: state.clone(),
            records: dir.0.join("logs"),
            reading: Some(book.clone()),
            listening: Some(lessons.clone()),
            ambient: Some(noise.clone()),
            interval: Duration::ZERO,
            limit: Some(ticks),
            policy: None,
            conversations: None,
            feed: None,
            articles: None,
            web: false,
            explore: None,
        };
        assert!(
            run(Options {
                reading: None,
                ..options(1)
            })
            .unwrap_err()
            .contains("--ambient")
        );
        assert!(
            run(Options {
                listening: None,
                ..options(1)
            })
            .unwrap_err()
            .contains("--ambient")
        );
        let run_for = |ticks| {
            run(options(ticks)).unwrap();
            serde_json::from_slice::<Value>(&fs::read(state.join("status.json")).unwrap()).unwrap()
        };
        assert_eq!(run_for(1)["listening"]["processed"], 0);
        let first = run_for(1);
        assert_eq!(first["ambient"]["segments"], 1);
        assert_eq!(first["listening"]["segments"], 2);
        assert!(!first.to_string().contains("面条"));
        assert_eq!(first["listening"]["last_source"], "room.json#1");
        assert_eq!(first["conversations_enabled"], false);
        assert_eq!(first["feed"]["processed"], 0);
        assert_eq!(run_for(3)["listening"]["processed"], 1);
        let second = run_for(1);
        assert_eq!(second["listening"]["processed"], 2);
        assert_eq!(second["listening"]["last_source"], "room.json#2");
    }
}

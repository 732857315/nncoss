//! A clean, offline curriculum run. This binary has no input for tests or previous readers.
use nncoss_encoder::{reading::Study, validate_turn};
use nncoss_nn::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const STAGES: [&str; 3] = ["小学", "初中", "高中"];
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Unit {
    stage: String,
    subject: String,
    source: String,
    text: String,
}
impl Unit {
    fn check(&self) -> Result<usize> {
        let level = STAGES
            .iter()
            .position(|s| s == &self.stage)
            .ok_or("未知学段")?;
        let prefix = format!("{}/{}/", self.stage, self.subject);
        if self.subject.is_empty()
            || self.subject.contains(['/', '\\'])
            || !self.source.starts_with(&prefix)
            || self.text.len() > 65536
            || self.source.len() > 512
            || [
                "高考",
                "中考",
                "真题",
                "普通高等学校",
                "参考答案",
                "试卷",
                "gaokao",
                "考试题",
            ]
            .iter()
            .any(|s| self.text.to_lowercase().contains(s) || self.source.contains(s))
        {
            return Err("教材边界检查失败".into());
        }
        Ok(level)
    }
}

fn write(path: &Path, data: &impl Serialize) -> Result<()> {
    let tmp = path.with_extension("new");
    fs::write(&tmp, serde_json::to_vec(data)?)?;
    fs::rename(tmp, path)?;
    Ok(())
}

fn snapshot(
    dir: &Path,
    study: &Study,
    count: u64,
    stats: &BTreeMap<String, u64>,
    pass: u64,
) -> Result<()> {
    fs::create_dir(dir)?;
    study.validate()?;
    write(&dir.join("reader.json"), study.reader())?;
    write(&dir.join("study.json"), study)?;
    write(
        &dir.join("coverage.json"),
        &json!({"units":count,"passages":pass,"subjects":stats,"learning":study.summary()}),
    )
}

fn run(input: &Path, out: &Path) -> Result<()> {
    if input
        .file_name()
        .is_none_or(|n| n != "school-reading.jsonl")
    {
        return Err("需要独立的课本文件 school-reading.jsonl".into());
    }
    let src = BufReader::new(File::open(input)?);
    fs::create_dir(out)?;
    let mut study = Study::default();
    let mut notes = BufWriter::new(File::create_new(out.join("read.jsonl"))?);
    let mut count = 0u64;
    let mut pass = 0;
    let mut skipped = 0;
    let mut level = 0;
    let mut stats = BTreeMap::new();
    let start = Instant::now();
    snapshot(&out.join("start"), &study, 0, &stats, 0)?;
    for record in src.lines() {
        let data: Unit = serde_json::from_str(&record?)?;
        let next = data.check()?;
        if next != level {
            if next != level + 1 || count == 0 {
                return Err("教材顺序错误".into());
            }
            notes.flush()?;
            snapshot(
                &out.join(format!("stage-{}", level + 1)),
                &study,
                count,
                &stats,
                pass,
            )?;
            level = next;
        }
        let mut lines = data
            .text
            .lines()
            .map(str::trim)
            .filter(|s| validate_turn(s).is_ok())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if lines.len() < 2 {
            skipped += 1;
            continue;
        }
        let mut offset = 0;
        while offset < lines.len() {
            let size = if lines.len() - offset == 9 {
                7
            } else {
                8.min(lines.len() - offset)
            };
            study.investigate(&lines[offset..offset + size], &Device::Cpu)?;
            pass += 1;
            offset += size;
        }
        *stats
            .entry(format!("{}/{}", data.stage, data.subject))
            .or_default() += 1;
        count += 1;
        // Knowledge remains outside the numeric reader. Save only the pages actually seen.
        serde_json::to_writer(&mut notes, &std::mem::take(&mut lines))?;
        writeln!(notes)?;
        if count.is_multiple_of(200) {
            write(
                &out.join("status.json"),
                &json!({"stage":data.stage,"page":data.source,"units":count,
                "passages":pass,"elapsed":start.elapsed().as_secs(),"reading":study.summary()}),
            )?;
        }
    }
    notes.flush()?;
    if level != 2 || count == 0 {
        return Err("教材缺失".into());
    }
    snapshot(&out.join("stage-3"), &study, count, &stats, pass)?;
    let summary: Value = json!({"stage":"completed","units":count,"passages":pass,"excluded":skipped,"subjects":stats,
        "elapsed":start.elapsed().as_secs(),"reading":study.summary()});
    write(&out.join("status.json"), &summary)?;
    println!(
        "units={count}, passages={pass}, seconds={}",
        start.elapsed().as_secs()
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("school modelbook/knowledge/school-reading.jsonl model/course-new".into());
    }
    run(Path::new(&args[0]), Path::new(&args[1]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuse_mixed_sources() {
        let mut unit = Unit {
            stage: "小学".into(),
            subject: "科学".into(),
            source: "小学/科学/水".into(),
            text: "水会蒸发。".into(),
        };
        assert_eq!(unit.check().unwrap(), 0);
        unit.source = "高中/科学/水".into();
        assert!(unit.check().is_err());
        unit.source = "小学/科学/真题".into();
        assert!(unit.check().is_err());
    }
}

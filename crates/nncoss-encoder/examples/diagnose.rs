//! Offline paired replay of the reading part of habitat. No network, external
//! evaluation or write access to the checkpoint. Each arm exports its own reader.
//! --web is a JSON array of {slot, lines} or {slot, text}. Slot 0 is the first
//! mixed_ticks % 4 == 0 after the checkpoint. The supplied times are interventions,
//! not a reconstruction of network latency. Keep local input files fixed during replay.
#[path = "habitat/feed.rs"]
mod feed;
#[path = "habitat/materials.rs"]
pub mod materials;

use feed::{Feed, Progress};
use nncoss_encoder::{
    Brain,
    reading::{Case, Study},
};
use nncoss_nn::Device;
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const USAGE: &str = "diagnose --state CHECKPOINT_DIR --reading BOOK.json --web CAPTURE.json --ticks N --out NEW_DIR [--conversations BOOK.json] [--feed DIR] [--articles FILE.jsonl]";
const ARMS: [&str; 5] = ["local", "gap", "web", "gap_sync", "web_sync"];

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(serde_json::from_slice(
        bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes),
    )?)
}

#[derive(Deserialize)]
struct Envelope {
    generation: u64,
    checksum: u64,
    data: String,
}

#[derive(Deserialize)]
struct Start {
    reading: Study,
    mixed_ticks: u64,
    #[serde(default)]
    feed: Progress,
}

// Store::open would create a lock file in the source directory. Decode the same
// two slots read-only, including the generation, parity and FNV checks.
fn checkpoint(dir: &Path) -> Result<Envelope> {
    let mut best: Option<Envelope> = None;
    for slot in 0..2 {
        let path = dir.join(format!("checkpoint-{slot}.json"));
        if !path.try_exists()? {
            continue;
        }
        let decoded = (|| -> Result<Envelope> {
            let e: Envelope = read(&path)?;
            let hash = e
                .generation
                .to_le_bytes()
                .into_iter()
                .chain(e.data.bytes())
                .fold(0xcbf29ce484222325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
                });
            if e.generation == 0 || e.generation % 2 != slot || e.checksum != hash {
                return Err("checkpoint generation or checksum mismatched".into());
            }
            serde_json::from_str::<Start>(&e.data)?.reading.validate()?;
            Ok(e)
        })();
        match decoded {
            Ok(e)
                if best
                    .as_ref()
                    .is_none_or(|old| e.generation > old.generation) =>
            {
                best = Some(e)
            }
            Ok(_) => {}
            Err(err) => eprintln!("{}: {err}", path.display()),
        }
    }
    best.ok_or_else(|| "no valid reading checkpoint".into())
}

#[derive(Deserialize)]
struct Capture {
    slot: u64,
    lines: Option<Vec<String>>,
    text: Option<String>,
}

fn schedule(captures: Vec<Capture>, mixed: u64, ticks: u64) -> Result<BTreeMap<u64, Vec<String>>> {
    let mut events = BTreeMap::new();
    for c in captures {
        let lines = match (c.lines, c.text) {
            (Some(lines), None) => lines,
            (None, Some(text)) => feed::passages(&text)
                .into_iter()
                .next()
                .or_else(|| {
                    feed::passages(&text.replace(['；', ';', '，', ','], "\n"))
                        .into_iter()
                        .next()
                })
                .unwrap_or_default(),
            _ => return Err("give exactly one of lines or text for each capture".into()),
        };
        if !(2..=8).contains(&lines.len()) || events.insert(c.slot, lines).is_some() {
            return Err(format!("slot {} needs 2..8 sentences and a unique index", c.slot).into());
        }
    }
    let first = mixed.wrapping_neg() % 4;
    let count = ticks.saturating_sub(first).div_ceil(4);
    if events.is_empty() || events.keys().any(|&i| i >= count) {
        return Err(format!("need at least one capture and all slots in 0..{count}").into());
    }
    Ok(events)
}

// These are immutable, already observed ranking examples from the checkpoint.
// Evaluate only. Neither the labels nor the results enter the learning loop.
#[derive(Deserialize)]
struct Check {
    rows: Vec<[i16; 8]>,
    correct: Vec<bool>,
}

#[derive(Deserialize)]
struct Panel {
    memory: Vec<Check>,
    archive: Vec<Check>,
}

#[derive(PartialEq, Debug)]
struct Scores {
    recent: Vec<bool>,
    archive: Vec<bool>,
}

impl Panel {
    fn score(&self, study: &Study) -> Result<Scores> {
        let policy: Brain = serde_json::from_value(json!(study.reader())["policy"].take())?;
        let run = |checks: &[Check]| -> Result<Vec<bool>> {
            checks
                .iter()
                .map(|c| {
                    let i = policy
                        .choose(None, &c.rows)?
                        .ok_or("empty checkpoint example")?;
                    Ok(c.correct[i])
                })
                .collect()
        };
        Ok(Scores {
            recent: run(&self.memory)?,
            archive: run(&self.archive)?,
        })
    }
}

fn diff(a: &Scores, b: &Scores) -> Value {
    fn compare(left: &[bool], right: &[bool]) -> Value {
        let mut lost = vec![];
        let mut gained = vec![];
        for (i, (&x, &y)) in left.iter().zip(right).enumerate() {
            if x && !y {
                lost.push(i);
            }
            if y && !x {
                gained.push(i);
            }
        }
        json!({"total":left.len(),"before":left.iter().filter(|&&p|p).count(),
            "after":right.iter().filter(|&&p|p).count(),"lost":lost,"gained":gained})
    }
    json!({"recent":compare(&a.recent,&b.recent),"archive":compare(&a.archive,&b.archive)})
}

#[derive(Deserialize, Clone, Copy)]
struct Cursor {
    rng: u64,
    edits: u64,
}

fn cursor(study: &Study) -> Result<Cursor> {
    Ok(serde_json::from_slice(&serde_json::to_vec(study)?)?)
}

// Change only the serialized RNG in the diagnostic copy. Re-align before each
// learning event, since both choosing an experiment and editing consume draws.
fn align(study: &mut Study, rng: u64) -> Result<()> {
    let mut data = serde_json::to_value(&*study)?;
    data["rng"] = rng.into();
    *study = serde_json::from_value(data)?;
    Ok(())
}

struct Arm {
    name: &'static str,
    study: Study,
    feed: Feed,
    progress: Progress,
    cursor: Cursor,
    rng_offsets: u64,
    first_rng_offset: Option<u64>,
    events: Vec<Value>,
    changes: Vec<Value>,
}

impl Arm {
    fn new(name: &'static str, start: Start, mut feed: Feed) -> Result<Self> {
        feed.refresh();
        Ok(Self {
            name,
            cursor: cursor(&start.reading)?,
            study: start.reading,
            feed,
            progress: start.feed,
            rng_offsets: 0,
            first_rng_offset: None,
            events: vec![],
            changes: vec![],
        })
    }

    fn tick(&mut self, session: &Session, tick: u64, local_rng: u64) -> Result<()> {
        let mixed = session.mixed.wrapping_add(tick);
        let lane = mixed % 4;
        if lane == 3 {
            // habitat's independent environmental movement does not modify Study.
            return Ok(());
        }
        let before = self.cursor;
        let mut rng = before.rng;
        if rng != local_rng {
            self.rng_offsets += 1;
            self.first_rng_offset.get_or_insert(tick);
            if self.name.ends_with("_sync") {
                align(&mut self.study, local_rng)?;
                rng = local_rng;
            }
        }
        let slot = tick / 4;
        let capture = session.events.get(&slot).filter(|_| lane == 0);
        let device = &Device::Cpu;
        let kind = if let Some(lines) = capture.filter(|_| self.name != "local") {
            if self.name.starts_with("web") {
                self.study.investigate(lines, device)?;
                "web"
            } else {
                "gap"
            }
        } else if lane == 0
            && self
                .feed
                .investigate(&mut self.progress, &mut self.study, device)
        {
            "feed"
        } else if lane == 2 && self.feed.listen(&mut self.study, device)? {
            "dialogue"
        } else {
            self.study.step(&session.book, device)?;
            "practice"
        };
        self.cursor = cursor(&self.study)?;
        let edited = self.cursor.edits != before.edits;
        if let Some(lines) = capture {
            let summary = self.study.summary();
            let inquiry = &summary["inquiry"];
            let experiment = kind == "web" && inquiry["last"]["attempt"] == inquiry["attempts"];
            self.events.push(json!({"tick":tick,"slot":slot,"kind":kind,"sentences":lines.len(),
                "rng_advanced":rng != self.cursor.rng,"reading_edit":edited,
                "web_experiment":experiment,
                "web_recorded":if experiment { inquiry["last"]["recorded"].as_u64().unwrap_or(0) } else {0}}));
        }
        if edited {
            let after = session.panel.score(&self.study)?;
            self.changes.push(json!({"tick":tick,"kind":kind,
                "vs_start":diff(&session.initial,&after)}));
        }
        Ok(())
    }

    fn report(&self, session: &Session, end: &Scores) -> Value {
        let mut summary = self.study.summary();
        // Omit text from the last lesson and retain only numerical summaries.
        summary["last"] = Value::Null;
        summary["dialogue"]["last"] = Value::Null;
        summary["inquiry"]["last"] = Value::Null;
        json!({"summary":summary, "feed":self.feed.summary(&self.progress),
            "rng_end":self.cursor.rng.to_string(),"pre_tick_rng_offsets":self.rng_offsets,
            "first_pre_tick_rng_offset":self.first_rng_offset,
            "events":self.events,"reading_edits":self.changes,
            "vs_start":diff(&session.initial,end)})
    }
}

struct Session {
    mixed: u64,
    book: Vec<Case>,
    events: BTreeMap<u64, Vec<String>>,
    panel: Panel,
    initial: Scores,
}

fn compare(a: &Arm, b: &Arm, left: &Scores, right: &Scores) -> Value {
    let x = json!(a.study.reader());
    let y = json!(b.study.reader());
    json!({"from":a.name,"to":b.name,"same_policy":x["policy"]==y["policy"],
        "same_dialogue":x["dialogue"]==y["dialogue"],"same_rng":a.cursor.rng==b.cursor.rng,
        "fixed_checks":diff(left,right)})
}

fn main() -> Result<()> {
    let mut flags = BTreeMap::new();
    let mut args = env::args_os().skip(1);
    while let Some(key) = args.next() {
        let key = key.into_string().map_err(|_| USAGE)?;
        if !matches!(
            key.as_str(),
            "--state"
                | "--reading"
                | "--conversations"
                | "--feed"
                | "--articles"
                | "--ticks"
                | "--web"
                | "--out"
        ) || flags
            .insert(key, PathBuf::from(args.next().ok_or(USAGE)?))
            .is_some()
        {
            return Err(USAGE.into());
        }
    }
    let required = |key: &str| flags.get(key).ok_or(USAGE);
    let ticks: u64 = required("--ticks")?.to_str().ok_or(USAGE)?.parse()?;
    let output = required("--out")?;
    let snapshot = checkpoint(required("--state")?)?;
    let start: Start = serde_json::from_str(&snapshot.data)?;
    let book = read::<Vec<Case>>(required("--reading")?)?;
    Study::check_book(&book)?;
    let base = flags
        .get("--conversations")
        .map(|p| read::<Vec<Vec<String>>>(p))
        .transpose()?;
    if let Some(base) = &base {
        Study::check_conversations(base)?;
    }
    let base = base.unwrap_or_default();
    let dir = flags.get("--feed");
    if let Some(dir) = dir {
        materials::scan(dir)?;
    }
    let articles = flags.get("--articles");
    if let Some(path) = articles {
        materials::regular_file(path)?;
    }
    let panel: Panel = serde_json::from_slice(&serde_json::to_vec(&start.reading)?)?;
    let session = Session {
        mixed: start.mixed_ticks,
        events: schedule(read(required("--web")?)?, start.mixed_ticks, ticks)?,
        initial: panel.score(&start.reading)?,
        book,
        panel,
    };
    let mut arms = Vec::new();
    for name in ARMS {
        let feed = Feed::new(dir.cloned(), articles.cloned(), base.clone());
        arms.push(Arm::new(name, serde_json::from_str(&snapshot.data)?, feed)?);
    }
    fs::create_dir(output)
        .map_err(|e| format!("use a new output directory {}: {e}", output.display()))?;
    let export = |name: &str, study: &Study| -> Result<()> {
        let dir = output.join(name);
        fs::create_dir(&dir)?;
        fs::write(dir.join("reader.json"), serde_json::to_vec(study.reader())?)?;
        Ok(())
    };
    export("start", &start.reading)?;
    for tick in 0..ticks {
        let rng = arms[0].cursor.rng;
        for arm in &mut arms {
            arm.tick(&session, tick, rng)?;
        }
    }
    let mut results = BTreeMap::new();
    let mut scores = vec![];
    for arm in &arms {
        arm.study.validate()?;
        let end = session.panel.score(&arm.study)?;
        results.insert(arm.name, arm.report(&session, &end));
        scores.push(end);
        export(arm.name, &arm.study)?;
    }
    let contrast = |i: usize, j: usize| compare(&arms[i], &arms[j], &scores[i], &scores[j]);
    let same_dialogue = [3, 4]
        .iter()
        .all(|&i| contrast(0, i)["same_dialogue"] == true);
    let same_progress = arms[1..]
        .iter()
        .all(|arm| json!(arm.progress) == json!(arms[1].progress));
    let audit =
        json!({"synced_dialogue_equal":same_dialogue,"replacement_cursors_equal":same_progress});
    let comparisons = json!({"schedule":contrast(0,3),"content":contrast(3,4),
        "rng_after_web":contrast(4,2),"rng_after_gap":contrast(3,1),
        "natural_web":contrast(0,2),"natural_gap":contrast(0,1)});
    let report = json!({"generation":snapshot.generation,"checksum":snapshot.checksum.to_string(),
        "ticks":ticks,"mixed_ticks_start":session.mixed,"rng_start":cursor(&start.reading)?.rng.to_string(),
        "audit":audit,"arms":results,"comparisons":comparisons});
    fs::write(
        output.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", json!({"audit":audit,"comparisons":comparisons}));
    if !same_dialogue || !same_progress {
        return Err("counterfactual isolation check failed".into());
    }
    Ok(())
}

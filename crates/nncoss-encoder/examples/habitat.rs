//! 原生持续运行宿主。学习者无文件系统、命令或网络操作接口。
#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]
#[path = "habitat/explore.rs"]
mod explore;
#[path = "habitat/feed.rs"]
mod feed;
#[path = "habitat/hypothesis.rs"]
mod hypothesis;
#[path = "habitat/listening.rs"]
mod listening;
#[path = "habitat/materials.rs"]
pub mod materials;
#[path = "habitat/mind.rs"]
mod mind;
#[path = "habitat/online.rs"]
mod online;
#[path = "habitat/scenes.rs"]
mod scenes;
#[path = "habitat/store.rs"]
mod store;
#[path = "habitat/survey.rs"]
mod survey;
#[path = "habitat/terrain.rs"]
mod terrain;
#[path = "habitat/wiki.rs"]
mod wiki;
#[path = "habitat/world.rs"]
mod world;

use feed::{Feed, Progress};
use mind::{Journey, Mind};
use nncoss_encoder::{
    Brain,
    discovery::Inquiry,
    reading::{Case, Study},
};
use nncoss_nn::{Device, DeviceKind};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use store::Store;
use survey::{Lab, Survey};
use terrain::Terrain;
use world::{LEVELS, World};

#[derive(Serialize, Deserialize)]
struct State {
    version: u32,
    seed: u64,
    mind: Mind,
    trip: Option<Journey>,
    #[serde(default)]
    survey: Option<Survey>,
    #[serde(default)]
    reading: Study,
    // Retain the next activity across restarts, even for repeated one-tick runs.
    #[serde(default)]
    mixed_ticks: u64,
    #[serde(default)]
    feed: Progress,
    #[serde(default)]
    listening: listening::Progress,
    #[serde(default)]
    web: online::History,
    #[serde(default)]
    explore: explore::Journal,
}

enum Arena {
    Classic(World, Inquiry),
    Signals(Terrain, Lab),
}

impl State {
    fn new(policy: Brain, seed: u64) -> Self {
        Self {
            version: 2,
            seed,
            mind: Mind::new(policy, seed ^ 0x96e177e6533d4c21),
            trip: None,
            survey: Some(Survey::new(1, 0)),
            reading: Study::default(),
            mixed_ticks: 0,
            feed: Progress::default(),
            listening: listening::Progress::default(),
            web: online::History::default(),
            explore: explore::Journal::default(),
        }
    }

    fn restore(&self) -> Result<Arena, String> {
        self.mind.validate()?;
        self.reading.validate()?;
        match (self.version, &self.trip, &self.survey) {
            (1, Some(trip), None) => {
                // 原存档按原规则完成在途实验，直到复盘结束才迁移。
                let q = trip.restore()?;
                let world = world::new(trip.level, self.seed);
                if trip.trace.iter().any(|&[s, a, t]| world.step(s, a) != t) {
                    return Err("存档与环境规则不一致".into());
                }
                Ok(Arena::Classic(world, q))
            }
            (2, None, Some(survey)) => {
                let world = terrain::new(survey.rank, self.seed);
                let lab = survey.restore(|s, a| world.step(s, a))?;
                Ok(Arena::Signals(world, lab))
            }
            _ => Err("存档版本或任务类型不兼容".into()),
        }
    }

    fn position(&self) -> Value {
        if let Some(s) = &self.survey {
            return json!({"steps":self.mind.steps,"reviews":self.mind.reviews,
                "rank":s.rank,"shape":terrain::shape(s.rank),"at":s.at,"local_steps":s.steps,
                "width":self.mind.policy.width()});
        }
        let t = self.trip.as_ref().expect("validated classic state");
        json!({"steps":self.mind.steps,"reviews":self.mind.reviews,
            "level":t.level+1,"at":t.at(),"local_steps":t.trace.len(),
            "width":self.mind.policy.width()})
    }

    fn advance(&mut self, arena: &mut Arena, device: &Device) -> Result<bool, String> {
        let (rank, at) = match arena {
            Arena::Classic(world, q) => {
                let t = self.trip.as_mut().ok_or("旧行程缺失")?;
                if let Some(a) = t.choose(q, &self.mind.policy, device)? {
                    let to = world.step(t.at(), a);
                    t.observe(q, a, to)?;
                    self.mind.steps += 1;
                    return Ok(false);
                }
                let k = 1 << LEVELS[t.level].action_bits;
                if q.predictions()
                    .iter()
                    .enumerate()
                    .any(|(i, &p)| p != Some(world.step(i / k, i % k)))
                {
                    return Err("环境不符合旧依赖假设".into());
                }
                self.mind.reflect(t, q, device)?;
                (1, t.at())
            }
            Arena::Signals(world, lab) => {
                let s = self.survey.as_mut().ok_or("行程缺失")?;
                if let Some(a) = s.choose(lab, &self.mind.policy, device)? {
                    let prediction = lab.predict(s.at, a);
                    let to = world.step(s.at, a);
                    s.observe(lab, a, to, prediction)?;
                    self.mind.steps += 1;
                    return Ok(false);
                }
                (self.mind.reflect_survey(s, lab)?, s.at)
            }
        };
        let (nodes, _, bits) = terrain::shape(rank);
        self.seed = self.seed.wrapping_add(0x9e3779b97f4a7c15);
        self.survey = Some(Survey::new(rank, at % (nodes << bits)));
        self.trip = None;
        self.version = 2;
        *arena = Arena::Signals(terrain::new(rank, self.seed), Lab::new(rank));
        Ok(true)
    }
}

struct Options {
    dir: PathBuf,
    records: PathBuf,
    policy: Option<PathBuf>,
    reading: Option<PathBuf>,
    conversations: Option<PathBuf>,
    feed: Option<PathBuf>,
    listening: Option<PathBuf>,
    ambient: Option<PathBuf>,
    articles: Option<PathBuf>,
    web: bool,
    explore: Option<PathBuf>,
    interval: Duration,
    limit: Option<u64>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn practice(path: &Path) -> Result<Vec<Case>, String> {
    let cases = serde_json::from_slice::<Vec<Case>>(&read(path)?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Study::check_book(&cases).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(cases)
}

fn conversations(path: &Path) -> Result<Vec<Vec<String>>, String> {
    const MAX_BYTES: u64 = 512 * 1024;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|file| file.take(MAX_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(format!("{}: 对话文件超过 512 KiB", path.display()));
    }
    let records: Vec<Vec<String>> =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if records.len() > 512 {
        return Err(format!("{}: 对话超过 512 条", path.display()));
    }
    Study::check_conversations(&records).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(records)
}

fn run(opts: Options) -> Result<(), String> {
    if opts.ambient.is_some() && (opts.reading.is_none() || opts.listening.is_none()) {
        return Err("--ambient 需要同时设置 --reading 和 --listening".into());
    }
    let mut listening = listening::Listening::new(
        opts.listening,
        opts.feed.as_deref(),
        opts.conversations.as_deref(),
    )?;
    let mut ambient = listening::Ambient::new(
        opts.ambient,
        &listening,
        opts.feed.as_deref(),
        opts.conversations.as_deref(),
    )?;
    let mut store = Store::open(&opts.dir)?;
    store.records(&opts.records)?;
    let cases = opts.reading.as_deref().map(practice).transpose()?;
    let dialogues = opts
        .conversations
        .as_deref()
        .map(conversations)
        .transpose()?;
    let mut feed = Feed::new(opts.feed, opts.articles, dialogues.unwrap_or_default());
    let mut state = match store.load::<State>()? {
        Some(saved) => saved,
        None => {
            let policy = match opts.policy {
                None => Brain::explorer(),
                Some(path) => serde_json::from_slice(&read(&path)?).map_err(|e| e.to_string())?,
            };
            State::new(policy, now())
        }
    };
    let notes = opts.explore.as_deref().map(explore::notes).transpose()?;
    let mut worker = explore::Worker::default();
    let mut web = online::Online::default();
    let mut arena = state.restore()?;
    let device = Device::open(DeviceKind::Cpu)?;
    let started = state.position();
    let first = state.mind.steps;
    let mut ticks = 0u64;
    let mut paused = false;
    let mut saved = Instant::now();
    let mut heartbeat = Instant::now();
    let mut saved_steps = first;
    let mut log_errors = 0u64;
    let mut export_errors = 0u64;
    let flag = |name: &str| opts.dir.join(name).try_exists().map_err(|e| e.to_string());
    let mut initial = true;
    loop {
        // Standalone exploration counts actual movements, excluding review-only ticks.
        let progress = if cases.is_some() {
            ticks
        } else {
            state.mind.steps - first
        };
        let stop = flag("stop")? || opts.limit.is_some_and(|n| progress >= n);
        let pause = flag("pause")?;
        if initial || (!pause && !stop) {
            feed.refresh();
            if let Some(scenes) = listening.refresh() {
                state.reading.set_scenes(&scenes)?;
            }
            ambient.refresh(&mut state.reading)?;
        }
        let changed = initial || stop || paused != pause;
        if changed || (!pause && saved.elapsed() >= Duration::from_secs(10)) {
            store.save(&state)?;
            // reader.json is derived from the committed checkpoint. A sharing violation
            // on Windows must not interrupt the host or discard further progress.
            if cases.is_some()
                && let Err(e) = store.reader(state.reading.reader())
            {
                export_errors += 1;
                if export_errors.is_power_of_two() {
                    eprintln!("reader export: {e}");
                }
            }
            saved_steps = state.mind.steps;
            saved = Instant::now();
        }
        if changed || heartbeat.elapsed() >= Duration::from_secs(if pause { 30 } else { 2 }) {
            let mode = if stop {
                "stopped"
            } else if pause {
                "paused"
            } else {
                "running"
            };
            let live = match &arena {
                Arena::Classic(..) => Value::Null,
                Arena::Signals(_, lab) => lab.info(),
            };
            let last = state
                .survey
                .as_ref()
                .and_then(|s| s.last)
                .or_else(|| state.trip.as_ref().and_then(|t| t.trace.last().copied()));
            let status = json!({"mode":mode,"unix_time":now(),"pid":std::process::id(),
                "started_from":started,"position":state.position(),"saved_steps":saved_steps,
                "ticks":ticks,"export_errors":export_errors,"reading_enabled":cases.is_some(),"reading":state.reading.summary(),
                "explore":state.explore.summary(notes.is_some(),&worker),
                "listening":listening.summary(&state.listening),
                "ambient":ambient.summary(),
                "web":state.web.summary(opts.web,&web),"conversations_enabled":feed.can_listen(),"feed":feed.summary(&state.feed),
                "learner":state.mind.summary(),"last_move":last,"survey":live,"recoveries":state.survey.as_ref().map(|s|&s.recoveries),"log_errors":log_errors});
            if let Err(e) = store.status(&status) {
                if changed {
                    return Err(e);
                }
                log_errors += 1;
            }
            heartbeat = Instant::now();
        }
        if stop {
            return Ok(());
        }
        paused = pause;
        initial = false;
        if paused {
            std::thread::sleep(Duration::from_millis(250));
            continue;
        }
        if let Some(book) = cases.as_deref().filter(|_| state.mixed_ticks % 4 != 3) {
            let used = match state.mixed_ticks % 4 {
                0 => {
                    notes.as_deref().is_some_and(|notes| {
                        worker.tick(
                            now(),
                            &mut state.explore,
                            notes,
                            &mut state.reading,
                            &device,
                        )
                    }) || (opts.web && web.tick(now(), &mut state.web, &mut state.reading, &device))
                        || feed.investigate(&mut state.feed, &mut state.reading, &device)
                }
                1 => listening.tick(&mut state.listening, &mut state.reading, &device),
                2 => feed.listen(&mut state.reading, &device)?,
                _ => false,
            };
            if !used {
                state.reading.step(book, &device)?;
            }
            let readings = state.mixed_ticks - state.mixed_ticks / 4 + 1;
            if readings % 16 == 0 && store.log_reading(&state.reading.summary()).is_err() {
                log_errors += 1;
            }
        } else if state.advance(&mut arena, &device)? && store.log(&state.mind.last).is_err() {
            log_errors += 1;
        }
        if cases.is_some() {
            state.mixed_ticks = state.mixed_ticks.wrapping_add(1);
        }
        ticks += 1;
        std::thread::sleep(opts.interval);
    }
}

fn clear(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e.to_string()),
        _ => Ok(()),
    }
}

const USAGE: &str = "habitat run 目录 --records 日志目录 [--seed-policy 初始策略] [--reading 练习.json [--conversations 对话.json] [--feed 目录] [--listening 已审核的独立目录 [--ambient 环境对话目录]] [--articles 文章.jsonl] [--web] [--explore 公开笔记.json]] [--interval-ms 毫秒] [--steps 步数] | habitat pause|resume|stop|status 目录";

fn main() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let command = args.next().ok_or(USAGE)?;
    let dir = PathBuf::from(args.next().ok_or(USAGE)?);
    if command != "run" {
        if args.next().is_some() || !dir.join("status.json").is_file() {
            return Err(USAGE.into());
        }
        return match command.to_str() {
            Some("status") => {
                println!(
                    "{}",
                    String::from_utf8_lossy(&read(&dir.join("status.json"))?)
                );
                Ok(())
            }
            Some("pause" | "stop") => fs::write(dir.join(command), []).map_err(|e| e.to_string()),
            Some("resume") => {
                clear(&dir.join("stop"))?;
                clear(&dir.join("pause"))
            }
            _ => Err(USAGE.into()),
        };
    }
    let mut policy = None;
    let mut reading = None;
    let mut conversations = None;
    let mut feed = None;
    let mut listening = None;
    let mut ambient = None;
    let mut articles = None;
    let mut web = false;
    let mut explore = None;
    let mut delay = 25u64;
    let mut limit = None;
    let mut records = None;
    while let Some(key) = args.next() {
        if key == "--web" && !web {
            web = true;
            continue;
        }
        let value = args.next().ok_or(USAGE)?;
        match key.to_str() {
            Some("--records") => records = Some(PathBuf::from(value)),
            Some("--seed-policy") => policy = Some(PathBuf::from(value)),
            Some("--reading") if reading.is_none() => reading = Some(PathBuf::from(value)),
            Some("--conversations") if conversations.is_none() => {
                conversations = Some(PathBuf::from(value));
            }
            Some("--explore") if explore.is_none() => explore = Some(PathBuf::from(value)),
            Some("--feed") if feed.is_none() => feed = Some(PathBuf::from(value)),
            Some("--listening") if listening.is_none() => listening = Some(PathBuf::from(value)),
            Some("--ambient") if ambient.is_none() => ambient = Some(PathBuf::from(value)),
            Some("--articles") if articles.is_none() => articles = Some(PathBuf::from(value)),
            Some("--interval-ms") => delay = value.to_string_lossy().parse().map_err(|_| USAGE)?,
            Some("--steps") => limit = Some(value.to_string_lossy().parse().map_err(|_| USAGE)?),
            _ => return Err(USAGE.into()),
        }
    }
    if delay > 1000
        || (delay == 0 && limit.is_none())
        || ((web
            || explore.is_some()
            || conversations.is_some()
            || listening.is_some()
            || feed.is_some()
            || articles.is_some())
            && reading.is_none())
    {
        return Err(USAGE.into());
    }
    run(Options {
        dir,
        records: records.ok_or(USAGE)?,
        policy,
        reading,
        conversations,
        feed,
        listening,
        ambient,
        articles,
        web,
        explore,
        interval: Duration::from_millis(delay),
        limit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_reading_v2_checkpoint_resumes_with_a_blank_reader() {
        let state = State::new(Brain::explorer(), 88);
        let mut old = json!(state);
        old.as_object_mut().unwrap().remove("reading");
        old.as_object_mut().unwrap().remove("mixed_ticks");
        old.as_object_mut().unwrap().remove("feed");
        old.as_object_mut().unwrap().remove("listening");
        old.as_object_mut().unwrap().remove("web");
        old.as_object_mut().unwrap().remove("explore");
        let restored: State = serde_json::from_value(old).unwrap();
        restored.restore().unwrap();
        assert_eq!(json!(state), json!(restored));
    }

    #[test]
    fn uninterrupted_and_resumed_journeys_match_including_edits() {
        let dev = Device::open(DeviceKind::Cpu).unwrap();
        let mut a = State::new(Brain::explorer(), 77);
        let mut wa = a.restore().unwrap();
        for _ in 0..13 {
            a.advance(&mut wa, &dev).unwrap();
        }
        let mut b: State = serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
        let mut wb = b.restore().unwrap();
        for _ in 0..460 {
            let review = a.advance(&mut wa, &dev).unwrap();
            assert_eq!(review, b.advance(&mut wb, &dev).unwrap());
            assert_eq!(a.position(), b.position());
        }
        assert!(a.mind.reviews > 1);
        assert!(a.mind.summary()["proposals"].as_u64().unwrap() > 0);
        assert!(a.mind.summary()["edits"].as_u64().unwrap() > 0);
        assert_eq!(json!(a), json!(b));
    }

    #[test]
    fn legacy_checkpoint_keeps_its_experience_and_finishes_in_flight_trip() {
        let dev = Device::open(DeviceKind::Cpu).unwrap();
        let mut state = State::new(Brain::explorer(), 33);
        state.version = 1;
        state.trip = Some(Journey::new(1, 3));
        state.survey = None;
        let mut arena = state.restore().unwrap();
        state.advance(&mut arena, &dev).unwrap();
        let mut old = json!(state);
        old.as_object_mut().unwrap().remove("survey");
        old["mind"].as_object_mut().unwrap().remove("archive");
        old["mind"].as_object_mut().unwrap().remove("progress");
        let mut restored: State = serde_json::from_value(old).unwrap();
        let mut resumed = restored.restore().unwrap();
        assert_eq!(state.position(), restored.position());
        for _ in 0..200 {
            let done = state.advance(&mut arena, &dev).unwrap();
            assert_eq!(done, restored.advance(&mut resumed, &dev).unwrap());
            if done {
                break;
            }
        }
        assert_eq!(restored.version, 2);
        assert_eq!(restored.survey.as_ref().unwrap().rank, 1);
        assert_eq!(restored.mind.summary()["stats"][1]["visits"], 1);
        assert_eq!(json!(state), json!(restored));
    }

    #[test]
    fn invalid_position_and_discontinuous_history_do_not_resume() {
        let mut state = State::new(Brain::explorer(), 99);
        state.version = 1;
        state.survey = None;
        let mut trip = Journey::new(0, 0);
        trip.trace.push([1, 1, 1]);
        state.trip = Some(trip);
        assert!(state.restore().is_err());
        state.trip.as_mut().unwrap().level = usize::MAX;
        assert!(state.restore().is_err());
    }
}

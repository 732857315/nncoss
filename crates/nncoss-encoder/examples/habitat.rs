//! 原生持续运行宿主。学习者无文件系统、命令或网络操作接口。
#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]
#[path = "habitat/mind.rs"]
mod mind;
#[path = "habitat/store.rs"]
mod store;
#[path = "habitat/world.rs"]
mod world;

use mind::{Journey, Mind};
use nncoss_encoder::{Brain, discovery::Inquiry};
use nncoss_nn::{Device, DeviceKind};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use store::Store;
use world::{LEVELS, World};

#[derive(Serialize, Deserialize)]
struct State {
    version: u32,
    seed: u64,
    mind: Mind,
    trip: Journey,
}

impl State {
    fn new(policy: Brain, seed: u64) -> Self {
        Self {
            version: 1,
            seed,
            mind: Mind::new(policy, seed ^ 0x96e177e6533d4c21),
            trip: Journey::new(0, 0),
        }
    }

    fn restore(&self) -> Result<(World, Inquiry), String> {
        if self.version != 1 {
            return Err("存档版本不兼容".into());
        }
        self.mind.validate()?;
        let q = self.trip.restore()?;
        let world = world::new(self.trip.level, self.seed);
        if self
            .trip
            .trace
            .iter()
            .any(|&[s, a, t]| world.step(s, a) != t)
        {
            return Err("存档与环境规则不一致".into());
        }
        Ok((world, q))
    }

    fn position(&self) -> Value {
        json!({"steps":self.mind.steps,"reviews":self.mind.reviews,
            "level":self.trip.level+1,"at":self.trip.at(),"local_steps":self.trip.trace.len(),
            "width":self.mind.policy.width()})
    }

    fn advance(
        &mut self,
        world: &mut World,
        q: &mut Inquiry,
        device: &Device,
    ) -> Result<bool, String> {
        if let Some(a) = self.trip.choose(q, &self.mind.policy, device)? {
            let to = world.step(self.trip.at(), a);
            self.trip.observe(q, a, to)?;
            self.mind.steps += 1;
            return Ok(false);
        }
        // 仅在已无可达未知转移时复盘。环境端事后独立审计，绝不将答案填入记忆。
        let shape = LEVELS[self.trip.level];
        let k = 1 << shape.action_bits;
        if q.predictions()
            .iter()
            .enumerate()
            .any(|(i, &p)| p != Some(world.step(i / k, i % k)))
        {
            return Err("环境不符合依赖假设，保留上次存档".into());
        }
        let level = self.mind.reflect(&self.trip, q, device)?;
        let start = self.trip.at() % (1 << LEVELS[level].state_bits);
        self.seed = self.seed.wrapping_add(0x9e3779b97f4a7c15);
        self.trip = Journey::new(level, start);
        *world = world::new(level, self.seed);
        *q = Inquiry::new(LEVELS[level])?;
        Ok(true)
    }
}

struct Options {
    dir: PathBuf,
    records: PathBuf,
    policy: Option<PathBuf>,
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

fn run(opts: Options) -> Result<(), String> {
    let mut store = Store::open(&opts.dir)?;
    store.records(&opts.records)?;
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
    let (mut world, mut q) = state.restore()?;
    let device = Device::open(DeviceKind::Cpu)?;
    let started = state.position();
    let first = state.mind.steps;
    let mut paused = false;
    let mut saved = Instant::now();
    let mut heartbeat = Instant::now();
    let mut saved_steps = first;
    let mut log_errors = 0u64;
    let flag = |name: &str| opts.dir.join(name).try_exists().map_err(|e| e.to_string());
    let mut initial = true;
    loop {
        let stop = flag("stop")? || opts.limit.is_some_and(|n| state.mind.steps - first >= n);
        let pause = flag("pause")?;
        let changed = initial || stop || paused != pause;
        if changed || (!pause && saved.elapsed() >= Duration::from_secs(10)) {
            store.save(&state)?;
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
            let status = json!({"mode":mode,"unix_time":now(),"pid":std::process::id(),
                "started_from":started,"position":state.position(),"saved_steps":saved_steps,
                "learner":state.mind.summary(),"last_move":state.trip.trace.last(),"log_errors":log_errors});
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
        if state.advance(&mut world, &mut q, &device)? && store.log(&state.mind.last).is_err() {
            log_errors += 1;
        }
        std::thread::sleep(opts.interval);
    }
}

fn clear(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e.to_string()),
        _ => Ok(()),
    }
}

const USAGE: &str = "habitat run 目录 --records 日志目录 [--seed-policy 初始策略] [--interval-ms 毫秒] [--steps 步数] | habitat pause|resume|stop|status 目录";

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
    let mut delay = 25u64;
    let mut limit = None;
    let mut records = None;
    while let Some(key) = args.next() {
        let value = args.next().ok_or(USAGE)?;
        match key.to_str() {
            Some("--records") => records = Some(PathBuf::from(value)),
            Some("--seed-policy") => policy = Some(PathBuf::from(value)),
            Some("--interval-ms") => delay = value.to_string_lossy().parse().map_err(|_| USAGE)?,
            Some("--steps") => limit = Some(value.to_string_lossy().parse().map_err(|_| USAGE)?),
            _ => return Err(USAGE.into()),
        }
    }
    if delay > 1000 || (delay == 0 && limit.is_none()) {
        return Err(USAGE.into());
    }
    run(Options {
        dir,
        records: records.ok_or(USAGE)?,
        policy,
        interval: Duration::from_millis(delay),
        limit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uninterrupted_and_resumed_journeys_match_including_edits() {
        let dev = Device::open(DeviceKind::Cpu).unwrap();
        let mut a = State::new(Brain::explorer(), 77);
        let (mut wa, mut qa) = a.restore().unwrap();
        for _ in 0..13 {
            a.advance(&mut wa, &mut qa, &dev).unwrap();
        }
        let mut b: State = serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap();
        let (mut wb, mut qb) = b.restore().unwrap();
        for _ in 0..460 {
            let review = a.advance(&mut wa, &mut qa, &dev).unwrap();
            assert_eq!(review, b.advance(&mut wb, &mut qb, &dev).unwrap());
            assert_eq!(a.position(), b.position());
        }
        assert!(a.mind.reviews > 1);
        assert!(a.mind.summary()["proposals"].as_u64().unwrap() > 0);
        assert!(a.mind.summary()["edits"].as_u64().unwrap() > 0);
        assert_eq!(json!(a), json!(b));
    }

    #[test]
    fn invalid_position_and_discontinuous_history_do_not_resume() {
        let mut state = State::new(Brain::explorer(), 99);
        state.trip.trace.push([1, 1, 1]);
        assert!(state.restore().is_err());
        state.trip.level = usize::MAX;
        assert!(state.restore().is_err());
    }
}

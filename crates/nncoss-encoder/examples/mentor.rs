//! 固定的出题和核分规则，探索网络自行提出和筛选结构及数值编辑。
//! 每关复核旧环境，最终的随机盲测和外部迁移不参与编辑选择。
#[path = "mentor/world.rs"]
mod world;

use nncoss_encoder::Brain;
use nncoss_nn::{Device, task::Options};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use world::{LEVELS, World, assign, automata, cost, exams, grade};

fn write(path: &Path, record: &impl serde::Serialize) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    let bytes = serde_json::to_vec(record).map_err(|e| e.to_string())?;
    fs::write(&tmp, bytes)
        .and_then(|_| fs::rename(tmp, path))
        .map_err(|e| e.to_string())
}

fn reflect(brain: &mut Brain, practice: &[World], guards: &[Vec<World>]) -> Result<Value, String> {
    let before = cost(brain, practice)?;
    let protected = guards
        .iter()
        .map(|g| cost(brain, g))
        .collect::<Result<Vec<_>, _>>()?;
    let mut candidates = vec![];
    let mut tried = 0;
    for (change, next) in brain.variants()? {
        let after = cost(&next, practice)?;
        tried += 1;
        if (after, next.width()) < (before, brain.width()) {
            candidates.push((after, change, next));
        }
    }
    candidates.sort_by_key(|(score, _, n)| (*score, n.width()));
    let mut rejected = 0;
    for (after, change, next) in candidates {
        let mut checked = vec![];
        for (old, exam) in protected.iter().zip(guards) {
            let count = cost(&next, exam)?;
            if count > *old {
                break;
            }
            checked.push(count);
        }
        if checked.len() != guards.len() {
            rejected += 1;
            continue;
        }
        let report = json!({"tried":tried,"rejected_on_review":rejected,"edit":change,
            "width":[brain.width(),next.width()],"practice":[before,after],"review":[protected,checked]});
        *brain = next;
        return Ok(report);
    }
    Ok(
        json!({"tried":tried,"rejected_on_review":rejected,"edit":null,"practice":[before,before],"review":[protected,protected]}),
    )
}

struct Args {
    options: Options,
    seed: u64,
    output: PathBuf,
    records: PathBuf,
    initial: Brain,
    route_only: bool,
}

fn parse() -> Result<Args, String> {
    let mut args = std::env::args_os().skip(1);
    let mut options = Options::default();
    let mut seed = 70101;
    let mut route_only = false;
    let (mut output, mut records) = (None, None);
    let mut initial = Brain::explorer();
    while let Some(k) = args.next() {
        let mut next = || args.next().ok_or("缺少参数值");
        match k.to_str(){
            Some("--route")=>route_only=true,
            Some("--gpu")=>options=Options::from_json(&json!({"device":"gpu","gpu_preference":"discrete"}))?,
            Some("--seed")=>seed=next()?.to_string_lossy().parse().map_err(|_|"无效的种子")?,
            Some("--out")=>output=Some(PathBuf::from(next()?)),
            Some("--records")=>records=Some(PathBuf::from(next()?)),
            Some("--resume")=>{
                let bytes=fs::read(next()?).map_err(|e|e.to_string())?;
                initial=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
                initial.validate()?;
            }
            _=>return Err("mentor --out 新模型目录 --records 新记录目录 [--seed 整数] [--gpu] [--route] [--resume 策略文件]".into())
        }
    }
    Ok(Args {
        options,
        seed,
        output: output.ok_or("需要 --out")?,
        records: records.ok_or("需要 --records")?,
        initial,
        route_only,
    })
}

fn main() -> Result<(), String> {
    let Args {
        options,
        seed,
        output,
        records,
        initial,
        route_only,
    } = parse()?;
    let device = Device::open_with(&options.device_options())?;
    for dir in [&output, &records] {
        fs::create_dir(dir).map_err(|e| format!("需要未占用的新目录 {}: {e}", dir.display()))?;
    }
    let start = Instant::now();
    let mut brain = initial;
    write(&output.join("policy-0.json"), &brain)?;
    let mut guards = vec![];
    let mut events = vec![];
    for (i, &shape) in LEVELS.iter().enumerate() {
        let stage = i + 1;
        let key = seed.wrapping_add((stage * 100) as u64);
        guards.push(assign(exams(shape, key, 16), route_only));
        let mut edits = vec![];
        for round in 1..=3 {
            let practice = assign(exams(shape, key.wrapping_add(round), 12), route_only);
            let change = reflect(&mut brain, &practice, &guards)?;
            println!("stage={stage} round={round} {change}");
            edits.push(change);
        }
        // 晋级条件按完整转移表计算，至少四分之一的转移要由模型自行补全。
        let review = cost(&brain, &guards[i])?;
        let possible = guards[i].len() << (shape.state_bits + shape.action_bits);
        let passed = 4 * review <= 3 * possible;
        let trial = guards[i][0].trial(&brain, Some(&device), true)?;
        let net = trial.agent.compile()?;
        write(
            &records.join(format!("observations-{stage}.json")),
            &trial.observed,
        )?;
        write(&output.join(format!("circuit-{stage}.json")), &net)?;
        write(&output.join(format!("policy-{stage}.json")), &brain)?;
        let event = json!({"stage":stage,"shape":shape,"edits":edits,"review":review,"possible":possible,"passed":passed});
        write(&records.join(format!("stage-{stage}.json")), &event)?;
        events.push(event);
        if !passed {
            return Err(format!("第 {stage} 关未达到晋级条件，保留本关快照"));
        }
    }
    // 至此冻结。每关另取新环境，比较同一份最终策略和初始策略。
    let mut blind = vec![];
    for (i, &shape) in LEVELS.iter().enumerate() {
        let set = assign(
            exams(shape, seed.wrapping_add(10000 + i as u64), 48),
            route_only,
        );
        let report = grade(&brain, &set, &device)?;
        println!("blind={} {}", i + 1, json!(report));
        blind.push(report);
    }
    let transfer = grade(&brain, &assign(automata(), route_only), &device)?;
    println!("transfer={}", json!(transfer));
    let result = json!({"seed":seed,"route_only":route_only,"device":device.name(),"stages":events,"blind":blind,"automata":transfer,"ms":start.elapsed().as_millis()});
    write(&records.join("report.json"), &result)?;
    println!(
        "complete device={} elapsed_ms={}",
        device.name(),
        result["ms"]
    );
    Ok(())
}

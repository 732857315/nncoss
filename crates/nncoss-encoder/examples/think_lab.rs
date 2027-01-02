//! 可复位的盲测环境。只把被询问的转移交给 Task，隐藏接线和评分留在宿主。
use nncoss_encoder::load_task;
use nncoss_nn::{
    Source,
    task::{Options, Task},
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

fn sample(seed: &mut u32, max: usize) -> usize {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed as u64 * max as u64) >> 32) as usize
}

fn environment(seed: &mut u32, case: usize) -> [usize; 32] {
    let mut order = [0, 1, 2, 3];
    for i in 1..4 {
        order.swap(i, sample(seed, i + 1));
    }
    let flip = sample(seed, 16);
    let rules: [(usize, usize, usize); 4] =
        std::array::from_fn(|_| (sample(seed, 5), sample(seed, 5), sample(seed, 16)));
    std::array::from_fn(|index| {
        let (s, a) = (index / 2, index % 2);
        let mut out = flip;
        if case.is_multiple_of(2) {
            for i in 0..4 {
                let bit = ((s >> order[i]) & 1) ^ if i == 0 { a } else { 0 };
                out ^= bit << order[(i + 1) % 4];
            }
        } else {
            let input = s | (a << 4);
            for (i, (x, y, f)) in rules.iter().enumerate() {
                let b = ((input >> x) & 1) * 2 + ((input >> y) & 1);
                out ^= ((f >> b) & 1) << i;
            }
        }
        out
    })
}

fn trial(
    task: &dyn Task,
    world: &[usize; 32],
    start: usize,
    goal: usize,
    order: Option<&[usize]>,
) -> (Vec<[usize; 3]>, Value) {
    let mut log: Vec<[usize; 3]> = vec![];
    let query = json!({"think":{"state_bits":4,"action_bits":1,"start":start,"goal":goal}});
    loop {
        let answer = task
            .run(&query, &serde_json::to_vec(&log).unwrap())
            .unwrap()
            .json;
        assert_ne!(answer["status"], "conflict");
        for (i, &expected) in world.iter().enumerate() {
            if let Some(p) = answer["predictions"][i].as_u64() {
                assert_eq!(p as usize, expected);
            }
        }
        if answer["ask"].is_null() {
            assert_eq!(answer["status"], "identified");
            return (log, answer);
        }
        let [s, a] = if let Some(labels) = order {
            let i = labels[log.len()];
            [i / 2, i % 2]
        } else {
            serde_json::from_value(answer["ask"].clone()).unwrap()
        };
        let step = [s, a, world[s * 2 + a]];
        assert!(!log.contains(&step));
        log.push(step);
    }
}

fn main() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let mut gpu = false;
    let mut save = None;
    while let Some(arg) = args.next() {
        if arg == "--gpu" {
            gpu = true;
        } else if arg == "--save" {
            save = Some(std::path::PathBuf::from(
                args.next().ok_or("--save 需要新目录")?,
            ));
        } else {
            return Err("用法：think_lab [--gpu] [--save 新目录]".into());
        }
    }
    let src = Source::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("preset"))?;
    let options = if gpu {
        Options::from_json(&json!({"device":"gpu","gpu_preference":"discrete"}))?
    } else {
        Options::default()
    };
    let task = load_task(&src, &options)?;
    if let Some(root) = &save {
        std::fs::create_dir(root).map_err(|e| e.to_string())?;
    }
    let mut seed = 7051;
    let (mut active, mut shuffled, mut held, mut paths, mut multistep, mut unseen_steps) =
        (0, 0, 0, 0, 0, 0);
    let start_time = Instant::now();
    let mut first = Value::Null;
    for case in 0..128 {
        let world = environment(&mut seed, case);
        let start = sample(&mut seed, 16);
        let goal = (start + 1 + sample(&mut seed, 15)) % 16;
        let (log, answer) = trial(&*task, &world, start, goal, None);
        if let Some(root) = &save {
            let bytes = serde_json::to_vec(&log).map_err(|e| e.to_string())?;
            std::fs::write(root.join(format!("world-{case:03}.json")), bytes)
                .map_err(|e| e.to_string())?;
        }
        active += log.len();
        for (i, &target) in world.iter().enumerate() {
            if !log.contains(&[i / 2, i % 2, target]) {
                assert_eq!(answer["predictions"][i], target);
                held += 1;
            }
        }
        let mut order: Vec<_> = (0..32).collect();
        for i in 1..32 {
            order.swap(i, sample(&mut seed, i + 1));
        }
        shuffled += trial(&*task, &world, start, goal, Some(&order)).0.len();
        // 独立核对最短路与不可达，未知状态不应进入评分。
        let mut distance = [usize::MAX; 16];
        distance[start] = 0;
        for cost in 0..16 {
            for (i, &to) in world.iter().enumerate() {
                if distance[i / 2] == cost {
                    distance[to] = distance[to].min(cost + 1);
                }
            }
        }
        if distance[goal] == usize::MAX {
            assert_eq!(answer["plan"]["status"], "unreachable");
        } else {
            let path: Vec<[usize; 3]> =
                serde_json::from_value(answer["plan"]["steps"].clone()).unwrap();
            assert_eq!(path.len(), distance[goal]);
            let mut at = start;
            for step @ [s, a, t] in path.iter().copied() {
                assert_eq!(s, at);
                assert_eq!(world[2 * s + a], t);
                if !log.contains(&step) {
                    unseen_steps += 1;
                }
                at = t;
            }
            assert_eq!(at, goal);
            paths += 1;
            if path.len() > 1 {
                multistep += 1;
            }
            if first.is_null() && path.len() >= 3 {
                first = json!({"case":case,"start":start,"goal":goal,"observed":log,"plan":path,"wiring":answer["wiring"]});
            }
        }
    }
    println!(
        "{}",
        json!({"device":task.info()["device"],"worlds":128,"active":active,"shuffled":shuffled,"held_out":held,
        "paths":paths,"multi_step":multistep,"unseen_steps":unseen_steps,"elapsed_ms":start_time.elapsed().as_millis(),"example":first})
    );
    Ok(())
}

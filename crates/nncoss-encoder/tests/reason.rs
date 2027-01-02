use nncoss_encoder::load_task;
use nncoss_nn::{
    DeviceKind, Source,
    task::{Options, Task},
};
use serde_json::{Value, json};
use std::path::Path;

const LESSONS: &[u8] = include_bytes!("../../../modelbook/knowledge/gaokao-sets.json");

fn open(device: DeviceKind) -> Result<Box<dyn Task>, String> {
    let src = Source::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("preset"))?;
    load_task(
        &src,
        &Options {
            device,
            ..Default::default()
        },
    )
}

fn study(task: &dyn Task) -> Vec<u8> {
    let result = task.run(&json!({"study":true}), LESSONS).unwrap();
    assert_eq!(result.json["rules"]["交"]["rust"], "a && b");
    assert_eq!(result.json["rules"]["并"]["rust"], "a || b");
    assert_eq!(
        serde_json::from_slice::<Value>(&result.bytes).unwrap(),
        json!({"version":1,"rules":{"交":[8],"并":[14]}})
    );
    result.bytes
}

#[test]
fn knowledge_is_external_and_reversible() {
    let model = open(DeviceKind::Cpu).unwrap();
    let q = json!({"gates":[["交","x",true,"y"],["并","y",false,true]]});
    let empty = model.run(&q, &[]).unwrap();
    assert_eq!(empty.json["status"], "partial");
    assert_eq!(empty.json["variables"], json!({"x":null,"y":null}));
    let book = study(&*model);
    let out = model.run(&q, &book).unwrap();
    assert_eq!(out.json["removed"], json!([1, 1, 0]));
    assert_eq!(out.json["variables"], json!({"x":true,"y":true}));
    assert!(out.bytes.is_empty());
    assert_eq!(model.run(&q, &[]).unwrap(), empty);
    let other = serde_json::to_vec(&json!({"version":1,"rules":{"交":[6],"并":[14]}})).unwrap();
    assert_eq!(model.run(&q, &other).unwrap().json["variables"]["x"], false);
    let set = json!({"sets":[{"op":"交","universe":[-8,3,9],"left":[-8,3],"right":[-8,9]}]});
    assert_eq!(
        model.run(&set, &book).unwrap().json["sets"],
        json!([{"included":[-8],"unknown":[]}])
    );
    assert_eq!(
        model.run(&set, &[]).unwrap().json["sets"][0]["unknown"],
        json!([-8, 3, 9])
    );
}

#[test]
fn all_functions_are_induced_without_names() {
    let model = open(DeviceKind::Cpu).unwrap();
    for f in 0..16 {
        let examples: Vec<_> = (0..4)
            .map(|i| json!(["?", i >= 2, i % 2 == 1, f & (1 << i) != 0]))
            .collect();
        let incomplete = model
            .run(&json!({"study":true,"gates":&examples[..3]}), &[])
            .unwrap();
        assert_eq!(incomplete.json["rules"]["?"]["ask"], json!([true, true]));
        let full = model
            .run(
                &json!({"study":true,"gates":&examples[3..]}),
                &incomplete.bytes,
            )
            .unwrap();
        assert_eq!(full.json["rules"]["?"]["candidates"], json!([f]));
        for i in 0..4 {
            let res = model
                .run(&json!({"gates":[["?",i>=2,i%2==1,"v"]]}), &full.bytes)
                .unwrap();
            assert_eq!(res.json["variables"]["v"], f & (1 << i) != 0);
        }
    }
}

#[test]
fn carries_joint_evidence_across_roles_without_branching() {
    let model = open(DeviceKind::Cpu).unwrap();
    let book = br#"{"version":1,"rules":{"and":[8],"or":[14],"xor":[6]}}"#;
    // x 和 y 不能同时为真，也不能同时为假。第三个门交换变量的位置，
    // 分别读出 XY、XZ、YZ 之间的关系。每次调用均不需要假设检验。
    for gate in [
        json!(["xor", "y", "x", "answer"]),
        json!(["xor", "y", "answer", "x"]),
        json!(["xor", "answer", "y", "x"]),
    ] {
        let q = json!({"gates":[["and","x","y",false],["or","x","y",true],gate]});
        let r = model.run(&q, book).unwrap();
        assert_eq!(
            r.json["variables"],
            json!({"x":null,"y":null,"answer":true})
        );
    }
}

#[test]
fn two_constraints_on_a_reversed_pair_match_enumeration() {
    let model = open(DeviceKind::Cpu).unwrap();
    // 两个任意真值表和两种指定输出，覆盖 16 × 16 × 2 × 2 种组合。
    for f in 0..16 {
        for g in 0..16 {
            let book = serde_json::to_vec(&json!({"version":1,"rules":{"f":[f],"g":[g]}})).unwrap();
            for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let q = json!({"gates":[["f","x","y",a==1],["g","y","x",b==1]]});
                let r = model.run(&q, &book).unwrap();
                let solutions: Vec<_> = [[0, 0], [0, 1], [1, 0], [1, 1]]
                    .into_iter()
                    .filter(|[x, y]| (f >> (2 * x + y)) & 1 == a && (g >> (2 * y + x)) & 1 == b)
                    .collect();
                if solutions.is_empty() {
                    assert_eq!(r.json["status"], "conflict");
                } else {
                    for (i, name) in ["x", "y"].into_iter().enumerate() {
                        let v = solutions[0][i];
                        let expected = solutions.iter().all(|s| s[i] == v).then_some(v == 1);
                        assert_eq!(r.json["variables"][name], json!(expected));
                    }
                }
            }
        }
    }
}

#[test]
fn repeated_projections_preserve_rounds_and_independent_nodes() {
    let model = open(DeviceKind::Cpu).unwrap();
    let book = study(&*model);
    let mut gates = vec![json!(["交", true, true, "v0"])];
    for i in 1..32 {
        gates.push(json!(["交", format!("v{}", i - 1), true, format!("v{i}")]));
    }
    gates.push(json!(["交", "u", true, "w"]));
    let r = model.run(&json!({"gates":gates}), &book).unwrap();
    let mut expected = vec![1; 32];
    expected.push(0);
    assert_eq!(r.json["removed"], json!(expected));
    assert_eq!(r.json["variables"]["v31"], true);
    assert_eq!(r.json["variables"]["u"], Value::Null);
    assert_eq!(r.json["variables"]["w"], Value::Null);
}

#[test]
fn refuses_contradictions_and_incomplete_lessons() {
    let model = open(DeviceKind::Cpu).unwrap();
    let book = study(&*model);
    let bad = json!({"study":true,"gates":[["交",true,true,false]]});
    assert!(model.run(&bad, &book).unwrap_err().contains("冲突"));
    let alias = json!({"gates":[["flip","x",false,"x"]]});
    let res = model
        .run(&alias, br#"{"version":1,"rules":{"flip":[3]}}"#)
        .unwrap();
    assert_eq!(res.json["status"], "conflict");
    assert!(res.json.get("variables").is_none());
    for bad in [
        json!({}),
        json!({"test":true}),
        json!({"study":true,"gates":[["a",true,false,"x"]]}),
        json!({"sets":[{"op":"s","left":[-1],"right":[],"universe":[0]}]}),
        json!({"sets":[{"op":"s","left":[],"right":[],"universe":[0],"result":[0]}]}),
        json!({"gates":[["",true,true,true]]}),
    ] {
        assert!(model.run(&bad, &book).is_err());
    }
    for bad in [
        json!({"version":2}),
        json!({"version":1,"rules":{"op":[16]}}),
        json!({"version":1,"rules":{"op":[]}}),
    ] {
        assert!(
            model
                .run(&alias, &serde_json::to_vec(&bad).unwrap())
                .is_err()
        );
    }
}

#[test]
fn full_gpu_roundtrip_matches_cpu() {
    let gpu = match open(DeviceKind::Gpu) {
        Ok(gpu) => gpu,
        Err(e) if std::env::var_os("NNCOSS_GPU_REQUIRED").is_none() => {
            eprintln!("跳过可选 GPU 对拍：{e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let cpu = open(DeviceKind::Cpu).unwrap();
    let book = study(&*gpu);
    assert_eq!(book, study(&*cpu));
    let q = json!({"gates":[["交","a",true,"b"],["并","b",false,"c"],["交","c",true,true],["?","a","c","z"]]});
    assert_eq!(gpu.run(&q, &book).unwrap(), cpu.run(&q, &book).unwrap());
}

#[test]
fn tests_alternatives_without_committing_a_guess() {
    let model = open(DeviceKind::Cpu).unwrap();
    let book = study(&*model);
    let mut q = json!({"gates":[["并","x","y",true],["并","x","z",true],["交","y","z",false]]});
    let base = model.run(&q, &book).unwrap();
    assert_eq!(base.json["variables"], json!({"x":null,"y":null,"z":null}));
    q["probe"] = json!("x");
    let result = model.run(&q, &book).unwrap();
    assert_eq!(
        result.json["variables"],
        json!({"x":true,"y":null,"z":null})
    );
    assert_eq!(result.json["probe"]["branches"][0]["conflict_edge"], 2);
    assert_eq!(result.json["status"], "partial");
    assert!(result.bytes.is_empty());
    // 同时要求 x 与 y 同值和异值。两个分支都会矛盾。
    let impossible = json!({"gates":[["same","x","y",true],["same","x","y",false]],"probe":"x"});
    let result = model
        .run(&impossible, br#"{"version":1,"rules":{"same":[9]}}"#)
        .unwrap();
    assert_eq!(result.json["status"], "conflict");
    assert!(result.json.get("variables").is_none());
}

#[test]
fn verifies_combined_assumptions_with_a_hard_limit() {
    let model = open(DeviceKind::Cpu).unwrap();
    let book = br#"{"version":1,"rules":{"neq":[6]}}"#;
    let mut req = json!({"gates":[["neq","a","b",true],["neq","b","c",true],["neq","c","a",true]]});
    assert_eq!(model.run(&req, book).unwrap().json["status"], "partial");
    req["verify"] = json!(true);
    let r = model.run(&req, book).unwrap();
    assert_eq!(r.json["status"], "conflict");
    assert_eq!(r.json["probe"], json!({"cases":8,"viable":0}));
    req["gates"][2][3] = json!(false);
    let r = model.run(&req, book).unwrap();
    assert_eq!(r.json["probe"], json!({"cases":8,"viable":2}));
    assert_eq!(r.json["variables"], json!({"a":null,"b":null,"c":null}));
    let large: Vec<_> = (0..9)
        .map(|i| json!(["neq", format!("v{i}"), "other", true]))
        .collect();
    assert!(
        model
            .run(&json!({"verify":true,"gates":large}), book)
            .is_err()
    );
}

#[test]
fn idle_reflection_transfers_without_keeping_examples() {
    let model = open(DeviceKind::Cpu).unwrap();
    let book = br#"{"version":1,"rules":{"p":[6]}}"#;
    let ring = |name: &str, outputs: [bool; 5]| -> Vec<_> {
        outputs
            .into_iter()
            .enumerate()
            .map(|(i, z)| {
                json!([
                    "p",
                    format!("{name}{i}"),
                    format!("{name}{}", (i + 1) % 5),
                    z
                ])
            })
            .collect()
    };
    let empty = json!({"version":1,"links":[]});
    let first = model
        .run(
            &json!({"evolve":empty,"gates":ring("start",[true;5])}),
            book,
        )
        .unwrap();
    assert_eq!(first.json["status"], "partial");
    let mut state = first.json["evolution"]["state"].clone();
    assert_eq!(state, json!({"version":1,"links":[[6,6,9]]}));
    let test = ring("fresh", [false, true, true, false, true]);
    let ask = |s: &Value| {
        model
            .run(&json!({"evolve":s,"gates":test}), book)
            .unwrap()
            .json
    };
    assert_eq!(ask(&state)["status"], "partial");
    for _ in 0..3 {
        let r = model
            .run(&json!({"reflect":true,"evolve":state}), &[])
            .unwrap();
        assert_eq!(r.json["evolution"]["added"], true);
        state = r.json["evolution"]["state"].clone();
    }
    let idle = json!({"reflect":true,"evolve":state});
    assert_eq!(
        model.run(&idle, &[]).unwrap().json["evolution"]["added"],
        false
    );
    assert!(model.run(&idle, book).is_err());
    let out = ask(&state);
    assert_eq!(out["status"], "conflict");
    assert_eq!(out["evolution"]["state"], state);
    assert!(out["evolution"]["reused"].as_u64().unwrap() > 0);
    assert_eq!(
        model.run(&json!({"gates":test}), book).unwrap().json["status"],
        "partial"
    );
    let ok = ring("other", [false, true, true, false, false]);
    assert_eq!(
        model
            .run(&json!({"evolve":state,"gates":ok}), book)
            .unwrap()
            .json["status"],
        "partial"
    );
    for bad in [
        json!([[6, 6, 6]]),
        json!([[6, 6, 9], [6, 6, 9]]),
        json!([[16, 0, 0]]),
    ] {
        assert!(
            model
                .run(
                    &json!({"evolve":{"version":1,"links":bad},"gates":test}),
                    book
                )
                .is_err()
        );
    }
}

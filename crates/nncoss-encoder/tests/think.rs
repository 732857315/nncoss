use nncoss_encoder::load_task;
use nncoss_nn::{
    Source,
    task::{Options, Task},
};
use serde_json::json;
use std::path::Path;

fn open() -> Box<dyn Task> {
    let s = Source::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("preset")).unwrap();
    load_task(&s, &Options::default()).unwrap()
}

#[test]
fn one_step_does_not_assume_the_next_one() {
    let m = open();
    let mut q = json!({"think":{"state_bits":2,"action_bits":1,"start":0,"goal":3}});
    let empty = m.run(&q, &[]).unwrap().json;
    assert_eq!(empty["candidates"], json!([38, 38]));
    assert_eq!(empty["plan"]["status"], "unknown");
    assert_eq!(empty["masks"][0], json!([0, 3]));
    let partial = m.run(&q, b"[[0,1,1]]").unwrap().json;
    assert_eq!(partial["plan"]["status"], "unknown");
    assert_eq!(partial["predictions"][1], 1);
    q["think"]["observe"] = json!([[1, 0, 3]]);
    let solved = m.run(&q, b"[[0,1,1]]").unwrap().json;
    assert_eq!(solved["plan"]["steps"], json!([[0, 1, 1], [1, 0, 3]]));
    assert_eq!(solved["status"], "exploring");
    q["think"]["observe"] = json!([[0, 1, 2]]);
    assert_eq!(m.run(&q, b"[[0,1,1]]").unwrap().json["status"], "conflict");
    q["think"]["observe"] = json!([[0, 0, 0], [0, 1, 0]]);
    assert_eq!(
        m.run(&q, &[]).unwrap().json["plan"]["status"],
        "unreachable"
    );
    assert_eq!(
        m.run(
            &json!({"think":{"state_bits":2,"action_bits":1,"start":0,"goal":3}}),
            &[]
        )
        .unwrap()
        .json,
        empty
    );
}

#[test]
fn identifies_every_pair_and_function_including_free_wires() {
    let m = open();
    let q = json!({"think":{"state_bits":3,"action_bits":1,"start":0,"goal":0}});
    for x in 0..4 {
        for y in (x + 1)..4 {
            for f in 0..16usize {
                let samples: Vec<_> = (0..16usize)
                    .map(|input| {
                        let bit = ((input >> x) & 1) + 2 * ((input >> y) & 1);
                        [input & 7, input >> 3, (f >> bit) & 1]
                    })
                    .collect();
                let o = m
                    .run(&q, &serde_json::to_vec(&samples).unwrap())
                    .unwrap()
                    .json;
                assert_eq!(o["status"], "identified");
                assert_eq!(o["candidates"], json!([1, 1, 1]));
                assert!(o["ask"].is_null());
                for [s, a, t] in samples {
                    assert_eq!(o["predictions"][s * 2 + a], t);
                }
            }
        }
    }
}

#[test]
fn rejects_out_of_class_data_and_resource_overflow() {
    let m = open();
    let q = json!({"think":{"state_bits":2,"action_bits":1,"start":0,"goal":2}});
    // 三个输入缺一不可，不能用任意两根线解释。
    let samples: Vec<_> = (0..8u32)
        .map(|v| [v & 3, v >> 2, v.count_ones() & 1])
        .collect();
    let answer = m
        .run(&q, &serde_json::to_vec(&samples).unwrap())
        .unwrap()
        .json;
    assert_eq!(answer["status"], "conflict");
    for bad in ["[[4,0,0]]", "[[0,2,0]]", "[[0,0,4]]", "[[]]"] {
        assert!(m.run(&q, bad.as_bytes()).is_err());
    }
    for n in [0, 10, usize::MAX] {
        let mut bad = q.clone();
        bad["think"]["state_bits"] = json!(n);
        assert!(m.run(&bad, &[]).is_err());
    }
}

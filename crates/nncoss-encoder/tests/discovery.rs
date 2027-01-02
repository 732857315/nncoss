use nncoss_encoder::{
    Brain, Edit,
    discovery::{Inquiry, Shape},
    load_task,
};
use nncoss_nn::{Device, DeviceKind, Source, task::Options};
use serde_json::json;
use std::path::Path;

fn shape(n: usize, k: usize, r: usize) -> Shape {
    Shape {
        state_bits: n,
        action_bits: k,
        max_inputs: r,
    }
}

#[test]
fn exact_partial_predictions_match_exhaustive_hypotheses() {
    // 3 个输入位，共 256 个输出函数。独立枚举所有至多依赖 2 个输入的函数。
    let mut a = Inquiry::new(shape(2, 1, 2)).unwrap();
    let mut observed = vec![];
    for i in [0usize, 7, 3, 4, 1, 6, 5, 2] {
        let step = [i / 2, i % 2, ((i & 1) ^ (i >> 2)) | (i & 2)];
        a.observe(step).unwrap();
        observed.push(step);
        let actual = a.predictions();
        for bit in 0..2 {
            let fs: Vec<_> = (0..256usize)
                .filter(|&f| {
                    (0..3).any(|j| (0..8).all(|q| ((f >> q) ^ (f >> (q ^ (1 << j)))) & 1 == 0))
                        && observed
                            .iter()
                            .all(|&[s, b, t]| (f >> (2 * s + b)) & 1 == (t >> bit) & 1)
                })
                .collect();
            for (q, entry) in actual.iter().enumerate() {
                if let Some(v) = entry {
                    assert!(fs.iter().all(|f| (f >> q) & 1 == (v >> bit) & 1));
                }
            }
        }
    }
    let before = a.predictions();
    assert!(a.observe([0, 0, 3]).is_err());
    assert_eq!(a.predictions(), before);
}

#[test]
fn new_dependencies_widen_compiled_network_and_survive_policy_edits() {
    let d = Device::open(DeviceKind::Cpu).unwrap();
    let mut policy = Brain::explorer();
    policy.edit(Edit::Split(0, 2)).unwrap();
    policy.edit(Edit::Weight(1, 5, 3)).unwrap();
    let mut widths = vec![];
    for r in 1..=4 {
        let mut a = Inquiry::new(shape(6, 2, r)).unwrap();
        let world: Vec<_> = (0..256usize)
            .map(|i| (i & ((1 << r) - 1)).count_ones() as usize % 2)
            .collect();
        assert!(a.compile().is_err());
        let mut n = 0;
        while let Some([s, b]) = a.ask(&policy, None).unwrap() {
            assert_eq!(a.ask(&policy, Some(&d)).unwrap(), Some([s, b]));
            a.observe([s, b, world[4 * s + b]]).unwrap();
            n += 1;
            assert!(n <= 256);
        }
        let net = a.compile().unwrap();
        widths.push(net.width());
        assert_eq!(net.run(&d).unwrap(), world);
    }
    assert_eq!(widths, [1, 2, 4, 8]);
}

#[test]
fn objectives_stop_early_only_for_a_certified_decision() {
    let mut a = Inquiry::new(shape(3, 1, 3)).unwrap();
    let b = Brain::explorer();
    assert!(a.ask_for_goal(&b, None, 0, 3).unwrap().is_some());
    assert!(a.route(0, 3).is_err());
    a.observe([0, 1, 1]).unwrap();
    a.observe([1, 0, 3]).unwrap();
    assert_eq!(a.route(0, 3).unwrap(), Some(vec![[0, 1, 1], [1, 0, 3]]));
    assert_eq!(a.ask_for_goal(&b, None, 0, 3).unwrap(), None);
    assert!(a.ask(&b, None).unwrap().is_some());
    a.observe([6, 0, 6]).unwrap();
    a.observe([6, 1, 6]).unwrap();
    assert_eq!(a.route(6, 3).unwrap(), None);
    assert!(a.route(8, 3).is_err());
    for x in [
        shape(usize::MAX, 1, 4),
        shape(0, 2, 2),
        shape(7, 2, 1),
        shape(4, 2, 5),
        shape(2, 1, 0),
    ] {
        assert!(Inquiry::new(x).is_err());
    }
}

#[test]
fn task_reconstructs_network_from_external_observations() {
    let src = Source::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("preset")).unwrap();
    let task = load_task(&src, &Options::default()).unwrap();
    let req = json!({"discover":{"shape":shape(2,1,3),"start":0,"goal":3,"route_only":true}});
    let empty = task.run(&req, &[]).unwrap().json;
    let partial = task.run(&req, b"[[0,1,1],[1,0,3]]").unwrap().json;
    assert_eq!(partial["status"], "decided");
    assert!(partial["network"].is_null());
    assert!(partial["ask"].is_null());
    let full = task
        .run(
            &req,
            b"[[0,1,1],[1,0,3],[0,0,0],[1,1,2],[2,0,2],[2,1,2],[3,0,1],[3,1,2]]",
        )
        .unwrap()
        .json;
    assert_eq!(full["status"], "identified");
    assert!(full["network"]["first"].is_array());
    assert_eq!(task.run(&req, &[]).unwrap().json, empty);
}

#[test]
fn continuous_travel_cannot_teleport_to_an_unknown_edge() {
    let mut q = Inquiry::new(shape(2, 1, 3)).unwrap();
    let policy = Brain::explorer();
    q.observe([0, 0, 1]).unwrap();
    q.observe([0, 1, 0]).unwrap();
    let route = q.expedition(&policy, None, 0).unwrap();
    assert_eq!(route.len(), 2);
    assert_eq!(route[0], 0);
    q.observe([1, 0, 0]).unwrap();
    q.observe([1, 1, 1]).unwrap();
    // 另两个状态仍有未知转移，但在已知连通分量以外。
    assert!(q.ask(&policy, None).unwrap().is_some());
    assert!(q.expedition(&policy, None, 0).unwrap().is_empty());
    assert!(q.expedition(&policy, None, 4).is_err());
}

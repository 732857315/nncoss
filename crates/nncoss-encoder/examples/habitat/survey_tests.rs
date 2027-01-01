use super::super::terrain;
use super::*;
use nncoss_nn::DeviceKind;

fn visit(lab: &mut Lab, s: usize, a: usize, t: usize) -> bool {
    lab.record([s, a, t], lab.predict(s, a)).unwrap()
}

#[test]
fn only_a_new_signal_can_confirm_a_revised_rule() {
    let mut lab = Lab::new(2);
    assert!(visit(&mut lab, 0, 0, 4));
    assert_eq!(lab.predict(1, 0), Some(5));
    assert!(visit(&mut lab, 1, 0, 9));
    let surprise = lab.evidence.clone();
    assert_eq!(surprise.surprises, 1);
    assert_eq!(surprise.hits, 0);
    assert_eq!(surprise.retested, 0);
    assert_eq!(surprise.confirmed, 0);

    // 即使修正后能正确预测旧样本，重走也不能消除疑问。
    assert!(!visit(&mut lab, 1, 0, 9));
    assert!(!visit(&mut lab, 0, 0, 4));
    assert_eq!(lab.evidence, surprise);
    assert!(visit(&mut lab, 0, 1, 0));
    assert!(visit(&mut lab, 2, 1, 2));
    assert_eq!(lab.evidence.hits, 1);
    assert_eq!(lab.evidence.retested, 0);
    assert_eq!(lab.evidence.confirmed, 0);

    assert_eq!(lab.predict(3, 0), Some(11));
    assert!(visit(&mut lab, 3, 0, 11));
    assert_eq!(lab.evidence.retested, 1);
    assert_eq!(lab.evidence.confirmed, 1);
    let example = lab.evidence.example.as_ref().unwrap();
    assert_eq!(example["signals"], 1);
    assert_eq!(example["test"]["signals"], 3);
    assert_eq!(example["test"]["predicted"], 11);
    assert_eq!(example["test"]["actual"], 11);
    assert!(visit(&mut lab, 2, 0, 6));
    assert_eq!(lab.evidence.confirmed, 1);
}

#[test]
fn an_unverified_shortcut_cannot_be_used_for_navigation() {
    let mut lab = Lab::new(2);
    let brain = Brain::explorer();
    assert!(visit(&mut lab, 0, 0, 4));
    for a in 1..lab.actions {
        assert!(visit(&mut lab, 1, a, 1));
    }
    // 预测的地点 5 有多个全新动作，策略会优先选择它们，但目前不能借道。
    assert_eq!(lab.predict(1, 0), Some(5));
    assert_eq!(lab.plan(1, &brain, None).unwrap(), [0]);
    assert!(visit(&mut lab, 1, 0, 9));
    for a in 0..3 {
        assert!(visit(&mut lab, 9, a, 9));
    }
    assert_eq!(lab.plan(1, &brain, None).unwrap(), [0, 3]);
}

#[test]
fn cpu_walk_resumes_mid_route_and_matches_independent_replay() {
    let device = Device::open(DeviceKind::Cpu).unwrap();
    let brain = Brain::explorer();
    for rank in [2, 5] {
        let world = terrain::new(rank, 17);
        let mut survey = Survey::new(rank, 3);
        let mut lab = Lab::new(rank);
        let total = lab.observed.len();
        let mut resumed = false;
        let mut prefix = None;
        while lab.evidence.experiments < total {
            let path = lab.plan(survey.at, &brain, None).unwrap();
            assert!(!path.is_empty());
            let before = lab.evidence.experiments;
            for (i, &expected) in path.iter().enumerate() {
                let a = survey.choose(&lab, &brain, &device).unwrap().unwrap();
                assert_eq!(a, expected);
                let s = survey.at;
                let unknown = lab.observed[s * lab.actions + a] == UNKNOWN;
                assert_eq!(unknown, i + 1 == path.len());
                let forecast = lab.predict(s, a);
                survey
                    .observe(&mut lab, a, world.step(s, a), forecast)
                    .unwrap();
                if !resumed && !survey.pending.is_empty() {
                    let bytes = serde_json::to_vec(&survey).unwrap();
                    let loaded: Survey = serde_json::from_slice(&bytes).unwrap();
                    let restored = loaded.restore(|s, a| world.step(s, a)).unwrap();
                    assert_eq!(loaded.pending, survey.pending);
                    assert_eq!(restored.evidence, lab.evidence);
                    assert_eq!(restored.observed, lab.observed);
                    assert_eq!(
                        restored.plan(loaded.at, &brain, Some(&device)).unwrap(),
                        lab.plan(survey.at, &brain, None).unwrap()
                    );
                    survey = loaded;
                    lab = restored;
                    resumed = true;
                }
            }
            assert_eq!(lab.evidence.experiments, before + 1);
            if lab.evidence.experiments == REPLAY.min(total) {
                prefix = Some((survey.steps, lab.evidence.hits));
            }
        }
        assert!(resumed);
        assert_eq!(survey.choose(&lab, &brain, &device).unwrap(), None);
        let restored = survey.restore(|s, a| world.step(s, a)).unwrap();
        assert_eq!(restored.evidence, lab.evidence);
        let atlas = survey.finish(&lab, &brain).unwrap();
        atlas.validate().unwrap();
        let replay = atlas.replay(&brain).unwrap();
        assert_eq!(replay.experiments, REPLAY.min(total));
        assert_eq!(Some((replay.moves, replay.hits)), prefix);
    }
}

#[test]
fn missed_prediction_can_become_a_verified_two_move_goal() {
    let mut lab = Lab::new(2);
    // 观察过 9 -> 13 -> 5，尚未在 1 试过动作 0。
    assert!(visit(&mut lab, 9, 2, 13));
    assert!(visit(&mut lab, 13, 3, 5));
    assert!(visit(&mut lab, 0, 0, 4));
    assert_eq!(lab.predict(1, 0), Some(5));
    assert!(visit(&mut lab, 1, 0, 9));
    // 用一个偏好检验相互冲突的假设的策略与初始策略作对照。
    let mut brain = Brain::explorer();
    assert!(
        lab.itinerary(9, &brain, None, lab.missed)
            .unwrap()
            .1
            .is_none()
    );
    brain.edit(nncoss_encoder::Edit::Weight(0, 1, 16)).unwrap();
    let (path, goal) = lab.itinerary(9, &brain, None, lab.missed).unwrap();
    let plan = goal.unwrap();
    assert_eq!(plan.goal, 5);
    assert_eq!(plan.failed, [1, 0, 9]);
    assert_eq!(plan.route, [2, 3]);
    assert!(path.len() > 2);
    let mut track = Recoveries {
        active: Some((plan, 0)),
        ..Default::default()
    };
    track.step(2, 13).unwrap();
    assert_eq!(track.arrived, 0);
    let saved = serde_json::to_vec(&track).unwrap();
    let mut restored: Recoveries = serde_json::from_slice(&saved).unwrap();
    assert!(track.step(3, 6).is_err());
    assert_eq!(track.arrived, 0);
    restored.step(3, 5).unwrap();
    assert_eq!(restored.multi_step, 1);
    assert_eq!(restored.arrived, 1);
}

#[test]
fn recovery_requires_the_original_goal_and_remaining_actions() {
    let brain = Brain::explorer();
    let dev = Device::open(DeviceKind::Cpu).unwrap();
    let world = terrain::new(5, 27);
    let mut survey = Survey::new(5, 0);
    let mut lab = Lab::new(5);
    while let Some(a) = survey.choose(&lab, &brain, &dev).unwrap() {
        let at = survey.at;
        let prediction = lab.predict(at, a);
        survey
            .observe(&mut lab, a, world.step(at, a), prediction)
            .unwrap();
        if let Some((plan, index)) = &survey.recoveries.active {
            assert!(*index > 0);
            assert!(plan.route.len() > 1);
            let check = |s, a| world.step(s, a);
            survey.restore(check).unwrap();
            let mut damaged: Survey = serde_json::from_value(json!(survey)).unwrap();
            damaged.recoveries.active.as_mut().unwrap().0.goal ^= 1;
            assert!(damaged.restore(check).is_err());
            survey.pending[0] ^= 1;
            assert!(survey.restore(check).is_err());
            return;
        }
    }
    panic!("未生成多步绕行");
}

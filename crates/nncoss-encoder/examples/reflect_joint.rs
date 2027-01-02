//! Evaluate and edit only a copy of the numerical fusion gate.
#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), String> {
    use nncoss_encoder::reading::{Case, joint::Joint};
    use std::{env, fs, path::PathBuf};
    let args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [state, book, reading, out] = args.as_slice() else {
        return Err("reflect_joint STATE DIALOGUES PRACTICE NEW_DIR".into());
    };
    if out.exists() {
        return Err("请选择新的输出目录".into());
    }
    let read = |path: &PathBuf| fs::read(path).map_err(|e| e.to_string());
    let mut dialogs: Vec<Vec<String>> =
        serde_json::from_slice(&read(book)?).map_err(|e| e.to_string())?;
    let cases: Vec<Case> = serde_json::from_slice(&read(reading)?).map_err(|e| e.to_string())?;
    for c in cases {
        let mut history = c.context;
        history.extend([c.question, c.answer]);
        dialogs.push(history);
    }
    let joint = Joint::open(state)?.ok_or("没有联合权重")?;
    let (weights, report) = joint.reflect(&dialogs)?;
    fs::create_dir(out).map_err(|e| e.to_string())?;
    fs::write(
        out.join("joint.weights"),
        serde_json::to_vec(&weights).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    println!("{report}");
    Ok(())
}
#[cfg(target_arch = "wasm32")]
fn main() {}

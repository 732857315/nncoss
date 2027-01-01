//! 共享权重的双向关系图编码器。模型只有结构和直接构造的投影，知识由调用方持有。
//! 以有限集合的逐元素归属和程序中的布尔条件为两种输入，使用同一组隐元。
//! 约束传播只保证局部一致性，未确定的节点保持未知。
mod conversation;
mod dialogue;
pub mod discovery;
mod evolve;
mod network;
mod plastic;
pub mod reading;
mod think;
pub use conversation::{explorations, validate_turn};
pub use plastic::{Brain, Edit};

pub use evolve::Structure;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use network::{Encoder, Graph, MAX_EDGES};
use nncoss_nn::task::{Options, Output, Task};
use nncoss_nn::{Device, Packed, Source, WritePrecision};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const KIND: &str = "encoder";
pub const PRONUNCIATION_NOTICES: &str = include_str!("../../../docs/encoder-notices.md");
pub const MODEL_TYPE: &str = "nncoss_relation_encoder";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    version: u32,
    max_rounds: usize,
}

pub fn load_task(source: &Source, options: &Options) -> Result<Box<dyn Task>, String> {
    source.expect_kind(KIND)?;
    let cfg: Config = serde_json::from_slice(&source.read("config.json")?)
        .map_err(|e| format!("关系编码器配置无效：{e}"))?;
    if cfg.model_type != MODEL_TYPE || cfg.version != 1 || !(1..=256).contains(&cfg.max_rounds) {
        return Err("需要 nncoss_relation_encoder v1，max_rounds 为 1..=256".into());
    }
    if options.precision.is_some_and(|p| p != WritePrecision::F32) {
        return Err("关系编码器只支持 f32".into());
    }
    Ok(Box::new(Encoder::new(
        Device::open_with(&options.device_options())?,
        cfg.max_rounds,
    )?))
}

pub fn pack(dir: &Path, output: &Path, precision: WritePrecision) -> Result<Packed, String> {
    nncoss_nn::pack(dir, output, KIND, |src| {
        load_task(
            src,
            &Options {
                precision: Some(precision),
                ..Options::default()
            },
        )
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Term {
    Known(bool),
    Variable(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SetProblem {
    op: String,
    universe: Vec<i32>,
    left: Vec<i32>,
    right: Vec<i32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lesson {
    source: String,
    problem: SetProblem,
    result: Vec<i32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Book {
    version: u32,
    #[serde(default)]
    rules: BTreeMap<String, Vec<u8>>,
    #[serde(default)]
    lessons: Vec<Lesson>,
}

// 显式固定字段顺序，避免 serde_json 的 preserve_order 特性影响跨端知识文件。
#[derive(Serialize)]
struct Snapshot<'a> {
    version: u32,
    rules: &'a BTreeMap<&'a String, Vec<u8>>,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Request {
    study: bool,
    evolve: Option<Structure>,
    reflect: bool,
    probe: Option<String>,
    verify: bool,
    gates: Vec<(String, Term, Term, Term)>,
    sets: Vec<SetProblem>,
}

type Names = BTreeMap<String, usize>;
struct Session {
    graph: Graph,
    rules: Names,
    vars: Names,
}

fn check_name(name: &str) -> Result<(), String> {
    if name.trim().is_empty() || name.len() > 128 {
        return Err("关系和变量名称须非空且不超过 128 字节".into());
    }
    Ok(())
}

impl Session {
    fn new() -> Self {
        let mut graph = Graph::default();
        // 0、1 号节点分别是常量 false、true。
        graph.node(1);
        graph.node(2);
        Self {
            graph,
            rules: Names::new(),
            vars: Names::new(),
        }
    }

    fn rule(&mut self, name: &str) -> Result<usize, String> {
        check_name(name)?;
        Ok(*self
            .rules
            .entry(name.into())
            .or_insert_with(|| self.graph.node(u16::MAX)))
    }

    fn term(&mut self, term: Term, study: bool) -> Result<usize, String> {
        match term {
            Term::Known(b) => Ok(usize::from(b)),
            Term::Variable(name) => {
                if study {
                    return Err("学习用的门必须给出完整观察，不能把推测写入知识".into());
                }
                check_name(&name)?;
                Ok(*self.vars.entry(name).or_insert_with(|| self.graph.node(3)))
            }
        }
    }

    fn set(
        &mut self,
        p: SetProblem,
        answer: Option<Vec<i32>>,
    ) -> Result<Vec<(i32, usize)>, String> {
        let rule = self.rule(&p.op)?;
        let universe: BTreeSet<_> = p.universe.iter().copied().collect();
        if universe.is_empty() || universe.len() != p.universe.len() {
            return Err("全集须非空且无重复元素".into());
        }
        let subset = |v: Vec<i32>| {
            let set: BTreeSet<_> = v.into_iter().collect();
            if !set.is_subset(&universe) {
                return Err("集合元素超出全集".to_string());
            }
            Ok(set)
        };
        let left = subset(p.left)?;
        let right = subset(p.right)?;
        let known = answer.map(subset).transpose()?;
        let mut output = Vec::new();
        for n in universe {
            let z = if let Some(set) = &known {
                usize::from(set.contains(&n))
            } else {
                let id = self.graph.node(3);
                output.push((n, id));
                id
            };
            self.graph.edge([
                usize::from(left.contains(&n)),
                usize::from(right.contains(&n)),
                z,
                rule,
            ])?;
        }
        Ok(output)
    }

    // probe 分两支检验一个变量。verify 覆盖所有未定名变量，预算在展开前检查。
    // 固定这些变量后，每个门只约束一个规则，集合的未知结果都是独立叶节点。
    // 因而在完整模式下，每条存活分支的各个剩余候选都有实际的解支持。
    fn probe(&mut self, model: &Encoder, name: Option<&str>) -> Result<Value, String> {
        let nodes = if let Some(name) = name {
            let &node = self
                .vars
                .get(name)
                .ok_or_else(|| format!("没有变量 {name}"))?;
            if self.graph.domains[node] != 3 {
                return Ok(json!({"variable":name,"already_known":true}));
            }
            vec![node]
        } else {
            self.vars
                .values()
                .copied()
                .filter(|&id| self.graph.domains[id] == 3)
                .collect()
        };
        if nodes.len() > 8 || self.graph.edges.len() * (1 << nodes.len()) > MAX_EDGES * 2 {
            return Err("完整检验最多 8 个未定变量，分支数乘以关系数最多 8192".into());
        }
        let cases = 1usize << nodes.len();
        let mut surviving = vec![0u16; self.graph.domains.len()];
        let mut viable = 0;
        let mut branches = Vec::new();
        for bits in 0..cases {
            let mut branch = self.graph.clone();
            for (i, &node) in nodes.iter().enumerate() {
                branch.domains[node] = 1 << ((bits >> i) & 1);
            }
            let report = model.encode(&mut branch, false)?;
            if report.converged {
                viable += 1;
                for (dst, src) in surviving.iter_mut().zip(branch.domains) {
                    *dst |= src;
                }
            } else if report.conflict.is_none() {
                return Err("假设检验达到轮数限制，未得出结论".into());
            }
            if name.is_some() {
                branches.push(json!({"assume":bits==1,"conflict_edge":report.conflict,"removed":report.removed}));
            }
        }
        self.graph.domains = surviving;
        Ok(if let Some(name) = name {
            json!({"variable":name,"branches":branches})
        } else {
            json!({"cases":cases,"viable":viable})
        })
    }

    fn read(&mut self, input: &[u8]) -> Result<(), String> {
        if input.is_empty() {
            return Ok(());
        }
        if input.len() > 1024 * 1024 {
            return Err("外部知识不能超过 1 MiB".into());
        }
        let book: Book =
            serde_json::from_slice(input).map_err(|e| format!("知识 JSON 无效：{e}"))?;
        if book.version != 1 || book.rules.len() > MAX_EDGES {
            return Err("知识版本须为 1，规则最多 4096 项".into());
        }
        for (name, candidates) in book.rules {
            if candidates.is_empty() || candidates.iter().any(|&c| c >= 16) {
                return Err(format!("{name} 的候选须为 0..15 的非空列表"));
            }
            let id = self.rule(&name)?;
            self.graph.domains[id] = candidates.iter().fold(0u16, |mask, c| mask | (1u16 << *c));
        }
        for lesson in book.lessons {
            if lesson.source.trim().is_empty() {
                return Err("学习例子缺少来源".into());
            }
            self.set(lesson.problem, Some(lesson.result))
                .map_err(|e| format!("{}：{e}", lesson.source))?;
        }
        Ok(())
    }
}

// 名称只用于显示。四位码按 00、01、10、11 的顺序从最低位读出。
const RUST: [&str; 16] = [
    "false",
    "!(a || b)",
    "!a && b",
    "!a",
    "a && !b",
    "!b",
    "a != b",
    "!(a && b)",
    "a && b",
    "a == b",
    "b",
    "!a || b",
    "a",
    "a || !b",
    "a || b",
    "true",
];

fn rule_info(candidates: &[u8]) -> Value {
    if let [one] = candidates {
        return json!({"candidates":candidates,"rust":RUST[*one as usize]});
    }
    // 询问最能区分现有假设的输入。平局时按 00,01,10,11 排序。
    let pair = (0..4)
        .min_by_key(|&p| {
            let ones = candidates.iter().filter(|&&c| (c >> p) & 1 == 1).count();
            ones.abs_diff(candidates.len() - ones)
        })
        .unwrap();
    json!({"candidates":candidates,"ask":[pair & 2 != 0,pair & 1 != 0]})
}

impl Task for Encoder {
    fn kind(&self) -> &str {
        KIND
    }

    fn info(&self) -> Value {
        json!({"kind":KIND,"version":1,"device":self.device().name(),
            "chat":{"chat":"中文或英文消息，input 为外部对话记录","brain":"独立数值投影，adapt 开启反思","structured":"true 使用旧版规则会话","context":"可选，上轮返回的会话状态","reply":"回复文字","pronunciation":"输入与输出的读音"},
            "think":"从外部转移观察推断接线、选择实验、规划动作",
            "discover":"带可变策略的主动探索，支持一至四输入依赖",
            "architecture":"bidirectional-recurrent-graph","max_edges":MAX_EDGES,
            "request":{"study":"bool","evolve":"可选，结构状态 {version:1,links:[]}","reflect":"仅整理结构，不接收题目或知识","probe":"可选，检验一个变量的两种取值","verify":"完整检验小图的全部变量赋值","gates":"[[op,x,y,z]]","sets":"[{op,universe,left,right}]"},
            "input":"可选外部知识 JSON v1（rules、lessons）",
            "output":"规则候选、变量、集合及状态，study 时另输出知识 JSON 字节"})
    }

    fn run(&self, request: &Value, input: &[u8]) -> Result<Output, String> {
        if request.get("discover").is_some() {
            return discovery::run(self, request, input);
        }
        if request.get("think").is_some() {
            return think::run(self, request, input);
        }
        if request.get("chat").is_some() {
            if let Some(structured) = request.get("structured") {
                let mut req = request.clone();
                req.as_object_mut().unwrap().remove("structured");
                return match structured.as_bool() {
                    Some(true) => dialogue::run(self, &req, input),
                    Some(false) => conversation::run(self, &req, input),
                    None => Err("structured 需要布尔值".into()),
                };
            }
            return conversation::run(self, request, input);
        }
        let req: Request =
            serde_json::from_value(request.clone()).map_err(|e| format!("编码请求无效：{e}"))?;
        if let Some(state) = &req.evolve {
            state.validate()?;
            if req.study || req.probe.is_some() || req.verify {
                return Err("结构进化与 study、probe、verify 互斥".into());
            }
        }
        if req.reflect {
            if !input.is_empty() || !req.gates.is_empty() || !req.sets.is_empty() {
                return Err("反思只接受结构状态".into());
            }
            let mut state = req.evolve.ok_or("反思需要 evolve 结构状态")?;
            let added = state.reflect()?;
            return Ok(Output::json(json!({
                "status":"reflected","evolution":{"state":state,"added":added}
            })));
        }
        if req.verify && req.probe.is_some() {
            return Err("verify 和 probe 只能选择一种".into());
        }
        if req.study && (!req.sets.is_empty() || req.probe.is_some() || req.verify) {
            return Err("study 不接受待求解的集合或假设".into());
        }
        let mut s = Session::new();
        s.read(input)?;
        for (op, x, y, z) in req.gates {
            let rule = s.rule(&op)?;
            let ids = [
                s.term(x, req.study)?,
                s.term(y, req.study)?,
                s.term(z, req.study)?,
                rule,
            ];
            s.graph.edge(ids)?;
        }
        let queries = req
            .sets
            .into_iter()
            .map(|p| s.set(p, None))
            .collect::<Result<Vec<_>, _>>()?;
        if s.graph.edges.is_empty() {
            return Err("至少给一个例子或待求关系".into());
        }
        let report = self.encode(&mut s.graph, req.evolve.is_some())?;
        if let Some(edge) = report.conflict {
            if req.study {
                return Err(format!("观察冲突，终止于关系 {edge}，不写知识"));
            }
            return Ok(Output::json(
                json!({"status":"conflict","edge":edge,"removed":report.removed}),
            ));
        }
        if !report.converged {
            if req.study {
                return Err("达到轮数限制，不写知识".into());
            }
            return Ok(Output::json(
                json!({"status":"limit","removed":report.removed}),
            ));
        }
        let evolution = if let Some(state) = req.evolve {
            let (detail, conflict) = s.grow(self, state, &report.pairs)?;
            if conflict {
                return Ok(Output::json(json!({
                    "status":"conflict","removed":report.removed,"evolution":detail
                })));
            }
            Some(detail)
        } else {
            None
        };
        let probe = if req.probe.is_some() || req.verify {
            Some(s.probe(self, req.probe.as_deref())?)
        } else {
            None
        };
        if s.graph.domains.contains(&0) {
            return Ok(Output::json(
                json!({"status":"conflict","probe":probe,"removed":report.removed}),
            ));
        }
        let state = |&id: &usize| s.graph.domains[id];
        let rules: BTreeMap<_, _> = s
            .rules
            .iter()
            .map(|(name, id)| {
                let ids: Vec<u8> = (0..16).filter(|&c| state(id) & (1 << c) != 0).collect();
                (name, ids)
            })
            .collect();
        let bytes = if req.study {
            let snapshot = serde_json::to_vec(&Snapshot {
                version: 1,
                rules: &rules,
            })
            .map_err(|e| e.to_string())?;
            if rules.len() > MAX_EDGES || snapshot.len() > 1024 * 1024 {
                return Err("输出知识超出可读取的大小".into());
            }
            snapshot
        } else {
            Vec::new()
        };
        let info: BTreeMap<_, _> = rules.iter().map(|(n, cs)| (n, rule_info(cs))).collect();
        let vars: BTreeMap<_, _> = s
            .vars
            .iter()
            .map(|(n, i)| {
                (
                    n,
                    match state(i) {
                        1 => Some(false),
                        2 => Some(true),
                        _ => None,
                    },
                )
            })
            .collect();
        let sets: Vec<_> = queries
            .iter()
            .map(|query| {
                let collect = |mask| {
                    query
                        .iter()
                        .filter_map(|(n, i)| (state(i) == mask).then_some(n))
                        .collect::<Vec<_>>()
                };
                json!({"included":collect(2),"unknown":collect(3)})
            })
            .collect();
        let status = if s.graph.domains.iter().all(|x| x.is_power_of_two()) {
            "solved"
        } else {
            "partial"
        };
        let mut json = json!({
            "status":status,
            "rules":info,
            "variables":vars,
            "sets":sets,
            "removed":report.removed,
            "probe":probe
        });
        if let Some(detail) = evolution {
            json["evolution"] = detail;
        }
        Ok(Output { json, bytes })
    }
}

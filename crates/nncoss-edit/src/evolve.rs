//! 非传统训练猜测式网络：自治自我进化引擎（Self-Evolving Conjecture Engine）。
//!
//! 不同于依赖大规模数据集与反向传播的传统训练，本模块直接面向已有模型权重与结构，
//! 通过“**提出猜测（自我反思 / 变异）→ 原子编辑 → 宕机健康探针 → 适者生存选择 → 宕机自动复原 → 反思记忆落盘**”
//! 的闭环，在长时间运行中让模型自我修正权重、裁剪子层、重排或克隆扩容。
//!
//! - **宕机自动复原（[`Watchdog`] + [`CheckpointRing`]）**：
//!   - 永远锁定初始健康锚点（`anchor`）与历史最优代（`champion`），并保留最近 `K` 代快照（SHA-256 校验）；
//!   - 使用 `std::panic::catch_unwind`、模型解析校验、logits 有限性/方差塌缩/交叉熵探针，以及
//!     贪心生成 n-gram 重复死循环检测；任一探针失败即刻回滚到 `champion`（必要时回退到 `anchor`），
//!     并将失败原因写入反思账本 `ledger.jsonl`，避免后代重复踩坑。
//! - **可插拔提案器（[`Proposer`]）**：
//!   - [`StochasticMutator`]：纯无梯度确定性 `splitmix64` 变异基线；
//!   - [`ReflectProposer`]：基于反思提示词（[`build_reflection_prompt`]）调用 LLM 自身或外部裁判模型
//!     输出 JSON 猜测计划（[`Proposal`]），解析失败时可自动回退到受控变异。
//! - **长时间可断点续跑**：
//!   - 全部世代记录追加写入 `workdir/ledger.jsonl`，`anchor.bin` 与 `champion.bin` 原子落盘，
//!     重启后自动续接上一代编号与最优模型。

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nncoss_core::sha256::sha256_bytes;
use nncoss_core::verified::{RecoveryRing, commit_generation, recovery_new};
use nncoss_llm::{Model, Session};
use nncoss_nn::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};

use crate::{Edit, ModelFile, Sublayer, Target, splitmix_next};

/// 一次猜测式编辑提案。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    #[serde(default)]
    pub hypothesis: String,
    pub edits: Vec<Edit>,
}

/// 一条用于健康检查与适应度打分的 token 探针。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Probe {
    pub prompt: Vec<u32>,
    #[serde(default)]
    pub target: Vec<u32>,
    #[serde(default = "default_weight")]
    pub weight: f64,
}

fn default_weight() -> f64 {
    1.0
}

/// 宕机健康探针阈值。
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct HealthConfig {
    /// logits 绝对值上限（超过视为数值爆炸）。
    pub max_logit_abs: f32,
    /// logits 标准差下限（低于此值视为全零/塌缩“脑死亡”）。
    pub min_logit_std: f64,
    /// 单探针最大允许平均交叉熵。
    pub max_cross_entropy: f64,
    /// 死循环检测贪心生成步数（0 表示跳过）。
    pub loop_check_steps: usize,
    /// 重复 3-gram 占比上限（超过则视为重复循环宕机）。
    pub max_repeat_ratio: f64,
    /// 探针推理上下文上限。
    pub max_context: usize,
    /// 最多允许的层数（防止无节制 `DuplicateLayer` 撑爆内存）。
    pub max_layers: usize,
}

impl Default for HealthConfig {
    fn default() -> Self {
        Self {
            max_logit_abs: 1e4,
            min_logit_std: 1e-6,
            max_cross_entropy: 40.0,
            loop_check_steps: 16,
            max_repeat_ratio: 0.75,
            max_context: 512,
            max_layers: 128,
        }
    }
}

/// 一次健康检查的结果。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HealthReport {
    pub healthy: bool,
    pub layers: usize,
    pub logit_std: f64,
    pub repeat_ratio: f64,
    pub failure_reason: Option<String>,
}

/// 适应度评测结果（`score` 越大越好）。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalScore {
    pub score: f64,
    pub mean_ce: f64,
    pub exact_rate: f64,
    pub details: String,
}

/// 单个世代的判决结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Promoted,
    Rejected,
    RolledBack,
}

/// 写入 `ledger.jsonl` 的单代进化与反思记录。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerationRecord {
    pub generation: usize,
    pub hypothesis: String,
    pub edits: Vec<Edit>,
    pub verdict: Verdict,
    pub score: Option<f64>,
    pub champion_score: f64,
    pub layers: usize,
    pub note: String,
    pub elapsed_ms: u128,
}

/// 进化运行配置。
#[derive(Clone, Debug)]
pub struct EvolutionConfig {
    pub workdir: PathBuf,
    pub goal: String,
    pub min_gain: f64,
    /// 当得分持平（差值在 `[-tie_tolerance, min_gain]`）且层数更少时，允许更轻量后代胜出。
    pub prefer_smaller_on_tie: bool,
    pub tie_tolerance: f64,
    pub ring_capacity: usize,
    pub memory_window: usize,
    pub health: HealthConfig,
}

impl Default for EvolutionConfig {
    fn default() -> Self {
        Self {
            workdir: PathBuf::from("tmp/evolve"),
            goal: "在不破坏数值稳定与基础能力的前提下，提升目标探针表现并精简冗余结构".into(),
            min_gain: 1e-6,
            prefer_smaller_on_tie: true,
            tie_tolerance: 1e-4,
            ring_capacity: 8,
            memory_window: 12,
            health: HealthConfig::default(),
        }
    }
}

/// 提案上下文（供自我反思 LLM 或变异器读取）。
#[derive(Clone, Debug)]
pub struct ProposalContext<'a> {
    pub generation: usize,
    pub goal: &'a str,
    pub layer_count: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub head_count: usize,
    pub kv_head_count: usize,
    pub quantized: bool,
    pub champion_score: f64,
    pub recent_records: &'a [GenerationRecord],
}

/// 猜测提案器接口（LLM 自我反思 / 变异器 / 混合策略）。
pub trait Proposer {
    fn propose(&mut self, ctx: &ProposalContext<'_>) -> Result<Proposal, String>;
}

/// 适应度评测器接口。
pub trait Evaluator {
    fn evaluate(&mut self, model: &Arc<Model>, max_context: usize) -> Result<EvalScore, String>;
}

/// 持久化到 `workdir/manifest.json` 的快照环元数据（重启后核验 SHA-256 锚点与最优代）。
#[derive(Clone, Debug, Serialize, Deserialize)]
struct RingManifest {
    anchor_sha: String,
    champion_sha: String,
    champion_score: f64,
    champion_layers: usize,
    rollbacks: u32,
}

/// 类人脑安全快照环：永久锁定 `anchor` 与 `champion`，维护最近 `K` 代历史与 SHA-256 校验，
/// 并由形式化验证微核 [`RecoveryRing`] 约束锚点不可变与单调晋升状态转移。
pub struct CheckpointRing {
    workdir: PathBuf,
    anchor: Vec<u8>,
    anchor_sha: String,
    champion: Vec<u8>,
    champion_sha: String,
    champion_score: f64,
    champion_layers: usize,
    ring: VecDeque<(usize, PathBuf)>,
    capacity: usize,
    kernel: RecoveryRing,
}

fn score_to_bp(score: f64) -> u32 {
    // 映射到 [0, 1_000_000] 的有序单调基点值供形式化微核状态机跟踪。
    if !score.is_finite() {
        return 0;
    }
    let shifted = (score + 100.0).clamp(0.0, 200.0);
    (shifted * 5_000.0).round() as u32
}

fn parse_ring_gen(path: &Path) -> Option<usize> {
    let stem = path.file_stem()?.to_str()?;
    let digits = stem.strip_prefix("gen_")?;
    digits.parse::<usize>().ok()
}

fn scan_existing_ring(ring_dir: &Path) -> VecDeque<(usize, PathBuf)> {
    let mut found: Vec<(usize, PathBuf)> = fs::read_dir(ring_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("bin"))
        .filter_map(|p| parse_ring_gen(&p).map(|g| (g, p)))
        .collect();
    found.sort_by_key(|(g, _)| *g);
    found.into_iter().collect()
}

fn sha_hex(bytes: &[u8]) -> String {
    let digest = sha256_bytes(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("创建目录失败：{e}"))?;
    }
    let tmp = path.with_extension("tmp");
    {
        let mut f = fs::File::create(&tmp).map_err(|e| format!("创建临时快照失败：{e}"))?;
        f.write_all(bytes)
            .map_err(|e| format!("写入快照失败：{e}"))?;
        let _ = f.sync_all();
    }
    fs::rename(&tmp, path).map_err(|e| format!("原子替换快照失败：{e}"))
}

impl CheckpointRing {
    fn save_manifest(&self) -> Result<(), String> {
        let manifest = RingManifest {
            anchor_sha: self.anchor_sha.clone(),
            champion_sha: self.champion_sha.clone(),
            champion_score: self.champion_score,
            champion_layers: self.champion_layers,
            rollbacks: self.kernel.rollbacks,
        };
        let json =
            serde_json::to_vec_pretty(&manifest).map_err(|e| format!("序列化快照清单失败：{e}"))?;
        write_atomic(&self.workdir.join("manifest.json"), &json)
    }

    pub fn open_or_init(
        workdir: &Path,
        initial_bytes: &[u8],
        initial_score: f64,
        initial_layers: usize,
        capacity: usize,
    ) -> Result<Self, String> {
        let ring_dir = workdir.join("ring");
        fs::create_dir_all(&ring_dir).map_err(|e| format!("创建进化工作目录失败：{e}"))?;
        let anchor_path = workdir.join("anchor.bin");
        let champ_path = workdir.join("champion.bin");
        let manifest_path = workdir.join("manifest.json");
        let persisted: Option<RingManifest> = fs::read(&manifest_path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());

        let anchor = if anchor_path.is_file() {
            fs::read(&anchor_path).map_err(|e| format!("读取 anchor.bin 失败：{e}"))?
        } else {
            write_atomic(&anchor_path, initial_bytes)?;
            initial_bytes.to_vec()
        };
        let anchor_sha = sha_hex(&anchor);
        if let Some(m) = &persisted
            && m.anchor_sha != anchor_sha
        {
            return Err("anchor.bin SHA-256 与 manifest.json 不一致，拒绝在损坏锚点上续跑".into());
        }

        let mut champion = if champ_path.is_file() {
            fs::read(&champ_path).map_err(|e| format!("读取 champion.bin 失败：{e}"))?
        } else {
            write_atomic(&champ_path, initial_bytes)?;
            initial_bytes.to_vec()
        };
        let mut champion_sha = sha_hex(&champion);
        let mut champion_score = initial_score;
        let mut champion_layers = initial_layers;
        let mut rollbacks = 0u32;

        if let Some(m) = &persisted {
            rollbacks = m.rollbacks;
            if m.champion_sha != champion_sha {
                // 磁盘上的 champion.bin 校验失败，自动回退到已校验的 anchor.bin。
                champion = anchor.clone();
                champion_sha = anchor_sha.clone();
                write_atomic(&champ_path, &champion)?;
                rollbacks = rollbacks.saturating_add(1);
            } else {
                champion_score = m.champion_score;
                champion_layers = m.champion_layers;
            }
        }

        let cap = capacity.max(1);
        let mut ring = scan_existing_ring(&ring_dir);
        while ring.len() > cap {
            if let Some((_, old)) = ring.pop_front() {
                let _ = fs::remove_file(old);
            }
        }
        let mut kernel = recovery_new(0, score_to_bp(champion_score));
        kernel.rollbacks = rollbacks;
        let out = Self {
            workdir: workdir.to_path_buf(),
            anchor,
            anchor_sha,
            champion,
            champion_sha,
            champion_score,
            champion_layers,
            ring,
            capacity: cap,
            kernel,
        };
        out.save_manifest()?;
        Ok(out)
    }

    pub fn champion_bytes(&self) -> &[u8] {
        &self.champion
    }

    pub fn champion_sha(&self) -> &str {
        &self.champion_sha
    }

    pub fn champion_score(&self) -> f64 {
        self.champion_score
    }

    pub fn champion_layers(&self) -> usize {
        self.champion_layers
    }

    pub fn promote(
        &mut self,
        generation: usize,
        bytes: Vec<u8>,
        score: f64,
        layers: usize,
    ) -> Result<(), String> {
        let champ_path = self.workdir.join("champion.bin");
        write_atomic(&champ_path, &bytes)?;
        let hist_path = self
            .workdir
            .join("ring")
            .join(format!("gen_{generation:06}.bin"));
        write_atomic(&hist_path, &bytes)?;
        self.ring.push_back((generation, hist_path));
        while self.ring.len() > self.capacity {
            if let Some((_, old)) = self.ring.pop_front() {
                let _ = fs::remove_file(old);
            }
        }
        self.champion_sha = sha_hex(&bytes);
        self.champion = bytes;
        self.champion_score = score;
        self.champion_layers = layers;
        self.kernel = commit_generation(
            self.kernel,
            generation as u64,
            true,
            score_to_bp(score).max(self.kernel.champion_score_bp),
        );
        self.save_manifest()?;
        Ok(())
    }

    pub fn record_rollback(&mut self, generation: usize) {
        self.kernel = commit_generation(self.kernel, generation as u64, false, 0);
        let _ = self.save_manifest();
    }

    pub fn kernel_state(&self) -> RecoveryRing {
        self.kernel
    }

    /// 校验 `champion` 完整性；若损坏则自动回退到磁盘 `champion.bin` 或初始 `anchor.bin`。
    pub fn ensure_intact(&mut self) -> Result<bool, String> {
        if sha_hex(&self.champion) == self.champion_sha {
            return Ok(true);
        }
        let champ_path = self.workdir.join("champion.bin");
        if let Ok(disk) = fs::read(&champ_path)
            && sha_hex(&disk) == self.champion_sha
        {
            self.champion = disk;
            return Ok(false);
        }
        if sha_hex(&self.anchor) == self.anchor_sha {
            self.champion = self.anchor.clone();
            self.champion_sha = self.anchor_sha.clone();
            let _ = write_atomic(&champ_path, &self.champion);
            return Ok(false);
        }
        let anchor_path = self.workdir.join("anchor.bin");
        let disk = fs::read(&anchor_path).map_err(|e| format!("锚点快照亦损坏：{e}"))?;
        if sha_hex(&disk) != self.anchor_sha {
            return Err("anchor.bin SHA-256 校验失败，无法自动复原".into());
        }
        self.anchor = disk.clone();
        self.champion = disk;
        self.champion_sha = self.anchor_sha.clone();
        let _ = write_atomic(&champ_path, &self.champion);
        Ok(false)
    }
}

/// 三道健康探针（格式/加载 + 数值有限性与方差 + 重复死循环检测）。
pub fn run_health_check(
    bytes: &[u8],
    probes: &[Probe],
    cfg: &HealthConfig,
) -> (HealthReport, Option<Arc<Model>>) {
    let loaded = catch_unwind(AssertUnwindSafe(|| {
        let model = Model::from_bytes(bytes).map_err(|e| format!("模型加载失败：{e}"))?;
        if model.config().layer_count > cfg.max_layers {
            return Err(format!(
                "层数 {} 超过上限 {}",
                model.config().layer_count,
                cfg.max_layers
            ));
        }
        Ok(Arc::new(model))
    }));
    let model = match loaded {
        Ok(Ok(m)) => m,
        Ok(Err(reason)) => {
            return (
                HealthReport {
                    healthy: false,
                    layers: 0,
                    logit_std: 0.0,
                    repeat_ratio: 1.0,
                    failure_reason: Some(reason),
                },
                None,
            );
        }
        Err(_) => {
            return (
                HealthReport {
                    healthy: false,
                    layers: 0,
                    logit_std: 0.0,
                    repeat_ratio: 1.0,
                    failure_reason: Some("模型加载触发 panic（已拦截）".into()),
                },
                None,
            );
        }
    };

    let layers = model.config().layer_count;
    let max_ctx = cfg.max_context.min(model.config().max_context).max(2);
    let check_res = catch_unwind(AssertUnwindSafe(|| -> Result<(f64, f64), String> {
        let mut session =
            Session::new(Arc::clone(&model), max_ctx).map_err(|e| format!("创建会话失败：{e}"))?;
        let mut std_sum = 0.0f64;
        let mut std_cnt = 0usize;
        let mut ce_sum = 0.0f64;
        let mut ce_cnt = 0usize;
        let vocab = model.config().vocab_size;
        for probe in probes.iter().take(4) {
            if probe.prompt.is_empty() {
                continue;
            }
            session.reset();
            let prompt: Vec<u32> = probe
                .prompt
                .iter()
                .copied()
                .take(max_ctx.saturating_sub(1))
                .map(|t| t % vocab as u32)
                .collect();
            session
                .prefill(&prompt)
                .map_err(|e| format!("探针 prefill 失败：{e}"))?;
            let logits = session
                .last_logits()
                .map_err(|e| format!("读取 logits 失败：{e}"))?;
            if logits.iter().any(|v| !v.is_finite()) {
                return Err("logits 出现 NaN 或 Inf".into());
            }
            if logits.iter().any(|v| v.abs() > cfg.max_logit_abs) {
                return Err(format!("logits 幅值爆炸（超过 {}）", cfg.max_logit_abs));
            }
            let n = logits.len().max(1) as f64;
            let mean = logits.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let var = logits
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            std_sum += var.sqrt();
            std_cnt += 1;
            if let Some(&raw_t) = probe.target.first() {
                let ce = -log_prob_of(logits, (raw_t as usize) % vocab);
                if !ce.is_finite() {
                    return Err("健康探针交叉熵非有限".into());
                }
                ce_sum += ce;
                ce_cnt += 1;
            }
        }
        let logit_std = if std_cnt > 0 {
            std_sum / std_cnt as f64
        } else {
            1.0
        };
        if std_cnt > 0 && logit_std < cfg.min_logit_std {
            return Err(format!("logits 方差塌缩（std={logit_std:e}）"));
        }
        if ce_cnt > 0 && cfg.max_cross_entropy.is_finite() {
            let mean_ce = ce_sum / ce_cnt as f64;
            if mean_ce > cfg.max_cross_entropy {
                return Err(format!(
                    "探针交叉熵超限（ce={mean_ce:.3} > {:.3}）",
                    cfg.max_cross_entropy
                ));
            }
        }

        let mut repeat_ratio = 0.0f64;
        if cfg.loop_check_steps >= 4
            && let Some(first) = probes.first().filter(|p| !p.prompt.is_empty())
        {
            session.reset();
            let gen_steps = cfg.loop_check_steps.min(max_ctx.saturating_sub(2));
            let prompt_cap = max_ctx.saturating_sub(gen_steps + 1).max(1);
            let seed_prompt: Vec<u32> = first
                .prompt
                .iter()
                .copied()
                .take(prompt_cap)
                .map(|t| t % vocab as u32)
                .collect();
            session
                .prefill(&seed_prompt)
                .map_err(|e| format!("循环探针 prefill 失败：{e}"))?;
            let mut generated = Vec::with_capacity(gen_steps);
            for _ in 0..gen_steps {
                let logits = session
                    .last_logits()
                    .map_err(|e| format!("循环探针 logits 失败：{e}"))?;
                let next = argmax(logits) as u32;
                generated.push(next);
                session
                    .decode(next)
                    .map_err(|e| format!("循环探针 decode 失败：{e}"))?;
            }
            repeat_ratio = ngram_repeat_ratio(&generated, 3);
            if repeat_ratio > cfg.max_repeat_ratio {
                return Err(format!(
                    "检测到重复死循环（3-gram 重复率={repeat_ratio:.2}）"
                ));
            }
        }
        Ok((logit_std, repeat_ratio))
    }));

    match check_res {
        Ok(Ok((logit_std, repeat_ratio))) => (
            HealthReport {
                healthy: true,
                layers,
                logit_std,
                repeat_ratio,
                failure_reason: None,
            },
            Some(model),
        ),
        Ok(Err(reason)) => (
            HealthReport {
                healthy: false,
                layers,
                logit_std: 0.0,
                repeat_ratio: 1.0,
                failure_reason: Some(reason),
            },
            None,
        ),
        Err(_) => (
            HealthReport {
                healthy: false,
                layers,
                logit_std: 0.0,
                repeat_ratio: 1.0,
                failure_reason: Some("健康探针推理触发 panic（已拦截）".into()),
            },
            None,
        ),
    }
}

fn argmax(slice: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// 计算序列中重复 n-gram 的占比（`[0.0, 1.0]`）。
pub fn ngram_repeat_ratio(tokens: &[u32], n: usize) -> f64 {
    if n == 0 || tokens.len() < n {
        return 0.0;
    }
    let mut seen: HashMap<&[u32], usize> = HashMap::new();
    let total = tokens.len() - n + 1;
    let mut repeats = 0usize;
    for win in tokens.windows(n) {
        let count = seen.entry(win).or_insert(0);
        if *count > 0 {
            repeats += 1;
        }
        *count += 1;
    }
    repeats as f64 / total as f64
}

/// 内置探针适应度评测器（负交叉熵 + 贪心精确率加分）。
pub struct ProbeEvaluator {
    pub probes: Vec<Probe>,
    pub exact_bonus: f64,
    pub max_ce: f64,
}

impl ProbeEvaluator {
    pub fn new(probes: Vec<Probe>) -> Self {
        Self {
            probes,
            exact_bonus: 0.5,
            max_ce: 40.0,
        }
    }
}

fn log_prob_of(logits: &[f32], target: usize) -> f64 {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max_v).exp()).sum();
    f64::from(logits[target]) - (f64::from(max_v) + sum.ln())
}

impl Evaluator for ProbeEvaluator {
    fn evaluate(&mut self, model: &Arc<Model>, max_context: usize) -> Result<EvalScore, String> {
        let ctx = max_context.min(model.config().max_context).max(2);
        let vocab = model.config().vocab_size;
        let mut session =
            Session::new(Arc::clone(model), ctx).map_err(|e| format!("评测创建会话失败：{e}"))?;
        let mut ce_sum = 0.0f64;
        let mut weight_sum = 0.0f64;
        let mut exact_hits = 0.0f64;
        for probe in &self.probes {
            if probe.prompt.is_empty() || probe.target.is_empty() {
                continue;
            }
            let total_len = probe.prompt.len() + probe.target.len();
            if total_len >= ctx {
                continue;
            }
            session.reset();
            let prompt: Vec<u32> = probe.prompt.iter().map(|&t| t % vocab as u32).collect();
            session.prefill(&prompt).map_err(|e| e.to_string())?;
            for (idx, &raw_t) in probe.target.iter().enumerate() {
                let t = (raw_t as usize) % vocab;
                let logits = session.last_logits().map_err(|e| e.to_string())?;
                let ce = -log_prob_of(logits, t);
                if !ce.is_finite() {
                    return Err("评测交叉熵非有限".into());
                }
                ce_sum += ce.min(self.max_ce) * probe.weight;
                weight_sum += probe.weight;
                if argmax(logits) == t {
                    exact_hits += probe.weight;
                }
                if idx + 1 < probe.target.len() {
                    session.decode(t as u32).map_err(|e| e.to_string())?;
                }
            }
        }
        if weight_sum <= 0.0 {
            return Err("无有效探针可评测（全部为空或超出 max_context）".into());
        }
        let mean_ce = ce_sum / weight_sum;
        let exact_rate = exact_hits / weight_sum;
        let score = -mean_ce + self.exact_bonus * exact_rate;
        Ok(EvalScore {
            score,
            mean_ce,
            exact_rate,
            details: format!("ce={mean_ce:.4}, exact={:.1}%", exact_rate * 100.0),
        })
    }
}

/// 构造给 LLM 自我反思的提示词（含结构摘要、目标与最近若干代成功/失败/宕机记录）。
pub fn build_reflection_prompt(ctx: &ProposalContext<'_>) -> String {
    let mut s = format!(
        "你是一个可以自由改写自身权重与结构的神经网络。请根据当前状态与历史反思提出一条**单一、具体、克制**的改进猜测。\n\
         目标：{}\n\
         当前模型：layers={} hidden={} intermediate={} heads={}/{} quantized={} champion_score={:.5}\n\
         最近进化记录（请避免重复导致 rolled_back 或 rejected 的方向）：\n",
        ctx.goal,
        ctx.layer_count,
        ctx.hidden_size,
        ctx.intermediate_size,
        ctx.head_count,
        ctx.kv_head_count,
        ctx.quantized,
        ctx.champion_score
    );
    if ctx.recent_records.is_empty() {
        s.push_str("（尚无历史记录，这是第一代探索）\n");
    } else {
        for r in ctx.recent_records {
            s.push_str(&format!(
                "- gen {}: {:?} score={:?} layers={} edits={} | 假设：{} | 说明：{}\n",
                r.generation,
                r.verdict,
                r.score,
                r.layers,
                r.edits.len(),
                r.hypothesis,
                r.note
            ));
        }
    }
    s.push_str(
        "请只输出一个 JSON 对象，可用 <edit>...</edit> 或 ```json ... ``` 包裹：\n\
         {\"hypothesis\": \"一句话原因\", \"edits\": [{\"op\": \"scale\", \"target\": \"ffn_norm\", \"layer\": 0, \"factor\": 1.02}]}\n\
         允许的 op：scale / perturb（含 std、seed）/ drop_layers / drop_sublayer / duplicate_layer / swap_layers。\n",
    );
    s
}

/// 用指定 LLM 与分词器对反思提示词执行确定性贪心生成（遇到 `</edit>` 或达到 `max_tokens` 即停）。
pub fn generate_reflection_text(
    model: &Arc<Model>,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_tokens: usize,
    max_context: usize,
) -> Result<String, String> {
    let enc = tokenizer
        .encode(prompt, false)
        .map_err(|e| format!("反思提示词分词失败：{e}"))?;
    let vocab = model.config().vocab_size as u32;
    let ctx = max_context.min(model.config().max_context).max(16);
    let keep = ctx.saturating_sub(max_tokens.min(ctx / 2).max(1)).max(1);
    let ids = enc.get_ids();
    let tail = if ids.len() > keep {
        &ids[ids.len() - keep..]
    } else {
        ids
    };
    let input: Vec<u32> = tail.iter().map(|&t| t % vocab).collect();
    let mut session =
        Session::new(Arc::clone(model), ctx).map_err(|e| format!("创建反思会话失败：{e}"))?;
    session
        .prefill(&input)
        .map_err(|e| format!("反思 prefill 失败：{e}"))?;
    let budget = max_tokens.min(ctx.saturating_sub(input.len()).max(1));
    let mut out_ids = Vec::with_capacity(budget);
    for _ in 0..budget {
        let logits = session
            .last_logits()
            .map_err(|e| format!("读取反思 logits 失败：{e}"))?;
        let next = argmax(logits) as u32;
        out_ids.push(next);
        if out_ids.len() >= 4
            && out_ids.len().is_multiple_of(8)
            && let Ok(text) = tokenizer.decode(&out_ids, false)
            && (text.contains("</edit>") || text.matches("```").count() >= 2)
        {
            return Ok(text);
        }
        if out_ids.len() < budget {
            session
                .decode(next)
                .map_err(|e| format!("反思 decode 失败：{e}"))?;
        }
    }
    tokenizer
        .decode(&out_ids, false)
        .map_err(|e| format!("反思输出解码失败：{e}"))
}

/// 从 LLM 输出文本中容错提取 [`Proposal`]（支持 `<edit>`、` ```json ` 或裸 JSON）。
pub fn parse_proposal(raw: &str) -> Result<Proposal, String> {
    let trimmed = raw.trim();
    let candidate = if let Some(s) = trimmed.find("<edit>") {
        let rest = &trimmed[s + 6..];
        rest.find("</edit>").map_or(rest, |e| &rest[..e]).trim()
    } else if let Some(s) = trimmed.find("```json") {
        let rest = &trimmed[s + 7..];
        rest.find("```").map_or(rest, |e| &rest[..e]).trim()
    } else if let Some(s) = trimmed.find("```") {
        let rest = &trimmed[s + 3..];
        rest.find("```").map_or(rest, |e| &rest[..e]).trim()
    } else if let (Some(s), Some(e)) = (trimmed.find('{'), trimmed.rfind('}'))
        && e >= s
    {
        &trimmed[s..=e]
    } else {
        trimmed
    };
    let proposal: Proposal =
        serde_json::from_str(candidate).map_err(|e| format!("解析提案 JSON 失败：{e}"))?;
    if proposal.edits.is_empty() {
        return Err("提案中 edits 为空".into());
    }
    Ok(proposal)
}

/// 基于 `splitmix64` 的纯无梯度随机变异提案器。
pub struct StochasticMutator {
    state: u64,
    pub scale_step: f32,
    pub allow_structural: bool,
}

impl StochasticMutator {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.max(1),
            scale_step: 0.05,
            allow_structural: true,
        }
    }

    fn next_u64(&mut self) -> u64 {
        splitmix_next(&mut self.state)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

impl Proposer for StochasticMutator {
    fn propose(&mut self, ctx: &ProposalContext<'_>) -> Result<Proposal, String> {
        let layer = (self.next_u64() as usize) % ctx.layer_count.max(1);
        let roll = self.next_u64() % 20;
        if self.allow_structural && roll == 0 && ctx.layer_count >= 2 {
            let part = if self.next_u64().is_multiple_of(2) {
                Sublayer::Mlp
            } else {
                Sublayer::Attention
            };
            return Ok(Proposal {
                hypothesis: format!("尝试直通裁剪第 {layer} 层 {part:?} 子层"),
                edits: vec![Edit::DropSublayer {
                    part,
                    layers: vec![layer],
                }],
            });
        }
        if self.allow_structural && roll == 1 && ctx.layer_count < 64 {
            return Ok(Proposal {
                hypothesis: format!("平滑克隆第 {layer} 层以增加表达容量"),
                edits: vec![Edit::DuplicateLayer {
                    source: layer,
                    insert_at: layer + 1,
                    output_scale: 0.02,
                }],
            });
        }
        if self.allow_structural && roll == 2 && ctx.layer_count >= 2 {
            let other =
                (layer + 1 + (self.next_u64() as usize) % (ctx.layer_count - 1)) % ctx.layer_count;
            return Ok(Proposal {
                hypothesis: format!("尝试交换第 {layer} 层与第 {other} 层顺序"),
                edits: vec![Edit::SwapLayers {
                    first: layer,
                    second: other,
                }],
            });
        }
        if (3..=6).contains(&roll) {
            let ptargets = [
                Target::AttnNorm,
                Target::FfnNorm,
                Target::FinalNorm,
                Target::Mlp,
                Target::Gate,
            ];
            let target = ptargets[(self.next_u64() as usize) % ptargets.len()];
            let (layer_opt, index) = match target {
                Target::FinalNorm => (None, Vec::new()),
                Target::Mlp | Target::Gate if ctx.intermediate_size >= 4 => (
                    Some(layer),
                    vec![(self.next_u64() as usize) % ctx.intermediate_size],
                ),
                _ => (Some(layer), Vec::new()),
            };
            let std = (self.scale_step * 0.25).clamp(1e-5, 0.2);
            let seed = self.next_u64().max(1);
            return Ok(Proposal {
                hypothesis: format!("精细扰动 {target:?} (layer={layer_opt:?}) std={std:.5}"),
                edits: vec![Edit::Perturb {
                    target,
                    layer: layer_opt,
                    index,
                    std,
                    seed,
                }],
            });
        }
        let targets = [
            Target::AttnNorm,
            Target::FfnNorm,
            Target::Mlp,
            Target::Gate,
            Target::KvHead,
            Target::FinalNorm,
        ];
        let target = targets[(self.next_u64() as usize) % targets.len()];
        let delta = (self.next_f32() * 2.0 - 1.0) * self.scale_step;
        let factor = (1.0 + delta).max(0.05);
        let (layer_opt, index) = match target {
            Target::FinalNorm => (None, Vec::new()),
            Target::KvHead => (
                Some(layer),
                vec![(self.next_u64() as usize) % ctx.kv_head_count.max(1)],
            ),
            Target::Mlp | Target::Gate if ctx.intermediate_size >= 4 => {
                let idx = (self.next_u64() as usize) % ctx.intermediate_size;
                (Some(layer), vec![idx])
            }
            _ => (Some(layer), Vec::new()),
        };
        Ok(Proposal {
            hypothesis: format!("微调 {target:?} (layer={layer_opt:?}) 系数 {factor:.4}"),
            edits: vec![Edit::Scale {
                target,
                layer: layer_opt,
                index,
                factor,
            }],
        })
    }
}

/// 混合自我反思提案器：优先调用 LLM 生成猜测，失败时自动回退到受控变异器。
pub struct ReflectProposer<F> {
    generate: F,
    fallback: StochasticMutator,
}

impl<F: FnMut(&str) -> Result<String, String>> ReflectProposer<F> {
    pub fn new(generate: F, fallback_seed: u64) -> Self {
        Self {
            generate,
            fallback: StochasticMutator::new(fallback_seed),
        }
    }

    pub fn fallback_mut(&mut self) -> &mut StochasticMutator {
        &mut self.fallback
    }
}

impl<F: FnMut(&str) -> Result<String, String>> Proposer for ReflectProposer<F> {
    fn propose(&mut self, ctx: &ProposalContext<'_>) -> Result<Proposal, String> {
        let prompt = build_reflection_prompt(ctx);
        match (self.generate)(&prompt).and_then(|out| parse_proposal(&out)) {
            Ok(prop) => Ok(prop),
            Err(err) => {
                let mut fb = self.fallback.propose(ctx)?;
                fb.hypothesis = format!("[反思回退: {err}] {}", fb.hypothesis);
                Ok(fb)
            }
        }
    }
}

/// 自治自我进化引擎。
pub struct EvolutionEngine {
    config: EvolutionConfig,
    ring: CheckpointRing,
    health_probes: Vec<Probe>,
    records: Vec<GenerationRecord>,
    generation: usize,
}

impl EvolutionEngine {
    pub fn start(
        config: EvolutionConfig,
        initial_bytes: &[u8],
        health_probes: Vec<Probe>,
        evaluator: &mut dyn Evaluator,
    ) -> Result<Self, String> {
        let (health, model_opt) = run_health_check(initial_bytes, &health_probes, &config.health);
        let model = model_opt.ok_or_else(|| {
            format!(
                "初始模型未通过健康探针：{}",
                health.failure_reason.unwrap_or_default()
            )
        })?;
        let base_score = evaluator.evaluate(&model, config.health.max_context)?;
        let mut ring = CheckpointRing::open_or_init(
            &config.workdir,
            initial_bytes,
            base_score.score,
            health.layers,
            config.ring_capacity,
        )?;
        let mut records = load_ledger(&config.workdir.join("ledger.jsonl"));
        let generation = records.last().map_or(0, |r| r.generation);
        // 若从已有 workdir 续跑，重新评测磁盘上的 champion 并保证 SHA-256 完整。
        if generation > 0 {
            let _ = ring.ensure_intact()?;
            let (ch_health, ch_model) =
                run_health_check(ring.champion_bytes(), &health_probes, &config.health);
            if let Some(m) = ch_model
                && let Ok(sc) = evaluator.evaluate(&m, config.health.max_context)
            {
                ring.champion_score = sc.score;
                ring.champion_layers = ch_health.layers;
            } else {
                // 续跑时 champion 受损：强制回滚到 anchor。
                ring.champion = ring.anchor.clone();
                ring.champion_sha = ring.anchor_sha.clone();
                ring.champion_score = base_score.score;
                ring.champion_layers = health.layers;
                let _ = write_atomic(&config.workdir.join("champion.bin"), &ring.champion);
            }
        }
        if records.len() > 10_000 {
            let keep = records.split_off(records.len() - 10_000);
            records = keep;
        }
        Ok(Self {
            config,
            ring,
            health_probes,
            records,
            generation,
        })
    }

    pub fn champion_bytes(&self) -> &[u8] {
        self.ring.champion_bytes()
    }

    pub fn champion_sha(&self) -> &str {
        self.ring.champion_sha()
    }

    pub fn champion_score(&self) -> f64 {
        self.ring.champion_score()
    }

    pub fn generation(&self) -> usize {
        self.generation
    }

    pub fn records(&self) -> &[GenerationRecord] {
        &self.records
    }

    /// 推进一个进化世代：提案 → 沙盒编辑 → 健康探针 → 评测 → 晋升或自动回滚。
    pub fn step(
        &mut self,
        proposer: &mut dyn Proposer,
        evaluator: &mut dyn Evaluator,
    ) -> Result<GenerationRecord, String> {
        let started = Instant::now();
        let _ = self.ring.ensure_intact()?;
        self.generation += 1;
        let generation = self.generation;

        let parsed = ModelFile::parse(self.ring.champion_bytes().to_vec())?;
        let proposal = {
            let cfg = parsed.config();
            let win_start = self.records.len().saturating_sub(self.config.memory_window);
            let pctx = ProposalContext {
                generation,
                goal: &self.config.goal,
                layer_count: cfg.layer_count,
                hidden_size: cfg.hidden_size,
                intermediate_size: cfg.intermediate_size,
                head_count: cfg.head_count,
                kv_head_count: cfg.kv_head_count,
                quantized: cfg.quantized,
                champion_score: self.ring.champion_score(),
                recent_records: &self.records[win_start..],
            };
            proposer.propose(&pctx)?
        };

        let mut candidate = Some(parsed);
        let apply_res = catch_unwind(AssertUnwindSafe(|| -> Result<(Vec<u8>, usize), String> {
            let mut candidate = candidate.take().expect("single call");
            for edit in &proposal.edits {
                candidate.apply(edit)?;
            }
            let layers = candidate.config().layer_count;
            Ok((candidate.into_bytes(), layers))
        }));

        let (verdict, score, layers, note) = match apply_res {
            Err(_) => (
                Verdict::RolledBack,
                None,
                self.ring.champion_layers(),
                "应用编辑触发 panic，已保持 champion".into(),
            ),
            Ok(Err(err)) => (
                Verdict::RolledBack,
                None,
                self.ring.champion_layers(),
                format!("编辑被拒绝/回滚：{err}"),
            ),
            Ok(Ok((cand_bytes, cand_layers))) => {
                let (health, model_opt) =
                    run_health_check(&cand_bytes, &self.health_probes, &self.config.health);
                match model_opt {
                    None => (
                        Verdict::RolledBack,
                        None,
                        self.ring.champion_layers(),
                        format!(
                            "宕机探针触发自动复原：{}",
                            health.failure_reason.unwrap_or_default()
                        ),
                    ),
                    Some(model) => {
                        match evaluator.evaluate(&model, self.config.health.max_context) {
                            Err(err) => (
                                Verdict::RolledBack,
                                None,
                                self.ring.champion_layers(),
                                format!("评测异常自动复原：{err}"),
                            ),
                            Ok(eval) => {
                                let prev = self.ring.champion_score();
                                let better = eval.score > prev + self.config.min_gain;
                                let smaller_tie = self.config.prefer_smaller_on_tie
                                    && cand_layers < self.ring.champion_layers()
                                    && eval.score >= prev - self.config.tie_tolerance;
                                if better || smaller_tie {
                                    self.ring.promote(
                                        generation,
                                        cand_bytes,
                                        eval.score,
                                        cand_layers,
                                    )?;
                                    (
                                        Verdict::Promoted,
                                        Some(eval.score),
                                        cand_layers,
                                        format!("晋升（{}）", eval.details),
                                    )
                                } else {
                                    (
                                        Verdict::Rejected,
                                        Some(eval.score),
                                        cand_layers,
                                        format!("淘汰（{} < {:.5}）", eval.details, prev),
                                    )
                                }
                            }
                        }
                    }
                }
            }
        };

        if verdict == Verdict::RolledBack {
            self.ring.record_rollback(generation);
        }
        let record = GenerationRecord {
            generation,
            hypothesis: proposal.hypothesis,
            edits: proposal.edits,
            verdict,
            score,
            champion_score: self.ring.champion_score(),
            layers,
            note,
            elapsed_ms: started.elapsed().as_millis(),
        };
        append_ledger(&self.config.workdir.join("ledger.jsonl"), &record)?;
        self.records.push(record.clone());
        Ok(record)
    }

    pub fn run(
        &mut self,
        generations: usize,
        proposer: &mut dyn Proposer,
        evaluator: &mut dyn Evaluator,
        stop: &AtomicBool,
    ) -> Result<Vec<GenerationRecord>, String> {
        let mut out = Vec::with_capacity(generations);
        for _ in 0..generations {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            out.push(self.step(proposer, evaluator)?);
        }
        Ok(out)
    }
}

fn append_ledger(path: &Path, record: &GenerationRecord) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("打开账本失败：{e}"))?;
    let line = serde_json::to_string(record).map_err(|e| e.to_string())?;
    writeln!(file, "{line}").map_err(|e| format!("写入账本失败：{e}"))
}

fn load_ledger(path: &Path) -> Vec<GenerationRecord> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| serde_json::from_str::<GenerationRecord>(line.trim()).ok())
        .collect()
}

/// `ledger.jsonl` 汇总统计（供 CLI 与 `/train` 工作台展示）。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LedgerSummary {
    pub generations: usize,
    pub promoted: usize,
    pub rejected: usize,
    pub rolled_back: usize,
    pub champion_score: Option<f64>,
    pub layers: Option<usize>,
    pub recent: Vec<GenerationRecord>,
}

/// 读取 `ledger.jsonl` 并返回总体统计与最近 `tail` 条记录。
pub fn summarize_ledger(path: &Path, tail: usize) -> Option<LedgerSummary> {
    let records = load_ledger(path);
    if records.is_empty() {
        return None;
    }
    let mut promoted = 0usize;
    let mut rejected = 0usize;
    let mut rolled_back = 0usize;
    for r in &records {
        match r.verdict {
            Verdict::Promoted => promoted += 1,
            Verdict::Rejected => rejected += 1,
            Verdict::RolledBack => rolled_back += 1,
        }
    }
    let last = records.last();
    let keep_from = records.len().saturating_sub(tail);
    Some(LedgerSummary {
        generations: last.map_or(records.len(), |r| r.generation),
        promoted,
        rejected,
        rolled_back,
        champion_score: last.map(|r| r.champion_score),
        layers: last.map(|r| r.layers),
        recent: records[keep_from..].to_vec(),
    })
}

#[derive(Deserialize)]
struct RawProbe {
    #[serde(default)]
    prompt: Option<Vec<u32>>,
    #[serde(default)]
    target: Option<Vec<u32>>,
    #[serde(default)]
    prompt_text: Option<String>,
    #[serde(default)]
    target_text: Option<String>,
    #[serde(default = "default_weight")]
    weight: f64,
}

pub fn load_probes(path: &Path) -> Result<Vec<Probe>, String> {
    load_probes_with_tokenizer(path, None)
}

/// 读取探针 JSONL：支持 token ID（`prompt`/`target`）或文本（`prompt_text`/`target_text`，需提供分词器）。
pub fn load_probes_with_tokenizer(
    path: &Path,
    tokenizer: Option<&Tokenizer>,
) -> Result<Vec<Probe>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("读取探针文件 {} 失败：{e}", path.display()))?;
    let mut probes = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw: RawProbe = serde_json::from_str(trimmed)
            .map_err(|e| format!("{} 第 {} 行无效：{e}", path.display(), idx + 1))?;
        let prompt = match (raw.prompt, raw.prompt_text) {
            (Some(ids), _) => ids,
            (None, Some(txt)) => {
                let tok = tokenizer.ok_or_else(|| {
                    format!(
                        "{} 第 {} 行使用了 prompt_text，但模型未包含分词器（请用 --tokenizer 指定）",
                        path.display(),
                        idx + 1
                    )
                })?;
                tok.encode(txt.as_str(), false)
                    .map_err(|e| format!("第 {} 行 prompt_text 分词失败：{e}", idx + 1))?
                    .get_ids()
                    .to_vec()
            }
            (None, None) => {
                return Err(format!(
                    "{} 第 {} 行缺少 prompt 或 prompt_text",
                    path.display(),
                    idx + 1
                ));
            }
        };
        let target = match (raw.target, raw.target_text) {
            (Some(ids), _) => ids,
            (None, Some(txt)) => {
                let tok = tokenizer.ok_or_else(|| {
                    format!(
                        "{} 第 {} 行使用了 target_text，但模型未包含分词器（请用 --tokenizer 指定）",
                        path.display(),
                        idx + 1
                    )
                })?;
                tok.encode(txt.as_str(), false)
                    .map_err(|e| format!("第 {} 行 target_text 分词失败：{e}", idx + 1))?
                    .get_ids()
                    .to_vec()
            }
            (None, None) => Vec::new(),
        };
        probes.push(Probe {
            prompt,
            target,
            weight: raw.weight,
        });
    }
    if probes.is_empty() {
        return Err("探针文件为空".into());
    }
    Ok(probes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_bytes() -> Vec<u8> {
        use nncoss_llm::RopeMode;
        use nncoss_llm::synthetic::SyntheticSpec;
        SyntheticSpec {
            vocab: 64,
            hidden: 16,
            intermediate: 32,
            layers: 2,
            heads: 2,
            kv_heads: 2,
            head_dim: 8,
            max_context: 64,
            tied: false,
            qkv_bias: false,
            qk_norm: true,
            rope_mode: RopeMode::HalfSplit,
            rope_theta: 10_000.0,
            seed: 123,
        }
        .bytes()
    }

    struct FixedProposer(VecDeque<Proposal>);
    impl Proposer for FixedProposer {
        fn propose(&mut self, _ctx: &ProposalContext<'_>) -> Result<Proposal, String> {
            self.0.pop_front().ok_or_else(|| "无更多提案".into())
        }
    }

    #[test]
    fn duplicate_and_swap_layers_keep_model_valid() {
        let bytes = tiny_bytes();
        let mut mf = ModelFile::parse(bytes).unwrap();
        assert_eq!(mf.config().layer_count, 2);
        mf.apply(&Edit::DuplicateLayer {
            source: 0,
            insert_at: 1,
            output_scale: 0.0,
        })
        .unwrap();
        assert_eq!(mf.config().layer_count, 3);
        mf.apply(&Edit::SwapLayers {
            first: 0,
            second: 2,
        })
        .unwrap();
        assert_eq!(mf.config().layer_count, 3);
        let model = Model::from_bytes(mf.bytes()).unwrap();
        assert_eq!(model.config().layer_count, 3);
    }

    #[test]
    fn parse_proposal_and_ngram_repeat_work() {
        let p = parse_proposal("思考...\n<edit>{\"hypothesis\":\"测试\",\"edits\":[{\"op\":\"swap_layers\",\"first\":0,\"second\":1}]}</edit>").unwrap();
        assert_eq!(p.hypothesis, "测试");
        assert_eq!(p.edits.len(), 1);
        assert!(ngram_repeat_ratio(&[1, 1, 1, 1, 1, 1, 1], 3) > 0.7);
        assert_eq!(ngram_repeat_ratio(&[1, 2, 3, 4, 5, 6], 3), 0.0);
    }

    #[test]
    fn watchdog_recovers_from_lethal_edit_and_resumes_from_disk() {
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-evolve-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bytes = tiny_bytes();
        let probes = vec![Probe {
            prompt: vec![1, 2, 3],
            target: vec![4, 5],
            weight: 1.0,
        }];
        let mut cfg = EvolutionConfig {
            workdir: dir.clone(),
            ..EvolutionConfig::default()
        };
        cfg.health.loop_check_steps = 0;
        let mut eval = ProbeEvaluator::new(probes.clone());
        let mut engine =
            EvolutionEngine::start(cfg.clone(), &bytes, probes.clone(), &mut eval).unwrap();
        let orig_sha = engine.champion_sha().to_string();

        // 第 1 代：致死 NaN 缩放（应被拦截回滚）；第 2 代：超大缩放导致 logits 溢出（应被回滚）；第 3 代：全零 final_norm 塌缩（应被回滚）。
        let mut proposer = FixedProposer(VecDeque::from([
            Proposal {
                hypothesis: "致死 NaN".into(),
                edits: vec![Edit::Scale {
                    target: Target::FinalNorm,
                    layer: None,
                    index: vec![],
                    factor: f32::NAN,
                }],
            },
            Proposal {
                hypothesis: "溢出".into(),
                edits: vec![Edit::Scale {
                    target: Target::FinalNorm,
                    layer: None,
                    index: vec![],
                    factor: 1e38,
                }],
            },
            Proposal {
                hypothesis: "全零塌缩".into(),
                edits: vec![Edit::Scale {
                    target: Target::FinalNorm,
                    layer: None,
                    index: vec![],
                    factor: 0.0,
                }],
            },
        ]));
        let stop = AtomicBool::new(false);
        let recs = engine.run(3, &mut proposer, &mut eval, &stop).unwrap();
        assert_eq!(recs.len(), 3);
        assert!(recs.iter().all(|r| r.verdict == Verdict::RolledBack));
        assert_eq!(engine.champion_sha(), orig_sha);

        // 模拟断点续跑
        let resumed = EvolutionEngine::start(cfg, &bytes, probes, &mut eval).unwrap();
        assert_eq!(resumed.generation(), 3);
        assert_eq!(resumed.champion_sha(), orig_sha);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn perturb_edit_is_deterministic_and_modifies_weights() {
        let bytes = tiny_bytes();
        let mut a = ModelFile::parse(bytes.clone()).unwrap();
        let mut b = ModelFile::parse(bytes.clone()).unwrap();
        let edit = Edit::Perturb {
            target: Target::FinalNorm,
            layer: None,
            index: vec![],
            std: 0.01,
            seed: 99,
        };
        let ca = a.apply(&edit).unwrap();
        let cb = b.apply(&edit).unwrap();
        assert_eq!(ca, 16);
        assert_eq!(ca, cb);
        assert_eq!(a.bytes(), b.bytes());
        assert_ne!(a.bytes(), bytes.as_slice());
        assert!(Model::from_bytes(a.bytes()).is_ok());
    }

    #[test]
    fn reflect_proposer_parses_valid_and_falls_back() {
        let mut calls = 0usize;
        let mut proposer = ReflectProposer::new(
            move |_prompt| {
                calls += 1;
                if calls == 1 {
                    Ok("<edit>{\"hypothesis\":\"微调 norm\",\"edits\":[{\"op\":\"perturb\",\"target\":\"final_norm\",\"std\":0.005,\"seed\":7}]}</edit>".into())
                } else {
                    Ok("这不是合法 JSON".into())
                }
            },
            42,
        );
        let ctx = ProposalContext {
            generation: 1,
            goal: "测试",
            layer_count: 2,
            hidden_size: 16,
            intermediate_size: 32,
            head_count: 2,
            kv_head_count: 2,
            quantized: false,
            champion_score: -1.0,
            recent_records: &[],
        };
        let p1 = proposer.propose(&ctx).unwrap();
        assert_eq!(p1.hypothesis, "微调 norm");
        assert!(matches!(p1.edits[0], Edit::Perturb { .. }));
        let p2 = proposer.propose(&ctx).unwrap();
        assert!(p2.hypothesis.contains("反思回退"));
        assert!(!p2.edits.is_empty());
    }

    #[test]
    fn evolve_promotes_fitter_candidate_and_summarizes_ledger() {
        struct CountingEval(f64);
        impl Evaluator for CountingEval {
            fn evaluate(
                &mut self,
                _model: &Arc<Model>,
                _max_context: usize,
            ) -> Result<EvalScore, String> {
                self.0 += 0.25;
                Ok(EvalScore {
                    score: self.0,
                    mean_ce: 1.0,
                    exact_rate: 0.5,
                    details: format!("score={:.2}", self.0),
                })
            }
        }
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-evolve-promote-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bytes = tiny_bytes();
        let probes = vec![Probe {
            prompt: vec![1, 2],
            target: vec![3],
            weight: 1.0,
        }];
        let mut cfg = EvolutionConfig {
            workdir: dir.clone(),
            ..EvolutionConfig::default()
        };
        cfg.health.loop_check_steps = 0;
        let mut eval = CountingEval(0.0);
        let mut engine = EvolutionEngine::start(cfg, &bytes, probes, &mut eval).unwrap();
        let orig_sha = engine.champion_sha().to_string();
        let mut proposer = FixedProposer(VecDeque::from([Proposal {
            hypothesis: "温和缩放".into(),
            edits: vec![Edit::Scale {
                target: Target::FinalNorm,
                layer: None,
                index: vec![],
                factor: 1.05,
            }],
        }]));
        let rec = engine.step(&mut proposer, &mut eval).unwrap();
        assert_eq!(rec.verdict, Verdict::Promoted);
        assert_ne!(engine.champion_sha(), orig_sha);
        let summary = summarize_ledger(&dir.join("ledger.jsonl"), 5).unwrap();
        assert_eq!(summary.generations, 1);
        assert_eq!(summary.promoted, 1);
        assert_eq!(summary.rolled_back, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn text_probe_requires_tokenizer() {
        let path = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-text-probe-{}.jsonl", std::process::id()));
        fs::write(
            &path,
            "{\"prompt_text\":\"你好\",\"target_text\":\"世界\"}\n",
        )
        .unwrap();
        let err = load_probes(&path).unwrap_err();
        assert!(err.contains("分词器"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn health_check_enforces_max_cross_entropy_and_empty_probe_eval_errors() {
        let bytes = tiny_bytes();
        let probes = vec![Probe {
            prompt: vec![1, 2],
            target: vec![3],
            weight: 1.0,
        }];
        let cfg = HealthConfig {
            loop_check_steps: 0,
            max_cross_entropy: 0.001,
            ..Default::default()
        };
        let (rep, m) = run_health_check(&bytes, &probes, &cfg);
        assert!(!rep.healthy && m.is_none());
        assert!(
            rep.failure_reason
                .as_deref()
                .unwrap_or("")
                .contains("交叉熵超限")
        );

        let model = Arc::new(Model::from_bytes(&bytes).unwrap());
        let mut eval = ProbeEvaluator::new(vec![Probe {
            prompt: vec![1; 32],
            target: vec![2],
            weight: 1.0,
        }]);
        assert!(eval.evaluate(&model, 8).is_err());
    }

    #[test]
    fn checkpoint_ring_scans_existing_snapshots_and_recovers_corrupt_champion() {
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-ring-restart-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let init = b"anchor-model-v0";
        let mut ring = CheckpointRing::open_or_init(&dir, init, -2.0, 2, 2).unwrap();
        ring.promote(1, b"gen-1".to_vec(), -1.5, 2).unwrap();
        ring.promote(2, b"gen-2".to_vec(), -1.2, 2).unwrap();
        ring.promote(3, b"gen-3".to_vec(), -1.0, 2).unwrap();
        assert!(!dir.join("ring/gen_000001.bin").exists());
        assert!(dir.join("ring/gen_000002.bin").exists());
        assert!(dir.join("ring/gen_000003.bin").exists());

        // 模拟磁盘 champion.bin 损坏，重启应回退到已校验的 anchor.bin 并恢复 ring 列表。
        fs::write(dir.join("champion.bin"), b"corrupted").unwrap();
        let mut reopened = CheckpointRing::open_or_init(&dir, init, -2.0, 2, 2).unwrap();
        assert_eq!(reopened.champion_bytes(), init);
        assert!(reopened.kernel_state().rollbacks >= 1);
        reopened.promote(4, b"gen-4".to_vec(), -0.9, 2).unwrap();
        assert!(!dir.join("ring/gen_000002.bin").exists());
        assert!(dir.join("ring/gen_000004.bin").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}

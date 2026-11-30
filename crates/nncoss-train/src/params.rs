//! 训练用的参数：模型的全部权重（f32，行主序，与 `.nncossllm` 的张量一一对应）与 LoRA 适配器。

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use nncoss_llm::export::{F32Layer, WritePrecision, write_model};
use nncoss_llm::{Config, Model, RopeMode};

/// 一个解码层的权重。
#[derive(Clone, Debug, PartialEq)]
pub struct LayerParams {
    pub attn_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub o: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// 模型的全部权重。共享嵌入时 `lm_head` 为 None（输出层用 `embedding`）。
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub config: Config,
    pub embedding: Vec<f32>,
    pub layers: Vec<LayerParams>,
    pub final_norm: Vec<f32>,
    pub lm_head: Option<Vec<f32>>,
}

/// 一个张量在参数中的种类（决定是否做权重衰减）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// 矩阵（投影、嵌入、LM Head、LoRA）：做权重衰减。
    Matrix,
    /// 归一化的权重与偏置：不做权重衰减。
    Vector,
}

impl Params {
    /// 从已加载的模型取出全部权重（INT8、Q4 与 bf16 都还原成 f32）。
    pub fn from_model(model: &Model) -> Self {
        let mut config = model.config().clone();
        let embedding = model.embedding().to_f32();
        let lm_head = (!config.tied_embeddings).then(|| model.lm_head().to_f32());
        let layers = (0..config.layer_count)
            .map(|index| {
                let layer = model.layer(index);
                LayerParams {
                    attn_norm: layer.attn_norm.to_vec(),
                    q: layer.q.to_f32(),
                    k: layer.k.to_f32(),
                    v: layer.v.to_f32(),
                    q_bias: layer.q_bias.map(<[f32]>::to_vec),
                    k_bias: layer.k_bias.map(<[f32]>::to_vec),
                    v_bias: layer.v_bias.map(<[f32]>::to_vec),
                    q_norm: layer.q_norm.map(<[f32]>::to_vec),
                    k_norm: layer.k_norm.map(<[f32]>::to_vec),
                    o: layer.o.to_f32(),
                    ffn_norm: layer.ffn_norm.to_vec(),
                    gate: layer.gate.to_f32(),
                    up: layer.up.to_f32(),
                    down: layer.down.to_f32(),
                }
            })
            .collect();
        // 训练后写出的是 f32 模型。
        config.quantized = false;
        config.int8 = false;
        config.int8_block = 0;
        config.int8_embeddings = false;
        config.bf16_embeddings = false;
        Self {
            config,
            embedding,
            layers,
            final_norm: model.final_norm().to_vec(),
            lm_head,
        }
    }

    /// 随机初始化的新模型（从头训练）：矩阵按正态分布（标准差 0.02，输出投影再按层数缩小），
    /// 归一化的权重为 1，偏置为 0。
    pub fn init(config: Config, seed: u64) -> Self {
        let mut random = Random::new(seed);
        let (hidden, inner, vocab) = (
            config.hidden_size,
            config.intermediate_size,
            config.vocab_size,
        );
        let (q_dim, kv_dim, head_dim) = (config.q_dim(), config.kv_dim(), config.head_dim);
        let std = 0.02;
        let output_std = std / (2.0 * config.layer_count as f32).sqrt();
        let mut matrix = |length: usize, std: f32| -> Vec<f32> {
            (0..length).map(|_| random.normal() * std).collect()
        };
        let embedding = matrix(vocab * hidden, std);
        let layers = (0..config.layer_count)
            .map(|_| LayerParams {
                attn_norm: vec![1.0; hidden],
                q: matrix(q_dim * hidden, std),
                k: matrix(kv_dim * hidden, std),
                v: matrix(kv_dim * hidden, std),
                q_bias: config.qkv_bias.then(|| vec![0.0; q_dim]),
                k_bias: config.qkv_bias.then(|| vec![0.0; kv_dim]),
                v_bias: config.qkv_bias.then(|| vec![0.0; kv_dim]),
                q_norm: config.qk_norm.then(|| vec![1.0; head_dim]),
                k_norm: config.qk_norm.then(|| vec![1.0; head_dim]),
                o: matrix(hidden * q_dim, output_std),
                ffn_norm: vec![1.0; hidden],
                gate: matrix(inner * hidden, std),
                up: matrix(inner * hidden, std),
                down: matrix(hidden * inner, output_std),
            })
            .collect();
        let lm_head = (!config.tied_embeddings).then(|| matrix(vocab * hidden, std));
        Self {
            config,
            embedding,
            layers,
            final_norm: vec![1.0; hidden],
            lm_head,
        }
    }

    /// 形状相同、全为零（梯度用）。
    pub fn zeros_like(&self) -> Self {
        let mut zeros = self.clone();
        for tensor in zeros.tensors_mut() {
            tensor.fill(0.0);
        }
        zeros
    }

    /// 全部张量，按固定的顺序（与 [`Self::tensors_mut`]、[`Self::kinds`] 对应）。
    pub fn tensors(&self) -> Vec<&[f32]> {
        let mut tensors: Vec<&[f32]> = vec![&self.embedding];
        for layer in &self.layers {
            tensors.extend([&layer.attn_norm[..], &layer.q, &layer.k, &layer.v]);
            for optional in [
                &layer.q_bias,
                &layer.k_bias,
                &layer.v_bias,
                &layer.q_norm,
                &layer.k_norm,
            ] {
                tensors.extend(optional.as_deref());
            }
            tensors.extend([
                &layer.o[..],
                &layer.ffn_norm,
                &layer.gate,
                &layer.up,
                &layer.down,
            ]);
        }
        tensors.push(&self.final_norm);
        tensors.extend(self.lm_head.as_deref());
        tensors
    }

    pub fn tensors_mut(&mut self) -> Vec<&mut [f32]> {
        let mut tensors: Vec<&mut [f32]> = vec![&mut self.embedding];
        for layer in &mut self.layers {
            tensors.extend([
                &mut layer.attn_norm[..],
                &mut layer.q,
                &mut layer.k,
                &mut layer.v,
            ]);
            for optional in [
                &mut layer.q_bias,
                &mut layer.k_bias,
                &mut layer.v_bias,
                &mut layer.q_norm,
                &mut layer.k_norm,
            ] {
                tensors.extend(optional.as_deref_mut());
            }
            tensors.extend([
                &mut layer.o[..],
                &mut layer.ffn_norm,
                &mut layer.gate,
                &mut layer.up,
                &mut layer.down,
            ]);
        }
        tensors.push(&mut self.final_norm);
        tensors.extend(self.lm_head.as_deref_mut());
        tensors
    }

    /// 各个张量的种类，与 [`Self::tensors`] 一一对应。
    pub fn kinds(&self) -> Vec<Kind> {
        let mut kinds = vec![Kind::Matrix];
        for layer in &self.layers {
            kinds.extend([Kind::Vector, Kind::Matrix, Kind::Matrix, Kind::Matrix]);
            for optional in [
                &layer.q_bias,
                &layer.k_bias,
                &layer.v_bias,
                &layer.q_norm,
                &layer.k_norm,
            ] {
                if optional.is_some() {
                    kinds.push(Kind::Vector);
                }
            }
            kinds.extend([
                Kind::Matrix,
                Kind::Vector,
                Kind::Matrix,
                Kind::Matrix,
                Kind::Matrix,
            ]);
        }
        kinds.push(Kind::Vector);
        if self.lm_head.is_some() {
            kinds.push(Kind::Matrix);
        }
        kinds
    }

    /// 参数个数。
    pub fn count(&self) -> usize {
        self.tensors().iter().map(|tensor| tensor.len()).sum()
    }

    /// 输出层的权重（共享时为嵌入）。
    pub fn head(&self) -> &[f32] {
        self.lm_head.as_deref().unwrap_or(&self.embedding)
    }

    /// 写出 `.nncossllm`：f32，或全部矩阵为 INT8（Q8_0）。
    pub fn write(&self, precision: WritePrecision, out: &mut dyn Write) -> std::io::Result<()> {
        let layers: Vec<F32Layer<'_>> = self
            .layers
            .iter()
            .map(|layer| F32Layer {
                attn_norm: &layer.attn_norm,
                q: &layer.q,
                k: &layer.k,
                v: &layer.v,
                q_bias: layer.q_bias.as_deref(),
                k_bias: layer.k_bias.as_deref(),
                v_bias: layer.v_bias.as_deref(),
                q_norm: layer.q_norm.as_deref(),
                k_norm: layer.k_norm.as_deref(),
                o: &layer.o,
                ffn_norm: &layer.ffn_norm,
                gate: &layer.gate,
                up: &layer.up,
                down: &layer.down,
            })
            .collect();
        write_model(
            &self.config,
            &self.embedding,
            &layers,
            &self.final_norm,
            self.lm_head.as_deref(),
            precision,
            out,
        )
    }

    /// 写到文件（先写临时文件再改名，写到一半失败时不留下坏文件）。
    pub fn save(&self, path: &Path, precision: WritePrecision) -> Result<(), String> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("无法创建 {}：{error}", parent.display()))?;
        }
        let temporary = path.with_extension("nncossllm.partial");
        let result = File::create(&temporary)
            .map_err(|error| error.to_string())
            .and_then(|file| {
                let mut writer = BufWriter::with_capacity(1 << 20, file);
                self.write(precision, &mut writer)
                    .and_then(|()| writer.flush())
                    .map_err(|error| error.to_string())
            })
            .and_then(|()| std::fs::rename(&temporary, path).map_err(|error| error.to_string()));
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        result.map_err(|error| format!("无法写入 {}：{error}", path.display()))
    }
}

/// 从头训练时的模型大小。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
}

impl Shape {
    /// 预设：tiny（约 4M 个非嵌入参数）、small（约 25M）、base（约 110M）。
    pub fn preset(name: &str) -> Option<Self> {
        Some(match name {
            "tiny" => Self {
                hidden: 256,
                layers: 4,
                heads: 4,
                kv_heads: 2,
                head_dim: 64,
                intermediate: 768,
            },
            "small" => Self {
                hidden: 512,
                layers: 8,
                heads: 8,
                kv_heads: 4,
                head_dim: 64,
                intermediate: 1536,
            },
            "base" => Self {
                hidden: 768,
                layers: 16,
                heads: 12,
                kv_heads: 4,
                head_dim: 64,
                intermediate: 2560,
            },
            _ => return None,
        })
    }

    /// Qwen3 结构（Q/K 归一化、共享嵌入、无偏置）的 config。
    pub fn config(&self, vocab: usize, max_context: usize) -> Config {
        Config {
            vocab_size: vocab,
            hidden_size: self.hidden,
            intermediate_size: self.intermediate,
            layer_count: self.layers,
            head_count: self.heads,
            kv_head_count: self.kv_heads,
            head_dim: self.head_dim,
            max_context,
            norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_mode: RopeMode::HalfSplit,
            tied_embeddings: true,
            qkv_bias: false,
            qk_norm: true,
            quantized: false,
            int8: false,
            int8_block: 0,
            int8_embeddings: false,
            bf16_embeddings: false,
        }
    }
}

/// LoRA 可以加在哪些投影上。
pub const TARGETS: [&str; 7] = ["q", "k", "v", "o", "gate", "up", "down"];

/// 一个投影上的低秩适配器：W' = W + scale · B·A，A 为 rank×in，B 为 out×rank。
#[derive(Clone, Debug, PartialEq)]
pub struct Adapter {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// 各层的适配器，按 [`TARGETS`] 的顺序，不加的为 None。
#[derive(Clone, Debug, PartialEq)]
pub struct Lora {
    pub rank: usize,
    /// alpha / rank。
    pub scale: f32,
    pub layers: Vec<[Option<Adapter>; 7]>,
}

/// 投影的 (输出维度, 输入维度)，按 [`TARGETS`] 的顺序。
pub fn projection_shapes(config: &Config) -> [(usize, usize); 7] {
    let (hidden, inner) = (config.hidden_size, config.intermediate_size);
    let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
    [
        (q_dim, hidden),
        (kv_dim, hidden),
        (kv_dim, hidden),
        (hidden, q_dim),
        (inner, hidden),
        (inner, hidden),
        (hidden, inner),
    ]
}

impl Lora {
    /// 新的适配器：A 随机（均匀分布，范围 ±1/√in），B 为零，所以一开始不改变模型。
    pub fn new(config: &Config, rank: usize, alpha: f32, targets: &[bool; 7], seed: u64) -> Self {
        let mut random = Random::new(seed);
        let shapes = projection_shapes(config);
        let layers = (0..config.layer_count)
            .map(|_| {
                std::array::from_fn(|index| {
                    targets[index].then(|| {
                        let (rows, columns) = shapes[index];
                        let bound = 1.0 / (columns as f32).sqrt();
                        Adapter {
                            a: (0..rank * columns)
                                .map(|_| (random.uniform() * 2.0 - 1.0) * bound)
                                .collect(),
                            b: vec![0.0; rows * rank],
                        }
                    })
                })
            })
            .collect();
        Self {
            rank,
            scale: alpha / rank as f32,
            layers,
        }
    }

    pub fn zeros_like(&self) -> Self {
        let mut zeros = self.clone();
        for tensor in zeros.tensors_mut() {
            tensor.fill(0.0);
        }
        zeros
    }

    pub fn tensors(&self) -> Vec<&[f32]> {
        self.layers
            .iter()
            .flatten()
            .flatten()
            .flat_map(|adapter| [&adapter.a[..], &adapter.b])
            .collect()
    }

    pub fn tensors_mut(&mut self) -> Vec<&mut [f32]> {
        self.layers
            .iter_mut()
            .flatten()
            .flatten()
            .flat_map(|adapter| [&mut adapter.a[..], &mut adapter.b])
            .collect()
    }

    pub fn count(&self) -> usize {
        self.tensors().iter().map(|tensor| tensor.len()).sum()
    }

    /// 并入模型的权重：W += scale · B·A。
    pub fn merge_into(&self, params: &mut Params) {
        let shapes = projection_shapes(&params.config);
        for (layer, adapters) in params.layers.iter_mut().zip(&self.layers) {
            let weights: [&mut Vec<f32>; 7] = [
                &mut layer.q,
                &mut layer.k,
                &mut layer.v,
                &mut layer.o,
                &mut layer.gate,
                &mut layer.up,
                &mut layer.down,
            ];
            for ((weight, adapter), (rows, columns)) in
                weights.into_iter().zip(adapters).zip(shapes)
            {
                let Some(adapter) = adapter else {
                    continue;
                };
                let mut delta = vec![0.0; rows * columns];
                crate::gemm::gemm(
                    rows,
                    columns,
                    self.rank,
                    crate::gemm::Matrix::rows(&adapter.b, self.rank),
                    crate::gemm::Matrix::rows(&adapter.a, columns),
                    &mut delta,
                    columns,
                    false,
                );
                for (value, change) in weight.iter_mut().zip(delta) {
                    *value += self.scale * change;
                }
            }
        }
    }
}

/// 可复现的伪随机数（xorshift64*）。
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// [0, 1) 内均匀分布。
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// 标准正态分布（Box–Muller）。
    pub fn normal(&mut self) -> f32 {
        let u = (self.uniform() + 1e-7).min(1.0);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }

    /// [0, n) 内的整数。
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// 原地打乱。
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for index in (1..items.len()).rev() {
            items.swap(index, self.below(index + 1));
        }
    }
}

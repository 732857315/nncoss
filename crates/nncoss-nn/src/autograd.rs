//! 通用反向自动微分引擎（Autograd，零外部依赖，CPU / WASM / GPU 矩阵乘同构）。
//!
//! 采用动态计算图（[`Tape`]）与轻量句柄（[`Var`]）：
//! - 基础算子：`add`、`sub`、`mul`、`scale`、`add_bias`、`sum`、`mean`、`matmul`（`A·Bᵀ`）
//! - 激活函数：`relu`、`sigmoid`、`tanh`、`silu`、`gelu`
//! - 归一化：`rmsnorm`、`layernorm`
//! - 损失函数：`mse_loss`、`softmax_cross_entropy`、`dpo_loss`
//! - 优化器：[`Sgd`] 与 [`AdamW`]
//!
//! 矩阵乘直接复用 [`crate::gemm`]（配合 [`crate::gemm::with_device`] 可自动卸载到 Vulkan GPU）；
//! 所有非线性函数复用 [`crate::math`] 与平台无关的实现，保证原生与 WASM 数值一致。

use crate::gemm;
use crate::math;

/// 计算图中的节点编号。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Var(usize);

impl Var {
    #[inline]
    pub fn id(self) -> usize {
        self.0
    }
}

enum Op {
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Scale(usize, f32),
    AddBias {
        x: usize,
        bias: usize,
        rows: usize,
        cols: usize,
    },
    /// `Y [m][n] = A [m][k] · B [n][k]ᵀ`（与 [`gemm::forward`] 一致）。
    MatMul {
        a: usize,
        b: usize,
        m: usize,
        k: usize,
        n: usize,
    },
    Relu(usize),
    Sigmoid(usize),
    Tanh(usize),
    Silu(usize),
    Gelu(usize),
    Sum(usize),
    Mean(usize),
    RmsNorm {
        x: usize,
        w: Option<usize>,
        rows: usize,
        cols: usize,
        inv_rms: Vec<f32>,
    },
    LayerNorm {
        x: usize,
        w: Option<usize>,
        b: Option<usize>,
        rows: usize,
        cols: usize,
        mean: Vec<f32>,
        inv_std: Vec<f32>,
    },
    Mse {
        pred: usize,
        target: usize,
    },
    SoftmaxCrossEntropy {
        logits: usize,
        targets: Vec<usize>,
        probs: Vec<f32>,
        cols: usize,
    },
}

struct Node {
    data: Vec<f32>,
    shape: Vec<usize>,
    requires_grad: bool,
    op: Op,
}

/// 反向传播后的梯度表。
#[derive(Clone, Debug)]
pub struct Grads {
    values: Vec<Option<Vec<f32>>>,
}

impl Grads {
    /// 读取 `var` 的梯度；若未参与反向或 `requires_grad = false` 返回 `None`。
    pub fn get(&self, var: Var) -> Option<&[f32]> {
        self.values.get(var.0).and_then(|g| g.as_deref())
    }

    /// 读取 `var` 的梯度；若为空则 panic。
    pub fn require(&self, var: Var) -> &[f32] {
        self.get(var).expect("节点没有梯度")
    }
}

/// 动态反向自动微分磁带。
#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    fn push(&mut self, data: Vec<f32>, shape: Vec<usize>, requires_grad: bool, op: Op) -> Var {
        let expected: usize = shape.iter().product();
        debug_assert_eq!(data.len(), expected, "Autograd 张量长度与形状不符");
        let id = self.nodes.len();
        self.nodes.push(Node {
            data,
            shape,
            requires_grad,
            op,
        });
        Var(id)
    }

    /// 创建不需要梯度的常量叶子节点。
    pub fn constant(&mut self, data: Vec<f32>, shape: Vec<usize>) -> Var {
        self.push(data, shape, false, Op::Leaf)
    }

    /// 创建需要梯度的参数叶子节点。
    pub fn param(&mut self, data: Vec<f32>, shape: Vec<usize>) -> Var {
        self.push(data, shape, true, Op::Leaf)
    }

    pub fn data(&self, var: Var) -> &[f32] {
        &self.nodes[var.0].data
    }

    pub fn item(&self, var: Var) -> f32 {
        assert_eq!(self.nodes[var.0].data.len(), 1, "item 仅支持标量节点");
        self.nodes[var.0].data[0]
    }

    pub fn shape(&self, var: Var) -> &[usize] {
        &self.nodes[var.0].shape
    }

    fn check_same_shape(&self, a: Var, b: Var, op: &str) {
        assert_eq!(
            self.nodes[a.0].shape, self.nodes[b.0].shape,
            "{op} 形状不匹配：{:?} vs {:?}",
            self.nodes[a.0].shape, self.nodes[b.0].shape
        );
    }

    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.check_same_shape(a, b, "add");
        let out: Vec<f32> = self.nodes[a.0]
            .data
            .iter()
            .zip(&self.nodes[b.0].data)
            .map(|(x, y)| x + y)
            .collect();
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        let shape = self.nodes[a.0].shape.clone();
        self.push(out, shape, req, Op::Add(a.0, b.0))
    }

    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.check_same_shape(a, b, "sub");
        let out: Vec<f32> = self.nodes[a.0]
            .data
            .iter()
            .zip(&self.nodes[b.0].data)
            .map(|(x, y)| x - y)
            .collect();
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        let shape = self.nodes[a.0].shape.clone();
        self.push(out, shape, req, Op::Sub(a.0, b.0))
    }

    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        self.check_same_shape(a, b, "mul");
        let out: Vec<f32> = self.nodes[a.0]
            .data
            .iter()
            .zip(&self.nodes[b.0].data)
            .map(|(x, y)| x * y)
            .collect();
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        let shape = self.nodes[a.0].shape.clone();
        self.push(out, shape, req, Op::Mul(a.0, b.0))
    }

    pub fn scale(&mut self, x: Var, factor: f32) -> Var {
        let out: Vec<f32> = self.nodes[x.0].data.iter().map(|v| v * factor).collect();
        let req = self.nodes[x.0].requires_grad;
        let shape = self.nodes[x.0].shape.clone();
        self.push(out, shape, req, Op::Scale(x.0, factor))
    }

    /// 逐行加偏置：`x [rows, cols] + bias [cols]`。
    pub fn add_bias(&mut self, x: Var, bias: Var) -> Var {
        assert_eq!(self.nodes[x.0].shape.len(), 2, "add_bias 要求 x 为二维");
        assert_eq!(
            self.nodes[bias.0].shape.len(),
            1,
            "add_bias 要求 bias 为一维"
        );
        let (rows, cols) = (self.nodes[x.0].shape[0], self.nodes[x.0].shape[1]);
        assert_eq!(self.nodes[bias.0].shape[0], cols, "add_bias 偏置长度不匹配");
        let mut out = self.nodes[x.0].data.clone();
        let bv = &self.nodes[bias.0].data;
        for row in out.chunks_exact_mut(cols) {
            for (d, &b) in row.iter_mut().zip(bv) {
                *d += b;
            }
        }
        let req = self.nodes[x.0].requires_grad || self.nodes[bias.0].requires_grad;
        self.push(
            out,
            vec![rows, cols],
            req,
            Op::AddBias {
                x: x.0,
                bias: bias.0,
                rows,
                cols,
            },
        )
    }

    /// 线性矩阵乘：`A [m, k] · B [n, k]ᵀ → [m, n]`（复用 [`gemm::forward`]）。
    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        assert_eq!(self.nodes[a.0].shape.len(), 2, "matmul 要求 a 为二维");
        assert_eq!(self.nodes[b.0].shape.len(), 2, "matmul 要求 b 为二维");
        let (m, k) = (self.nodes[a.0].shape[0], self.nodes[a.0].shape[1]);
        let (n, bk) = (self.nodes[b.0].shape[0], self.nodes[b.0].shape[1]);
        assert_eq!(k, bk, "matmul 内维不匹配：{k} vs {bk}");
        let mut out = vec![0.0f32; m * n];
        gemm::forward(
            &self.nodes[a.0].data,
            &self.nodes[b.0].data,
            m,
            k,
            n,
            &mut out,
            false,
        );
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push(
            out,
            vec![m, n],
            req,
            Op::MatMul {
                a: a.0,
                b: b.0,
                m,
                k,
                n,
            },
        )
    }

    /// 线性层便捷封装：`x · weightᵀ (+ bias)`。
    pub fn linear(&mut self, x: Var, weight: Var, bias: Option<Var>) -> Var {
        let y = self.matmul(x, weight);
        match bias {
            Some(b) => self.add_bias(y, b),
            None => y,
        }
    }

    pub fn relu(&mut self, x: Var) -> Var {
        let out: Vec<f32> = self.nodes[x.0].data.iter().map(|&v| v.max(0.0)).collect();
        let (req, shape) = (self.nodes[x.0].requires_grad, self.nodes[x.0].shape.clone());
        self.push(out, shape, req, Op::Relu(x.0))
    }

    pub fn sigmoid(&mut self, x: Var) -> Var {
        let out: Vec<f32> = self.nodes[x.0]
            .data
            .iter()
            .map(|&v| math::sigmoid(v))
            .collect();
        let (req, shape) = (self.nodes[x.0].requires_grad, self.nodes[x.0].shape.clone());
        self.push(out, shape, req, Op::Sigmoid(x.0))
    }

    pub fn tanh(&mut self, x: Var) -> Var {
        let out: Vec<f32> = self.nodes[x.0]
            .data
            .iter()
            .map(|&v| math::tanh(v))
            .collect();
        let (req, shape) = (self.nodes[x.0].requires_grad, self.nodes[x.0].shape.clone());
        self.push(out, shape, req, Op::Tanh(x.0))
    }

    pub fn silu(&mut self, x: Var) -> Var {
        let out: Vec<f32> = self.nodes[x.0]
            .data
            .iter()
            .map(|&v| math::silu(v))
            .collect();
        let (req, shape) = (self.nodes[x.0].requires_grad, self.nodes[x.0].shape.clone());
        self.push(out, shape, req, Op::Silu(x.0))
    }

    pub fn gelu(&mut self, x: Var) -> Var {
        let out: Vec<f32> = self.nodes[x.0]
            .data
            .iter()
            .map(|&v| crate::layers::gelu(v))
            .collect();
        let (req, shape) = (self.nodes[x.0].requires_grad, self.nodes[x.0].shape.clone());
        self.push(out, shape, req, Op::Gelu(x.0))
    }

    pub fn sum(&mut self, x: Var) -> Var {
        let s: f32 = self.nodes[x.0].data.iter().copied().sum();
        let req = self.nodes[x.0].requires_grad;
        self.push(vec![s], vec![1], req, Op::Sum(x.0))
    }

    pub fn mean(&mut self, x: Var) -> Var {
        let n = self.nodes[x.0].data.len().max(1) as f32;
        let s: f32 = self.nodes[x.0].data.iter().copied().sum::<f32>() / n;
        let req = self.nodes[x.0].requires_grad;
        self.push(vec![s], vec![1], req, Op::Mean(x.0))
    }

    /// 逐行 RMSNorm：`x [rows, cols]`，可选权重 `w [cols]`。
    pub fn rmsnorm(&mut self, x: Var, w: Option<Var>, eps: f32) -> Var {
        assert_eq!(self.nodes[x.0].shape.len(), 2, "rmsnorm 要求 x 为二维");
        let (rows, cols) = (self.nodes[x.0].shape[0], self.nodes[x.0].shape[1]);
        let wv = w.map(|v| &self.nodes[v.0].data);
        let mut out = vec![0.0f32; rows * cols];
        let mut inv_rms = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &self.nodes[x.0].data[r * cols..(r + 1) * cols];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            inv_rms[r] = inv;
            let dst = &mut out[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst[c] = row[c] * inv * wv.map_or(1.0, |w| w[c]);
            }
        }
        let req = self.nodes[x.0].requires_grad || w.is_some_and(|v| self.nodes[v.0].requires_grad);
        self.push(
            out,
            vec![rows, cols],
            req,
            Op::RmsNorm {
                x: x.0,
                w: w.map(|v| v.0),
                rows,
                cols,
                inv_rms,
            },
        )
    }

    /// 逐行 LayerNorm：`x [rows, cols]`，可选 `w [cols]` 与 `b [cols]`。
    pub fn layernorm(&mut self, x: Var, w: Option<Var>, b: Option<Var>, eps: f32) -> Var {
        assert_eq!(self.nodes[x.0].shape.len(), 2, "layernorm 要求 x 为二维");
        let (rows, cols) = (self.nodes[x.0].shape[0], self.nodes[x.0].shape[1]);
        let wv = w.map(|v| &self.nodes[v.0].data);
        let bv = b.map(|v| &self.nodes[v.0].data);
        let mut out = vec![0.0f32; rows * cols];
        let mut mean = vec![0.0f32; rows];
        let mut inv_std = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &self.nodes[x.0].data[r * cols..(r + 1) * cols];
            let m = row.iter().sum::<f32>() / cols as f32;
            let var = row.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / cols as f32;
            let inv = 1.0 / (var + eps).sqrt();
            mean[r] = m;
            inv_std[r] = inv;
            let dst = &mut out[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst[c] = (row[c] - m) * inv * wv.map_or(1.0, |w| w[c]) + bv.map_or(0.0, |b| b[c]);
            }
        }
        let req = self.nodes[x.0].requires_grad
            || w.is_some_and(|v| self.nodes[v.0].requires_grad)
            || b.is_some_and(|v| self.nodes[v.0].requires_grad);
        self.push(
            out,
            vec![rows, cols],
            req,
            Op::LayerNorm {
                x: x.0,
                w: w.map(|v| v.0),
                b: b.map(|v| v.0),
                rows,
                cols,
                mean,
                inv_std,
            },
        )
    }

    pub fn mse_loss(&mut self, pred: Var, target: Var) -> Var {
        self.check_same_shape(pred, target, "mse_loss");
        let n = self.nodes[pred.0].data.len().max(1) as f32;
        let loss: f32 = self.nodes[pred.0]
            .data
            .iter()
            .zip(&self.nodes[target.0].data)
            .map(|(p, t)| (p - t) * (p - t))
            .sum::<f32>()
            / n;
        let req = self.nodes[pred.0].requires_grad;
        self.push(
            vec![loss],
            vec![1],
            req,
            Op::Mse {
                pred: pred.0,
                target: target.0,
            },
        )
    }

    /// 数值稳定的平均交叉熵损失：`logits [rows, cols]`，`targets [rows]`。
    pub fn softmax_cross_entropy(&mut self, logits: Var, targets: &[usize]) -> Var {
        assert_eq!(self.nodes[logits.0].shape.len(), 2, "logits 须为二维");
        let (rows, cols) = (self.nodes[logits.0].shape[0], self.nodes[logits.0].shape[1]);
        assert_eq!(targets.len(), rows, "targets 长度须等于 rows");
        let mut probs = vec![0.0f32; rows * cols];
        let mut total = 0.0f32;
        for r in 0..rows {
            let row = &self.nodes[logits.0].data[r * cols..(r + 1) * cols];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let dst = &mut probs[r * cols..(r + 1) * cols];
            let mut sum = 0.0f32;
            for (d, &v) in dst.iter_mut().zip(row) {
                let e = math::exp(v - max_v);
                *d = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for d in dst.iter_mut() {
                *d *= inv;
            }
            let t = targets[r];
            assert!(t < cols, "target 类别越界：{t} >= {cols}");
            total -= math::ln64(f64::from(dst[t].max(1e-30))) as f32;
        }
        let loss = total / rows.max(1) as f32;
        let req = self.nodes[logits.0].requires_grad;
        self.push(
            vec![loss],
            vec![1],
            req,
            Op::SoftmaxCrossEntropy {
                logits: logits.0,
                targets: targets.to_vec(),
                probs,
                cols,
            },
        )
    }

    /// 从标量 `loss` 开始执行反向传播，返回所有 `requires_grad` 节点的梯度。
    pub fn backward(&self, loss: Var) -> Grads {
        assert_eq!(self.nodes[loss.0].data.len(), 1, "backward 必须从标量开始");
        let mut grads: Vec<Option<Vec<f32>>> = vec![None; self.nodes.len()];
        if self.nodes[loss.0].requires_grad {
            grads[loss.0] = Some(vec![1.0f32]);
        }
        fn ensure(grads: &mut [Option<Vec<f32>>], id: usize, len: usize) -> &mut Vec<f32> {
            grads[id].get_or_insert_with(|| vec![0.0f32; len])
        }
        for i in (0..=loss.0).rev() {
            let Some(gy) = grads[i].clone() else {
                continue;
            };
            let node = &self.nodes[i];
            match &node.op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    if self.nodes[*a].requires_grad {
                        for (d, &g) in ensure(&mut grads, *a, gy.len()).iter_mut().zip(&gy) {
                            *d += g;
                        }
                    }
                    if self.nodes[*b].requires_grad {
                        for (d, &g) in ensure(&mut grads, *b, gy.len()).iter_mut().zip(&gy) {
                            *d += g;
                        }
                    }
                }
                Op::Sub(a, b) => {
                    if self.nodes[*a].requires_grad {
                        for (d, &g) in ensure(&mut grads, *a, gy.len()).iter_mut().zip(&gy) {
                            *d += g;
                        }
                    }
                    if self.nodes[*b].requires_grad {
                        for (d, &g) in ensure(&mut grads, *b, gy.len()).iter_mut().zip(&gy) {
                            *d -= g;
                        }
                    }
                }
                Op::Mul(a, b) => {
                    if self.nodes[*a].requires_grad {
                        let bv = &self.nodes[*b].data;
                        let ga = ensure(&mut grads, *a, gy.len());
                        for ((d, &g), &y) in ga.iter_mut().zip(&gy).zip(bv) {
                            *d += g * y;
                        }
                    }
                    if self.nodes[*b].requires_grad {
                        let av = &self.nodes[*a].data;
                        let gb = ensure(&mut grads, *b, gy.len());
                        for ((d, &g), &x) in gb.iter_mut().zip(&gy).zip(av) {
                            *d += g * x;
                        }
                    }
                }
                Op::Scale(x, f) => {
                    if self.nodes[*x].requires_grad {
                        for (d, &g) in ensure(&mut grads, *x, gy.len()).iter_mut().zip(&gy) {
                            *d += g * f;
                        }
                    }
                }
                Op::AddBias {
                    x,
                    bias,
                    rows,
                    cols,
                } => {
                    if self.nodes[*x].requires_grad {
                        for (d, &g) in ensure(&mut grads, *x, rows * cols).iter_mut().zip(&gy) {
                            *d += g;
                        }
                    }
                    if self.nodes[*bias].requires_grad {
                        let gb = ensure(&mut grads, *bias, *cols);
                        for row in gy.chunks_exact(*cols) {
                            for (d, &g) in gb.iter_mut().zip(row) {
                                *d += g;
                            }
                        }
                    }
                }
                Op::MatMul { a, b, m, k, n } => {
                    if self.nodes[*a].requires_grad {
                        let ga = ensure(&mut grads, *a, m * k);
                        gemm::backward_input(&gy, &self.nodes[*b].data, *m, *n, *k, ga, true);
                    }
                    if self.nodes[*b].requires_grad {
                        let gb = ensure(&mut grads, *b, n * k);
                        gemm::backward_weight(&gy, &self.nodes[*a].data, *m, *n, *k, gb, true);
                    }
                }
                Op::Relu(x) => {
                    if self.nodes[*x].requires_grad {
                        let xv = &self.nodes[*x].data;
                        let gx = ensure(&mut grads, *x, gy.len());
                        for ((d, &g), &v) in gx.iter_mut().zip(&gy).zip(xv) {
                            if v > 0.0 {
                                *d += g;
                            }
                        }
                    }
                }
                Op::Sigmoid(x) => {
                    if self.nodes[*x].requires_grad {
                        let gx = ensure(&mut grads, *x, gy.len());
                        for ((d, &g), &s) in gx.iter_mut().zip(&gy).zip(&node.data) {
                            *d += g * s * (1.0 - s);
                        }
                    }
                }
                Op::Tanh(x) => {
                    if self.nodes[*x].requires_grad {
                        let gx = ensure(&mut grads, *x, gy.len());
                        for ((d, &g), &t) in gx.iter_mut().zip(&gy).zip(&node.data) {
                            *d += g * (1.0 - t * t);
                        }
                    }
                }
                Op::Silu(x) => {
                    if self.nodes[*x].requires_grad {
                        let xv = &self.nodes[*x].data;
                        let gx = ensure(&mut grads, *x, gy.len());
                        for ((d, &g), &v) in gx.iter_mut().zip(&gy).zip(xv) {
                            let s = math::sigmoid(v);
                            *d += g * s * (1.0 + v * (1.0 - s));
                        }
                    }
                }
                Op::Gelu(x) => {
                    if self.nodes[*x].requires_grad {
                        const INV_SQRT_2PI: f32 = 0.398_942_3;
                        let xv = &self.nodes[*x].data;
                        let gx = ensure(&mut grads, *x, gy.len());
                        for ((d, &g), &v) in gx.iter_mut().zip(&gy).zip(xv) {
                            let cdf = 0.5
                                * (1.0 + crate::layers::erf(v * core::f32::consts::FRAC_1_SQRT_2));
                            let pdf = INV_SQRT_2PI * math::exp(-0.5 * v * v);
                            *d += g * (cdf + v * pdf);
                        }
                    }
                }
                Op::Sum(x) => {
                    if self.nodes[*x].requires_grad {
                        let s = gy[0];
                        for d in ensure(&mut grads, *x, self.nodes[*x].data.len()) {
                            *d += s;
                        }
                    }
                }
                Op::Mean(x) => {
                    if self.nodes[*x].requires_grad {
                        let len = self.nodes[*x].data.len();
                        let s = gy[0] / len.max(1) as f32;
                        for d in ensure(&mut grads, *x, len) {
                            *d += s;
                        }
                    }
                }
                Op::RmsNorm {
                    x,
                    w,
                    rows,
                    cols,
                    inv_rms,
                } => {
                    let xv = &self.nodes[*x].data;
                    let wv = w.map(|id| self.nodes[id].data.as_slice());
                    if let Some(wid) = *w
                        && self.nodes[wid].requires_grad
                    {
                        let gw = ensure(&mut grads, wid, *cols);
                        for r in 0..*rows {
                            let inv = inv_rms[r];
                            for c in 0..*cols {
                                gw[c] += gy[r * cols + c] * xv[r * cols + c] * inv;
                            }
                        }
                    }
                    if self.nodes[*x].requires_grad {
                        let gx = ensure(&mut grads, *x, rows * cols);
                        for r in 0..*rows {
                            let inv = inv_rms[r];
                            let mut dot = 0.0f32;
                            for c in 0..*cols {
                                let u = gy[r * cols + c] * wv.map_or(1.0, |w| w[c]);
                                dot += u * xv[r * cols + c];
                            }
                            let coeff = dot * inv * inv / *cols as f32;
                            for c in 0..*cols {
                                let u = gy[r * cols + c] * wv.map_or(1.0, |w| w[c]);
                                gx[r * cols + c] += inv * (u - xv[r * cols + c] * coeff);
                            }
                        }
                    }
                }
                Op::LayerNorm {
                    x,
                    w,
                    b,
                    rows,
                    cols,
                    mean,
                    inv_std,
                } => {
                    let xv = &self.nodes[*x].data;
                    let wv = w.map(|id| self.nodes[id].data.as_slice());
                    if let Some(bid) = *b
                        && self.nodes[bid].requires_grad
                    {
                        let gb = ensure(&mut grads, bid, *cols);
                        for r in 0..*rows {
                            for c in 0..*cols {
                                gb[c] += gy[r * cols + c];
                            }
                        }
                    }
                    if let Some(wid) = *w
                        && self.nodes[wid].requires_grad
                    {
                        let gw = ensure(&mut grads, wid, *cols);
                        for r in 0..*rows {
                            let (m, inv) = (mean[r], inv_std[r]);
                            for c in 0..*cols {
                                gw[c] += gy[r * cols + c] * (xv[r * cols + c] - m) * inv;
                            }
                        }
                    }
                    if self.nodes[*x].requires_grad {
                        let gx = ensure(&mut grads, *x, rows * cols);
                        let n_f = *cols as f32;
                        for r in 0..*rows {
                            let (m, inv) = (mean[r], inv_std[r]);
                            let mut sum_u = 0.0f32;
                            let mut sum_u_xhat = 0.0f32;
                            for c in 0..*cols {
                                let u = gy[r * cols + c] * wv.map_or(1.0, |w| w[c]);
                                let xhat = (xv[r * cols + c] - m) * inv;
                                sum_u += u;
                                sum_u_xhat += u * xhat;
                            }
                            for c in 0..*cols {
                                let u = gy[r * cols + c] * wv.map_or(1.0, |w| w[c]);
                                let xhat = (xv[r * cols + c] - m) * inv;
                                gx[r * cols + c] += inv * (u - (sum_u + xhat * sum_u_xhat) / n_f);
                            }
                        }
                    }
                }
                Op::Mse { pred, target } => {
                    if self.nodes[*pred].requires_grad {
                        let pv = &self.nodes[*pred].data;
                        let tv = &self.nodes[*target].data;
                        let scale = 2.0 * gy[0] / pv.len().max(1) as f32;
                        let gp = ensure(&mut grads, *pred, pv.len());
                        for ((d, &p), &t) in gp.iter_mut().zip(pv).zip(tv) {
                            *d += scale * (p - t);
                        }
                    }
                }
                Op::SoftmaxCrossEntropy {
                    logits,
                    targets,
                    probs,
                    cols,
                } => {
                    if self.nodes[*logits].requires_grad {
                        let rows = targets.len();
                        let scale = gy[0] / rows.max(1) as f32;
                        let gl = ensure(&mut grads, *logits, rows * cols);
                        for (r, &t) in targets.iter().enumerate() {
                            for c in 0..*cols {
                                let idx = r * cols + c;
                                let ind = if c == t { 1.0 } else { 0.0 };
                                gl[idx] += scale * (probs[idx] - ind);
                            }
                        }
                    }
                }
            }
        }
        Grads { values: grads }
    }
}

/// 朴素随机梯度下降（可选动量与权重衰减）。
#[derive(Clone, Debug)]
pub struct Sgd {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    velocities: Vec<Vec<f32>>,
}

impl Sgd {
    pub fn new(lr: f32, momentum: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            momentum,
            weight_decay,
            velocities: Vec::new(),
        }
    }

    pub fn step(&mut self, params: &mut [&mut Vec<f32>], grads: &[&[f32]]) {
        assert_eq!(params.len(), grads.len());
        if self.velocities.is_empty() && self.momentum != 0.0 {
            self.velocities = params.iter().map(|p| vec![0.0; p.len()]).collect();
        }
        for (i, (param, grad)) in params.iter_mut().zip(grads).enumerate() {
            for (j, (p, &g)) in param.iter_mut().zip(*grad).enumerate() {
                let g = g + self.weight_decay * *p;
                let update = if self.momentum != 0.0 {
                    let v = &mut self.velocities[i][j];
                    *v = self.momentum * *v + g;
                    *v
                } else {
                    g
                };
                *p -= self.lr * update;
            }
        }
    }
}

/// 解耦权重衰减的 AdamW 优化器（带一阶／二阶矩偏差修正，适用于通用 `Tape` 训练）。
#[derive(Clone, Debug)]
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step_count: u64,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(lr: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            step_count: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn step(&mut self, params: &mut [&mut Vec<f32>], grads: &[&[f32]]) {
        assert_eq!(params.len(), grads.len());
        if self.m.is_empty() {
            self.m = params.iter().map(|p| vec![0.0; p.len()]).collect();
            self.v = params.iter().map(|p| vec![0.0; p.len()]).collect();
        }
        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);
        let step_size = self.lr / bc1;
        for (i, (param, grad)) in params.iter_mut().zip(grads).enumerate() {
            for (j, (p, &g)) in param.iter_mut().zip(*grad).enumerate() {
                if self.weight_decay != 0.0 {
                    *p *= 1.0 - self.lr * self.weight_decay;
                }
                let mi = &mut self.m[i][j];
                let vi = &mut self.v[i][j];
                *mi = self.beta1 * *mi + (1.0 - self.beta1) * g;
                *vi = self.beta2 * *vi + (1.0 - self.beta2) * g * g;
                let denom = (*vi / bc2).sqrt() + self.eps;
                *p -= step_size * (*mi / denom);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite_diff(f: impl Fn(&[f32]) -> f32, x: &[f32], eps: f32) -> Vec<f32> {
        let mut g = vec![0.0; x.len()];
        let mut buf = x.to_vec();
        for i in 0..x.len() {
            let orig = buf[i];
            buf[i] = orig + eps;
            let fp = f(&buf);
            buf[i] = orig - eps;
            let fm = f(&buf);
            buf[i] = orig;
            g[i] = (fp - fm) / (2.0 * eps);
        }
        g
    }

    #[test]
    fn numeric_gradients_match_analytic() {
        let x0 = vec![0.4, -0.7, 1.1, 0.2, -0.5, 0.8];
        let w0 = vec![0.3, -0.2, 0.5, -0.4, 0.6, 0.1];
        let nw0 = vec![0.9, 1.1];
        let nb0 = vec![0.1, -0.2];
        let targets = [1, 0];

        let eval = |x: &[f32]| -> f32 {
            let mut t = Tape::new();
            let xv = t.constant(x.to_vec(), vec![2, 3]);
            let wv = t.constant(w0.clone(), vec![2, 3]);
            let nw = t.constant(nw0.clone(), vec![2]);
            let nb = t.constant(nb0.clone(), vec![2]);
            let h = t.matmul(xv, wv);
            let h = t.silu(h);
            let h = t.layernorm(h, Some(nw), Some(nb), 1e-4);
            let h = t.gelu(h);
            let l = t.softmax_cross_entropy(h, &targets);
            t.item(l)
        };
        let mut t = Tape::new();
        let xv = t.param(x0.clone(), vec![2, 3]);
        let wv = t.param(w0.clone(), vec![2, 3]);
        let nw = t.param(nw0.clone(), vec![2]);
        let nb = t.param(nb0.clone(), vec![2]);
        let h = t.matmul(xv, wv);
        let h = t.silu(h);
        let h = t.layernorm(h, Some(nw), Some(nb), 1e-4);
        let h = t.gelu(h);
        let l = t.softmax_cross_entropy(h, &targets);
        let grads = t.backward(l);
        let num = finite_diff(eval, &x0, 1e-3);
        let ana = grads.require(xv);
        for (i, (a, n)) in ana.iter().zip(&num).enumerate() {
            assert!(
                (a - n).abs() < 2e-3,
                "第 {i} 维梯度偏差过大：analytic={a}, numeric={n}"
            );
        }
    }

    #[test]
    fn rmsnorm_and_mse_gradients_match_numeric() {
        let x0 = vec![0.5, -0.3, 0.9, -1.2, 0.4, 0.7];
        let w0 = vec![1.2, 0.8, 0.5];
        let target = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.2];
        let eval = |x: &[f32]| {
            let mut t = Tape::new();
            let xv = t.constant(x.to_vec(), vec![2, 3]);
            let wv = t.constant(w0.clone(), vec![3]);
            let tv = t.constant(target.clone(), vec![2, 3]);
            let h = t.rmsnorm(xv, Some(wv), 1e-4);
            let h = t.sigmoid(h);
            let l = t.mse_loss(h, tv);
            t.item(l)
        };
        let mut t = Tape::new();
        let xv = t.param(x0.clone(), vec![2, 3]);
        let wv = t.param(w0.clone(), vec![3]);
        let tv = t.constant(target.clone(), vec![2, 3]);
        let h = t.rmsnorm(xv, Some(wv), 1e-4);
        let h = t.sigmoid(h);
        let l = t.mse_loss(h, tv);
        let grads = t.backward(l);
        let num = finite_diff(eval, &x0, 1e-3);
        for (a, n) in grads.require(xv).iter().zip(&num) {
            assert!((a - n).abs() < 2e-3, "rmsnorm grad mismatch: {a} vs {n}");
        }
    }

    #[test]
    fn mlp_trains_to_classify_xor() {
        let x = vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let y = [0usize, 1, 1, 0];
        let mut w1 = vec![
            0.8, -0.7, -0.6, 0.9, 0.5, 0.4, -0.8, -0.5, 0.7, 0.6, -0.4, 0.8, -0.3, 0.5, 0.9, -0.6,
        ];
        let mut b1 = vec![0.0; 8];
        let mut w2 = vec![
            0.4, -0.5, 0.6, -0.3, 0.2, -0.4, 0.5, -0.2, -0.4, 0.5, -0.6, 0.3, -0.2, 0.4, -0.5, 0.2,
        ];
        let mut b2 = vec![0.0; 2];
        let mut opt = Sgd::new(0.5, 0.9, 0.0);
        let mut last_loss = f32::INFINITY;
        for _ in 0..200 {
            let mut t = Tape::new();
            let xv = t.constant(x.clone(), vec![4, 2]);
            let vw1 = t.param(w1.clone(), vec![8, 2]);
            let vb1 = t.param(b1.clone(), vec![8]);
            let vw2 = t.param(w2.clone(), vec![2, 8]);
            let vb2 = t.param(b2.clone(), vec![2]);
            let h = t.linear(xv, vw1, Some(vb1));
            let h = t.tanh(h);
            let logits = t.linear(h, vw2, Some(vb2));
            let loss = t.softmax_cross_entropy(logits, &y);
            last_loss = t.item(loss);
            let g = t.backward(loss);
            opt.step(
                &mut [&mut w1, &mut b1, &mut w2, &mut b2],
                &[
                    g.require(vw1),
                    g.require(vb1),
                    g.require(vw2),
                    g.require(vb2),
                ],
            );
        }
        assert!(last_loss < 0.05, "XOR 训练未收敛，loss={last_loss}");
    }

    #[test]
    fn adamw_trains_linear_regression() {
        let x = vec![1.0, 2.0, -1.0, 3.0, 0.5, -2.0, 4.0, 1.0];
        let y_true = vec![5.0, 2.0, 0.0, 10.0]; // 2*x0 + 1*x1 + 1
        let mut w = vec![0.0, 0.0];
        let mut b = vec![0.0];
        let mut opt = AdamW::new(0.2, 0.0);
        let mut loss_val = f32::INFINITY;
        for _ in 0..300 {
            let mut t = Tape::new();
            let xv = t.constant(x.clone(), vec![4, 2]);
            let wv = t.param(w.clone(), vec![1, 2]);
            let bv = t.param(b.clone(), vec![1]);
            let yv = t.constant(y_true.clone(), vec![4, 1]);
            let pred = t.linear(xv, wv, Some(bv));
            let loss = t.mse_loss(pred, yv);
            loss_val = t.item(loss);
            let g = t.backward(loss);
            opt.step(&mut [&mut w, &mut b], &[g.require(wv), g.require(bv)]);
        }
        assert!(loss_val < 1e-4, "AdamW 线性回归未收敛，loss={loss_val}");
        assert!(
            (w[0] - 2.0).abs() < 0.02 && (w[1] - 1.0).abs() < 0.02 && (b[0] - 1.0).abs() < 0.02
        );
    }
}

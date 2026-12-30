//! DeltaNet 的整层 GPU 路径。单步与多行输入使用同一套投影和状态更新。
use std::sync::Arc;

use super::{DeltaNetState, GatedDeltaNet, HeadGrouping, L2_NORM_EPS};
use crate::device::{Array, Context, DeviceArray, gpu_error};

impl DeltaNetState {
    /// DeviceArray 的普通克隆共享显存；递推矩阵会原地更新，分支会话首次写入前须分离。
    fn recurrent_on(&mut self, context: &Arc<Context>) -> Result<&DeviceArray, String> {
        let replacement = match &self.recurrent_gpu {
            None => Some(context.upload(&self.recurrent).map_err(gpu_error)?),
            Some(old) if old.context().id() != context.id() => Some(
                context
                    .upload(&old.download().map_err(gpu_error)?)
                    .map_err(gpu_error)?,
            ),
            Some(old) if Arc::strong_count(old) > 1 => {
                Some(context.concat(&[old.as_ref()]).map_err(gpu_error)?)
            }
            Some(_) => None,
        };
        if let Some(buffer) = replacement {
            self.recurrent_gpu = Some(Arc::new(buffer));
            // 不让会话快照再深拷贝已失效的主机矩阵。初始化仍然上传真实的
            // 零矩阵或 CPU 前缀，递推核首次读取的数据必须完整。
            self.recurrent = Vec::new();
        }
        Ok(self.recurrent_gpu.as_deref().expect("递推显存已分配"))
    }
}

impl GatedDeltaNet {
    /// 预先上传固定投影，不创建或推进会话的递推状态。
    pub fn preload_gpu(&self, ctx: &Arc<Context>) -> Result<(), String> {
        self.in_proj_qkv.preload_gpu(ctx)?;
        self.in_proj_z.preload_gpu(ctx)?;
        self.in_proj_b.preload_gpu(ctx)?;
        self.in_proj_a.preload_gpu(ctx)?;
        self.out_proj.preload_gpu(ctx)
    }

    pub(super) fn run_gpu(
        &self,
        hidden: &Array,
        state: &mut DeltaNetState,
        context: &Arc<Context>,
        seq_len: usize,
    ) -> Result<Array, String> {
        let cfg = self.config;
        if cfg.head_k_dim > 256 || cfg.head_v_dim > nncoss_gpu::nn::MAX_ROW {
            return Err(format!(
                "DeltaNet GPU 头宽超出范围：k={}，v={}",
                cfg.head_k_dim, cfg.head_v_dim
            ));
        }
        // Vulkan 的组数及着色器的元素下标都有上限。超出时要求调用方按序列分块。
        let gate_count = seq_len
            .checked_mul(cfg.num_v_heads)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or("DeltaNet 门控元素过多")?;
        let groups = gate_count.div_ceil(64);
        if groups > 65535
            || cfg.num_v_heads > 65535
            || seq_len > 65535
            || self.in_proj_qkv.outputs().saturating_mul(seq_len) > u32::MAX as usize
            || state.recurrent_len() > u32::MAX as usize
        {
            return Err("DeltaNet GPU 工作集超限，请按序列分块".into());
        }
        // 通过 Linear::gpu 和设备权重缓存保留原生 K-Quant 块，单 token 也不转为 Q8。
        let x = hidden.on_gpu(context)?;
        let projection = nncoss_gpu::nn::ProjectionInput::new(&x);
        let group = [
            &self.in_proj_qkv,
            &self.in_proj_z,
            &self.in_proj_b,
            &self.in_proj_a,
        ];
        let qkv = Array::Gpu(self.in_proj_qkv.gpu_mixed(&projection, &group)?);
        let z = Array::Gpu(self.in_proj_z.gpu_mixed(&projection, &group)?);
        let b = self.in_proj_b.gpu_mixed(&projection, &group)?;
        let a = self.in_proj_a.gpu_mixed(&projection, &group)?;
        let gate_kernel = if context.gpu().float64() {
            nncoss_gpu::DN_GATES_F64
        } else {
            nncoss_gpu::DN_GATES
        };
        let gates = context
            .compute(
                gate_kernel,
                &[
                    &b,
                    &a,
                    &self.neg_exp_a.on(context)?,
                    &self.dt_bias.on(context)?,
                ],
                gate_count as usize * 2,
                &[gate_count, cfg.num_v_heads as u32],
                [groups, 1, 1],
            )
            .map_err(gpu_error)?;
        let conv = self.conv1d.run_gpu_resident(&qkv, &mut state.conv)?;
        let core = context
            .deltanet_step(
                state.recurrent_on(context)?,
                &conv.on_gpu(context)?,
                &gates,
                seq_len,
                cfg.num_k_heads,
                cfg.num_v_heads,
                cfg.head_k_dim,
                cfg.head_v_dim,
                cfg.head_grouping == HeadGrouping::Tiled,
                1.0 / (cfg.head_k_dim as f32).sqrt(),
                L2_NORM_EPS,
            )
            .map_err(gpu_error)?;
        let normed = self.norm.run(&Array::Gpu(core), &z)?;
        let output = self.out_proj.run(&normed)?;
        match hidden {
            Array::Gpu(_) => Ok(output),
            Array::Host(_) => output.into_vec().map(Array::Host),
        }
    }
}

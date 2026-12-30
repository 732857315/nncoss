//! GPU 计算 PLE 的查表地址、反量化、投影、门控和卷积。
//! 磁盘按需读取的表只将行号返回主机，隐藏态与卷积历史留在显存。
use std::sync::Arc;

use super::{NgramPle, PleState};
use crate::device::{Array, Context, gpu_error};

impl NgramPle {
    /// 仅预先上传固定的键值投影，词表按输入 token 查行。
    pub fn preload_gpu(&self, ctx: &Arc<Context>) -> Result<(), String> {
        self.key_proj.preload_gpu(ctx)?;
        self.value_proj.preload_gpu(ctx)
    }

    fn pack_gpu_hash_params(&self) -> Result<Vec<u32>, String> {
        let cfg = self.config;
        let heads = self.head_vocab_sizes.len();
        let mut params = Vec::with_capacity(4 + 2 * cfg.ngram_size + 2 * heads);
        params.extend_from_slice(&[
            heads as u32,
            cfg.heads_per_ngram as u32,
            cfg.ngram_size as u32,
            cfg.eos_token_id,
        ]);
        for &multiplier in &self.layer_multipliers {
            params.push(multiplier as u32);
            params.push((multiplier >> 32) as u32);
        }
        for (&vocab, &offset) in self.head_vocab_sizes.iter().zip(&self.head_offsets) {
            if vocab > u32::MAX as usize || offset + (vocab - 1) > u32::MAX as usize {
                return Err("GPU N-gram 词表行号超过 u32 范围".into());
            }
            params.push(vocab as u32);
        }
        params.extend(self.head_offsets.iter().map(|&offset| offset as u32));
        Ok(params)
    }

    fn gpu_indices(
        &self,
        prefix: &[u32],
        input_ids: &[u32],
        context: &Arc<Context>,
    ) -> Result<Vec<usize>, String> {
        let heads = self.head_vocab_sizes.len();
        let seq_len = input_ids.len();
        if heads.div_ceil(64) > 65535
            || seq_len > 65535
            || prefix.len().saturating_add(seq_len) > u32::MAX as usize
            || heads.saturating_mul(seq_len) > u32::MAX as usize / 4
        {
            return Err("GPU N-gram 地址过多，请按序列分块".into());
        }
        let params = self
            .gpu_hash_params
            .get_or_init(|| self.pack_gpu_hash_params())
            .as_ref()
            .map_err(Clone::clone)?;
        let ids = context
            .upload_segments(&[
                nncoss_gpu::bytes_of(prefix),
                nncoss_gpu::bytes_of(input_ids),
            ])
            .map_err(gpu_error)?;
        let indices = context
            .compute(
                nncoss_gpu::PLE_INDICES,
                &[&ids],
                seq_len * heads,
                params,
                [heads.div_ceil(64) as u32, seq_len as u32, 1],
            )
            .map_err(gpu_error)?;
        Ok(indices
            .download()
            .map_err(gpu_error)?
            .into_iter()
            .map(|v| v.to_bits() as usize)
            .collect())
    }

    pub(super) fn run_gpu(
        &self,
        hidden: &Array,
        input_ids: &[u32],
        state: &mut PleState,
        context: &Arc<Context>,
    ) -> Result<Array, String> {
        let cfg = self.config;
        let seq_len = input_ids.len();
        if cfg.hidden_size > 4096
            || cfg.hc_count > 65535
            || self.norm_key.group_size() > nncoss_gpu::nn::MAX_ROW
            || self.norm_query.group_size() > nncoss_gpu::nn::MAX_ROW
            || self.norm_conv.group_size() > nncoss_gpu::nn::MAX_ROW
        {
            return Err("GPU PLE 归一化或门控宽度超出范围".into());
        }
        let rows = self.gpu_indices(&state.prev_tokens, input_ids, context)?;
        let embeddings = self.table.read_rows_gpu(&rows, context)?;
        let key = self.key_proj.gpu(&embeddings)?;
        let value = self.value_proj.gpu(&embeddings)?;
        let key_norm = self.norm_key.run(Array::Gpu(key))?;
        let query_norm = self.norm_query.run(Array::Gpu(hidden.on_gpu(context)?))?;
        let gated = context
            .compute(
                nncoss_gpu::PLE_GATE,
                &[
                    &key_norm.on_gpu(context)?,
                    &query_norm.on_gpu(context)?,
                    &value,
                ],
                hidden.len(),
                &[
                    cfg.hidden_size as u32,
                    cfg.hc_count as u32,
                    (1.0 / (cfg.hidden_size as f32).sqrt()).to_bits(),
                ],
                [cfg.hc_count as u32, seq_len as u32, 1],
            )
            .map_err(gpu_error)?;
        let update = Array::Gpu(gated);
        let normed = self.norm_conv.run(update.clone())?;
        let conv = self.conv1d.run_gpu_resident(&normed, &mut state.conv)?;
        let output = update.add(&conv)?;
        match hidden {
            Array::Gpu(_) => Ok(output),
            Array::Host(_) => output.into_vec().map(Array::Host),
        }
    }
}

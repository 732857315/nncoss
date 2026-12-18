//! 嵌入表与向量量化的码本（按 id 取行）。

use crate::weights::Scope;

#[derive(Debug, Clone)]
pub struct Embedding {
    /// [count][dim]。
    table: Vec<f32>,
    dim: usize,
}

impl Embedding {
    pub fn new(table: Vec<f32>, dim: usize) -> Result<Self, String> {
        if dim == 0 || !table.len().is_multiple_of(dim) {
            return Err("嵌入表的长度不是维数的整数倍".into());
        }
        Ok(Self { table, dim })
    }

    /// 读二维张量 `name`（例如 `embed_tokens.weight`）。
    pub fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let tensor = scope.load(name)?;
        let [_, dim] = tensor.shape[..] else {
            return Err(format!("{} 不是二维的嵌入表", scope.name(name)));
        };
        Self::new(tensor.data, dim)
    }

    /// 以 EMA 更新的码本（EnCodec、DAC、Mimi 等）：`{name}.embedding_sum`（或 `embed_sum`）
    /// 除以 `{name}.cluster_usage`（下限 `eps`）。
    pub fn load_ema_codebook(scope: &Scope, name: &str, eps: f32) -> Result<Self, String> {
        let sum_name = ["embedding_sum", "embed_sum"]
            .iter()
            .map(|suffix| format!("{name}.{suffix}"))
            .find(|candidate| scope.contains(candidate))
            .ok_or_else(|| format!("{} 中没有码本", scope.name(name)))?;
        let sum = scope.load(&sum_name)?;
        let [count, dim] = sum.shape[..] else {
            return Err(format!("{} 不是二维的码本", scope.name(&sum_name)));
        };
        let usage = scope.tensor(&format!("{name}.cluster_usage"), &[count])?;
        let mut table = sum.data;
        for (row, usage) in table.chunks_exact_mut(dim).zip(&usage) {
            let usage = usage.max(eps);
            for value in row {
                *value /= usage;
            }
        }
        Self::new(table, dim)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn count(&self) -> usize {
        self.table.len() / self.dim
    }

    pub fn table(&self) -> &[f32] {
        &self.table
    }

    pub fn row(&self, id: u32) -> Result<&[f32], String> {
        let id = id as usize;
        if id >= self.count() {
            return Err(format!("id {id} 超出嵌入表大小 {}", self.count()));
        }
        Ok(&self.table[id * self.dim..(id + 1) * self.dim])
    }

    /// target += 第 id 行。
    pub fn add_row(&self, id: u32, target: &mut [f32]) -> Result<(), String> {
        crate::tensor::add(target, self.row(id)?);
        Ok(())
    }

    /// 每个 id 一行。
    pub fn lookup(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(ids.len() * self.dim);
        for id in ids {
            out.extend_from_slice(self.row(*id)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_up_and_adds_rows() {
        let table = Embedding::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2).unwrap();
        assert_eq!(table.count(), 3);
        assert_eq!(table.lookup(&[2, 0]).unwrap(), [5.0, 6.0, 1.0, 2.0]);
        let mut sum = vec![0.5, 0.5];
        table.add_row(1, &mut sum).unwrap();
        assert_eq!(sum, [3.5, 4.5]);
        assert!(table.row(3).is_err());
    }
}

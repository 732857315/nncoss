//! 模型文件之外单独使用的矩阵：与模型里的投影矩阵共用同一套 CPU 内核（f32 与 INT8 的 AVX2
//! 路径、线程池）。用于不在 `.nncossllm` 固定布局里的权重，例如 TTS 的多个输出头。

use crate::WritePrecision;
use crate::q4::{Activation, Linear, Weight, linear_many};
use crate::q8::{Q8Matrix, encode};
use crate::{Error, Result};

/// INT8 矩阵的块长，与 [`WritePrecision::Int8`] 写出的模型相同（GGUF 的 Q8_0）。
const INT8_BLOCK: usize = 32;

/// rows×columns 的行主序矩阵，按 [`WritePrecision`] 存储。
#[derive(Debug, Clone)]
pub struct Matrix {
    weight: Weight,
    rows: usize,
    columns: usize,
}

impl Matrix {
    /// 由 f32 值（行主序，rows×columns 个）建立矩阵；`Int8` 时按 32 个元素一块量化。
    pub fn new(
        rows: usize,
        columns: usize,
        values: &[f32],
        precision: WritePrecision,
    ) -> Result<Self> {
        if rows == 0 || columns == 0 {
            return Err(Error::InvalidArgument("矩阵的行数与列数必须为正"));
        }
        if rows.checked_mul(columns) != Some(values.len()) {
            return Err(Error::InvalidArgument("矩阵的值个数与形状不一致"));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidArgument("矩阵包含非有限值"));
        }
        let weight = match precision {
            WritePrecision::F32 => Weight::F32(values.to_vec()),
            WritePrecision::Int8 => Weight::Q8(Q8Matrix::new(
                rows,
                columns,
                INT8_BLOCK,
                encode(values, rows, columns, INT8_BLOCK),
            )?),
            WritePrecision::Q4 => Weight::Q4(crate::q4::Q4Matrix::new(
                rows,
                columns,
                crate::q4::encode_least_squares(values, rows, columns)?,
            )?),
        };
        Ok(Self {
            weight,
            rows,
            columns,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    /// `output`（tokens×rows）= `input`（tokens×columns）· Wᵀ，有 `bias`（rows 个）时再加上。
    /// tokens 由 `input` 的长度决定；多个 token 时一次读权重供它们共用。
    pub fn multiply(&self, input: &[f32], bias: Option<&[f32]>, output: &mut [f32]) -> Result<()> {
        if input.is_empty() || !input.len().is_multiple_of(self.columns) {
            return Err(Error::InvalidArgument("输入长度必须是列数的正整数倍"));
        }
        let tokens = input.len() / self.columns;
        if output.len() != tokens * self.rows {
            return Err(Error::OutputTooSmall {
                expected: tokens * self.rows,
                actual: output.len(),
            });
        }
        if bias.is_some_and(|bias| bias.len() != self.rows) {
            return Err(Error::InvalidArgument("偏置长度必须等于行数"));
        }
        let mut activations: Vec<Activation> = (0..tokens).map(|_| Activation::default()).collect();
        linear_many(
            input,
            &mut activations,
            &mut [Linear {
                weight: &self.weight,
                bias,
                output,
            }],
        );
        Ok(())
    }

    /// 第 `row` 行（量化存储时还原成 f32），写入长度为 columns 的 `output`。
    pub fn row_into(&self, row: usize, output: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(Error::InvalidArgument("行号超出范围"));
        }
        if output.len() != self.columns {
            return Err(Error::InvalidArgument("输出长度必须等于列数"));
        }
        self.weight.row_into(row, output);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pseudo_random(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1_u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn reference(values: &[f32], rows: usize, columns: usize, input: &[f32]) -> Vec<f32> {
        let tokens = input.len() / columns;
        let mut output = vec![0.0; tokens * rows];
        for token in 0..tokens {
            for row in 0..rows {
                output[token * rows + row] = (0..columns)
                    .map(|column| values[row * columns + column] * input[token * columns + column])
                    .sum();
            }
        }
        output
    }

    #[test]
    fn multiply_matches_reference_for_both_precisions() {
        let (rows, columns) = (40, 96);
        let values = pseudo_random(rows * columns, 3);
        let input = pseudo_random(3 * columns, 5);
        let bias = pseudo_random(rows, 7);
        let mut expected = reference(&values, rows, columns, &input);
        for chunk in expected.chunks_exact_mut(rows) {
            for (value, bias) in chunk.iter_mut().zip(&bias) {
                *value += bias;
            }
        }
        for (precision, tolerance) in [(WritePrecision::F32, 1e-4), (WritePrecision::Int8, 0.05)] {
            let matrix = Matrix::new(rows, columns, &values, precision).unwrap();
            let mut output = vec![0.0; 3 * rows];
            matrix.multiply(&input, Some(&bias), &mut output).unwrap();
            for (actual, expected) in output.iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() < tolerance,
                    "{precision:?}: {actual} != {expected}"
                );
            }
            let mut row = vec![0.0; columns];
            matrix.row_into(7, &mut row).unwrap();
            for (actual, expected) in row.iter().zip(&values[7 * columns..8 * columns]) {
                assert!((actual - expected).abs() < tolerance);
            }
        }
    }

    #[test]
    fn rejects_mismatched_shapes() {
        let values = vec![0.5; 6];
        assert!(Matrix::new(2, 4, &values, WritePrecision::F32).is_err());
        let matrix = Matrix::new(2, 3, &values, WritePrecision::F32).unwrap();
        assert!(matrix.multiply(&[1.0; 4], None, &mut [0.0; 2]).is_err());
        assert!(matrix.multiply(&[1.0; 3], None, &mut [0.0; 1]).is_err());
        assert!(matrix.row_into(2, &mut [0.0; 3]).is_err());
    }
}

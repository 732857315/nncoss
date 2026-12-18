//! 单独的 INT8 矩阵乘向量（f32 激活），用于测速与示例。

use std::sync::Mutex;

use crate::{Buffer, Error, Gpu, Pipeline, Q8_MATVEC_F32, Result, bytes_of};

/// 显存中的 INT8 分块矩阵（每 64 个元素一块），用于 y = W·x。
pub struct Q8Matvec<'a> {
    gpu: &'a Gpu,
    pipeline: Pipeline,
    codes: Buffer,
    descales: Buffer,
    input: Buffer,
    output: Buffer,
    params: Buffer,
    run_lock: Mutex<()>,
    rows: usize,
    columns: usize,
}

impl<'a> Q8Matvec<'a> {
    /// `codes` 为 rows × columns 个 int8（行优先），`descales` 为 rows × columns/64 个还原系数。
    /// columns 必须是 64 的倍数且不超过 1024。
    pub fn new(
        gpu: &'a Gpu,
        rows: usize,
        columns: usize,
        codes: &[i8],
        descales: &[f32],
    ) -> Result<Self> {
        if rows == 0 || columns == 0 || !columns.is_multiple_of(64) || columns > 1024 {
            return Err(Error(format!("不支持的形状 {rows}×{columns}")));
        }
        if codes.len() != rows * columns || descales.len() != rows * columns / 64 {
            return Err(Error("码或还原系数的个数与形状不符".into()));
        }
        let codes_bytes: Vec<u8> = codes.iter().map(|code| *code as u8).collect();
        Ok(Q8Matvec {
            gpu,
            pipeline: gpu.pipeline(Q8_MATVEC_F32)?,
            codes: gpu.upload(&codes_bytes)?,
            descales: gpu.upload(bytes_of(descales))?,
            input: gpu.host_buffer(columns * 4)?,
            output: gpu.buffer(rows * 4)?,
            params: gpu.upload(bytes_of(&[rows as u32, columns as u32]))?,
            run_lock: Mutex::new(()),
            rows,
            columns,
        })
    }

    /// y = W·x。
    pub fn run(&self, x: &[f32]) -> Result<Vec<f32>> {
        assert_eq!(x.len(), self.columns, "x 的长度与列数不同");
        let _guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `run_lock` 保证 `input` 在写入与本次 GPU 提交期间无并发访问。
        unsafe { self.input.write_shared(0, bytes_of(x)) };
        self.time(1)?;
        let bytes = self.gpu.download(&self.output)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect())
    }

    /// 用当前输入重复计算 `repeat` 次，返回每次的平均秒数。
    pub fn time(&self, repeat: u32) -> Result<f64> {
        let buffers = [
            &self.codes,
            &self.descales,
            &self.input,
            &self.output,
            &self.params,
        ];
        let groups = (self.rows as u32).div_ceil(8);
        self.gpu
            .dispatch(&self.pipeline, &buffers, [groups, 1, 1], repeat)
    }

    /// 每次计算要读的权重字节数。
    pub fn weight_bytes(&self) -> usize {
        self.rows * self.columns + self.rows * self.columns / 64 * 4
    }
}

/// 与 `q8_matvec` 内核完全相同的运算顺序（每行 64 个 lane 各自累加，再按 lane 顺序求和），
/// 用来逐位核对 GPU 的结果。
pub fn q8_matvec_reference(
    codes: &[i8],
    descales: &[f32],
    x: &[f32],
    rows: usize,
    columns: usize,
) -> Vec<f32> {
    let blocks = columns / 64;
    (0..rows)
        .map(|row| {
            let mut total = 0.0f32;
            for lane in 0..64 {
                let mut partial = 0.0f32;
                let mut word = lane;
                while word < columns / 4 {
                    let column = word * 4;
                    let code = |k: usize| codes[row * columns + column + k] as f32;
                    let dot = code(0) * x[column]
                        + code(1) * x[column + 1]
                        + code(2) * x[column + 2]
                        + code(3) * x[column + 3];
                    partial += dot * descales[row * blocks + word / 16];
                    word += 64;
                }
                total += partial;
            }
            total
        })
        .collect()
}

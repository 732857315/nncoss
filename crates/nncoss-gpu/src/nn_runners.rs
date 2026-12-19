/// 将 `Q4Matrix` 的 `rows` 行区间改排为 64 行一块的 GPU 布局（供 `MATVEC_Q4_LOADED` 与 `GEMM_Q4` 共用）。
pub(crate) fn pack_q4_rows(
    matrix: &nncoss_core::Q4Matrix,
    rows: std::ops::Range<usize>,
) -> (Vec<u8>, Vec<u8>, usize) {
    let count = rows.len();
    let groups = matrix.groups();
    let padded = count.div_ceil(Q4_BLOCK_ROWS) * Q4_BLOCK_ROWS;
    let n_blocks = padded / Q4_BLOCK_ROWS;
    let items = n_blocks * groups;
    let mut nibbles = vec![0x88u8; items * Q4_BLOCK_ROWS * 16];
    let mut meta = vec![0u8; (items * Q4_BLOCK_ROWS).next_multiple_of(4)];
    let mut scales = vec![0.0f32; padded];
    let nib_ptr = nncoss_core::pool::SharedPtr(nibbles.as_mut_ptr());
    let meta_ptr = nncoss_core::pool::SharedPtr(meta.as_mut_ptr());
    let scale_ptr = nncoss_core::pool::SharedPtr(scales.as_mut_ptr());
    let run_block = |block: usize| {
        let base_local = block * Q4_BLOCK_ROWS;
        let end_local = (base_local + Q4_BLOCK_ROWS).min(count);
        for local_row in base_local..end_local {
            let src_row = rows.start + local_row;
            let slot = local_row - base_local;
            let (row_codes, row_nibbles) = (matrix.row_codes(src_row), matrix.row_nibbles(src_row));
            for group in 0..groups {
                let item = block * groups + group;
                let target = (item * Q4_BLOCK_ROWS + slot) * 16;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row_nibbles[group * 16..].as_ptr(),
                        nib_ptr.get().add(target),
                        16,
                    );
                    *meta_ptr.get().add(item * Q4_BLOCK_ROWS + slot) = row_codes[group];
                }
            }
            unsafe {
                *scale_ptr.get().add(local_row) = matrix.row_scale(src_row);
            }
        }
    };
    if n_blocks >= 4 && count * groups >= 2048 {
        nncoss_core::pool::parallel_for(n_blocks, &run_block);
    } else {
        for block in 0..n_blocks {
            run_block(block);
        }
    }
    let scale_offset = meta.len() / 4;
    meta.extend_from_slice(bytes_of(&scales));
    (nibbles, meta, scale_offset)
}

/// 预录制单 token GPU 运行器复用的激活量化临时缓冲（受 `Mutex` 保护，零逐 token 堆分配）。
#[derive(Default)]
struct RunnerScratch {
    act: nncoss_core::q8::Activation8,
    values: Vec<f32>,
    sums: Vec<f32>,
}

/// 异步在途 GPU 执行句柄（RAII）：持有运行器锁并在 `collect` 或提前 `Drop` 时确保栅栏完成，
/// 从类型系统杜绝命令缓冲并发重用，同时允许调用方在 `launch_async` 与 `collect` 之间满载执行 CPU 计算。
pub struct PendingGpu<'a> {
    gpu: &'a Gpu,
    recording: &'a Recording,
    output_host: &'a Buffer,
    out_len: usize,
    _guard: std::sync::MutexGuard<'a, RunnerScratch>,
    finished: bool,
}

impl PendingGpu<'_> {
    /// 等待 GPU 完成并将结果读入 `dst`（长度须等于运行器输出行数）。
    pub fn collect(mut self, dst: &mut [f32]) -> Result<()> {
        assert_eq!(dst.len(), self.out_len, "PendingGpu::collect 输出长度不符");
        self.gpu.wait(self.recording)?;
        self.finished = true;
        self.output_host.read_f32(0, dst);
        Ok(())
    }
}

impl Drop for PendingGpu<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.gpu.wait(self.recording);
        }
    }
}

enum MatvecInputKind {
    Q4 {
        x_host: Buffer,
    },
    Q8 {
        block: usize,
        values_host: Buffer,
        scales_host: Buffer,
    },
}

/// 预录制单 token GPU 矩阵乘向量运行器（支持 `Q4` 与 `Q8(32|64)`，零逐 token 录制与分配开销）。
///
/// 专为 CPU + GPU 协同设计：一次 `launch_async` 仅写几 KiB 主机映射缓冲并提交预录制命令缓冲
/// （约数十微秒），随后 CPU 可立即满核并行计算另一半行或另一路投影，最后 `collect` 取回结果。
pub struct GpuMatvecRunner {
    gpu: Gpu,
    rows: usize,
    columns: usize,
    input: MatvecInputKind,
    output_host: Buffer,
    recording: Recording,
    /// 保持录制命令引用的常驻显存资源存活。
    _resources: Vec<Buffer>,
    _pipelines: Vec<Arc<Pipeline>>,
    scratch: Mutex<RunnerScratch>,
}

impl GpuMatvecRunner {
    /// 为 `Q4Matrix` 的 `rows` 行区间构造预录制异步 GPU 运行器（`QUANTIZE_ROWS_Q4 + MATVEC_Q4_LOADED`）。
    pub fn from_q4_rows(
        gpu: &Gpu,
        matrix: &nncoss_core::Q4Matrix,
        rows: std::ops::Range<usize>,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let count = rows.len();
        let columns = matrix.columns;
        let groups = matrix.groups();
        let row_blocks = count.div_ceil(Q4_BLOCK_ROWS);
        if count == 0 || columns == 0 || groups > 192 || row_blocks > MAX_GROUPS {
            return Err(Error("GpuMatvecRunner(Q4)：维度超出预编译内核范围".into()));
        }
        let (nibbles_bytes, meta_bytes, scale_offset) = pack_q4_rows(matrix, rows.clone());
        let (nibbles, meta) = gpu.upload_pair(&nibbles_bytes, &meta_bytes)?;
        let x_host = gpu.host_buffer(columns * 4)?;
        let x_dev = gpu.buffer(columns * 4)?;
        let words_dev = gpu.buffer(groups * 8 * 4)?;
        let scales_dev = gpu.buffer(groups * 4)?;
        let out_dev = gpu.buffer(count * 4)?;
        let output_host = gpu.readback_buffer(count * 4)?;
        let dummy = gpu.zeroed(16)?;
        let bias_buf = match bias {
            Some(b) => Some(gpu.upload(bytes_of(&b[rows]))?),
            None => None,
        };
        let q_params = gpu.upload(bytes_of(&[columns as u32, groups as u32, columns as u32]))?;
        let mv_params = gpu.upload(bytes_of(&[
            count as u32,
            scale_offset as u32,
            groups as u32,
            5u32,
            u32::from(bias_buf.is_some()),
            columns as u32,
            0,
            0,
            0,
        ]))?;
        let p_quant = gpu.cached_pipeline(QUANTIZE_ROWS_Q4)?;
        let p_mv = gpu.cached_pipeline(if gpu.integer_dot() {
            MATVEC_Q4_LOADED_DOT
        } else {
            MATVEC_Q4_LOADED
        })?;
        let bias_ref = bias_buf.as_ref().unwrap_or(&dummy);
        let recording = gpu.record(2, |r| {
            r.copy(&x_host, &x_dev, columns * 4);
            r.dispatch(
                &p_quant,
                &[&x_dev, &words_dev, &scales_dev, &q_params],
                [groups.div_ceil(64) as u32, 1, 1],
            )?;
            r.dispatch(
                &p_mv,
                &[
                    &nibbles,
                    &meta,
                    &words_dev,
                    &scales_dev,
                    &out_dev,
                    bias_ref,
                    &mv_params,
                    &dummy,
                ],
                [row_blocks as u32, 1, 1],
            )?;
            r.copy(&out_dev, &output_host, count * 4);
            Ok(())
        })?;
        let mut resources = vec![
            nibbles, meta, x_dev, words_dev, scales_dev, out_dev, dummy, q_params, mv_params,
        ];
        if let Some(b) = bias_buf {
            resources.push(b);
        }
        Ok(Self {
            gpu: gpu.clone(),
            rows: count,
            columns,
            input: MatvecInputKind::Q4 { x_host },
            output_host,
            recording,
            _resources: resources,
            _pipelines: vec![p_quant, p_mv],
            scratch: Mutex::new(RunnerScratch::default()),
        })
    }

    /// 为 `Q8Matrix` 的 `rows` 行区间构造预录制异步 GPU 运行器（`MATVEC_LOADED32/64`，与 CPU 逐位一致）。
    pub fn from_q8_rows(
        gpu: &Gpu,
        matrix: &nncoss_core::Q8Matrix,
        rows: std::ops::Range<usize>,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let count = rows.len();
        let columns = matrix.columns;
        let block = matrix.block();
        let blocks = matrix.blocks();
        let width = blocks * block;
        let (all_codes, all_descales) = matrix.row_major();
        let slice_codes = &all_codes[rows.start * width..rows.end * width];
        let slice_descales = &all_descales[rows.start * blocks..rows.end * blocks];
        let slice_bias = bias.map(|b| &b[rows]);
        Self::from_q8_raw(
            gpu,
            slice_codes,
            slice_descales,
            count,
            columns,
            block,
            slice_bias,
        )
    }

    /// 由行主序 INT8 `(codes, descales)` 构造预录制异步 GPU 运行器（支持 `GgufMatrix` 实时无损转 `Q8(32)`）。
    pub fn from_q8_raw(
        gpu: &Gpu,
        codes: &[i8],
        descales: &[f32],
        rows: usize,
        columns: usize,
        block: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        if rows == 0 || columns == 0 || (block != 32 && block != 64) {
            return Err(Error("GpuMatvecRunner(Q8)：维度或块长不受支持".into()));
        }
        let blocks = columns.div_ceil(block);
        let width = blocks * block;
        let group_rows = crate::llm::rows_per_group(blocks);
        if group_rows * blocks > 2048 || width > 6144 {
            return Err(Error("GpuMatvecRunner(Q8)：列宽超出预编译内核上限".into()));
        }
        let padded_rows = rows.div_ceil(group_rows) * group_rows;
        let row_shift = group_rows.trailing_zeros();
        let groups_x = padded_rows >> row_shift;
        if groups_x > MAX_GROUPS {
            return Err(Error("GpuMatvecRunner(Q8)：行数超出最大网格限制".into()));
        }
        let (tiled_codes, tiled_descales) =
            crate::llm::tile_int8_raw(codes, descales, rows, width, block, group_rows);
        let (codes_dev, descales_dev) = gpu.upload_pair(&tiled_codes, bytes_of(&tiled_descales))?;
        let values_host = gpu.host_buffer(width * 4)?;
        let scales_host = gpu.host_buffer(blocks * 4)?;
        let values_dev = gpu.buffer(width * 4)?;
        let scales_dev = gpu.buffer(blocks * 4)?;
        let out_dev = gpu.buffer(rows * 4)?;
        let output_host = gpu.readback_buffer(rows * 4)?;
        let dummy = gpu.zeroed(16)?;
        let bias_buf = match bias {
            Some(b) => Some(gpu.upload(bytes_of(b))?),
            None => None,
        };
        let mv_params = gpu.upload(bytes_of(&[
            rows as u32,
            row_shift,
            blocks as u32,
            block.trailing_zeros(),
            u32::from(bias_buf.is_some()),
            columns as u32,
            0,
            0,
            0,
        ]))?;
        let kernel = match (block, gpu.integer_dot()) {
            (32, true) => MATVEC_LOADED32_DOT,
            (32, false) => MATVEC_LOADED32,
            (64, true) => MATVEC_LOADED_DOT,
            _ => MATVEC_LOADED,
        };
        let p_mv = gpu.cached_pipeline(kernel)?;
        let bias_ref = bias_buf.as_ref().unwrap_or(&dummy);
        let recording = gpu.record(1, |r| {
            r.copy(&values_host, &values_dev, width * 4);
            r.copy(&scales_host, &scales_dev, blocks * 4);
            r.dispatch(
                &p_mv,
                &[
                    &codes_dev,
                    &descales_dev,
                    &values_dev,
                    &scales_dev,
                    &out_dev,
                    bias_ref,
                    &mv_params,
                    &dummy,
                ],
                [groups_x as u32, 1, 1],
            )?;
            r.copy(&out_dev, &output_host, rows * 4);
            Ok(())
        })?;
        let mut resources = vec![
            codes_dev,
            descales_dev,
            values_dev,
            scales_dev,
            out_dev,
            dummy,
            mv_params,
        ];
        if let Some(b) = bias_buf {
            resources.push(b);
        }
        Ok(Self {
            gpu: gpu.clone(),
            rows,
            columns,
            input: MatvecInputKind::Q8 {
                block,
                values_host,
                scales_host,
            },
            output_host,
            recording,
            _resources: resources,
            _pipelines: vec![p_mv],
            scratch: Mutex::new(RunnerScratch {
                act: nncoss_core::q8::Activation8::default(),
                values: Vec::with_capacity(width),
                sums: Vec::with_capacity(blocks),
            }),
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    /// 非阻塞提交单 token GPU 矩阵乘向量，返回 RAII [`PendingGpu`] 句柄。
    pub fn launch_async(&self, x: &[f32]) -> Result<PendingGpu<'_>> {
        assert_eq!(x.len(), self.columns, "GpuMatvecRunner 输入列数不符");
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        match &self.input {
            MatvecInputKind::Q4 { x_host } => {
                // SAFETY: `guard` 锁定 `scratch`，在本次异步提交完成前独占 `x_host`。
                unsafe { x_host.write_shared(0, bytes_of(x)) };
            }
            MatvecInputKind::Q8 {
                block,
                values_host,
                scales_host,
                ..
            } => {
                let s = &mut *guard;
                s.act.quantize(x, *block);
                s.values.clear();
                s.sums.clear();
                s.act.write_codes_f32(&mut s.values, &mut s.sums);
                // SAFETY: `guard` 锁定 `scratch`，在本次异步提交完成前独占输入暂存缓冲。
                unsafe {
                    values_host.write_shared(0, bytes_of(&s.values));
                    scales_host.write_shared(0, bytes_of(s.act.descales()));
                }
            }
        }
        self.gpu.submit_async(&self.recording)?;
        Ok(PendingGpu {
            gpu: &self.gpu,
            recording: &self.recording,
            output_host: &self.output_host,
            out_len: self.rows,
            _guard: guard,
            finished: false,
        })
    }
}

/// 预录制单 token GPU SwiGLU MLP 运行器（`MATVEC_LOADED32(gate+up) → SWIGLU_ROWS → MATVEC_LOADED32(down)`）。
///
/// 仅需一次非阻塞 `launch_async`，即可在 AMD 独显上独立完成整层 `SharedExpert`（含 SwiGLU 与中间激活量化），
/// 令 6 核 CPU 同时满载计算 8 个路由专家，彻底隐藏共享专家延迟。
pub struct GpuSwiGluRunner {
    gpu: Gpu,
    hidden: usize,
    block: usize,
    values_host: Buffer,
    scales_host: Buffer,
    output_host: Buffer,
    recording: Recording,
    _resources: Vec<Buffer>,
    _pipelines: Vec<Arc<Pipeline>>,
    scratch: Mutex<RunnerScratch>,
}

impl GpuSwiGluRunner {
    /// 由行主序 INT8（块长 32 或 64）的拼接 `gate_up`（`[2*intermediate][hidden]`）与 `down`（`[hidden][intermediate]`）
    /// 构造预录制异步 GPU SwiGLU 运行器。
    #[allow(clippy::too_many_arguments)]
    pub fn from_q8_raw(
        gpu: &Gpu,
        gate_up_codes: &[i8],
        gate_up_descales: &[f32],
        down_codes: &[i8],
        down_descales: &[f32],
        hidden: usize,
        intermediate: usize,
        block: usize,
    ) -> Result<Self> {
        if hidden == 0 || intermediate == 0 || (block != 32 && block != 64) {
            return Err(Error("GpuSwiGluRunner：维度或块长不受支持".into()));
        }
        let blocks_h = hidden.div_ceil(block);
        let width_h = blocks_h * block;
        let blocks_i = intermediate.div_ceil(block);
        let width_i = blocks_i * block;
        let gu_group_rows = crate::llm::rows_per_group(blocks_h);
        let dn_group_rows = crate::llm::rows_per_group(blocks_i);
        if gu_group_rows * blocks_h > 2048
            || dn_group_rows * blocks_i > 2048
            || width_h > 6144
            || width_i > 6144
        {
            return Err(Error("GpuSwiGluRunner：维度超出预编译内核上限".into()));
        }
        let gu_rows = 2 * intermediate;
        let (gu_tiled, gu_desc) = crate::llm::tile_int8_raw(
            gate_up_codes,
            gate_up_descales,
            gu_rows,
            width_h,
            block,
            gu_group_rows,
        );
        let (dn_tiled, dn_desc) = crate::llm::tile_int8_raw(
            down_codes,
            down_descales,
            hidden,
            width_i,
            block,
            dn_group_rows,
        );
        let (gu_codes_dev, gu_desc_dev) = gpu.upload_pair(&gu_tiled, bytes_of(&gu_desc))?;
        let (dn_codes_dev, dn_desc_dev) = gpu.upload_pair(&dn_tiled, bytes_of(&dn_desc))?;

        let values_host = gpu.host_buffer(width_h * 4)?;
        let scales_host = gpu.host_buffer(blocks_h * 4)?;
        let values_dev = gpu.buffer(width_h * 4)?;
        let scales_dev = gpu.buffer(blocks_h * 4)?;
        let gate_up_dev = gpu.buffer(gu_rows * 4)?;
        let mid_values_dev = gpu.buffer(width_i * 4)?;
        let mid_sums_dev = gpu.buffer(blocks_i * 4)?;
        let mid_scales_dev = gpu.buffer(blocks_i * 4)?;
        let out_dev = gpu.buffer(hidden * 4)?;
        let output_host = gpu.readback_buffer(hidden * 4)?;
        let dummy = gpu.zeroed(16)?;

        let block_shift = block.trailing_zeros();
        let gu_row_shift = gu_group_rows.trailing_zeros();
        let dn_row_shift = dn_group_rows.trailing_zeros();
        let gu_groups = (gu_rows.div_ceil(gu_group_rows) * gu_group_rows) >> gu_row_shift;
        let dn_groups = (hidden.div_ceil(dn_group_rows) * dn_group_rows) >> dn_row_shift;

        let gu_params = gpu.upload(bytes_of(&[
            gu_rows as u32,
            gu_row_shift,
            blocks_h as u32,
            block_shift,
            0,
            hidden as u32,
            0,
            0,
            0,
        ]))?;
        let swiglu_params = gpu.upload(bytes_of(&[
            intermediate as u32,
            0,
            block_shift,
            width_i as u32,
        ]))?;
        let dn_params = gpu.upload(bytes_of(&[
            hidden as u32,
            dn_row_shift,
            blocks_i as u32,
            block_shift,
            0,
            intermediate as u32,
            0,
            0,
            0,
        ]))?;

        let mv_kernel = match (block, gpu.integer_dot()) {
            (32, true) => MATVEC_LOADED32_DOT,
            (32, false) => MATVEC_LOADED32,
            (64, true) => MATVEC_LOADED_DOT,
            _ => MATVEC_LOADED,
        };
        let p_mv = gpu.cached_pipeline(mv_kernel)?;
        let p_swiglu = gpu.cached_pipeline(SWIGLU_ROWS)?;
        let recording = gpu.record(3, |r| {
            r.copy(&values_host, &values_dev, width_h * 4);
            r.copy(&scales_host, &scales_dev, blocks_h * 4);
            r.dispatch(
                &p_mv,
                &[
                    &gu_codes_dev,
                    &gu_desc_dev,
                    &values_dev,
                    &scales_dev,
                    &gate_up_dev,
                    &dummy,
                    &gu_params,
                    &dummy,
                ],
                [gu_groups as u32, 1, 1],
            )?;
            r.dispatch(
                &p_swiglu,
                &[
                    &gate_up_dev,
                    &dummy,
                    &mid_values_dev,
                    &mid_sums_dev,
                    &mid_scales_dev,
                    &swiglu_params,
                ],
                [intermediate.div_ceil(64) as u32, 1, 1],
            )?;
            r.dispatch(
                &p_mv,
                &[
                    &dn_codes_dev,
                    &dn_desc_dev,
                    &mid_values_dev,
                    &mid_scales_dev,
                    &out_dev,
                    &dummy,
                    &dn_params,
                    &dummy,
                ],
                [dn_groups as u32, 1, 1],
            )?;
            r.copy(&out_dev, &output_host, hidden * 4);
            Ok(())
        })?;
        Ok(Self {
            gpu: gpu.clone(),
            hidden,
            block,
            values_host,
            scales_host,
            output_host,
            recording,
            _resources: vec![
                gu_codes_dev,
                gu_desc_dev,
                dn_codes_dev,
                dn_desc_dev,
                values_dev,
                scales_dev,
                gate_up_dev,
                mid_values_dev,
                mid_sums_dev,
                mid_scales_dev,
                out_dev,
                dummy,
                gu_params,
                swiglu_params,
                dn_params,
            ],
            _pipelines: vec![p_mv, p_swiglu],
            scratch: Mutex::new(RunnerScratch {
                act: nncoss_core::q8::Activation8::default(),
                values: Vec::with_capacity(width_h),
                sums: Vec::with_capacity(blocks_h),
            }),
        })
    }

    /// 非阻塞提交单 token GPU SwiGLU 计算，返回 RAII [`PendingGpu`] 句柄。
    pub fn launch_async(&self, x: &[f32]) -> Result<PendingGpu<'_>> {
        assert_eq!(x.len(), self.hidden, "GpuSwiGluRunner 输入长度不符");
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut *guard;
        s.act.quantize(x, self.block);
        s.values.clear();
        s.sums.clear();
        s.act.write_codes_f32(&mut s.values, &mut s.sums);
        // SAFETY: `guard` 锁定 `scratch`，在本次异步提交完成前独占输入暂存缓冲。
        unsafe {
            self.values_host.write_shared(0, bytes_of(&s.values));
            self.scales_host.write_shared(0, bytes_of(s.act.descales()));
        }
        self.gpu.submit_async(&self.recording)?;
        Ok(PendingGpu {
            gpu: &self.gpu,
            recording: &self.recording,
            output_host: &self.output_host,
            out_len: self.hidden,
            _guard: guard,
            finished: false,
        })
    }
}

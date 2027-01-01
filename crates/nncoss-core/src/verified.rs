//! 形式化可信微核的跨平台零 `unsafe` Rust 镜像（权威 Rattle 源码位于 `verified/`）。
//!
//! 对应关系（由 `tools/check_verified_kernels.py` 纳入 CI 自动核对）：
//! - `verified/nncoss-spec-latch/src/lib.rt`（+ `specs/Lib.antt` + Bazel）：
//!   - [`LatchPolicyBp`] / [`LatchKernelState`] / [`step_latch`] / [`merge_archived_latch`]：
//!     不可逆缺陷/异常锁存单调状态机（`BadLocked` 终态永不回退，`latched_at_frame` 与 `degraded_from_good` 永不篡改）；
//!   - [`RecoveryRing`] / [`commit_generation`] / [`rollback_to_safe_point`]：
//!     自治进化宕机复原锚点环（`anchor_id` 永不可变，`champion_score_bp` 单调非减，故障回滚必落安全点）。
//! - `verified/nncoss-spec-pkg/src/lib.rt`（+ `specs/Lib.antt` + Bazel）：
//!   - [`checked_align_up`] / [`validate_span`] / [`validate_tensor_bytes`]：
//!     `.nncoss` / GGUF 二进制头与张量区间的无溢出、防越界、防 OOM 预算穿透校验。
//!
//! 本模块全程零 `unsafe`、零外部依赖、零 panic，同时附带 `#[cfg(kani)]` 有界模型检测证明钩子。

pub const PHASE_PENDING: u8 = 0;
pub const PHASE_GOOD: u8 = 1;
pub const PHASE_BAD_LOCKED: u8 = 2;
pub const BP_SCALE: u16 = 10_000;

/// 将 `[0.0, 1.0]` 浮点概率安全映射为 `0..=10_000` 定点万分比（对 `NaN`/`±inf`/负值全安全归零）。
#[inline]
pub fn prob_to_bp(p: f32) -> u16 {
    if !p.is_finite() || p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return BP_SCALE;
    }
    ((p * f32::from(BP_SCALE)).round() as u16).min(BP_SCALE)
}

/// 定点万分比（`0..=10_000`）不可逆锁存策略（对应 `verified/nncoss-spec-latch/src/lib.rt`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatchPolicyBp {
    pub bad_threshold_bp: u16,
    pub bad_instant_bp: u16,
    pub bad_confirm_frames: u32,
    pub good_confirm_frames: u32,
}

/// 不可逆缺陷锁存内核态（零浮点、零 NaN、零堆分配）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatchKernelState {
    pub phase: u8,
    pub good_streak: u32,
    pub bad_streak: u32,
    pub confirm_frames: u32,
    pub peak_bad_bp: u16,
    pub latched_at_frame: u64,
    pub degraded_from_good: bool,
}

impl LatchKernelState {
    pub const fn is_bad_locked(self) -> bool {
        self.phase == PHASE_BAD_LOCKED
    }

    pub const fn is_good(self) -> bool {
        self.phase == PHASE_GOOD
    }
}

pub const fn latch_new() -> LatchKernelState {
    LatchKernelState {
        phase: PHASE_PENDING,
        good_streak: 0,
        bad_streak: 0,
        confirm_frames: 0,
        peak_bad_bp: 0,
        latched_at_frame: 0,
        degraded_from_good: false,
    }
}

/// 单步吸收一帧质量观测；严格保持 `PHASE_BAD_LOCKED` 单调不可逆不变量。
pub fn step_latch(
    state: LatchKernelState,
    frame_index: u64,
    bad_bp: u16,
    max_defect_bp: u16,
    policy: LatchPolicyBp,
) -> LatchKernelState {
    let bad_bp = bad_bp.min(BP_SCALE);
    let max_defect_bp = max_defect_bp.min(BP_SCALE);
    let state_peak = state.peak_bad_bp.min(BP_SCALE);
    let bad_confirm = policy.bad_confirm_frames.max(1);
    let good_confirm = policy.good_confirm_frames.max(1);
    let instant_bad = bad_bp >= policy.bad_instant_bp || max_defect_bp >= policy.bad_instant_bp;
    let is_bad_frame = bad_bp >= policy.bad_threshold_bp || instant_bad;

    if state.phase == PHASE_BAD_LOCKED {
        let next_peak = if bad_bp > state_peak {
            bad_bp
        } else {
            state_peak
        };
        return LatchKernelState {
            phase: PHASE_BAD_LOCKED,
            good_streak: state.good_streak,
            bad_streak: state.bad_streak,
            confirm_frames: state.confirm_frames,
            peak_bad_bp: next_peak,
            latched_at_frame: state.latched_at_frame,
            degraded_from_good: state.degraded_from_good,
        };
    }

    if state.phase == PHASE_GOOD {
        if is_bad_frame {
            let next_bad = state.bad_streak.saturating_add(1);
            if instant_bad || next_bad >= bad_confirm {
                return LatchKernelState {
                    phase: PHASE_BAD_LOCKED,
                    good_streak: state.good_streak,
                    bad_streak: next_bad,
                    confirm_frames: state.confirm_frames,
                    peak_bad_bp: bad_bp,
                    latched_at_frame: frame_index,
                    degraded_from_good: true,
                };
            }
            return LatchKernelState {
                phase: PHASE_GOOD,
                good_streak: state.good_streak,
                bad_streak: next_bad,
                confirm_frames: state.confirm_frames,
                peak_bad_bp: state_peak,
                latched_at_frame: state.latched_at_frame,
                degraded_from_good: false,
            };
        }
        return LatchKernelState {
            phase: PHASE_GOOD,
            good_streak: state.good_streak,
            bad_streak: 0,
            confirm_frames: state.confirm_frames.saturating_add(1),
            peak_bad_bp: state_peak,
            latched_at_frame: state.latched_at_frame,
            degraded_from_good: false,
        };
    }

    // PHASE_PENDING
    if is_bad_frame {
        let next_bad = state.bad_streak.saturating_add(1);
        if instant_bad || next_bad >= bad_confirm {
            return LatchKernelState {
                phase: PHASE_BAD_LOCKED,
                good_streak: 0,
                bad_streak: next_bad,
                confirm_frames: 0,
                peak_bad_bp: bad_bp,
                latched_at_frame: frame_index,
                degraded_from_good: false,
            };
        }
        return LatchKernelState {
            phase: PHASE_PENDING,
            good_streak: 0,
            bad_streak: next_bad,
            confirm_frames: 0,
            peak_bad_bp: bad_bp,
            latched_at_frame: 0,
            degraded_from_good: false,
        };
    }

    let next_good = state.good_streak.saturating_add(1);
    if next_good >= good_confirm {
        return LatchKernelState {
            phase: PHASE_GOOD,
            good_streak: next_good,
            bad_streak: 0,
            confirm_frames: next_good,
            peak_bad_bp: bad_bp,
            latched_at_frame: 0,
            degraded_from_good: false,
        };
    }
    LatchKernelState {
        phase: PHASE_PENDING,
        good_streak: next_good,
        bad_streak: 0,
        confirm_frames: 0,
        peak_bad_bp: bad_bp,
        latched_at_frame: 0,
        degraded_from_good: false,
    }
}

/// 跨图 Re-ID / 档案合并：只要任一侧为 `PHASE_BAD_LOCKED`，合并结果必然为 `PHASE_BAD_LOCKED`。
pub fn merge_archived_latch(
    live: LatchKernelState,
    archived: LatchKernelState,
) -> LatchKernelState {
    if live.phase == PHASE_BAD_LOCKED && archived.phase == PHASE_BAD_LOCKED {
        let peak = live.peak_bad_bp.max(archived.peak_bad_bp).min(BP_SCALE);
        let earliest = live.latched_at_frame.min(archived.latched_at_frame);
        return LatchKernelState {
            phase: PHASE_BAD_LOCKED,
            good_streak: live.good_streak,
            bad_streak: live.bad_streak,
            confirm_frames: live.confirm_frames,
            peak_bad_bp: peak,
            latched_at_frame: earliest,
            degraded_from_good: live.degraded_from_good || archived.degraded_from_good,
        };
    }
    if archived.phase == PHASE_BAD_LOCKED {
        return archived;
    }
    if live.phase == PHASE_BAD_LOCKED {
        return live;
    }
    if archived.phase == PHASE_GOOD && live.phase == PHASE_PENDING {
        return archived;
    }
    live
}

/// `nncoss-edit::evolve` 类人脑宕机复原锚点环内核态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryRing {
    pub anchor_id: u64,
    pub champion_id: u64,
    pub champion_score_bp: u32,
    pub active_id: u64,
    pub rollbacks: u32,
}

pub const fn recovery_new(anchor_id: u64, baseline_score_bp: u32) -> RecoveryRing {
    RecoveryRing {
        anchor_id,
        champion_id: anchor_id,
        champion_score_bp: baseline_score_bp,
        active_id: anchor_id,
        rollbacks: 0,
    }
}

pub const fn commit_generation(
    ring: RecoveryRing,
    candidate_id: u64,
    probes_ok: bool,
    candidate_score_bp: u32,
) -> RecoveryRing {
    if probes_ok && candidate_score_bp >= ring.champion_score_bp {
        RecoveryRing {
            anchor_id: ring.anchor_id,
            champion_id: candidate_id,
            champion_score_bp: candidate_score_bp,
            active_id: candidate_id,
            rollbacks: ring.rollbacks,
        }
    } else {
        RecoveryRing {
            anchor_id: ring.anchor_id,
            champion_id: ring.champion_id,
            champion_score_bp: ring.champion_score_bp,
            active_id: ring.champion_id,
            rollbacks: ring.rollbacks.saturating_add(1),
        }
    }
}

pub const fn rollback_to_safe_point(ring: RecoveryRing, champion_intact: bool) -> u64 {
    if champion_intact {
        ring.champion_id
    } else {
        ring.anchor_id
    }
}

// ---------------------------------------------------------------------------
// 二进制模型包与 GGUF 防溢出边界校验（对应 `verified/nncoss-spec-pkg/src/lib.rt`）
// ---------------------------------------------------------------------------

/// 无溢出向上对齐至 `align` 的倍数（`align == 0` 返回 `None`）。
pub const fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return None;
    }
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

/// 校验 `[offset, offset + len)` 严格落于 `[0, file_len]` 且未超出 `max_budget`（零 64 位溢出）。
pub const fn validate_span(offset: u64, len: u64, file_len: u64, max_budget: u64) -> bool {
    if len > max_budget {
        return false;
    }
    if offset > file_len {
        return false;
    }
    len <= file_len - offset
}

/// 校验量化分块张量的总字节数（`ceil(n_elements / block_elems) * block_bytes`），防溢出且受 `max_bytes` 约束。
pub const fn validate_tensor_bytes(
    n_elements: u64,
    block_elems: u64,
    block_bytes: u64,
    max_bytes: u64,
) -> Option<u64> {
    if block_elems == 0 || block_bytes == 0 {
        return None;
    }
    let blocks = n_elements.div_ceil(block_elems);
    let Some(total) = blocks.checked_mul(block_bytes) else {
        return None;
    };
    if total > max_bytes {
        return None;
    }
    Some(total)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn proof_bad_latch_is_strictly_monotonic() {
        let mut s: LatchKernelState = kani::any();
        s.phase = PHASE_BAD_LOCKED;
        kani::assume(s.peak_bad_bp <= BP_SCALE);
        let frame_index: u64 = kani::any();
        let bad_bp: u16 = kani::any();
        let max_def_bp: u16 = kani::any();
        let policy: LatchPolicyBp = kani::any();
        let next = step_latch(s, frame_index, bad_bp, max_def_bp, policy);
        assert!(next.phase == PHASE_BAD_LOCKED);
        assert!(next.latched_at_frame == s.latched_at_frame);
        assert!(next.degraded_from_good == s.degraded_from_good);
        assert!(next.peak_bad_bp >= s.peak_bad_bp);
    }

    #[kani::proof]
    fn proof_validate_span_prevents_u64_wraparound() {
        let offset: u64 = kani::any();
        let len: u64 = kani::any();
        let file_len: u64 = kani::any();
        let max_budget: u64 = kani::any();
        if validate_span(offset, len, file_len, max_budget) {
            assert!(len <= max_budget);
            assert!(offset.checked_add(len).is_some_and(|end| end <= file_len));
        }
    }

    #[kani::proof]
    fn proof_recovery_ring_anchor_immutable() {
        let ring: RecoveryRing = kani::any();
        let cand_id: u64 = kani::any();
        let ok: bool = kani::any();
        let score: u32 = kani::any();
        let next = commit_generation(ring, cand_id, ok, score);
        assert!(next.anchor_id == ring.anchor_id);
        assert!(next.champion_score_bp >= ring.champion_score_bp);
        let target = rollback_to_safe_point(next, kani::any());
        assert!(target == next.champion_id || target == next.anchor_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_latch_is_strictly_monotonic_across_exhaustive_sequences() {
        let policy = LatchPolicyBp {
            bad_threshold_bp: 5000,
            bad_instant_bp: 8500,
            bad_confirm_frames: 2,
            good_confirm_frames: 3,
        };
        let mut s = latch_new();
        // 3 帧完好 -> 确认好果
        for f in 1..=3 {
            s = step_latch(s, f, 1000, 500, policy);
        }
        assert_eq!(s.phase, PHASE_GOOD);
        assert!(!s.degraded_from_good);

        // 第 4 帧轻度坏果（未达 2 帧确认，仍为 Good），第 5 帧再次坏果 -> 永久锁存且标记由好变坏
        s = step_latch(s, 4, 6200, 6200, policy);
        assert_eq!(s.phase, PHASE_GOOD);
        s = step_latch(s, 5, 6500, 6500, policy);
        assert_eq!(s.phase, PHASE_BAD_LOCKED);
        assert!(s.degraded_from_good);
        assert_eq!(s.latched_at_frame, 5);
        assert_eq!(s.peak_bad_bp, 6500);

        // 连续 1,000 帧完美 0% 坏果观测：绝不回退！
        for f in 6..=1005 {
            s = step_latch(s, f, 0, 0, policy);
            assert_eq!(s.phase, PHASE_BAD_LOCKED);
            assert!(s.degraded_from_good);
            assert_eq!(s.latched_at_frame, 5);
            assert_eq!(s.peak_bad_bp, 6500);
        }

        // 更高坏果概率单调抬升峰值，但不篡改首锁帧
        s = step_latch(s, 1006, 9400, 9400, policy);
        assert_eq!(s.peak_bad_bp, 9400);
        assert_eq!(s.latched_at_frame, 5);
    }

    #[test]
    fn merge_archived_latch_always_preserves_bad_lock() {
        let good = LatchKernelState {
            phase: PHASE_GOOD,
            good_streak: 5,
            bad_streak: 0,
            confirm_frames: 5,
            peak_bad_bp: 800,
            latched_at_frame: 0,
            degraded_from_good: false,
        };
        let bad = LatchKernelState {
            phase: PHASE_BAD_LOCKED,
            good_streak: 3,
            bad_streak: 2,
            confirm_frames: 3,
            peak_bad_bp: 9100,
            latched_at_frame: 12,
            degraded_from_good: true,
        };
        assert_eq!(merge_archived_latch(good, bad), bad);
        assert_eq!(merge_archived_latch(bad, good), bad);
        let both = merge_archived_latch(
            bad,
            LatchKernelState {
                peak_bad_bp: 9800,
                latched_at_frame: 7,
                ..bad
            },
        );
        assert_eq!(both.phase, PHASE_BAD_LOCKED);
        assert_eq!(both.peak_bad_bp, 9800);
        assert_eq!(both.latched_at_frame, 7);
    }

    #[test]
    fn recovery_ring_preserves_anchor_and_monotonic_champion() {
        let mut ring = recovery_new(100, 6000);
        // 失败代触发回滚，回到 anchor
        ring = commit_generation(ring, 101, false, 9999);
        assert_eq!(ring.anchor_id, 100);
        assert_eq!(ring.champion_id, 100);
        assert_eq!(ring.active_id, 100);
        assert_eq!(ring.rollbacks, 1);

        // 更优代晋升冠军
        ring = commit_generation(ring, 102, true, 7500);
        assert_eq!(ring.anchor_id, 100);
        assert_eq!(ring.champion_id, 102);
        assert_eq!(ring.champion_score_bp, 7500);

        // 退化代被拒
        ring = commit_generation(ring, 103, true, 7200);
        assert_eq!(ring.champion_id, 102);
        assert_eq!(ring.active_id, 102);
        assert_eq!(rollback_to_safe_point(ring, true), 102);
        assert_eq!(rollback_to_safe_point(ring, false), 100);
    }

    #[test]
    fn pkg_bounds_reject_u64_overflow_and_budget_breaches() {
        assert!(!validate_span(u64::MAX - 4, 16, u64::MAX, u64::MAX));
        assert!(!validate_span(100, 50, 120, 1024));
        assert!(!validate_span(0, 200, 1000, 100));
        assert!(validate_span(100, 50, 150, 100));
        assert!(validate_span(0, 0, 0, 0));

        assert_eq!(checked_align_up(0, 4096), Some(0));
        assert_eq!(checked_align_up(1, 4096), Some(4096));
        assert_eq!(checked_align_up(u64::MAX, 4096), None);
        assert_eq!(checked_align_up(16, 0), None);

        assert_eq!(validate_tensor_bytes(256, 256, 144, 1024), Some(144));
        assert_eq!(validate_tensor_bytes(257, 256, 144, 1024), Some(288));
        assert_eq!(validate_tensor_bytes(u64::MAX, 1, 2, u64::MAX), None);
        assert_eq!(validate_tensor_bytes(1024, 0, 4, 1024), None);
        assert_eq!(prob_to_bp(f32::NAN), 0);
        assert_eq!(prob_to_bp(-0.5), 0);
        assert_eq!(prob_to_bp(0.85), 8500);
        assert_eq!(prob_to_bp(1.5), 10_000);
    }
}

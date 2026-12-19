//! 视觉质检模型配置：完全由 `config.json` 驱动网络通道、好果／坏果分类体系、物理密度
//! 先验与不可逆坏果锁存策略，不在网络结构里硬编码任何特定作物或缺陷名称。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// 模型类型标识（写入 `config.json` 的 `model_type`，供 `nncoss pack` 识别）。
pub const MODEL_TYPE: &str = "nncoss_vision";

/// 单果尺寸／理论重量分级规则（按最小等效横径或最小理论重量从高到低匹配）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SizeGradeRule {
    pub name: String,
    #[serde(default)]
    pub min_diameter_mm: f32,
    #[serde(default)]
    pub min_weight_g: f32,
}

/// 物理几何与理论重量先验参数。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PhysicalPrior {
    /// 满果平均密度（g/cm³）；鲜板栗饱满果典型值约 1.15–1.22。
    #[serde(default = "default_density")]
    pub density_g_cm3: f32,
    /// 三轴椭球体积修正系数 $K_v$（补偿板栗平底／果蒂非理想椭球几何，典型 0.90–0.96）。
    #[serde(default = "default_form_factor")]
    pub form_factor: f32,
    /// 单视角尚未观测到侧面厚度时的默认扁率 $\kappa = T / W$（典型 0.68–0.78）。
    #[serde(default = "default_flatness")]
    pub default_flatness: f32,
    /// 可选：按好果细分品种／类型覆盖密度（g/cm³）。
    #[serde(default)]
    pub subtype_density: BTreeMap<String, f32>,
    /// 可选：尺寸／重量分级表（按优先级从大到小排列）。
    #[serde(default)]
    pub size_grades: Vec<SizeGradeRule>,
}

fn default_density() -> f32 {
    1.18
}
fn default_form_factor() -> f32 {
    0.93
}
fn default_flatness() -> f32 {
    0.72
}

impl Default for PhysicalPrior {
    fn default() -> Self {
        Self {
            density_g_cm3: default_density(),
            form_factor: default_form_factor(),
            default_flatness: default_flatness(),
            subtype_density: BTreeMap::new(),
            size_grades: vec![
                SizeGradeRule {
                    name: "特大果".into(),
                    min_diameter_mm: 32.0,
                    min_weight_g: 14.0,
                },
                SizeGradeRule {
                    name: "大果".into(),
                    min_diameter_mm: 28.0,
                    min_weight_g: 10.0,
                },
                SizeGradeRule {
                    name: "中果".into(),
                    min_diameter_mm: 24.0,
                    min_weight_g: 7.0,
                },
                SizeGradeRule {
                    name: "小果".into(),
                    min_diameter_mm: 0.0,
                    min_weight_g: 0.0,
                },
            ],
        }
    }
}

/// 不可逆坏果锁存与跨帧确认策略。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatchPolicy {
    /// 坏果概率阈值（连续 `bad_confirm_frames` 帧达到即永久锁存为坏果）。
    #[serde(default = "default_bad_threshold")]
    pub bad_threshold: f32,
    /// 高危瞬时锁存阈值（单帧坏果概率达到即立即锁存为坏果）。
    #[serde(default = "default_bad_instant_threshold")]
    pub bad_instant_threshold: f32,
    /// 连续确认坏果所需帧数（防单帧运动模糊误杀）。
    #[serde(default = "default_bad_confirm_frames")]
    pub bad_confirm_frames: u32,
    /// 连续确认好果所需帧数。
    #[serde(default = "default_good_confirm_frames")]
    pub good_confirm_frames: u32,
    /// 多标签坏果细类激活阈值。
    #[serde(default = "default_defect_label_threshold")]
    pub defect_label_threshold: f32,
    /// Re-ID 跨中断／跨图重识别余弦相似度阈值。
    #[serde(default = "default_reid_threshold")]
    pub reid_threshold: f32,
    /// 跨帧／重识别允许的物理尺寸相对偏差上限（默认 ±28%）。
    #[serde(default = "default_size_tolerance")]
    pub size_tolerance: f32,
    /// 活跃轨迹短暂丢失容忍帧数，超出后转入持久档案供 Re-ID 复检。
    #[serde(default = "default_max_missed_frames")]
    pub max_missed_frames: u32,
}

fn default_bad_threshold() -> f32 {
    0.50
}
fn default_bad_instant_threshold() -> f32 {
    0.85
}
fn default_bad_confirm_frames() -> u32 {
    2
}
fn default_good_confirm_frames() -> u32 {
    3
}
fn default_defect_label_threshold() -> f32 {
    0.45
}
fn default_reid_threshold() -> f32 {
    0.78
}
fn default_size_tolerance() -> f32 {
    0.28
}
fn default_max_missed_frames() -> u32 {
    30
}

impl Default for LatchPolicy {
    fn default() -> Self {
        Self {
            bad_threshold: default_bad_threshold(),
            bad_instant_threshold: default_bad_instant_threshold(),
            bad_confirm_frames: default_bad_confirm_frames(),
            good_confirm_frames: default_good_confirm_frames(),
            defect_label_threshold: default_defect_label_threshold(),
            reid_threshold: default_reid_threshold(),
            size_tolerance: default_size_tolerance(),
            max_missed_frames: default_max_missed_frames(),
        }
    }
}

/// 统一多任务视觉质检模型配置（对应包内 `config.json`）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VisionConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_task_name")]
    pub task_name: String,
    /// 正方形 Letterbox 输入边长（需为 16 的倍数，默认 320）。
    #[serde(default = "default_input_size")]
    pub input_size: usize,
    /// 4 阶段主干网络输出通道 `[s1, s2, s3, s4]`（步长 2 / 4 / 8 / 16）。
    #[serde(default = "default_channels")]
    pub channels: [usize; 4],
    /// FPN 颈部与 RoI 质检头宽度。
    #[serde(default = "default_fpn_channels")]
    pub fpn_channels: usize,
    /// RoIAlign 池化空间网格边长（默认 5×5）。
    #[serde(default = "default_roi_size")]
    pub roi_size: usize,
    /// 可选内置二阶段原图高分裁剪精分类输入边长（0 关闭；如 96 表示从原图裁剪每个检出框并送入双池化分类网络）。
    #[serde(default)]
    pub crop_size: usize,
    /// Re-ID 神经外观嵌入维度（默认 64，L2 归一化）。
    #[serde(default = "default_embed_dim")]
    pub embed_dim: usize,
    /// 目标检测置信度阈值。
    #[serde(default = "default_score_threshold")]
    pub score_threshold: f32,
    /// NMS IoU 阈值。
    #[serde(default = "default_nms_iou")]
    pub nms_iou_threshold: f32,
    /// 好果细分类型（为空时退化为仅确认好坏；可填商品等级或植物学品种）。
    #[serde(default)]
    pub good_types: Vec<String>,
    /// 可选植物学品种列表（如迁西/罗田/泰山板栗；与 `good_types` 独立，需配套标注数据训练）。
    #[serde(default)]
    pub variety_types: Vec<String>,
    /// 坏果细分缺陷类型（多标签独立判定；为空时退化为仅确认好坏）。
    #[serde(default)]
    pub bad_types: Vec<String>,
    /// 尺寸／空间体积／理论重量物理先验。
    #[serde(default)]
    pub physical: PhysicalPrior,
    /// 持久锁定与不可逆坏果锁存策略。
    #[serde(default)]
    pub latch: LatchPolicy,
}

fn default_model_type() -> String {
    MODEL_TYPE.into()
}
fn default_task_name() -> String {
    "chestnut_quality".into()
}
fn default_input_size() -> usize {
    320
}
fn default_channels() -> [usize; 4] {
    [24, 48, 96, 128]
}
fn default_fpn_channels() -> usize {
    64
}
fn default_roi_size() -> usize {
    5
}
fn default_embed_dim() -> usize {
    64
}
fn default_score_threshold() -> f32 {
    0.45
}
fn default_nms_iou() -> f32 {
    0.45
}

impl VisionConfig {
    /// 中国板栗（*Castanea mollissima*）标准质检预设：
    /// 必选好／坏二分类 + 4 种好果形态／商品类型 + 6 种坏果多标签缺陷 + 体积与理论重量参数。
    pub fn chestnut_default() -> Self {
        Self {
            model_type: MODEL_TYPE.into(),
            task_name: "chestnut_quality".into(),
            input_size: 320,
            channels: [24, 48, 96, 128],
            fpn_channels: 64,
            roi_size: 5,
            crop_size: 0,
            embed_dim: 64,
            score_threshold: 0.45,
            nms_iou_threshold: 0.45,
            good_types: vec![
                "特大圆果".into(),
                "标准中果".into(),
                "小果".into(),
                "扁果".into(),
            ],
            variety_types: Vec::new(),
            bad_types: vec![
                "虫眼".into(),
                "霉变".into(),
                "裂口破损".into(),
                "干瘪空壳".into(),
                "发芽".into(),
                "黑斑畸形".into(),
            ],
            physical: PhysicalPrior::default(),
            latch: LatchPolicy::default(),
        }
    }

    /// 常见中国板栗植物学品种预设（仅定义类别标签，需使用对应品种实拍标注数据训练）。
    pub fn with_chestnut_cultivars(mut self) -> Self {
        self.variety_types = vec![
            "迁西板栗".into(),
            "罗田板栗".into(),
            "泰山板栗".into(),
            "镇安大板栗".into(),
            "宽城板栗".into(),
            "其他品种".into(),
        ];
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.model_type != MODEL_TYPE {
            return Err(format!(
                "不支持的视觉模型类型 {}（应为 {MODEL_TYPE}）",
                self.model_type
            ));
        }
        if self.input_size < 32 || self.input_size > 2048 || !self.input_size.is_multiple_of(16) {
            return Err(format!(
                "input_size={} 必须在 [32, 2048] 且是 16 的倍数",
                self.input_size
            ));
        }
        if self.channels.contains(&0)
            || self.channels.iter().any(|&c| c > 2048)
            || self.fpn_channels == 0
            || self.fpn_channels > 1024
            || self.roi_size == 0
            || self.roi_size > 64
        {
            return Err("视觉网络通道数或 roi_size 超出有效范围".into());
        }
        if self.crop_size != 0
            && (self.crop_size < 32 || self.crop_size > 256 || !self.crop_size.is_multiple_of(16))
        {
            return Err(format!(
                "crop_size={} 必须为 0 或 [32, 256] 内 16 的倍数",
                self.crop_size
            ));
        }
        if self.embed_dim == 0 || self.embed_dim > 2048 {
            return Err("embed_dim 必须在 [1, 2048] 内".into());
        }
        if !(0.0 < self.physical.density_g_cm3 && self.physical.density_g_cm3 < 10.0) {
            return Err("物理密度 density_g_cm3 必须在 (0, 10) g/cm³ 内".into());
        }
        if !(0.1..=1.5).contains(&self.physical.form_factor) {
            return Err("体积修正系数 form_factor 必须在 [0.1, 1.5] 内".into());
        }
        Ok(())
    }
}

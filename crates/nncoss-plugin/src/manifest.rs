//! 插件清单（`nncoss-plugin.json`）与零依赖 SemVer 解析／约束校验。

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::abi::NNCOSS_PLUGIN_ABI_V1;

/// 默认 WASM 插件内存上限（16 MiB）。
pub const DEFAULT_WASM_MAX_MEMORY_BYTES: usize = 16 * 1024 * 1024;
/// 默认 WASM 插件单次调用燃料上限（50M 指令单位）。
pub const DEFAULT_WASM_MAX_FUEL: u64 = 50_000_000;

/// 严格三段式语义化版本（`major.minor.patch`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl SemVer {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim().strip_prefix('v').unwrap_or(raw.trim());
        let parts: Vec<&str> = s.split('.').collect();
        if parts.len() != 3 {
            return Err(format!("无效版本号 '{raw}'：必须为 major.minor.patch"));
        }
        let major = parts[0]
            .parse::<u64>()
            .map_err(|_| format!("无效主版本号 '{raw}'"))?;
        let minor = parts[1]
            .parse::<u64>()
            .map_err(|_| format!("无效次版本号 '{raw}'"))?;
        let patch = parts[2]
            .parse::<u64>()
            .map_err(|_| format!("无效补丁版本号 '{raw}'"))?;
        Ok(Self {
            major,
            minor,
            patch,
        })
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// 语义化版本约束（支持 `*`、`^x.y.z`、`>=x.y.z`、`<=x.y.z`、`=x.y.z` 或逗号分隔的复合条件）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionReq {
    raw: String,
    clauses: Vec<VersionClause>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VersionClause {
    Any,
    Exact(SemVer),
    Gte(SemVer),
    Lt(SemVer),
    Lte(SemVer),
    Caret(SemVer),
}

impl VersionReq {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "*" {
            return Ok(Self {
                raw: "*".into(),
                clauses: vec![VersionClause::Any],
            });
        }
        let mut clauses = Vec::new();
        for part in trimmed.split(',') {
            let p = part.trim();
            if p.is_empty() || p == "*" {
                clauses.push(VersionClause::Any);
            } else if let Some(rest) = p.strip_prefix(">=") {
                clauses.push(VersionClause::Gte(SemVer::parse(rest)?));
            } else if let Some(rest) = p.strip_prefix("<=") {
                clauses.push(VersionClause::Lte(SemVer::parse(rest)?));
            } else if let Some(rest) = p.strip_prefix('<') {
                clauses.push(VersionClause::Lt(SemVer::parse(rest)?));
            } else if let Some(rest) = p.strip_prefix('^') {
                clauses.push(VersionClause::Caret(SemVer::parse(rest)?));
            } else if let Some(rest) = p.strip_prefix('=') {
                clauses.push(VersionClause::Exact(SemVer::parse(rest)?));
            } else {
                clauses.push(VersionClause::Exact(SemVer::parse(p)?));
            }
        }
        Ok(Self {
            raw: trimmed.into(),
            clauses,
        })
    }

    pub fn matches(&self, v: SemVer) -> bool {
        self.clauses.iter().all(|c| match *c {
            VersionClause::Any => true,
            VersionClause::Exact(req) => v == req,
            VersionClause::Gte(req) => v >= req,
            VersionClause::Lt(req) => v < req,
            VersionClause::Lte(req) => v <= req,
            VersionClause::Caret(req) => {
                if v < req {
                    return false;
                }
                if req.major > 0 {
                    v.major == req.major
                } else if req.minor > 0 {
                    v.major == 0 && v.minor == req.minor
                } else {
                    v == req
                }
            }
        })
    }

    pub fn as_str(&self) -> &str {
        &self.raw
    }
}

/// 插件形态：静态 Rust 内置、原生动态库（`.dll`/`.dylib`/`.so`）或 WASM 沙箱模块（`.wasm`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PluginKind {
    Static,
    Native,
    Wasm,
}

impl PluginKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Native => "native",
            Self::Wasm => "wasm",
        }
    }
}

/// 插件对外声明提供的能力（任务种类、自定义算子、格式适配器、后端等）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginProvides {
    #[serde(default)]
    pub tasks: Vec<String>,
    #[serde(default)]
    pub ops: Vec<String>,
    #[serde(default)]
    pub formats: Vec<String>,
    #[serde(default)]
    pub backends: Vec<String>,
}

/// WASM 插件沙箱资源上限。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmLimits {
    #[serde(default = "default_wasm_mem")]
    pub max_memory_bytes: usize,
    #[serde(default = "default_wasm_fuel")]
    pub max_fuel: u64,
}

fn default_wasm_mem() -> usize {
    DEFAULT_WASM_MAX_MEMORY_BYTES
}

fn default_wasm_fuel() -> u64 {
    DEFAULT_WASM_MAX_FUEL
}

impl Default for WasmLimits {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_WASM_MAX_MEMORY_BYTES,
            max_fuel: DEFAULT_WASM_MAX_FUEL,
        }
    }
}

/// 统一插件清单（`nncoss-plugin.json`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub abi_version: u32,
    pub kind: PluginKind,
    /// 相对插件目录的入口文件名（静态插件可为空）。
    #[serde(default)]
    pub entry: String,
    /// 入口产物 SHA-256（64 位小写十六进制；安装时若省略则由宿主自动计算并固化为受信任指纹）。
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// 依赖其他插件：`{ "<plugin_id>": "^1.0.0" }`。
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
    #[serde(default)]
    pub provides: PluginProvides,
    #[serde(default)]
    pub wasm_limits: WasmLimits,
}

/// 校验插件 ID 合法性：小写字母／数字开头，仅含 `a-z0-9._-`，不含路径分隔符。
pub fn validate_plugin_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > 64 {
        return Err(format!("插件 ID '{id}' 长度必须在 1..=64 之间"));
    }
    let mut chars = id.chars();
    let first = chars.next().unwrap_or_default();
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return Err(format!("插件 ID '{id}' 必须以小写字母或数字开头"));
    }
    if id.contains("..")
        || !id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
    {
        return Err(format!(
            "插件 ID '{id}' 仅允许小写字母、数字、'.'、'_'、'-' 且不能含 '..'"
        ));
    }
    Ok(())
}

/// 校验入口相对路径安全（禁止绝对路径与 `..` 目录遍历）。
pub fn validate_relative_entry(entry: &str) -> Result<(), String> {
    if entry.trim().is_empty() {
        return Err("外部插件的 entry 入口路径不能为空".into());
    }
    let path = Path::new(entry);
    if path.is_absolute() || entry.contains('\\') && entry.starts_with('\\') {
        return Err(format!("插件入口路径 '{entry}' 不能为绝对路径"));
    }
    for comp in path.components() {
        use std::path::Component;
        match comp {
            Component::Normal(_) => {}
            _ => return Err(format!("插件入口路径 '{entry}' 包含非法路径组件")),
        }
    }
    Ok(())
}

impl PluginManifest {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let manifest: Self =
            serde_json::from_str(raw).map_err(|e| format!("解析插件清单失败：{e}"))?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn semver(&self) -> Result<SemVer, String> {
        SemVer::parse(&self.version)
    }

    /// 全面校验清单字段、ABI 版本、依赖版本语法与路径安全性。
    pub fn validate(&self) -> Result<(), String> {
        validate_plugin_id(&self.id)?;
        if self.name.trim().is_empty() {
            return Err(format!("插件 '{}' 缺少 name", self.id));
        }
        let _ = self.semver()?;
        if self.abi_version != NNCOSS_PLUGIN_ABI_V1 {
            return Err(format!(
                "插件 '{}' 声明 ABI 版本 {}，与当前宿主版本 {NNCOSS_PLUGIN_ABI_V1} 不兼容",
                self.id, self.abi_version
            ));
        }
        if self.kind != PluginKind::Static {
            validate_relative_entry(&self.entry)?;
        }
        if !self.sha256.is_empty()
            && (self.sha256.len() != 64 || !self.sha256.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(format!("插件 '{}' 的 sha256 格式无效", self.id));
        }
        for (dep_id, req) in &self.dependencies {
            validate_plugin_id(dep_id)?;
            if dep_id == &self.id {
                return Err(format!("插件 '{}' 不能依赖自身", self.id));
            }
            VersionReq::parse(req)
                .map_err(|e| format!("插件 '{}' 依赖 '{dep_id}' 版本约束无效：{e}", self.id))?;
        }
        for t in &self.provides.tasks {
            if t.trim().is_empty() {
                return Err(format!("插件 '{}' 声明了空的任务种类名", self.id));
            }
        }
        for op in &self.provides.ops {
            if op.trim().is_empty() {
                return Err(format!("插件 '{}' 声明了空的自定义算子名", self.id));
            }
        }
        if self.wasm_limits.max_memory_bytes == 0 || self.wasm_limits.max_fuel == 0 {
            return Err(format!("插件 '{}' 的 wasm_limits 不能为 0", self.id));
        }
        Ok(())
    }
}

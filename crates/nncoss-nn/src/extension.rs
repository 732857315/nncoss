//! 版本化算子扩展接口与注册表（支持原生 Rust 与宿主回调扩展，CPU / GPU / WASM 同构）。
//!
//! 遵循 `AGENTS.md` 约定：每个扩展必须声明接口版本、输入输出约束、设备能力与支持平台。

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use crate::device::{Array, DeviceKind};

/// 当前扩展 ABI 版本。
pub const EXTENSION_API_VERSION: u32 = 1;

/// 扩展声明的元信息与约束。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpSpec {
    pub name: String,
    pub api_version: u32,
    pub min_inputs: usize,
    pub max_inputs: usize,
    pub outputs: usize,
    pub supported_devices: Vec<DeviceKind>,
    pub description: String,
}

/// 自定义算子执行回调。
pub trait CustomOp: Send + Sync {
    fn spec(&self) -> &OpSpec;
    fn run(&self, inputs: &[&Array], attrs_json: &str) -> Result<Vec<Array>, String>;
}

/// 线程安全的全局/实例扩展注册表。
#[derive(Default, Clone)]
pub struct ExtensionRegistry {
    ops: Arc<RwLock<BTreeMap<String, Arc<dyn CustomOp>>>>,
}

impl ExtensionRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, op: Arc<dyn CustomOp>) -> Result<(), String> {
        let spec = op.spec();
        if spec.api_version != EXTENSION_API_VERSION {
            return Err(format!(
                "扩展 {} 的接口版本 {} 与当前支持版本 {EXTENSION_API_VERSION} 不兼容",
                spec.name, spec.api_version
            ));
        }
        if spec.name.trim().is_empty() {
            return Err("扩展算子名不能为空".into());
        }
        if spec.max_inputs < spec.min_inputs {
            return Err(format!("扩展 {} 的输入数量范围无效", spec.name));
        }
        let mut guard = self.ops.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(spec.name.clone(), op);
        Ok(())
    }

    /// 按调用时使用的注册名查询，不复制所有算子的元数据。
    pub fn contains(&self, name: &str) -> bool {
        let guard = self.ops.read().unwrap_or_else(|e| e.into_inner());
        guard.contains_key(name)
    }

    pub fn list(&self) -> Vec<OpSpec> {
        let guard = self.ops.read().unwrap_or_else(|e| e.into_inner());
        guard.values().map(|op| op.spec().clone()).collect()
    }

    pub fn invoke(
        &self,
        name: &str,
        inputs: &[&Array],
        attrs_json: &str,
    ) -> Result<Vec<Array>, String> {
        let op = {
            let guard = self.ops.read().unwrap_or_else(|e| e.into_inner());
            guard
                .get(name)
                .cloned()
                .ok_or_else(|| format!("未注册的扩展算子：{name}"))?
        };
        let spec = op.spec();
        if inputs.len() < spec.min_inputs || inputs.len() > spec.max_inputs {
            return Err(format!(
                "扩展 {} 期望 {}..={} 个输入，实际收到 {}",
                spec.name,
                spec.min_inputs,
                spec.max_inputs,
                inputs.len()
            ));
        }
        for input in inputs {
            let kind = match input {
                Array::Host(_) => DeviceKind::Cpu,
                #[cfg(nncoss_gpu)]
                Array::Gpu(_) => DeviceKind::Gpu,
            };
            if !spec.supported_devices.contains(&kind) {
                return Err(format!("扩展 {} 不支持设备 {kind:?}", spec.name));
            }
        }
        let out = op.run(inputs, attrs_json)?;
        if out.len() != spec.outputs {
            return Err(format!(
                "扩展 {} 声明返回 {} 个输出，实际返回 {}",
                spec.name,
                spec.outputs,
                out.len()
            ));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ScaleOp(OpSpec);

    impl CustomOp for ScaleOp {
        fn spec(&self) -> &OpSpec {
            &self.0
        }

        fn run(&self, inputs: &[&Array], attrs_json: &str) -> Result<Vec<Array>, String> {
            let factor: f32 = attrs_json.trim().parse().unwrap_or(2.0);
            let vals: Vec<f32> = inputs[0]
                .to_vec()?
                .into_iter()
                .map(|v| v * factor)
                .collect();
            Ok(vec![inputs[0].device().array(vals)?])
        }
    }

    #[test]
    fn registers_validates_and_invokes_custom_op() {
        let reg = ExtensionRegistry::new();
        let bad = ScaleOp(OpSpec {
            name: "bad".into(),
            api_version: 99,
            min_inputs: 1,
            max_inputs: 1,
            outputs: 1,
            supported_devices: vec![DeviceKind::Cpu],
            description: String::new(),
        });
        assert!(reg.register(Arc::new(bad)).is_err());
        assert!(!reg.contains("bad"));

        let good = ScaleOp(OpSpec {
            name: "custom.scale".into(),
            api_version: EXTENSION_API_VERSION,
            min_inputs: 1,
            max_inputs: 1,
            outputs: 1,
            supported_devices: vec![DeviceKind::Cpu],
            description: "逐元素缩放".into(),
        });
        reg.register(Arc::new(good)).unwrap();
        assert!(reg.contains("custom.scale"));
        assert!(!reg.contains("custom"));
        let x = Array::Host(vec![1.0, -3.0, 2.5]);
        let y = reg.invoke("custom.scale", &[&x], "3.0").unwrap();
        assert_eq!(y[0].to_vec().unwrap(), vec![3.0, -9.0, 7.5]);
    }
}

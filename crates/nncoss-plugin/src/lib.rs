//! `nncoss-plugin`：吻灵枢统一插件清单、版本化 C ABI、原生动态库与 WASM 沙箱加载器及可扩展注册表。
//!
//! 设计原则：
//! - 复用 `nncoss-nn` 的 [`Task`](nncoss_nn::task::Task)、[`CustomOp`](nncoss_nn::extension::CustomOp)、
//!   [`OpSpec`](nncoss_nn::extension::OpSpec) 与 [`ExtensionRegistry`](nncoss_nn::extension::ExtensionRegistry)；
//! - 原生插件边界严格采用版本化 C ABI 函数表 [`abi::NncossPluginV1`] 与不透明句柄，不跨库暴露 Rust trait 对象；
//! - 外部插件默认惰性按需加载，仅加载显式启用且 SHA-256 指纹通过校验的受信任插件；
//! - 内置模型走零锁直线快路径，满足插件化零性能退化硬性要求。

pub mod abi;
#[cfg(not(target_arch = "wasm32"))]
pub mod host;
pub mod manifest;
pub mod registry;
pub mod sdk;
#[cfg(all(feature = "wasm-plugins", not(target_arch = "wasm32")))]
pub mod wasm;

pub use abi::{NNCOSS_PLUGIN_ABI_V1, NNCOSS_PLUGIN_OK, NncossPluginBuffer, NncossPluginV1};
#[cfg(not(target_arch = "wasm32"))]
pub use host::{InstalledPluginRecord, LoadedNativePlugin, PluginStore, PluginSummary};
pub use manifest::{PluginKind, PluginManifest, PluginProvides, SemVer, VersionReq, WasmLimits};
pub use registry::{LoadTiming, PluginRegistry, StaticTaskLoader, StaticTaskProvider};
pub use sdk::WireOpSpec;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_and_manifest_validation_reject_bad_abi_and_traversal() {
        let v100 = SemVer::parse("1.0.0").unwrap();
        let v123 = SemVer::parse("1.2.3").unwrap();
        let v200 = SemVer::parse("2.0.0").unwrap();
        let req = VersionReq::parse("^1.0.0").unwrap();
        assert!(req.matches(v100));
        assert!(req.matches(v123));
        assert!(!req.matches(v200));

        // ABI mismatch rejected
        let bad_abi = r#"{
            "id": "demo.bad",
            "name": "Bad ABI",
            "version": "1.0.0",
            "abi_version": 99,
            "kind": "native",
            "entry": "demo.so"
        }"#;
        assert!(PluginManifest::from_json_str(bad_abi).is_err());

        // Path traversal rejected
        let traversal = r#"{
            "id": "demo.bad",
            "name": "Traversal",
            "version": "1.0.0",
            "abi_version": 1,
            "kind": "native",
            "entry": "../evil.so"
        }"#;
        assert!(PluginManifest::from_json_str(traversal).is_err());

        // Valid manifest accepted
        let good = r#"{
            "id": "demo.good",
            "name": "Good Plugin",
            "version": "1.2.0",
            "abi_version": 1,
            "kind": "native",
            "entry": "libdemo.dylib",
            "provides": {"tasks": ["demo-task"], "ops": ["demo.op"]}
        }"#;
        let m = PluginManifest::from_json_str(good).unwrap();
        assert_eq!(m.id, "demo.good");
        assert_eq!(m.provides.tasks, vec!["demo-task"]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn store_enforces_conflicts_dependencies_trust_and_rollback() {
        let tmp = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "nncoss-plugin-test-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        let store = PluginStore::open(tmp.join("store"));
        let builtins = ["llm", "asr", "tts", "vision", "diffusion"];

        // Helper to craft a dummy external plugin dir
        let make_pkg = |dir: &std::path::Path, manifest_json: &str, payload: &[u8]| {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("nncoss-plugin.json"), manifest_json).unwrap();
            std::fs::write(dir.join("dummy.bin"), payload).unwrap();
        };

        // 1. Built-in task conflict rejected
        make_pkg(
            &tmp.join("p_conflict_builtin"),
            r#"{"id":"p.builtin","name":"Conflict","version":"1.0.0","abi_version":1,"kind":"native","entry":"dummy.bin","provides":{"tasks":["vision"]}}"#,
            b"v1",
        );
        assert!(
            store
                .install(&tmp.join("p_conflict_builtin"), &builtins, false)
                .is_err()
        );

        // 2. Install base dep v1.0.0 (disabled by default)
        make_pkg(
            &tmp.join("p_base_v1"),
            r#"{"id":"p.base","name":"Base","version":"1.0.0","abi_version":1,"kind":"native","entry":"dummy.bin","provides":{"ops":["base.op"]}}"#,
            b"base-v1",
        );
        let rec_base = store
            .install(&tmp.join("p_base_v1"), &builtins, false)
            .unwrap();
        assert!(!rec_base.enabled);

        // 3. Install consumer requiring p.base ^1.0.0; enable must fail while p.base is disabled
        make_pkg(
            &tmp.join("p_child"),
            r#"{"id":"p.child","name":"Child","version":"1.0.0","abi_version":1,"kind":"native","entry":"dummy.bin","dependencies":{"p.base":"^1.0.0"},"provides":{"tasks":["child-task"]}}"#,
            b"child-v1",
        );
        store
            .install(&tmp.join("p_child"), &builtins, false)
            .unwrap();
        assert!(store.enable("p.child", &builtins).is_err());

        // Enable base -> now child enables cleanly
        store.enable("p.base", &builtins).unwrap();
        store.enable("p.child", &builtins).unwrap();

        // Disabling p.base without force must be rejected because p.child depends on it
        assert!(store.disable("p.base", false).is_err());

        // 4. Duplicate task conflict with enabled plugin rejected
        make_pkg(
            &tmp.join("p_dup"),
            r#"{"id":"p.dup","name":"Dup","version":"1.0.0","abi_version":1,"kind":"native","entry":"dummy.bin","provides":{"tasks":["child-task"]}}"#,
            b"dup-v1",
        );
        store.install(&tmp.join("p_dup"), &builtins, false).unwrap();
        assert!(store.enable("p.dup", &builtins).is_err());

        // 5. Upgrade p.base to 1.1.0 & rollback to 1.0.0
        make_pkg(
            &tmp.join("p_base_v2"),
            r#"{"id":"p.base","name":"Base","version":"1.1.0","abi_version":1,"kind":"native","entry":"dummy.bin","provides":{"ops":["base.op"]}}"#,
            b"base-v2",
        );
        let up = store
            .install(&tmp.join("p_base_v2"), &builtins, false)
            .unwrap();
        assert_eq!(up.active_version, "1.1.0");
        assert!(up.enabled);
        let rb = store.rollback("p.base", &builtins).unwrap();
        assert_eq!(rb.active_version, "1.0.0");
        assert!(rb.enabled);

        // 6. Tampering installed binary breaks SHA-256 trust check
        let installed_bin = tmp
            .join("store")
            .join("packages")
            .join("p.child")
            .join("1.0.0")
            .join("dummy.bin");
        std::fs::write(&installed_bin, b"tampered!").unwrap();
        store.disable("p.child", false).unwrap();
        assert!(store.enable("p.child", &builtins).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

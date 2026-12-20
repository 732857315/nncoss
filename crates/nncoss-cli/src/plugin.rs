//! `nncoss plugin`：本地受信任插件仓库管理（install / list / info / enable / disable / rollback / remove / run-op）。

use std::path::PathBuf;
use std::process::ExitCode;

use nncoss_nn::device::Array;
use nncoss_plugin::{PluginRegistry, PluginStore};
use serde_json::json;

const USAGE: &str = "\
用法: nncoss plugin <子命令> [选项]

管理本地受信任插件（静态 Rust / 原生动态库 .dll|.dylib|.so / WASM 沙箱 .wasm）：
仅加载显式启用且 SHA-256 指纹校验通过的插件；旧会话在停用／升级／卸载期间安全存活直至结束。

子命令:
  install <目录或清单> [--enable]        从本地目录或 nncoss-plugin.json 安装或升级插件
  list [--json]                          列出已安装插件、版本、状态、提供能力与 SHA-256
  info <插件ID> [--json]                 查看单个插件详细元数据、依赖与历史版本
  enable <插件ID>                        校验依赖、冲突与 SHA-256 后启用插件
  disable <插件ID> [--force]             停用插件并从活跃槽位卸出（旧会话不受影响）
  rollback <插件ID>                      回滚到上一个已安装历史版本
  remove <插件ID> [--force]              停用并卸载插件
  run-op <算子名> --input <f32逗号列表> [--attrs <JSON>] [--json]
                                         按需加载并调用已启用插件提供的自定义算子

通用选项:
  --plugin-dir <目录>                    指定插件仓库根目录（默认 $NNCOSS_PLUGIN_DIR 或 .nncoss/plugins）
  --json                                 以结构化 JSON 输出
  -h, --help                             显示帮助";

fn builtin_kinds_slice() -> Vec<&'static str> {
    nncoss_runtime::kinds()
}

struct CommonFlags {
    plugin_dir: Option<PathBuf>,
    json_out: bool,
    force: bool,
    auto_enable: bool,
    rest: Vec<String>,
}

fn parse_common(args: Vec<String>) -> Result<CommonFlags, String> {
    let mut plugin_dir = None;
    let mut json_out = false;
    let mut force = false;
    let mut auto_enable = false;
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--plugin-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--plugin-dir 缺少目录路径")?;
                plugin_dir = Some(PathBuf::from(v));
            }
            "--json" => json_out = true,
            "--force" => force = true,
            "--enable" => auto_enable = true,
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    Ok(CommonFlags {
        plugin_dir,
        json_out,
        force,
        auto_enable,
        rest,
    })
}

fn open_store(dir: Option<PathBuf>) -> PluginStore {
    PluginStore::open(dir.unwrap_or_else(PluginStore::default_root))
}

fn run(arguments: Vec<String>) -> Result<(), String> {
    let Some((first, tail)) = arguments.split_first() else {
        println!("{USAGE}");
        return Ok(());
    };
    if matches!(first.as_str(), "-h" | "--help" | "help") {
        println!("{USAGE}");
        return Ok(());
    }
    let CommonFlags {
        plugin_dir,
        json_out,
        force,
        auto_enable,
        rest,
    } = parse_common(tail.to_vec())?;
    if rest.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let store = open_store(plugin_dir);
    let builtins = builtin_kinds_slice();

    match first.as_str() {
        "install" => {
            let src = rest
                .first()
                .ok_or("nncoss plugin install 需要提供插件目录或 nncoss-plugin.json 路径")?;
            let rec = store.install(&PathBuf::from(src), &builtins, auto_enable)?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "已安装插件 {}@{}（{}，{}）\n  SHA-256: {}\n  任务: {}  算子: {}",
                    rec.id,
                    rec.active_version,
                    rec.manifest.kind.as_str(),
                    if rec.enabled {
                        "已启用"
                    } else {
                        "未启用，可用 nncoss plugin enable 启用"
                    },
                    rec.trusted_sha256,
                    if rec.manifest.provides.tasks.is_empty() {
                        "-".into()
                    } else {
                        rec.manifest.provides.tasks.join(", ")
                    },
                    if rec.manifest.provides.ops.is_empty() {
                        "-".into()
                    } else {
                        rec.manifest.provides.ops.join(", ")
                    },
                );
            }
            Ok(())
        }
        "list" => {
            let items = store.list()?;
            if json_out {
                let payload = json!({
                    "plugin_dir": store.root().display().to_string(),
                    "builtin_kinds": builtins,
                    "plugins": items,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else if items.is_empty() {
                println!(
                    "当前没有已安装的外部插件（目录：{}）。\n内置模型种类：{}",
                    store.root().display(),
                    builtins.join("、")
                );
            } else {
                println!(
                    "{:<24} {:<10} {:<8} {:<8} {:<24} SHA-256(前12位)",
                    "插件 ID", "版本", "类型", "状态", "任务/算子"
                );
                for p in &items {
                    let mut prov = Vec::new();
                    if !p.tasks.is_empty() {
                        prov.push(format!("task:{}", p.tasks.join(",")));
                    }
                    if !p.ops.is_empty() {
                        prov.push(format!("op:{}", p.ops.join(",")));
                    }
                    let prov_str = if prov.is_empty() {
                        "-".into()
                    } else {
                        prov.join(" ")
                    };
                    println!(
                        "{:<24} {:<10} {:<8} {:<8} {:<24} {}",
                        p.id,
                        p.version,
                        p.kind.as_str(),
                        if p.enabled { "enabled" } else { "disabled" },
                        prov_str,
                        &p.trusted_sha256[..p.trusted_sha256.len().min(12)]
                    );
                }
            }
            Ok(())
        }
        "info" => {
            let id = rest.first().ok_or("nncoss plugin info 需要提供 <插件ID>")?;
            let info = store.info(id)?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&info).map_err(|e| e.to_string())?
                );
            } else {
                println!("插件 ID：{}", info.id);
                println!("名称：{}", info.name);
                println!("版本：{}", info.version);
                println!("类型：{}", info.kind.as_str());
                println!(
                    "状态：{}",
                    if info.enabled {
                        "已启用"
                    } else {
                        "已停用"
                    }
                );
                println!("SHA-256：{}", info.trusted_sha256);
                println!("任务种类：{}", info.tasks.join("、"));
                println!("自定义算子：{}", info.ops.join("、"));
                println!("历史版本：{}", info.previous_versions.join("、"));
                println!("说明：{}", info.description);
            }
            Ok(())
        }
        "enable" => {
            let id = rest
                .first()
                .ok_or("nncoss plugin enable 需要提供 <插件ID>")?;
            store.enable(id, &builtins)?;
            if json_out {
                println!("{}", json!({"id": id, "enabled": true}));
            } else {
                println!("已启用插件：{id}");
            }
            Ok(())
        }
        "disable" => {
            let id = rest
                .first()
                .ok_or("nncoss plugin disable 需要提供 <插件ID>")?;
            store.disable(id, force)?;
            if json_out {
                println!("{}", json!({"id": id, "enabled": false}));
            } else {
                println!("已停用插件：{id}");
            }
            Ok(())
        }
        "rollback" => {
            let id = rest
                .first()
                .ok_or("nncoss plugin rollback 需要提供 <插件ID>")?;
            let rec = store.rollback(id, &builtins)?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())?
                );
            } else {
                println!("已回滚插件 {} 至版本 {}", rec.id, rec.active_version);
            }
            Ok(())
        }
        "remove" => {
            let id = rest
                .first()
                .ok_or("nncoss plugin remove 需要提供 <插件ID>")?;
            store.remove(id, force)?;
            if json_out {
                println!("{}", json!({"id": id, "removed": true}));
            } else {
                println!("已卸载插件：{id}");
            }
            Ok(())
        }
        "run-op" => {
            let op_name = rest
                .first()
                .ok_or("nncoss plugin run-op 需要提供 <算子名>")?;
            let mut input_vals: Option<Vec<f32>> = None;
            let mut attrs = String::new();
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--input" => {
                        i += 1;
                        let s = rest.get(i).ok_or("--input 缺少值")?;
                        let vals: Vec<f32> = s
                            .split(',')
                            .filter(|t| !t.trim().is_empty())
                            .map(|t| {
                                t.trim()
                                    .parse::<f32>()
                                    .map_err(|_| format!("无效浮点数：{t}"))
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        input_vals = Some(vals);
                    }
                    "--attrs" => {
                        i += 1;
                        attrs = rest.get(i).ok_or("--attrs 缺少值")?.clone();
                    }
                    other => return Err(format!("run-op 未知参数：{other}")),
                }
                i += 1;
            }
            let vals = input_vals.ok_or("run-op 缺少 --input <f32逗号列表>")?;
            let reg = PluginRegistry::with_store(store);
            if !reg.resolve_op(op_name)? {
                return Err(format!("未找到已启用插件提供的自定义算子：{op_name}"));
            }
            let arr = Array::Host(vals);
            let out = reg.ops().invoke(op_name, &[&arr], &attrs)?;
            let out_vals = out[0].to_vec()?;
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "op": op_name,
                        "output": out_vals,
                    }))
                    .map_err(|e| e.to_string())?
                );
            } else {
                println!("{op_name} => {out_vals:?}");
            }
            Ok(())
        }
        other => Err(format!("未知 plugin 子命令：{other}\n\n{USAGE}")),
    }
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    match run(arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("nncoss plugin：{err}");
            ExitCode::from(2)
        }
    }
}

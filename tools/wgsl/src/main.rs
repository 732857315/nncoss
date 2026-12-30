//! Offline generator for the portable compute shaders shipped with nncoss-gpu.
use naga::{
    back::spv,
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};
use std::{collections::BTreeSet, env, fs, path::Path};

const DOT_INCLUDE: &str = "// include: dot4.wgsl";
const DOT_NATIVE: &str = "fn dot4(codes: u32, activations: u32) -> i32 {
    return dot4I8Packed(codes, activations);
}";

fn compile(src: &str, entry: &str, name: &str, packed: bool) -> Result<Vec<u8>, String> {
    let mut module = wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
    let point = module
        .entry_points
        .iter_mut()
        .find(|point| point.name == entry)
        .ok_or_else(|| format!("missing compute entry {entry}"))?;
    point.name = name.to_owned();
    let caps = Capabilities::FLOAT64 | Capabilities::SHADER_FLOAT16_IN_FLOAT32;
    let info = Validator::new(ValidationFlags::all(), caps)
        .validate(&module)
        .map_err(|e| e.emit_to_string(src))?;
    let mut opt = spv::Options {
        lang_version: (1, 3),
        ..Default::default()
    };
    opt.flags.remove(spv::WriterFlags::DEBUG);
    let pipe = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: name.into(),
    };
    let mut words = Vec::new();
    let mut writer = spv::Writer::new(&opt).map_err(|e| e.to_string())?;
    writer
        .write(&module, &info, Some(&pipe), &opt.debug_info, &mut words)
        .map_err(|e| e.to_string())?;
    // Ensure the optimized path really uses packed dot instructions. The
    // baseline must stay loadable without VK_KHR_shader_integer_dot_product.
    let capabilities = writer.get_capabilities_used();
    if capabilities.contains(&spv::Capability::DotProductInput4x8BitPacked) != packed
        || capabilities.contains(&spv::Capability::DotProduct) != packed
    {
        return Err("unexpected packed integer dot product capabilities".into());
    }
    Ok(words.into_iter().flat_map(u32::to_le_bytes).collect())
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates");
    let dir = root.join("nncoss-gpu-kernels/wgsl");
    let math = fs::read_to_string(dir.join("exact_math.wgsl")).unwrap();
    let scalar = fs::read_to_string(dir.join("dot4.wgsl")).unwrap();
    let mut failed = false;
    let check = env::args().any(|s| s == "--check");
    let output_dir = root.join("nncoss-gpu/kernels/wgsl");
    let mut outputs = BTreeSet::new();
    if !check {
        fs::create_dir_all(&output_dir).unwrap();
    }
    for path in fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()) {
        if path.extension().and_then(|e| e.to_str()) != Some("wgsl") {
            continue;
        }
        let entry = path.file_stem().unwrap().to_str().unwrap();
        if matches!(entry, "exact_math" | "dot4") {
            continue;
        }
        let src = fs::read_to_string(&path)
            .unwrap()
            .replace("// include: exact_math.wgsl", &math);
        for packed in [false, true] {
            if packed && !src.contains(DOT_INCLUDE) {
                continue;
            }
            let name = if packed {
                format!("{entry}_dot")
            } else {
                entry.to_owned()
            };
            let out = output_dir.join(format!("{name}.spv"));
            if !outputs.insert(out.clone()) {
                eprintln!("duplicate WGSL output {name}");
                failed = true;
                continue;
            }
            let text = src.replace(DOT_INCLUDE, if packed { DOT_NATIVE } else { &scalar });
            let data = match compile(&text, entry, &name, packed) {
                Ok(data) => data,
                Err(e) => {
                    eprintln!("{name} {e}");
                    failed = true;
                    continue;
                }
            };
            if fs::read(&out).ok().as_ref() != Some(&data) {
                if check {
                    eprintln!("stale {name}");
                    failed = true;
                } else {
                    fs::write(out, data).unwrap();
                    println!("generated {name}");
                }
            }
        }
    }
    if check && output_dir.is_dir() {
        for path in fs::read_dir(output_dir).unwrap().map(|e| e.unwrap().path()) {
            if path.extension().is_some_and(|ext| ext == "spv") && !outputs.contains(&path) {
                eprintln!("obsolete WGSL kernel {}", path.display());
                failed = true;
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
}

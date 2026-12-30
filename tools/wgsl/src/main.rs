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

// Vulkan VUID-StandaloneSpirv-None-10684 forbids an explicit layout on
// ordinary Workgroup storage. Naga also emits ArrayStride on fixed scratch
// arrays. A decoration belongs to the type, so never strip one from a type
// that is also reachable through another storage class or a composite.
fn normalize_workgroup_layout(words: &[u32]) -> Result<Vec<u32>, String> {
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_DECORATE: u32 = 71;
    const WORKGROUP: u32 = 4;
    const ARRAY_STRIDE: u32 = 6;

    let (header, mut rest) = words.split_at_checked(5).ok_or("missing SPIR-V header")?;
    let mut arrays = BTreeSet::new();
    let mut workgroup = BTreeSet::new();
    let mut shared = BTreeSet::new();
    let mut instructions = Vec::new();
    while let Some(&first) = rest.first() {
        let len = (first >> 16) as usize;
        if len == 0 || len > rest.len() {
            return Err("invalid SPIR-V instruction length".into());
        }
        let (inst, tail) = rest.split_at(len);
        rest = tail;
        instructions.push(inst);
        match (first & 0xffff, &inst[1..]) {
            (OP_TYPE_ARRAY, [id, elem, _]) => {
                arrays.insert(*id);
                shared.insert(*elem);
            }
            (OP_TYPE_RUNTIME_ARRAY, [_, elem]) => {
                shared.insert(*elem);
            }
            (OP_TYPE_STRUCT, [_, members @ ..]) => shared.extend(members.iter().copied()),
            (OP_TYPE_POINTER, [_, WORKGROUP, ty]) => {
                workgroup.insert(*ty);
            }
            (OP_TYPE_POINTER, [_, _, ty]) => {
                shared.insert(*ty);
            }
            _ => {}
        }
    }

    let mut output = Vec::with_capacity(words.len());
    output.extend_from_slice(header);
    for inst in instructions {
        if let [op, ty, ARRAY_STRIDE, _] = inst
            && op & 0xffff == OP_DECORATE
            && arrays.contains(ty)
            && workgroup.contains(ty)
        {
            if shared.contains(ty) {
                return Err(format!("workgroup array %{ty} needs a distinct layout type"));
            }
            continue;
        }
        output.extend_from_slice(inst);
    }
    Ok(output)
}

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
    let words = normalize_workgroup_layout(&words)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal instruction stream for the layout pass, with one scratch array
    // and a runtime array in a storage buffer. Decorations precede the types.
    fn fixture() -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 10, 0];
        words.extend([4 << 16 | 71, 3, 6, 4]); // OpDecorate %3 ArrayStride 4
        words.extend([4 << 16 | 71, 4, 6, 4]); // OpDecorate %4 ArrayStride 4
        words.extend([4 << 16 | 28, 3, 1, 2]); // OpTypeArray
        words.extend([3 << 16 | 29, 4, 1]); // OpTypeRuntimeArray
        words.extend([3 << 16 | 30, 5, 4]); // OpTypeStruct
        words.extend([4 << 16 | 32, 6, 4, 3]); // Workgroup pointer
        words.extend([4 << 16 | 32, 7, 12, 5]); // StorageBuffer pointer
        words
    }

    #[test]
    fn remove_only_workgroup_stride() {
        let mut expected = fixture();
        let result = normalize_workgroup_layout(&expected).unwrap();
        expected.drain(5..9);
        assert_eq!(result, expected);
        assert_eq!(normalize_workgroup_layout(&result).unwrap(), result);
    }

    #[test]
    fn refuse_to_change_shared_array_types() {
        let mut direct = fixture();
        direct.extend([4 << 16 | 32, 8, 12, 3]);
        assert!(normalize_workgroup_layout(&direct).is_err());
        let mut nested = fixture();
        nested.extend([3 << 16 | 30, 8, 3]);
        assert!(normalize_workgroup_layout(&nested).is_err());
    }
}

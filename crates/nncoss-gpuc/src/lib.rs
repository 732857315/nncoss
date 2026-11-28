//! 把 rustc 为 GPU 内核生成的 LLVM IR 改写成 LLVM SPIR-V 后端（Vulkan 计算着色器）能编译的 IR。
//!
//! 内核只通过 `nncoss_gpu_*` 外部函数访问 GPU（见 `nncoss-gpu-kernels` 的 `gpu` 模块）。改写分两步：
//!
//! 1. [`lower_kernel`]（opt 之前）：取出内核函数，标成计算入口（`hlsl.shader`、`hlsl.numthreads`），
//!    在入口为每个缓冲区取句柄；把线程编号换成 `llvm.spv.thread.id` 等内建量，缓冲区读写换成
//!    `llvm.spv.resource.getpointer` 加 load／store，屏障换成 convergent 的
//!    `llvm.spv.group.memory.barrier.with.group.sync`。共享内存访问原样保留。
//! 2. [`lower_shared`]（opt 之后）：把共享内存访问换成工作组共享数组（addrspace 3）上的类型化下标。
//!    放到 opt 之后，是因为 opt 会把类型化下标改成字节偏移，逻辑寻址的 SPIR-V 无法表达。
//!
//! 输入是 rustc -O0 的 IR：先改写再优化，优化器才知道屏障是 convergent 的，不会把它复制到分支里。

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// SPIR-V 目标三元组：Vulkan 1.3 计算着色器。
pub const TRIPLE: &str = "spirv-unknown-vulkan1.3-compute";

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Element {
    F32,
    U32,
}

impl Element {
    fn llvm(self) -> &'static str {
        match self {
            Element::F32 => "float",
            Element::U32 => "i32",
        }
    }

    fn mangled(self) -> &'static str {
        match self {
            Element::F32 => "f32",
            Element::U32 => "i32",
        }
    }

    fn buffer_type(self) -> String {
        format!(
            "target(\"spirv.VulkanBuffer\", [0 x {}], 12, 1)",
            self.llvm()
        )
    }

    fn type_suffix(self) -> String {
        format!("tspirv.VulkanBuffer_a0{}_12_1t", self.mangled())
    }
}

/// 一行里对 `nncoss_gpu_*` 的调用：结果名、函数名与参数（去掉 noundef 等属性）。
fn parse_call(line: &str) -> Option<(Option<String>, String, Vec<String>)> {
    let at = line.find("@nncoss_gpu_")?;
    let result = line
        .split_once(" = ")
        .filter(|(left, _)| left.trim().starts_with('%'))
        .map(|(left, _)| left.trim().to_string());
    let rest = &line[at + 1..];
    let open = rest.find('(')?;
    let close = rest.rfind(')')?;
    let arguments = rest[open + 1..close]
        .split(',')
        .map(|argument| argument.split_whitespace().last().unwrap_or("").to_string())
        .collect();
    Some((result, rest[..open].to_string(), arguments))
}

fn constant(value: &str, what: &str, line: &str) -> Result<u32, String> {
    value
        .parse()
        .map_err(|_| format!("{what}必须是常量：{}", line.trim()))
}

/// 第一步：从 rustc 的整个模块中取出内核 `kernel`，改写成计算着色器入口，每组 `threads` 个线程。
pub fn lower_kernel(source: &str, kernel: &str, threads: u32) -> Result<String, String> {
    let header = format!("define dso_local void @{kernel}(");
    let start = source
        .find(&header)
        .ok_or_else(|| format!("找不到内核 {kernel}"))?;
    let body_start = source[start..].find('{').ok_or("内核没有函数体")? + start + 1;
    let body_end = source[body_start..]
        .find("\n}")
        .ok_or("内核函数体没有结束")?
        + body_start;
    let body = &source[body_start..body_end];

    // 第一遍：每个缓冲区的元素类型。
    let mut buffers: BTreeMap<u32, Element> = BTreeMap::new();
    for line in body.lines() {
        let Some((_, name, arguments)) = parse_call(line) else {
            continue;
        };
        let element = match name.as_str() {
            "nncoss_gpu_load_f32" | "nncoss_gpu_store_f32" => Element::F32,
            "nncoss_gpu_load_u32" | "nncoss_gpu_store_u32" => Element::U32,
            "nncoss_gpu_thread_id"
            | "nncoss_gpu_local_id"
            | "nncoss_gpu_group_id"
            | "nncoss_gpu_barrier"
            | "nncoss_gpu_shared_load_f32"
            | "nncoss_gpu_shared_store_f32" => continue,
            other => return Err(format!("未知的 GPU 函数 {other}")),
        };
        let binding = constant(&arguments[0], "缓冲区编号", line)?;
        if buffers
            .insert(binding, element)
            .is_some_and(|previous| previous != element)
        {
            return Err(format!("缓冲区 {binding} 用了两种元素类型"));
        }
    }

    // 第二遍：改写函数体。
    let mut rewritten = String::new();
    let mut handles_written = false;
    for (counter, line) in body.lines().enumerate() {
        if !handles_written && line.ends_with(':') {
            writeln!(rewritten, "{line}").unwrap();
            for (binding, element) in &buffers {
                writeln!(
                    rewritten,
                    "  %nncoss.buffer.{binding} = call {ty} @llvm.spv.resource.handlefrombinding.{suffix}(i32 0, i32 {binding}, i32 1, i32 0, ptr @nncoss.name.{binding})",
                    ty = element.buffer_type(),
                    suffix = element.type_suffix()
                )
                .unwrap();
            }
            handles_written = true;
            continue;
        }
        let Some((result, name, arguments)) = parse_call(line) else {
            writeln!(rewritten, "{line}").unwrap();
            continue;
        };
        let builtin = match name.as_str() {
            "nncoss_gpu_thread_id" => Some("llvm.spv.thread.id.i32"),
            "nncoss_gpu_local_id" => Some("llvm.spv.thread.id.in.group.i32"),
            "nncoss_gpu_group_id" => Some("llvm.spv.group.id.i32"),
            _ => None,
        };
        if let Some(builtin) = builtin {
            let result = result.ok_or_else(|| format!("{name} 的结果没有使用：{}", line.trim()))?;
            writeln!(
                rewritten,
                "  {result} = call i32 @{builtin}(i32 {})",
                arguments[0]
            )
            .unwrap();
            continue;
        }
        if name == "nncoss_gpu_barrier" {
            writeln!(
                rewritten,
                "  call void @llvm.spv.group.memory.barrier.with.group.sync()"
            )
            .unwrap();
            continue;
        }
        if name.starts_with("nncoss_gpu_shared_") {
            writeln!(rewritten, "{line}").unwrap();
            continue;
        }
        let binding = constant(&arguments[0], "缓冲区编号", line)?;
        let element = buffers[&binding];
        let pointer = format!("%nncoss.pointer.{counter}");
        writeln!(
            rewritten,
            "  {pointer} = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{suffix}({ty} %nncoss.buffer.{binding}, i32 {index})",
            suffix = element.type_suffix(),
            ty = element.buffer_type(),
            index = arguments[1]
        )
        .unwrap();
        if name.starts_with("nncoss_gpu_load") {
            let result = result.ok_or_else(|| format!("{name} 的结果没有使用：{}", line.trim()))?;
            writeln!(
                rewritten,
                "  {result} = load {}, ptr addrspace(11) {pointer}, align 4",
                element.llvm()
            )
            .unwrap();
        } else {
            writeln!(
                rewritten,
                "  store {} {}, ptr addrspace(11) {pointer}, align 4",
                element.llvm(),
                arguments[2]
            )
            .unwrap();
        }
    }

    let mut module = String::new();
    writeln!(module, "target triple = \"{TRIPLE}\"\n").unwrap();
    for binding in buffers.keys() {
        // 名字必须各不相同：SPIR-V 后端按名字合并资源。
        let name = format!("buffer{binding}");
        writeln!(
            module,
            "@nncoss.name.{binding} = private unnamed_addr constant [{} x i8] c\"{name}\\00\", align 1",
            name.len() + 1
        )
        .unwrap();
    }
    writeln!(module, "\ndefine void @{kernel}() #900 {{{rewritten}}}\n").unwrap();
    writeln!(
        module,
        "declare i32 @llvm.spv.thread.id.i32(i32)\ndeclare i32 @llvm.spv.thread.id.in.group.i32(i32)\ndeclare i32 @llvm.spv.group.id.i32(i32)\ndeclare void @llvm.spv.group.memory.barrier.with.group.sync()"
    )
    .unwrap();
    for element in buffers.values().copied().collect::<BTreeSet<_>>() {
        writeln!(
            module,
            "declare {ty} @llvm.spv.resource.handlefrombinding.{suffix}(i32, i32, i32, i32, ptr)\ndeclare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{suffix}({ty}, i32)",
            ty = element.buffer_type(),
            suffix = element.type_suffix()
        )
        .unwrap();
    }
    // rustc 用到的其他 LLVM 内建函数（-O0 时的 lifetime 标记等）、共享内存函数的声明与属性组原样保留。
    for line in source.lines() {
        let keep_declaration = line.starts_with("declare ")
            && (!line.contains("@nncoss_gpu_") || line.contains("@nncoss_gpu_shared_"));
        if keep_declaration || line.starts_with("attributes #") {
            writeln!(module, "{line}").unwrap();
        }
    }
    writeln!(
        module,
        "\nattributes #900 = {{ \"hlsl.numthreads\"=\"{threads},1,1\" \"hlsl.shader\"=\"compute\" }}"
    )
    .unwrap();
    Ok(module)
}

/// 第二步（opt 之后）：把 `nncoss_gpu_shared_{load,store}_f32(slot, size, index[, value])` 改写成
/// 工作组共享数组（addrspace 3）上的类型化下标访问。
pub fn lower_shared(source: &str) -> Result<String, String> {
    let mut shared: BTreeMap<u32, u32> = BTreeMap::new();
    let mut body = String::new();
    for (counter, line) in source.lines().enumerate() {
        if line.starts_with("declare") && line.contains("@nncoss_gpu_shared_") {
            continue;
        }
        // LLVM 23 的 SPIR-V 后端在 `or disjoint` 作为共享数组下标时崩溃（SPIRVLegalizePointerCast）。
        // disjoint 保证两个操作数没有共同的位，与 add 完全等价。
        let line = line
            .replacen("= or disjoint i32 ", "= add i32 ", 1)
            .replacen("= or disjoint i64 ", "= add i64 ", 1);
        let call = parse_call(&line).filter(|(_, name, _)| name.starts_with("nncoss_gpu_shared_"));
        let Some((result, name, arguments)) = call else {
            writeln!(body, "{line}").unwrap();
            continue;
        };
        let slot = constant(&arguments[0], "共享数组编号", &line)?;
        let size = constant(&arguments[1], "共享数组长度", &line)?;
        if shared
            .insert(slot, size)
            .is_some_and(|previous| previous != size)
        {
            return Err(format!("共享数组 {slot} 的长度不一致"));
        }
        let pointer = format!("%nncoss.shared.pointer.{counter}");
        writeln!(
            body,
            "  {pointer} = getelementptr inbounds [{size} x float], ptr addrspace(3) @nncoss.shared.{slot}, i32 0, i32 {}",
            arguments[2]
        )
        .unwrap();
        if name == "nncoss_gpu_shared_load_f32" {
            let result = result.ok_or_else(|| format!("{name} 的结果没有使用：{}", line.trim()))?;
            writeln!(
                body,
                "  {result} = load float, ptr addrspace(3) {pointer}, align 4"
            )
            .unwrap();
        } else {
            writeln!(
                body,
                "  store float {}, ptr addrspace(3) {pointer}, align 4",
                arguments[3]
            )
            .unwrap();
        }
    }
    // 全局变量放在模块头（source_filename、target triple）之后、第一个函数定义之前。
    let mut globals = String::new();
    for (slot, size) in &shared {
        writeln!(
            globals,
            "@nncoss.shared.{slot} = internal addrspace(3) global [{size} x float] poison, align 4"
        )
        .unwrap();
    }
    let at = body.find("\ndefine ").map_or(0, |at| at + 1);
    Ok(format!("{}{globals}\n{}", &body[..at], &body[at..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// rustc -O0 为 vector_add 生成的 IR 的形状（缩短）。
    const VECTOR_ADD: &str = r#"target triple = "wasm32-unknown-unknown"

define dso_local void @vector_add() unnamed_addr #1 {
start:
  %index = call noundef i32 @nncoss_gpu_thread_id(i32 noundef 0)
  %n = call noundef i32 @nncoss_gpu_load_u32(i32 noundef 3, i32 noundef 0)
  %a = call noundef float @nncoss_gpu_load_f32(i32 noundef 0, i32 noundef %index)
  call void @nncoss_gpu_store_f32(i32 noundef 2, i32 noundef %index, float noundef %a)
  call void @nncoss_gpu_barrier()
  %s = call noundef float @nncoss_gpu_shared_load_f32(i32 noundef 0, i32 noundef 64, i32 noundef %index)
  ret void
}

declare dso_local noundef i32 @nncoss_gpu_thread_id(i32 noundef) unnamed_addr #1
declare dso_local noundef float @nncoss_gpu_shared_load_f32(i32 noundef, i32 noundef, i32 noundef) unnamed_addr #1
declare void @llvm.lifetime.start.p0(ptr)
attributes #1 = { nounwind }
"#;

    #[test]
    fn kernel_becomes_a_compute_entry_point_with_typed_buffers() {
        let module = lower_kernel(VECTOR_ADD, "vector_add", 64).unwrap();
        assert!(module.starts_with(&format!("target triple = \"{TRIPLE}\"")));
        assert!(module.contains("define void @vector_add() #900 {"));
        assert!(module.contains("\"hlsl.numthreads\"=\"64,1,1\" \"hlsl.shader\"=\"compute\""));
        // 每个绑定一个句柄，元素类型取自用法，名字各不相同。
        assert!(module.contains(
            "%nncoss.buffer.0 = call target(\"spirv.VulkanBuffer\", [0 x float], 12, 1)"
        ));
        assert!(
            module.contains(
                "%nncoss.buffer.3 = call target(\"spirv.VulkanBuffer\", [0 x i32], 12, 1)"
            )
        );
        assert!(module.contains("c\"buffer0\\00\"") && module.contains("c\"buffer3\\00\""));
        assert!(module.contains("%index = call i32 @llvm.spv.thread.id.i32(i32 0)"));
        assert!(module.contains("store float %a, ptr addrspace(11)"));
        assert!(module.contains("call void @llvm.spv.group.memory.barrier.with.group.sync()"));
        // 共享内存访问与它的声明留给第二步；其他内建函数的声明与属性组保留。
        assert!(module.contains("@nncoss_gpu_shared_load_f32(i32 noundef 0, i32 noundef 64"));
        assert!(module.contains("declare dso_local noundef float @nncoss_gpu_shared_load_f32"));
        assert!(module.contains("declare void @llvm.lifetime.start.p0(ptr)"));
        assert!(!module.contains("@nncoss_gpu_thread_id"));
    }

    #[test]
    fn shared_memory_becomes_a_typed_workgroup_array() {
        let module = lower_kernel(VECTOR_ADD, "vector_add", 64).unwrap();
        let lowered = lower_shared(&module).unwrap();
        assert!(
            lowered.contains("@nncoss.shared.0 = internal addrspace(3) global [64 x float] poison")
        );
        assert!(lowered.contains("getelementptr inbounds [64 x float], ptr addrspace(3) @nncoss.shared.0, i32 0, i32 %index"));
        assert!(lowered.contains("%s = load float, ptr addrspace(3)"));
        assert!(!lowered.contains("nncoss_gpu_shared"));
        // 全局变量在模块头之后。
        assert!(
            lowered.find("target triple").unwrap() < lowered.find("@nncoss.shared.0 =").unwrap()
        );
        assert_eq!(
            lower_shared("  %i = or disjoint i32 %a, %b\n")
                .unwrap()
                .trim(),
            "%i = add i32 %a, %b"
        );
    }

    #[test]
    fn invalid_kernels_are_rejected() {
        assert!(
            lower_kernel(VECTOR_ADD, "missing", 64)
                .unwrap_err()
                .contains("找不到内核")
        );
        let dynamic = VECTOR_ADD.replace(
            "@nncoss_gpu_load_u32(i32 noundef 3",
            "@nncoss_gpu_load_u32(i32 noundef %index",
        );
        assert!(
            lower_kernel(&dynamic, "vector_add", 64)
                .unwrap_err()
                .contains("缓冲区编号必须是常量")
        );
        let mixed = VECTOR_ADD.replace(
            "@nncoss_gpu_load_u32(i32 noundef 3",
            "@nncoss_gpu_load_u32(i32 noundef 0",
        );
        assert!(
            lower_kernel(&mixed, "vector_add", 64)
                .unwrap_err()
                .contains("两种元素类型")
        );
    }
}

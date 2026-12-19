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

mod rounding;
pub mod wasm;

pub use rounding::correct_rounding;
pub use wasm::lower_wasm;

/// SPIR-V 目标三元组：Vulkan 1.3 计算着色器。
pub const TRIPLE: &str = "spirv-unknown-vulkan1.3-compute";

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Element {
    F32,
    U32,
    /// 16 字节一个元素，读出后取其中一个 u32。
    U32x4,
}

impl Element {
    fn llvm(self) -> &'static str {
        match self {
            Element::F32 => "float",
            Element::U32 => "i32",
            Element::U32x4 => "<4 x i32>",
        }
    }

    fn mangled(self) -> &'static str {
        match self {
            Element::F32 => "f32",
            Element::U32 => "i32",
            Element::U32x4 => "v4i32",
        }
    }

    fn align(self) -> u32 {
        match self {
            Element::U32x4 => 16,
            _ => 4,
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

/// 只做运算、不访问缓冲区的函数：替换成的 IR 模板（`{r}` 为结果，`{0}`、`{1}`… 为参数）
/// 与需要的声明。
fn value_builtin(name: &str) -> Option<(&'static str, &'static str)> {
    Some(match name {
        "nncoss_gpu_thread_id" => (
            "{r} = call i32 @llvm.spv.thread.id.i32(i32 {0})",
            "declare i32 @llvm.spv.thread.id.i32(i32)",
        ),
        "nncoss_gpu_local_id" => (
            "{r} = call i32 @llvm.spv.thread.id.in.group.i32(i32 {0})",
            "declare i32 @llvm.spv.thread.id.in.group.i32(i32)",
        ),
        "nncoss_gpu_group_id" => (
            "{r} = call i32 @llvm.spv.group.id.i32(i32 {0})",
            "declare i32 @llvm.spv.group.id.i32(i32)",
        ),
        "nncoss_gpu_sqrt" => (
            "{r} = call float @llvm.sqrt.f32(float {0})",
            "declare float @llvm.sqrt.f32(float)",
        ),
        "nncoss_gpu_fma" => (
            "{r} = call float @llvm.fma.f32(float {0}, float {1}, float {2})",
            "declare float @llvm.fma.f32(float, float, float)",
        ),
        "nncoss_gpu_trunc" => (
            "{r} = call float @llvm.trunc.f32(float {0})",
            "declare float @llvm.trunc.f32(float)",
        ),
        "nncoss_gpu_round_even" => (
            "{r} = call float @llvm.roundeven.f32(float {0})",
            "declare float @llvm.roundeven.f32(float)",
        ),
        "nncoss_gpu_f32_to_i32" => ("{r} = fptosi float {0} to i32", ""),
        // 除数在运行时才知道的整数除法与取余：rustc 会加上除数为零时 panic 的检查，内核里没有 panic。
        "nncoss_gpu_udiv" => ("{r} = udiv i32 {0}, {1}", ""),
        "nncoss_gpu_urem" => ("{r} = urem i32 {0}, {1}", ""),
        "nncoss_gpu_bits_to_f32" => ("{r} = bitcast i32 {0} to float", ""),
        "nncoss_gpu_f32_to_bits" => ("{r} = bitcast float {0} to i32", ""),
        "nncoss_gpu_unpack_half" => (
            "{r}.pair = call <2 x float> @llvm.spv.unpackhalf2x16.v2f32(i32 {0})\n  {r} = extractelement <2 x float> {r}.pair, i32 {1}",
            "declare <2 x float> @llvm.spv.unpackhalf2x16.v2f32(i32)",
        ),
        "nncoss_gpu_dot4_i8" => (
            "{r} = call i32 @llvm.spv.dot4add.i8packed(i32 0, i32 {0}, i32 {1})",
            "declare i32 @llvm.spv.dot4add.i8packed(i32, i32, i32)",
        ),
        "nncoss_gpu_lane" => (
            "{r} = call i32 @llvm.spv.subgroup.local.invocation.id()",
            "declare i32 @llvm.spv.subgroup.local.invocation.id()",
        ),
        "nncoss_gpu_subgroup_size" => (
            "{r} = call i32 @llvm.spv.subgroup.size()",
            "declare i32 @llvm.spv.subgroup.size()",
        ),
        "nncoss_gpu_subgroup_sum_u32" => (
            "{r} = call i32 @llvm.spv.wave.reduce.sum.i32(i32 {0})",
            "declare i32 @llvm.spv.wave.reduce.sum.i32(i32)",
        ),
        "nncoss_gpu_subgroup_max_f32" => (
            "{r} = call float @llvm.spv.wave.reduce.max.f32(float {0})",
            "declare float @llvm.spv.wave.reduce.max.f32(float)",
        ),
        "nncoss_gpu_subgroup_read_f32" => (
            "{r} = call float @llvm.spv.wave.readlane.f32(float {0}, i32 {1})",
            "declare float @llvm.spv.wave.readlane.f32(float, i32)",
        ),
        "nncoss_gpu_subgroup_read_u32" => (
            "{r} = call i32 @llvm.spv.wave.readlane.i32(i32 {0}, i32 {1})",
            "declare i32 @llvm.spv.wave.readlane.i32(i32, i32)",
        ),
        _ => return None,
    })
}

fn fill(template: &str, result: &str, arguments: &[String]) -> String {
    let mut text = template.replace("{r}", result);
    for (index, argument) in arguments.iter().enumerate() {
        text = text.replace(&format!("{{{index}}}"), argument);
    }
    text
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
            "nncoss_gpu_load_u32x4" => Element::U32x4,
            "nncoss_gpu_barrier"
            | "nncoss_gpu_shared_load_f32"
            | "nncoss_gpu_shared_store_f32"
            | "nncoss_gpu_shared_load_u32"
            | "nncoss_gpu_shared_store_u32" => continue,
            other if value_builtin(other).is_some() => continue,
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
    let mut declarations = BTreeSet::new();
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
        if let Some((template, declaration)) = value_builtin(&name) {
            let result = result.ok_or_else(|| format!("{name} 的结果没有使用：{}", line.trim()))?;
            writeln!(rewritten, "  {}", fill(template, &result, &arguments)).unwrap();
            if !declaration.is_empty() {
                declarations.insert(declaration);
            }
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
        if element == Element::U32x4 {
            let result = result.ok_or_else(|| format!("{name} 的结果没有使用：{}", line.trim()))?;
            constant(&arguments[2], "16 字节中的部分", line)?;
            writeln!(
                rewritten,
                "  {result}.vector = load <4 x i32>, ptr addrspace(11) {pointer}, align 16\n  {result} = extractelement <4 x i32> {result}.vector, i32 {}",
                arguments[2]
            )
            .unwrap();
        } else if name.starts_with("nncoss_gpu_load") {
            let result = result.ok_or_else(|| format!("{name} 的结果没有使用：{}", line.trim()))?;
            writeln!(
                rewritten,
                "  {result} = load {}, ptr addrspace(11) {pointer}, align {}",
                element.llvm(),
                element.align()
            )
            .unwrap();
        } else {
            writeln!(
                rewritten,
                "  store {} {}, ptr addrspace(11) {pointer}, align {}",
                element.llvm(),
                arguments[2],
                element.align()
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
        "declare void @llvm.spv.group.memory.barrier.with.group.sync()"
    )
    .unwrap();
    for declaration in declarations {
        writeln!(module, "{declaration}").unwrap();
    }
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

/// 第二步（opt 之后）：把 `nncoss_gpu_shared_{load,store}_{f32,u32}(slot, size, index[, value])`
/// 改写成工作组共享数组（addrspace 3）上的类型化下标访问。
pub fn lower_shared(source: &str) -> Result<String, String> {
    let mut shared: BTreeMap<u32, (u32, &'static str)> = BTreeMap::new();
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
        let ty = if name.ends_with("_u32") {
            "i32"
        } else {
            "float"
        };
        if shared
            .insert(slot, (size, ty))
            .is_some_and(|previous| previous != (size, ty))
        {
            return Err(format!("共享数组 {slot} 的长度或元素类型不一致"));
        }
        let pointer = format!("%nncoss.shared.pointer.{counter}");
        writeln!(
            body,
            "  {pointer} = getelementptr inbounds [{size} x {ty}], ptr addrspace(3) @nncoss.shared.{slot}, i32 0, i32 {}",
            arguments[2]
        )
        .unwrap();
        if name.starts_with("nncoss_gpu_shared_load_") {
            let result = result.ok_or_else(|| format!("{name} 的结果没有使用：{}", line.trim()))?;
            writeln!(
                body,
                "  {result} = load {ty}, ptr addrspace(3) {pointer}, align 4"
            )
            .unwrap();
        } else {
            writeln!(
                body,
                "  store {ty} {}, ptr addrspace(3) {pointer}, align 4",
                arguments[3]
            )
            .unwrap();
        }
    }
    // 全局变量放在模块头（source_filename、target triple）之后、第一个函数定义之前。
    let mut globals = String::new();
    for (slot, (size, ty)) in &shared {
        writeln!(
            globals,
            "@nncoss.shared.{slot} = internal addrspace(3) global [{size} x {ty}] poison, align 4"
        )
        .unwrap();
    }
    let at = body.find("\ndefine ").map_or(0, |at| at + 1);
    Ok(retype_accesses(&format!(
        "{}{globals}\n{}",
        &body[..at],
        &body[at..]
    )))
}

/// 缓冲区或共享数组指针的元素类型：取自 getpointer 的类型后缀与共享数组的 GEP。
fn pointer_types(source: &str) -> BTreeMap<String, &'static str> {
    let mut types = BTreeMap::new();
    for line in source.lines() {
        let Some((name, rest)) = line.split_once(" = ") else {
            continue;
        };
        let name = name.trim();
        let ty = if rest.contains("@llvm.spv.resource.getpointer.") {
            if rest.contains("VulkanBuffer_a0f32_") {
                "float"
            } else if rest.contains("VulkanBuffer_a0i32_") {
                "i32"
            } else if rest.contains("VulkanBuffer_a0v4i32_") {
                "<4 x i32>"
            } else {
                continue;
            }
        } else if rest.contains("ptr addrspace(3) @nncoss.shared.")
            && rest.contains("getelementptr")
        {
            if rest.contains(" x float]") {
                "float"
            } else if rest.contains(" x i32]") {
                "i32"
            } else {
                continue;
            }
        } else {
            continue;
        };
        types.insert(name.to_string(), ty);
    }
    types
}

/// opt 会把“位转换后再存”合并成直接存另一种类型（例如向 f32 缓冲区存 i32），逻辑寻址的
/// SPIR-V 无法表达这种指针转换，LLVM 23 的后端会在 SPIRVLegalizePointerCast 中崩溃。
/// 这里把类型与指针元素类型不同的 load／store 改回元素类型，前后加位转换。只处理 4 字节标量。
fn retype_accesses(source: &str) -> String {
    let types = pointer_types(source);
    let scalar = |ty: &str| ty == "float" || ty == "i32";
    let mut output = String::with_capacity(source.len());
    for (counter, line) in source.lines().enumerate() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("store ") {
            // store <ty> <value>, ptr addrspace(N) <pointer>, align K
            let parts: Vec<&str> = rest.splitn(2, ", ptr addrspace(").collect();
            if let [value, tail] = parts[..] {
                let (ty, value) = value.split_once(' ').unwrap_or(("", ""));
                let pointer = tail
                    .split_once(") ")
                    .map(|(_, rest)| rest.split(',').next().unwrap_or("").trim())
                    .unwrap_or("");
                if let Some(element) = types.get(pointer)
                    && *element != ty
                    && scalar(ty)
                    && scalar(element)
                {
                    let temporary = format!("%nncoss.retyped.{counter}");
                    writeln!(output, "  {temporary} = bitcast {ty} {value} to {element}").unwrap();
                    writeln!(
                        output,
                        "  store {element} {temporary}, ptr addrspace({tail}"
                    )
                    .unwrap();
                    continue;
                }
            }
        } else if let Some((result, rest)) = trimmed.split_once(" = ")
            && let Some(rest) = rest
                .strip_prefix("fcmp uno float ")
                .or_else(|| rest.strip_prefix("fcmp ord float "))
            && let Some((left, right)) = rest.split_once(", ")
        {
            // OpUnordered／OpOrdered 只有 Kernel 能力可用。改写成每个操作数与自身比较：
            // x 不等于自身（une）当且仅当 x 是 NaN，x 等于自身（oeq）当且仅当 x 不是 NaN。
            let right = right.trim();
            if trimmed.contains("fcmp ord ") {
                writeln!(output, "  {result}.left = fcmp oeq float {left}, {left}").unwrap();
                writeln!(output, "  {result}.right = fcmp oeq float {right}, {right}").unwrap();
                writeln!(output, "  {result} = and i1 {result}.left, {result}.right").unwrap();
            } else {
                writeln!(output, "  {result}.left = fcmp une float {left}, {left}").unwrap();
                writeln!(output, "  {result}.right = fcmp une float {right}, {right}").unwrap();
                writeln!(output, "  {result} = or i1 {result}.left, {result}.right").unwrap();
            }
            continue;
        } else if let Some((result, rest)) = trimmed.split_once(" = ")
            && let Some(rest) = rest.strip_prefix("load ")
        {
            // %r = load <ty>, ptr addrspace(N) <pointer>, align K
            if let Some((ty, tail)) = rest.split_once(", ptr addrspace(") {
                let pointer = tail
                    .split_once(") ")
                    .map(|(_, rest)| rest.split(',').next().unwrap_or("").trim())
                    .unwrap_or("");
                if let Some(element) = types.get(pointer)
                    && *element != ty
                    && scalar(ty)
                    && scalar(element)
                {
                    let temporary = format!("%nncoss.retyped.{counter}");
                    writeln!(
                        output,
                        "  {temporary} = load {element}, ptr addrspace({tail}"
                    )
                    .unwrap();
                    writeln!(output, "  {result} = bitcast {element} {temporary} to {ty}").unwrap();
                    continue;
                }
            }
        }
        writeln!(output, "{line}").unwrap();
    }
    output
}

/// SPIR-V 操作码。
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;

/// 第三步（llc 之后，作用于 SPIR-V 二进制）：LLVM 23 的 SPIR-V 后端有时把普通指令排在
/// OpSelectionMerge／OpLoopMerge 与它所属的分支指令之间，而 SPIR-V 要求合并指令紧挨在分支之前。
/// 这里把合并指令移到分支之前：中间的指令属于同一个基本块、不是分支，移动不改变语义。
pub fn fix_merges(words: &[u32]) -> Result<Vec<u32>, String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("不是 SPIR-V 模块".into());
    }
    let mut output = words[..5].to_vec();
    let mut pending: Option<Vec<u32>> = None;
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xffff;
        if count == 0 || at + count > words.len() {
            return Err(format!("第 {at} 个字处的指令长度无效"));
        }
        let instruction = &words[at..at + count];
        at += count;
        match opcode {
            OP_SELECTION_MERGE | OP_LOOP_MERGE => {
                if pending.is_some() {
                    return Err("两条合并指令之间没有分支".into());
                }
                pending = Some(instruction.to_vec());
            }
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH => {
                if let Some(merge) = pending.take() {
                    let loop_merge = merge[0] & 0xffff == OP_LOOP_MERGE;
                    if opcode == OP_SWITCH && loop_merge || opcode == OP_BRANCH && !loop_merge {
                        return Err("合并指令后面的分支类型不对".into());
                    }
                    output.extend_from_slice(&merge);
                }
                output.extend_from_slice(instruction);
            }
            OP_LABEL if pending.is_some() => return Err("合并指令所在的块没有分支".into()),
            _ => output.extend_from_slice(instruction),
        }
    }
    if pending.is_some() {
        return Err("模块末尾有未用的合并指令".into());
    }
    Ok(output)
}

const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_DECORATE_STRING: u32 = 5632;
const OP_FADD: u32 = 129;
const OP_FSUB: u32 = 131;
const OP_FMUL: u32 = 133;
const DECORATION_NO_CONTRACTION: u32 = 42;

/// 给每个 OpFMul、OpFAdd、OpFSub 的结果加上 NoContraction：Vulkan 允许实现把乘与加合并成
/// 一次舍入的乘加，加上这个修饰后不能合并，结果与 CPU 上逐次舍入的运算相同。
/// 修饰指令插在已有的修饰之后（没有时插在第一条类型声明之前）。
pub fn forbid_contraction(words: &[u32]) -> Result<Vec<u32>, String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("不是 SPIR-V 模块".into());
    }
    let mut instructions = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return Err(format!("第 {at} 个字处的指令长度无效"));
        }
        instructions.push(&words[at..at + count]);
        at += count;
    }
    let mut targets = Vec::new();
    for instruction in &instructions {
        let opcode = instruction[0] & 0xffff;
        if matches!(opcode, OP_FADD | OP_FSUB | OP_FMUL) && instruction.len() >= 3 {
            targets.push(instruction[2]);
        }
    }
    // 修饰段：最后一条修饰之后；没有修饰时放在第一条类型声明（操作码 19..=39）之前。
    let last_decoration = instructions.iter().rposition(|instruction| {
        matches!(
            instruction[0] & 0xffff,
            OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_STRING
        )
    });
    let insert_at = match last_decoration {
        Some(index) => index + 1,
        None => instructions
            .iter()
            .position(|instruction| (19..=39).contains(&(instruction[0] & 0xffff)))
            .ok_or("找不到类型声明")?,
    };
    let mut output = words[..5].to_vec();
    for (index, instruction) in instructions.iter().enumerate() {
        if index == insert_at {
            for target in &targets {
                output.extend_from_slice(&[
                    (3 << 16) | OP_DECORATE,
                    *target,
                    DECORATION_NO_CONTRACTION,
                ]);
            }
        }
        output.extend_from_slice(instruction);
    }
    Ok(output)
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
    fn mismatched_accesses_are_retyped_to_the_element_type() {
        let source = "  %p = tail call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_1t.i32(target(\"spirv.VulkanBuffer\", [0 x float], 12, 1) %b, i32 %i)\n  store i32 %bits, ptr addrspace(11) %p, align 4\n  %v = load i32, ptr addrspace(11) %p, align 4\n  store float %f, ptr addrspace(11) %p, align 4\n";
        let fixed = retype_accesses(source);
        assert!(fixed.contains("= bitcast i32 %bits to float"));
        assert!(fixed.contains("store float %nncoss.retyped.1, ptr addrspace(11) %p, align 4"));
        assert!(fixed.contains("%nncoss.retyped.2 = load float, ptr addrspace(11) %p, align 4"));
        assert!(fixed.contains("%v = bitcast float %nncoss.retyped.2 to i32"));
        assert!(fixed.contains("  store float %f, ptr addrspace(11) %p, align 4"));
        let nan = retype_accesses(
            "  %n = fcmp uno float %x, 0.000000e+00\n  %o = fcmp ord float %x, %y\n",
        );
        assert!(nan.contains("%n.left = fcmp une float %x, %x"));
        assert!(nan.contains("%n = or i1 %n.left, %n.right"));
        assert!(nan.contains("%o.right = fcmp oeq float %y, %y"));
        assert!(nan.contains("%o = and i1 %o.left, %o.right"));
    }

    #[test]
    fn merges_move_next_to_their_branch() {
        let instruction = |opcode: u32, operands: &[u32]| {
            let mut words = vec![((operands.len() as u32 + 1) << 16) | opcode];
            words.extend_from_slice(operands);
            words
        };
        let header = [0x0723_0203, 0x0001_0300, 0, 100, 0];
        let multiply = instruction(132, &[1, 2, 3, 4]);
        let merge = instruction(OP_SELECTION_MERGE, &[9, 0]);
        let branch = instruction(OP_BRANCH_CONDITIONAL, &[5, 6, 7]);
        let label = instruction(OP_LABEL, &[6]);
        let input = [&header[..], &merge, &multiply, &branch, &label].concat();
        let fixed = fix_merges(&input).unwrap();
        assert_eq!(
            fixed,
            [&header[..], &multiply, &merge, &branch, &label].concat()
        );
        // 已经正确的模块保持不变。
        assert_eq!(fix_merges(&fixed).unwrap(), fixed);
        let broken = [&header[..], &merge, &label].concat();
        assert!(fix_merges(&broken).is_err());
    }

    #[test]
    fn float_arithmetic_is_marked_no_contraction() {
        let header = [0x0723_0203, 0x0001_0300, 0, 100, 0];
        let decorate = [(3 << 16) | OP_DECORATE, 5, 11];
        let float_type = [(3 << 16) | 22, 2, 32];
        let multiply = [(5 << 16) | OP_FMUL, 2, 7, 3, 4];
        let add = [(5 << 16) | OP_FADD, 2, 8, 7, 4];
        let input = [&header[..], &decorate, &float_type, &multiply, &add].concat();
        let output = forbid_contraction(&input).unwrap();
        let expected = [
            &header[..],
            &decorate,
            &[(3 << 16) | OP_DECORATE, 7, 42],
            &[(3 << 16) | OP_DECORATE, 8, 42],
            &float_type,
            &multiply,
            &add,
        ]
        .concat();
        assert_eq!(output, expected);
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

//! 零依赖 WebAssembly 二进制（`.wasm`）标量数值核 → LLVM IR（`.ll`）编译器前端。
//!
//! 定位与边界：
//! - 支持标准 WebAssembly 1.0 二进制中的 `Type`、`Function`、`Memory`、`Export`、`Code` 与 `Custom`（跳过）段；
//! - 支持全部标量值类型（`i32`、`i64`、`f32`、`f64`）、参数与局部变量（经 `alloca` 产出规范 IR，
//!   配合 `opt -passes=mem2reg` 即可转为标准 SSA）、线性内存（统一作为首个 `ptr %mem` 参数传入）、
//!   整数／浮点算术与比较、窄宽读写（`load`/`store` 含 8/16 位有符号与无符号扩展）、类型转换、
//!   `select`、`drop`、`nop`、`unreachable`、`return`、`call`，以及结构化控制流
//!   `block` / `loop` / `if` / `else` / `end` / `br` / `br_if`；
//! - 遇到尚未实现的段或指令（如 SIMD `0xfd`、引用/GC、异常、原子/线程、多值块、导入段）时
//!   **直接返回明确错误**，不做静默忽略。

use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValType {
    I32,
    I64,
    F32,
    F64,
}

impl ValType {
    fn from_byte(b: u8) -> Result<Self, String> {
        match b {
            0x7f => Ok(Self::I32),
            0x7e => Ok(Self::I64),
            0x7d => Ok(Self::F32),
            0x7c => Ok(Self::F64),
            other => Err(format!("不支持的 WASM 值类型 0x{other:02x}")),
        }
    }

    fn llvm(self) -> &'static str {
        match self {
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F32 => "float",
            Self::F64 => "double",
        }
    }

    fn zero(self) -> &'static str {
        match self {
            Self::I32 | Self::I64 => "0",
            Self::F32 | Self::F64 => "0.0",
        }
    }
}

#[derive(Clone, Debug)]
struct FuncType {
    params: Vec<ValType>,
    results: Vec<ValType>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn byte(&mut self) -> Result<u8, String> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| format!("WASM 在字节偏移 {} 处意外结束", self.pos))?;
        self.pos += 1;
        Ok(b)
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "WASM 长度溢出".to_string())?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| format!("WASM 在偏移 {} 处截断（需要 {n} 字节）", self.pos))?;
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let (mut res, mut shift) = (0u32, 0u32);
        loop {
            let b = self.byte()?;
            if shift >= 35 {
                return Err("LEB128 u32 编码超长".into());
            }
            res |= u32::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(res);
            }
            shift += 7;
        }
    }

    fn i32(&mut self) -> Result<i32, String> {
        let (mut res, mut shift) = (0i64, 0u32);
        loop {
            let b = self.byte()?;
            if shift >= 35 {
                return Err("LEB128 i32 编码超长".into());
            }
            res |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    res |= !0i64 << shift;
                }
                return Ok(res as i32);
            }
        }
    }

    fn i64(&mut self) -> Result<i64, String> {
        let (mut res, mut shift) = (0i64, 0u32);
        loop {
            let b = self.byte()?;
            if shift >= 70 {
                return Err("LEB128 i64 编码超长".into());
            }
            res |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    res |= !0i64 << shift;
                }
                return Ok(res);
            }
        }
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b = self.bytes(4)?;
        Ok(f32::from_le_bytes(b.try_into().expect("4 bytes")))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let b = self.bytes(8)?;
        Ok(f64::from_le_bytes(b.try_into().expect("8 bytes")))
    }

    fn name(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let slice = self.bytes(len)?;
        std::str::from_utf8(slice)
            .map(str::to_string)
            .map_err(|e| format!("WASM 名称不是合法 UTF-8：{e}"))
    }
}

#[derive(Clone, Debug)]
struct Val {
    name: String,
    ty: ValType,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameKind {
    Function,
    Block,
    Loop,
    If,
}

struct Frame {
    kind: FrameKind,
    result: Option<ValType>,
    result_slot: Option<String>,
    /// `br` 跳往的目标标签（`loop` 为头部，其余为结束标签）。
    branch_label: String,
    end_label: String,
    else_label: Option<String>,
    saw_else: bool,
    stack_height: usize,
    unreachable: bool,
}

fn fmt_f32_llvm(v: f32) -> String {
    format!("0x{:016x}", (f64::from(v)).to_bits())
}

fn fmt_f64_llvm(v: f64) -> String {
    format!("0x{:016x}", v.to_bits())
}

fn sanitize_symbol(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() { "_fn".into() } else { out }
}

struct ModuleInfo<'a> {
    types: &'a [FuncType],
    func_types: &'a [u32],
    func_names: &'a [String],
}

struct Emitter<'a> {
    module: &'a ModuleInfo<'a>,
    ir: String,
    decls: Vec<&'static str>,
    next_id: usize,
    locals: Vec<ValType>,
    stack: Vec<Val>,
    frames: Vec<Frame>,
    ret_ty: Option<ValType>,
}

impl<'a> Emitter<'a> {
    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("%{prefix}{id}")
    }

    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("{prefix}{id}")
    }

    fn need_decl(&mut self, decl: &'static str) {
        if !self.decls.contains(&decl) {
            self.decls.push(decl);
        }
    }

    fn pop(&mut self) -> Result<Val, String> {
        let min_h = self.frames.last().map_or(0, |f| f.stack_height);
        if self.stack.len() <= min_h {
            if self.is_unreachable() {
                return Ok(Val {
                    name: "0".into(),
                    ty: ValType::I32,
                });
            }
            return Err("WASM 操作数栈下溢".into());
        }
        Ok(self.stack.pop().expect("checked"))
    }

    fn is_unreachable(&self) -> bool {
        self.frames.last().is_some_and(|f| f.unreachable)
    }

    fn set_unreachable(&mut self) {
        if let Some(f) = self.frames.last_mut() {
            f.unreachable = true;
            self.stack.truncate(f.stack_height);
        }
    }

    fn binop(&mut self, op: &str, ty: ValType) -> Result<(), String> {
        if self.is_unreachable() {
            return Ok(());
        }
        let rhs = self.pop()?;
        let lhs = self.pop()?;
        let dst = self.fresh("t");
        let _ = writeln!(
            self.ir,
            "  {dst} = {op} {} {}, {}",
            ty.llvm(),
            lhs.name,
            rhs.name
        );
        self.stack.push(Val { name: dst, ty });
        Ok(())
    }

    fn cmpop(&mut self, op: &str, ty: ValType) -> Result<(), String> {
        if self.is_unreachable() {
            return Ok(());
        }
        let rhs = self.pop()?;
        let lhs = self.pop()?;
        let cmp = self.fresh("c");
        let dst = self.fresh("z");
        let _ = writeln!(
            self.ir,
            "  {cmp} = {op} {} {}, {}",
            ty.llvm(),
            lhs.name,
            rhs.name
        );
        let _ = writeln!(self.ir, "  {dst} = zext i1 {cmp} to i32");
        self.stack.push(Val {
            name: dst,
            ty: ValType::I32,
        });
        Ok(())
    }

    fn castop(&mut self, op: &str, from: ValType, to: ValType) -> Result<(), String> {
        if self.is_unreachable() {
            return Ok(());
        }
        let src = self.pop()?;
        let dst = self.fresh("k");
        let _ = writeln!(
            self.ir,
            "  {dst} = {op} {} {} to {}",
            from.llvm(),
            src.name,
            to.llvm()
        );
        self.stack.push(Val { name: dst, ty: to });
        Ok(())
    }

    fn intrinsic1(&mut self, name: &str, ty: ValType, decl: &'static str) -> Result<(), String> {
        if self.is_unreachable() {
            return Ok(());
        }
        self.need_decl(decl);
        let src = self.pop()?;
        let dst = self.fresh("t");
        let _ = writeln!(
            self.ir,
            "  {dst} = call {} @{name}({} {})",
            ty.llvm(),
            ty.llvm(),
            src.name
        );
        self.stack.push(Val { name: dst, ty });
        Ok(())
    }

    fn intrinsic2(&mut self, name: &str, ty: ValType, decl: &'static str) -> Result<(), String> {
        if self.is_unreachable() {
            return Ok(());
        }
        self.need_decl(decl);
        let rhs = self.pop()?;
        let lhs = self.pop()?;
        let dst = self.fresh("t");
        let _ = writeln!(
            self.ir,
            "  {dst} = call {} @{name}({} {}, {} {})",
            ty.llvm(),
            ty.llvm(),
            lhs.name,
            ty.llvm(),
            rhs.name
        );
        self.stack.push(Val { name: dst, ty });
        Ok(())
    }

    fn mem_ptr(&mut self, offset: u32) -> Result<String, String> {
        let base = self.pop()?;
        let ext = self.fresh("idx");
        let _ = writeln!(self.ir, "  {ext} = zext i32 {} to i64", base.name);
        let total = if offset == 0 {
            ext
        } else {
            let off = self.fresh("off");
            let _ = writeln!(self.ir, "  {off} = add nuw i64 {ext}, {offset}");
            off
        };
        let ptr = self.fresh("p");
        let _ = writeln!(
            self.ir,
            "  {ptr} = getelementptr inbounds i8, ptr %mem, i64 {total}"
        );
        Ok(ptr)
    }

    fn load(
        &mut self,
        offset: u32,
        mem_ty: &str,
        ext: Option<&str>,
        out_ty: ValType,
    ) -> Result<(), String> {
        if self.is_unreachable() {
            return Ok(());
        }
        let ptr = self.mem_ptr(offset)?;
        let raw = self.fresh("ld");
        let _ = writeln!(self.ir, "  {raw} = load {mem_ty}, ptr {ptr}, align 1");
        let dst = if let Some(ext_op) = ext {
            let w = self.fresh("ext");
            let _ = writeln!(
                self.ir,
                "  {w} = {ext_op} {mem_ty} {raw} to {}",
                out_ty.llvm()
            );
            w
        } else {
            raw
        };
        self.stack.push(Val {
            name: dst,
            ty: out_ty,
        });
        Ok(())
    }

    fn store(
        &mut self,
        offset: u32,
        val_ty: ValType,
        mem_ty: &str,
        trunc: bool,
    ) -> Result<(), String> {
        if self.is_unreachable() {
            return Ok(());
        }
        let val = self.pop()?;
        let ptr = self.mem_ptr(offset)?;
        let stored = if trunc {
            let tr = self.fresh("tr");
            let _ = writeln!(
                self.ir,
                "  {tr} = trunc {} {} to {mem_ty}",
                val_ty.llvm(),
                val.name
            );
            tr
        } else {
            val.name
        };
        let _ = writeln!(self.ir, "  store {mem_ty} {stored}, ptr {ptr}, align 1");
        Ok(())
    }

    fn read_block_type(&self, r: &mut Reader<'_>) -> Result<Option<ValType>, String> {
        let b = r.byte()?;
        match b {
            0x40 => Ok(None),
            0x7c..=0x7f => Ok(Some(ValType::from_byte(b)?)),
            other => Err(format!("不支持多值或索引块类型 0x{other:02x}")),
        }
    }

    fn emit_branch_to(&mut self, depth: u32, allocas: &mut String) -> Result<(), String> {
        let _ = allocas;
        let len = self.frames.len();
        let target_idx = len
            .checked_sub(1 + depth as usize)
            .ok_or_else(|| format!("br 深度 {depth} 越界"))?;
        let target_kind = self.frames[target_idx].kind;
        let target_result = self.frames[target_idx].result;
        let target_slot = self.frames[target_idx].result_slot.clone();
        let target_label = self.frames[target_idx].branch_label.clone();
        if target_kind == FrameKind::Function {
            if let Some(rt) = target_result {
                let v = self.pop()?;
                let _ = writeln!(self.ir, "  ret {} {}", rt.llvm(), v.name);
            } else {
                self.ir.push_str("  ret void\n");
            }
            return Ok(());
        }
        if target_kind != FrameKind::Loop
            && let (Some(rt), Some(slot)) = (target_result, target_slot)
        {
            let v = self.pop()?;
            let _ = writeln!(self.ir, "  store {} {}, ptr {slot}", rt.llvm(), v.name);
        }
        let _ = writeln!(self.ir, "  br label %{target_label}");
        Ok(())
    }
}

/// 将 WebAssembly 标量数值核二进制（`.wasm`）编译为 LLVM IR 文本（`.ll`）。
pub fn lower_wasm(wasm: &[u8]) -> Result<String, String> {
    if wasm.len() < 8 || &wasm[0..4] != b"\0asm" {
        return Err("输入不是合法的 WebAssembly 二进制（缺少 \\0asm 魔数）".into());
    }
    let version = u32::from_le_bytes(wasm[4..8].try_into().expect("4 bytes"));
    if version != 1 {
        return Err(format!("不支持的 WASM 版本 {version}（仅支持版本 1）"));
    }

    let mut r = Reader::new(&wasm[8..]);
    let mut types = Vec::new();
    let mut func_types = Vec::new();
    let mut exports: Vec<(String, u8, u32)> = Vec::new();
    let mut bodies: Vec<&[u8]> = Vec::new();

    while r.remaining() > 0 {
        let sec_id = r.byte()?;
        let sec_len = r.u32()? as usize;
        let payload = r.bytes(sec_len)?;
        let mut sr = Reader::new(payload);
        match sec_id {
            0 => {} // Custom 段跳过
            1 => {
                let count = sr.u32()?;
                for _ in 0..count {
                    let tag = sr.byte()?;
                    if tag != 0x60 {
                        return Err(format!("不支持的类型标记 0x{tag:02x}"));
                    }
                    let np = sr.u32()?;
                    let mut params = Vec::with_capacity(np as usize);
                    for _ in 0..np {
                        params.push(ValType::from_byte(sr.byte()?)?);
                    }
                    let nr = sr.u32()?;
                    if nr > 1 {
                        return Err("暂不支持多返回值函数".into());
                    }
                    let mut results = Vec::with_capacity(nr as usize);
                    for _ in 0..nr {
                        results.push(ValType::from_byte(sr.byte()?)?);
                    }
                    types.push(FuncType { params, results });
                }
            }
            3 => {
                let count = sr.u32()?;
                for _ in 0..count {
                    func_types.push(sr.u32()?);
                }
            }
            5 => {} // Memory 段：统一映射为 ptr %mem 参数
            7 => {
                let count = sr.u32()?;
                for _ in 0..count {
                    let name = sr.name()?;
                    let kind = sr.byte()?;
                    let idx = sr.u32()?;
                    exports.push((name, kind, idx));
                }
            }
            10 => {
                let count = sr.u32()?;
                for _ in 0..count {
                    let body_len = sr.u32()? as usize;
                    bodies.push(sr.bytes(body_len)?);
                }
            }
            other => {
                return Err(format!(
                    "不支持的 WASM 段 ID {other}（当前仅支持 Type/Function/Memory/Export/Code 标量核子集）"
                ));
            }
        }
    }

    if func_types.len() != bodies.len() {
        return Err("WASM Function 段与 Code 段函数数量不一致".into());
    }

    let mut func_names: Vec<String> = (0..func_types.len())
        .map(|i| format!("wasm_fn_{i}"))
        .collect();
    for (name, kind, idx) in &exports {
        if *kind == 0
            && let Some(slot) = func_names.get_mut(*idx as usize)
        {
            *slot = sanitize_symbol(name);
        }
    }

    let info = ModuleInfo {
        types: &types,
        func_types: &func_types,
        func_names: &func_names,
    };

    let mut all_decls: Vec<&'static str> = Vec::new();
    let mut out =
        String::from("; Generated by nncoss-gpuc wasm (scalar numeric kernel subset)\n\n");

    for (fi, (&type_idx, &body)) in func_types.iter().zip(&bodies).enumerate() {
        let fty = types
            .get(type_idx as usize)
            .ok_or_else(|| format!("函数 {fi} 的类型下标 {type_idx} 越界"))?;
        let mut br = Reader::new(body);
        let mut locals = fty.params.clone();
        let local_groups = br.u32()?;
        for _ in 0..local_groups {
            let cnt = br.u32()?;
            let ty = ValType::from_byte(br.byte()?)?;
            for _ in 0..cnt {
                locals.push(ty);
            }
        }

        let ret_ty = fty.results.first().copied();
        let mut allocas = String::new();
        for (li, &lty) in locals.iter().enumerate() {
            let _ = writeln!(allocas, "  %l{li} = alloca {}", lty.llvm());
            if li < fty.params.len() {
                let _ = writeln!(allocas, "  store {} %arg{li}, ptr %l{li}", lty.llvm());
            } else {
                let _ = writeln!(allocas, "  store {} {}, ptr %l{li}", lty.llvm(), lty.zero());
            }
        }

        let mut em = Emitter {
            module: &info,
            ir: String::new(),
            decls: Vec::new(),
            next_id: 0,
            locals,
            stack: Vec::new(),
            frames: vec![Frame {
                kind: FrameKind::Function,
                result: ret_ty,
                result_slot: None,
                branch_label: "fn_end".into(),
                end_label: "fn_end".into(),
                else_label: None,
                saw_else: false,
                stack_height: 0,
                unreachable: false,
            }],
            ret_ty,
        };

        while br.remaining() > 0 {
            let op = br.byte()?;
            match op {
                0x00 => {
                    if !em.is_unreachable() {
                        em.ir.push_str("  unreachable\n");
                        em.set_unreachable();
                    }
                }
                0x01 => {} // nop
                0x02..=0x04 => {
                    let bty = em.read_block_type(&mut br)?;
                    let kind = match op {
                        0x02 => FrameKind::Block,
                        0x03 => FrameKind::Loop,
                        _ => FrameKind::If,
                    };
                    let end_label = em.fresh_label("end_");
                    let result_slot = bty.map(|t| {
                        let slot = em.fresh("blk_");
                        let _ = writeln!(allocas, "  {slot} = alloca {}", t.llvm());
                        slot
                    });
                    if em.is_unreachable() {
                        let branch_label = end_label.clone();
                        let else_label = (kind == FrameKind::If).then(|| em.fresh_label("else_"));
                        em.frames.push(Frame {
                            kind,
                            result: bty,
                            result_slot,
                            branch_label,
                            end_label,
                            else_label,
                            saw_else: false,
                            stack_height: em.stack.len(),
                            unreachable: true,
                        });
                    } else if kind == FrameKind::Loop {
                        let head = em.fresh_label("loop_");
                        let _ = writeln!(em.ir, "  br label %{head}\n{head}:");
                        em.frames.push(Frame {
                            kind,
                            result: bty,
                            result_slot,
                            branch_label: head,
                            end_label,
                            else_label: None,
                            saw_else: false,
                            stack_height: em.stack.len(),
                            unreachable: false,
                        });
                    } else if kind == FrameKind::If {
                        let cond = em.pop()?;
                        let nz = em.fresh("if_");
                        let then_l = em.fresh_label("then_");
                        let else_l = em.fresh_label("else_");
                        let _ = writeln!(em.ir, "  {nz} = icmp ne i32 {}, 0", cond.name);
                        let _ = writeln!(
                            em.ir,
                            "  br i1 {nz}, label %{then_l}, label %{else_l}\n{then_l}:"
                        );
                        em.frames.push(Frame {
                            kind,
                            result: bty,
                            result_slot,
                            branch_label: end_label.clone(),
                            end_label,
                            else_label: Some(else_l),
                            saw_else: false,
                            stack_height: em.stack.len(),
                            unreachable: false,
                        });
                    } else {
                        em.frames.push(Frame {
                            kind,
                            result: bty,
                            result_slot,
                            branch_label: end_label.clone(),
                            end_label,
                            else_label: None,
                            saw_else: false,
                            stack_height: em.stack.len(),
                            unreachable: false,
                        });
                    }
                }
                0x05 => {
                    let parent_unreach =
                        em.frames.len() >= 2 && em.frames[em.frames.len() - 2].unreachable;
                    let (result, slot, end_l, else_l, sh, was_unreach) = {
                        let f = em.frames.last_mut().ok_or("孤立的 else 指令")?;
                        if f.kind != FrameKind::If || f.saw_else {
                            return Err("无效的 else 位置".into());
                        }
                        f.saw_else = true;
                        let u = f.unreachable;
                        f.unreachable = parent_unreach;
                        (
                            f.result,
                            f.result_slot.clone(),
                            f.end_label.clone(),
                            f.else_label.clone().expect("if has else"),
                            f.stack_height,
                            u,
                        )
                    };
                    if !was_unreach {
                        if let (Some(rt), Some(sl)) = (result, slot) {
                            let v = em.pop()?;
                            let _ = writeln!(em.ir, "  store {} {}, ptr {sl}", rt.llvm(), v.name);
                        }
                        let _ = writeln!(em.ir, "  br label %{end_l}");
                    }
                    em.stack.truncate(sh);
                    let _ = writeln!(em.ir, "{else_l}:");
                }
                0x0b => {
                    let frame = em.frames.pop().ok_or("多余的 end 指令")?;
                    if frame.kind == FrameKind::Function {
                        if !frame.unreachable {
                            if let Some(rt) = em.ret_ty {
                                let v = if em.stack.len() > frame.stack_height {
                                    em.stack.pop().expect("checked").name
                                } else {
                                    rt.zero().into()
                                };
                                let _ = writeln!(em.ir, "  ret {} {v}", rt.llvm());
                            } else {
                                em.ir.push_str("  ret void\n");
                            }
                        }
                        break;
                    }
                    if !frame.unreachable {
                        if let (Some(rt), Some(sl)) = (frame.result, &frame.result_slot) {
                            let v = em.stack.pop().ok_or("块结束缺少返回值")?;
                            let _ = writeln!(em.ir, "  store {} {}, ptr {sl}", rt.llvm(), v.name);
                        }
                        let _ = writeln!(em.ir, "  br label %{}", frame.end_label);
                    }
                    if frame.kind == FrameKind::If
                        && !frame.saw_else
                        && let Some(else_l) = &frame.else_label
                    {
                        let _ = writeln!(em.ir, "{else_l}:\n  br label %{}", frame.end_label);
                    }
                    em.stack.truncate(frame.stack_height);
                    let _ = writeln!(em.ir, "{}:", frame.end_label);
                    let parent_unreach = em.is_unreachable();
                    if !parent_unreach
                        && let (Some(rt), Some(sl)) = (frame.result, frame.result_slot)
                    {
                        let dst = em.fresh("res_");
                        let _ = writeln!(em.ir, "  {dst} = load {}, ptr {sl}", rt.llvm());
                        em.stack.push(Val { name: dst, ty: rt });
                    }
                }
                0x0c => {
                    let depth = br.u32()?;
                    if !em.is_unreachable() {
                        em.emit_branch_to(depth, &mut allocas)?;
                        em.set_unreachable();
                    }
                }
                0x0d => {
                    let depth = br.u32()?;
                    if !em.is_unreachable() {
                        let cond = em.pop()?;
                        let nz = em.fresh("bc_");
                        let cont = em.fresh_label("cont_");
                        let len = em.frames.len();
                        let tidx = len
                            .checked_sub(1 + depth as usize)
                            .ok_or_else(|| format!("br_if 深度 {depth} 越界"))?;
                        let tkind = em.frames[tidx].kind;
                        let tlabel = em.frames[tidx].branch_label.clone();
                        let _ = writeln!(em.ir, "  {nz} = icmp ne i32 {}, 0", cond.name);
                        if tkind == FrameKind::Function
                            || (tkind != FrameKind::Loop && em.frames[tidx].result.is_some())
                        {
                            let taken = em.fresh_label("taken_");
                            let _ = writeln!(
                                em.ir,
                                "  br i1 {nz}, label %{taken}, label %{cont}\n{taken}:"
                            );
                            let saved = em.frames[tidx]
                                .result
                                .and_then(|_| em.stack.last().cloned());
                            if let Some(sv) = saved {
                                em.stack.push(sv);
                            }
                            em.emit_branch_to(depth, &mut allocas)?;
                            let _ = writeln!(em.ir, "{cont}:");
                        } else {
                            let _ = writeln!(
                                em.ir,
                                "  br i1 {nz}, label %{tlabel}, label %{cont}\n{cont}:"
                            );
                        }
                    }
                }
                0x0f => {
                    if !em.is_unreachable() {
                        let depth = (em.frames.len() - 1) as u32;
                        em.emit_branch_to(depth, &mut allocas)?;
                        em.set_unreachable();
                    }
                }
                0x10 => {
                    let idx = br.u32()? as usize;
                    if !em.is_unreachable() {
                        let tidx = *em
                            .module
                            .func_types
                            .get(idx)
                            .ok_or_else(|| format!("call 函数下标 {idx} 越界"))?
                            as usize;
                        let callee_ty = &em.module.types[tidx];
                        let callee_name = em.module.func_names[idx].clone();
                        let mut args = Vec::with_capacity(callee_ty.params.len());
                        for _ in 0..callee_ty.params.len() {
                            args.push(em.pop()?);
                        }
                        args.reverse();
                        let mut sig = String::from("ptr %mem");
                        for a in &args {
                            let _ = write!(sig, ", {} {}", a.ty.llvm(), a.name);
                        }
                        if let Some(&rt) = callee_ty.results.first() {
                            let dst = em.fresh("call_");
                            let _ = writeln!(
                                em.ir,
                                "  {dst} = call {} @{callee_name}({sig})",
                                rt.llvm()
                            );
                            em.stack.push(Val { name: dst, ty: rt });
                        } else {
                            let _ = writeln!(em.ir, "  call void @{callee_name}({sig})");
                        }
                    }
                }
                0x1a => {
                    if !em.is_unreachable() {
                        let _ = em.pop()?;
                    }
                }
                0x1b => {
                    if !em.is_unreachable() {
                        let cond = em.pop()?;
                        let v2 = em.pop()?;
                        let v1 = em.pop()?;
                        let nz = em.fresh("selc_");
                        let dst = em.fresh("sel_");
                        let _ = writeln!(em.ir, "  {nz} = icmp ne i32 {}, 0", cond.name);
                        let _ = writeln!(
                            em.ir,
                            "  {dst} = select i1 {nz}, {} {}, {} {}",
                            v1.ty.llvm(),
                            v1.name,
                            v2.ty.llvm(),
                            v2.name
                        );
                        em.stack.push(Val {
                            name: dst,
                            ty: v1.ty,
                        });
                    }
                }
                0x20 => {
                    let idx = br.u32()? as usize;
                    if !em.is_unreachable() {
                        let ty = *em
                            .locals
                            .get(idx)
                            .ok_or_else(|| format!("local {idx} 越界"))?;
                        let dst = em.fresh("v");
                        let _ = writeln!(em.ir, "  {dst} = load {}, ptr %l{idx}", ty.llvm());
                        em.stack.push(Val { name: dst, ty });
                    }
                }
                0x21 => {
                    let idx = br.u32()? as usize;
                    if !em.is_unreachable() {
                        let ty = *em
                            .locals
                            .get(idx)
                            .ok_or_else(|| format!("local {idx} 越界"))?;
                        let v = em.pop()?;
                        let _ = writeln!(em.ir, "  store {} {}, ptr %l{idx}", ty.llvm(), v.name);
                    }
                }
                0x22 => {
                    let idx = br.u32()? as usize;
                    if !em.is_unreachable() {
                        let ty = *em
                            .locals
                            .get(idx)
                            .ok_or_else(|| format!("local {idx} 越界"))?;
                        let v = em.pop()?;
                        let _ = writeln!(em.ir, "  store {} {}, ptr %l{idx}", ty.llvm(), v.name);
                        em.stack.push(v);
                    }
                }
                0x28..=0x3e => {
                    let _align = br.u32()?;
                    let offset = br.u32()?;
                    match op {
                        0x28 => em.load(offset, "i32", None, ValType::I32)?,
                        0x29 => em.load(offset, "i64", None, ValType::I64)?,
                        0x2a => em.load(offset, "float", None, ValType::F32)?,
                        0x2b => em.load(offset, "double", None, ValType::F64)?,
                        0x2c => em.load(offset, "i8", Some("sext"), ValType::I32)?,
                        0x2d => em.load(offset, "i8", Some("zext"), ValType::I32)?,
                        0x2e => em.load(offset, "i16", Some("sext"), ValType::I32)?,
                        0x2f => em.load(offset, "i16", Some("zext"), ValType::I32)?,
                        0x30 => em.load(offset, "i8", Some("sext"), ValType::I64)?,
                        0x31 => em.load(offset, "i8", Some("zext"), ValType::I64)?,
                        0x32 => em.load(offset, "i16", Some("sext"), ValType::I64)?,
                        0x33 => em.load(offset, "i16", Some("zext"), ValType::I64)?,
                        0x34 => em.load(offset, "i32", Some("sext"), ValType::I64)?,
                        0x35 => em.load(offset, "i32", Some("zext"), ValType::I64)?,
                        0x36 => em.store(offset, ValType::I32, "i32", false)?,
                        0x37 => em.store(offset, ValType::I64, "i64", false)?,
                        0x38 => em.store(offset, ValType::F32, "float", false)?,
                        0x39 => em.store(offset, ValType::F64, "double", false)?,
                        0x3a => em.store(offset, ValType::I32, "i8", true)?,
                        0x3b => em.store(offset, ValType::I32, "i16", true)?,
                        0x3c => em.store(offset, ValType::I64, "i8", true)?,
                        0x3d => em.store(offset, ValType::I64, "i16", true)?,
                        0x3e => em.store(offset, ValType::I64, "i32", true)?,
                        _ => unreachable!(),
                    }
                }
                0x41 => {
                    let v = br.i32()?;
                    if !em.is_unreachable() {
                        em.stack.push(Val {
                            name: v.to_string(),
                            ty: ValType::I32,
                        });
                    }
                }
                0x42 => {
                    let v = br.i64()?;
                    if !em.is_unreachable() {
                        em.stack.push(Val {
                            name: v.to_string(),
                            ty: ValType::I64,
                        });
                    }
                }
                0x43 => {
                    let v = br.f32()?;
                    if !em.is_unreachable() {
                        em.stack.push(Val {
                            name: fmt_f32_llvm(v),
                            ty: ValType::F32,
                        });
                    }
                }
                0x44 => {
                    let v = br.f64()?;
                    if !em.is_unreachable() {
                        em.stack.push(Val {
                            name: fmt_f64_llvm(v),
                            ty: ValType::F64,
                        });
                    }
                }
                0x45 => {
                    if !em.is_unreachable() {
                        let a = em.pop()?;
                        let c = em.fresh("c");
                        let z = em.fresh("z");
                        let _ = writeln!(
                            em.ir,
                            "  {c} = icmp eq i32 {}, 0\n  {z} = zext i1 {c} to i32",
                            a.name
                        );
                        em.stack.push(Val {
                            name: z,
                            ty: ValType::I32,
                        });
                    }
                }
                0x46 => em.cmpop("icmp eq", ValType::I32)?,
                0x47 => em.cmpop("icmp ne", ValType::I32)?,
                0x48 => em.cmpop("icmp slt", ValType::I32)?,
                0x49 => em.cmpop("icmp ult", ValType::I32)?,
                0x4a => em.cmpop("icmp sgt", ValType::I32)?,
                0x4b => em.cmpop("icmp ugt", ValType::I32)?,
                0x4c => em.cmpop("icmp sle", ValType::I32)?,
                0x4d => em.cmpop("icmp ule", ValType::I32)?,
                0x4e => em.cmpop("icmp sge", ValType::I32)?,
                0x4f => em.cmpop("icmp uge", ValType::I32)?,
                0x50 => {
                    if !em.is_unreachable() {
                        let a = em.pop()?;
                        let c = em.fresh("c");
                        let z = em.fresh("z");
                        let _ = writeln!(
                            em.ir,
                            "  {c} = icmp eq i64 {}, 0\n  {z} = zext i1 {c} to i32",
                            a.name
                        );
                        em.stack.push(Val {
                            name: z,
                            ty: ValType::I32,
                        });
                    }
                }
                0x51 => em.cmpop("icmp eq", ValType::I64)?,
                0x52 => em.cmpop("icmp ne", ValType::I64)?,
                0x53 => em.cmpop("icmp slt", ValType::I64)?,
                0x54 => em.cmpop("icmp ult", ValType::I64)?,
                0x55 => em.cmpop("icmp sgt", ValType::I64)?,
                0x56 => em.cmpop("icmp ugt", ValType::I64)?,
                0x57 => em.cmpop("icmp sle", ValType::I64)?,
                0x58 => em.cmpop("icmp ule", ValType::I64)?,
                0x59 => em.cmpop("icmp sge", ValType::I64)?,
                0x5a => em.cmpop("icmp uge", ValType::I64)?,
                0x5b => em.cmpop("fcmp oeq", ValType::F32)?,
                0x5c => em.cmpop("fcmp une", ValType::F32)?,
                0x5d => em.cmpop("fcmp olt", ValType::F32)?,
                0x5e => em.cmpop("fcmp ogt", ValType::F32)?,
                0x5f => em.cmpop("fcmp ole", ValType::F32)?,
                0x60 => em.cmpop("fcmp oge", ValType::F32)?,
                0x61 => em.cmpop("fcmp oeq", ValType::F64)?,
                0x62 => em.cmpop("fcmp une", ValType::F64)?,
                0x63 => em.cmpop("fcmp olt", ValType::F64)?,
                0x64 => em.cmpop("fcmp ogt", ValType::F64)?,
                0x65 => em.cmpop("fcmp ole", ValType::F64)?,
                0x66 => em.cmpop("fcmp oge", ValType::F64)?,
                0x6a => em.binop("add", ValType::I32)?,
                0x6b => em.binop("sub", ValType::I32)?,
                0x6c => em.binop("mul", ValType::I32)?,
                0x6d => em.binop("sdiv", ValType::I32)?,
                0x6e => em.binop("udiv", ValType::I32)?,
                0x6f => em.binop("srem", ValType::I32)?,
                0x70 => em.binop("urem", ValType::I32)?,
                0x71 => em.binop("and", ValType::I32)?,
                0x72 => em.binop("or", ValType::I32)?,
                0x73 => em.binop("xor", ValType::I32)?,
                0x74 => em.binop("shl", ValType::I32)?,
                0x75 => em.binop("ashr", ValType::I32)?,
                0x76 => em.binop("lshr", ValType::I32)?,
                0x7c => em.binop("add", ValType::I64)?,
                0x7d => em.binop("sub", ValType::I64)?,
                0x7e => em.binop("mul", ValType::I64)?,
                0x7f => em.binop("sdiv", ValType::I64)?,
                0x80 => em.binop("udiv", ValType::I64)?,
                0x81 => em.binop("srem", ValType::I64)?,
                0x82 => em.binop("urem", ValType::I64)?,
                0x83 => em.binop("and", ValType::I64)?,
                0x84 => em.binop("or", ValType::I64)?,
                0x85 => em.binop("xor", ValType::I64)?,
                0x86 => em.binop("shl", ValType::I64)?,
                0x87 => em.binop("ashr", ValType::I64)?,
                0x88 => em.binop("lshr", ValType::I64)?,
                0x8b => em.intrinsic1(
                    "llvm.fabs.f32",
                    ValType::F32,
                    "declare float @llvm.fabs.f32(float)",
                )?,
                0x8c => {
                    if !em.is_unreachable() {
                        let a = em.pop()?;
                        let d = em.fresh("t");
                        let _ = writeln!(em.ir, "  {d} = fneg float {}", a.name);
                        em.stack.push(Val {
                            name: d,
                            ty: ValType::F32,
                        });
                    }
                }
                0x91 => em.intrinsic1(
                    "llvm.sqrt.f32",
                    ValType::F32,
                    "declare float @llvm.sqrt.f32(float)",
                )?,
                0x92 => em.binop("fadd", ValType::F32)?,
                0x93 => em.binop("fsub", ValType::F32)?,
                0x94 => em.binop("fmul", ValType::F32)?,
                0x95 => em.binop("fdiv", ValType::F32)?,
                0x96 => em.intrinsic2(
                    "llvm.minimum.f32",
                    ValType::F32,
                    "declare float @llvm.minimum.f32(float, float)",
                )?,
                0x97 => em.intrinsic2(
                    "llvm.maximum.f32",
                    ValType::F32,
                    "declare float @llvm.maximum.f32(float, float)",
                )?,
                0x99 => em.intrinsic1(
                    "llvm.fabs.f64",
                    ValType::F64,
                    "declare double @llvm.fabs.f64(double)",
                )?,
                0x9a => {
                    if !em.is_unreachable() {
                        let a = em.pop()?;
                        let d = em.fresh("t");
                        let _ = writeln!(em.ir, "  {d} = fneg double {}", a.name);
                        em.stack.push(Val {
                            name: d,
                            ty: ValType::F64,
                        });
                    }
                }
                0x9f => em.intrinsic1(
                    "llvm.sqrt.f64",
                    ValType::F64,
                    "declare double @llvm.sqrt.f64(double)",
                )?,
                0xa0 => em.binop("fadd", ValType::F64)?,
                0xa1 => em.binop("fsub", ValType::F64)?,
                0xa2 => em.binop("fmul", ValType::F64)?,
                0xa3 => em.binop("fdiv", ValType::F64)?,
                0xa4 => em.intrinsic2(
                    "llvm.minimum.f64",
                    ValType::F64,
                    "declare double @llvm.minimum.f64(double, double)",
                )?,
                0xa5 => em.intrinsic2(
                    "llvm.maximum.f64",
                    ValType::F64,
                    "declare double @llvm.maximum.f64(double, double)",
                )?,
                0xa7 => em.castop("trunc", ValType::I64, ValType::I32)?,
                0xa8 => em.castop("fptosi", ValType::F32, ValType::I32)?,
                0xa9 => em.castop("fptoui", ValType::F32, ValType::I32)?,
                0xaa => em.castop("fptosi", ValType::F64, ValType::I32)?,
                0xab => em.castop("fptoui", ValType::F64, ValType::I32)?,
                0xac => em.castop("sext", ValType::I32, ValType::I64)?,
                0xad => em.castop("zext", ValType::I32, ValType::I64)?,
                0xae => em.castop("fptosi", ValType::F32, ValType::I64)?,
                0xaf => em.castop("fptoui", ValType::F32, ValType::I64)?,
                0xb0 => em.castop("fptosi", ValType::F64, ValType::I64)?,
                0xb1 => em.castop("fptoui", ValType::F64, ValType::I64)?,
                0xb2 => em.castop("sitofp", ValType::I32, ValType::F32)?,
                0xb3 => em.castop("uitofp", ValType::I32, ValType::F32)?,
                0xb4 => em.castop("sitofp", ValType::I64, ValType::F32)?,
                0xb5 => em.castop("uitofp", ValType::I64, ValType::F32)?,
                0xb6 => em.castop("fptrunc", ValType::F64, ValType::F32)?,
                0xb7 => em.castop("sitofp", ValType::I32, ValType::F64)?,
                0xb8 => em.castop("uitofp", ValType::I32, ValType::F64)?,
                0xb9 => em.castop("sitofp", ValType::I64, ValType::F64)?,
                0xba => em.castop("uitofp", ValType::I64, ValType::F64)?,
                0xbb => em.castop("fpext", ValType::F32, ValType::F64)?,
                0xbc => em.castop("bitcast", ValType::F32, ValType::I32)?,
                0xbd => em.castop("bitcast", ValType::F64, ValType::I64)?,
                0xbe => em.castop("bitcast", ValType::I32, ValType::F32)?,
                0xbf => em.castop("bitcast", ValType::I64, ValType::F64)?,
                other => {
                    return Err(format!(
                        "函数 {} 中遇到不支持的 WASM 指令 0x{other:02x}（当前仅支持标量数值核子集，不含 SIMD/GC/异常/线程）",
                        func_names[fi]
                    ));
                }
            }
        }

        if !em.frames.is_empty() {
            return Err(format!("函数 {} 缺少闭合的 end 指令", func_names[fi]));
        }
        for d in em.decls {
            if !all_decls.contains(&d) {
                all_decls.push(d);
            }
        }
        let ret_str = ret_ty.map_or("void", ValType::llvm);
        let mut params_str = String::from("ptr %mem");
        for (pi, &pt) in fty.params.iter().enumerate() {
            let _ = write!(params_str, ", {} %arg{pi}", pt.llvm());
        }
        let _ = writeln!(
            out,
            "define {ret_str} @{}({params_str}) {{\nentry:\n{allocas}{}}}\n",
            func_names[fi], em.ir
        );
    }

    if !all_decls.is_empty() {
        let mut header = String::new();
        for d in all_decls {
            let _ = writeln!(header, "{d}");
        }
        header.push('\n');
        out.insert_str(0, &header);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(id: u8, body: &[u8]) -> Vec<u8> {
        let mut v = vec![id, body.len() as u8];
        v.extend_from_slice(body);
        v
    }

    #[test]
    fn lowers_scalar_axpy_loop_and_rejects_simd() {
        // (func (export "axpy") (param $n i32) (param $dst i32) (param $src i32) (param $a f32)
        //   (local $i i32) ...)
        let mut wasm = vec![0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0];
        // Type 0: (i32, i32, i32, f32) -> ()
        wasm.extend(section(1, &[1, 0x60, 4, 0x7f, 0x7f, 0x7f, 0x7d, 0]));
        wasm.extend(section(3, &[1, 0]));
        wasm.extend(section(5, &[1, 0, 1]));
        wasm.extend(section(7, &[1, 4, b'a', b'x', b'p', b'y', 0, 0]));
        let body: Vec<u8> = vec![
            1, 1, 0x7f, // 1 local i32 ($i = 4)
            0x02, 0x40, // block
            0x03, 0x40, // loop
            0x20, 4, 0x20, 0, 0x4f, // i >= n (u)
            0x0d, 1, // br_if 1 (break)
            0x20, 1, 0x20, 4, 0x41, 2, 0x74, 0x6a, // dst + (i << 2)
            0x20, 1, 0x20, 4, 0x41, 2, 0x74, 0x6a, 0x2a, 2, 0, // f32.load
            0x20, 2, 0x20, 4, 0x41, 2, 0x74, 0x6a, 0x2a, 2, 0, // f32.load
            0x20, 3, 0x94, 0x92, // * a + dst[i]
            0x38, 2, 0, // f32.store
            0x20, 4, 0x41, 1, 0x6a, 0x21, 4, // i += 1
            0x0c, 0, // br 0 (continue)
            0x0b, 0x0b, // end loop, end block
            0x0b, // end func
        ];
        let mut code = vec![1, body.len() as u8];
        code.extend(&body);
        wasm.extend(section(10, &code));

        let ir = lower_wasm(&wasm).unwrap();
        assert!(
            ir.contains(
                "define void @axpy(ptr %mem, i32 %arg0, i32 %arg1, i32 %arg2, float %arg3)"
            )
        );
        assert!(ir.contains("fmul float"));
        assert!(ir.contains("fadd float"));
        assert!(ir.contains("br label %loop_"));

        // Verify unsupported SIMD opcode 0xfd returns clear error
        let mut bad = vec![0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0];
        bad.extend(section(1, &[1, 0x60, 0, 0]));
        bad.extend(section(3, &[1, 0]));
        bad.extend(section(10, &[1, 3, 0, 0xfd, 0x0b]));
        let err = lower_wasm(&bad).unwrap_err();
        assert!(err.contains("0xfd"));
    }
}

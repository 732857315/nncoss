//! 给除法与开方不是正确舍入的设备用的 SPIR-V 改写。
//!
//! Vulkan 只要求除法的误差不超过 2.5 ULP，开方的误差由 1 / inversesqrt 推出，NVIDIA 与 Intel 的驱动
//! 用倒数近似实现，符合规范但与 CPU 的 IEEE 运算不同，也没有可以关闭的选项。这里把内核中的每个
//! f32 除法与开方换成对一个函数的调用：先用设备的运算得到近似的商或根，再用 32 位整数算出余数，
//! 修正到向下取整的结果并按就近舍入。整数运算在任何设备上都精确，结果与 CPU 逐位相同。

const MAGIC: u32 = 0x0723_0203;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_BITCAST: u32 = 124;
const OP_IADD: u32 = 128;
const OP_ISUB: u32 = 130;
const OP_IMUL: u32 = 132;
const OP_FDIV: u32 = 136;
const OP_LOGICAL_AND: u32 = 167;
const OP_SELECT: u32 = 169;
const OP_UGREATER_THAN: u32 = 172;
const OP_UGREATER_THAN_EQUAL: u32 = 174;
const OP_ULESS_THAN: u32 = 176;
const OP_SHIFT_RIGHT: u32 = 194;
const OP_SHIFT_LEFT: u32 = 196;
const OP_OR: u32 = 197;
const OP_XOR: u32 = 198;
const OP_AND: u32 = 199;
const OP_LABEL: u32 = 248;
const OP_RETURN_VALUE: u32 = 254;
/// GLSL.std.450 的 Sqrt。
const GLSL_SQRT: u32 = 31;

/// 近似值先减去这么多 ULP，再用 8、4、2、1 四步加回来：近似值的误差在 ±7 ULP 以内时结果正确，
/// 大于 Vulkan 允许的误差（除法 2.5 ULP，开方约 4.5 ULP）。
const BIAS: u32 = 8;

fn instruction(opcode: u32, operands: &[u32]) -> Vec<u32> {
    let mut words = vec![((operands.len() as u32 + 1) << 16) | opcode];
    words.extend_from_slice(operands);
    words
}

/// 新增的类型、常量与函数体。
struct Builder {
    next: u32,
    globals: Vec<u32>,
    code: Vec<u32>,
    float: u32,
    uint: u32,
    boolean: u32,
    constants: Vec<(u32, u32)>,
}

impl Builder {
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn constant(&mut self, value: u32) -> u32 {
        if let Some((_, id)) = self.constants.iter().find(|(known, _)| *known == value) {
            return *id;
        }
        let id = self.id();
        self.globals
            .extend(instruction(OP_CONSTANT, &[self.uint, id, value]));
        self.constants.push((value, id));
        id
    }

    fn emit(&mut self, opcode: u32, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut all = vec![ty, id];
        all.extend_from_slice(operands);
        self.code.extend(instruction(opcode, &all));
        id
    }

    /// 结果为 u32 的二元运算。
    fn int(&mut self, opcode: u32, left: u32, right: u32) -> u32 {
        self.emit(opcode, self.uint, &[left, right])
    }

    /// 结果为 u32、右操作数为常量的二元运算。
    fn int_const(&mut self, opcode: u32, left: u32, right: u32) -> u32 {
        let right = self.constant(right);
        self.int(opcode, left, right)
    }

    fn compare(&mut self, opcode: u32, left: u32, right: u32) -> u32 {
        self.emit(opcode, self.boolean, &[left, right])
    }

    fn select(&mut self, ty: u32, condition: u32, yes: u32, no: u32) -> u32 {
        self.emit(OP_SELECT, ty, &[condition, yes, no])
    }

    /// 条件为真时 1，否则 0。
    fn flag(&mut self, condition: u32) -> u32 {
        let (one, zero) = (self.constant(1), self.constant(0));
        self.select(self.uint, condition, one, zero)
    }

    fn bits(&mut self, value: u32) -> u32 {
        self.emit(OP_BITCAST, self.uint, &[value])
    }

    fn value(&mut self, bits: u32) -> u32 {
        self.emit(OP_BITCAST, self.float, &[bits])
    }

    /// 尾数取自 `bits`、指数为 2^power（power 为 0 或 1 的 id）的正数。
    fn with_exponent(&mut self, mantissa: u32, power: u32) -> u32 {
        let exponent = self.int_const(OP_IADD, power, 127);
        let exponent = self.int_const(OP_SHIFT_LEFT, exponent, 23);
        let bits = self.int(OP_OR, mantissa, exponent);
        self.value(bits)
    }

    /// 把 [1, 2) 中的近似值换成 [2^23, 2^24) 中的整数，加上 `offset`，再减去 [`BIAS`]。
    fn estimate(&mut self, approximate: u32, offset: i32) -> u32 {
        let bits = self.bits(approximate);
        let shift = 0x3f80_0000u32 - 0x0080_0000 + BIAS;
        self.int_const(OP_ISUB, bits, shift.wrapping_sub(offset as u32))
    }

    fn begin(&mut self, function_type: u32, parameters: usize) -> (u32, Vec<u32>) {
        let function = self.id();
        self.code.extend(instruction(
            OP_FUNCTION,
            &[self.float, function, 0, function_type],
        ));
        let parameters = (0..parameters)
            .map(|_| {
                let id = self.id();
                self.code
                    .extend(instruction(OP_FUNCTION_PARAMETER, &[self.float, id]));
                id
            })
            .collect();
        let label = self.id();
        self.code.extend(instruction(OP_LABEL, &[label]));
        (function, parameters)
    }

    fn end(&mut self, value: u32) {
        self.code.extend(instruction(OP_RETURN_VALUE, &[value]));
        self.code.extend(instruction(OP_FUNCTION_END, &[]));
    }

    /// (float, float) -> float 或 (float) -> float，已有时不能重复声明。
    fn function_type(&mut self, types: &[(Vec<u32>, u32)], parameters: usize) -> u32 {
        let wanted = vec![self.float; parameters + 1];
        if let Some((_, id)) = types.iter().find(|(operands, _)| *operands == wanted) {
            return *id;
        }
        let id = self.id();
        let mut operands = vec![id];
        operands.extend(wanted);
        self.globals
            .extend(instruction(OP_TYPE_FUNCTION, &operands));
        id
    }

    /// 1 <= exponent <= 254（规格化数）。
    fn normal(&mut self, exponent: u32) -> u32 {
        let below = self.int_const(OP_ISUB, exponent, 1);
        let limit = self.constant(254);
        self.compare(OP_ULESS_THAN, below, limit)
    }

    /// 正确舍入的 x / y。商或操作数不是规格化数时（零、次正规数、无穷大、NaN）用设备的结果。
    fn divide(&mut self, function_type: u32, offset: i32) -> u32 {
        let (function, parameters) = self.begin(function_type, 2);
        let (x, y) = (parameters[0], parameters[1]);
        let (xb, yb) = (self.bits(x), self.bits(y));
        let parts = |builder: &mut Self, bits: u32| {
            let exponent = builder.int_const(OP_SHIFT_RIGHT, bits, 23);
            let exponent = builder.int_const(OP_AND, exponent, 255);
            let mantissa = builder.int_const(OP_AND, bits, 0x007f_ffff);
            (exponent, mantissa)
        };
        let (ex, fx) = parts(self, xb);
        let (ey, fy) = parts(self, yb);
        // x 的尾数较小时放大一倍，商总在 [1, 2) 中。
        let smaller = self.compare(OP_ULESS_THAN, fx, fy);
        let shift = self.flag(smaller);
        let zero = self.constant(0);
        let numerator = self.with_exponent(fx, shift);
        let denominator = self.with_exponent(fy, zero);
        let approximate = self.emit(OP_FDIV, self.float, &[numerator, denominator]);
        let mut quotient = self.estimate(approximate, offset);
        // 余数 = mx·2^(23+shift) − 商·my，真实值在 [0, 16·my) 中，按 2^32 取模的结果就是它。
        let mx = self.int_const(OP_OR, fx, 0x0080_0000);
        let my = self.int_const(OP_OR, fy, 0x0080_0000);
        let amount = self.int_const(OP_IADD, shift, 23);
        let dividend = self.int(OP_SHIFT_LEFT, mx, amount);
        let product = self.int(OP_IMUL, quotient, my);
        let mut remainder = self.int(OP_ISUB, dividend, product);
        for power in [3u32, 2, 1, 0] {
            let step = self.int_const(OP_SHIFT_LEFT, my, power);
            let enough = self.compare(OP_UGREATER_THAN_EQUAL, remainder, step);
            let less = self.int(OP_ISUB, remainder, step);
            let more = self.int_const(OP_IADD, quotient, 1 << power);
            remainder = self.select(self.uint, enough, less, remainder);
            quotient = self.select(self.uint, enough, more, quotient);
        }
        // 就近舍入；商不可能恰好在两个 f32 正中间。进位到 2^24 时由加法传到指数。
        let twice = self.int_const(OP_SHIFT_LEFT, remainder, 1);
        let up = self.compare(OP_UGREATER_THAN, twice, my);
        let up = self.flag(up);
        let quotient = self.int(OP_IADD, quotient, up);
        let fraction = self.int_const(OP_ISUB, quotient, 0x0080_0000);
        let exponent = self.int_const(OP_IADD, ex, 127);
        let exponent = self.int(OP_ISUB, exponent, ey);
        let exponent = self.int(OP_ISUB, exponent, shift);
        let sign = self.int(OP_XOR, xb, yb);
        let sign = self.int_const(OP_AND, sign, 0x8000_0000);
        let high = self.int_const(OP_SHIFT_LEFT, exponent, 23);
        let magnitude = self.int(OP_IADD, high, fraction);
        let bits = self.int(OP_OR, sign, magnitude);
        let corrected = self.value(bits);
        let native = self.emit(OP_FDIV, self.float, &[x, y]);
        let mut valid = self.normal(ex);
        for exponent in [ey, exponent] {
            let normal = self.normal(exponent);
            valid = self.emit(OP_LOGICAL_AND, self.boolean, &[valid, normal]);
        }
        let result = self.select(self.float, valid, corrected, native);
        self.end(result);
        function
    }

    /// 正确舍入的 sqrt(x)。x 不是正的规格化数时用设备的结果。
    fn square_root(&mut self, function_type: u32, glsl: u32, offset: i32) -> u32 {
        let (function, parameters) = self.begin(function_type, 1);
        let x = parameters[0];
        let xb = self.bits(x);
        let biased = self.int_const(OP_SHIFT_RIGHT, xb, 23);
        let fraction = self.int_const(OP_AND, xb, 0x007f_ffff);
        // 指数为奇数时尾数放大一倍，根总在 [1, 2) 中。
        let parity = self.int_const(OP_AND, biased, 1);
        let odd = self.int_const(OP_XOR, parity, 1);
        let radicand = self.with_exponent(fraction, odd);
        let approximate = self.emit(OP_EXT_INST, self.float, &[glsl, GLSL_SQRT, radicand]);
        let mut root = self.estimate(approximate, offset);
        // 余数 = m·2^(23+odd) − 根²，真实值小于 2^29，按 2^32 取模的结果就是它。
        let mantissa = self.int_const(OP_OR, fraction, 0x0080_0000);
        let amount = self.int_const(OP_IADD, odd, 23);
        let target = self.int(OP_SHIFT_LEFT, mantissa, amount);
        let square = self.int(OP_IMUL, root, root);
        let mut remainder = self.int(OP_ISUB, target, square);
        for power in [3u32, 2, 1, 0] {
            // (根 + k)² − 根² = 2k·根 + k²
            let step = self.int_const(OP_SHIFT_LEFT, root, power + 1);
            let step = self.int_const(OP_IADD, step, 1 << (2 * power));
            let enough = self.compare(OP_UGREATER_THAN_EQUAL, remainder, step);
            let less = self.int(OP_ISUB, remainder, step);
            let more = self.int_const(OP_IADD, root, 1 << power);
            remainder = self.select(self.uint, enough, less, remainder);
            root = self.select(self.uint, enough, more, root);
        }
        // (根 + 1/2)² = 根² + 根 + 1/4，余数大于根时进位；不可能恰好在正中间。
        let up = self.compare(OP_UGREATER_THAN, remainder, root);
        let up = self.flag(up);
        let root = self.int(OP_IADD, root, up);
        let fraction = self.int_const(OP_ISUB, root, 0x0080_0000);
        let exponent = self.int_const(OP_IADD, biased, 127);
        let exponent = self.int(OP_ISUB, exponent, odd);
        let exponent = self.int_const(OP_SHIFT_RIGHT, exponent, 1);
        let high = self.int_const(OP_SHIFT_LEFT, exponent, 23);
        let bits = self.int(OP_IADD, high, fraction);
        let corrected = self.value(bits);
        let native = self.emit(OP_EXT_INST, self.float, &[glsl, GLSL_SQRT, x]);
        // 符号位为 1 时 biased >= 256，不在 [1, 254] 中。
        let valid = self.normal(biased);
        let result = self.select(self.float, valid, corrected, native);
        self.end(result);
        function
    }
}

/// 把模块中的每个 f32 除法与开方换成正确舍入的实现，其余指令不变。
///
/// `estimate_offset` 加在近似值上（单位 ULP），只用于测试：除法在 ±4、开方在 ±2 以内时，
/// 不论设备自己的误差多大（在 Vulkan 允许的范围内），结果都应当不变。平时传 0。
pub fn correct_rounding(words: &[u32], estimate_offset: i32) -> Result<Vec<u32>, String> {
    if words.len() < 5 || words[0] != MAGIC {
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
    let opcode = |instruction: &[u32]| instruction[0] & 0xffff;
    let (mut float, mut uint, mut boolean, mut glsl) = (None, None, None, None);
    let mut double = None;
    let mut function_types = Vec::new();
    for instruction in &instructions {
        match (opcode(instruction), &instruction[1..]) {
            (OP_TYPE_FLOAT, [id, 32]) => float = Some(*id),
            (OP_TYPE_FLOAT, [id, 64]) => double = Some(*id),
            (OP_TYPE_INT, [id, 32, 0]) => uint = Some(*id),
            (OP_TYPE_BOOL, [id]) => boolean = Some(*id),
            (OP_TYPE_FUNCTION, [id, operands @ ..]) => {
                function_types.push((operands.to_vec(), *id));
            }
            (OP_EXT_INST_IMPORT, [id, name @ ..]) => {
                let name: Vec<u8> = name.iter().flat_map(|word| word.to_le_bytes()).collect();
                if name.starts_with(b"GLSL.std.450\0") {
                    glsl = Some(*id);
                }
            }
            _ => {}
        }
    }
    // 混合精度内核（例如 DeltaNet 门控）仅修正 f32；f64 指令保持原类型和操作数。
    let is_double = |i: &[u32]| double.is_some() && i.get(1).copied() == double;
    let is_division =
        |instruction: &[u32]| opcode(instruction) == OP_FDIV && !is_double(instruction);
    let is_root = |instruction: &[u32]| {
        opcode(instruction) == OP_EXT_INST
            && instruction.len() == 6
            && Some(instruction[3]) == glsl
            && instruction[4] == GLSL_SQRT
            && !is_double(instruction)
    };
    let divides = instructions.iter().any(|i| is_division(i));
    let roots = instructions.iter().any(|i| is_root(i));
    if !divides && !roots {
        return Ok(words.to_vec());
    }
    let float = float.ok_or("模块中有除法或开方，却没有 32 位浮点类型")?;
    if let Some(other) = instructions
        .iter()
        .find(|i| (is_division(i) || is_root(i)) && i[1] != float)
    {
        return Err(format!(
            "只支持标量 f32 的除法与开方，指令的类型编号是 {}",
            other[1]
        ));
    }
    let mut builder = Builder {
        next: words[3],
        globals: Vec::new(),
        code: Vec::new(),
        float,
        uint: 0,
        boolean: 0,
        constants: Vec::new(),
    };
    builder.uint = uint.unwrap_or_else(|| {
        let id = builder.id();
        builder
            .globals
            .extend(instruction(OP_TYPE_INT, &[id, 32, 0]));
        id
    });
    builder.boolean = boolean.unwrap_or_else(|| {
        let id = builder.id();
        builder.globals.extend(instruction(OP_TYPE_BOOL, &[id]));
        id
    });
    let division = divides.then(|| {
        let ty = builder.function_type(&function_types, 2);
        builder.divide(ty, estimate_offset)
    });
    let root = glsl.filter(|_| roots).map(|glsl| {
        let ty = builder.function_type(&function_types, 1);
        builder.square_root(ty, glsl, estimate_offset)
    });
    // 新的类型与常量放在第一个函数之前，新的函数放在模块末尾。
    let mut output = words[..5].to_vec();
    output[3] = builder.next;
    let mut declared = false;
    for current in &instructions {
        if !declared && opcode(current) == OP_FUNCTION {
            output.extend_from_slice(&builder.globals);
            declared = true;
        }
        match (division, root) {
            (Some(function), _) if is_division(current) => output.extend(instruction(
                OP_FUNCTION_CALL,
                &[current[1], current[2], function, current[3], current[4]],
            )),
            (_, Some(function)) if is_root(current) => output.extend(instruction(
                OP_FUNCTION_CALL,
                &[current[1], current[2], function, current[5]],
            )),
            _ => output.extend_from_slice(current),
        }
    }
    output.extend_from_slice(&builder.code);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: [u32; 5] = [MAGIC, 0x0001_0300, 0, 100, 0];

    fn module(body: &[Vec<u32>]) -> Vec<u32> {
        let mut words = HEADER.to_vec();
        let mut import = vec![9];
        import.extend(
            b"GLSL.std.450\0\0\0\0"
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| u32::from_le_bytes(*bytes)),
        );
        words.extend(instruction(OP_EXT_INST_IMPORT, &import));
        words.extend(instruction(OP_TYPE_FLOAT, &[2, 32]));
        words.extend(instruction(OP_FUNCTION, &[1, 10, 0, 3]));
        words.extend(instruction(OP_LABEL, &[11]));
        for part in body {
            words.extend_from_slice(part);
        }
        words.extend(instruction(OP_FUNCTION_END, &[]));
        words
    }

    fn parse(words: &[u32]) -> Vec<Vec<u32>> {
        let mut result = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            result.push(words[at..at + count].to_vec());
            at += count;
        }
        result
    }

    /// 解释执行模块中的一个函数（只有直线代码），验证真正生成的指令。`rough` 是设备的除法与开方。
    fn evaluate(
        code: &[Vec<u32>],
        function: u32,
        arguments: &[f32],
        rough: &dyn Fn(f64) -> f32,
    ) -> f32 {
        let mut values = std::collections::HashMap::new();
        for part in code.iter().filter(|part| part[0] & 0xffff == OP_CONSTANT) {
            values.insert(part[2], part[3]);
        }
        let start = code
            .iter()
            .position(|part| part[0] & 0xffff == OP_FUNCTION && part[2] == function)
            .unwrap();
        let mut arguments = arguments.iter();
        for part in &code[start + 1..] {
            let opcode = part[0] & 0xffff;
            let get = |at: usize| values[&part[at]];
            let float = |at: usize| f64::from(f32::from_bits(get(at)));
            let result = match opcode {
                OP_LABEL => continue,
                OP_RETURN_VALUE => return f32::from_bits(get(1)),
                OP_FUNCTION_PARAMETER => arguments.next().unwrap().to_bits(),
                OP_BITCAST => get(3),
                OP_IADD => get(3).wrapping_add(get(4)),
                OP_ISUB => get(3).wrapping_sub(get(4)),
                OP_IMUL => get(3).wrapping_mul(get(4)),
                OP_FDIV => rough(float(3) / float(4)).to_bits(),
                OP_EXT_INST => rough(float(5).sqrt()).to_bits(),
                OP_LOGICAL_AND => u32::from(get(3) != 0 && get(4) != 0),
                OP_SELECT => get(if get(3) != 0 { 4 } else { 5 }),
                OP_UGREATER_THAN => u32::from(get(3) > get(4)),
                OP_UGREATER_THAN_EQUAL => u32::from(get(3) >= get(4)),
                OP_ULESS_THAN => u32::from(get(3) < get(4)),
                // 移位量达到 32 时 SPIR-V 的结果未定义，这里直接报错。
                OP_SHIFT_RIGHT => get(3).checked_shr(get(4)).expect("移位量过大"),
                OP_SHIFT_LEFT => get(3).checked_shl(get(4)).expect("移位量过大"),
                OP_OR => get(3) | get(4),
                OP_XOR => get(3) ^ get(4),
                OP_AND => get(3) & get(4),
                other => panic!("没有解释的操作码 {other}"),
            };
            values.insert(part[2], result);
        }
        panic!("函数没有返回");
    }

    /// 改写后的指令，以及除法与开方函数的编号。
    fn functions() -> (Vec<Vec<u32>>, u32, u32) {
        let input = module(&[
            instruction(OP_FDIV, &[2, 20, 5, 6]),
            instruction(OP_EXT_INST, &[2, 21, 9, GLSL_SQRT, 5]),
        ]);
        let code = parse(&correct_rounding(&input, 0).unwrap());
        let calls: Vec<u32> = code
            .iter()
            .filter(|part| part[0] & 0xffff == OP_FUNCTION_CALL)
            .map(|part| part[3])
            .collect();
        (code, calls[0], calls[1])
    }

    /// 设备的误差为 `ulps` 个单位（可以为负）时的近似值。
    fn inexact(value: f64, ulps: i32) -> f32 {
        let rounded = value as f32;
        f32::from_bits(rounded.to_bits().wrapping_add_signed(ulps))
    }

    #[test]
    fn divisions_are_correctly_rounded_for_every_allowed_device_error() {
        let (code, divide, _) = functions();
        let mut cases = vec![
            (1.0f32, 3.0f32),
            (2.0, 3.0),
            (-1.0, 49.0),
            (f32::MAX, 1.0),
            (f32::MIN_POSITIVE, 1.0),
            (1.0, 8e37),
            // 尾数全为 1：商最接近 1 与 2 的两端。
            (f32::from_bits(0x3fff_ffff), 1.0),
            (1.0, f32::from_bits(0x3fff_ffff)),
            (f32::from_bits(0x3f7f_ffff), f32::from_bits(0x3f80_0001)),
            (f32::from_bits(0x3fff_ffff), f32::from_bits(0x3f80_0001)),
        ];
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..4000 {
            cases.push((f32::from_bits(next() as u32), f32::from_bits(next() as u32)));
            cases.push((
                f32::from_bits(0x3f80_0000 | (next() as u32 & 0x007f_ffff)),
                f32::from_bits(0x3f80_0000 | (next() as u32 & 0x007f_ffff)),
            ));
        }
        for (x, y) in cases {
            if !x.is_normal() || !y.is_normal() || !(x / y).is_normal() {
                continue;
            }
            for ulps in -6..=6 {
                let actual = evaluate(&code, divide, &[x, y], &|value| inexact(value, ulps));
                assert_eq!(
                    actual.to_bits(),
                    (x / y).to_bits(),
                    "{x:e} / {y:e}，设备误差 {ulps} ULP"
                );
            }
        }
    }

    #[test]
    fn square_roots_are_correctly_rounded_for_every_allowed_device_error() {
        let (code, _, root) = functions();
        let mut cases = vec![
            1.0f32,
            2.0,
            3.0,
            4.0,
            f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(0x3fff_ffff),
            f32::from_bits(0x407f_ffff),
            f32::from_bits(0x3f80_0001),
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..8000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            cases.push(f32::from_bits(state as u32 & 0x7fff_ffff));
        }
        for x in cases {
            if !x.is_normal() {
                continue;
            }
            for ulps in -6..=6 {
                let actual = evaluate(&code, root, &[x], &|value| inexact(value, ulps));
                assert_eq!(
                    actual.to_bits(),
                    x.sqrt().to_bits(),
                    "sqrt({x:e})，设备误差 {ulps} ULP"
                );
            }
        }
    }

    #[test]
    fn special_values_keep_the_device_result() {
        let (code, divide, root) = functions();
        let exact = |value: f64| value as f32;
        for (x, y) in [
            (0.0f32, 3.0f32),
            (-0.0, 3.0),
            (1.0, 0.0),
            (f32::INFINITY, 2.0),
            (1.0, f32::INFINITY),
            (f32::MAX, 0.25),
        ] {
            let actual = evaluate(&code, divide, &[x, y], &exact);
            assert_eq!(actual.to_bits(), (x / y).to_bits(), "{x:e} / {y:e}");
        }
        assert!(evaluate(&code, divide, &[f32::NAN, 1.0], &exact).is_nan());
        assert!(evaluate(&code, divide, &[0.0, 0.0], &exact).is_nan());
        for x in [0.0f32, f32::INFINITY] {
            assert_eq!(evaluate(&code, root, &[x], &exact), x);
        }
        assert!(evaluate(&code, root, &[-1.0], &exact).is_nan());
        assert!(evaluate(&code, root, &[f32::NAN], &exact).is_nan());
    }

    #[test]
    fn only_divisions_and_square_roots_change() {
        let multiply = instruction(133, &[2, 22, 5, 6]);
        let absolute = instruction(OP_EXT_INST, &[2, 23, 9, 4, 5]);
        let untouched = module(&[multiply.clone(), absolute.clone()]);
        assert_eq!(correct_rounding(&untouched, 0).unwrap(), untouched);

        let input = module(&[
            multiply.clone(),
            instruction(OP_FDIV, &[2, 20, 5, 6]),
            absolute.clone(),
        ]);
        let output = correct_rounding(&input, 0).unwrap();
        let code = parse(&output);
        assert!(output[3] > 100, "编号上界没有更新");
        assert!(code.contains(&multiply) && code.contains(&absolute));
        // 没有开方，就不生成开方函数；模块原有的除法换成了调用，结果编号不变。
        let count = |wanted: u32| code.iter().filter(|p| p[0] & 0xffff == wanted).count();
        assert_eq!(count(OP_FUNCTION), 2);
        assert_eq!(count(OP_FUNCTION_CALL), 1);
        let call = code
            .iter()
            .find(|p| p[0] & 0xffff == OP_FUNCTION_CALL)
            .unwrap();
        assert_eq!((call[1], call[2], call[4], call[5]), (2, 20, 5, 6));
        // 新的类型与常量都在第一个函数之前。
        let first = code
            .iter()
            .position(|p| p[0] & 0xffff == OP_FUNCTION)
            .unwrap();
        assert!(
            code[first..]
                .iter()
                .all(|p| !matches!(p[0] & 0xffff, OP_CONSTANT | OP_TYPE_INT | OP_TYPE_BOOL))
        );
    }

    #[test]
    fn mixed_precision_preserves_double_arithmetic() {
        let div64 = instruction(OP_FDIV, &[8, 25, 5, 6]);
        let sqrt64 = instruction(OP_EXT_INST, &[8, 26, 9, GLSL_SQRT, 5]);
        let with_double = |body: &[Vec<u32>]| {
            let mut words = module(body);
            let first_function = HEADER.len() + (words[HEADER.len()] >> 16) as usize + 3;
            words.splice(
                first_function..first_function,
                instruction(OP_TYPE_FLOAT, &[8, 64]),
            );
            words
        };
        let unchanged = with_double(&[div64.clone(), sqrt64.clone()]);
        assert_eq!(correct_rounding(&unchanged, 0).unwrap(), unchanged);
        let mixed = with_double(&[
            div64.clone(),
            instruction(OP_FDIV, &[2, 20, 5, 6]),
            sqrt64.clone(),
            instruction(OP_EXT_INST, &[2, 21, 9, GLSL_SQRT, 6]),
        ]);
        let code = parse(&correct_rounding(&mixed, 0).unwrap());
        assert!(code.contains(&div64) && code.contains(&sqrt64));
        let calls: Vec<_> = code
            .iter()
            .filter(|op| op[0] & 0xffff == OP_FUNCTION_CALL)
            .map(|op| (op[1], op[2]))
            .collect();
        assert_eq!(calls, [(2, 20), (2, 21)]);
    }

    #[test]
    fn unsupported_modules_are_rejected() {
        assert!(correct_rounding(&[1, 2, 3], 0).is_err());
        let vector = module(&[instruction(OP_FDIV, &[7, 20, 5, 6])]);
        assert!(
            correct_rounding(&vector, 0)
                .unwrap_err()
                .contains("只支持标量")
        );
    }
}

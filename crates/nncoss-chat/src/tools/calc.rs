//! 计算器：整数的加、减、乘、整除、取余、乘方与阶乘精确计算（128 位，溢出时改用浮点），
//! 其余用 f64。小模型算术常出错，交给它算。

/// 计算表达式，返回结果的文字。
pub fn evaluate(expression: &str) -> Result<String, String> {
    if expression.chars().count() > 500 {
        return Err("表达式过长（最多 500 个字符）".into());
    }
    let tokens = tokenize(expression)?;
    if tokens.is_empty() {
        return Err("表达式为空".into());
    }
    let mut parser = Parser { tokens, at: 0 };
    let value = parser.expression()?;
    if parser.at < parser.tokens.len() {
        return Err(format!("无法理解“{}”", parser.tokens[parser.at].text()));
    }
    format_number(value)
}

#[derive(Clone, Copy, Debug)]
enum Number {
    Integer(i128),
    Real(f64),
}

impl Number {
    fn real(self) -> f64 {
        match self {
            Number::Integer(value) => value as f64,
            Number::Real(value) => value,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Number(String),
    Name(String),
    Operator(char),
}

impl Token {
    fn text(&self) -> String {
        match self {
            Token::Number(text) | Token::Name(text) => text.clone(),
            Token::Operator(operator) => operator.to_string(),
        }
    }
}

fn tokenize(expression: &str) -> Result<Vec<Token>, String> {
    let normalized: String = expression
        .chars()
        .map(|character| match character {
            '×' | '·' | '∙' => '*',
            '÷' => '/',
            '（' => '(',
            '）' => ')',
            '，' => ',',
            '−' | '－' => '-',
            '＋' => '+',
            '＾' => '^',
            '％' => '%',
            '！' => '!',
            other => other,
        })
        .collect();
    let characters: Vec<char> = normalized.chars().collect();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        let character = characters[index];
        if character.is_whitespace() {
            index += 1;
        } else if character.is_ascii_digit() || character == '.' {
            let start = index;
            // 允许 1_000_000 这样的分隔。
            while index < characters.len()
                && (characters[index].is_ascii_digit() || matches!(characters[index], '.' | '_'))
            {
                index += 1;
            }
            // 科学计数法：1e9、2.5E-3。
            if index < characters.len() && matches!(characters[index], 'e' | 'E') {
                let mut end = index + 1;
                if end < characters.len() && matches!(characters[end], '+' | '-') {
                    end += 1;
                }
                if end < characters.len() && characters[end].is_ascii_digit() {
                    while end < characters.len() && characters[end].is_ascii_digit() {
                        end += 1;
                    }
                    index = end;
                }
            }
            tokens.push(Token::Number(
                characters[start..index]
                    .iter()
                    .filter(|character| **character != '_')
                    .collect(),
            ));
        } else if character.is_alphabetic() || character == 'π' {
            let start = index;
            while index < characters.len()
                && (characters[index].is_alphanumeric() || characters[index] == 'π')
            {
                index += 1;
            }
            tokens.push(Token::Name(
                characters[start..index]
                    .iter()
                    .collect::<String>()
                    .to_lowercase(),
            ));
        } else if character == '*' && characters.get(index + 1) == Some(&'*') {
            tokens.push(Token::Operator('^'));
            index += 2;
        } else if "+-*/%^(),!".contains(character) {
            tokens.push(Token::Operator(character));
            index += 1;
        } else {
            return Err(format!("不支持的字符“{character}”"));
        }
    }
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    at: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.at)
    }

    fn eat(&mut self, operator: char) -> bool {
        if self.peek() == Some(&Token::Operator(operator)) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn expression(&mut self) -> Result<Number, String> {
        let mut value = self.term()?;
        loop {
            if self.eat('+') {
                value = add(value, self.term()?, false);
            } else if self.eat('-') {
                value = add(value, self.term()?, true);
            } else {
                return Ok(value);
            }
        }
    }

    fn term(&mut self) -> Result<Number, String> {
        let mut value = self.unary()?;
        loop {
            if self.eat('*') {
                value = multiply(value, self.unary()?);
            } else if self.eat('/') {
                value = divide(value, self.unary()?)?;
            } else if self.eat('%') {
                value = remainder(value, self.unary()?)?;
            } else {
                return Ok(value);
            }
        }
    }

    fn unary(&mut self) -> Result<Number, String> {
        if self.eat('-') {
            let value = self.unary()?;
            return Ok(match value {
                Number::Integer(integer) => integer
                    .checked_neg()
                    .map_or(Number::Real(-(integer as f64)), Number::Integer),
                Number::Real(real) => Number::Real(-real),
            });
        }
        if self.eat('+') {
            return self.unary();
        }
        self.power()
    }

    /// 乘方右结合：2^3^2 = 2^9；-2^2 = -(2^2)。
    fn power(&mut self) -> Result<Number, String> {
        let base = self.postfix()?;
        if self.eat('^') {
            let exponent = self.unary()?;
            return Ok(power(base, exponent));
        }
        Ok(base)
    }

    fn postfix(&mut self) -> Result<Number, String> {
        let mut value = self.primary()?;
        while self.eat('!') {
            value = factorial(value)?;
        }
        Ok(value)
    }

    fn primary(&mut self) -> Result<Number, String> {
        let Some(token) = self.peek().cloned() else {
            return Err("表达式不完整".into());
        };
        self.at += 1;
        match token {
            Token::Number(text) => parse_number(&text),
            Token::Operator('(') => {
                let value = self.expression()?;
                if !self.eat(')') {
                    return Err("缺少右括号".into());
                }
                Ok(value)
            }
            Token::Name(name) => {
                if self.eat('(') {
                    let mut arguments = vec![self.expression()?];
                    while self.eat(',') {
                        arguments.push(self.expression()?);
                    }
                    if !self.eat(')') {
                        return Err(format!("{name}( 缺少右括号"));
                    }
                    function(&name, &arguments)
                } else {
                    constant(&name)
                }
            }
            Token::Operator(operator) => Err(format!("“{operator}”的位置不对")),
        }
    }
}

fn parse_number(text: &str) -> Result<Number, String> {
    if text.bytes().all(|byte| byte.is_ascii_digit()) {
        if let Ok(integer) = text.parse::<i128>() {
            return Ok(Number::Integer(integer));
        }
    }
    text.parse::<f64>()
        .map(Number::Real)
        .map_err(|_| format!("“{text}”不是数字"))
}

fn add(left: Number, right: Number, subtract: bool) -> Number {
    if let (Number::Integer(a), Number::Integer(b)) = (left, right) {
        let exact = if subtract {
            a.checked_sub(b)
        } else {
            a.checked_add(b)
        };
        if let Some(value) = exact {
            return Number::Integer(value);
        }
    }
    let (a, b) = (left.real(), right.real());
    Number::Real(if subtract { a - b } else { a + b })
}

fn multiply(left: Number, right: Number) -> Number {
    if let (Number::Integer(a), Number::Integer(b)) = (left, right) {
        if let Some(value) = a.checked_mul(b) {
            return Number::Integer(value);
        }
    }
    Number::Real(left.real() * right.real())
}

fn divide(left: Number, right: Number) -> Result<Number, String> {
    if right.real() == 0.0 {
        return Err("除数为 0".into());
    }
    if let (Number::Integer(a), Number::Integer(b)) = (left, right) {
        if a.checked_rem(b) == Some(0) {
            if let Some(value) = a.checked_div(b) {
                return Ok(Number::Integer(value));
            }
        }
    }
    Ok(Number::Real(left.real() / right.real()))
}

fn remainder(left: Number, right: Number) -> Result<Number, String> {
    if right.real() == 0.0 {
        return Err("取余的除数为 0".into());
    }
    if let (Number::Integer(a), Number::Integer(b)) = (left, right) {
        if let Some(value) = a.checked_rem(b) {
            return Ok(Number::Integer(value));
        }
    }
    Ok(Number::Real(left.real() % right.real()))
}

fn power(base: Number, exponent: Number) -> Number {
    if let (Number::Integer(a), Number::Integer(b)) = (base, exponent) {
        if let Ok(b) = u32::try_from(b) {
            if let Some(value) = a.checked_pow(b) {
                return Number::Integer(value);
            }
        }
    }
    Number::Real(base.real().powf(exponent.real()))
}

fn factorial(value: Number) -> Result<Number, String> {
    let Number::Integer(n) = value else {
        return Err("阶乘只用于非负整数".into());
    };
    if n < 0 {
        return Err("阶乘只用于非负整数".into());
    }
    let mut exact = Some(1i128);
    let mut real = 1f64;
    for k in 2..=n {
        exact = exact.and_then(|product| product.checked_mul(k));
        real *= k as f64;
        if real.is_infinite() {
            return Err(format!("{n}! 太大"));
        }
    }
    Ok(exact.map_or(Number::Real(real), Number::Integer))
}

fn constant(name: &str) -> Result<Number, String> {
    match name {
        "pi" | "π" => Ok(Number::Real(std::f64::consts::PI)),
        "e" => Ok(Number::Real(std::f64::consts::E)),
        "tau" => Ok(Number::Real(std::f64::consts::TAU)),
        other => Err(format!("未知的名字“{other}”")),
    }
}

fn function(name: &str, arguments: &[Number]) -> Result<Number, String> {
    let one = |f: fn(f64) -> f64| -> Result<Number, String> {
        match arguments {
            [value] => Ok(Number::Real(f(value.real()))),
            _ => Err(format!("{name} 只接受一个参数")),
        }
    };
    match name {
        "sqrt" => one(f64::sqrt),
        "cbrt" => one(f64::cbrt),
        "exp" => one(f64::exp),
        "ln" => one(f64::ln),
        "log" | "log10" | "lg" => one(f64::log10),
        "log2" => one(f64::log2),
        "sin" => one(f64::sin),
        "cos" => one(f64::cos),
        "tan" => one(f64::tan),
        "asin" | "arcsin" => one(f64::asin),
        "acos" | "arccos" => one(f64::acos),
        "atan" | "arctan" => one(f64::atan),
        "abs" => match arguments {
            [Number::Integer(value)] => Ok(value
                .checked_abs()
                .map_or(Number::Real((*value as f64).abs()), Number::Integer)),
            _ => one(f64::abs),
        },
        "floor" | "ceil" | "round" => match arguments {
            [Number::Integer(value)] => Ok(Number::Integer(*value)),
            [value] => {
                let real = value.real();
                let rounded = match name {
                    "floor" => real.floor(),
                    "ceil" => real.ceil(),
                    _ => real.round(),
                };
                Ok(if rounded.abs() < 1e18 {
                    Number::Integer(rounded as i128)
                } else {
                    Number::Real(rounded)
                })
            }
            _ => Err(format!("{name} 只接受一个参数")),
        },
        "min" | "max" if !arguments.is_empty() => {
            let mut best = arguments[0];
            for value in &arguments[1..] {
                let better = if name == "min" {
                    value.real() < best.real()
                } else {
                    value.real() > best.real()
                };
                if better {
                    best = *value;
                }
            }
            Ok(best)
        }
        other => Err(format!("未知的函数“{other}”")),
    }
}

fn format_number(value: Number) -> Result<String, String> {
    match value {
        Number::Integer(integer) => Ok(integer.to_string()),
        Number::Real(real) if !real.is_finite() => Err("结果不是有限的数".into()),
        Number::Real(real) => {
            let magnitude = real.abs();
            if real == 0.0 {
                Ok("0".into())
            } else if (1e-6..1e15).contains(&magnitude) {
                // 12 位有效数字，去掉末尾的 0。
                let decimals = (11 - magnitude.log10().floor() as i32).clamp(0, 17) as usize;
                let text = format!("{real:.decimals$}");
                Ok(if text.contains('.') {
                    text.trim_end_matches('0').trim_end_matches('.').to_string()
                } else {
                    text
                })
            } else {
                let text = format!("{real:.11e}");
                let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
                let mantissa = if mantissa.contains('.') {
                    mantissa.trim_end_matches('0').trim_end_matches('.')
                } else {
                    mantissa
                };
                Ok(format!("{mantissa}e{exponent}"))
            }
        }
    }
}

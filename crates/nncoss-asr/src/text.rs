//! 识别结果的处理（与官方 qwen-asr 的 `inference/utils.py` 相同）：解析 `language X<asr_text>…`、
//! 去掉失控的重复、合并各块的语言；以及长音频在低能量处切块。

const ASR_TEXT_TAG: &str = "<asr_text>";
const LANGUAGE_PREFIX: &str = "language ";
/// 同一字符或同一片段连续重复超过这个次数时只保留一次。
const REPEAT_THRESHOLD: usize = 20;
const MAX_PATTERN: usize = 20;

/// 解析模型的原始输出，返回 (语言, 文本)。`forced` 为强制的语言时输出只有文本。
pub fn parse_output(raw: &str, forced: Option<&str>) -> (String, String) {
    let text = raw.trim();
    if text.is_empty() {
        return (String::new(), String::new());
    }
    let text = fix_repetitions(text);
    if let Some(language) = forced {
        return (language.to_string(), text);
    }
    let Some((meta, body)) = text.split_once(ASR_TEXT_TAG) else {
        return (String::new(), text.trim().to_string());
    };
    if meta.to_lowercase().contains("language none") {
        return (String::new(), body.trim().to_string());
    }
    // 第一行以 “language ” 开头的元信息。
    let language = meta
        .lines()
        .map(str::trim)
        .find(|line| line.to_lowercase().starts_with(LANGUAGE_PREFIX))
        .and_then(|line| line.get(LANGUAGE_PREFIX.len()..))
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(crate::config::normalize_language)
        .unwrap_or_default();
    (language, body.trim().to_string())
}

/// 去掉失控的重复：同一字符连续出现超过 20 次只留一个；长度不超过 20 的片段连续重复 20 次
/// 以上只留一份。
pub fn fix_repetitions(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let chars = fix_char_repeats(&chars, REPEAT_THRESHOLD);
    fix_pattern_repeats(&chars, REPEAT_THRESHOLD, MAX_PATTERN)
        .into_iter()
        .collect()
}

fn fix_char_repeats(chars: &[char], threshold: usize) -> Vec<char> {
    let mut out = Vec::with_capacity(chars.len());
    let mut index = 0;
    while index < chars.len() {
        let mut count = 1;
        while index + count < chars.len() && chars[index + count] == chars[index] {
            count += 1;
        }
        if count > threshold {
            out.push(chars[index]);
        } else {
            out.extend_from_slice(&chars[index..index + count]);
        }
        index += count;
    }
    out
}

fn fix_pattern_repeats(chars: &[char], threshold: usize, max_length: usize) -> Vec<char> {
    let length = chars.len();
    let minimum = threshold * 2;
    if length < minimum {
        return chars.to_vec();
    }
    let mut out = Vec::with_capacity(length);
    let mut index = 0;
    while index <= length - minimum {
        for size in 1..=max_length {
            if index + size * threshold > length {
                break;
            }
            let pattern = &chars[index..index + size];
            let repeated = (1..threshold).all(|repeat| {
                let start = index + repeat * size;
                &chars[start..start + size] == pattern
            });
            if repeated {
                let mut end = index + threshold * size;
                while end + size <= length && &chars[end..end + size] == pattern {
                    end += size;
                }
                out.extend_from_slice(pattern);
                out.extend(fix_pattern_repeats(&chars[end..], threshold, max_length));
                return out;
            }
        }
        out.push(chars[index]);
        index += 1;
    }
    out.extend_from_slice(&chars[index..]);
    out
}

/// 各块的语言按顺序合并，去掉空的与相邻重复的，以逗号连接。
pub fn merge_languages(languages: &[String]) -> String {
    let mut out: Vec<&str> = Vec::new();
    for language in languages {
        let language = language.trim();
        if !language.is_empty() && out.last() != Some(&language) {
            out.push(language);
        }
    }
    out.join(",")
}

/// 长音频切块：不超过 `max_seconds` 时整段一块；否则在每个切点前后 5 秒内找 100 ms 能量最低
/// 的窗口，在窗口内最安静的采样处切开。各块首尾相接、不重叠；短于 0.5 秒的块在末尾补零。
/// 返回 (这一块的采样, 起点的秒数)。
pub fn split_audio(samples: &[f32], rate: u32, max_seconds: f32) -> Vec<(Vec<f32>, f64)> {
    let rate_f = rate as f64;
    let total = samples.len();
    let mut chunks = Vec::new();
    if total as f64 / rate_f <= max_seconds as f64 {
        chunks.push((samples.to_vec(), 0.0));
    } else {
        let maximum = (max_seconds as f64 * rate_f) as usize;
        let expand = (5.0 * rate_f) as usize;
        let window = 4.max((0.1 * rate_f) as usize);
        let mut start = 0;
        let mut offset = 0.0;
        while total - start > maximum {
            let cut = start + maximum;
            let left = start.max(cut.saturating_sub(expand));
            let right = total.min(cut + expand);
            let mut boundary = cut;
            if right - left > window {
                let magnitudes: Vec<f64> = samples[left..right]
                    .iter()
                    .map(|value| value.abs() as f64)
                    .collect();
                // 滑动窗口和最小的位置（相同时取最前）。
                let mut sum: f64 = magnitudes[..window].iter().sum();
                let (mut best, mut best_sum) = (0, sum);
                for position in 1..=magnitudes.len() - window {
                    sum += magnitudes[position + window - 1] - magnitudes[position - 1];
                    if sum < best_sum {
                        (best, best_sum) = (position, sum);
                    }
                }
                let local = &magnitudes[best..best + window];
                let inner = (0..window)
                    .min_by(|a, b| local[*a].total_cmp(&local[*b]))
                    .unwrap_or(0);
                boundary = left + best + inner;
            }
            let boundary = boundary.max(start + 1).min(total);
            chunks.push((samples[start..boundary].to_vec(), offset));
            offset += (boundary - start) as f64 / rate_f;
            start = boundary;
        }
        chunks.push((samples[start..].to_vec(), offset));
    }
    let minimum = (0.5 * rate_f) as usize;
    for (chunk, _) in &mut chunks {
        if chunk.len() < minimum {
            chunk.resize(minimum, 0.0);
        }
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_language_and_text() {
        assert_eq!(
            parse_output("language Chinese<asr_text>你好。", None),
            ("Chinese".into(), "你好。".into())
        );
        assert_eq!(
            parse_output("language english\n<asr_text> Hi ", None),
            ("English".into(), "Hi".into())
        );
        assert_eq!(
            parse_output("language None<asr_text>", None),
            (String::new(), String::new())
        );
        assert_eq!(
            parse_output("纯文本", None),
            (String::new(), "纯文本".into())
        );
        assert_eq!(
            parse_output(" 你好 ", Some("Chinese")),
            ("Chinese".into(), "你好".into())
        );
    }

    #[test]
    fn removes_runaway_repetition() {
        let text = format!("开始{}结束", "啊".repeat(30));
        assert_eq!(fix_repetitions(&text), "开始啊结束");
        let text = format!("好的{}然后", "谢谢你".repeat(25));
        assert_eq!(fix_repetitions(&text), "好的谢谢你然后");
        // 未达到阈值的重复保留。
        let text = "哈".repeat(20);
        assert_eq!(fix_repetitions(&text), text);
        assert_eq!(
            merge_languages(&[
                "Chinese".into(),
                "Chinese".into(),
                String::new(),
                "English".into()
            ]),
            "Chinese,English"
        );
    }

    #[test]
    fn splits_long_audio_at_quiet_points() {
        let rate = 1000;
        // 25 秒，第 9.5 秒附近有一段静音。
        let mut samples = vec![0.5f32; 25 * rate as usize];
        for value in &mut samples[9_400..9_600] {
            *value = 0.0;
        }
        let chunks = split_audio(&samples, rate, 10.0);
        assert_eq!(
            chunks.iter().map(|(c, _)| c.len()).sum::<usize>(),
            samples.len()
        );
        assert!((9_400..9_600).contains(&chunks[0].0.len()));
        assert!(chunks.iter().all(|(c, _)| c.len() <= 10_000));
        assert!((chunks[1].1 - chunks[0].0.len() as f64 / 1000.0).abs() < 1e-9);
        let short = split_audio(&[0.1; 100], rate, 10.0);
        assert_eq!(short[0].0.len(), 500);
    }
}

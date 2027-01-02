//! Infer a deterministic effect from the fewest signal bits supported by experience.

const MAX_BITS: usize = 5;
const MAX_INPUTS: usize = 1 << MAX_BITS;

/// One context and action. The default accepts all five signal bits.
#[derive(Clone, Default, Debug)]
pub struct Rule {
    bits: Option<usize>,
    observed: u32,
    examples: Vec<(usize, usize)>,
    masks: Vec<usize>,
    forecasts: Vec<Option<usize>>,
}

impl Rule {
    pub fn new(bits: usize) -> Self {
        assert!((1..=MAX_BITS).contains(&bits));
        Self {
            bits: Some(bits),
            ..Self::default()
        }
    }

    /// For unseen inputs, predict only with unanimous support from every minimum mask.
    pub fn forecast(&self, signals: usize) -> Option<usize> {
        self.forecasts.get(signals).copied().flatten()
    }

    pub fn seen(&self, signals: usize) -> bool {
        signals < MAX_INPUTS && self.observed & (1 << signals) != 0
    }

    pub fn samples(&self) -> usize {
        self.examples.len()
    }

    pub fn masks(&self) -> &[usize] {
        &self.masks
    }

    pub fn observe(&mut self, signals: usize, effect: usize) -> Result<(), String> {
        let inputs = 1 << self.bits.unwrap_or(MAX_BITS);
        if signals >= inputs {
            return Err(format!("signals {signals} outside 0..{inputs}"));
        }
        if self.seen(signals) {
            return if self.forecast(signals) == Some(effect) {
                Ok(())
            } else {
                Err(format!("conflicting effects for signals {signals}"))
            };
        }
        self.examples.push((signals, effect));
        self.observed |= 1 << signals;
        self.forecasts.resize(inputs, None);
        self.refit();
        Ok(())
    }

    fn refit(&mut self) {
        // Only actual observations constrain a candidate. Never feed guesses back as facts.
        self.masks.clear();
        let mut best = u32::MAX;
        'candidate: for mask in 0..self.forecasts.len() {
            let width = mask.count_ones();
            if width > best {
                continue;
            }
            let mut table = [None; MAX_INPUTS];
            for &(signals, effect) in &self.examples {
                let cell = &mut table[signals & mask];
                if cell.is_some() && *cell != Some(effect) {
                    continue 'candidate;
                }
                *cell = Some(effect);
            }
            if width < best {
                self.masks.clear();
                best = width;
            }
            for (signals, forecast) in self.forecasts.iter_mut().enumerate() {
                let prediction = table[signals & mask];
                if self.masks.is_empty() {
                    *forecast = prediction;
                } else if *forecast != prediction {
                    *forecast = None;
                }
            }
            self.masks.push(mask);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_counterexample_replaces_constant_guess() {
        let mut rule = Rule::new(3);
        assert_eq!(rule.forecast(4), None);
        rule.observe(0, 7).unwrap();
        assert_eq!(rule.masks(), &[0]);
        assert_eq!(rule.forecast(4), Some(7));
        assert!(!rule.seen(4));
        rule.observe(4, 8).unwrap();
        assert!(rule.seen(4));
        assert_eq!(rule.masks(), &[4]);
        assert_eq!(rule.forecast(7), Some(8));
        assert_eq!(rule.forecast(3), Some(7));
        assert_eq!(rule.samples(), 2);
    }

    #[test]
    fn equally_small_hypotheses_must_agree() {
        let mut rule = Rule::new(3);
        rule.observe(0, 1).unwrap();
        rule.observe(3, 2).unwrap();
        assert_eq!(rule.masks(), &[1, 2]);
        assert_eq!(rule.forecast(1), None);
        assert_eq!(rule.forecast(7), Some(2));
        assert!(!rule.seen(7));
        rule.observe(1, 1).unwrap();
        assert_eq!(rule.masks(), &[2]);
        assert_eq!(rule.forecast(2), Some(2));
    }

    #[test]
    fn combined_bits_require_a_supported_projection() {
        let mut rule = Rule::new(4);
        for (signals, effect) in [(0, 10), (1, 20), (4, 20)] {
            rule.observe(signals, effect).unwrap();
        }
        assert_eq!(rule.masks(), &[5]);
        assert_eq!(rule.forecast(15), None);
        assert_eq!(rule.forecast(11), Some(20));
        rule.observe(5, 10).unwrap();
        assert_eq!(rule.forecast(15), Some(10));
        assert!(!rule.seen(15));
    }

    #[test]
    fn duplicate_or_invalid_observation_preserves_knowledge() {
        let mut rule = Rule::default();
        rule.observe(31, usize::MAX).unwrap();
        rule.observe(31, usize::MAX).unwrap();
        assert!(rule.observe(31, 0).is_err());
        assert!(rule.observe(32, 0).is_err());
        assert_eq!(rule.forecast(31), Some(usize::MAX));
        assert_eq!(rule.forecast(32), None);
        assert!(!rule.seen(32));
        assert_eq!(rule.samples(), 1);
        assert_eq!(rule.masks(), &[0]);
    }
}

//! A typed set of transformer layer indices.
//!
//! A bitmask over layers `0..64`, built `const` for profile facts and parsed from the
//! `none` / `all` / `0-4,10,12-39` spelling a lab tool takes on its command line.

/// A set of layer indices below [`LayerSet::CAPACITY`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerSet(u64);

impl LayerSet {
    /// Layers a set can name (`0..CAPACITY`).
    pub const CAPACITY: usize = 64;
    /// No layer.
    pub const EMPTY: Self = Self(0);
    /// Every layer.
    pub const ALL: Self = Self(u64::MAX);

    /// The union of inclusive `(first, last)` ranges. Panics (at compile time in a `const`)
    /// on a reversed range or a layer at or past [`Self::CAPACITY`].
    pub const fn from_ranges(ranges: &[(usize, usize)]) -> Self {
        let mut bits = 0u64;
        let mut i = 0;
        while i < ranges.len() {
            let (first, last) = ranges[i];
            assert!(
                first <= last && last < Self::CAPACITY,
                "layer range out of bounds"
            );
            let mut layer = first;
            while layer <= last {
                bits |= 1u64 << layer;
                layer += 1;
            }
            i += 1;
        }
        Self(bits)
    }

    /// Whether `layer` is in the set (a layer at or past [`Self::CAPACITY`] is never in it,
    /// except through [`Self::ALL`]'s meaning "every layer").
    pub const fn contains(self, layer: usize) -> bool {
        if self.0 == u64::MAX {
            return true;
        }
        layer < Self::CAPACITY && self.0 >> layer & 1 == 1
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether this is [`Self::ALL`].
    pub const fn is_all(self) -> bool {
        self.0 == u64::MAX
    }

    /// Number of layers named.
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// `none`, `all`, or comma-separated layers and inclusive `A-B` ranges
    /// (`0-4,10,12-39`); whitespace around items is ignored. A layer at or past
    /// [`Self::CAPACITY`], a reversed range or an empty item is an error.
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.trim();
        match text {
            "none" => return Ok(Self::EMPTY),
            "all" => return Ok(Self::ALL),
            _ => {}
        }
        let layer = |s: &str| -> Result<usize, String> {
            let n: usize = s
                .trim()
                .parse()
                .map_err(|_| format!("bad layer '{}' in layer set '{text}'", s.trim()))?;
            if n >= Self::CAPACITY {
                return Err(format!(
                    "layer {n} in layer set '{text}' is not below {}",
                    Self::CAPACITY
                ));
            }
            Ok(n)
        };
        let mut bits = 0u64;
        for item in text.split(',') {
            let (first, last) = match item.split_once('-') {
                Some((a, b)) => (layer(a)?, layer(b)?),
                None => {
                    let n = layer(item)?;
                    (n, n)
                }
            };
            if first > last {
                return Err(format!(
                    "reversed range '{}' in layer set '{text}'",
                    item.trim()
                ));
            }
            for l in first..=last {
                bits |= 1u64 << l;
            }
        }
        Ok(Self(bits))
    }
}

impl std::fmt::Display for LayerSet {
    /// The canonical spelling [`LayerSet::parse`] reads back: `none`, `all`, or ascending
    /// comma-separated runs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }
        if self.is_all() {
            return f.write_str("all");
        }
        let mut first_item = true;
        let mut layer = 0;
        while layer < Self::CAPACITY {
            if !self.contains(layer) {
                layer += 1;
                continue;
            }
            let start = layer;
            while layer + 1 < Self::CAPACITY && self.contains(layer + 1) {
                layer += 1;
            }
            if !first_item {
                f.write_str(",")?;
            }
            first_item = false;
            if start == layer {
                write!(f, "{start}")?;
            } else {
                write!(f, "{start}-{layer}")?;
            }
            layer += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::LayerSet;

    #[test]
    fn parse_spellings() {
        assert_eq!(LayerSet::parse("none"), Ok(LayerSet::EMPTY));
        assert_eq!(LayerSet::parse(" all "), Ok(LayerSet::ALL));
        let set = LayerSet::parse("0-4,10, 12-39").unwrap();
        assert_eq!(set.len(), 5 + 1 + 28);
        for layer in 0..40 {
            let want = layer <= 4 || layer == 10 || layer >= 12;
            assert_eq!(set.contains(layer), want, "{layer}");
        }
        assert!(!set.contains(40));
        assert_eq!(set, LayerSet::from_ranges(&[(0, 4), (10, 10), (12, 39)]));
        assert_eq!(LayerSet::parse("7"), Ok(LayerSet::from_ranges(&[(7, 7)])));
    }

    #[test]
    fn parse_rejects_malformed() {
        for bad in [
            "", ",", "1,", "a", "4-2", "64", "0-64", "1--2", "-3", "all,1", "none,1",
        ] {
            assert!(LayerSet::parse(bad).is_err(), "{bad:?}");
        }
    }

    /// The config schema validates `kernel.qwen4_moe_iu4_layers` with its own copy of this
    /// grammar (`hipfire-config` cannot depend on this crate); the two must accept and refuse
    /// the same text, `auto` aside (the schema's spelling of "no override").
    #[test]
    fn config_grammar_matches_parse() {
        let corpus = [
            "none",
            "all",
            " all ",
            "0",
            "7",
            "63",
            "0-63",
            "0-4,10, 12-39",
            "18-39",
            "3 - 5",
            "",
            ",",
            "1,",
            ",1",
            "a",
            "4-2",
            "64",
            "0-64",
            "63-64",
            "1--2",
            "-3",
            "3-",
            "all,1",
            "none,1",
            "1 2",
            "+3",
            "0x3",
            "1.5",
            "all-3",
            "٣",
        ];
        for text in corpus {
            assert_eq!(
                LayerSet::parse(text).is_ok(),
                hipfire_config::layer_set_grammar_error(text).is_none(),
                "{text:?}"
            );
        }
        assert!(hipfire_config::layer_set_grammar_error("auto").is_none());
        assert!(LayerSet::parse("auto").is_err());
    }

    #[test]
    fn display_round_trips() {
        for text in ["none", "all", "0-4,10,12-39", "3", "0,2,4-5"] {
            let set = LayerSet::parse(text).unwrap();
            assert_eq!(set.to_string(), text);
            assert_eq!(LayerSet::parse(&set.to_string()), Ok(set));
        }
    }

    #[test]
    fn all_contains_every_layer_and_empty_none() {
        assert!(LayerSet::ALL.contains(0) && LayerSet::ALL.contains(1000));
        assert!(!LayerSet::EMPTY.contains(0) && LayerSet::EMPTY.is_empty());
        assert_eq!(LayerSet::default(), LayerSet::EMPTY);
    }
}

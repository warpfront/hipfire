// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! BPE tokenizer loaded from GGUF metadata.
//! Supports encode (text → token IDs) and decode (token IDs → text).

use crate::gguf::{GgufFile, MetaValue};
use regex::Regex;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::sync::LazyLock;

/// Canonical GPT-2 / cl100k-style pre-tokenization regex (llama.cpp `gpt2`
/// pre-tokenizer). It is the fallback for GGUF sources and for HF
/// tokenizer.json files without a usable `Split` regex: contractions,
/// letter words, digit runs ≤3, punctuation runs, and whitespace runs. BPE
/// then runs per chunk instead of on the whole prompt.
///
/// The `\s+(?!\S)` lookahead alternative is kept in the source text and
/// emulated exactly by [`PretokSplitter`] (the `regex` crate has no
/// lookaround); see there for the mechanics.
const CANONICAL_PRETOK_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The only lookaround the splitter understands: a whitespace-run
/// alternative with a trailing `(?!\S)`, immediately followed by its plain
/// `\s+` fallback alternative.
const WS_LOOKAHEAD_ALT: &str = r"\s+(?!\S)|";
/// Name of the capture group wrapped around the plain `\s+` alternative so a
/// match can be attributed to it.
const WS_TAIL_GROUP: &str = "hf_ws_tail";

/// North-Mini-Code's digit splitter, matched as the exact literal. The
/// lookahead `(?=(?:\d{3})*\b)` only holds at the end of a maximal `\d` run
/// that is followed by a Unicode `\b` (end of text or a non-`\w` char), so
/// such a run is cut into right-aligned groups of 3 (first group 1..=3).
const DIGIT_GROUPS_RIGHT_PATTERN: &str = r"\d{1,3}(?=(?:\d{3})*\b)";
/// Regex used to find the eligible runs of [`DIGIT_GROUPS_RIGHT_PATTERN`]:
/// `\d+` is greedy and `\b` only holds at the run end, so a match is exactly
/// a maximal run whose end boundary holds.
const DIGIT_RUN_PATTERN: &str = r"\d+\b";

/// Raon-1-mini's Isolated Split regex, matched as the exact literal (no
/// general lookaround engine). Branches, leftmost-first: CJK run; non-CJK
/// letter(+marks) word optionally space-joined to further words; `\p{N}`
/// run cut into right-aligned groups of 3; punctuation; newline runs; the
/// `\s+(?!\S)` whitespace tail; `\s+`.
const RAON_PRETOK_PATTERN: &str = r" ?[一-龥぀-ゟ゠-ヿ]+| ?(?:(?:(?![一-龥぀-ゟ゠-ヿ])\p{L})\p{M}*)+(?: (?:(?:(?![一-龥぀-ゟ゠-ヿ])\p{L})\p{M}*)+)*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Lookahead-free equivalent of [`RAON_PRETOK_PATTERN`] for the `regex`
/// crate: `(?!CJK)\p{L}` is the class difference, `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`
/// is a maximal `\p{N}+` run that the splitter cuts right-aligned, and the
/// whitespace tail alternatives are folded into the `hf_ws_tail` group.
const RAON_PRETOK_RUST_REGEX: &str = r" ?[一-龥぀-ゟ゠-ヿ]+| ?(?:[\p{L}--[一-龥぀-ゟ゠-ヿ]]\p{M}*)+(?: (?:[\p{L}--[一-龥぀-ゟ゠-ヿ]]\p{M}*)+)*|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|(?P<hf_ws_tail>\s+)";
/// Marker of the Raon CJK class. A pattern containing it plus a lookahead
/// needs the Raon emulation: anything but the exact literal above is refused
/// at load (never canonical-GPT-2 fallback). A plain CJK class without
/// lookahead (DeepSeek V3/V4 `[一-龥぀-ゟ゠-ヿ]+`) takes the general path.
const RAON_PRETOK_MARKER: &str = "[一-龥";
/// Mistral Tekken's pattern, matched as the exact literal. Its two number
/// alternatives are emulated by one maximal `\p{N}+` match followed by
/// right-aligned groups of three; the whitespace tail is handled like Raon's.
const TEKKEN_PRETOK_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Lookahead-free form of [`TEKKEN_PRETOK_PATTERN`] for the `regex` crate.
const TEKKEN_PRETOK_RUST_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|(?P<hf_ws_tail>\s+)";

fn raon_like(pattern: &str) -> bool {
    // The general path emulates the `\s+(?!\S)|` tail itself; any other lookaround needs Raon.
    let rest = pattern.replace(WS_LOOKAHEAD_ALT, "");
    pattern.contains(RAON_PRETOK_MARKER)
        && ["(?=", "(?!", "(?<=", "(?<!"]
            .iter()
            .any(|l| rest.contains(l))
}

/// Bookkeeping for the emulated `\s+(?!\S)` alternative.
struct WsTail {
    /// Capture index of the plain `\s+` alternative.
    group: usize,
    /// `\A\s+\z` — cheap pre-check that a match is whitespace-only before
    /// paying for a capture search. Uses the same `\s` class as the pattern.
    ws_only: Regex,
}

/// One compiled HF `Split` regex: behavior `Isolated` (invert=false) keeps
/// matches and the gaps between them; behavior `Removed` with invert=true
/// keeps only the matches (`drop_gaps`).
///
/// Pattern text containing the literal `\s+(?!\S)|` has it removed and the
/// following plain `\s+` alternative wrapped in a named group. Matching is
/// sequential (`find_at` from the end of the previous piece). In HF's
/// leftmost-first alternation, `\s+(?!\S)` sits after `\s*[\r\n]+` and
/// before `\s+`, so it only ever fires on a whitespace run without a
/// newline: it takes the run minus its LAST char when the run has ≥2 chars
/// and a non-space follows, or the whole run at end of text. The emulation
/// reproduces that: when the group (plain `\s+`) matched ≥2 chars and the
/// match does not reach the end of the text, the last Unicode char is
/// handed back and matching resumes from it. (The `\s+` match is greedy, so
/// the following char is by construction non-`\s`.) Whitespace identity is
/// always the regex's own `\s`, never `char::is_whitespace`.
struct PretokSplitter {
    re: Regex,
    ws_tail: Option<WsTail>,
    /// `re` is [`DIGIT_RUN_PATTERN`]; each match is emitted as right-aligned
    /// chunks of up to 3 chars instead of as one piece.
    digit_groups: bool,
    /// [`RAON_PRETOK_PATTERN`]: a match whose first char is `\p{N}` is a
    /// maximal number run, emitted as right-aligned groups of up to 3.
    number_groups: Option<Regex>,
    /// The pattern text as given (pre-rewrite); part of the config digest.
    source: String,
    /// HF `Split{behavior: Removed, invert: true}`: `invert` flips the
    /// regex's match flags, so the retained spans are exactly the regex
    /// matches and every unmatched gap is deleted. `false` is
    /// `Isolated` (matches and gaps are both pieces).
    drop_gaps: bool,
}

impl PretokSplitter {
    /// Isolated splitter (`drop_gaps = false`).
    fn compile(pattern: &str) -> Result<Self, String> {
        Self::compile_with_mode(pattern, false)
    }

    /// Compile a pattern whose number runs and whitespace tail use the shared
    /// Raon/Tekken emulation.
    fn compile_numbered(
        pattern: &str,
        rust_pattern: &str,
        drop_gaps: bool,
    ) -> Result<Self, String> {
        let re = Regex::new(rust_pattern).map_err(|e| e.to_string())?;
        let group = re
            .capture_names()
            .position(|n| n == Some(WS_TAIL_GROUP))
            .ok_or_else(|| "whitespace tail group missing".to_string())?;
        Ok(Self {
            re,
            ws_tail: Some(WsTail {
                group,
                ws_only: Regex::new(r"\A\s+\z").map_err(|e| e.to_string())?,
            }),
            digit_groups: false,
            number_groups: Some(Regex::new(r"\A\p{N}").map_err(|e| e.to_string())?),
            source: pattern.to_owned(),
            drop_gaps,
        })
    }

    fn compile_with_mode(pattern: &str, drop_gaps: bool) -> Result<Self, String> {
        if pattern == DIGIT_GROUPS_RIGHT_PATTERN {
            return Ok(Self {
                re: Regex::new(DIGIT_RUN_PATTERN).map_err(|e| e.to_string())?,
                ws_tail: None,
                digit_groups: true,
                number_groups: None,
                source: pattern.to_owned(),
                drop_gaps,
            });
        }
        if pattern == RAON_PRETOK_PATTERN {
            return Self::compile_numbered(pattern, RAON_PRETOK_RUST_REGEX, drop_gaps);
        }
        if pattern == TEKKEN_PRETOK_PATTERN {
            return Self::compile_numbered(pattern, TEKKEN_PRETOK_RUST_REGEX, drop_gaps);
        }
        if raon_like(pattern) {
            return Err(
                "CJK-class pre-tokenizer regex is not the exact supported Raon pattern".into(),
            );
        }
        let (src, has_tail) = match pattern.find(WS_LOOKAHEAD_ALT) {
            None => (pattern.to_owned(), false),
            Some(i) => {
                let before = &pattern[..i];
                let after = &pattern[i + WS_LOOKAHEAD_ALT.len()..];
                let rest = after
                    .strip_prefix(r"\s+")
                    .filter(|r| r.is_empty() || r.starts_with('|') || r.starts_with(')'))
                    .ok_or_else(|| {
                        "`\\s+(?!\\S)` is not directly followed by a plain `\\s+` alternative"
                            .to_string()
                    })?;
                (format!(r"{before}(?P<{WS_TAIL_GROUP}>\s+){rest}"), true)
            }
        };
        let re = Regex::new(&src).map_err(|e| e.to_string())?;
        let ws_tail = if has_tail {
            let group = re
                .capture_names()
                .position(|n| n == Some(WS_TAIL_GROUP))
                .ok_or_else(|| "whitespace tail group missing after rewrite".to_string())?;
            let ws_only = Regex::new(r"\A\s+\z").map_err(|e| e.to_string())?;
            Some(WsTail { group, ws_only })
        } else {
            None
        };
        Ok(Self {
            re,
            ws_tail,
            digit_groups: false,
            number_groups: None,
            source: pattern.to_owned(),
            drop_gaps,
        })
    }

    /// End of the piece starting at `start` after applying the `(?!\S)`
    /// lookahead. Caller guarantees `end < text.len()`.
    fn ws_lookahead_end(
        &self,
        tail: &WsTail,
        text: &str,
        start: usize,
        end: usize,
        locs: &mut Option<regex::CaptureLocations>,
    ) -> usize {
        let run = &text[start..end];
        let Some(last) = run.chars().next_back() else {
            return end;
        };
        if last.len_utf8() == run.len() || !tail.ws_only.is_match(run) {
            return end;
        }
        let locs = locs.get_or_insert_with(|| self.re.capture_locations());
        if self.re.captures_read_at(locs, text, start).is_none()
            || locs.get(tail.group) != Some((start, end))
        {
            return end;
        }
        end - last.len_utf8()
    }

    /// Split of `text`: every match is a piece; unmatched text between
    /// matches is its own piece (`Isolated`) or discarded (`drop_gaps`).
    fn split<'a>(&self, text: &'a str, out: &mut Vec<&'a str>) {
        let mut locs = None;
        let (mut pos, mut gap) = (0usize, 0usize);
        while pos < text.len() {
            let Some(m) = self.re.find_at(text, pos) else {
                break;
            };
            let (start, mut end) = (m.start(), m.end());
            if end == start {
                // Empty match consumes nothing: step over one char (it joins the gap).
                match text[start..].chars().next() {
                    Some(c) => {
                        pos = start + c.len_utf8();
                        continue;
                    }
                    None => break,
                }
            }
            if let Some(tail) = &self.ws_tail {
                if end < text.len() {
                    end = self.ws_lookahead_end(tail, text, start, end, &mut locs);
                }
            }
            if !self.drop_gaps && start > gap {
                out.push(&text[gap..start]);
            }
            let chunk_digits = self.digit_groups
                || self
                    .number_groups
                    .as_ref()
                    .is_some_and(|n| n.is_match(&text[start..end]));
            if chunk_digits {
                // Right-aligned groups: first chunk is n%3 chars (3 if n%3==0).
                let run = &text[start..end];
                let n = run.chars().count();
                let mut want = if n % 3 == 0 { 3 } else { n % 3 };
                let (mut chunk_start, mut in_chunk) = (start, 0usize);
                for (i, _) in run.char_indices() {
                    if in_chunk == want {
                        out.push(&text[chunk_start..start + i]);
                        chunk_start = start + i;
                        in_chunk = 0;
                        want = 3;
                    }
                    in_chunk += 1;
                }
                out.push(&text[chunk_start..end]);
            } else {
                out.push(&text[start..end]);
            }
            gap = end;
            pos = end;
        }
        if !self.drop_gaps && gap < text.len() {
            out.push(&text[gap..]);
        }
    }
}

/// Ordered chain of `Split` stages (HF `Sequence`); each stage re-splits the
/// pieces of the previous one. Never empty. Compiled once per tokenizer.
struct Gpt2Pretokenizer {
    splitters: Vec<PretokSplitter>,
}

impl Gpt2Pretokenizer {
    fn pieces<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut cur = Vec::with_capacity(text.len() / 4 + 1);
        self.splitters[0].split(text, &mut cur);
        for s in &self.splitters[1..] {
            let mut next = Vec::with_capacity(cur.len());
            for &p in &cur {
                s.split(p, &mut next);
            }
            cur = next;
        }
        cur
    }
}

fn default_pretokenizer() -> &'static Gpt2Pretokenizer {
    static DEFAULT: LazyLock<Gpt2Pretokenizer> = LazyLock::new(|| Gpt2Pretokenizer {
        splitters: vec![PretokSplitter::compile(CANONICAL_PRETOK_PATTERN)
            .expect("CANONICAL_PRETOK_PATTERN must compile — pattern is a const")],
    });
    &DEFAULT
}

/// Extract the `Split` regex chain from an HF `pre_tokenizer` node
/// (`Split` directly or nested in `Sequence`). Supported modes are
/// `Isolated` with `invert=false` (matches and gaps kept) and `Removed`
/// with `invert=true` (matches kept, gaps dropped; e.g. MiniMax). `None` —
/// use the canonical fallback — when there is no regex `Split`, or any regex
/// `Split` cannot be emulated faithfully (any other behavior/invert
/// combination, or a pattern the `regex` crate cannot compile). A chain is
/// honored whole or not at all. Other stage types (`ByteLevel`,
/// string-pattern `Split`, …) are ignored, as before.
///
/// A `Split` regex with the Raon CJK class and a lookaround other than the
/// `\s+(?!\S)` tail (see `raon_like`) is exact-or-error: anything but the
/// exact Raon pattern with `Isolated`/`invert=false` is `Err`, never the
/// fallback. A CJK class without such lookaround takes the general path.
fn pretokenizer_from_hf_json(
    pre: &serde_json::Value,
) -> Result<Option<Gpt2Pretokenizer>, TokenizerError> {
    fn collect(
        p: &serde_json::Value,
        patterns: &mut Vec<(String, bool)>,
        fatal: &mut Option<String>,
    ) -> bool {
        match p.get("type").and_then(|v| v.as_str()) {
            Some("Split") => {
                let Some(re) = p
                    .get("pattern")
                    .and_then(|v| v.get("Regex"))
                    .and_then(|v| v.as_str())
                else {
                    return true;
                };
                let behavior = p.get("behavior").and_then(|v| v.as_str());
                let invert = p.get("invert").and_then(|v| v.as_bool()).unwrap_or(false);
                if raon_like(re) {
                    if re != RAON_PRETOK_PATTERN || (behavior, invert) != (Some("Isolated"), false)
                    {
                        *fatal = Some(format!(
                            "CJK-class Split with lookaround is only supported as the exact Raon pattern with \
                             behavior=Isolated invert=false (got behavior={behavior:?}, \
                             invert={invert}, exact_pattern={})",
                            re == RAON_PRETOK_PATTERN
                        ));
                        return false;
                    }
                    patterns.push((re.to_owned(), false));
                    return true;
                }
                let drop_gaps = match (behavior, invert) {
                    (Some("Isolated"), false) => false,
                    (Some("Removed"), true) => true,
                    _ => {
                        eprintln!(
                            "[tokenizer] unsupported pre_tokenizer Split (behavior={behavior:?}, \
                             invert={invert}); using canonical GPT-2 pre-tokenizer"
                        );
                        return false;
                    }
                };
                patterns.push((re.to_owned(), drop_gaps));
                true
            }
            Some("Sequence") => p
                .get("pretokenizers")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    let mut ok = true;
                    for child in arr {
                        ok &= collect(child, patterns, fatal);
                    }
                    ok
                })
                .unwrap_or(true),
            _ => true,
        }
    }
    let mut patterns = Vec::new();
    let mut fatal = None;
    let ok = collect(pre, &mut patterns, &mut fatal);
    if let Some(reason) = fatal {
        return Err(TokenizerError::UnsupportedPreTokenizer { reason });
    }
    if !ok || patterns.is_empty() {
        return Ok(None);
    }
    let mut splitters = Vec::with_capacity(patterns.len());
    for (pattern, drop_gaps) in &patterns {
        match PretokSplitter::compile_with_mode(pattern, *drop_gaps) {
            Ok(s) => splitters.push(s),
            Err(e) if raon_like(pattern) => {
                return Err(TokenizerError::UnsupportedPreTokenizer { reason: e });
            }
            Err(e) => {
                eprintln!(
                    "[tokenizer] unsupported pre_tokenizer regex ({e}); \
                     using canonical GPT-2 pre-tokenizer"
                );
                return Ok(None);
            }
        }
    }
    Ok(Some(Gpt2Pretokenizer { splitters }))
}

/// NFC-normalize `text` exactly as HF `tokenizers` does; borrowed (no
/// allocation) when `text` is already NFC.
///
/// HF's `NFC` normalizer is `unicode-normalization-alignments` 0.1.12, whose
/// tables are **Unicode 9.0.0**. Characters assigned later (e.g. U+089B,
/// U+1DF7) have combining class 0 there and are never reordered or composed,
/// so newer-Unicode normalizers (ICU) diverge from HF on them. Using the same
/// crate and tables makes the result identical by construction.
fn nfc_normalize(text: &str) -> std::borrow::Cow<'_, str> {
    use unicode_normalization_alignments::UnicodeNormalization;
    // ASCII is always NFC. The byte scan is vectorized and avoids Unicode
    // table probes per character on the dominant code/JSON prompt path.
    if text.is_ascii() || is_nfc_no_alloc(text) {
        std::borrow::Cow::Borrowed(text)
    } else {
        std::borrow::Cow::Owned(text.nfc().map(|(c, _)| c).collect())
    }
}

/// Allocation-free `text.nfc() == text` under the Unicode 9 tables.
///
/// The library's own `is_nfc` falls back to `s.chars().eq(s.chars().nfc())`
/// on a quick-check `Maybe`; that iterator buffers every pending combining
/// mark in a `SmallVec<[_; 4]>` and spills to the heap on long combining
/// runs. This keeps the library's quick check (no allocation) and replaces
/// only the `Maybe` fallback with [`is_nfc_maybe`]. May return `false` for a
/// text that is in fact NFC (the caller then builds an owned, identical
/// string); never returns `true` for a text that is not.
fn is_nfc_no_alloc(text: &str) -> bool {
    use unicode_normalization_alignments::{is_nfc_quick, IsNormalized};
    match is_nfc_quick(text.chars()) {
        IsNormalized::Yes => true,
        IsNormalized::No => false,
        IsNormalized::Maybe => is_nfc_maybe(text),
    }
}

/// Streaming UAX #15 composition check for a text that passed the quick
/// check's ordering test and contains no QC=No character (so combining marks
/// are in non-decreasing class order within each run). Mirrors the library's
/// `Recompositions` state machine while holding only the current starter and
/// the class of the last mark after it. Returns `false` as soon as a
/// composition (or a reorder that could compose) would change the text.
///
/// Two details beyond "does `starter + mark` compose":
/// * A starter that is itself precomposed (`ớ` = o U+031B U+0301) hides the
///   marks of its decomposition. A following mark with a lower class than the
///   last hidden mark is reordered *into* that decomposition and may compose
///   there (`ớ` U+0323 → `ợ` U+0301). The check cannot see that from the
///   precomposed char, so it conservatively reports "not NFC".
/// * A new starter composes with the previous one when the previous starter
///   and the *first* character of the new starter's decomposition compose
///   (Hangul L+V; Indic vowel signs), so that first character is tested.
fn is_nfc_maybe(text: &str) -> bool {
    use unicode_normalization_alignments::char::{
        canonical_combining_class, compose, decompose_canonical,
    };
    let mut starter: Option<char> = None;
    // Class of the last decomposed mark of `starter`, computed on first need.
    let mut starter_tail_ccc: Option<u8> = None;
    // Class of the last mark after `starter`; 0 = none pending.
    let mut last_ccc = 0u8;
    for ch in text.chars() {
        let ccc = canonical_combining_class(ch);
        if ccc == 0 {
            if let (Some(prev), 0) = (starter, last_ccc) {
                let mut first = None;
                decompose_canonical(ch, |d| {
                    if first.is_none() {
                        first = Some(d);
                    }
                });
                if compose(prev, first.unwrap_or(ch)).is_some() {
                    return false;
                }
            }
            starter = Some(ch);
            starter_tail_ccc = None;
            last_ccc = 0;
            continue;
        }
        // A mark before any starter is emitted as-is by the library.
        let Some(s) = starter else { continue };
        if last_ccc == 0 {
            let tail = *starter_tail_ccc.get_or_insert_with(|| {
                let mut last = s;
                decompose_canonical(s, |d| last = d);
                canonical_combining_class(last)
            });
            if ccc < tail {
                return false;
            }
        }
        // Unblocked iff the previous mark's class is strictly lower.
        if last_ccc < ccc && compose(s, ch).is_some() {
            return false;
        }
        last_ccc = ccc;
    }
    true
}

/// True iff an HF `normalizer` node is exactly NFC: `{"type":"NFC"}`, or a
/// non-empty `Sequence` made only of NFC entries. Anything else (NFD,
/// Lowercase, Replace, mixed chains, absent) is not recognized and encodes
/// without normalization, as before.
fn normalizer_is_nfc(n: &serde_json::Value) -> bool {
    match n.get("type").and_then(|v| v.as_str()) {
        Some("NFC") => true,
        Some("Sequence") => n
            .get("normalizers")
            .and_then(|v| v.as_array())
            .map(|arr| !arr.is_empty() && arr.iter().all(normalizer_is_nfc))
            .unwrap_or(false),
        _ => false,
    }
}

/// Which side of a merge rule failed validation. Used by `MissingMergeOperand`.
#[derive(Debug, Clone, Copy)]
pub enum Side {
    Left,
    Right,
}

/// Errors returned by `Tokenizer::from_*` constructors.
///
/// Replaces the prior silent `Option::None` returns. Variants distinguish
/// malformed-input failures (`MetadataMissing`, `MalformedJson`) from
/// vocab/merges inconsistencies that would cause the encoder to silently
/// corrupt output downstream (`MissingByteSymbol`, `MissingMergeOperand`,
/// `MissingMergeResult`) — see #203.
#[derive(Debug)]
pub enum TokenizerError {
    /// A required metadata field was missing or had the wrong type in the source format.
    MetadataMissing { field: &'static str },
    /// Raw JSON did not parse.
    MalformedJson(serde_json::Error),
    /// `byte_to_gpt2_char(b)` produced a char with no entry in `token_to_id`.
    /// GPT-2 BPE tokenizers MUST cover every byte 0..=255; without this,
    /// `encode_gpt2_bpe`'s initial seed would silently map to id 0.
    MissingByteSymbol { byte: u8, char: char },
    /// A merge rule referenced a left or right symbol with no entry in `token_to_id`.
    MissingMergeOperand {
        rank: usize,
        left: String,
        right: String,
        missing_side: Side,
    },
    /// A merge rule's resolved result (`left + right`) has no entry in `token_to_id`.
    /// The encoder cannot represent the post-merge state without this.
    MissingMergeResult { rank: usize, expected: String },
    /// The `pre_tokenizer` carries a pattern/mode this loader recognizes as
    /// requiring an exact emulation but cannot honor; loading would silently
    /// mis-tokenize, so it is refused.
    UnsupportedPreTokenizer { reason: String },
    /// A Tekken JSON document is structurally inconsistent with its declared
    /// vocabulary or special-token layout.
    InvalidTekken { reason: String },
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MetadataMissing { field } => {
                write!(f, "tokenizer metadata field missing or wrong type: {field}; the model file's tokenizer is damaged or incomplete — re-download the model")
            }
            Self::MalformedJson(e) => write!(f, "tokenizer JSON parse error: {e}"),
            Self::MissingByteSymbol { byte, char } => write!(
                f,
                "GPT-2 BPE vocab missing byte symbol: byte 0x{byte:02x} maps to char {char:?} which is not in token_to_id; the model file's tokenizer vocabulary is damaged — re-download the model"
            ),
            Self::MissingMergeOperand { rank, left, right, missing_side } => write!(
                f,
                "merge rule rank {rank} ({left:?}, {right:?}): {missing_side:?} symbol not in vocab; the model file's tokenizer is damaged — re-download the model"
            ),
            Self::MissingMergeResult { rank, expected } => write!(
                f,
                "merge rule rank {rank}: merged result {expected:?} not in vocab"
            ),
            Self::UnsupportedPreTokenizer { reason } => {
                write!(f, "unsupported pre_tokenizer: {reason}")
            }
            Self::InvalidTekken { reason } => {
                write!(f, "invalid Tekken tokenizer: {reason}; the model file's tokenizer is damaged — re-download the model")
            }
        }
    }
}

impl std::error::Error for TokenizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MalformedJson(e) => Some(e),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        Self::MalformedJson(e)
    }
}

pub struct Tokenizer {
    /// Token ID → string
    vocab: Vec<String>,
    /// String → token ID (for encoding)
    token_to_id: HashMap<String, u32>,
    /// BPE merge results in rank order: `merges[i]` is the merged token id
    /// for the merge rule at rank `i`. The pair → rank lookup is in
    /// `merge_pair_rank` (keyed on `(left_id, right_id)`); when a rule
    /// fires, the encoder writes `merges[rank]` directly. Empty for SP.
    ///
    /// Replaces the prior `Vec<(String, String)>` (and the intermediate
    /// `Vec<MergeRule { left, right, result }>` in earlier drafts of this
    /// refactor — `left` and `right` were never read on any path because
    /// pair lookups already go through `merge_pair_rank`, so storing only
    /// the result is sufficient and ~3× smaller per entry).
    merges: Vec<u32>,
    /// `(left_id, right_id) → rank` (= index into `merges`). Built once at
    /// construction. `(u32, u32)` is `Copy` so heap-pair lookups never clone.
    ///
    /// Named `merge_pair_rank` (not `merge_rank`) to disambiguate from the
    /// public `merge_rank(&self, id: u32) -> Option<usize>` diagnostic
    /// method (token-id → rank, O(merges) linear scan — different lookup,
    /// different shape). They compiled fine sharing the name but invited
    /// subtle field-vs-method confusion at call sites.
    merge_pair_rank: HashMap<(u32, u32), u32>,
    /// For GPT-2 BPE only: byte `b` → token id of `byte_to_gpt2_char(b).to_string()`.
    /// Construction guarantees every byte 0..=255 has a valid id (else
    /// `from_*` returns `MissingByteSymbol`), except [`BYTE_ABSENT`] entries an
    /// HF tokenizer.json without `unk_token`/`byte_fallback` admits; the encoder
    /// drops those bytes. `None` for SentencePiece tokenizers (no byte-level
    /// encoding).
    byte_to_id: Option<[u32; 256]>,
    /// Special tokens: strings like "<|im_start|>" → their token ID.
    /// Sorted longest-first for greedy matching.
    special_tokens: Vec<(String, u32)>,
    /// Number of leading Tekken vocabulary entries whose strings are direct
    /// special names rather than GPT-2 byte-encoded text. Zero for other formats.
    tekken_special_count: usize,
    pub bos_id: u32,
    /// Prepend `bos_id` in `encode()` when the model's HF tokenizer_config has
    /// `add_bos_token: true` (e.g. Cohere2: true, BOS=`<BOS_TOKEN>`=2). Without
    /// the leading BOS, BOS-trained models (Cohere, Llama) emit degenerate
    /// output. Default false (Qwen/ChatML models add no BOS).
    pub add_bos: bool,
    pub eos_id: u32,
    /// Auxiliary end-of-generation id (e.g. `<|endoftext|>` when `eos_id` is
    /// `<|im_end|>`). When a raw-text draft without ChatML finishes naturally
    /// it emits this, not `eos_id` — stop-loops must check both via
    /// `is_terminator()`. None if the vocab only has one terminator.
    pub eot_id: Option<u32>,
    /// Every id of a multi-eos `generation_config.eos_token_id` array (Llama-3.x:
    /// `<|end_of_text|>`, `<|eom_id|>`, `<|eot_id|>`); `is_terminator()` stops on all.
    gen_eos_ids: Vec<u32>,
    /// True for GPT-2 BPE (Qwen), false for SentencePiece (LLaMA).
    is_gpt2_bpe: bool,
    /// Exact merge-rank BPE for ▁-style (SentencePiece-derived) HF BPE
    /// vocabularies — the Gemma family shape: normalizer Replace(' '→'▁'),
    /// character-identity base symbols, `<0xXX>` byte fallback, merges over
    /// the whole normalized string. Off by default; enabled per-arch by the
    /// loaders that need it via [`Self::enable_sp_bpe_merges`] because the
    /// default SP path (greedy longest match) is what every existing arch's
    /// token streams were built on.
    sp_bpe: bool,
    /// HF BPE `ignore_merges`: try the entire byte-encoded pre-token in the
    /// model vocabulary before applying merges. `Some(max_raw_bytes)` enables
    /// the lookup and bounds it to tokens that could exist in that vocabulary.
    /// GGUF and models without this flag keep their existing hot path.
    ignore_merges_max_chunk_bytes: Option<usize>,
    /// SentencePiece `add_dummy_prefix`: when true, `encode_sentencepiece`
    /// prepends a `▁` to each raw text segment (the LLaMA convention —
    /// `normalizer: [Prepend("▁"), Replace(" "→"▁")]`). CONFIG-DRIVEN, not
    /// hardcoded: Gemma 4's tokenizer.json normalizer is a bare
    /// `Replace(" "→"▁")` with NO Prepend, so "The capital of France is"
    /// must encode to [818 ("The"), …] — the unconditional prefix shifted
    /// the first word to 669 ("▁The"), a one-token divergence from the HF
    /// ground truth that made short raw prompts OOD (gemma4 12B garbage
    /// replies, 2026-06-09). Resolved per-source:
    ///   - HF tokenizer.json → `sp_dummy_prefix_from_hf_json` (normalizer
    ///     Prepend / Metaspace pre_tokenizer signals);
    ///   - GGUF → `tokenizer.ggml.add_space_prefix` (default true, the
    ///     llama.cpp SPM convention).
    /// Unused on the GPT-2 BPE path.
    sp_dummy_prefix: bool,
    /// GPT-2 BPE pre-tokenizer built from the HF tokenizer.json `Split`
    /// regex(es) at load. `None` → the canonical pattern
    /// (`default_pretokenizer`), used by GGUF sources and by HF JSON that
    /// carries no (or no supported) regex. Always `None` for SentencePiece.
    hf_pretok: Option<Gpt2Pretokenizer>,
    /// The tokenizer.json declares an NFC `normalizer` (Qwen2 family):
    /// non-special text segments are NFC-normalized before pre-tokenization.
    /// GPT-2 BPE only; `false` for GGUF sources and SentencePiece.
    normalizer_nfc: bool,
    /// Lazily-built cache of each vocab id's **raw bytes** (lossless).
    ///
    /// Built on first call to [`Tokenizer::token_bytes`]. Each entry is
    /// `decode_bytes(&[id])` — the exact byte sequence the token emits,
    /// **not** `decode(&[id])` which runs `from_utf8_lossy` and can
    /// replace incomplete UTF-8 with U+FFFD.
    ///
    /// ## U+FFFD hazard
    ///
    /// `decode(&[id])` calls `String::from_utf8_lossy` on the raw bytes.
    /// For byte-fallback vocabulary entries (e.g. SentencePiece `<0xE4>`,
    /// `<0xB8>`, `<0xAD>` which encode the CJK character 中 = E4 B8 AD),
    /// each individual token's bytes are an **incomplete UTF-8 sequence**.
    /// `from_utf8_lossy` replaces each with U+FFFD (0xEF 0xBF 0xBD), so:
    ///
    /// - `decode(&[0xE4_id])` → `"\u{FFFD}"` (3 bytes EF BF BD)
    /// - `decode_bytes(&[0xE4_id])` → `[0xE4]` (1 byte)
    ///
    /// A grammar mask built on the lossy `decode()` output would see the
    /// same U+FFFD string for **every** byte-fallback token, collapsing
    /// distinct raw bytes into one replacement character. Strict JSON
    /// schema masks that need to distinguish token bytes (e.g. to allow
    /// a token whose raw bytes continue a multi-byte UTF-8 sequence
    /// inside a string value) MUST use [`Tokenizer::token_bytes`], never
    /// `decode()`.
    token_bytes_cache: std::sync::OnceLock<Vec<Vec<u8>>>,
}

/// Resolve a list of `(left_string, right_string)` merge pairs into a
/// rank-ordered `Vec<u32>` of result ids + `(left_id, right_id) → rank`
/// lookup, verifying that every operand and every merged result is
/// present in `token_to_id`. Returns `Err` on the first missing entry —
/// see #203.
fn resolve_merges(
    merges_strings: &[(String, String)],
    token_to_id: &HashMap<String, u32>,
) -> Result<(Vec<u32>, HashMap<(u32, u32), u32>), TokenizerError> {
    let mut merges = Vec::with_capacity(merges_strings.len());
    let mut merge_pair_rank: HashMap<(u32, u32), u32> =
        HashMap::with_capacity(merges_strings.len());
    let mut result_buf = String::new();
    for (rank, (l_str, r_str)) in merges_strings.iter().enumerate() {
        let left = token_to_id.get(l_str.as_str()).copied().ok_or_else(|| {
            TokenizerError::MissingMergeOperand {
                rank,
                left: l_str.clone(),
                right: r_str.clone(),
                missing_side: Side::Left,
            }
        })?;
        let right = token_to_id.get(r_str.as_str()).copied().ok_or_else(|| {
            TokenizerError::MissingMergeOperand {
                rank,
                left: l_str.clone(),
                right: r_str.clone(),
                missing_side: Side::Right,
            }
        })?;
        // Merged result string is `left + right` by BPE construction. Reuse
        // one scratch buffer across all rules.
        result_buf.clear();
        result_buf.push_str(l_str);
        result_buf.push_str(r_str);
        let result = token_to_id
            .get(result_buf.as_str())
            .copied()
            .ok_or_else(|| TokenizerError::MissingMergeResult {
                rank,
                expected: result_buf.clone(),
            })?;
        merges.push(result);
        // First-rank-wins on duplicate `(left_id, right_id)` pairs:
        // `entry().or_insert()` keeps the earlier rank. This is correct for
        // BPE semantics because the encoder's min-heap pops lowest rank
        // first — a later duplicate would never fire even if we inserted
        // it. Pathological vocabs with duplicate merge rules thus behave
        // deterministically (drop the later rule) instead of being
        // overwritten silently.
        merge_pair_rank.entry((left, right)).or_insert(rank as u32);
    }
    Ok((merges, merge_pair_rank))
}

/// `byte_to_id` entry for a byte whose GPT-2 char has no vocab symbol. Only an
/// HF tokenizer.json BPE with no `unk_token` and no `byte_fallback` admits it
/// (e.g. SmolLM2's trained vocab lacks bytes like 0x04 and 0xff): HF drops such
/// a char from the word, and `encode_gpt2_chunk` does the same.
const BYTE_ABSENT: u32 = u32::MAX;

/// For GPT-2 BPE tokenizers: build the byte → token-id lookup table by
/// running every byte 0..=255 through `byte_to_gpt2_char` and resolving
/// the resulting char string against `token_to_id`. Returns `Err` on the
/// first byte whose char isn't in the vocab — that would silently corrupt
/// `encode_gpt2_bpe`'s initial seed (#203) — unless `absent_ok`, where the
/// byte maps to [`BYTE_ABSENT`] and is dropped at encode time.
fn build_byte_to_id(
    token_to_id: &HashMap<String, u32>,
    absent_ok: bool,
) -> Result<[u32; 256], TokenizerError> {
    let mut out = [0u32; 256];
    let mut buf = [0u8; 4];
    for b in 0u32..=255 {
        let ch = byte_to_gpt2_char(b as u8);
        let s = ch.encode_utf8(&mut buf);
        out[b as usize] = match token_to_id.get(s) {
            Some(&id) => id,
            None if absent_ok => BYTE_ABSENT,
            None => {
                return Err(TokenizerError::MissingByteSymbol {
                    byte: b as u8,
                    char: ch,
                })
            }
        };
    }
    Ok(out)
}

/// Decide whether the SentencePiece encode path should prepend a dummy `▁`
/// by reading the HF tokenizer.json normalizer / pre_tokenizer config
/// instead of assuming the LLaMA convention.
///
/// Signals that mean "yes, prepend":
///   - a `Prepend` normalizer, top-level or inside a `Sequence` — the
///     LLaMA-2 style `[Prepend("▁"), Replace(" "→"▁")]` chain;
///   - a `Metaspace` pre_tokenizer (top-level or inside a `Sequence`)
///     whose `prepend_scheme` is `"always"`/`"first"`, or — legacy
///     serialization — whose `add_prefix_space` is true (the T5-style
///     `Precompiled` charsmap + `Metaspace` pairing; the charsmap itself
///     never carries the dummy-prefix flag, Metaspace does).
///
/// No signal (e.g. Gemma 4's bare `Replace(" "→"▁")` normalizer, null
/// pre_tokenizer) means the model's tokenizer does NOT want a dummy
/// prefix — see the `sp_dummy_prefix` field doc for the gemma4 failure
/// mode that motivated this.
fn sp_dummy_prefix_from_hf_json(tok: &serde_json::Value) -> bool {
    fn normalizer_prepends(n: &serde_json::Value) -> bool {
        match n.get("type").and_then(|v| v.as_str()) {
            Some("Prepend") => true,
            Some("Sequence") => n
                .get("normalizers")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().any(normalizer_prepends))
                .unwrap_or(false),
            _ => false,
        }
    }
    fn pretokenizer_prepends(p: &serde_json::Value) -> bool {
        match p.get("type").and_then(|v| v.as_str()) {
            Some("Metaspace") => match p.get("prepend_scheme").and_then(|v| v.as_str()) {
                Some("always") | Some("first") => true,
                Some(_) => false, // "never"
                // Legacy Metaspace serialization (tokenizers < 0.14):
                // `add_prefix_space: bool`, default true.
                None => p
                    .get("add_prefix_space")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            },
            Some("Sequence") => p
                .get("pretokenizers")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().any(pretokenizer_prepends))
                .unwrap_or(false),
            _ => false,
        }
    }
    let normalizer = tok.get("normalizer").filter(|v| !v.is_null());
    let pre_tokenizer = tok.get("pre_tokenizer").filter(|v| !v.is_null());
    // A tokenizer.json that declares NEITHER stage tells us nothing, and the
    // historic behaviour for those was an unconditional dummy prefix (the
    // LLaMA convention). Preserve that exactly — changing the default here
    // would silently re-tokenize every already-supported SentencePiece model.
    // Gemma 4 is not affected by this fallback: it DOES declare a normalizer
    // (a bare `Replace(" "→"▁")`), so it reaches the derived answer below and
    // correctly resolves to false.
    if normalizer.is_none() && pre_tokenizer.is_none() {
        return true;
    }
    normalizer.map(normalizer_prepends).unwrap_or(false)
        || pre_tokenizer.map(pretokenizer_prepends).unwrap_or(false)
}

/// Upper bound for a Tekken file's `default_num_special_tokens`.
const TEKKEN_MAX_SPECIAL_TOKENS: usize = 1 << 16;

#[derive(serde::Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Option<Vec<TekkenSpecialEntry>>,
}

#[derive(serde::Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(serde::Deserialize)]
struct TekkenVocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(serde::Deserialize)]
struct TekkenSpecialEntry {
    rank: usize,
    token_str: String,
}

fn invalid_tekken(reason: impl Into<String>) -> TokenizerError {
    TokenizerError::InvalidTekken {
        reason: reason.into(),
    }
}

/// Tekken's generated names are decodable vocabulary entries, but are not
/// special tokens and must not be matched in input text.
fn tekken_placeholder(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("<SPECIAL_") else {
        return false;
    };
    let Some(digits) = rest.strip_suffix('>') else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn tekken_token_string(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        out.push(byte_to_gpt2_char(b));
    }
    out
}

impl Tokenizer {
    /// Load tokenizer from GGUF metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, TokenizerError> {
        // Read vocabulary
        let tokens_meta =
            gguf.meta("tokenizer.ggml.tokens")
                .ok_or(TokenizerError::MetadataMissing {
                    field: "tokenizer.ggml.tokens",
                })?;
        let vocab: Vec<String> = match tokens_meta {
            MetaValue::Array(arr) => arr
                .iter()
                .map(|v| match v {
                    MetaValue::String(s) => s.clone(),
                    _ => String::new(),
                })
                .collect(),
            _ => {
                return Err(TokenizerError::MetadataMissing {
                    field: "tokenizer.ggml.tokens",
                })
            }
        };

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        // Read merge rules (raw string pairs; resolved to ids below).
        let merges_strings: Vec<(String, String)> =
            if let Some(MetaValue::Array(arr)) = gguf.meta("tokenizer.ggml.merges") {
                arr.iter()
                    .filter_map(|v| {
                        if let MetaValue::String(s) = v {
                            let parts: Vec<&str> = s.splitn(2, ' ').collect();
                            if parts.len() == 2 {
                                Some((parts[0].to_string(), parts[1].to_string()))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };

        let bos_id = gguf.meta_u32("tokenizer.ggml.bos_token_id").unwrap_or(1);
        let eos_id = gguf.meta_u32("tokenizer.ggml.eos_token_id").unwrap_or(2);
        let endoftext = token_to_id.get("<|endoftext|>").copied();
        let im_end = token_to_id.get("<|im_end|>").copied();
        let eot_id = match (endoftext, im_end) {
            (Some(et), Some(ie)) if et != eos_id && ie == eos_id => Some(et),
            (Some(et), _) if et != eos_id => Some(et),
            _ => None,
        };

        // Detect tokenizer type
        let model_type = gguf.meta_str("tokenizer.ggml.model").unwrap_or("llama");
        let is_gpt2_bpe = model_type == "gpt2";
        // SP dummy prefix: GGUF carries it as `tokenizer.ggml.add_space_prefix`
        // (llama.cpp SPM convention, default true when absent).
        let sp_dummy_prefix = match gguf.meta("tokenizer.ggml.add_space_prefix") {
            Some(MetaValue::Bool(b)) => *b,
            _ => true,
        };

        // Build special tokens list: vocab entries matching <|...|> or </...> patterns
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || (tok.starts_with("<")
                    && tok.ends_with(">")
                    && tok.len() > 3
                    && !tok.contains(' '))
            {
                special_tokens.push((tok.clone(), i as u32));
            }
        }
        // Sort longest-first for greedy matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        // Resolve merges to token ids; reject inconsistent vocab/merges (#203).
        let (merges, merge_pair_rank) = resolve_merges(&merges_strings, &token_to_id)?;
        // For GPT-2 BPE, every byte 0..=255 must have a vocab entry. SP doesn't need this.
        let byte_to_id = if is_gpt2_bpe {
            Some(build_byte_to_id(&token_to_id, false)?)
        } else {
            None
        };

        Ok(Tokenizer {
            vocab,
            token_to_id,
            merges,
            merge_pair_rank,
            byte_to_id,
            special_tokens,
            tekken_special_count: 0,
            bos_id,
            eos_id,
            add_bos: false,
            eot_id,
            gen_eos_ids: Vec::new(),
            is_gpt2_bpe,
            ignore_merges_max_chunk_bytes: None,
            sp_dummy_prefix,
            hf_pretok: None,
            normalizer_nfc: false,
            sp_bpe: false,
            token_bytes_cache: std::sync::OnceLock::new(),
        })
    }

    /// Load Mistral's Tekken JSON vocabulary. Tekken stores raw token bytes,
    /// while the shared encoder uses GPT-2's byte-to-character alphabet.
    pub fn from_tekken_json(json_str: &str) -> Result<Self, TokenizerError> {
        use base64::Engine as _;

        let file: TekkenFile = serde_json::from_str(json_str)?;
        let splitter = PretokSplitter::compile(&file.config.pattern)
            .map_err(|reason| TokenizerError::UnsupportedPreTokenizer { reason })?;
        let listed = file
            .special_tokens
            .as_ref()
            .ok_or_else(|| invalid_tekken("special_tokens is missing"))?;
        let s = file.config.default_num_special_tokens;
        // `s` sizes the allocations below; published files declare 1,000.
        if s > TEKKEN_MAX_SPECIAL_TOKENS {
            return Err(invalid_tekken(format!(
                "default_num_special_tokens ({s}) is larger than {TEKKEN_MAX_SPECIAL_TOKENS}"
            )));
        }
        if listed.len() > s {
            return Err(invalid_tekken(format!(
                "more special tokens listed ({}) than default_num_special_tokens ({s})",
                listed.len()
            )));
        }
        let n = file
            .config
            .default_vocab_size
            .checked_sub(s)
            .ok_or_else(|| {
                invalid_tekken("default_vocab_size is smaller than default_num_special_tokens")
            })?;
        if n < 256 {
            return Err(invalid_tekken(format!(
                "default vocabulary has fewer than 256 byte tokens (n={n})"
            )));
        }
        if n > file.vocab.len() {
            return Err(invalid_tekken(format!(
                "default vocabulary needs {n} entries but the file has {}",
                file.vocab.len()
            )));
        }
        for (i, entry) in listed.iter().enumerate() {
            if entry.rank != i {
                return Err(invalid_tekken(format!(
                    "special token at index {i} has rank {}",
                    entry.rank
                )));
            }
        }

        let mut special_names = Vec::with_capacity(s);
        let mut seen_names = HashSet::with_capacity(s);
        for rank in 0..s {
            let name = match listed.get(rank) {
                Some(entry) => entry.token_str.clone(),
                None => format!("<SPECIAL_{rank}>"),
            };
            if name.is_empty() {
                return Err(invalid_tekken(format!(
                    "special token at rank {rank} has an empty name"
                )));
            }
            if !seen_names.insert(name.clone()) {
                return Err(invalid_tekken(format!(
                    "special token name {name:?} is repeated at rank {rank}"
                )));
            }
            special_names.push(name);
        }
        let bos_id = special_names
            .iter()
            .position(|name| name == "<s>")
            .ok_or_else(|| invalid_tekken("no special token named <s>"))?;
        let eos_id = special_names
            .iter()
            .position(|name| name == "</s>")
            .ok_or_else(|| invalid_tekken("no special token named </s>"))?;

        let mut vocab = Vec::with_capacity(file.config.default_vocab_size);
        vocab.extend(special_names.iter().cloned());
        let mut token_to_id = HashMap::with_capacity(n + s);
        let mut raw_tokens: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut raw_to_id = HashMap::with_capacity(n);
        let mut longest_token_bytes = 1usize;
        for (rank, entry) in file.vocab.iter().take(n).enumerate() {
            if entry.rank != rank {
                return Err(invalid_tekken(format!(
                    "vocabulary entry at index {rank} has rank {}",
                    entry.rank
                )));
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(&entry.token_bytes)
                .map_err(|e| {
                    invalid_tekken(format!("vocabulary entry {rank} has invalid base64: {e}"))
                })?;
            if bytes.is_empty() {
                return Err(invalid_tekken(format!("vocabulary entry {rank} is empty")));
            }
            if rank < 256 && bytes.as_slice() != [rank as u8] {
                return Err(invalid_tekken(format!(
                    "byte vocabulary entry {rank} is not its single byte"
                )));
            }
            let id = (s + rank) as u32;
            if raw_to_id.insert(bytes.clone(), id).is_some() {
                return Err(invalid_tekken(format!(
                    "vocabulary entry {rank} repeats an earlier token"
                )));
            }
            let mapped = tekken_token_string(&bytes);
            vocab.push(mapped.clone());
            token_to_id.insert(mapped, id);
            longest_token_bytes = longest_token_bytes.max(bytes.len());
            raw_tokens.push(bytes);
        }

        // Ordinary entries are inserted first so a same-named ordinary token
        // keeps its place in the raw BPE lookup. Special literals still use
        // `special_tokens` for atomic matching during `encode`.
        let mut special_tokens = Vec::new();
        for (rank, name) in special_names.iter().enumerate() {
            if !tekken_placeholder(name) {
                special_tokens.push((name.clone(), rank as u32));
                token_to_id.entry(name.clone()).or_insert(rank as u32);
            }
        }
        special_tokens.sort_by_key(|t| Reverse(t.0.len()));

        let mut merges = Vec::with_capacity(n);
        for rank in 0..n {
            merges.push((s + rank) as u32);
        }
        let mut merge_pair_rank = HashMap::new();
        for (rank, token) in raw_tokens.iter().enumerate().skip(256) {
            for split in 1..token.len() {
                let left = raw_to_id.get(&token[..split]).copied();
                let right = raw_to_id.get(&token[split..]).copied();
                if let (Some(left), Some(right)) = (left, right) {
                    merge_pair_rank.insert((left, right), rank as u32);
                }
            }
        }
        let byte_to_id = std::array::from_fn(|b| (s + b) as u32);

        Ok(Tokenizer {
            vocab,
            token_to_id,
            merges,
            merge_pair_rank,
            byte_to_id: Some(byte_to_id),
            special_tokens,
            tekken_special_count: s,
            bos_id: bos_id as u32,
            eos_id: eos_id as u32,
            add_bos: true,
            eot_id: None,
            gen_eos_ids: Vec::new(),
            is_gpt2_bpe: true,
            ignore_merges_max_chunk_bytes: Some(longest_token_bytes),
            sp_dummy_prefix: false,
            hf_pretok: Some(Gpt2Pretokenizer {
                splitters: vec![splitter],
            }),
            normalizer_nfc: false,
            sp_bpe: false,
            token_bytes_cache: std::sync::OnceLock::new(),
        })
    }

    /// Load tokenizer from HuggingFace tokenizer.json (embedded in HFQ metadata).
    pub fn from_hf_json(json_str: &str) -> Result<Self, TokenizerError> {
        let tok: serde_json::Value = serde_json::from_str(json_str)?;
        let model = tok
            .get("model")
            .ok_or(TokenizerError::MetadataMissing { field: "model" })?;

        let vocab_map = model.get("vocab").and_then(|v| v.as_object()).ok_or(
            TokenizerError::MetadataMissing {
                field: "model.vocab",
            },
        )?;
        let vocab_size = vocab_map.len();

        let mut vocab = vec![String::new(); vocab_size + 100];
        let mut token_to_id = HashMap::with_capacity(vocab_size);
        for (token, id_val) in vocab_map {
            let id = id_val.as_u64().ok_or(TokenizerError::MetadataMissing {
                field: "model.vocab[*]: non-integer id",
            })? as u32;
            if (id as usize) >= vocab.len() {
                vocab.resize(id as usize + 1, String::new());
            }
            vocab[id as usize] = token.clone();
            token_to_id.insert(token.clone(), id);
        }

        let merges_strings: Vec<(String, String)> =
            if let Some(merges_arr) = model.get("merges").and_then(|v| v.as_array()) {
                merges_arr
                    .iter()
                    .filter_map(|v| {
                        // HF tokenizer.json stores merges as either "a b" strings or ["a", "b"] arrays
                        if let Some(s) = v.as_str() {
                            let parts: Vec<&str> = s.splitn(2, ' ').collect();
                            if parts.len() == 2 {
                                return Some((parts[0].to_string(), parts[1].to_string()));
                            }
                        }
                        if let Some(arr) = v.as_array() {
                            if arr.len() == 2 {
                                if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                                    return Some((a.to_string(), b.to_string()));
                                }
                            }
                        }
                        None
                    })
                    .collect()
            } else {
                Vec::new()
            };

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        if let Some(added) = tok.get("added_tokens").and_then(|v| v.as_array()) {
            for at in added {
                if let (Some(content), Some(id)) = (
                    at.get("content").and_then(|v| v.as_str()),
                    at.get("id").and_then(|v| v.as_u64()),
                ) {
                    let id = id as u32;
                    if (id as usize) >= vocab.len() {
                        vocab.resize(id as usize + 1, String::new());
                    }
                    vocab[id as usize] = content.to_string();
                    token_to_id.insert(content.to_string(), id);
                    // Every `added_tokens` entry is an atomic token in the
                    // tokenizer's intended encoding — the `special` field
                    // marks SEMANTIC specials (BOS/EOS that need engine-
                    // side handling) but does NOT mean "merge me back into
                    // BPE." The DeepSeek V4 tokenizer marks all of
                    // `<｜User｜>`, `<｜Assistant｜>`, `｜DSML｜`, the
                    // `<｜tool▁*｜>` family, etc. as `special=false` even
                    // though they MUST encode as single tokens for the
                    // model to recognize them. Without this fix
                    // `<｜DSML｜tool_calls>` BPE-fragments into 9 pieces
                    // and tool calls round-trip into garbled output.
                    let _ = at.get("special"); // we no longer gate on this
                    special_tokens.push((content.to_string(), id));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos_id = token_to_id
            .get("<|endoftext|>")
            .copied()
            .or_else(|| token_to_id.get("<s>").copied())
            .unwrap_or(1);
        let eos_id = token_to_id
            .get("<|im_end|>")
            .copied()
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .or_else(|| token_to_id.get("</s>").copied())
            .unwrap_or(2);
        let endoftext = token_to_id.get("<|endoftext|>").copied();
        let eot_id = match endoftext {
            Some(et) if et != eos_id => Some(et),
            _ => None,
        };

        // GPT-2 byte-level BPE uses Ġ-prefixed space tokens (Qwen); SentencePiece
        // BPE uses ▁ (Gemma, LLaMA).
        //
        // The historic test was `contains("Ġthe") || contains("Ġ")`. Gemma 4
        // carries exactly ONE stray Ġ token against ~137k ▁ tokens, so the bare
        // `contains("Ġ")` clause misfired and sent it down the GPT-2 path, where
        // byte-coverage construction fails.
        //
        // The added `n_gpt2 > n_sp` guard is deliberately conjunctive with the
        // original Ġ clause rather than replacing it, so this can only change
        // the verdict for a vocabulary in which ▁ strictly OUTNUMBERS Ġ. Such a
        // vocabulary is SentencePiece by construction and was already being
        // misclassified; every vocabulary the old test got right keeps its
        // previous answer. Real GPT-2 BPE vocabularies match "Ġthe" and never
        // reach the second clause at all.
        let n_gpt2 = token_to_id.keys().filter(|t| t.starts_with('Ġ')).count();
        let n_sp = token_to_id.keys().filter(|t| t.starts_with('▁')).count();
        let is_gpt2_bpe =
            token_to_id.contains_key("Ġthe") || (token_to_id.contains_key("Ġ") && n_gpt2 > n_sp);
        // SP dummy prefix is a property of the model's normalizer /
        // pre_tokenizer config, NOT of SentencePiece itself — read it from
        // the tokenizer.json instead of assuming the LLaMA convention.
        let sp_dummy_prefix = sp_dummy_prefix_from_hf_json(&tok);
        // GPT-2 pre-tokenizer: honor the tokenizer.json `Split` regex(es)
        // (compiled once, here); `None` → canonical fallback.
        let hf_pretok = if is_gpt2_bpe {
            match tok.get("pre_tokenizer").filter(|v| !v.is_null()) {
                Some(v) => pretokenizer_from_hf_json(v)?,
                None => None,
            }
        } else {
            None
        };
        // Recognized tokenizer.json `normalizer: NFC` (GPT-2 path only; the
        // SentencePiece path is untouched). Any other normalizer shape is
        // ignored, as before.
        let normalizer_nfc = is_gpt2_bpe
            && tok
                .get("normalizer")
                .map(normalizer_is_nfc)
                .unwrap_or(false);
        // HF BPE checks for an exact whole-pretoken vocabulary hit *before*
        // merging when `ignore_merges` is set. The model vocab alone determines
        // this bound (added tokens are handled separately before BPE).
        let ignore_merges_max_chunk_bytes = (is_gpt2_bpe
            && model.get("ignore_merges").and_then(|v| v.as_bool()) == Some(true))
        .then(|| {
            vocab_map
                .keys()
                .map(|s| s.chars().count())
                .max()
                .unwrap_or(0)
        });

        let (merges, merge_pair_rank) = resolve_merges(&merges_strings, &token_to_id)?;
        // HF BPE drops a char it has no symbol for when there is neither an
        // `unk_token` nor `byte_fallback`; mirror that instead of refusing.
        let byte_absent_ok = model.get("unk_token").map_or(true, |v| v.is_null())
            && model.get("byte_fallback").and_then(|v| v.as_bool()) != Some(true);
        let byte_to_id = if is_gpt2_bpe {
            Some(build_byte_to_id(&token_to_id, byte_absent_ok)?)
        } else {
            None
        };

        Ok(Tokenizer {
            vocab,
            token_to_id,
            merges,
            merge_pair_rank,
            byte_to_id,
            special_tokens,
            tekken_special_count: 0,
            bos_id,
            eos_id,
            add_bos: false,
            eot_id,
            gen_eos_ids: Vec::new(),
            is_gpt2_bpe,
            ignore_merges_max_chunk_bytes,
            sp_dummy_prefix,
            hf_pretok,
            normalizer_nfc,
            sp_bpe: false,
            token_bytes_cache: std::sync::OnceLock::new(),
        })
    }

    /// Load tokenizer from HFQ metadata. Tries (in order):
    ///
    ///   1. `meta.tokenizer` as a HuggingFace `tokenizer.json` blob —
    ///      the format the safetensors-side quantizer writes.
    ///   2. `meta.tekken` as a Mistral Tekken JSON blob — the format the
    ///      NemoChonk converter writes.
    ///   3. `meta.gguf_meta.tokenizer.ggml.*` array fields — the format the
    ///      GGUF-side quantizer writes (preserves the original GGUF
    ///      tokenizer verbatim, no HF-format translation).
    ///
    /// Returns `Err(MetadataMissing)` if none is present.
    ///
    /// Load tokenizer from a tokenizer.json file on disk.
    /// Returns `Ok(None)` if the file is missing or unreadable; `Err` if the
    /// file exists but fails to parse as a valid tokenizer.
    pub fn from_tokenizer_json(path: &std::path::Path) -> Result<Option<Self>, TokenizerError> {
        let json_str = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(_) => return Ok(None),
        };
        Self::from_hf_json(&json_str).map(Some)
    }

    pub fn from_hfq_metadata(metadata_json: &str) -> Result<Self, TokenizerError> {
        let meta: serde_json::Value = serde_json::from_str(metadata_json)?;
        if let Some(tok_str) = meta.get("tokenizer").and_then(|v| v.as_str()) {
            let mut t = Self::from_hf_json(tok_str)?;
            // `from_hf_json` infers bos/eos from vocab heuristics (it defaults bos
            // to `<|endoftext|>`), which is WRONG for models whose BOS differs —
            // e.g. LFM2.5 bos = `<|startoftext|>` (id 1), not `<|endoftext|>`
            // (id 2). `generation_config.{bos,eos}_token_id` is the authoritative
            // HF source; override from it when present. An array eos (multi-eos,
            // Llama-3.x) feeds `gen_eos_ids`, see below. Embedded by the quantizer
            // at convert time. (LFM2.5-350M daemon bring-up, 2026-06-07.)
            if let Some(gc) = meta.get("generation_config") {
                if let Some(b) = gc.get("bos_token_id").and_then(|v| v.as_u64()) {
                    if (b as usize) < t.vocab.len() {
                        t.bos_id = b as u32;
                    }
                }
                match gc.get("eos_token_id") {
                    Some(serde_json::Value::Array(ids)) => {
                        let ids: Vec<u32> = ids
                            .iter()
                            .filter_map(|v| v.as_u64())
                            .filter(|&e| (e as usize) < t.vocab.len())
                            .map(|e| e as u32)
                            .collect();
                        // A heuristic eos outside the list is not an eos at all
                        // (Llama-3 has no `</s>`, so it fell back to id 2 = "#"):
                        // take HF's primary, tokenizer_config.eos_token, else the
                        // first listed id. A heuristic eos inside the list is kept.
                        if !ids.contains(&t.eos_id) {
                            let primary = meta
                                .get("tokenizer_config")
                                .and_then(|tc| tc.get("eos_token"))
                                .and_then(|v| v.as_str())
                                .and_then(|s| t.token_to_id.get(s).copied())
                                .filter(|id| ids.contains(id));
                            if let Some(e) = primary.or(ids.first().copied()) {
                                t.eos_id = e;
                            }
                        }
                        t.gen_eos_ids = ids;
                    }
                    Some(e) => {
                        if let Some(e) = e.as_u64().filter(|&e| (e as usize) < t.vocab.len()) {
                            t.eos_id = e as u32;
                        }
                    }
                    None => {}
                }
            }
            // Honor HF `add_bos_token` from the embedded tokenizer_config (e.g.
            // Cohere2 = true). Drives the BOS prepend in `encode()`. An explicit
            // true or false is authoritative; only fall through to arch defaults
            // when the key is absent.
            let add_bos_explicit = meta
                .get("tokenizer_config")
                .and_then(|tc| tc.get("add_bos_token"))
                .and_then(|v| v.as_bool());
            if let Some(ab) = add_bos_explicit {
                t.add_bos = ab;
            } else if let Some(arch) = meta.get("architecture").and_then(|v| v.as_str()) {
                // LFM2.5 family (arch "lfm2" / "lfm2_moe") is BOS-trained: the
                // chat_template starts with `{{- bos_token -}}` and HF's
                // AutoTokenizer adds BOS for raw prompts (verified: 350M
                // "The capital of France is" -> [1, 1098, ...] via HF, but
                // hipfire's add_bos is false when tokenizer_config lacks
                // `add_bos_token`, so raw prompts miss BOS and the model
                // sees position-shifted inputs -> single-token attractor
                // (230M: 856 " is" x8, 350M: 540 x8). Default add_bos true
                // for LFM only when the flag is absent; encode() still
                // suppresses a double-BOS when text already starts with the
                // BOS literal (Jinja-rendered chat path).
                if arch == "lfm2" || arch == "lfm2_moe" {
                    t.add_bos = true;
                }
            }
            // The `generation_config` eos override above can displace the
            // `<|im_end|>` terminator inferred from the vocab; restore it so
            // `is_terminator` covers the ChatML turn boundary.
            t.ensure_chatml_terminator();
            return Ok(t);
        }
        if let Some(tekken_str) = meta.get("tekken").and_then(|v| v.as_str()) {
            return Self::from_tekken_json(tekken_str);
        }
        if let Some(gguf_meta) = meta.get("gguf_meta") {
            let mut t = Self::from_gguf_meta_json(gguf_meta)?;
            t.ensure_chatml_terminator();
            return Ok(t);
        }
        Err(TokenizerError::MetadataMissing {
            field: "tokenizer | tekken | gguf_meta",
        })
    }

    /// Load tokenizer from a JSON-serialized GGUF metadata tree. Mirrors
    /// `from_gguf` field-for-field but reads `serde_json::Value` instead of
    /// the live `GgufFile`. Used by the GGUF→MQ4 quantize path so a
    /// converted `.mq4` is fully self-sufficient (no GGUF-on-disk fallback).
    pub fn from_gguf_meta_json(meta: &serde_json::Value) -> Result<Self, TokenizerError> {
        let tokens_arr = meta
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or(TokenizerError::MetadataMissing {
                field: "tokenizer.ggml.tokens",
            })?;
        let vocab: Vec<String> = tokens_arr
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        let merges_strings: Vec<(String, String)> = meta
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|s| {
                        let s = s.as_str()?;
                        let parts: Vec<&str> = s.splitn(2, ' ').collect();
                        if parts.len() == 2 {
                            Some((parts[0].to_string(), parts[1].to_string()))
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let bos_id = meta
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32;
        let eos_id = meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as u32;

        let endoftext = token_to_id.get("<|endoftext|>").copied();
        let im_end = token_to_id.get("<|im_end|>").copied();
        let eot_id = match (endoftext, im_end) {
            (Some(et), Some(ie)) if et != eos_id && ie == eos_id => Some(et),
            (Some(et), _) if et != eos_id => Some(et),
            _ => None,
        };

        let model_type = meta
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");
        let is_gpt2_bpe = model_type == "gpt2";
        // Mirrors `from_gguf`: llama.cpp SPM convention defaults the dummy
        // prefix ON when `tokenizer.ggml.add_space_prefix` is absent.
        let sp_dummy_prefix = meta
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || (tok.starts_with("<")
                    && tok.ends_with(">")
                    && tok.len() > 3
                    && !tok.contains(' '))
            {
                special_tokens.push((tok.clone(), i as u32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let (merges, merge_pair_rank) = resolve_merges(&merges_strings, &token_to_id)?;
        let byte_to_id = if is_gpt2_bpe {
            Some(build_byte_to_id(&token_to_id, false)?)
        } else {
            None
        };

        Ok(Tokenizer {
            vocab,
            token_to_id,
            merges,
            merge_pair_rank,
            byte_to_id,
            special_tokens,
            tekken_special_count: 0,
            bos_id,
            eos_id,
            add_bos: false,
            eot_id,
            gen_eos_ids: Vec::new(),
            is_gpt2_bpe,
            ignore_merges_max_chunk_bytes: None,
            sp_dummy_prefix,
            hf_pretok: None,
            normalizer_nfc: false,
            sp_bpe: false,
            token_bytes_cache: std::sync::OnceLock::new(),
        })
    }

    /// GPT-2 BPE pre-tokenizer: the tokenizer.json `Split` chain when one was
    /// loaded, else the shared canonical splitter (compiled once, lazily).
    fn pretokenizer(&self) -> &Gpt2Pretokenizer {
        self.hf_pretok
            .as_ref()
            .unwrap_or_else(|| default_pretokenizer())
    }

    /// True if `id` is any end-of-generation terminator (`eos_id` or the
    /// auxiliary `eot_id` — e.g. `<|endoftext|>` when `eos_id` is `<|im_end|>`).
    /// Decode loops MUST check this instead of `== eos_id` — a raw-text draft
    /// without ChatML naturally emits `<|endoftext|>`, not `<|im_end|>`, and a
    /// bare `eos_id` compare silently falls through, causing the post-EOT
    /// attractor loop (bench findings 2026-04-24 §3.5).
    #[inline]
    pub fn is_terminator(&self, id: u32) -> bool {
        id == self.eos_id || self.eot_id == Some(id) || self.gen_eos_ids.contains(&id)
    }

    /// All end-of-generation terminator IDs accepted by [`Self::is_terminator`].
    pub fn terminator_ids(&self) -> Vec<u32> {
        let mut ids = vec![self.eos_id];
        if let Some(eot) = self.eot_id {
            if !ids.contains(&eot) {
                ids.push(eot);
            }
        }
        for &id in &self.gen_eos_ids {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }

    /// Keep `<|im_end|>` in the terminator set whenever this vocab carries it.
    ///
    /// Qwen ChatML templates close assistant turns with `<|im_end|>`. The
    /// multi-slot `SlotEngine` (`serve_engine.rs`) stops only on
    /// [`Self::is_terminator`]; the single-slot AR/DFlash routes and the
    /// emitter also compare the `<|im_end|>` literal (`im_end_token ==
    /// Some(next_token)` in `ar.rs`, `qwen_dflash_decoded_eot_from_tokens`,
    /// `vision.rs`), so they stopped on it already. When the embedded
    /// `generation_config` pins `eos_token_id` to `<|endoftext|>` (chandra-ocr-2
    /// does exactly this), the override displaces the `<|im_end|>` eos inferred
    /// from the vocab, and every turn then decodes on to `max_tokens` after the
    /// model emitted `<|im_end|>`: the emitter suppresses the marker and reports
    /// `stop`, while the engine keeps sampling (chandra-ocr-2 q8 served 2026-10-29:
    /// a two-token "Hello!" cost 31.75 s at `max_tokens=2048`).
    ///
    /// Only a degenerate auxiliary slot (none, or a copy of `eos_id`) is
    /// replaced, so a loader that already resolved a real second terminator is
    /// left untouched.
    fn ensure_chatml_terminator(&mut self) {
        let Some(im_end) = self.token_to_id.get("<|im_end|>").copied() else {
            return;
        };
        if im_end == self.eos_id || self.eot_id == Some(im_end) {
            return;
        }
        if self.eot_id.map_or(true, |eot| eot == self.eos_id) {
            self.eot_id = Some(im_end);
        }
    }

    /// Look up a special token's ID by literal content. Returns `None`
    /// when the token is not registered as a special token in this
    /// tokenizer (e.g. an older Qwen vocab without `<tool_call>`).
    pub fn special_token_id(&self, content: &str) -> Option<u32> {
        self.special_tokens
            .iter()
            .find(|(s, _)| s == content)
            .map(|(_, id)| *id)
    }

    /// Decode a sequence of token IDs to text.
    /// Handles both GPT-2 BPE (Ġ=space, Ċ=newline) and SentencePiece (▁=space).
    /// For GPT-2 BPE: collects all bytes first, then does UTF-8 conversion once
    /// (individual tokens can be incomplete UTF-8 sequences in byte-level BPE).
    pub fn decode(&self, tokens: &[u32]) -> String {
        // hunt3 H-C: delegate to the byte-correct decode_bytes path then
        // from_utf8_lossy once, so multi-byte chars split across <0xHH>
        // fallback tokens (e.g. CJK 中 = E4 B8 AD) reassemble instead of
        // mojibake-ing via `byte as char`. Covers both BPE and SentencePiece.
        String::from_utf8_lossy(&self.decode_bytes(tokens)).into_owned()
    }

    /// Decode tokens to raw bytes (for incremental UTF-8 streaming).
    /// Use with `std::str::from_utf8()` + `valid_up_to()` to emit only
    /// complete UTF-8 sequences, buffering partial multi-byte chars.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &id in tokens {
            self.decode_token_bytes_into(id, &mut bytes);
        }
        bytes
    }

    /// Append one token's raw bytes to `out`. Decoding is per token, so
    /// appending each id in turn yields exactly [`Self::decode_bytes`] of
    /// the whole sequence: a decode loop keeps one growing buffer instead of
    /// re-decoding its full history every token. Out-of-range ids append
    /// nothing.
    pub fn decode_token_bytes_into(&self, id: u32, out: &mut Vec<u8>) {
        let Some(tok) = self.vocab.get(id as usize) else {
            return;
        };
        if (id as usize) < self.tekken_special_count {
            out.extend_from_slice(tok.as_bytes());
            return;
        }
        if self.is_gpt2_bpe {
            for ch in tok.chars() {
                match ch {
                    'Ġ' => out.push(b' '),
                    'Ċ' => out.push(b'\n'),
                    'ĉ' => out.push(b'\t'),
                    c if c.is_ascii() => out.push(c as u8),
                    c => {
                        if let Some(b) = gpt2_char_to_byte(c) {
                            out.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            let s = c.encode_utf8(&mut buf);
                            out.extend_from_slice(s.as_bytes());
                        }
                    }
                }
            }
        } else {
            // hunt3 H-C: byte-correct path — <0xHH> fallback tokens must
            // emit raw bytes, not `byte as char` re-UTF8-encoded codepoints.
            let decoded = tok.replace('▁', " ");
            out.extend_from_slice(&decode_hex_escapes_bytes(&decoded));
        }
    }

    /// Return the **raw bytes** for a single vocab id, losslessly.
    ///
    /// This is the byte-exact path for grammar mask construction: it
    /// calls [`Self::decode_bytes`] on `[id]`, which maps GPT-2 BPE
    /// chars to their original bytes and emits SentencePiece `<0xHH>`
    /// byte-fallback tokens as the raw byte `0xHH` — never
    /// `from_utf8_lossy`.
    ///
    /// Contrast with [`Self::decode`] which returns a `String` via
    /// `from_utf8_lossy`: for byte-fallback tokens whose bytes are
    /// incomplete UTF-8 (e.g. `<0xE4>` = byte 0xE4, the first byte of
    /// 中 = E4 B8 AD), `decode(&[id])` produces `"\u{FFFD}"` (U+FFFD
    /// replacement character), while `token_bytes(id)` returns
    /// `[0xE4]`. See the `token_bytes_cache` field doc for the full
    /// hazard description.
    ///
    /// The table is built once on first access and cached for the
    /// lifetime of the `Tokenizer`. Out-of-range ids return an empty
    /// slice.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let table = self
            .token_bytes_cache
            .get_or_init(|| self.build_token_bytes_table());
        table.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Build the full id → raw-bytes table by calling
    /// [`Self::decode_bytes`] on each single-token id sequence.
    fn build_token_bytes_table(&self) -> Vec<Vec<u8>> {
        let n = self.vocab.len();
        let mut table = Vec::with_capacity(n);
        for id in 0..n {
            table.push(self.decode_bytes(&[id as u32]));
        }
        table
    }

    /// Encode text to token IDs.
    /// Special tokens (e.g. <|im_start|>) are matched first, then remaining
    /// segments are encoded via BPE or SentencePiece.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut result = Vec::new();
        // Honor HF `add_bos_token` (Cohere2/LFM2): prepend bos_id once for
        // raw prompts. Suppress a duplicate when `text` already begins with
        // the BOS vocabulary literal (Jinja chat templates emit
        // `{{- bos_token -}}` up front).
        if self.add_bos {
            let bos_str = self
                .vocab
                .get(self.bos_id as usize)
                .map(|s| s.as_str())
                .unwrap_or("");
            if bos_str.is_empty() || !text.starts_with(bos_str) {
                result.push(self.bos_id);
            }
        }
        if self.special_tokens.is_empty() {
            result.extend(self.encode_raw(text));
            return result;
        }

        // The vision frame tokens are atomic: split the text on them before
        // any other added token is matched. A vocab can carry short added
        // tokens that end in `<` (Surya-ocr-2.5 has `.<`, `:<`, `><` for its
        // compact HTML); matched leftmost-first, as HF `tokenizers` does,
        // `HTML.<|vision_start|>` encodes as `.<` + `|vision_start|>` pieces
        // and the image slot renders 0 `<|image_pad|>` positions. Wherever no
        // added token overlaps a frame token this split falls on a boundary
        // the matching below would produce anyway, so the ids are unchanged.
        let mut remaining = text;
        while let Some((at, len, id)) = self.next_vision_frame_token(remaining) {
            self.encode_added_tokens_into(&remaining[..at], &mut result);
            result.push(id);
            remaining = &remaining[at + len..];
        }
        self.encode_added_tokens_into(remaining, &mut result);
        result
    }

    /// The vision frame literals [`Self::encode`] keeps atomic.
    const VISION_FRAME_TOKENS: [&'static str; 4] = [
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ];

    /// Earliest vision frame token in `text` that this vocab registers:
    /// `(byte offset, byte length, id)`.
    fn next_vision_frame_token(&self, text: &str) -> Option<(usize, usize, u32)> {
        if !text.contains("<|") {
            return None;
        }
        Self::VISION_FRAME_TOKENS
            .iter()
            .filter_map(|literal| {
                let at = text.find(literal)?;
                let id = self.special_token_id(literal)?;
                Some((at, literal.len(), id))
            })
            .min_by_key(|(at, _, _)| *at)
    }

    /// Split `text` at added-token boundaries (greedy longest match at each
    /// position) and encode the segments between them.
    fn encode_added_tokens_into(&self, text: &str, result: &mut Vec<u32>) {
        let mut remaining = text;
        while !remaining.is_empty() {
            // Try to match a special token at current position
            let mut matched = false;
            for (st, id) in &self.special_tokens {
                if remaining.starts_with(st.as_str()) {
                    result.push(*id);
                    remaining = &remaining[st.len()..];
                    matched = true;
                    break;
                }
            }
            if matched {
                continue;
            }
            // Find the next special token occurrence
            let mut next_special = remaining.len();
            for (st, _) in &self.special_tokens {
                if let Some(pos) = remaining.find(st.as_str()) {
                    if pos < next_special {
                        next_special = pos;
                    }
                }
            }
            // Encode the segment before the next special token
            let segment = &remaining[..next_special];
            if !segment.is_empty() {
                result.extend(self.encode_raw(segment));
            }
            remaining = &remaining[next_special..];
        }
    }

    /// Encode without special token handling.
    fn encode_raw(&self, text: &str) -> Vec<u32> {
        if self.sp_bpe {
            return self.encode_sp_bpe(text);
        }
        if !self.is_gpt2_bpe {
            return self.encode_sentencepiece(text);
        }
        if self.normalizer_nfc {
            // HF normalizes each non-special segment on its own; `encode`
            // hands this function exactly those segments. Borrowed (no
            // allocation) when the segment is already NFC.
            return self.encode_gpt2_bpe(&nfc_normalize(text));
        }
        self.encode_gpt2_bpe(text)
    }

    /// SentencePiece greedy encoding: spaces become ▁, longest-match lookup.
    /// A leading dummy `▁` is prepended only when the tokenizer config asks
    /// for it (`sp_dummy_prefix` — see the field doc; gemma4 says no,
    /// LLaMA says yes).
    ///
    /// Each suffix trial is a `&str` slice of `sp_text` keyed against
    /// `token_to_id` (HashMap's `Borrow<str>` impl matches `String` keys
    /// against `&str` lookups by hash). The previous impl built a
    /// `Vec<char>` and reallocated a `String` per trial — same iteration
    /// shape, but allocator-heavy on long prompts.
    ///
    /// Algorithmic shape (unchanged from the pre-rewrite code): for each
    /// position `pos` we scan `end` from `n_chars` down to `pos+1`,
    /// stopping at the first vocab match (greedy longest). The loop has
    /// no `max_token_len` cap — typical inputs `break` early once a
    /// match is found, but worst-case unmatchable suffixes are O(N²)
    /// HashMap lookups. Capping by a precomputed `max_token_chars`
    /// would fix this and is tracked as a follow-up; this PR is scoped
    /// to allocator pressure only.
    ///
    /// Note: the single-char fallback silently *drops* missing chars
    /// (cf. #203) — different failure mode from `encode_gpt2_bpe`'s
    /// `unwrap_or(0)`. Fix is a separate concern from this PR.
    fn encode_sentencepiece(&self, text: &str) -> Vec<u32> {
        let mut tokens = Vec::new();
        // Spaces become ▁; start of text gets ▁ ONLY if the model's
        // tokenizer config has the dummy prefix (sp_dummy_prefix).
        // Single-pass build: the prior `text.replace(...)` + `format!(...)`
        // allocated twice; iterating chars and pushing into a pre-sized
        // String allocates once. ▁ is 3 bytes UTF-8, so the worst case
        // (all-space input) needs `text.len() * 3 + 3` bytes; typical
        // inputs fit in the lower-bound hint and the String grows only
        // if needed.
        let mut sp_text = String::with_capacity(text.len() + 3);
        if self.sp_dummy_prefix {
            sp_text.push('\u{2581}');
        }
        for ch in text.chars() {
            sp_text.push(if ch == ' ' { '\u{2581}' } else { ch });
        }

        // Char-boundary byte offsets. `boundaries[i]` is the byte index of
        // char `i`; the trailing entry is `sp_text.len()` so `boundaries[end]`
        // is always a valid slice endpoint, including `end == n_chars`.
        let mut boundaries: Vec<usize> = Vec::with_capacity(sp_text.len() + 1);
        for (i, _) in sp_text.char_indices() {
            boundaries.push(i);
        }
        boundaries.push(sp_text.len());
        let n_chars = boundaries.len() - 1;

        let mut pos = 0usize;
        // Cap the greedy scan at the longest vocab token (in chars). The
        // uncapped (pos+1..=n_chars).rev() scan is O(text^2) hash work over
        // megabyte-long candidate slices on corpus-sized inputs (the wt2
        // KLD slice never finished tokenizing). No vocab entry longer than
        // max_tok_chars can ever match, so capping is byte-identical.
        let max_tok_chars = self
            .token_to_id
            .keys()
            .map(|t| t.chars().count())
            .max()
            .unwrap_or(1);
        while pos < n_chars {
            // Greedy longest match from vocabulary (high-`end` first).
            let mut best_len = 0;
            let mut best_id = 0u32;
            let scan_end = (pos + max_tok_chars).min(n_chars);
            for end in (pos + 1..=scan_end).rev() {
                let candidate = &sp_text[boundaries[pos]..boundaries[end]];
                if let Some(&id) = self.token_to_id.get(candidate) {
                    best_len = end - pos;
                    best_id = id;
                    break;
                }
            }

            if best_len == 0 {
                // Single-character fallback — look up the byte slice for
                // the one char at `pos`. Silently skips unknown chars.
                let ch_slice = &sp_text[boundaries[pos]..boundaries[pos + 1]];
                if let Some(&id) = self.token_to_id.get(ch_slice) {
                    tokens.push(id);
                }
                pos += 1;
            } else {
                tokens.push(best_id);
                pos += best_len;
            }
        }
        tokens
    }

    /// Whether [`Self::enable_sp_bpe_merges`] actually engaged: false when the
    /// vocabulary carries no merge rules, or the tokenizer is GPT-2 byte-level
    /// (that path already runs merges).
    pub fn sp_bpe_merges_enabled(&self) -> bool {
        self.sp_bpe
    }

    /// Switch this tokenizer to the exact merge-rank BPE path for
    /// ▁-style (SentencePiece-derived) HF BPE vocabularies — the Gemma
    /// family shape, where the serialized `tokenizer.json` is a BPE model
    /// over ▁-normalized text with character-identity base symbols and
    /// `<0xXX>` byte fallback.
    ///
    /// Why an explicit opt-in: the default SentencePiece path is greedy
    /// longest-match, which is what every existing arch's token streams and
    /// pinned tests were built on — flipping it globally would silently
    /// re-tokenize them. But greedy ≠ BPE on these vocabularies, so an arch
    /// that needs HF-exact ids enables this instead. No-op when there are no
    /// merge rules or the tokenizer is GPT-2 byte-level (that path already
    /// runs merges).
    ///
    /// Measured divergence on `google/embeddinggemma-2`'s tokenizer against
    /// HF `tokenizers`, over 29 prompts (the 9
    /// `scripts/check_embeddinggemma2_parity.py` fixtures plus 20 others
    /// sampled from `benchmarks/prompts`):
    ///
    /// - greedy, no dummy prefix — what this tokenizer.json resolves to (its
    ///   normalizer is a bare `Replace`; see `sp_dummy_prefix_from_hf_json`):
    ///   diverges on **8/29**, and agrees on all 9 parity fixtures. The
    ///   mechanism is greedy's longest-literal match taking a longer
    ///   vocabulary piece than the merge ranks would form — e.g. `▁digit`
    ///   where HF binds `▁dig`, or `]`` where HF emits `]`, because a
    ///   lower-rank merge fires before the longer literal can be taken. It is
    ///   not confined to whitespace: code, HTML and technical text diverge.
    /// - greedy *with* a prepended `▁`: diverges on **29/29**. A divergence
    ///   count is only meaningful next to the dummy-prefix setting it was
    ///   measured under — a "24/24 sampled prompts" figure belongs to this
    ///   arm, not to the shipped default.
    ///
    /// The exact path is unconditionally HF-correct, so arch 18 never depends
    /// on which arm the greedy path would have produced.
    pub fn enable_sp_bpe_merges(&mut self) {
        if !self.is_gpt2_bpe && !self.merges.is_empty() {
            self.sp_bpe = true;
        }
    }

    /// ▁-style BPE over the whole normalized string (see
    /// [`Self::enable_sp_bpe_merges`]): apply the same normalization
    /// `encode_sentencepiece` does — prepend `▁` iff the config's normalizer
    /// declares it (`sp_dummy_prefix`; false for embeddinggemma2's bare
    /// `Replace`), then replace `' '`→`▁` — seed one symbol per character
    /// (byte-fallback tokens for characters the vocabulary lacks), then the
    /// shared rank-ordered merge. Only the merge algorithm differs from the
    /// greedy path; the normalization is shared, so the two are coherent by
    /// construction. The HF pre-tokenizer (`Split(' ', MergedWithPrevious)`)
    /// cannot fire after the replacement — no literal `' '` survives — so HF
    /// itself already runs BPE on the whole normalized string, exactly what
    /// this path does. The only merges whose right operand starts with `▁`
    /// (the ones that could glue a following word in) are whitespace runs
    /// (`▁ⁿ + ▁ᵐ`) and a lone `> + ▁</`; both paths apply them identically.
    fn encode_sp_bpe(&self, text: &str) -> Vec<u32> {
        let mut normalized = String::with_capacity(text.len() + 3);
        if self.sp_dummy_prefix {
            normalized.push('\u{2581}');
        }
        for ch in text.chars() {
            normalized.push(if ch == ' ' { '\u{2581}' } else { ch });
        }

        // Seed symbols. A byte-fallback piece is looked up per UTF-8 byte of
        // an out-of-vocabulary character (Gemma's `<0xE6>`-style tokens,
        // uppercase hex per the SentencePiece convention). A vocabulary with
        // neither the piece nor its bytes falls back to `<unk>` — and a
        // vocabulary without even that drops the character (the same
        // contract as `encode_sentencepiece`'s single-char fallback).
        let mut syms: Vec<u32> = Vec::with_capacity(normalized.chars().count());
        let mut byte_piece = String::with_capacity(8);
        for ch in normalized.chars() {
            let mut buf = [0u8; 4];
            let piece = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.token_to_id.get(piece) {
                syms.push(id);
                continue;
            }
            let mut resolved = 0usize;
            for &b in piece.as_bytes() {
                byte_piece.clear();
                let _ = core::fmt::Write::write_fmt(&mut byte_piece, format_args!("<0x{b:02X}>"));
                if let Some(&id) = self.token_to_id.get(byte_piece.as_str()) {
                    syms.push(id);
                    resolved += 1;
                }
            }
            if resolved < piece.len() {
                if let Some(&id) = self.token_to_id.get("<unk>") {
                    // Replace this character's partial byte tokens with one
                    // unknown token (fuse_unk=false keeps independent bytes,
                    // but a half-resolvable character must not silently lose
                    // its unresolved bytes).
                    syms.truncate(syms.len() - resolved);
                    syms.push(id);
                } else if resolved == 0 {
                    // No byte tokens, no <unk>: drop the character.
                    continue;
                } else {
                    syms.truncate(syms.len() - resolved);
                }
            }
        }

        let mut out = Vec::with_capacity(syms.len());
        self.bpe_merge_symbols(syms, &mut out);
        out
    }

    /// GPT-2 BPE encoding (for Qwen3, etc.)
    ///
    /// Implementation: O(N log N) priority-queue BPE. The earlier naive
    /// `loop { full-scan + Vec::remove }` was O(N²) with heavy String
    /// allocation per pair lookup — on 32K-token prompts it spent
    /// 5-10 minutes purely in tokenizer hot path (perf showed >90% of
    /// daemon CPU in encode_raw / Hasher / String::clone / malloc).
    ///
    /// Algorithm:
    /// 1. Symbols held as a doubly-linked list of indices (`prev[i]`,
    ///    `next[i]`). `syms[i]` holds the live string at slot `i`; merged
    ///    slots are tombstoned via `dead[i] = true`.
    /// 2. `gen[i]` increments every time slot `i` absorbs its right
    ///    neighbor — this lets us discard stale heap entries in O(1).
    /// 3. Min-heap keyed on `(rank, left_idx, gen_at_push)`. Every active
    ///    pair `(l, next[l])` is pushed at most once per generation.
    /// 4. Pop best pair; verify `!dead[l]` and `gen[l] == gen_at_push`;
    ///    splice out the right neighbor; push the two newly-formed pairs
    ///    `(prev[l], l)` and `(l, next[l])`.
    ///
    /// Byte-identicality with the naive scan — load-bearing invariant:
    /// the heap key is `(rank, l, gen_at_push)`, ordered lexicographically.
    /// On equal `rank`, the smaller `l` (leftmost surviving symbol) wins
    /// the pop. This matches the naive scan's `if rank < best_rank`
    /// strict-`<` tiebreak (first-occurrence-wins from the left), which
    /// is the BPE encoding contract HuggingFace `tokenizers` and OpenAI
    /// `tiktoken` follow. Future refactors that change the heap key
    /// ordering MUST preserve this leftmost-on-tie property or the
    /// encoded token IDs will silently diverge from every reference
    /// implementation.
    fn encode_gpt2_bpe(&self, text: &str) -> Vec<u32> {
        // Pre-tokenize via GPT-2 / cl100k regex, then BPE each chunk
        // independently. Reference behaviour for byte-level BPE; without
        // this step the merge PQ degenerates to a single O(N log N)
        // problem over the whole prompt (~150K cross-word merges with
        // stale-entry churn on a 14K-byte prompt). Per-chunk problems
        // are typically ≤10 bytes with <8 merges each, so total work
        // becomes O(N) with tiny constants — matches HF tokenizers /
        // tiktoken / GPT-2 reference encoders byte-for-byte.
        //
        // Capacity hint: typical BPE compression on prose is ~3.5× bytes
        // → tokens, so `len/4` is a sane lower bound that avoids early
        // reallocs without wasting memory on short inputs.
        let mut result: Vec<u32> = Vec::with_capacity(text.len() / 4 + 1);
        for piece in self.pretokenizer().pieces(text) {
            self.encode_gpt2_chunk(piece.as_bytes(), &mut result);
        }
        result
    }

    /// BPE-encode a single pre-tokenized chunk (byte slice from
    /// `pretokenizer().pieces`) and append the resulting token ids
    /// to `out`. Splitting this out of `encode_gpt2_bpe` lets the regex
    /// driver feed many small chunks through the same PQ machinery
    /// without re-allocating the heap/linked-list state across the full
    /// prompt — each chunk is typically ≤10 bytes so the per-chunk state
    /// is tiny.
    fn encode_gpt2_chunk(&self, chunk_bytes: &[u8], out: &mut Vec<u32>) {
        if chunk_bytes.is_empty() {
            return;
        }
        if let Some(max_bytes) = self.ignore_merges_max_chunk_bytes {
            if chunk_bytes.len() <= max_bytes {
                // GPT-2's byte-to-char map uses at most two UTF-8 bytes per
                // source byte. Most pre-tokens fit on the stack; very long
                // vocabulary tokens take the cold, exact dynamic fallback.
                let mut key = [0u8; 512];
                let id = if chunk_bytes.len() <= key.len() / 2 {
                    let mut used = 0;
                    for &b in chunk_bytes {
                        let mut utf8 = [0u8; 4];
                        let encoded = byte_to_gpt2_char(b).encode_utf8(&mut utf8);
                        key[used..used + encoded.len()].copy_from_slice(encoded.as_bytes());
                        used += encoded.len();
                    }
                    self.token_to_id
                        .get(std::str::from_utf8(&key[..used]).unwrap())
                } else {
                    let mut owned = String::with_capacity(chunk_bytes.len().saturating_mul(2));
                    for &b in chunk_bytes {
                        owned.push(byte_to_gpt2_char(b));
                    }
                    self.token_to_id.get(owned.as_str())
                };
                if let Some(&id) = id {
                    out.push(id);
                    return;
                }
            }
        }

        // 1. Convert chunk bytes to GPT-2 byte-encoded symbol IDs.
        // Construction guarantees `byte_to_id` covers every byte 0..=255
        // for GPT-2 BPE tokenizers (else `from_*` returned
        // `MissingByteSymbol`) apart from `BYTE_ABSENT` bytes, which HF drops.
        let byte_to_id = self
            .byte_to_id
            .as_ref()
            .expect("encode_gpt2_chunk called on non-GPT2 tokenizer");
        let mut syms: Vec<u32> = chunk_bytes
            .iter()
            .map(|&b| byte_to_id[b as usize])
            .filter(|&id| id != BYTE_ABSENT)
            .collect();
        let n = syms.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out.push(syms[0]);
            return;
        }

        // 2. Pre-built merge rank map keyed on (left_id, right_id). u32
        // pairs are `Copy` so heap-pair lookups never clone. Cached on the
        // Tokenizer so we don't pay the O(M) build cost per encode call
        // (was ~50ms per encode for Qwen3+ with ~150K merges; the daemon
        // makes 9+ encode calls per request for chat-template scaffolding,
        // so the per-call rebuild added ~450ms to TTFT for short prompts).
        self.bpe_merge_symbols(syms, out);
    }

    /// The shared rank-ordered BPE merge (steps 3–7 of the PQ algorithm —
    /// see `encode_gpt2_bpe`'s docs for the byte-identicality contract).
    /// `syms` are the initial symbol ids; the merged sequence is appended to
    /// `out` in order. Shared by the GPT-2 byte-level path (initial symbols
    /// from `byte_to_id`) and the SP-BPE path (character-identity symbols —
    /// see [`Self::enable_sp_bpe_merges`]).
    fn bpe_merge_symbols(&self, mut syms: Vec<u32>, out: &mut Vec<u32>) {
        let n = syms.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out.push(syms[0]);
            return;
        }
        let merge_pair_rank = &self.merge_pair_rank;
        let merges = &self.merges;
        // 3. Doubly-linked-list state. `prev/next` are i32 with -1 sentinel.
        let mut prev: Vec<i32> = (0..n as i32).map(|i| i - 1).collect();
        let mut next: Vec<i32> = (0..n as i32)
            .map(|i| if i + 1 < n as i32 { i + 1 } else { -1 })
            .collect();
        let mut dead: Vec<bool> = vec![false; n];
        let mut gen: Vec<u32> = vec![0; n];

        // 4. Min-heap of (rank, left_idx, gen_at_push). Reverse for min-heap.
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::with_capacity(n);
        let push_pair = |heap: &mut BinaryHeap<Reverse<(u32, usize, u32)>>,
                         syms: &[u32],
                         gen: &[u32],
                         l: usize,
                         r: usize| {
            // O(1) HashMap lookup on a Copy `(u32, u32)` key — no clones.
            if let Some(&rank) = merge_pair_rank.get(&(syms[l], syms[r])) {
                heap.push(Reverse((rank, l, gen[l])));
            }
        };

        // 5. Seed heap with initial adjacent pairs.
        for i in 0..n - 1 {
            push_pair(&mut heap, &syms, &gen, i, i + 1);
        }

        // 6. Main merge loop. Each pop is O(log N); validation is O(1);
        // splice is O(1); two pushes are O(log N). Total O(N log N).
        while let Some(Reverse((rank, l, gen_at_push))) = heap.pop() {
            // Validate: slot still alive, generation matches, right neighbor
            // exists. Stale heap entries are dropped here cheaply.
            if dead[l] || gen[l] != gen_at_push {
                continue;
            }
            let r = next[l];
            if r < 0 {
                continue;
            }
            let r = r as usize;

            // The gen-tag invariant guarantees the popped rank still describes
            // the live `(syms[l], syms[r])` pair: any merge that could change
            // either side bumps `gen[l]` (or kills `r`) and would have failed
            // the check above. Verified in debug builds; release trusts it.
            debug_assert_eq!(
                merge_pair_rank.get(&(syms[l], syms[r])).copied(),
                Some(rank),
                "BPE pq invariant: popped rank must match live pair rank",
            );

            // Apply the merge: l absorbs r. The merged token id is a direct
            // index into `merges` (rank-ordered) — no string concat, no
            // HashMap lookup, infallible by construction (#203).
            syms[l] = merges[rank as usize];
            dead[r] = true;
            // Plain `+= 1`: bumps are bounded by N − 1 per slot, N < 2³², so
            // overflow is unreachable. `wrapping_add` would silently un-stale
            // heap entries on overflow — wrong semantics. Debug panics, release
            // aborts: both communicate that wraparound is a bug, not a feature.
            gen[l] += 1;

            // Splice r out of the linked list.
            let nr = next[r];
            next[l] = nr;
            if nr >= 0 {
                prev[nr as usize] = l as i32;
            }

            // Push the two newly-adjacent pairs.
            let pl = prev[l];
            if pl >= 0 {
                // `l`'s left neighbor's right pair is now (pl, l) with new
                // syms[l]; bump pl's gen so its old heap entries die. (Not
                // strictly required since we revalidate on pop, but tightens
                // the invariant.)
                gen[pl as usize] += 1;
                push_pair(&mut heap, &syms, &gen, pl as usize, l);
            }
            if next[l] >= 0 {
                push_pair(&mut heap, &syms, &gen, l, next[l] as usize);
            }
        }

        // 7. Walk the linked list, appending live symbol ids to `out`.
        // Every slot holds a token id that was validated at construction
        // time: `byte_to_id` rejected any byte whose char wasn't in vocab,
        // `resolve_merges` rejected any merge whose result wasn't in
        // vocab, and the merge loop only writes `merges[rank]` (which is
        // itself a validated id). The encoder therefore CANNOT emit id 0
        // for an OOV symbol — the previous `unwrap_or(0)` fallback (#203)
        // is structurally unreachable now and removed. The explicit head
        // scan (`prev == -1 && !dead`) survives any future invariant
        // breakage that a `debug_assert!` would silently miss in release.
        let head = (0..n).find(|&i| prev[i] == -1 && !dead[i]);
        let mut p: i32 = head.map(|i| i as i32).unwrap_or(-1);
        while p >= 0 {
            let pi = p as usize;
            out.push(syms[pi]);
            p = next[pi];
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// The largest token id this tokenizer can emit (max id over the vocab
    /// map and the added tokens), or `None` for an empty vocabulary.
    ///
    /// This is the bound a caller embedding rows must check — NOT
    /// [`Self::vocab_size`], whose vector is pre-padded past the last real
    /// id (from_hf_json reserves +100 slots for added tokens), so it
    /// over-reports for every HF-JSON tokenizer.
    pub fn max_token_id(&self) -> Option<u32> {
        self.token_to_id.values().copied().max()
    }

    /// Read-only view of the full vocabulary by token id. Index `i` is the
    /// canonical byte string for token id `i`. Used for cross-tokenizer
    /// equivalence checks.
    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }

    /// Read-only view of `(string, id)` for every special token (chat / EOT
    /// / image markers, etc.). Sorted longest-first by `Tokenizer::from_*`
    /// constructors. Used for cross-tokenizer equivalence checks.
    pub fn special_tokens(&self) -> &[(String, u32)] {
        &self.special_tokens
    }

    /// SHA-256 of the decoded vocabulary table in id order (spec §4.1 C1).
    /// Computed once at load for cache-domain identity; never per request.
    pub fn vocab_digest(&self) -> Vec<u8> {
        use sha2::{Digest as Sha256Digest, Sha256};
        let mut h = Sha256::new();
        h.update((self.vocab.len() as u64).to_le_bytes());
        for tok in &self.vocab {
            h.update((tok.len() as u64).to_le_bytes());
            h.update(tok.as_bytes());
        }
        h.finalize().to_vec()
    }

    /// SHA-256 of tokenizer configuration that affects encoding or where
    /// generation stops: merge ranks, special tokens, BOS/EOS/EOT, the
    /// `generation_config` eos ids and the GPT-2 / SentencePiece flags
    /// (spec §4.1 C1). Independent of [`Self::vocab_digest`].
    pub fn config_digest(&self) -> Vec<u8> {
        use sha2::{Digest as Sha256Digest, Sha256};
        let mut h = Sha256::new();
        h.update((self.merges.len() as u64).to_le_bytes());
        for m in &self.merges {
            h.update(m.to_le_bytes());
        }
        h.update((self.special_tokens.len() as u64).to_le_bytes());
        for (s, id) in &self.special_tokens {
            h.update((s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
            h.update(id.to_le_bytes());
        }
        h.update(self.bos_id.to_le_bytes());
        h.update(self.eos_id.to_le_bytes());
        h.update(self.eot_id.unwrap_or(u32::MAX).to_le_bytes());
        for id in &self.gen_eos_ids {
            h.update(id.to_le_bytes());
        }
        h.update([
            u8::from(self.add_bos),
            u8::from(self.is_gpt2_bpe),
            u8::from(self.sp_dummy_prefix),
        ]);
        if self.is_gpt2_bpe {
            // Pre-tokenizer identity: the effective split regexes (HF
            // `Split` patterns or the canonical fallback) AND the exact
            // `\s+(?!\S)` emulation scheme. Either changes chunk boundaries
            // and therefore token ids for the same text.
            h.update(b"gpt2-pretok-v2");
            let pretok = self.pretokenizer();
            h.update((pretok.splitters.len() as u64).to_le_bytes());
            for s in &pretok.splitters {
                h.update((s.source.len() as u64).to_le_bytes());
                h.update(s.source.as_bytes());
                // Only the non-default mode is hashed, so Isolated digests
                // are unchanged.
                if s.drop_gaps {
                    h.update(b"\x00drop-gaps");
                }
            }
            // Existing models retain their cache identity; only the HF
            // ignore-merges variant gets a distinct identity.
            if self.ignore_merges_max_chunk_bytes.is_some() {
                h.update(b"hf-bpe-ignore-merges:v1");
            }
            h.update([u8::from(self.normalizer_nfc)]);
            if self.normalizer_nfc {
                // NFC results depend on the normalization tables: HF uses
                // `unicode-normalization-alignments` 0.1.12 (Unicode 9.0.0).
                // Hashed only when NFC is active so non-NFC identities are
                // unchanged; any table/crate change must bump this label.
                h.update(b"nfc:unicode-normalization-alignments-0.1.12");
                let (major, minor, patch) = unicode_normalization_alignments::UNICODE_VERSION;
                for v in [major, minor, patch] {
                    h.update(v.to_le_bytes());
                }
            }
        }
        h.finalize().to_vec()
    }

    /// Stable 64-bit signature derived from the full vocab + every special
    /// token + bos/eos/eot ids. Two tokenizers with equal signatures are
    /// guaranteed to produce identical encodings for any input drawn from
    /// the shared vocab. Uses fxhash-style mixing — collision resistance
    /// is enough for the equivalence-check use case.
    ///
    /// Cost: O(N) over the vocab, called once per drafter load.
    pub fn signature(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x100000001b3);
        };
        // Vocab in id order (canonical).
        for tok in &self.vocab {
            mix(tok.as_bytes());
        }
        // Specials in their stored order (longest-first; deterministic per
        // constructor).
        for (s, id) in &self.special_tokens {
            mix(s.as_bytes());
            mix(&id.to_le_bytes());
        }
        // Sentinel ids.
        mix(&self.bos_id.to_le_bytes());
        mix(&self.eos_id.to_le_bytes());
        mix(&self.eot_id.unwrap_or(u32::MAX).to_le_bytes());
        h
    }
}

/// GPT-2 byte-to-char mapping (matches OpenAI's bytes_to_unicode() exactly).
/// Printable bytes map to themselves as Unicode chars. Non-printable bytes get
/// sequential codepoints starting from U+0100, in order of byte value.
fn byte_to_gpt2_char(b: u8) -> char {
    let b32 = b as u32;
    match b32 {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => char::from_u32(b32).unwrap_or('?'),
        _ => {
            let offset = GPT2_BYTE_TO_OFFSET[b as usize];
            char::from_u32(256 + offset as u32).unwrap_or('?')
        }
    }
}

/// Reverse of byte_to_gpt2_char.
fn gpt2_char_to_byte(c: char) -> Option<u8> {
    let c = c as u32;
    if (0x21..=0x7E).contains(&c) || (0xA1..=0xAC).contains(&c) || (0xAE..=0xFF).contains(&c) {
        Some(c as u8)
    } else if c >= 256 && c < 256 + 68 {
        GPT2_OFFSET_TO_BYTE.get((c - 256) as usize).copied()
    } else {
        None
    }
}

/// Lookup table: for each non-printable byte, its sequential offset from U+0100.
static GPT2_BYTE_TO_OFFSET: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut n = 0u8;
    let mut b = 0u16;
    while b < 256 {
        let is_printable =
            (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if !is_printable {
            table[b as usize] = n;
            n += 1;
        }
        b += 1;
    }
    table
};

/// Reverse lookup: for each sequential offset, the original byte value.
static GPT2_OFFSET_TO_BYTE: [u8; 68] = {
    let mut table = [0u8; 68];
    let mut n = 0usize;
    let mut b = 0u16;
    while b < 256 {
        let is_printable =
            (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if !is_printable {
            table[n] = b as u8;
            n += 1;
        }
        b += 1;
    }
    table
};

/// Decode SentencePiece hex escapes like `<0x0A>` to actual bytes.
///
/// Byte-fallback tokens like `<0xE4>` are emitted as the RAW byte 0xE4, NOT as
/// the Unicode codepoint U+00E4 (which would re-UTF8-encode to two bytes and
/// mangle CJK / any non-ASCII byte-fallback sequence). Ordinary chars are
/// encoded as UTF-8. Returns bytes so a multi-byte char split across several
/// `<0xHH>` tokens (e.g. 中 = E4 B8 AD) reassembles via a single
/// `from_utf8`/`from_utf8_lossy` at the call site.
// hunt3 H-C: prior `decode_hex_escapes` did `result.push(byte as char)` which
// corrupted byte-fallback tokens (0xHH → U+00HH → 2-byte UTF-8); this variant
// pushes the parsed value as a raw byte instead.
fn decode_hex_escapes_bytes(s: &str) -> Vec<u8> {
    let mut result: Vec<u8> = Vec::with_capacity(s.len());
    let mut buf = [0u8; 4];
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '<' {
            // Try to match <0xHH> pattern
            let mut hex = String::new();
            let mut matched = false;
            let mut temp: Vec<char> = Vec::new();
            temp.push(c);
            if chars.peek() == Some(&'0') {
                temp.push(chars.next().unwrap());
                if chars.peek() == Some(&'x') || chars.peek() == Some(&'X') {
                    temp.push(chars.next().unwrap());
                    // Read hex digits
                    while let Some(&ch) = chars.peek() {
                        if ch.is_ascii_hexdigit() {
                            hex.push(chars.next().unwrap());
                            temp.push(*hex.as_bytes().last().unwrap() as char);
                        } else {
                            break;
                        }
                    }
                    if chars.peek() == Some(&'>') && !hex.is_empty() {
                        chars.next(); // consume '>'
                        if let Ok(byte) = u8::from_str_radix(&hex, 16) {
                            // hunt3 H-C: raw byte, NOT `byte as char`
                            result.push(byte);
                            matched = true;
                        }
                    }
                }
            }
            if !matched {
                for ch in temp {
                    result.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        } else {
            result.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
    }
    result
}

/// Heat-class buckets keyed off BPE merge rank. Lower rank = earlier merge =
/// more common building block during BPE training. Empirical proxy for
/// training-data frequency.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HeatClass {
    /// Base byte / no merge (rank 0). The most universal building blocks.
    Base,
    /// Merge rank < 1000. Top-1k merges — extremely common multi-byte tokens.
    Hot,
    /// Merge rank 1000-9999. Common but not top-tier.
    Warm,
    /// Merge rank 10000-99999. Uncommon — likely a τ depressor when adjacent
    /// to model-defining tokens.
    Cold,
    /// Merge rank ≥ 100000. Exotic / out-of-distribution.
    Frozen,
    /// Token id has no merge entry (special tokens, isolated vocab).
    Unknown,
}

impl HeatClass {
    pub fn from_rank(rank: Option<usize>) -> Self {
        match rank {
            None => Self::Unknown,
            Some(0) => Self::Base,
            Some(r) if r < 1000 => Self::Hot,
            Some(r) if r < 10000 => Self::Warm,
            Some(r) if r < 100000 => Self::Cold,
            Some(_) => Self::Frozen,
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::Base => "BASE   ",
            Self::Hot => "HOT    ",
            Self::Warm => "WARM   ",
            Self::Cold => "COLD   ",
            Self::Frozen => "FROZEN ",
            Self::Unknown => "SPECIAL",
        }
    }
}

impl Tokenizer {
    /// Build a token-id → merge-rank table by scanning the BPE merges list.
    /// O(n_merges) one-time. Used only by diagnostics; not on the hot path.
    pub fn build_merge_rank_table(&self) -> HashMap<u32, usize> {
        // `merges: Vec<u32>` is rank-ordered result ids, so the merged-id
        // is just `*m` — no string concatenation, no `token_to_id` lookup,
        // infallible by construction.
        let mut out = HashMap::with_capacity(self.merges.len());
        for (i, &result_id) in self.merges.iter().enumerate() {
            out.entry(result_id).or_insert(i);
        }
        out
    }

    /// Look up a single token's merge rank. For repeated lookups, cache
    /// `build_merge_rank_table` once instead — this method is O(merges).
    pub fn merge_rank(&self, id: u32) -> Option<usize> {
        let s = self.vocab.get(id as usize)?;
        if s.len() <= 1 {
            return Some(0); // base byte
        }
        // Linear scan of the rank-ordered `merges` Vec for the result id.
        self.merges.iter().position(|&m| m == id)
    }

    fn rank_of(&self, id: u32, table: &HashMap<u32, usize>) -> Option<usize> {
        table.get(&id).copied().or_else(|| {
            let s = self.vocab.get(id as usize)?;
            if s.len() <= 1 {
                Some(0)
            } else {
                None
            }
        })
    }

    /// Dump a per-position heat map for `text`, plus a summary line.
    /// Identifies cold-zone tokens that depress draft/target acceptance in DFlash.
    /// Env knobs:
    /// - `HIPFIRE_PROMPT_HEAT_LIMIT=N` — max rows (default 64)
    /// - `HIPFIRE_PROMPT_HEAT_JSON=1` — emit JSON to stdout instead of pretty stderr
    pub fn dump_prompt_heat(&self, text: &str) {
        let ids = self.encode(text);
        let table = self.build_merge_rank_table();
        let total = ids.len().max(1);
        let mut counts = [0usize; 6];
        for &id in &ids {
            counts[HeatClass::from_rank(self.rank_of(id, &table)) as usize] += 1;
        }
        if crate::config::get().prompt_heat_json {
            let mut s = String::with_capacity(2048);
            s.push_str("{\"bytes\":");
            s.push_str(&text.len().to_string());
            s.push_str(",\"tokens\":");
            s.push_str(&ids.len().to_string());
            s.push_str(",\"summary\":{");
            s.push_str(&format!(
                "\"base\":{},\"hot\":{},\"warm\":{},\"cold\":{},\"frozen\":{},\"special\":{}",
                counts[0], counts[1], counts[2], counts[3], counts[4], counts[5]
            ));
            s.push_str("},\"positions\":[");
            for (pos, &id) in ids.iter().enumerate() {
                if pos > 0 {
                    s.push(',');
                }
                let rank = self.rank_of(id, &table);
                let decoded = self
                    .decode(&[id])
                    .replace('\\', "\\\\")
                    .replace('"', "\\\"")
                    .replace('\n', "\\n")
                    .replace('\t', "\\t")
                    .replace('\r', "\\r");
                s.push_str(&format!(
                    "{{\"pos\":{pos},\"id\":{id},\"rank\":{},\"text\":\"{decoded}\"}}",
                    rank.map(|r| r.to_string())
                        .unwrap_or_else(|| "null".to_string())
                ));
            }
            s.push_str("]}");
            println!("{s}");
            return;
        }
        let limit: usize = crate::config::get().prompt_heat_limit;
        eprintln!(
            "[token-heat] prompt={} bytes  tokens={}",
            text.len(),
            ids.len()
        );
        eprintln!(
            "[token-heat] {:>4}  {:>6}  {:>7}  {:7}  {}",
            "pos", "id", "rank", "class", "decoded"
        );
        for (pos, &id) in ids.iter().take(limit).enumerate() {
            let rank = self.rank_of(id, &table);
            let class = HeatClass::from_rank(rank);
            let display = self.decode(&[id]).replace('\n', "\\n").replace('\t', "\\t");
            let rank_str = rank
                .map(|r| r.to_string())
                .unwrap_or_else(|| "-".to_string());
            eprintln!(
                "[token-heat] {pos:>4}  {id:>6}  {rank_str:>7}  {}  {display:?}",
                class.label()
            );
        }
        if ids.len() > limit {
            eprintln!(
                "[token-heat] ... ({} more tokens omitted)",
                ids.len() - limit
            );
        }
        eprintln!("[token-heat] summary: BASE={} ({:.0}%)  HOT={} ({:.0}%)  WARM={} ({:.0}%)  COLD={} ({:.0}%)  FROZEN={} ({:.0}%)  SPECIAL={} ({:.0}%)",
            counts[0], 100.0*counts[0] as f32/total as f32,
            counts[1], 100.0*counts[1] as f32/total as f32,
            counts[2], 100.0*counts[2] as f32/total as f32,
            counts[3], 100.0*counts[3] as f32/total as f32,
            counts[4], 100.0*counts[4] as f32/total as f32,
            counts[5], 100.0*counts[5] as f32/total as f32);
        let cold_frac = (counts[3] + counts[4]) as f32 / total as f32;
        if cold_frac > 0.05 {
            eprintln!(
                "[token-heat] WARNING: {:.1}% cold tokens — likely τ depressor",
                100.0 * cold_frac
            );
        }
    }
}

/// Collapse runs of 3+ '\n' chars to exactly two.
///
/// Cold zone in BPE merges: `\n\n\n` → token 1358 (RARE) on Qwen3.5/3.6 vocab,
/// while `\n\n` → token 271 (HOT). Rare tokens drop draft/target acceptance
/// (DFlash τ) by ~17% in the worst case observed (PEP-8 PEP-8 strict on 27B-3.5
/// LRU max=120: 161 tok/s τ=8.07 vs single-blank 184 tok/s τ=9.42).
///
/// Single newlines and double newlines pass through unchanged.
pub fn collapse_newline_runs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut nl_run: usize = 0;
    for ch in s.chars() {
        if ch == '\n' {
            nl_run += 1;
            if nl_run <= 2 {
                out.push('\n');
            }
        } else {
            nl_run = 0;
            out.push(ch);
        }
    }
    out
}

/// Replace `\r\n` and bare `\r` with `\n`.
///
/// Cold zone in BPE merges: Qwen3.x training corpora are LF-normalized.
/// `\r` (byte 0x0D) is a non-printable byte that maps to GPT-2 escape
/// `Č` (U+010C); merges containing it have very high rank. Windows-pasted
/// or git-line-ending-mishandled prompts therefore tokenize through cold
/// `\r`/`\r\n` paths instead of the hot `\n` (id 198) / `\n\n` (id 271).
///
/// Order matters: `\r\n` is collapsed first to a single `\n`. A bare `\r`
/// (rare, Mac-classic line endings) is then mapped to `\n` so it doesn't
/// silently survive as a cold byte. `\n\r` (extremely rare, looks like a
/// blank line under reverse-CR convention) becomes `\n\n`.
pub fn normalize_line_endings(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            out.push('\n');
            // Skip an immediately-following \n to avoid CRLF → \n\n.
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Replace U+00A0 NO-BREAK SPACE with regular ASCII space.
///
/// Cold zone in BPE merges: NBSP is rare in code/instruction corpora but
/// shows up via copy-paste from word processors, PDFs, and some Markdown
/// renderers. UTF-8 encodes NBSP as two bytes (0xC2 0xA0) which BPE
/// tokenizes as a high-rank merge (often `Â ` artifacts) rather than the
/// hot ` ` (id 220). Visually identical, semantically equivalent.
pub fn replace_nbsp_with_space(s: &str) -> String {
    s.replace('\u{00A0}', " ")
}

/// Strip trailing whitespace runs (` ` and `\t`) that immediately precede a `\n`.
///
/// Style-only: does not strip trailing whitespace at end-of-string, since
/// completion-mode prompts (e.g. `"def foo():\n    return "`) intentionally
/// end with whitespace and the model is meant to continue from there.
///
/// Cold zone in BPE merges: trailing space/tab before `\n` produces tokens
/// like ` \n` (often cold) or `\t\n` (very cold) instead of clean `\n`.
/// Codebases run through formatters strip these — but copy-pasted snippets
/// or hand-edited prompts often retain them.
pub fn strip_trailing_line_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    // Buffer each pending whitespace character verbatim. A naive `count`
    // approach corrupts tab indentation: `"a\tb"` would flush as `"a b"`,
    // silently downgrading non-trailing tabs to spaces and breaking
    // tab-significant content (Makefiles, TSV, mixed-indent Python).
    let mut pending: Vec<char> = Vec::new();
    for ch in s.chars() {
        match ch {
            ' ' | '\t' => pending.push(ch),
            '\n' => {
                // Drop pending whitespace before the newline.
                pending.clear();
                out.push('\n');
            }
            _ => {
                // Flush pending whitespace verbatim — it's mid-line, keep it
                // exactly as it appeared (tabs stay tabs, spaces stay spaces).
                for &p in &pending {
                    out.push(p);
                }
                pending.clear();
                out.push(ch);
            }
        }
    }
    // End-of-string trailing whitespace: PRESERVE for completion-style prompts.
    for &p in &pending {
        out.push(p);
    }
    out
}

/// Prompt normalization for higher DFlash τ.
///
/// **Default ON since 2026-04-26.** Phase 1 (commit 8a4a211) shipped only
/// `\n{3,}` → `\n\n`, which lifted 27B-3.5 LRU DFlash from 159 → 196 tok/s
/// (+24%) on PEP-8-strict prompts. Phase 3 (issue #40) extends the rule
/// table with more rare-token rewrites. Set `HIPFIRE_NORMALIZE_PROMPT=0`
/// to opt out (rare cases where the raw whitespace/encoding is semantically
/// load-bearing).
///
/// Pipeline (in order):
///   1. `normalize_line_endings` — `\r\n` / `\r` → `\n`
///   2. `replace_nbsp_with_space` — U+00A0 → ` `
///   3. `strip_trailing_line_ws` — drop ` `/`\t` runs before `\n`
///   4. `collapse_newline_runs` — `\n{3,}` → `\n\n`
///
/// Order matters: line-ending normalization first so trailing `\r` doesn't
/// survive as bytes that downstream rules don't recognize. Newline collapse
/// runs last so trailing-ws-stripping can expose adjacent newlines that
/// then collapse (e.g. `"a   \n\n   \n   b"` → `"a\nb"`).
///
/// Returns `Cow::Borrowed` when input is already clean or when explicitly
/// disabled; `Cow::Owned` only on actual rewrite. Each step in the pipeline
/// is itself a no-op fast-path when its trigger pattern is absent.
pub fn maybe_normalize_prompt(s: &str) -> std::borrow::Cow<'_, str> {
    // Default ON. Explicit "0" / "false" / "off" / "no" opts out (parsed once in
    // RuntimeConfig::from_process_config). Delegates to the flag-parameterized core so the
    // pipeline is unit-testable without the memoized `config::get()` singleton.
    normalize_prompt_with(s, crate::config::get().normalize_prompt)
}

/// Core prompt-normalization pipeline, parameterized on the enable flag.
/// `maybe_normalize_prompt` is the production entry point; tests call this
/// directly with an explicit flag. The global `config::get()` is an immutable
/// process snapshot, so per-call mutation is intentionally unsupported.
pub fn normalize_prompt_with(s: &str, enabled: bool) -> std::borrow::Cow<'_, str> {
    use std::borrow::Cow;
    if !enabled {
        return Cow::Borrowed(s);
    }

    let mut cur: Cow<'_, str> = Cow::Borrowed(s);
    if needs_line_ending_normalize(&cur) {
        cur = Cow::Owned(normalize_line_endings(&cur));
    }
    if needs_nbsp_replace(&cur) {
        cur = Cow::Owned(replace_nbsp_with_space(&cur));
    }
    if needs_trailing_ws_strip(&cur) {
        cur = Cow::Owned(strip_trailing_line_ws(&cur));
    }
    if needs_newline_collapse(&cur) {
        cur = Cow::Owned(collapse_newline_runs(&cur));
    }
    cur
}

fn needs_newline_collapse(s: &str) -> bool {
    let mut nl_run: usize = 0;
    for b in s.bytes() {
        if b == b'\n' {
            nl_run += 1;
            if nl_run >= 3 {
                return true;
            }
        } else {
            nl_run = 0;
        }
    }
    false
}

fn needs_line_ending_normalize(s: &str) -> bool {
    s.as_bytes().contains(&b'\r')
}

fn needs_nbsp_replace(s: &str) -> bool {
    // UTF-8 of U+00A0 is 0xC2 0xA0. Cheap two-byte scan beats Unicode-aware
    // contains() for the common no-NBSP case.
    let b = s.as_bytes();
    for i in 0..b.len().saturating_sub(1) {
        if b[i] == 0xC2 && b[i + 1] == 0xA0 {
            return true;
        }
    }
    false
}

fn needs_trailing_ws_strip(s: &str) -> bool {
    // True iff any line in `s` has ` ` or `\t` immediately before `\n`.
    // (End-of-string trailing whitespace is preserved by `strip_trailing_line_ws`,
    // so it doesn't count as "needs strip".)
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'\n' && i > 0 {
            let prev = bytes[i - 1];
            if prev == b' ' || prev == b'\t' {
                return true;
            }
        }
    }
    false
}

/// Incremental token → text decoder for per-token streaming emit sites.
///
/// `Tokenizer::decode` reassembles byte fragments only within one call, so
/// calling it once per streamed token (`decode(&[tok])`) runs
/// `from_utf8_lossy` over a partial sequence. Byte-level BPE and
/// SentencePiece byte-fallback both spread one character over several tokens
/// (`中` = `<0xE4> <0xB8> <0xAD>`, most emoji), so per-token decode sends one
/// U+FFFD per fragment instead of the character.
///
/// `TokenTextStream` holds back only a trailing *incomplete* code point
/// (at most 3 bytes) and returns everything before it. `decode_bytes` is
/// concatenative over tokens, so this is exact and O(1) per token. Emit
/// sites must skip the empty string a holdback step returns, and call
/// [`flush`](Self::flush) once after the loop so a turn that stops
/// mid-character does not silently drop its last bytes.
#[derive(Debug, Clone, Default)]
pub struct TokenTextStream {
    /// Trailing bytes of an incomplete UTF-8 code point.
    pending: Vec<u8>,
}

impl TokenTextStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one token; returns the text it completed (`""` while a
    /// character is still split).
    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> String {
        self.push_bytes(&tokenizer.decode_bytes(&[token]))
    }

    /// Feed raw decoded bytes.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    // `valid_up_to` guarantees this prefix is well-formed.
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap_or_default());
                    match e.error_len() {
                        // Incomplete trailing sequence: wait for the next token.
                        None => {
                            self.pending.drain(..valid);
                            return out;
                        }
                        // Bytes that can never become valid: holding them would
                        // mute the rest of the turn, so replace and step past.
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..valid + bad);
                        }
                    }
                }
            }
        }
    }

    /// End of stream: the held-back bytes of a truncated character, decoded
    /// lossily rather than dropped. Empty unless generation stopped
    /// mid-character.
    pub fn flush(&mut self) -> String {
        let tail = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        tail
    }
}

#[cfg(test)]
mod token_text_stream_tests {
    use super::*;

    #[test]
    fn sp_bpe_merges_match_rank_bpe_with_byte_fallback() {
        // Gemma-style ▁-BPE: character-identity symbols, space→▁ replacement
        // (no prepend), rank-ordered merges across the whole string, and
        // <0xXX> byte fallback for out-of-vocabulary characters.
        let json = serde_json::json!({
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "model": {"type": "BPE",
                "vocab": {"a": 1, "b": 2, "\u{2581}": 3, "\u{2581}ab": 4, "ab": 5,
                          "<unk>": 6, "<0xC3>": 9, "<0xA9>": 10},
                "merges": ["a b", "\u{2581} ab"]},
            "added_tokens": []
        });
        let mut tok = Tokenizer::from_hf_json(&json.to_string()).unwrap();
        tok.enable_sp_bpe_merges();
        // Without the ▁ prepend, "ab" starts bare; the a-b merge fires.
        assert_eq!(tok.encode("ab"), vec![5]);
        assert_eq!(tok.encode(" ab"), vec![4]);
        // The ▁ between the letters blocks the a-b merge.
        assert_eq!(tok.encode("a b"), vec![1, 3, 2]);
        // é (U+00E9) is not in the vocabulary: its two UTF-8 bytes
        // byte-fall back to the <0xC3> <0xA9> tokens.
        assert_eq!(tok.encode("\u{e9}"), vec![9, 10]);
        // One merge problem spans the whole string.
        assert_eq!(tok.encode("ab ab"), vec![5, 4]);
        // A vocab without merges (plain SentencePiece) must stay greedy —
        // enabling is a no-op there.
        let sp_only = serde_json::json!({
            "model": {"type": "BPE",
                "vocab": {"a": 1, "ab": 2}, "merges": []},
            "added_tokens": []
        });
        let mut tok2 = Tokenizer::from_hf_json(&sp_only.to_string()).unwrap();
        tok2.enable_sp_bpe_merges();
        assert_eq!(tok2.encode("aa"), vec![1, 1]);
    }

    /// The default greedy SentencePiece path is *not* merge-rank BPE: it takes
    /// the longest literal vocabulary piece, so it can pick a token the merge
    /// ranks never form. Here `abc` is in the vocabulary but no merge builds
    /// it, and the rank-0 merge binds `b`+`c` first — so greedy emits `abc`
    /// while HF's BPE emits `a`+`bc`. This is the divergence
    /// [`Tokenizer::enable_sp_bpe_merges`] exists to avoid; pinning it keeps
    /// the mechanism from being re-described from memory.
    #[test]
    fn greedy_longest_match_diverges_from_merge_rank_bpe() {
        let json = serde_json::json!({
            "model": {"type": "BPE",
                "vocab": {"a": 1, "b": 2, "c": 3, "bc": 4, "abc": 5},
                "merges": ["b c"]},
            "added_tokens": []
        });
        // Default (greedy): longest literal wins.
        let greedy = Tokenizer::from_hf_json(&json.to_string()).unwrap();
        assert!(!greedy.sp_bpe_merges_enabled());
        assert_eq!(greedy.encode("abc"), vec![5]);
        // Exact path: the rank-0 merge fires first.
        let mut exact = Tokenizer::from_hf_json(&json.to_string()).unwrap();
        exact.enable_sp_bpe_merges();
        assert!(exact.sp_bpe_merges_enabled());
        assert_eq!(exact.encode("abc"), vec![1, 4]);
    }

    /// Enabling the exact path changes **only** the merge algorithm: the
    /// normalization (space→▁, and the config's dummy-prefix rule) is shared
    /// with the greedy path, so on a vocabulary with no longest-literal trap
    /// the two agree id for id. Asserted under both normalizer shapes, because
    /// the dummy prefix is the config's — not the path's — decision.
    #[test]
    fn enabling_the_exact_path_changes_only_the_merge_algorithm() {
        let vocab = serde_json::json!({"a": 1, "b": 2, "\u{2581}": 3, "ab": 4});
        let bare = serde_json::json!({
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]},
            "added_tokens": []
        });
        let prepend = serde_json::json!({
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": "\u{2581}"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]},
            "added_tokens": []
        });
        for json in [&bare, &prepend] {
            let greedy = Tokenizer::from_hf_json(&json.to_string()).unwrap();
            let mut exact = Tokenizer::from_hf_json(&json.to_string()).unwrap();
            exact.enable_sp_bpe_merges();
            for text in ["a", "ab", "ba", "a b", " ", "a b ab"] {
                assert_eq!(
                    greedy.encode(text),
                    exact.encode(text),
                    "the two paths must agree on {text:?}"
                );
            }
        }
        // Bare Replace → dummy prefix false (the embeddinggemma2 shape): no
        // prepend, and a space is the bare ▁ token.
        let bare_tok = Tokenizer::from_hf_json(&bare.to_string()).unwrap();
        assert_eq!(bare_tok.encode(" "), vec![3]);
        // Prepend normalizer → dummy prefix true: both paths prepend ▁.
        let mut prepend_tok = Tokenizer::from_hf_json(&prepend.to_string()).unwrap();
        prepend_tok.enable_sp_bpe_merges();
        assert_eq!(prepend_tok.encode("a"), vec![3, 1]);
    }

    const LITERALS: &[&str] = &["hello", "中", "🎉", " world", "∑", "!"];

    /// SentencePiece vocab with full byte fallback: ids 0..=255 are the
    /// `<0xHH>` tokens, then whole-character literals — the vocab shape that
    /// spreads one character over several tokens.
    fn byte_fallback_tokenizer() -> Tokenizer {
        let mut vocab: Vec<String> = (0u32..=255).map(|b| format!("<0x{b:02X}>")).collect();
        vocab.extend(LITERALS.iter().map(|s| (*s).to_string()));
        let token_to_id = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        Tokenizer {
            vocab,
            token_to_id,
            merges: Vec::new(),
            merge_pair_rank: HashMap::new(),
            byte_to_id: None,
            special_tokens: Vec::new(),
            tekken_special_count: 0,
            bos_id: 0,
            eos_id: 0,
            add_bos: false,
            eot_id: None,
            gen_eos_ids: Vec::new(),
            is_gpt2_bpe: false,
            sp_bpe: false,
            ignore_merges_max_chunk_bytes: None,
            sp_dummy_prefix: false,
            hf_pretok: None,
            normalizer_nfc: false,
            token_bytes_cache: std::sync::OnceLock::new(),
        }
    }

    fn byte_tokens(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }

    fn stream_all(tk: &Tokenizer, seq: &[u32]) -> String {
        let mut stream = TokenTextStream::new();
        let mut out = String::new();
        for &t in seq {
            out.push_str(&stream.push(tk, t));
            assert!(
                stream.pending.len() <= 3,
                "holdback grew past one code point"
            );
        }
        out.push_str(&stream.flush());
        out
    }

    #[test]
    fn per_token_decode_is_lossy_but_stream_is_exact() {
        let tk = byte_fallback_tokenizer();
        let text = "emoji 🎉🔥 中文 ∑";
        let seq = byte_tokens(text);
        let per_token: String = seq.iter().map(|&t| tk.decode(&[t])).collect();
        assert!(
            per_token.contains('\u{FFFD}'),
            "baseline must reproduce the bug"
        );
        assert_eq!(stream_all(&tk, &seq), text);
    }

    #[test]
    fn stream_equals_batch_decode_over_random_sequences() {
        let tk = byte_fallback_tokenizer();
        let vocab_len = (256 + LITERALS.len()) as u64;
        let mut x: u64 = 0x5EED_1234_ABCD_0001;
        for _ in 0..2000 {
            let mut next = || {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                x.wrapping_mul(0x2545_F491_4F6C_DD1D)
            };
            let len = 1 + (next() % 24) as usize;
            let seq: Vec<u32> = (0..len).map(|_| (next() % vocab_len) as u32).collect();
            assert_eq!(stream_all(&tk, &seq), tk.decode(&seq), "seq {seq:?}");
        }
    }

    #[test]
    fn every_byte_split_reassembles() {
        let text = "a🎉b∑中";
        let bytes = text.as_bytes();
        let n = bytes.len();
        for mask in 0u32..(1 << (n - 1)) {
            let mut stream = TokenTextStream::new();
            let mut out = String::new();
            let mut start = 0;
            for i in 0..n {
                if i == n - 1 || (mask >> i) & 1 == 1 {
                    out.push_str(&stream.push_bytes(&bytes[start..=i]));
                    start = i + 1;
                }
            }
            out.push_str(&stream.flush());
            assert_eq!(out, text, "mask {mask:#b}");
        }
    }

    #[test]
    fn split_character_yields_empty_until_complete() {
        let mut stream = TokenTextStream::new();
        assert_eq!(stream.push_bytes(&[0xF0]), "");
        assert_eq!(stream.push_bytes(&[0x9F, 0x8E]), "");
        assert_eq!(stream.push_bytes(&[0x89, b'!']), "🎉!");
    }

    #[test]
    fn flush_keeps_a_truncated_tail() {
        let mut stream = TokenTextStream::new();
        assert_eq!(stream.push_bytes(&[b'a', 0xF0, 0x9F]), "a");
        assert_eq!(stream.flush(), "\u{FFFD}");
        assert_eq!(stream.flush(), "");
    }

    #[test]
    fn invalid_bytes_never_stall() {
        let mut stream = TokenTextStream::new();
        assert_eq!(stream.push_bytes(&[0x80]), "\u{FFFD}");
        assert_eq!(stream.push_bytes(&[0xFF, b'x']), "\u{FFFD}x");
        // An impossible continuation after a lead byte is replaced, not held.
        assert_eq!(stream.push_bytes(&[0xE4, b'y']), "\u{FFFD}y");
        assert!(stream.pending.is_empty());
    }
}

#[cfg(test)]
mod bpe_tests {
    use super::*;

    /// Build a synthetic GPT-2 BPE Tokenizer from a vocab list and an ordered
    /// merge list. Used to assert exact `Vec<u32>` output of the priority-queue
    /// encoder against hand-computed expected token sequences. Locks the
    /// byte-identicality contract in CI.
    fn synth(vocab: &[&str], merges: &[(&str, &str)]) -> Tokenizer {
        let vocab: Vec<String> = vocab.iter().map(|s| s.to_string()).collect();
        let token_to_id: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let merges_strings: Vec<(String, String)> = merges
            .iter()
            .map(|(l, r)| (l.to_string(), r.to_string()))
            .collect();
        let (merges, merge_pair_rank) = resolve_merges(&merges_strings, &token_to_id)
            .expect("synth: merges must be consistent with vocab");
        // Test-only `byte_to_id`: best-effort fill, defaults to 0 for any
        // byte whose char isn't in vocab. Production constructors require
        // full 256-byte coverage (else MissingByteSymbol). The BPE tests
        // deliberately use minimal vocabs and only feed ASCII inputs whose
        // bytes ARE present.
        let mut byte_to_id_arr = [0u32; 256];
        for b in 0u32..=255 {
            let ch = byte_to_gpt2_char(b as u8);
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = token_to_id.get(s) {
                byte_to_id_arr[b as usize] = id;
            }
        }
        Tokenizer {
            vocab,
            token_to_id,
            merges,
            merge_pair_rank,
            byte_to_id: Some(byte_to_id_arr),
            special_tokens: Vec::new(),
            tekken_special_count: 0,
            bos_id: 0,
            eos_id: 0,
            add_bos: false,
            eot_id: None,
            gen_eos_ids: Vec::new(),
            is_gpt2_bpe: true,
            sp_bpe: false,
            ignore_merges_max_chunk_bytes: None,
            sp_dummy_prefix: true,
            hf_pretok: None,
            normalizer_nfc: false,
            token_bytes_cache: std::sync::OnceLock::new(),
        }
    }

    #[test]
    fn encode_full_cascade() {
        // "hello" with merges chained from highest priority to lowest:
        //   ("h","e") rank 0 → "he"
        //   ("l","l") rank 1 → "ll"
        //   ("he","ll") rank 2 → "hell"
        //   ("hell","o") rank 3 → "hello"
        // Final symbol list: ["hello"] → [id 7]
        let tok = synth(
            &["h", "e", "l", "o", "he", "ll", "hell", "hello", "lo"],
            &[
                ("h", "e"),
                ("l", "l"),
                ("he", "ll"),
                ("hell", "o"),
                ("l", "o"),
            ],
        );
        assert_eq!(tok.encode_gpt2_bpe("hello"), vec![7]);
    }

    #[test]
    fn encode_partial_merge() {
        // "lol" — only ("l","o") is reachable; "ol" is not in merges.
        // Init ["l","o","l"] → after merge ["lo","l"] → [id 8, id 2].
        let tok = synth(
            &["h", "e", "l", "o", "he", "ll", "hell", "hello", "lo"],
            &[
                ("h", "e"),
                ("l", "l"),
                ("he", "ll"),
                ("hell", "o"),
                ("l", "o"),
            ],
        );
        assert_eq!(tok.encode_gpt2_bpe("lol"), vec![8, 2]);
    }

    #[test]
    fn encode_no_merges() {
        // "ho" — no ("h","o") merge in the table; output is the two byte tokens.
        let tok = synth(
            &["h", "e", "l", "o", "he", "ll", "hell", "hello", "lo"],
            &[
                ("h", "e"),
                ("l", "l"),
                ("he", "ll"),
                ("hell", "o"),
                ("l", "o"),
            ],
        );
        assert_eq!(tok.encode_gpt2_bpe("ho"), vec![0, 3]);
    }
    #[test]
    fn hf_ignore_merges_uses_whole_pretoken_before_merges() {
        // "ab" exists in the model vocab, but the only merge reaches "bc".
        // HF's ignore_merges bypasses that merge when the full chunk is known.
        let mut tok = synth(&["a", "b", "c", "ab", "bc"], &[("b", "c")]);
        assert_eq!(tok.encode_gpt2_bpe("ab"), vec![0, 1]);
        let original_digest = tok.config_digest();
        tok.ignore_merges_max_chunk_bytes = Some(2);
        assert_ne!(tok.config_digest(), original_digest);
        assert_eq!(tok.encode_gpt2_bpe("ab"), vec![3]);
        assert_eq!(tok.encode_gpt2_bpe("bc"), vec![4]);
        assert_eq!(tok.encode_gpt2_bpe("abc"), vec![0, 4]);
        // A chunk larger than the largest model token must use ordinary BPE.
        let mut out = Vec::new();
        tok.encode_gpt2_chunk(b"abc", &mut out);
        assert_eq!(out, vec![0, 4]);
    }

    #[test]
    fn hf_ignore_merges_is_parsed_only_when_enabled() {
        // Include every byte symbol so the production constructor validates
        // byte coverage; Ġthe makes the vocab unambiguously byte-level BPE.
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255 {
            vocab.insert(byte_to_gpt2_char(b).to_string(), serde_json::json!(b));
        }
        vocab.insert("Ġthe".to_string(), serde_json::json!(256));
        vocab.insert("ab".to_string(), serde_json::json!(257));
        let mut json = serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": [],
                "ignore_merges": false},
        });
        let disabled = Tokenizer::from_hf_json(&json.to_string()).unwrap();
        assert_eq!(disabled.ignore_merges_max_chunk_bytes, None);
        assert_eq!(disabled.encode("ab"), vec![97, 98]);
        json["model"]["ignore_merges"] = serde_json::json!(true);
        let enabled = Tokenizer::from_hf_json(&json.to_string()).unwrap();
        assert_eq!(enabled.ignore_merges_max_chunk_bytes, Some(4));
        assert_eq!(enabled.encode("ab"), vec![257]);
        assert_ne!(enabled.config_digest(), disabled.config_digest());
    }

    #[test]
    fn encode_leftmost_on_tie_priority() {
        // Equal-rank tiebreak invariant: when the same merge could fire at
        // multiple positions, the leftmost wins (matches naive `<` scan and
        // every reference BPE implementation). Heap key `(rank, l, gen)`
        // encodes this — equal rank → smaller `l` pops first.
        //
        // Setup: merges ("a","b") rank 0, ("ab","a") rank 1.
        // Input "ababa" → init ["a","b","a","b","a"].
        // Both (0,1) and (2,3) are ("a","b") at rank 0. Leftmost (0,1) merges
        // first → ["ab","a","b","a"] → ("a","b") at (1,2) → ["ab","ab","a"] →
        // now ("ab","a") at (1,2) rank 1 → ["ab","aba"]. No more merges.
        // Expected: [id of "ab", id of "aba"].
        let tok = synth(&["a", "b", "ab", "aba"], &[("a", "b"), ("ab", "a")]);
        assert_eq!(tok.encode_gpt2_bpe("ababa"), vec![2, 3]);
    }

    #[test]
    fn encode_empty_and_single() {
        let tok = synth(&["a", "b"], &[]);
        assert_eq!(tok.encode_gpt2_bpe(""), Vec::<u32>::new());
        assert_eq!(tok.encode_gpt2_bpe("a"), vec![0]);
    }

    #[test]
    fn encode_long_input_pq_stress() {
        // 1024-byte input exercises the priority-queue path with many merges
        // and many stale heap entries (each merge invalidates ≤ 2 prior
        // entries via the gen tag). Verifies we don't panic, deadlock, or
        // produce a non-decreasing-length output for a known shape.
        let tok = synth(&["a", "aa", "aaaa"], &[("a", "a"), ("aa", "aa")]);
        let input = "a".repeat(1024);
        let out = tok.encode_gpt2_bpe(&input);
        // 1024 bytes → 512 "aa" pairs (rank 0) → 256 "aaaa" (rank 1). No
        // further merges, so the linked list collapses to 256 tokens, all
        // pointing at vocab id 2 ("aaaa").
        assert_eq!(out.len(), 256);
        assert!(out.iter().all(|&id| id == 2));
    }
}

#[cfg(test)]
mod pretok_tests {
    //! Pre-tokenizer splitter: exact `\s+(?!\S)` emulation, HF `Split` regex
    //! selection from tokenizer.json, GGUF canonical fallback.
    use super::*;
    use serde_json::json;

    /// Qwen2 / dots.ocr tokenizer.json `Split` regex (single-digit `\pN`,
    /// `[\pL\pM]+` letter branch), contractions spelled out.
    const QWEN_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\pL\pN]?[\pL\pM]+|\pN| ?[^\s\pL\pM\pN]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    /// Canonical (GGUF fallback) pretokenizer pieces.
    fn canon(text: &str) -> Vec<&str> {
        default_pretokenizer().pieces(text)
    }

    fn single(pattern: &str) -> Gpt2Pretokenizer {
        Gpt2Pretokenizer {
            splitters: vec![PretokSplitter::compile(pattern).expect("pattern compiles")],
        }
    }

    #[test]
    fn whitespace_run_before_nonspace_leaves_last_char() {
        assert_eq!(canon("a  b"), vec!["a", " ", " b"]);
        assert_eq!(canon("a   b"), vec!["a", "  ", " b"]);
        assert_eq!(canon("a b"), vec!["a", " b"]);
        assert_eq!(canon("I'm  here"), vec!["I", "'m", " ", " here"]);
    }

    #[test]
    fn tabs_and_mixed_whitespace() {
        assert_eq!(canon("a\t\tb"), vec!["a", "\t", "\tb"]);
        assert_eq!(canon("a \t b"), vec!["a", " \t", " b"]);
        assert_eq!(canon("a\t \tb"), vec!["a", "\t ", "\tb"]);
    }

    #[test]
    fn newline_alternative_is_not_split() {
        assert_eq!(canon("a  \n  b"), vec!["a", "  \n", " ", " b"]);
        assert_eq!(canon("x \n\n  y"), vec!["x", " \n\n", " ", " y"]);
        assert_eq!(canon("a\r\n b"), vec!["a", "\r\n", " b"]);
        assert_eq!(canon("a\n\nb"), vec!["a", "\n\n", "b"]);
    }

    #[test]
    fn trailing_whitespace_stays_whole() {
        assert_eq!(canon("a  "), vec!["a", "  "]);
        assert_eq!(canon("a \t"), vec!["a", " \t"]);
        assert_eq!(canon("   "), vec!["   "]);
        assert_eq!(canon("a \n"), vec!["a", " \n"]);
        assert_eq!(canon("a\n  "), vec!["a", "\n", "  "]);
    }

    #[test]
    fn one_char_and_empty_inputs() {
        assert_eq!(canon(""), Vec::<&str>::new());
        assert_eq!(canon(" "), vec![" "]);
        assert_eq!(canon("  "), vec!["  "]);
        assert_eq!(canon("1 2"), vec!["1", " ", "2"]);
    }

    #[test]
    fn last_space_before_digit_or_punct() {
        // The kept last space is re-matched from its own position; it
        // attaches to a following letter/punct run but not to a digit.
        assert_eq!(canon("a  1"), vec!["a", " ", " ", "1"]);
        assert_eq!(canon("a  ,"), vec!["a", " ", " ,"]);
        assert_eq!(canon("a   12"), vec!["a", "  ", " ", "12"]);
    }

    #[test]
    fn unicode_whitespace_class() {
        // Every char below is `\s` (Unicode White_Space) and none is a
        // newline for `[\r\n]`; the split keeps all but the last CHAR
        // (not byte) of the run.
        for ws in [
            '\u{00A0}', '\u{0085}', '\u{1680}', '\u{2003}', '\u{202F}', '\u{3000}', '\u{000B}',
            '\u{000C}',
        ] {
            let text = format!("a{ws}{ws}b");
            let first = ws.to_string();
            let tail = format!("{ws}b");
            assert_eq!(
                canon(&text),
                vec!["a", first.as_str(), tail.as_str()],
                "U+{:04X}",
                ws as u32
            );
        }
        // Mixed byte widths: the 3-byte last char is the one handed on.
        assert_eq!(
            canon("a\u{00A0}\u{3000}b"),
            vec!["a", "\u{00A0}", "\u{3000}b"]
        );
        // Trailing unicode whitespace is not split.
        assert_eq!(canon("a\u{00A0}\u{3000}"), vec!["a", "\u{00A0}\u{3000}"]);
        // Pins the compiled `\s` class: U+FEFF is not White_Space, so it
        // lands in the punctuation branch, not the whitespace alternatives.
        assert_eq!(
            canon("a\u{FEFF}\u{FEFF}b"),
            vec!["a", "\u{FEFF}\u{FEFF}", "b"]
        );
    }

    #[test]
    fn hf_split_regex_digit_and_mark_branches() {
        let qwen = single(QWEN_PATTERN);
        // `\pN` (single digit) vs canonical `\p{N}{1,3}`.
        assert_eq!(qwen.pieces("a123"), vec!["a", "1", "2", "3"]);
        assert_eq!(canon("a123"), vec!["a", "123"]);
        // `[\pL\pM]+` keeps combining marks in the word; canonical
        // `\p{L}+` does not.
        assert_eq!(qwen.pieces("e\u{0301}x"), vec!["e\u{0301}x"]);
        assert_eq!(canon("e\u{0301}x"), vec!["e", "\u{0301}x"]);
        assert_eq!(qwen.pieces("e\u{0301}"), vec!["e\u{0301}"]);
        assert_eq!(canon("e\u{0301}"), vec!["e", "\u{0301}"]);
        // Whitespace emulation applies to the HF pattern as well.
        assert_eq!(qwen.pieces("a  b"), vec!["a", " ", " b"]);
        assert_eq!(qwen.pieces("a  \n  b"), vec!["a", "  \n", " ", " b"]);
        assert_eq!(qwen.pieces("a  "), vec!["a", "  "]);
    }

    #[test]
    fn north_digit_groups_right_aligned() {
        let d = single(DIGIT_GROUPS_RIGHT_PATTERN);
        assert_eq!(d.pieces("6789"), vec!["6", "789"]);
        assert_eq!(d.pieces("12"), vec!["12"]);
        assert_eq!(d.pieces("123"), vec!["123"]);
        assert_eq!(d.pieces("1234567"), vec!["1", "234", "567"]);
        assert_eq!(d.pieces("123456"), vec!["123", "456"]);
        // Arabic-Indic digits (Nd, multi-byte): grouped by chars, not bytes.
        assert_eq!(
            d.pieces("\u{0660}\u{0661}\u{0662}\u{0669}"),
            vec!["\u{0660}", "\u{0661}\u{0662}\u{0669}"]
        );
        // End boundary is `\b`: a following word char (letter, `_`,
        // combining mark, ZWJ) makes the whole run ineligible.
        assert_eq!(d.pieces("12a"), vec!["12a"]);
        assert_eq!(d.pieces("1234a"), vec!["1234a"]);
        assert_eq!(d.pieces("12_"), vec!["12_"]);
        assert_eq!(d.pieces("12\u{0301}"), vec!["12\u{0301}"]);
        assert_eq!(d.pieces("12\u{200D}"), vec!["12\u{200D}"]);
        // `²` (No) is not `\w`: boundary holds. `Ⅳ` (Nl) is alphabetic: it does not.
        assert_eq!(d.pieces("12\u{00B2}"), vec!["12", "\u{00B2}"]);
        assert_eq!(d.pieces("1234\u{00B2}"), vec!["1", "234", "\u{00B2}"]);
        assert_eq!(d.pieces("12\u{2163}"), vec!["12\u{2163}"]);
        // Gaps are preserved; non-word followers keep the boundary.
        assert_eq!(d.pieces("12.5"), vec!["12", ".", "5"]);
        assert_eq!(d.pieces("x 1234 "), vec!["x ", "1", "234", " "]);
        assert_eq!(d.pieces("a\n1234\n"), vec!["a\n", "1", "234", "\n"]);
        // A digit run after a letter is still a run (HF has no start constraint).
        assert_eq!(d.pieces("a1 1234"), vec!["a", "1", " ", "1", "234"]);
        assert_eq!(
            d.pieces("1234 12a 5678"),
            vec!["1", "234", " 12a ", "5", "678"]
        );
        assert_eq!(d.pieces(""), Vec::<&str>::new());
        // Exact-literal only: other lookaheads stay unsupported.
        assert!(PretokSplitter::compile(r"\d{1,3}(?=\d)").is_err());
    }

    #[test]
    fn north_digit_groups_full_chain() {
        let chain = Gpt2Pretokenizer {
            splitters: vec![
                PretokSplitter::compile(DIGIT_GROUPS_RIGHT_PATTERN).unwrap(),
                PretokSplitter::compile(
                    r"\p{N}{1,3}|\p{L}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                )
                .unwrap(),
            ],
        };
        assert_eq!(chain.pieces("6789"), vec!["6", "789"]);
        // Ineligible run falls to the left-aligned `\p{N}{1,3}` of stage two.
        assert_eq!(chain.pieces("1234a"), vec!["123", "4", "a"]);
        // The whitespace gap before a digit is its own piece; stage two sees
        // it as end-of-piece, so `\s+(?!\S)` takes the whole run.
        assert_eq!(chain.pieces("  2"), vec!["  ", "2"]);
        assert_eq!(chain.pieces("x 1234 "), vec!["x", " ", "1", "234", " "]);
        assert_eq!(
            chain.pieces("a\n12345\n"),
            vec!["a", "\n", "12", "345", "\n"]
        );
    }

    #[test]
    fn pattern_without_lookahead_is_not_trimmed() {
        let p = single(r"\p{L}+|\s+");
        assert_eq!(p.pieces("a  b"), vec!["a", "  ", "b"]);
    }

    #[test]
    fn unsupported_patterns_are_rejected() {
        // Lookahead without a following plain `\s+` fallback alternative.
        assert!(PretokSplitter::compile(r"\p{L}+|\s+(?!\S)").is_err());
        assert!(PretokSplitter::compile(r"\p{L}+|\s+(?!\S)|\S+").is_err());
        // Any other lookaround is beyond the `regex` crate.
        assert!(PretokSplitter::compile(r"(?<=a)b").is_err());
        assert!(PretokSplitter::compile(r"a(?=b)|\s+").is_err());
    }

    #[test]
    fn chained_splits_keep_gaps() {
        let digits = single(r"\d+");
        assert_eq!(digits.pieces("ab12cd"), vec!["ab", "12", "cd"]);
        let chain = Gpt2Pretokenizer {
            splitters: vec![
                PretokSplitter::compile(r"\d+").unwrap(),
                PretokSplitter::compile(r"[a-z]").unwrap(),
            ],
        };
        assert_eq!(chain.pieces("ab12cd"), vec!["a", "b", "12", "c", "d"]);
    }

    /// Byte-level BPE tokenizer.json: ids 0..=255 are the GPT-2 byte
    /// symbols, `extra` follows at 256.., `merges` as `"a b"` strings.
    fn byte_level_json(
        extra: &[&str],
        merges: &[&str],
        pre_tokenizer: serde_json::Value,
    ) -> String {
        let mut vocab = serde_json::Map::new();
        for b in 0u32..=255 {
            vocab.insert(byte_to_gpt2_char(b as u8).to_string(), json!(b));
        }
        for (i, t) in extra.iter().enumerate() {
            vocab.insert((*t).to_string(), json!(256 + i));
        }
        json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            "pre_tokenizer": pre_tokenizer,
        })
        .to_string()
    }

    fn split_node(pattern: &str, behavior: &str) -> serde_json::Value {
        json!({"type": "Split", "pattern": {"Regex": pattern}, "behavior": behavior, "invert": false})
    }

    fn split_node_inv(pattern: &str, behavior: &str, invert: bool) -> serde_json::Value {
        json!({"type": "Split", "pattern": {"Regex": pattern}, "behavior": behavior, "invert": invert})
    }

    fn qwen_like_pretok() -> serde_json::Value {
        json!({"type": "Sequence", "pretokenizers": [
            split_node(QWEN_PATTERN, "Isolated"),
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]})
    }

    fn load(extra: &[&str], merges: &[&str], pre: serde_json::Value) -> Tokenizer {
        let tok = Tokenizer::from_hf_json(&byte_level_json(extra, merges, pre))
            .expect("byte-level tokenizer.json loads");
        assert!(tok.is_gpt2_bpe);
        tok
    }

    #[test]
    fn from_hf_json_honors_nested_split_regex() {
        let tok = load(&["12"], &["1 2"], qwen_like_pretok());
        assert!(tok.hf_pretok.is_some());
        assert_eq!(tok.pretokenizer().pieces("a123"), vec!["a", "1", "2", "3"]);
        // Digits are single-char chunks, so the ("1","2") merge never fires.
        assert_eq!(tok.encode_gpt2_bpe("a123"), vec![97, 49, 50, 51]);
        assert_eq!(tok.pretokenizer().pieces("x  y"), vec!["x", " ", " y"]);
    }

    #[test]
    fn from_hf_json_honors_top_level_split_regex() {
        let tok = load(&[], &[], split_node(QWEN_PATTERN, "Isolated"));
        assert!(tok.hf_pretok.is_some());
        assert_eq!(tok.pretokenizer().pieces("a12"), vec!["a", "1", "2"]);
    }

    #[test]
    fn from_hf_json_without_regex_uses_canonical() {
        for pre in [
            serde_json::Value::Null,
            json!({"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}),
            json!({"type": "Split", "pattern": {"String": " "}, "behavior": "Isolated", "invert": false}),
        ] {
            let tok = load(&["12"], &["1 2"], pre);
            assert!(tok.hf_pretok.is_none());
            assert_eq!(tok.pretokenizer().pieces("a123"), vec!["a", "123"]);
            // Canonical `\p{N}{1,3}` keeps "123" together so the merge fires.
            assert_eq!(tok.encode_gpt2_bpe("a123"), vec![97, 256, 51]);
        }
    }

    /// SmolLM2's trained vocab has no symbol for some bytes (0x04, 0xff, …).
    /// HF BPE with neither `unk_token` nor `byte_fallback` drops such a byte;
    /// with an `unk_token` the vocab still refuses to load.
    #[test]
    fn from_hf_json_drops_bytes_without_symbol_like_hf() {
        let mut tok_json: serde_json::Value =
            serde_json::from_str(&byte_level_json(&["ab"], &["a b"], serde_json::Value::Null))
                .unwrap();
        let absent = byte_to_gpt2_char(0x04).to_string();
        tok_json["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .remove(&absent);
        tok_json["model"]["unk_token"] = serde_json::Value::Null;
        let tok = Tokenizer::from_hf_json(&tok_json.to_string())
            .expect("HF admits a BPE vocab without every byte symbol");
        // The canonical pre-tokenizer isolates 0x04; HF (tokenizers 0.22) emits
        // nothing for it and leaves both neighbours intact.
        assert_eq!(tok.encode_gpt2_bpe("ab\x04ab"), vec![256, 256]);
        tok_json["model"]["unk_token"] = json!("<unk>");
        assert!(matches!(
            Tokenizer::from_hf_json(&tok_json.to_string()),
            Err(TokenizerError::MissingByteSymbol { byte: 0x04, .. })
        ));
    }

    #[test]
    fn from_hf_json_unsupported_regex_falls_back_to_canonical() {
        // Non-Isolated behavior cannot be emulated by the splitter.
        let tok = load(&[], &[], split_node(QWEN_PATTERN, "Removed"));
        assert!(tok.hf_pretok.is_none());
        assert_eq!(tok.pretokenizer().pieces("a123"), vec!["a", "123"]);
        // Lookbehind is not expressible in the `regex` crate.
        let tok = load(&[], &[], split_node(r"(?<=a)b|\s+", "Isolated"));
        assert!(tok.hf_pretok.is_none());
        assert_eq!(tok.pretokenizer().pieces("a123"), vec!["a", "123"]);
        // One unsupported Split poisons the whole chain (no partial honor).
        let mixed = json!({"type": "Sequence", "pretokenizers": [
            split_node(r"\d+", "Isolated"),
            split_node(r"(?<=a)b", "Isolated"),
        ]});
        let tok = load(&[], &[], mixed);
        assert!(tok.hf_pretok.is_none());
    }

    #[test]
    fn removed_invert_keeps_matches_and_drops_gaps() {
        let drop = PretokSplitter::compile_with_mode(r"\p{L}+", true).unwrap();
        let keep = PretokSplitter::compile(r"\p{L}+").unwrap();
        let run = |s: &PretokSplitter, t: &'static str| {
            let mut out = Vec::new();
            s.split(t, &mut out);
            out
        };
        assert_eq!(run(&drop, "ab, cd"), vec!["ab", "cd"]);
        assert_eq!(run(&keep, "ab, cd"), vec!["ab", ", ", "cd"]);
        // Leading and trailing gaps are dropped too.
        assert_eq!(run(&drop, ", ab,"), vec!["ab"]);
        // No match at all: nothing survives (Isolated keeps the whole text).
        assert_eq!(run(&drop, "1, 2"), Vec::<&str>::new());
        assert_eq!(run(&keep, "1, 2"), vec!["1, 2"]);
        assert_eq!(run(&drop, ""), Vec::<&str>::new());
        // Fully tiling regex: both modes agree.
        let tile_drop = PretokSplitter::compile_with_mode(r"\p{L}+|\s+|[^\s\p{L}]+", true).unwrap();
        let tile_keep = PretokSplitter::compile(r"\p{L}+|\s+|[^\s\p{L}]+").unwrap();
        assert_eq!(run(&tile_drop, "ab, cd"), run(&tile_keep, "ab, cd"));
    }

    #[test]
    fn removed_invert_chain_is_honored_whole() {
        let chain = Gpt2Pretokenizer {
            splitters: vec![
                PretokSplitter::compile_with_mode(r"\p{L}+", true).unwrap(),
                PretokSplitter::compile(r"[a-c]+").unwrap(),
            ],
        };
        // Stage 1 drops ", "; stage 2 (Isolated) keeps the "d" gap of "cd".
        assert_eq!(chain.pieces("ab, cd"), vec!["ab", "c", "d"]);
        // Mode order is respected the other way round as well.
        let chain = Gpt2Pretokenizer {
            splitters: vec![
                PretokSplitter::compile(r"\p{L}+").unwrap(),
                PretokSplitter::compile_with_mode(r"[a-c]+", true).unwrap(),
            ],
        };
        assert_eq!(chain.pieces("ab, cd"), vec!["ab", "c"]);
    }

    #[test]
    fn from_hf_json_removed_invert_drops_gaps() {
        // MiniMax shape: Sequence[Split(Removed, invert=true), ByteLevel(use_regex=false)].
        let pre = json!({"type": "Sequence", "pretokenizers": [
            split_node_inv(r"\p{L}+", "Removed", true),
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]});
        let tok = load(&[], &[], pre);
        assert!(tok.hf_pretok.is_some());
        assert_eq!(tok.pretokenizer().pieces("ab, cd"), vec!["ab", "cd"]);
        assert_eq!(tok.pretokenizer().pieces("1, 2"), Vec::<&str>::new());
        // The dropped ", " produces no ids.
        assert_eq!(tok.encode_gpt2_bpe("ab, cd"), vec![97, 98, 99, 100]);

        // Top-level Split, and a mixed chain where every stage is supported.
        let tok = load(&[], &[], split_node_inv(r"\p{L}+", "Removed", true));
        assert!(tok.hf_pretok.is_some());
        let mixed = json!({"type": "Sequence", "pretokenizers": [
            split_node_inv(r"\p{L}+", "Removed", true),
            split_node_inv(r"[a-c]+", "Isolated", false),
        ]});
        let tok = load(&[], &[], mixed);
        assert!(tok.hf_pretok.is_some());
        assert_eq!(tok.pretokenizer().pieces("ab, cd"), vec!["ab", "c", "d"]);
    }

    #[test]
    fn from_hf_json_other_split_modes_still_fall_back() {
        for (behavior, invert) in [
            ("Removed", false),
            ("Isolated", true),
            ("MergedWithPrevious", false),
            ("MergedWithNext", true),
            ("Contiguous", false),
        ] {
            let tok = load(&[], &[], split_node_inv(QWEN_PATTERN, behavior, invert));
            assert!(tok.hf_pretok.is_none(), "{behavior} invert={invert}");
            assert_eq!(tok.pretokenizer().pieces("a123"), vec!["a", "123"]);
        }
        // A single unsupported stage poisons an otherwise supported chain.
        let mixed = json!({"type": "Sequence", "pretokenizers": [
            split_node_inv(r"\d+", "Removed", true),
            split_node_inv(r"\d+", "Removed", false),
        ]});
        assert!(load(&[], &[], mixed).hf_pretok.is_none());
    }

    #[test]
    fn split_mode_is_part_of_config_digest() {
        let isolated = load(&[], &[], split_node_inv(r"\p{L}+", "Isolated", false));
        let removed = load(&[], &[], split_node_inv(r"\p{L}+", "Removed", true));
        assert_ne!(isolated.config_digest(), removed.config_digest());
        assert_eq!(
            removed.config_digest(),
            load(&[], &[], split_node_inv(r"\p{L}+", "Removed", true)).config_digest()
        );
    }

    #[test]
    fn gguf_fallback_keeps_canonical_digit_run_and_lookahead() {
        let tokens: Vec<String> = (0u32..=255)
            .map(|b| byte_to_gpt2_char(b as u8).to_string())
            .collect();
        let meta = json!({
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": tokens,
        });
        let tok = Tokenizer::from_gguf_meta_json(&meta).expect("gguf-meta tokenizer loads");
        assert!(tok.is_gpt2_bpe);
        assert!(tok.hf_pretok.is_none());
        assert!(std::ptr::eq(tok.pretokenizer(), default_pretokenizer()));
        assert_eq!(
            tok.pretokenizer().pieces("a1234  b"),
            vec!["a", "123", "4", " ", " b"]
        );
    }

    /// tokenizer.json with `normalizer`/`added_tokens` grafted on.
    fn byte_level_json_nfc(
        extra: &[&str],
        merges: &[&str],
        normalizer: serde_json::Value,
        added: serde_json::Value,
    ) -> String {
        let mut v: serde_json::Value =
            serde_json::from_str(&byte_level_json(extra, merges, serde_json::Value::Null)).unwrap();
        v["normalizer"] = normalizer;
        v["added_tokens"] = added;
        v.to_string()
    }

    #[test]
    fn nfc_normalizer_recognition() {
        assert!(normalizer_is_nfc(&json!({"type": "NFC"})));
        assert!(normalizer_is_nfc(
            &json!({"type": "Sequence", "normalizers": [{"type": "NFC"}]})
        ));
        assert!(!normalizer_is_nfc(&json!({"type": "NFD"})));
        assert!(!normalizer_is_nfc(&json!({"type": "Lowercase"})));
        assert!(!normalizer_is_nfc(
            &json!({"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]})
        ));
        assert!(!normalizer_is_nfc(
            &json!({"type": "Sequence", "normalizers": []})
        ));
        assert!(!normalizer_is_nfc(&serde_json::Value::Null));
    }

    #[test]
    fn nfc_composes_before_bpe_and_per_segment() {
        // U+00E9 = bytes C3 A9 = GPT-2 symbols "Ã" "©"; merge → id 256.
        let json = byte_level_json_nfc(
            &["Ã©", "<|x|>"],
            &["Ã ©"],
            json!({"type": "NFC"}),
            json!([{"id": 257, "content": "<|x|>", "special": true}]),
        );
        let tok = Tokenizer::from_hf_json(&json).unwrap();
        assert!(tok.normalizer_nfc);
        // Decomposed e + U+0301 composes to é before BPE.
        assert_eq!(tok.encode("e\u{0301}"), vec![256]);
        // Already-NFC text is unchanged.
        assert_eq!(tok.encode("\u{00E9}"), vec![256]);
        // Normalization runs per segment between special tokens (HF
        // `normalized: false` added tokens): a mark after a special token
        // does not compose with the char before it.
        assert_eq!(
            tok.encode("e\u{0301}<|x|>\u{0301}"),
            vec![256, 257, 204, 129]
        );
        assert_eq!(tok.encode("<|x|>e\u{0301}"), vec![257, 256]);

        // Same vocab without a normalizer: no composition.
        let plain = byte_level_json_nfc(
            &["Ã©", "<|x|>"],
            &["Ã ©"],
            serde_json::Value::Null,
            json!([{"id": 257, "content": "<|x|>", "special": true}]),
        );
        let plain = Tokenizer::from_hf_json(&plain).unwrap();
        assert!(!plain.normalizer_nfc);
        assert_eq!(plain.encode("e\u{0301}"), vec![101, 204, 129]);
        // The normalizer is part of the encoding identity.
        assert_ne!(tok.config_digest(), plain.config_digest());
    }

    #[test]
    fn nfc_fast_path_does_not_allocate_for_nfc_text() {
        assert!(matches!(
            nfc_normalize("héllo wörld"),
            std::borrow::Cow::Borrowed(_)
        ));
        let composed = nfc_normalize("e\u{0301}");
        assert!(matches!(composed, std::borrow::Cow::Owned(_)));
        assert_eq!(composed, "\u{00E9}");
    }
}

#[cfg(test)]
mod consistency_tests {
    //! Tests for the constructor-time vocab/merges consistency checks
    //! introduced for #203. The pre-refactor `Option`-returning constructors
    //! silently dropped inconsistent vocabs (or worse, let the encoder emit
    //! id 0 for missing symbols); the new `Result`-returning constructors
    //! reject loud at load time.
    //!
    //! All tests use `from_gguf_meta_json` since it takes a
    //! `serde_json::Value` directly — the cheapest way to construct
    //! deliberately-broken inputs without going through GGUF or HF formats.

    use super::*;
    use serde_json::json;

    /// Build a SentencePiece-mode meta JSON. Skips byte-coverage check.
    fn sp_meta(tokens: &[&str], merges: &[&str]) -> serde_json::Value {
        json!({
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.merges": merges,
            "tokenizer.ggml.model": "llama",
        })
    }

    /// Build a GPT-2-mode meta JSON. Triggers byte-coverage check.
    /// `tokens` becomes `[byte0_char, byte1_char, ..., byte255_char, ...extras]`,
    /// optionally replacing one byte's char with a placeholder to trigger
    /// `MissingByteSymbol`.
    fn gpt2_meta_full_bytes(
        skip_byte: Option<u8>,
        extras: &[&str],
        merges: &[&str],
    ) -> serde_json::Value {
        let mut tokens: Vec<String> = (0u32..=255)
            .map(|b| {
                if Some(b as u8) == skip_byte {
                    "__placeholder__".to_string()
                } else {
                    byte_to_gpt2_char(b as u8).to_string()
                }
            })
            .collect();
        for e in extras {
            tokens.push((*e).to_string());
        }
        json!({
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.merges": merges,
            "tokenizer.ggml.model": "gpt2",
        })
    }

    #[test]
    fn rejects_missing_merge_operand_left() {
        // Vocab has "b" and "ab" but not "a"; merge "a b" → left absent.
        let meta = sp_meta(&["b", "ab"], &["a b"]);
        let err = match Tokenizer::from_gguf_meta_json(&meta) {
            Err(e) => e,
            Ok(_) => panic!("expected Err, got Ok"),
        };
        match err {
            TokenizerError::MissingMergeOperand {
                rank: 0,
                missing_side: Side::Left,
                ref left,
                ref right,
            } => {
                assert_eq!(left, "a");
                assert_eq!(right, "b");
            }
            other => panic!("expected MissingMergeOperand{{Left}}, got {other:?}"),
        }
    }

    #[test]
    fn rejects_missing_merge_operand_right() {
        // Vocab has "a" and "ab" but not "b"; merge "a b" → right absent.
        let meta = sp_meta(&["a", "ab"], &["a b"]);
        let err = match Tokenizer::from_gguf_meta_json(&meta) {
            Err(e) => e,
            Ok(_) => panic!("expected Err, got Ok"),
        };
        match err {
            TokenizerError::MissingMergeOperand {
                rank: 0,
                missing_side: Side::Right,
                ..
            } => {}
            other => panic!("expected MissingMergeOperand{{Right}}, got {other:?}"),
        }
    }

    #[test]
    fn rejects_missing_merge_result() {
        // Vocab has "a" and "b" but NOT "ab"; merge "a b" produces an "ab"
        // that isn't a token id.
        let meta = sp_meta(&["a", "b"], &["a b"]);
        let err = match Tokenizer::from_gguf_meta_json(&meta) {
            Err(e) => e,
            Ok(_) => panic!("expected Err, got Ok"),
        };
        match err {
            TokenizerError::MissingMergeResult {
                rank: 0,
                ref expected,
            } => {
                assert_eq!(expected, "ab");
            }
            other => panic!("expected MissingMergeResult, got {other:?}"),
        }
    }

    #[test]
    fn rejects_missing_byte_symbol_for_gpt2() {
        // GPT-2 vocab missing byte 0x41 ('A')'s char triggers
        // MissingByteSymbol — encode_gpt2_bpe's initial seed would have
        // silently mapped to id 0 otherwise.
        let meta = gpt2_meta_full_bytes(Some(b'A'), &[], &[]);
        let err = match Tokenizer::from_gguf_meta_json(&meta) {
            Err(e) => e,
            Ok(_) => panic!("expected Err, got Ok"),
        };
        match err {
            TokenizerError::MissingByteSymbol {
                byte: 0x41,
                char: 'A',
            } => {}
            other => panic!("expected MissingByteSymbol{{0x41,'A'}}, got {other:?}"),
        }
    }

    #[test]
    fn skips_byte_check_for_sp() {
        // SP tokenizers (model != "gpt2") don't have byte-coverage
        // requirement — minimal vocab + no merges should succeed.
        let meta = sp_meta(&["a", "b"], &[]);
        let tok = Tokenizer::from_gguf_meta_json(&meta)
            .expect("minimal SP vocab with no merges should succeed");
        assert_eq!(tok.vocab.len(), 2);
        assert!(tok.byte_to_id.is_none());
        assert!(tok.merges.is_empty());
    }

    #[test]
    fn succeeds_on_consistent_gpt2_with_one_merge() {
        // GPT-2 with full 256-byte coverage + one consistent merge.
        // Need 'A' (0x41) and 'B' (0x42) in vocab plus an "AB" extra.
        // byte_to_gpt2_char maps printable ASCII to itself, so the
        // byte chars *are* "A" and "B".
        let meta = gpt2_meta_full_bytes(None, &["AB"], &["A B"]);
        let tok =
            Tokenizer::from_gguf_meta_json(&meta).expect("consistent GPT-2 vocab should succeed");
        assert!(tok.byte_to_id.is_some());
        assert_eq!(tok.merges.len(), 1);
        // Merge resolved to ids: A → 0x41, B → 0x42, AB → 256 (first extra).
        // `merges[0]` is the result id; `merge_pair_rank` carries the pair → rank.
        assert_eq!(tok.merges[0], 256);
        assert_eq!(tok.merge_pair_rank.get(&(0x41, 0x42)).copied(), Some(0));
    }

    #[test]
    fn rejects_metadata_missing_tokens() {
        let meta = json!({});
        let err = match Tokenizer::from_gguf_meta_json(&meta) {
            Err(e) => e,
            Ok(_) => panic!("expected Err, got Ok"),
        };
        match err {
            TokenizerError::MetadataMissing { field } => {
                assert_eq!(field, "tokenizer.ggml.tokens");
            }
            other => panic!("expected MetadataMissing, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod sp_tests {
    //! Tests for `encode_sentencepiece`. Added alongside the
    //! `Vec<char>` + per-trial `String::collect()` → boundary-offset
    //! + `&str` slice rewrite from #229. The four cases below cover
    //! the boundary-vec correctness contract (off-by-one between
    //! char index and byte offset, multi-byte UTF-8, and the
    //! `best_len == 0` fallback branch).

    use super::*;

    /// Build a synthetic SentencePiece Tokenizer from a vocab list.
    /// `is_gpt2_bpe = false` selects the SentencePiece encode path.
    /// No merges (SP doesn't use them), no byte_to_id (SP doesn't
    /// require byte-level coverage).
    fn synth_sp(vocab: &[&str]) -> Tokenizer {
        let vocab: Vec<String> = vocab.iter().map(|s| s.to_string()).collect();
        let token_to_id: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        Tokenizer {
            vocab,
            token_to_id,
            merges: Vec::new(),
            merge_pair_rank: HashMap::new(),
            byte_to_id: None,
            special_tokens: Vec::new(),
            tekken_special_count: 0,
            bos_id: 0,
            eos_id: 0,
            add_bos: false,
            eot_id: None,
            gen_eos_ids: Vec::new(),
            is_gpt2_bpe: false,
            sp_bpe: false,
            ignore_merges_max_chunk_bytes: None,
            // The pre-existing SP unit tests below were written against the
            // unconditional-prefix behavior; keep them on the LLaMA
            // convention. Config-driven coverage lives in
            // `sp_dummy_prefix_tests`.
            sp_dummy_prefix: true,
            hf_pretok: None,
            normalizer_nfc: false,
            token_bytes_cache: std::sync::OnceLock::new(),
        }
    }

    #[test]
    fn sp_decode_byte_fallback_cjk() {
        // hunt3 H-C regression: SentencePiece byte-fallback emits a CJK char as
        // a run of <0xHH> tokens. "中" = U+4E2D = bytes E4 B8 AD. The old
        // `byte as char` path mapped each 0xHH to U+00HH and re-UTF8-encoded it
        // to 2 bytes → mojibake. decode_bytes must reassemble the raw 3 bytes,
        // and decode() must from_utf8 them back into "中".
        let tok = synth_sp(&["<0xE4>", "<0xB8>", "<0xAD>"]);
        let toks = [0u32, 1, 2];
        assert_eq!(tok.decode_bytes(&toks), "中".as_bytes());
        assert_eq!(tok.decode(&toks), "中");
    }

    #[test]
    fn sp_decode_hex_escapes_bytes_ascii_and_literal() {
        // ASCII byte-fallback (<0x0A> = newline) and a non-matching literal
        // "<0xZZ>" must pass through untouched, encoded as UTF-8.
        assert_eq!(decode_hex_escapes_bytes("<0x0A>"), vec![b'\n']);
        assert_eq!(decode_hex_escapes_bytes("a<0xZZ>b"), b"a<0xZZ>b".to_vec());
    }

    #[test]
    fn sp_encode_longest_match_ascii() {
        // Vocab has the full "▁hello" plus shorter prefixes. sp_text is
        // "▁hello"; greedy starts at end=6 (full string) and matches
        // immediately → single token.
        let tok = synth_sp(&["\u{2581}hello", "\u{2581}", "h", "e", "l", "o"]);
        assert_eq!(tok.encode_sentencepiece("hello"), vec![0]);
    }

    #[test]
    fn sp_encode_multibyte_char() {
        // 4-byte UTF-8 emoji 🦀 (U+1F980). sp_text = "▁🦀" (3 + 4 = 7
        // bytes, 2 chars). boundaries = [0, 3, 7]. Vocab has "▁" and
        // "🦀" individually but not the pair. Expected: [0, 1].
        // Guards `boundaries[pos]..boundaries[end]` against off-by-one
        // when char span ≠ byte span.
        let tok = synth_sp(&["\u{2581}", "\u{1F980}"]);
        assert_eq!(tok.encode_sentencepiece("\u{1F980}"), vec![0, 1]);
    }

    #[test]
    fn sp_encode_unmatched_fallback() {
        // sp_text = "▁ab"; vocab has "▁" and "a" but not "b". The "b"
        // position drives `best_len == 0`; the fallback slice
        // `boundaries[pos]..boundaries[pos+1]` looks up "b", which is
        // also absent, and the position is silently skipped.
        let tok = synth_sp(&["\u{2581}", "a"]);
        assert_eq!(tok.encode_sentencepiece("ab"), vec![0, 1]);
    }

    #[test]
    fn sp_encode_space_substitution() {
        // Spaces become ▁. "hello world" → "▁hello▁world" → matches
        // "▁hello" (id 0) then "▁world" (id 1). Verifies the single-pass
        // `sp_text` build correctly substitutes spaces.
        let tok = synth_sp(&["\u{2581}hello", "\u{2581}world"]);
        assert_eq!(tok.encode_sentencepiece("hello world"), vec![0, 1]);
    }
}

#[cfg(test)]
mod prompt_norm_tests {
    use super::*;

    // The flag-routing tests below call `normalize_prompt_with(s, enabled)`
    // directly instead of toggling `HIPFIRE_NORMALIZE_PROMPT` and going through
    // `maybe_normalize_prompt`. The env var is consumed once by the memoized
    // `config::get()` singleton, so per-call toggling can't drive it in a
    // shared test process — testing the parameterized core keeps these
    // deterministic and parallel-safe.

    #[test]
    fn collapse_three_to_two() {
        assert_eq!(collapse_newline_runs("a\n\n\nb"), "a\n\nb");
    }

    #[test]
    fn collapse_six_to_two() {
        assert_eq!(collapse_newline_runs("a\n\n\n\n\n\nb"), "a\n\nb");
    }

    #[test]
    fn pass_two_unchanged() {
        assert_eq!(collapse_newline_runs("a\n\nb"), "a\n\nb");
    }

    #[test]
    fn pass_one_unchanged() {
        assert_eq!(collapse_newline_runs("a\nb"), "a\nb");
    }

    #[test]
    fn no_newlines_unchanged() {
        assert_eq!(collapse_newline_runs("hello world"), "hello world");
    }

    #[test]
    fn multiple_independent_runs() {
        assert_eq!(collapse_newline_runs("a\n\n\nb\n\n\n\nc"), "a\n\nb\n\nc");
    }

    #[test]
    fn detector_finds_three() {
        assert!(needs_newline_collapse("a\n\n\nb"));
    }

    #[test]
    fn detector_skips_two() {
        assert!(!needs_newline_collapse("a\n\nb"));
    }

    #[test]
    fn pep8_lrucache_collapses_to_single_blank() {
        // PEP-8 strict snippet: top-level class boundary uses \n\n\n.
        let pep8 = "from typing import Optional\n\n\nclass ListNode:\n    def __init__(self):\n        pass\n\n\nclass LRUCache:\n    pass\n";
        let collapsed = collapse_newline_runs(pep8);
        assert!(!collapsed.contains("\n\n\n"));
        assert!(collapsed.contains("Optional\n\nclass ListNode"));
        assert!(collapsed.contains("pass\n\nclass LRUCache"));
    }

    #[test]
    fn enabled_collapses_newline_runs() {
        // Enabled (the production default) → `\n{3,}` collapses to `\n\n`.
        let s = "a\n\n\nb";
        let out = normalize_prompt_with(s, true);
        assert!(matches!(out, std::borrow::Cow::Owned(_)));
        assert_eq!(out.as_ref(), "a\n\nb");
    }

    #[test]
    fn disabled_passes_through_borrowed() {
        // Opt-out (HIPFIRE_NORMALIZE_PROMPT=0 → enabled=false) → input untouched.
        let s = "a\n\n\nb";
        let out = normalize_prompt_with(s, false);
        assert!(matches!(out, std::borrow::Cow::Borrowed(_)));
        assert_eq!(out.as_ref(), "a\n\n\nb");
    }

    #[test]
    fn cow_borrowed_when_no_runs() {
        // Even enabled, no `\n{3,}` runs means no rewrite needed → Borrowed.
        let s = "a\n\nb"; // already single-blank
        let out = normalize_prompt_with(s, true);
        assert!(matches!(out, std::borrow::Cow::Borrowed(_)));
        assert_eq!(out.as_ref(), "a\n\nb");
    }

    // ---- normalize_line_endings ----

    #[test]
    fn line_endings_crlf_to_lf() {
        assert_eq!(normalize_line_endings("a\r\nb"), "a\nb");
    }

    #[test]
    fn line_endings_bare_cr_to_lf() {
        // Mac-classic line endings: bare \r between content.
        assert_eq!(normalize_line_endings("a\rb\rc"), "a\nb\nc");
    }

    #[test]
    fn line_endings_no_op_pure_lf() {
        assert_eq!(normalize_line_endings("a\nb\n\nc"), "a\nb\n\nc");
    }

    #[test]
    fn line_endings_mixed_crlf_and_lf() {
        // git-attributes mishap: some lines CRLF, some LF.
        assert_eq!(normalize_line_endings("a\r\nb\nc\r\nd"), "a\nb\nc\nd");
    }

    #[test]
    fn line_endings_lonely_cr_at_end() {
        assert_eq!(normalize_line_endings("a\r"), "a\n");
    }

    #[test]
    fn line_endings_preserves_multibyte_utf8() {
        // Regression: an earlier impl used `out.push(byte as char)`, which
        // re-encoded each UTF-8 byte as a separate codepoint and mangled
        // multi-byte sequences (e.g. NBSP 0xC2 0xA0 → orphan 0xC2 byte
        // surviving as `Â`). Make sure CRLF rewriting and arbitrary multi-byte
        // chars compose correctly.
        let nbsp_with_crlf = "Use\u{00A0}foo\r\nbar";
        let out = normalize_line_endings(nbsp_with_crlf);
        assert_eq!(out, "Use\u{00A0}foo\nbar");
        // NBSP must be exactly one char (2 UTF-8 bytes), not 2 chars.
        assert_eq!(out.chars().filter(|&c| c == '\u{00A0}').count(), 1);
        // Composed pipeline must end up with NBSP gone, CRLF gone.
        let composed = replace_nbsp_with_space(&out);
        assert_eq!(composed, "Use foo\nbar");
        assert!(!composed.as_bytes().contains(&0xC2));
    }

    #[test]
    fn line_endings_preserves_emoji() {
        // 4-byte UTF-8 sequence (🦀 = 0xF0 0x9F 0xA6 0x80) must survive.
        let s = "rust 🦀 \r\nis fast";
        assert_eq!(normalize_line_endings(s), "rust 🦀 \nis fast");
    }

    #[test]
    fn line_endings_detector() {
        assert!(needs_line_ending_normalize("a\r\nb"));
        assert!(needs_line_ending_normalize("a\rb"));
        assert!(!needs_line_ending_normalize("a\nb"));
        assert!(!needs_line_ending_normalize("plain text"));
    }

    // ---- replace_nbsp_with_space ----

    #[test]
    fn nbsp_replaced_with_space() {
        // PDF/word-processor copy-paste artifact: NBSP between words.
        let s = "hello\u{00A0}world";
        assert_eq!(replace_nbsp_with_space(s), "hello world");
    }

    #[test]
    fn nbsp_no_op_on_plain_ascii() {
        assert_eq!(replace_nbsp_with_space("hello world"), "hello world");
    }

    #[test]
    fn nbsp_detector() {
        assert!(needs_nbsp_replace("a\u{00A0}b"));
        assert!(!needs_nbsp_replace("a b"));
        // Other Latin-1 chars starting with 0xC2 must not false-positive.
        assert!(!needs_nbsp_replace("caf\u{00E9}")); // é = 0xC3 0xA9
        assert!(!needs_nbsp_replace("\u{00A2}")); // ¢ = 0xC2 0xA2
    }

    // ---- strip_trailing_line_ws ----

    #[test]
    fn strip_trailing_spaces_before_newline() {
        assert_eq!(strip_trailing_line_ws("a   \nb"), "a\nb");
    }

    #[test]
    fn strip_trailing_tabs_before_newline() {
        assert_eq!(strip_trailing_line_ws("a\t\t\nb"), "a\nb");
    }

    #[test]
    fn strip_trailing_mixed_ws_before_newline() {
        assert_eq!(strip_trailing_line_ws("a \t \t\nb"), "a\nb");
    }

    #[test]
    fn strip_preserves_eos_whitespace() {
        // Completion-style prompt — model is meant to continue from the trailing space.
        // We MUST NOT strip it.
        assert_eq!(
            strip_trailing_line_ws("def foo():\n    return "),
            "def foo():\n    return "
        );
    }

    #[test]
    fn strip_preserves_midline_whitespace() {
        // Spaces between words / leading indent stay.
        assert_eq!(
            strip_trailing_line_ws("    def foo():\n        return 1\n"),
            "    def foo():\n        return 1\n"
        );
    }

    #[test]
    fn strip_handles_multiple_lines() {
        let dirty = "line one   \nline two\t\nline three  \n";
        assert_eq!(
            strip_trailing_line_ws(dirty),
            "line one\nline two\nline three\n"
        );
    }

    #[test]
    fn strip_preserves_non_trailing_tabs() {
        // Non-trailing tabs MUST round-trip verbatim. Tab-indented Python,
        // Makefile recipes (tabs are syntactically required), and TSV data
        // would silently break if we downgraded tabs to spaces in
        // mid-line position.
        assert_eq!(strip_trailing_line_ws("a\tb"), "a\tb");
        assert_eq!(
            strip_trailing_line_ws("\tdef foo():\n\t\treturn 1\n"),
            "\tdef foo():\n\t\treturn 1\n"
        );
        // Mixed tab + space indentation also round-trips.
        assert_eq!(strip_trailing_line_ws("\t \tx = 1\n"), "\t \tx = 1\n");
        // Trailing tabs at end of line still get stripped.
        assert_eq!(strip_trailing_line_ws("a\tb\t\nc"), "a\tb\nc");
    }

    #[test]
    fn strip_blank_line_with_indent() {
        // Whitespace-only "blank" line between code blocks — strip the indent.
        assert_eq!(strip_trailing_line_ws("a\n    \nb"), "a\n\nb");
    }

    #[test]
    fn strip_detector() {
        assert!(needs_trailing_ws_strip("a \nb"));
        assert!(needs_trailing_ws_strip("a\t\nb"));
        assert!(!needs_trailing_ws_strip("a\nb"));
        // EOS whitespace alone does not trigger.
        assert!(!needs_trailing_ws_strip("a "));
        assert!(!needs_trailing_ws_strip("a\nb "));
    }

    // ---- composition through maybe_normalize_prompt ----

    #[test]
    fn pipeline_crlf_and_trailing_ws() {
        // Windows-pasted snippet with trailing whitespace.
        let s = "def foo():   \r\n    return 1   \r\n";
        let out = normalize_prompt_with(s, true);
        assert_eq!(out.as_ref(), "def foo():\n    return 1\n");
    }

    #[test]
    fn pipeline_blank_line_indent_then_collapse() {
        // Indented blank line between top-level defs:
        //   "a\n    \n\nb" — line 2 is whitespace-only, lines 2-3 form a `\n\n\n`
        //   run after stripping. Collapse should reduce to `\n\n`.
        let s = "a\n    \n\nb";
        let out = normalize_prompt_with(s, true);
        assert_eq!(out.as_ref(), "a\n\nb");
    }

    #[test]
    fn pipeline_nbsp_in_prose() {
        let s = "Use\u{00A0}foo()\u{00A0}for\u{00A0}this.";
        let out = normalize_prompt_with(s, true);
        assert_eq!(out.as_ref(), "Use foo() for this.");
    }

    #[test]
    fn pipeline_clean_input_is_borrowed() {
        // No CRLF, no NBSP, no trailing ws, no \n{3,} — must stay Borrowed.
        let s = "Plain prompt.\nSecond line.\n\nThird paragraph.\n";
        let out = normalize_prompt_with(s, true);
        assert!(matches!(out, std::borrow::Cow::Borrowed(_)));
        assert_eq!(out.as_ref(), s);
    }

    #[test]
    fn pipeline_explicit_opt_out_skips_all_rules() {
        // Opt-out (enabled=false) must skip CRLF/NBSP/trailing-ws too, not just
        // newline collapse.
        let s = "a\r\nb\u{00A0}c   \nd\n\n\ne";
        let out = normalize_prompt_with(s, false);
        assert!(matches!(out, std::borrow::Cow::Borrowed(_)));
        assert_eq!(out.as_ref(), s);
    }
}

#[cfg(test)]
mod vision_frame_atomic_tests {
    use super::*;

    /// A Surya-ocr-2.5-shaped vocab: WordLevel-style single-char pieces plus
    /// short non-special added tokens that end in `<` (`.<`, `:<`, `><`), and
    /// the special vision frame. Matched leftmost-first (HF `tokenizers`
    /// gives the same ids for the real checkpoint), text glued to the frame
    /// would swallow its `<` and the image slot would vanish.
    fn surya_like() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, c) in [
            "H", "T", "M", "L", ".", ":", "o", "k", "O", "K", "<", ">", "|", " ",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*c).to_owned(), serde_json::json!(100 + i));
        }
        let tok = serde_json::json!({
            "model": { "type": "BPE", "vocab": vocab, "merges": [] },
            "added_tokens": [
                {"id": 1, "content": "<|im_start|>", "special": true},
                {"id": 2, "content": "<|im_end|>", "special": true},
                {"id": 9, "content": "<|vision_start|>", "special": true},
                {"id": 10, "content": "<|vision_end|>", "special": true},
                {"id": 11, "content": "<|image_pad|>", "special": true},
                {"id": 50, "content": ".<", "special": false},
                {"id": 51, "content": ":<", "special": false},
                {"id": 52, "content": "><", "special": false}
            ]
        })
        .to_string();
        Tokenizer::from_hf_json(&tok).expect("tokenizer parses")
    }

    #[test]
    fn text_glued_to_the_vision_frame_keeps_the_image_pad() {
        let t = surya_like();
        for text in [
            "HTML.<|vision_start|><|image_pad|><|vision_end|>",
            "Look:<|vision_start|><|image_pad|><|vision_end|>OK",
            "<|im_start|>HTML.<|vision_start|><|image_pad|><|vision_end|><|im_end|>",
        ] {
            let ids = t.encode(text);
            let frame = [9u32, 11, 10];
            assert!(
                ids.windows(3).any(|w| w == frame),
                "{text:?} must keep the vision frame atomic: {ids:?}"
            );
        }
    }

    /// Outside the vision frame nothing changes: an added token that is not
    /// adjacent to a frame token still matches leftmost-first (the
    /// checkpoint's own `.<|im_end|>` pieces, as HF encodes them).
    #[test]
    fn added_tokens_away_from_the_frame_keep_their_encoding() {
        let t = surya_like();
        assert_eq!(t.encode("HTML.<|im_end|>")[4], 50, "`.<` still matches");
        let glued = t.encode("HTML. <|vision_start|><|image_pad|><|vision_end|>");
        assert_eq!(&glued[glued.len() - 3..], &[9, 11, 10]);
    }
}

#[cfg(test)]
mod sp_dummy_prefix_tests {
    //! Config-driven SP dummy-prefix coverage (gemma4 first-word bug,
    //! 2026-06-09). The unconditional `▁` prefix in `encode_sentencepiece`
    //! shifted the FIRST word of every raw prompt on models whose
    //! tokenizer.json has a no-dummy-prefix normalizer: gemma4 12B encoded
    //! "The capital of France is" as [2, 669 ("▁The"), …] vs the HF ground
    //! truth [2, 818 ("The"), …] — a one-token divergence that made short
    //! raw prompts OOD (garbage replies on hiptrx). All expected ids below
    //! are REAL google/gemma-4-12B-it ids, snapshotted from the hiptrx
    //! model's tokenizer.json and cross-checked against HF `tokenizers`
    //! 0.22.2 (`Tokenizer.encode`, 2026-06-09).

    use super::*;

    /// Minimal gemma4-12B HFQ-metadata fixture: real token ids, real
    /// normalizer shape (bare `Replace(" "→"▁")`, NO Prepend), real
    /// `Split(MergedWithPrevious)` pre_tokenizer, real special-token ids.
    /// The ▁-variants (669 "▁The", 3305 "▁thought", 2430 "▁user") are
    /// deliberately included so the pre-fix encoder's output is
    /// representable — the regression would resurface as 669/3305/2430
    /// instead of silently degrading to char fallback.
    fn gemma4_fixture_metadata() -> String {
        let tok_json = serde_json::json!({
            "normalizer": {
                "type": "Replace",
                "pattern": {"String": " "},
                "content": "▁"
            },
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"String": " "},
                "behavior": "MergedWithPrevious",
                "invert": false
            },
            "model": {
                "type": "BPE",
                "vocab": {
                    "The": 818,
                    "▁The": 669,
                    "▁capital": 5279,
                    "▁of": 529,
                    "▁France": 7001,
                    "▁is": 563,
                    "thought": 45518,
                    "▁thought": 3305,
                    "user": 2364,
                    "▁user": 2430,
                    "model": 4368,
                    "\n": 107
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true},
                {"id": 1, "content": "<eos>", "special": true},
                {"id": 2, "content": "<bos>", "special": true},
                {"id": 3, "content": "<unk>", "special": true},
                {"id": 100, "content": "<|channel>", "special": true},
                {"id": 101, "content": "<channel|>", "special": true},
                {"id": 105, "content": "<|turn>", "special": true},
                {"id": 106, "content": "<turn|>", "special": true}
            ]
        });
        serde_json::json!({
            "tokenizer": tok_json.to_string(),
            "generation_config": {"bos_token_id": 2, "eos_token_id": 1}
        })
        .to_string()
    }

    #[test]
    fn gemma4_no_dummy_prefix_first_word_matches_hf() {
        let t = Tokenizer::from_hfq_metadata(&gemma4_fixture_metadata()).expect("fixture parses");
        assert_eq!(t.bos_id, 2, "generation_config bos override");
        let mut ids = vec![t.bos_id];
        ids.extend(t.encode("The capital of France is"));
        assert_eq!(ids, vec![2, 818, 5279, 529, 7001, 563]);
    }

    #[test]
    fn gemma4_chat_tail_thought_channel_matches_hf() {
        let t = Tokenizer::from_hfq_metadata(&gemma4_fixture_metadata()).expect("fixture parses");
        assert_eq!(
            t.encode("<|channel>thought\n<channel|>The capital of France is"),
            vec![100, 45518, 107, 101, 818, 5279, 529, 7001, 563],
        );
    }

    /// Qwen ChatML vocab: `<|endoftext|>` (2), `<|im_start|>` (3), `<|im_end|>` (4).
    fn chatml_tok_json() -> String {
        serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {"<unk>": 0, "h": 5, "i": 6, "\u{2581}": 7},
                "merges": []
            },
            "added_tokens": [
                {"id": 2, "content": "<|endoftext|>", "special": true},
                {"id": 3, "content": "<|im_start|>", "special": true},
                {"id": 4, "content": "<|im_end|>", "special": true}
            ]
        })
        .to_string()
    }

    #[test]
    fn generation_config_eos_keeps_chatml_im_end_terminator() {
        // chandra-ocr-2 ships exactly this: generation_config pins eos to
        // `<|endoftext|>` while the model emits `<|im_end|>` at turn ends.
        // The engine's only stop check is `is_terminator`, so losing
        // `<|im_end|>` here decodes every turn to `max_tokens`.
        let meta = serde_json::json!({
            "architecture": "qwen3_5",
            "tokenizer": chatml_tok_json(),
            "generation_config": {"eos_token_id": 2}
        })
        .to_string();
        let t = Tokenizer::from_hfq_metadata(&meta).expect("meta parses");
        assert_eq!(t.eos_id, 2, "generation_config eos stays authoritative");
        assert!(t.is_terminator(2));
        assert!(t.is_terminator(4), "<|im_end|> must terminate generation");
        assert!(!t.is_terminator(3), "<|im_start|> is not a terminator");
    }

    #[test]
    fn without_generation_config_im_end_is_eos_and_endoftext_auxiliary() {
        let meta = serde_json::json!({
            "architecture": "qwen3_5",
            "tokenizer": chatml_tok_json()
        })
        .to_string();
        let t = Tokenizer::from_hfq_metadata(&meta).expect("meta parses");
        assert_eq!(t.eos_id, 4);
        assert!(t.is_terminator(4));
        assert!(t.is_terminator(2));
    }

    /// The GGUF-side metadata branch (`gguf_meta.tokenizer.ggml.*`) takes the
    /// same repair: ggml pins eos to `<|endoftext|>` and resolves no auxiliary
    /// terminator when it equals eos, so `<|im_end|>` has to come back or every
    /// ChatML turn on a GGUF-converted model decodes to `max_tokens`.
    #[test]
    fn gguf_meta_branch_keeps_chatml_im_end_terminator() {
        let meta = serde_json::json!({
            "gguf_meta": {
                "tokenizer.ggml.model": "llama",
                "tokenizer.ggml.tokens": [
                    "<unk>", "<s>", "</s>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"
                ],
                "tokenizer.ggml.eos_token_id": 3,
                "tokenizer.ggml.bos_token_id": 1
            }
        })
        .to_string();
        let t = Tokenizer::from_hfq_metadata(&meta).expect("meta parses");
        assert_eq!(t.eos_id, 3, "ggml eos stays authoritative");
        assert!(t.is_terminator(3));
        assert!(
            t.is_terminator(5),
            "<|im_end|> must terminate generation on the gguf branch too"
        );
        assert!(!t.is_terminator(4), "<|im_start|> is not a terminator");
    }

    /// A loader-resolved second terminator is never displaced. Here
    /// `generation_config` pins eos to `<|eot_id|>` (5) while
    /// `from_hf_json` resolved `<|endoftext|>` (2) as the auxiliary slot and
    /// `<|im_end|>` (4) is present but distinct from both: the repair must
    /// leave `eot_id` at 2 rather than overwrite it with 4.
    #[test]
    fn a_real_second_terminator_is_not_displaced_by_im_end() {
        let tok = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {"<unk>": 0, "h": 6, "i": 7, "\u{2581}": 8},
                "merges": []
            },
            "added_tokens": [
                {"id": 2, "content": "<|endoftext|>", "special": true},
                {"id": 3, "content": "<|im_start|>", "special": true},
                {"id": 4, "content": "<|im_end|>", "special": true},
                {"id": 5, "content": "<|eot_id|>", "special": true}
            ]
        })
        .to_string();
        let meta = serde_json::json!({
            "architecture": "qwen3_5",
            "tokenizer": tok,
            "generation_config": {"eos_token_id": 5}
        })
        .to_string();
        let t = Tokenizer::from_hfq_metadata(&meta).expect("meta parses");
        assert_eq!(t.eos_id, 5);
        assert_eq!(t.eot_id, Some(2), "the resolved second terminator is kept");
        assert!(t.is_terminator(5));
        assert!(t.is_terminator(2));
    }

    #[test]
    fn llama_style_prepend_normalizer_keeps_dummy_prefix() {
        let tok_json = serde_json::json!({
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "Prepend", "prepend": "▁"},
                    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": {"▁The": 10, "The": 11, "▁capital": 12},
                "merges": []
            },
            "added_tokens": []
        });
        let t = Tokenizer::from_hf_json(&tok_json.to_string()).expect("parses");
        assert_eq!(t.encode("The capital"), vec![10, 12]);
    }

    #[test]
    fn detection_signals() {
        use serde_json::json;
        assert!(!sp_dummy_prefix_from_hf_json(&json!({
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious"}
        })));
        // Empty tokenizer.json declares neither stage — same class as the
        // null/null case below: historic LLaMA default (prepend).
        assert!(sp_dummy_prefix_from_hf_json(&json!({})));
        // Neither stage declared -> historic LLaMA default (prepend). Changing
        // this to false would silently re-tokenize every existing SP model.
        assert!(sp_dummy_prefix_from_hf_json(
            &json!({"normalizer": null, "pre_tokenizer": null})
        ));
        // Gemma 4 shape: a normalizer IS declared but does not prepend.
        assert!(!sp_dummy_prefix_from_hf_json(&json!({
            "normalizer": {"type": "Replace"},
            "pre_tokenizer": null
        })));
        assert!(sp_dummy_prefix_from_hf_json(&json!({
            "normalizer": {"type": "Prepend", "prepend": "▁"}
        })));
        for (scheme, want) in [("always", true), ("first", true), ("never", false)] {
            assert_eq!(
                sp_dummy_prefix_from_hf_json(&json!({
                    "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": scheme}
                })),
                want,
                "Metaspace prepend_scheme={scheme}",
            );
        }
        assert!(sp_dummy_prefix_from_hf_json(&json!({
            "normalizer": {"type": "Precompiled", "precompiled_charsmap": ""},
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true}
        })));
        assert!(sp_dummy_prefix_from_hf_json(&json!({
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"}
        })));
        assert!(!sp_dummy_prefix_from_hf_json(&json!({
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": false}
        })));
        assert!(sp_dummy_prefix_from_hf_json(&json!({
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"String": " "}},
                {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"}
            ]}
        })));
    }

    #[test]
    fn gguf_add_space_prefix_default_on_and_explicit_off() {
        use serde_json::json;
        let meta = json!({
            "tokenizer.ggml.tokens": ["▁hello", "▁world", "hello"],
            "tokenizer.ggml.model": "llama"
        });
        let t = Tokenizer::from_gguf_meta_json(&meta).expect("parses");
        assert_eq!(t.encode("hello"), vec![0], "default: dummy prefix ON");
        let meta = json!({
            "tokenizer.ggml.tokens": ["▁hello", "▁world", "hello"],
            "tokenizer.ggml.model": "llama",
            "tokenizer.ggml.add_space_prefix": false
        });
        let t = Tokenizer::from_gguf_meta_json(&meta).expect("parses");
        assert_eq!(t.encode("hello"), vec![2], "explicit off: no prefix");
    }
}

#[cfg(test)]
mod lfm2_bos_tests {
    //! Behavioral coverage for LFM2/lfm2_moe `add_bos` resolution in
    //! `from_hfq_metadata` and the encode-time single-BOS guard.
    use super::*;
    use serde_json::json;

    /// Smallest HF tokenizer.json that `from_hf_json` accepts and that can
    /// encode ASCII via the SentencePiece path (no `Ġ` → non-GPT2).
    fn minimal_tok_json() -> String {
        json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "h": 3,
                    "i": 4,
                    "\u{2581}": 5
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "<|startoftext|>", "special": true},
                {"id": 2, "content": "<|endoftext|>", "special": true}
            ]
        })
        .to_string()
    }

    fn lfm_meta(add_bos_token: Option<bool>) -> String {
        let mut root = json!({
            "architecture": "lfm2",
            "tokenizer": minimal_tok_json(),
            "generation_config": {
                "bos_token_id": 1,
                "eos_token_id": 2
            },
            "tokenizer_config": {}
        });
        if let Some(ab) = add_bos_token {
            root["tokenizer_config"]["add_bos_token"] = json!(ab);
        }
        root.to_string()
    }

    #[test]
    fn multi_eos_array_stops_on_every_id_and_replaces_foreign_heuristic() {
        // Llama-3.x shape: generation_config lists several eos ids, none of
        // them the vocab heuristic's pick; tokenizer_config names the primary.
        let meta = json!({
            "tokenizer": minimal_tok_json(),
            "generation_config": {"eos_token_id": [3, 4]},
            "tokenizer_config": {"eos_token": "i"}
        })
        .to_string();
        let tok = Tokenizer::from_hfq_metadata(&meta).expect("meta");
        assert_eq!(tok.eos_id, 4);
        assert!(tok.is_terminator(3) && tok.is_terminator(4));
        assert!(!tok.is_terminator(2), "heuristic eos outside the list");
    }

    #[test]
    fn lfm2_absent_add_bos_defaults_true_and_prepends_once() {
        let tok = Tokenizer::from_hfq_metadata(&lfm_meta(None)).expect("meta");
        assert!(
            tok.add_bos,
            "absent add_bos_token must default true for lfm2"
        );
        assert_eq!(tok.bos_id, 1);
        let ids = tok.encode("hi");
        assert_eq!(
            ids.first().copied(),
            Some(1),
            "raw text must begin with bos_id"
        );
        assert_eq!(
            ids.iter().filter(|&&id| id == 1).count(),
            1,
            "exactly one leading bos_id"
        );
    }

    #[test]
    fn lfm2_explicit_false_is_authoritative() {
        let tok = Tokenizer::from_hfq_metadata(&lfm_meta(Some(false))).expect("meta");
        assert!(
            !tok.add_bos,
            "explicit add_bos_token=false must not be overwritten by LFM default"
        );
        let ids = tok.encode("hi");
        assert_ne!(
            ids.first().copied(),
            Some(tok.bos_id),
            "must not prepend bos when add_bos is false"
        );
    }

    #[test]
    fn lfm2_jinja_bos_literal_not_double_prepended() {
        let tok = Tokenizer::from_hfq_metadata(&lfm_meta(None)).expect("meta");
        assert!(tok.add_bos);
        // Jinja chat path already emits the BOS vocabulary string.
        let ids = tok.encode("<|startoftext|>hi");
        assert_eq!(ids.first().copied(), Some(tok.bos_id));
        assert_eq!(
            ids.iter().take_while(|&&id| id == tok.bos_id).count(),
            1,
            "must not double-prepend when text already starts with BOS literal"
        );
    }
}

#[cfg(test)]
mod token_bytes_tests {
    //! Tests for the byte-exact `token_bytes` API (spec §7 G2).
    //!
    //! The key property: `token_bytes(id)` returns the RAW bytes via
    //! `decode_bytes`, while `decode(&[id])` runs `from_utf8_lossy` which
    //! replaces incomplete UTF-8 with U+FFFD. For byte-fallback tokens
    //! (e.g. SentencePiece `<0xE4>`), these two paths MUST diverge —
    //! `token_bytes` gives `[0xE4]`, `decode` gives `"\u{FFFD}"`.

    use super::*;
    use serde_json::json;

    /// Build a SentencePiece-mode meta JSON with byte-fallback tokens.
    fn sp_meta_bytes(tokens: &[&str]) -> serde_json::Value {
        json!({
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.merges": [],
            "tokenizer.ggml.model": "llama",
        })
    }

    #[test]
    fn token_bytes_returns_raw_bytes_for_ascii() {
        // Simple ASCII tokens: token_bytes matches decode.
        let meta = sp_meta_bytes(&["hello", "world"]);
        let tok = Tokenizer::from_gguf_meta_json(&meta).expect("sp meta");
        assert_eq!(tok.token_bytes(0), b"hello");
        assert_eq!(tok.token_bytes(1), b"world");
        assert_eq!(tok.decode(&[0]), "hello");
        assert_eq!(tok.decode(&[1]), "world");
    }

    #[test]
    fn token_bytes_diverges_from_decode_on_byte_fallback() {
        // SentencePiece byte-fallback tokens for CJK 中 (UTF-8: E4 B8 AD).
        // Each individual token is an incomplete UTF-8 sequence:
        //   <0xE4> → raw byte 0xE4 (start of 3-byte sequence)
        //   <0xB8> → raw byte 0xB8 (continuation byte)
        //   <0xAD> → raw byte 0xAD (continuation byte)
        //
        // decode(&[id]) runs from_utf8_lossy → U+FFFD for each.
        // token_bytes(id) → the raw single byte.
        let meta = sp_meta_bytes(&["<0xE4>", "<0xB8>", "<0xAD>"]);
        let tok = Tokenizer::from_gguf_meta_json(&meta).expect("sp meta");

        // token_bytes returns the raw bytes — distinct for each id.
        assert_eq!(tok.token_bytes(0), &[0xE4]);
        assert_eq!(tok.token_bytes(1), &[0xB8]);
        assert_eq!(tok.token_bytes(2), &[0xAD]);

        // decode returns U+FFFD for each — the lossy path collapses them.
        let d0 = tok.decode(&[0]);
        let d1 = tok.decode(&[1]);
        let d2 = tok.decode(&[2]);
        assert_eq!(d0, "\u{FFFD}");
        assert_eq!(d1, "\u{FFFD}");
        assert_eq!(d2, "\u{FFFD}");

        // The two paths diverge: raw bytes are distinct, lossy strings are identical.
        assert_ne!(tok.token_bytes(0), tok.token_bytes(1));
        assert_ne!(tok.token_bytes(1), tok.token_bytes(2));
        assert_eq!(d0, d1, "lossy decode collapses distinct bytes to U+FFFD");
        assert_eq!(d1, d2, "lossy decode collapses distinct bytes to U+FFFD");
    }

    #[test]
    fn token_bytes_reassembles_multi_byte_across_ids() {
        // When all three byte-fallback tokens are decoded together,
        // decode_bytes reassembles the full UTF-8 sequence for 中.
        let meta = sp_meta_bytes(&["<0xE4>", "<0xB8>", "<0xAD>"]);
        let tok = Tokenizer::from_gguf_meta_json(&meta).expect("sp meta");

        // Individual raw bytes:
        assert_eq!(tok.token_bytes(0), &[0xE4]);
        assert_eq!(tok.token_bytes(1), &[0xB8]);
        assert_eq!(tok.token_bytes(2), &[0xAD]);

        // decode_bytes of all three → the full character 中.
        let reassembled = tok.decode_bytes(&[0, 1, 2]);
        assert_eq!(reassembled, "中".as_bytes());

        // decode of all three → the string "中" (valid UTF-8, no lossy replacement).
        assert_eq!(tok.decode(&[0, 1, 2]), "中");
    }

    #[test]
    fn token_bytes_out_of_range_returns_empty() {
        let meta = sp_meta_bytes(&["a"]);
        let tok = Tokenizer::from_gguf_meta_json(&meta).expect("sp meta");
        assert_eq!(tok.token_bytes(999), &[] as &[u8]);
    }

    #[test]
    fn token_bytes_cached_across_calls() {
        // The cache is built once; repeated calls return the same slice.
        let meta = sp_meta_bytes(&["test"]);
        let tok = Tokenizer::from_gguf_meta_json(&meta).expect("sp meta");
        let b1 = tok.token_bytes(0);
        let b2 = tok.token_bytes(0);
        // Same pointer (cached).
        assert!(std::ptr::eq(b1, b2));
    }
}

#[cfg(test)]
mod cache_identity_digest_tests {
    use super::*;

    fn sp_meta(vocab: &[&str]) -> serde_json::Value {
        serde_json::json!({
            "tokenizer.ggml.tokens": vocab,
            "tokenizer.ggml.merges": [],
            "tokenizer.ggml.model": "llama",
        })
    }

    #[test]
    fn vocab_digest_changes_when_vocab_changes() {
        let a = Tokenizer::from_gguf_meta_json(&sp_meta(&["a", "b"])).expect("a");
        let b = Tokenizer::from_gguf_meta_json(&sp_meta(&["a", "c"])).expect("b");
        assert_ne!(a.vocab_digest(), b.vocab_digest());
        assert_eq!(a.vocab_digest(), a.vocab_digest());
    }

    #[test]
    fn config_digest_stable_for_same_tokenizer() {
        let t = Tokenizer::from_gguf_meta_json(&sp_meta(&["hello"])).expect("t");
        assert_eq!(t.config_digest(), t.config_digest());
        assert_eq!(t.vocab_digest().len(), 32);
        assert_eq!(t.config_digest().len(), 32);
    }
}

#[cfg(test)]
mod nfc_exactness_tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::borrow::Cow;
    use std::cell::Cell;
    use unicode_normalization_alignments::{is_nfc, UnicodeNormalization};

    thread_local! {
        static ALLOCS: Cell<usize> = const { Cell::new(0) };
    }

    /// Counts allocations per thread so a test only sees its own.
    struct CountingAlloc;

    // SAFETY: delegates every operation to `System`; only bumps a
    // const-initialized thread-local counter (no allocation, no destructor).
    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            System.alloc(layout)
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            System.alloc_zeroed(layout)
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            System.realloc(ptr, layout, new_size)
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            System.dealloc(ptr, layout)
        }
    }

    #[global_allocator]
    static GLOBAL: CountingAlloc = CountingAlloc;

    fn allocs_during<R>(f: impl FnOnce() -> R) -> (R, usize) {
        let before = ALLOCS.with(|c| c.get());
        let r = f();
        (r, ALLOCS.with(|c| c.get()) - before)
    }

    /// HF's NFC: `text.nfc()` collected, always owned.
    fn hf_nfc(text: &str) -> String {
        text.nfc().map(|(c, _)| c).collect()
    }

    #[test]
    fn hf_nfc_tables_are_unicode_9() {
        assert_eq!(unicode_normalization_alignments::UNICODE_VERSION, (9, 0, 0));
    }

    #[test]
    fn post_unicode9_marks_are_untouched_like_hf() {
        // U+089B (Unicode 14) and U+1DF7 (Unicode 10) are unassigned in
        // Unicode 9: class 0, never reordered. ICU (newer data) reorders
        // both pairs; HF keeps them.
        for s in ["\u{0302}\u{089B}", "\u{065D}\u{1DF7}"] {
            assert_eq!(hf_nfc(s), s);
            let out = nfc_normalize(s);
            assert!(matches!(out, Cow::Borrowed(_)), "{s:?} must stay borrowed");
            assert_eq!(out, s);
        }
    }

    #[test]
    fn common_composition_ordering_and_hangul() {
        let out = nfc_normalize("e\u{0301}");
        assert!(matches!(out, Cow::Owned(_)));
        assert_eq!(out, "\u{00E9}");
        assert!(matches!(nfc_normalize("\u{00E9}"), Cow::Borrowed(_)));
        assert!(matches!(nfc_normalize("plain ascii"), Cow::Borrowed(_)));

        // Canonical reordering (U+0301 ccc 230 after U+0323 ccc 220), then
        // composition of the unblocked mark: a + U+0301 + U+0323 → ạ U+0301.
        assert_eq!(nfc_normalize("a\u{0301}\u{0323}"), "\u{1EA1}\u{0301}");
        assert_eq!(nfc_normalize("a\u{0323}\u{0301}"), "\u{1EA1}\u{0301}");
        assert!(matches!(
            nfc_normalize("\u{1EA1}\u{0301}"),
            Cow::Borrowed(_)
        ));

        // Hangul L V T and LV T compose; the syllable stays borrowed.
        assert_eq!(nfc_normalize("\u{1112}\u{1161}\u{11AB}"), "\u{D55C}");
        assert_eq!(nfc_normalize("\u{D558}\u{11AB}"), "\u{D55C}");
        assert!(matches!(nfc_normalize("\u{D55C}"), Cow::Borrowed(_)));

        // Precomposed starter hides its marks: ớ + U+0323 reorders into the
        // decomposition (→ ợ U+0301), so it must NOT be reported as NFC.
        let tricky = "\u{1EDB}\u{0323}";
        let out = nfc_normalize(tricky);
        assert!(matches!(out, Cow::Owned(_)));
        assert_eq!(out, hf_nfc(tricky));
        assert_ne!(out, tricky);
    }

    #[test]
    fn long_normalized_combining_sequence_borrows_without_allocating() {
        // 'a' + 40 × U+0346 (ccc 230, does not compose) + U+0301 (QC Maybe,
        // blocked by the equal-class marks): already NFC, takes the Maybe
        // path, and far exceeds the library iterator's 4-slot inline buffer.
        let mut s = String::from("a");
        for _ in 0..40 {
            s.push('\u{0346}');
        }
        s.push('\u{0301}');
        assert_eq!(
            unicode_normalization_alignments::is_nfc_quick(s.chars()),
            unicode_normalization_alignments::IsNormalized::Maybe
        );
        assert_eq!(hf_nfc(&s), s);

        let (borrowed, n) = allocs_during(|| matches!(nfc_normalize(&s), Cow::Borrowed(_)));
        assert!(borrowed, "already-NFC long combining run must borrow");
        assert_eq!(n, 0, "borrowed NFC fast path allocated");

        // Why the library checker is not used: on the same input it
        // allocates (SmallVec spill) while ours does not.
        let (lib_ok, lib_allocs) = allocs_during(|| is_nfc(&s));
        assert!(lib_ok);
        assert!(
            lib_allocs > 0,
            "library is_nfc expected to spill on long runs"
        );
    }

    #[test]
    fn matches_hf_on_generated_mixed_text() {
        // Pool: ASCII/precomposed starters, marks of several classes (some
        // composing, some not), Hangul jamo/syllables, Indic composing
        // pairs, QC=No chars, and post-Unicode-9 code points.
        const POOL: &[char] = &[
            'a', 'e', 'o', 'c', 's', 'x', '\u{00E7}', '\u{1EB7}', '\u{1EDB}', '\u{1E69}',
            '\u{1EA1}', '\u{01A1}', '\u{0301}', '\u{0302}', '\u{0307}', '\u{0316}', '\u{031B}',
            '\u{0323}', '\u{0327}', '\u{0328}', '\u{0346}', '\u{0344}', '\u{1100}', '\u{1161}',
            '\u{11A8}', '\u{AC00}', '\u{AC01}', '\u{0B47}', '\u{0B3E}', '\u{0958}', '\u{065D}',
            '\u{089B}', '\u{1DF7}',
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20_000 {
            let len = 1 + (next() % 8) as usize;
            let s: String = (0..len)
                .map(|_| POOL[(next() % POOL.len() as u64) as usize])
                .collect();
            let reference = hf_nfc(&s);
            let out = nfc_normalize(&s);
            assert_eq!(out, reference, "output differs for {s:?}");
            if matches!(out, Cow::Borrowed(_)) {
                assert_eq!(reference, s, "borrowed but not NFC: {s:?}");
            }
            // Never claims NFC where the library's authoritative check
            // disagrees.
            if is_nfc_no_alloc(&s) {
                assert!(is_nfc(&s), "no-alloc check accepted non-NFC {s:?}");
            }
        }
    }
}

#[cfg(test)]
mod raon_pretok_tests {
    use super::*;
    use serde_json::json;

    const PARITY: &str = include_str!("../tests/fixtures/raon_tokenizer/parity.json");

    fn splitter() -> PretokSplitter {
        PretokSplitter::compile(RAON_PRETOK_PATTERN).expect("exact Raon pattern compiles")
    }

    fn pieces(s: &PretokSplitter, text: &str) -> Vec<String> {
        // HF runs the Split stage on the NFC-normalized text.
        let text = nfc_normalize(text);
        let mut out = Vec::new();
        s.split(&text, &mut out);
        out.into_iter().map(str::to_owned).collect()
    }

    fn v(p: &[&str]) -> Vec<String> {
        p.iter().map(|s| s.to_string()).collect()
    }

    /// Piece-level expectations hardcoded from HF `Split.pre_tokenize_str`
    /// (tokenizers 0.23.3) on the official pattern.
    #[test]
    fn raon_pretok_hardcoded_pieces() {
        let s = splitter();
        assert_eq!(
            pieces(&s, "Hello World foo bar  baz"),
            v(&["Hello World foo bar", " ", " baz"])
        );
        assert_eq!(
            pieces(&s, "1 12 123 1234 12345 123456 1234567"),
            v(&[
                "1", " ", "12", " ", "123", " ", "1", "234", " ", "12", "345", " ", "123", "456",
                " ", "1", "234", "567"
            ])
        );
        assert_eq!(
            pieces(&s, "x_1234 1234_5678 a1b22c333"),
            v(&[
                "x", "_", "1", "234", " ", "1", "234", "_", "5", "678", " a", "1", "b", "22", "c",
                "333"
            ])
        );
        assert_eq!(
            pieces(
                &s,
                "\u{4e00}\u{9fa5}\u{9fa6}\u{9fff}\u{3400} \u{6f22}\u{5b57}"
            ),
            v(&[
                "\u{4e00}\u{9fa5}",
                "\u{9fa6}\u{9fff}\u{3400}",
                " \u{6f22}\u{5b57}"
            ])
        );
        assert_eq!(
            pieces(&s, "hello世界안녕こんにちはworld123세계"),
            v(&[
                "hello",
                "世界",
                "안녕",
                "こんにちは",
                "world",
                "123",
                "세계"
            ])
        );
        assert_eq!(
            pieces(&s, "line with trailing   \nnext line  \n\n  indent\n   "),
            v(&[
                "line with trailing",
                "   \n",
                "next line",
                "  \n\n",
                " ",
                " indent",
                "\n",
                "   "
            ])
        );
        assert_eq!(
            pieces(&s, "a\r\nb\r\n\r\nc\r\n  d\r"),
            v(&["a", "\r\n", "b", "\r\n\r\n", "c", "\r\n", " ", " d", "\r"])
        );
        assert_eq!(
            pieces(&s, "a\tb\t\tc\u{a0}d\u{a0}\u{a0}e \u{a0}f\t \tg"),
            v(&[
                "a", "\t", "b", "\t", "\t", "c", "\u{a0}", "d", "\u{a0}", "\u{a0}", "e", " ",
                "\u{a0}", "f", "\t ", "\t", "g"
            ])
        );
        // Combining mark after a space is not a letter-word start.
        assert_eq!(
            pieces(&s, "caf\u{e9} \u{301}x"),
            v(&["caf\u{e9}", " \u{301}", "x"])
        );
        // Superscripts / Arabic-Indic / fullwidth are \p{N}, grouped right-aligned.
        assert_eq!(
            pieces(&s, "\u{661}\u{662}\u{663}\u{664}\u{665} \u{ff11}\u{ff12}\u{ff13}\u{ff14} x\u{b2}\u{b3}\u{b9}"),
            v(&["\u{661}\u{662}", "\u{663}\u{664}\u{665}", " ", "\u{ff11}", "\u{ff12}\u{ff13}\u{ff14}", " x", "\u{b2}\u{b3}\u{b9}"])
        );
        assert_eq!(pieces(&s, ""), Vec::<String>::new());
    }

    /// Every fixture case's HF Split pieces are reproduced by the splitter
    /// alone (no tokenizer.json needed).
    #[test]
    fn raon_pretok_fixture_pieces_match_hf() {
        let s = splitter();
        let fx: serde_json::Value = serde_json::from_str(PARITY).unwrap();
        let cases = fx["cases"].as_array().unwrap();
        assert!(cases.len() >= 25);
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: Vec<String> = c["pieces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap().to_owned())
                .collect();
            assert_eq!(pieces(&s, text), want, "case {}", c["name"]);
        }
    }

    fn split_node(pattern: &str, behavior: &str, invert: bool) -> serde_json::Value {
        json!({"type":"Split","pattern":{"Regex":pattern},"behavior":behavior,"invert":invert})
    }

    #[test]
    fn raon_pretok_selected_and_refused() {
        let ok = pretokenizer_from_hf_json(&json!({"type":"Sequence","pretokenizers":[
            split_node(RAON_PRETOK_PATTERN, "Isolated", false),
            {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
        ]}))
        .unwrap()
        .expect("raon splitter selected");
        assert!(ok.splitters[0].number_groups.is_some());
        // Wrong behavior/invert with the Raon pattern: load error, not fallback.
        for (b, inv) in [("Removed", true), ("Isolated", true), ("Removed", false)] {
            let e = pretokenizer_from_hf_json(&split_node(RAON_PRETOK_PATTERN, b, inv));
            assert!(
                matches!(e, Err(TokenizerError::UnsupportedPreTokenizer { .. })),
                "{b} {inv}"
            );
        }
        // Modified CJK-class pattern (not the exact literal): error.
        let altered = RAON_PRETOK_PATTERN.replace(
            "[^\\s\\p{L}\\p{N}]+[\\r\\n/]*",
            "[^\\s\\p{L}\\p{N}]+[\\r\\n]*",
        );
        assert_ne!(altered, RAON_PRETOK_PATTERN);
        let e = pretokenizer_from_hf_json(&split_node(&altered, "Isolated", false));
        assert!(matches!(
            e,
            Err(TokenizerError::UnsupportedPreTokenizer { .. })
        ));
    }

    /// DeepSeek V3/V4 standalone CJK `Split` (no lookahead) must load on the
    /// general path, not trip the Raon exact-or-error rule (HIPF-233).
    #[test]
    fn plain_cjk_split_is_not_raon() {
        let pre = pretokenizer_from_hf_json(&json!({"type":"Sequence","pretokenizers":[
            split_node("\\p{N}{1,3}", "Isolated", false),
            split_node("[一-龥぀-ゟ゠-ヿ]+", "Isolated", false),
            {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
        ]}))
        .unwrap()
        .expect("DS4 pre-tokenizer selected");
        assert_eq!(pre.splitters.len(), 2);
        assert!(pre.splitters[1].number_groups.is_none());
    }

    /// A CJK class with only the general `\s+(?!\S)|\s+` tail stays on the
    /// general path; any other lookaround (lookbehind included) is refused,
    /// never the canonical fallback.
    #[test]
    fn cjk_split_lookaround_needs_raon() {
        let ws = r"[一-龥぀-ゟ゠-ヿ]+| ?\p{L}+|\p{N}{1,3}|\s*[\r\n]+|\s+(?!\S)|\s+";
        let pre = pretokenizer_from_hf_json(&split_node(ws, "Isolated", false)).unwrap();
        assert!(pre.expect("general path").splitters[0].ws_tail.is_some());
        for re in [
            r"(?<![A-Za-z])[一-龥぀-ゟ゠-ヿ]+",
            r"[一-龥぀-ゟ゠-ヿ]+(?=\p{N})",
            r"(?:(?![一-龥])\p{L})+|[一-龥]+",
        ] {
            assert!(
                matches!(
                    pretokenizer_from_hf_json(&split_node(re, "Isolated", false)),
                    Err(TokenizerError::UnsupportedPreTokenizer { .. })
                ),
                "{re}"
            );
        }
    }

    fn hf_path() -> Option<std::path::PathBuf> {
        match std::env::var_os("HIPFIRE_RAON_TOKENIZER") {
            Some(p) => {
                let p = std::path::PathBuf::from(p);
                let p = if p.is_dir() {
                    p.join("tokenizer.json")
                } else {
                    p
                };
                assert!(
                    p.is_file(),
                    "HIPFIRE_RAON_TOKENIZER={} is not a file",
                    p.display()
                );
                Some(p)
            }
            None => {
                eprintln!("SKIP raon tokenizer HF parity: HIPFIRE_RAON_TOKENIZER not set");
                None
            }
        }
    }

    /// Full encode parity against HF ids (tokenizer.json via env path).
    #[test]
    fn raon_pretok_hf_id_parity() {
        let Some(path) = hf_path() else { return };
        let tok = Tokenizer::from_hf_json(&std::fs::read_to_string(path).unwrap())
            .expect("official Raon tokenizer.json loads");
        assert!(
            tok.hf_pretok.is_some(),
            "Raon splitter variant must be selected"
        );
        let fx: serde_json::Value = serde_json::from_str(PARITY).unwrap();
        for c in fx["cases"].as_array().unwrap() {
            let text = c["text"].as_str().unwrap();
            let want: Vec<u32> = c["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(tok.encode(text), want, "case {}", c["name"]);
        }
    }

    /// No BOS/EOS on encode; added tokens resolve through the added-token table.
    #[test]
    fn raon_pretok_added_tokens_no_bos() {
        let Some(path) = hf_path() else { return };
        let tok = Tokenizer::from_hf_json(&std::fs::read_to_string(path).unwrap()).unwrap();
        for (id, s) in [
            (259200u32, "<|endoftext|>"),
            (259201, "<|im_start|>"),
            (259202, "<|im_end|>"),
            (259213, "<think>"),
            (259214, "</think>"),
        ] {
            assert_eq!(tok.encode(s), vec![id], "{s}");
        }
        let ids = tok.encode("hi");
        assert!(!ids.contains(&259200) && !ids.contains(&259202));
        assert_eq!(tok.encode("<|im_start|>a<|im_end|>").first(), Some(&259201));
    }
}

#[cfg(test)]
mod tekken_tests {
    use super::*;
    use base64::Engine as _;
    use serde_json::{json, Value};
    use std::collections::{HashMap, HashSet};

    fn make_tekken(extra: &[Vec<u8>], listed: &[&str], special_count: usize) -> Value {
        let mut vocab: Vec<Value> = (0..256)
            .map(|rank| {
                json!({
                    "rank": rank,
                    "token_bytes": base64::engine::general_purpose::STANDARD.encode([rank as u8]),
                    "token_str": null,
                })
            })
            .collect();
        for (i, bytes) in extra.iter().enumerate() {
            vocab.push(json!({
                "rank": 256 + i,
                "token_bytes": base64::engine::general_purpose::STANDARD.encode(bytes),
                "token_str": null,
            }));
        }
        let vocab_size = special_count + vocab.len();
        let specials: Vec<Value> = listed
            .iter()
            .enumerate()
            .map(|(rank, name)| json!({"rank": rank, "token_str": name, "is_control": true}))
            .collect();
        json!({
            "config": {
                "pattern": TEKKEN_PRETOK_PATTERN,
                "default_vocab_size": vocab_size,
                "default_num_special_tokens": special_count,
            },
            "vocab": vocab,
            "special_tokens": specials,
        })
    }

    fn valid() -> Value {
        make_tekken(
            &[b"ab".to_vec(), b"ba".to_vec()],
            &["<s>", "</s>", "[X]"],
            3,
        )
    }

    fn load(value: &Value) -> Result<Tokenizer, TokenizerError> {
        Tokenizer::from_tekken_json(&value.to_string())
    }

    fn assert_invalid(value: Value, expected_reason: &str) {
        let error = match load(&value) {
            Ok(_) => panic!("invalid Tekken document loaded"),
            Err(error) => error,
        };
        match error {
            TokenizerError::InvalidTekken { reason } => {
                assert!(
                    reason.contains(expected_reason),
                    "reason {reason:?} does not contain {expected_reason:?}"
                );
            }
            other => panic!("expected InvalidTekken, got {other:?}"),
        }
    }

    fn assert_pieces(text: &str, expected: &[&str]) {
        let splitter = PretokSplitter::compile(TEKKEN_PRETOK_PATTERN).expect("Tekken pattern");
        let mut pieces = Vec::new();
        splitter.split(text, &mut pieces);
        let got: Vec<String> = pieces.into_iter().map(str::to_owned).collect();
        let expected: Vec<String> = expected.iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(got, expected, "text={text:?}");
    }

    #[test]
    fn pattern_pieces_follow_the_tekken_rules() {
        for (text, expected) in [
            ("1", &["1"][..]),
            ("12", &["12"][..]),
            ("123", &["123"][..]),
            ("1234", &["1", "234"][..]),
            ("12345", &["12", "345"][..]),
            ("123456", &["123", "456"][..]),
            ("1234567", &["1", "234", "567"][..]),
            ("a   b", &["a", "  ", " b"][..]),
            ("a   \n", &["a", "   \n"][..]),
            ("HTTPServer", &["HTTPServer"][..]),
            ("ABCdef", &["ABCdef"][..]),
            ("e\u{301}clair", &["e\u{301}clair"][..]),
            ("1\u{301}234", &["1", "\u{301}", "234"][..]),
            ("//\n", &["//\n"][..]),
            ("//comment\n", &["//", "comment", "\n"][..]),
        ] {
            assert_pieces(text, expected);
        }
    }

    #[test]
    fn special_names_and_placeholders() {
        let tok = load(&make_tekken(
            &[b"ab".to_vec()],
            &["<s>", "</s>", "<SPECIAL_2>", "[X]"],
            5,
        ))
        .expect("valid special layout");
        assert_eq!(tok.special_token_id("[X]"), Some(3));
        assert_eq!(tok.special_token_id("<SPECIAL_2>"), None);
        assert_eq!(tok.special_token_id("<SPECIAL_4>"), None);
        assert_eq!(tok.decode_bytes(&[2]), b"<SPECIAL_2>".to_vec());
        assert_eq!(tok.decode_bytes(&[4]), b"<SPECIAL_4>".to_vec());

        assert_eq!(
            tok.encode("a[X]b<s>c</s>d"),
            vec![0, 102, 3, 103, 0, 104, 1, 105]
        );
        for (text, placeholder) in [("<SPECIAL_2>", 2), ("<SPECIAL_4>", 4)] {
            let ids = tok.encode(text);
            assert_eq!(ids.first(), Some(&0), "BOS for {text}");
            assert!(
                !ids.contains(&placeholder),
                "placeholder {text} became special"
            );
            assert!(
                ids[1..].iter().all(|id| *id >= 5),
                "ordinary ids for {text}: {ids:?}"
            );
        }
    }

    #[test]
    fn ordinary_token_keeps_same_named_raw_lookup() {
        let tok = load(&make_tekken(&[b"<s>".to_vec()], &["<s>", "</s>"], 2))
            .expect("valid collision layout");
        assert_eq!(tok.token_to_id.get("<s>"), Some(&(2 + 256)));
        assert_eq!(tok.special_token_id("<s>"), Some(0));
    }

    #[test]
    fn refuses_missing_special_tokens() {
        let mut value = valid();
        value.as_object_mut().unwrap().remove("special_tokens");
        assert_invalid(value, "special_tokens is missing");
    }

    #[test]
    fn refuses_more_specials_than_declared() {
        let mut value = valid();
        value["config"]["default_num_special_tokens"] = json!(2);
        assert_invalid(value, "more special tokens");
    }

    #[test]
    fn refuses_huge_special_count() {
        let mut value = valid();
        let s = 1_000_000_000_000_000_000u64;
        value["config"]["default_num_special_tokens"] = json!(s);
        value["config"]["default_vocab_size"] = json!(s + 258);
        assert_invalid(value, "is larger than");
    }

    #[test]
    fn refuses_special_rank_not_index() {
        let mut value = valid();
        value["special_tokens"][1]["rank"] = json!(2);
        assert_invalid(value, "special token at index 1");
    }

    #[test]
    fn refuses_empty_special_name() {
        let mut value = valid();
        value["special_tokens"][2]["token_str"] = json!("");
        assert_invalid(value, "empty name");
    }

    #[test]
    fn refuses_repeated_special_name_after_filling() {
        let mut value = make_tekken(&[b"ab".to_vec()], &["<s>", "</s>", "[X]"], 4);
        value["special_tokens"][2]["token_str"] = json!("<SPECIAL_3>");
        assert_invalid(value, "repeated");
    }

    #[test]
    fn refuses_missing_bos_name() {
        let mut value = valid();
        value["special_tokens"][0]["token_str"] = json!("[BOS]");
        assert_invalid(value, "no special token named <s>");
    }

    #[test]
    fn refuses_missing_eos_name() {
        let mut value = valid();
        value["special_tokens"][1]["token_str"] = json!("[END]");
        assert_invalid(value, "no special token named </s>");
    }

    #[test]
    fn refuses_too_few_byte_tokens() {
        let mut value = valid();
        value["config"]["default_vocab_size"] = json!(3 + 255);
        assert_invalid(value, "fewer than 256");
    }

    #[test]
    fn refuses_vocabulary_larger_than_file() {
        let mut value = valid();
        value["config"]["default_vocab_size"] = json!(3 + 1000);
        assert_invalid(value, "needs 1000 entries");
    }

    #[test]
    fn refuses_used_rank_not_index() {
        let mut value = valid();
        value["vocab"][256]["rank"] = json!(999);
        assert_invalid(value, "vocabulary entry at index 256");
    }

    #[test]
    fn refuses_broken_base64() {
        let mut value = valid();
        value["vocab"][256]["token_bytes"] = json!("not base64!");
        assert_invalid(value, "invalid base64");
    }

    #[test]
    fn refuses_empty_used_entry() {
        let mut value = valid();
        value["vocab"][256]["token_bytes"] = json!("");
        assert_invalid(value, "is empty");
    }

    #[test]
    fn refuses_repeated_used_entry() {
        let mut value = valid();
        let bytes = value["vocab"][256]["token_bytes"].clone();
        value["vocab"][257]["token_bytes"] = bytes;
        assert_invalid(value, "repeats an earlier token");
    }

    #[test]
    fn refuses_wrong_first_256_byte_entry() {
        let mut value = valid();
        value["vocab"][10]["token_bytes"] =
            json!(base64::engine::general_purpose::STANDARD.encode(b"wrong"));
        assert_invalid(value, "not its single byte");
    }

    #[test]
    fn refuses_another_lookahead_pattern() {
        let mut value = valid();
        value["config"]["pattern"] = json!(r"\p{L}+(?=a)|\s+");
        assert!(matches!(
            load(&value),
            Err(TokenizerError::UnsupportedPreTokenizer { .. })
        ));
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Deliberately naive reference: whole-piece lookup, then repeatedly choose
    /// the lowest-ranked joined pair, breaking equal ranks by the leftmost pair.
    fn slow_reference(text: &str, tokens: &[Vec<u8>], special_count: usize) -> Vec<u32> {
        let mut ranks = HashMap::new();
        for (rank, token) in tokens.iter().enumerate() {
            ranks.insert(token.clone(), rank);
        }
        let bytes = text.as_bytes();
        if let Some(&rank) = ranks.get(bytes) {
            return vec![(special_count + rank) as u32];
        }
        let mut symbols: Vec<usize> = bytes.iter().map(|b| *b as usize).collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                let mut joined = Vec::new();
                joined.extend_from_slice(&tokens[symbols[i]]);
                joined.extend_from_slice(&tokens[symbols[i + 1]]);
                if let Some(&rank) = ranks.get(joined.as_slice()) {
                    if rank >= 256 && best.is_none_or(|(best_rank, _)| rank < best_rank) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((rank, index)) = best else {
                break;
            };
            symbols[index] = rank;
            symbols.remove(index + 1);
        }
        symbols
            .into_iter()
            .map(|rank| (special_count + rank) as u32)
            .collect()
    }

    #[test]
    fn random_vocabularies_match_slow_reference() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for vocabulary_index in 0..300 {
            let extra_count = rng.below(41);
            let mut extra = Vec::new();
            let mut seen = HashSet::new();
            while extra.len() < extra_count {
                let len = 2 + rng.below(4);
                let mut bytes = Vec::with_capacity(len);
                for _ in 0..len {
                    bytes.push(b'a' + rng.below(3) as u8);
                }
                if seen.insert(bytes.clone()) {
                    extra.push(bytes);
                }
            }
            for i in (1..extra.len()).rev() {
                let j = rng.below(i + 1);
                extra.swap(i, j);
            }
            let tok =
                load(&make_tekken(&extra, &["<s>", "</s>"], 2)).expect("random vocabulary loads");
            let mut tokens: Vec<Vec<u8>> = (0..256).map(|b| vec![b as u8]).collect();
            tokens.extend(extra.iter().cloned());
            for _ in 0..8 {
                let len = rng.below(25);
                let mut text = String::new();
                for _ in 0..len {
                    text.push((b'a' + rng.below(3) as u8) as char);
                }
                let got = tok.encode_raw(&text);
                let want = slow_reference(&text, &tokens, 2);
                assert_eq!(
                    got, want,
                    "vocabulary {vocabulary_index}, text {text:?}, extra {extra:?}"
                );
            }
        }
    }
}

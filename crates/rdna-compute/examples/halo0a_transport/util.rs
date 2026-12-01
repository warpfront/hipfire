// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Small shared helpers of the Halo slice-0a harness: deterministic data, statistics, host timing.

use std::time::Instant;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub fn sha256_hex(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

pub fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * q).round() as usize]
}

pub fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

pub fn words(b: &[u8]) -> impl Iterator<Item = u32> + '_ {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
}

pub fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().map_or(d, |s| s.parse().unwrap())
}

pub fn env_f64(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().map_or(d, |s| s.parse().unwrap())
}

pub fn hex_decode(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

pub fn parse_addr(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

pub fn rd_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn rd_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

pub fn spin(us: f64) {
    if us <= 0.0 {
        return;
    }
    let t = Instant::now();
    while t.elapsed().as_secs_f64() * 1e6 < us {
        std::hint::spin_loop();
    }
}

pub fn us(a: Instant, b: Instant) -> f64 {
    (b - a).as_secs_f64() * 1e6
}

/// Distribution summary of one token series (microseconds in, microseconds out).
pub fn stats(v: &[f64]) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    let p50 = quantile(v, 0.5);
    let slow = v.iter().filter(|x| **x > 3.0 * p50).count();
    json!({"n": v.len(), "mean": mean(v), "min": quantile(v, 0.0), "p10": quantile(v, 0.1), "p50": p50,
        "p90": quantile(v, 0.9), "p99": quantile(v, 0.99), "max": quantile(v, 1.0),
        "count_over_3x_p50": slow, "fraction_over_3x_p50": slow as f64 / v.len() as f64})
}

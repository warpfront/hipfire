// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! M4b slice 3 / packet C0: the full-state paired oracle without O (verdict change 12).
//!
//! Two independent references run the SAME deterministic chains from the SAME restored pre-state on
//! the same load (addresses, reservation, codec, cap, layout):
//!
//! * **E** — stock blocked HIP decode (`forward_decode_gpu`), and a second eager reference **F**,
//!   the frozen one-row body (`forward_decode_frozen`), because stock does not use the frozen
//!   arena slab (F is the arena/FA2 witness, equal-seed twin of R);
//! * **R** — the retained Redline PM4 tape (`DecodePm4`). Evidence that R ran is
//!   `Pm4Route::Replay` PLUS one observed retained submission (`replay_observation`) PLUS the
//!   `replays` counter delta PLUS zero HIP module launches. `Warm` and `Recorded` are real HIP
//!   tokens: they are compared (and reported), but they are never counted as R evidence.
//!
//! One chain = prefill the real prefix with the stock path (every physical KV byte seeded first,
//! so unused rows and ring tails carry a deterministic benign pattern), save a full pre-state,
//! then run E, F, R, E', R' trajectories (A/B/A/B with different dirty-scratch seeds; F shares R's
//! seed so the arena slab and the FA2 scratch compare in full) over consecutive positions with no
//! diagnostic read, restore or scratch write between neighbouring measured positions. The R tape
//! is armed beforehand by two real HIP tokens in a separate setup trajectory; the prefix is then
//! restored once (restoring between trajectories is allowed, between positions is not).
//!
//! Compared bitwise after each trajectory (`compare`): every unpadded logit of every position,
//! every K/V plane in full (written slots, unwritten live rows, unused rows, Q8 scales and
//! quants), all 48 conv histories, every tag slot, every cap, both host cursors, the read-only
//! τ / small-weight tables, and (R vs F, equal seed) the whole arena slab and the FA2 scratch.
//! Across different seeds only the frozen named arena rows are compared. The per-owner byte masks
//! live in [`Layout`], which is built once before any chain runs and never mutated. Each
//! trajectory is also checked against its own pre-state (`check_vs_pre`): rows no position of the
//! chain wrote must be byte-identical to the pre-state, rows it did write must have changed.
//!
//! "Zero compared values is not a pass": every compare accounts its coverage per owner class and
//! per visit, checks the counts against an independent derivation from the layout, and refuses an
//! empty class.
//!
//! The mechanism-(d) comparator-sensitivity rows flip one byte AFTER the run, localise it to
//! visit / side / plane / slot / byte, and pair every flip with a clean control in the same job.
//!
//! Guard coverage in C0: the KV planes are the loader's exact allocations (no red zone can be put
//! around them from a test), so "guards" are every unused row and ring tail of every plane
//! (pattern-seeded, compared in full, and checked unchanged against the pre-state) and, at equal
//! seed, every byte of the arena slab (alignment gaps included).
//!
//! C1 (feature `lab`, module `c1`, `tests/m4b_c1/`) adds the owned program O as a fourth arm through
//! the same [`ArmSource`] seam ([`ArmId::Owned`], [`ArmId::ServedR`]), mixed [`Plan`]s, allocation red
//! zones around every K/V plane, conv history and FA2 scratch tensor, the hot and cold handover edges,
//! and the plants with their controls. C0's own tests (`m4b_c0_*`) are unchanged.
//!
//! ```sh
//! INKLING2_MQ4=.../inkling2-mini.mq4-xts HIPFIRE_GRAPH=0 \
//!   HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 M4BC0_OUT=/path/out \
//!   cargo test --release -p hipfire-arch-inkling2 --test m4b_handover_hw -- \
//!   --ignored --nocapture --test-threads=1 --exact m4b_c0_f16_2053
//! ```
//! (`m4b_c0_{f16,q8}_{2053,4100,8200}`; the CPU self-checks of the comparator and the chain
//! plan run without hardware. The C1 commands are in `tests/m4b_c1/mod.rs`.)

#[path = "decode_step_hw.rs"]
#[allow(dead_code)]
mod oracle;

use hip_bridge::memory_effects;
use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::decode_replay::{graph_dev_opt_in, pm4_dev_opt_in, DecodePm4, Pm4Route};
use hipfire_arch_inkling2::{
    ensure_decode_arena, forward_decode_frozen, forward_decode_gpu, plan_decode_step,
    Inkling2KvCodec,
};
use oracle::{f32_bytes, load_kv, poison, prefill, reset, sha, tokens};
use rdna_compute::{Gpu, GpuTensor};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

// ---------------------------------------------------------------------------
// Owners, layout (the frozen masks), snapshots
// ---------------------------------------------------------------------------

/// One device owner whose bytes are snapshotted and compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Owner {
    /// `visit`, `side` (0 = K, 1 = V), `plane` (F16: KV head; Q8: always 0).
    Kv {
        visit: u8,
        side: u8,
        plane: u8,
    },
    Conv(u8),
    Fa2Lse,
    Fa2Oacc,
    /// The whole decode-arena slab.
    Slab,
    /// Read-only tables: small weights, then the τ table.
    Ro(u8),
}

#[derive(Clone, Debug)]
struct KvSpec {
    owner: Owner,
    rows: usize,
    row_bytes: usize,
}

impl KvSpec {
    fn bytes(&self) -> usize {
        self.rows * self.row_bytes
    }
    fn visit(&self) -> usize {
        match self.owner {
            Owner::Kv { visit, .. } => visit as usize,
            _ => unreachable!(),
        }
    }
    fn side(&self) -> u8 {
        match self.owner {
            Owner::Kv { side, .. } => side,
            _ => unreachable!(),
        }
    }
}

/// What the layout knows about the load, before any step runs.
#[derive(Clone, Debug)]
struct Spec {
    q8: bool,
    max_seq: usize,
    n_visits: usize,
    visit_rows: Vec<usize>,
    kv: Vec<KvSpec>,
    conv_bytes: Vec<usize>,
    slab_len: usize,
    /// Frozen named arena rows `(name, offset, len)`, sorted by offset, disjoint.
    slab_named: Vec<(String, usize, usize)>,
    fa2_lse: usize,
    fa2_oacc: usize,
    ro: Vec<(String, usize)>,
}

/// The frozen per-owner byte masks. Built once per load before the first chain, immutable after
/// (no `&mut` method exists); its digest goes into every receipt line.
struct Layout {
    spec: Spec,
    digest: String,
}

impl Layout {
    fn freeze(spec: Spec) -> Self {
        let mut end = 0usize;
        for (n, off, len) in &spec.slab_named {
            assert!(*off >= end, "named arena rows overlap or unsorted at {n}");
            assert!(
                off + len <= spec.slab_len,
                "named arena row {n} exceeds the slab"
            );
            end = off + len;
        }
        for k in &spec.kv {
            assert_eq!(k.rows, spec.visit_rows[k.visit()], "{:?} rows", k.owner);
        }
        let digest = sha(format!("{spec:?}").as_bytes());
        Self { spec, digest }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Host {
    gs_seq_pos: usize,
    bundle_seq_pos: usize,
    caps: Vec<usize>,
    tags: Vec<Vec<u32>>,
}

#[derive(Clone)]
struct Snap {
    dev: BTreeMap<Owner, Vec<u8>>,
    host: Host,
    logits: Vec<Vec<f32>>,
}

/// Rows (ring slots) written by the positions of a chain, per visit.
struct WriteSet {
    rows: Vec<Vec<usize>>,
}

impl WriteSet {
    fn new(visit_rows: &[usize], s: usize, e: usize) -> Self {
        Self {
            rows: visit_rows
                .iter()
                .map(|&ring| {
                    let mut r: Vec<usize> = (s..=e).map(|p| p % ring).collect();
                    r.sort_unstable();
                    r.dedup();
                    r
                })
                .collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Comparator
// ---------------------------------------------------------------------------

/// Where a difference sits, in the owner's own coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Site {
    Kv {
        visit: usize,
        side: u8,
        plane: usize,
        row: usize,
        head: Option<usize>,
        blk: Option<usize>,
        in_row: usize,
    },
    Conv {
        visit: usize,
        elem: usize,
        byte: usize,
    },
    Logit {
        step: usize,
        idx: usize,
    },
    Slab {
        name: String,
        off: usize,
    },
    SlabDead {
        off: usize,
    },
    Fa2 {
        which: &'static str,
        off: usize,
    },
    Tag {
        visit: usize,
        slot: usize,
    },
    Cap {
        visit: usize,
    },
    Cursor {
        name: &'static str,
    },
    Ro {
        idx: usize,
        off: usize,
    },
    /// A trajectory that wrote nothing where it must have written.
    NoWrite {
        visit: usize,
        side: u8,
    },
    Length {
        what: &'static str,
    },
}

#[derive(Clone, Debug)]
struct Diff {
    site: Site,
    want: u64,
    got: u64,
}

#[derive(Default, Clone, Debug)]
struct Report {
    first: Vec<Diff>,
    total: u64,
}

impl Report {
    fn push(&mut self, site: Site, want: u64, got: u64) {
        self.total += 1;
        if self.first.len() < 16 {
            self.first.push(Diff { site, want, got });
        }
    }
    fn ok(&self) -> bool {
        self.total == 0
    }
    fn json(&self) -> Value {
        json!({
            "total": self.total,
            "first": self.first.iter().map(|d| json!({
                "site": format!("{:?}", d.site), "want": d.want, "got": d.got
            })).collect::<Vec<_>>(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlabMode {
    Off,
    /// Frozen named rows only (different dirty-scratch seeds).
    Named,
    /// The whole slab (equal seeds).
    Full,
}

#[derive(Clone, Copy, Debug)]
struct Classes {
    logits: bool,
    host: bool,
    kv_conv: bool,
    ro: bool,
    slab: SlabMode,
    fa2: bool,
}

/// Stock-vs-R and run-to-run pairs: logits, host, KV, conv, read-only tables.
const PAIR_STATE: Classes = Classes {
    logits: true,
    host: true,
    kv_conv: true,
    ro: true,
    slab: SlabMode::Off,
    fa2: false,
};
/// R vs R' (different seeds): additionally the frozen named arena rows.
const PAIR_SEEDS: Classes = Classes {
    slab: SlabMode::Named,
    ..PAIR_STATE
};
/// F vs R (equal seed): additionally the whole slab and the FA2 scratch.
const PAIR_EQSEED: Classes = Classes {
    slab: SlabMode::Full,
    fa2: true,
    ..PAIR_STATE
};

/// Per-owner coverage: bytes (or values) actually compared.
#[derive(Default, Clone)]
struct Cov {
    by_class: BTreeMap<&'static str, u64>,
    kv_visit: Vec<u64>,
    conv_visit: Vec<u64>,
}

impl Cov {
    fn new(n_visits: usize) -> Self {
        Self {
            by_class: BTreeMap::new(),
            kv_visit: vec![0; n_visits],
            conv_visit: vec![0; n_visits],
        }
    }
    fn add(&mut self, k: &'static str, n: u64) {
        if n > 0 {
            *self.by_class.entry(k).or_default() += n;
        }
    }
    fn get(&self, k: &'static str) -> u64 {
        self.by_class.get(k).copied().unwrap_or(0)
    }
    fn merge(&mut self, o: &Cov) {
        for (k, v) in &o.by_class {
            self.add(k, *v);
        }
        for (a, b) in self.kv_visit.iter_mut().zip(&o.kv_visit) {
            *a += b;
        }
        for (a, b) in self.conv_visit.iter_mut().zip(&o.conv_visit) {
            *a += b;
        }
    }
}

/// `want` against `got`, byte for byte; calls `f(offset, want, got)` for every difference.
fn diff_bytes(a: &[u8], b: &[u8], mut f: impl FnMut(usize, u8, u8)) {
    debug_assert_eq!(a.len(), b.len());
    if a == b {
        return;
    }
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            f(i, *x, *y);
        }
    }
}

fn kv_site(q8: bool, spec: &KvSpec, off: usize) -> Site {
    let Owner::Kv { visit, side, plane } = spec.owner else {
        unreachable!()
    };
    let row = off / spec.row_bytes;
    let in_row = off % spec.row_bytes;
    let (head, blk) = if q8 {
        (Some(in_row / 136), Some((in_row % 136) / 34))
    } else {
        (Some(plane as usize), None)
    };
    Site::Kv {
        visit: visit as usize,
        side,
        plane: plane as usize,
        row,
        head,
        blk,
        in_row,
    }
}

fn slab_site(lay: &Layout, off: usize) -> Site {
    match lay
        .spec
        .slab_named
        .iter()
        .find(|(_, o, l)| off >= *o && off < o + l)
    {
        Some((n, o, _)) => Site::Slab {
            name: n.clone(),
            off: off - o,
        },
        None => Site::SlabDead { off },
    }
}

fn get(s: &Snap, o: Owner) -> &[u8] {
    s.dev
        .get(&o)
        .unwrap_or_else(|| panic!("snapshot lacks owner {o:?}"))
}

fn host_cmp(want: &Host, got: &Host, r: &mut Report, cov: &mut Cov) {
    if want.gs_seq_pos != got.gs_seq_pos {
        r.push(
            Site::Cursor { name: "gs.seq_pos" },
            want.gs_seq_pos as u64,
            got.gs_seq_pos as u64,
        );
    }
    if want.bundle_seq_pos != got.bundle_seq_pos {
        r.push(
            Site::Cursor {
                name: "bundle.seq_pos",
            },
            want.bundle_seq_pos as u64,
            got.bundle_seq_pos as u64,
        );
    }
    cov.add("host.cursors", 2);
    if want.caps.len() != got.caps.len() || want.tags.len() != got.tags.len() {
        r.push(
            Site::Length { what: "host" },
            want.caps.len() as u64,
            got.caps.len() as u64,
        );
        return;
    }
    for (v, (a, b)) in want.caps.iter().zip(&got.caps).enumerate() {
        if a != b {
            r.push(Site::Cap { visit: v }, *a as u64, *b as u64);
        }
    }
    cov.add("host.caps", want.caps.len() as u64);
    for (v, (a, b)) in want.tags.iter().zip(&got.tags).enumerate() {
        if a.len() != b.len() {
            r.push(
                Site::Length { what: "tags" },
                a.len() as u64,
                b.len() as u64,
            );
            continue;
        }
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if x != y {
                r.push(Site::Tag { visit: v, slot: i }, *x as u64, *y as u64);
            }
        }
        cov.add("host.tags", a.len() as u64);
    }
}

/// Bitwise compare `want` (reference side) against `got` over the classes of `cl`.
fn compare(
    lay: &Layout,
    want: &Snap,
    got: &Snap,
    cl: &Classes,
    ws: &WriteSet,
    cov: &mut Cov,
) -> Report {
    let mut r = Report::default();
    if cl.logits {
        if want.logits.len() != got.logits.len() {
            r.push(
                Site::Length {
                    what: "logit steps",
                },
                want.logits.len() as u64,
                got.logits.len() as u64,
            );
        }
        for (step, (a, b)) in want.logits.iter().zip(&got.logits).enumerate() {
            if a.len() != b.len() {
                r.push(
                    Site::Length { what: "logits" },
                    a.len() as u64,
                    b.len() as u64,
                );
                continue;
            }
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                if x.to_bits() != y.to_bits() {
                    r.push(
                        Site::Logit { step, idx: i },
                        x.to_bits() as u64,
                        y.to_bits() as u64,
                    );
                }
            }
            cov.add("logits", a.len() as u64);
        }
    }
    if cl.host {
        host_cmp(&want.host, &got.host, &mut r, cov);
    }
    if cl.kv_conv {
        for spec in &lay.spec.kv {
            let (a, b) = (get(want, spec.owner), get(got, spec.owner));
            let n = spec.bytes();
            if a.len() != n || b.len() != n {
                r.push(
                    Site::Length { what: "plane" },
                    a.len() as u64,
                    b.len() as u64,
                );
                continue;
            }
            diff_bytes(a, b, |off, x, y| {
                r.push(kv_site(lay.spec.q8, spec, off), x as u64, y as u64)
            });
            let w = ws.rows[spec.visit()].len() * spec.row_bytes;
            cov.add(if spec.side() == 0 { "kv.k" } else { "kv.v" }, n as u64);
            cov.add("kv.written", w as u64);
            cov.add("kv.untouched", (n - w) as u64);
            cov.kv_visit[spec.visit()] += n as u64;
        }
        for v in 0..lay.spec.n_visits {
            let o = Owner::Conv(v as u8);
            let (a, b) = (get(want, o), get(got, o));
            if a.len() != lay.spec.conv_bytes[v] || b.len() != a.len() {
                r.push(
                    Site::Length { what: "conv" },
                    a.len() as u64,
                    b.len() as u64,
                );
                continue;
            }
            diff_bytes(a, b, |off, x, y| {
                r.push(
                    Site::Conv {
                        visit: v,
                        elem: off / 4,
                        byte: off % 4,
                    },
                    x as u64,
                    y as u64,
                )
            });
            cov.add("conv", a.len() as u64);
            cov.conv_visit[v] += a.len() as u64;
        }
    }
    match cl.slab {
        SlabMode::Off => {}
        SlabMode::Named => {
            let (a, b) = (get(want, Owner::Slab), get(got, Owner::Slab));
            for (n, off, len) in &lay.spec.slab_named {
                diff_bytes(&a[*off..off + len], &b[*off..off + len], |i, x, y| {
                    r.push(
                        Site::Slab {
                            name: n.clone(),
                            off: i,
                        },
                        x as u64,
                        y as u64,
                    )
                });
                cov.add("slab.named", *len as u64);
            }
        }
        SlabMode::Full => {
            let (a, b) = (get(want, Owner::Slab), get(got, Owner::Slab));
            if a.len() != lay.spec.slab_len || b.len() != a.len() {
                r.push(
                    Site::Length { what: "slab" },
                    a.len() as u64,
                    b.len() as u64,
                );
            } else {
                diff_bytes(a, b, |off, x, y| {
                    r.push(slab_site(lay, off), x as u64, y as u64)
                });
                cov.add("slab.full", a.len() as u64);
            }
        }
    }
    if cl.fa2 {
        for (which, o) in [("lse", Owner::Fa2Lse), ("oacc", Owner::Fa2Oacc)] {
            let (a, b) = (get(want, o), get(got, o));
            if a.len() != b.len() {
                r.push(Site::Length { what: "fa2" }, a.len() as u64, b.len() as u64);
                continue;
            }
            diff_bytes(a, b, |off, x, y| {
                r.push(Site::Fa2 { which, off }, x as u64, y as u64)
            });
            cov.add("fa2", a.len() as u64);
        }
    }
    if cl.ro {
        for (i, (_, len)) in lay.spec.ro.iter().enumerate() {
            let o = Owner::Ro(i as u8);
            let (a, b) = (get(want, o), get(got, o));
            if a.len() != *len || b.len() != *len {
                r.push(Site::Length { what: "ro" }, a.len() as u64, b.len() as u64);
                continue;
            }
            diff_bytes(a, b, |off, x, y| {
                r.push(Site::Ro { idx: i, off }, x as u64, y as u64)
            });
            cov.add("ro", *len as u64);
        }
    }
    r
}

/// What `compare` must have covered, derived from the layout alone (independent of the loops
/// that count it).
fn expected_cov(
    lay: &Layout,
    cl: &Classes,
    ws: &WriteSet,
    steps: usize,
    vocab: usize,
) -> BTreeMap<&'static str, u64> {
    let s = &lay.spec;
    let mut m: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut put = |k: &'static str, v: u64| {
        if v > 0 {
            m.insert(k, v);
        }
    };
    if cl.logits {
        put("logits", (steps * vocab) as u64);
    }
    if cl.host {
        put("host.cursors", 2);
        put("host.caps", s.n_visits as u64);
        put("host.tags", s.visit_rows.iter().sum::<usize>() as u64);
    }
    if cl.kv_conv {
        let k: usize =
            s.kv.iter()
                .filter(|k| k.side() == 0)
                .map(|k| k.bytes())
                .sum();
        let v: usize =
            s.kv.iter()
                .filter(|k| k.side() == 1)
                .map(|k| k.bytes())
                .sum();
        let w: usize =
            s.kv.iter()
                .map(|k| ws.rows[k.visit()].len() * k.row_bytes)
                .sum();
        put("kv.k", k as u64);
        put("kv.v", v as u64);
        put("kv.written", w as u64);
        put("kv.untouched", (k + v - w) as u64);
        put("conv", s.conv_bytes.iter().sum::<usize>() as u64);
    }
    match cl.slab {
        SlabMode::Off => {}
        SlabMode::Named => put(
            "slab.named",
            s.slab_named.iter().map(|n| n.2).sum::<usize>() as u64,
        ),
        SlabMode::Full => put("slab.full", s.slab_len as u64),
    }
    if cl.fa2 {
        put("fa2", (s.fa2_lse + s.fa2_oacc) as u64);
    }
    if cl.ro {
        put("ro", s.ro.iter().map(|r| r.1).sum::<usize>() as u64);
    }
    m
}

/// [`compare`] that also refuses a pass with missing or miscounted coverage: "zero compared
/// values is not a pass".
fn compare_checked(
    lay: &Layout,
    want: &Snap,
    got: &Snap,
    cl: &Classes,
    ws: &WriteSet,
    cov: &mut Cov,
) -> Result<Report, String> {
    let mut local = Cov::new(lay.spec.n_visits);
    let r = compare(lay, want, got, cl, ws, &mut local);
    let steps = want.logits.len();
    let vocab = want.logits.first().map(|l| l.len()).unwrap_or(0);
    let exp = expected_cov(lay, cl, ws, steps, vocab);
    if cl.logits && vocab == 0 {
        return Err("zero compared values: no logits".into());
    }
    if exp.is_empty() {
        return Err("zero compared values: the class set is empty".into());
    }
    for (k, want_n) in &exp {
        let got_n = local.get(k);
        if got_n == 0 {
            return Err(format!(
                "zero compared values is not a pass: owner class {k} compared nothing"
            ));
        }
        if got_n != *want_n {
            return Err(format!(
                "owner class {k}: compared {got_n} but the layout has {want_n}"
            ));
        }
    }
    for k in local.by_class.keys() {
        if !exp.contains_key(k) {
            return Err(format!("owner class {k} compared but not expected"));
        }
    }
    if cl.kv_conv {
        for v in 0..lay.spec.n_visits {
            if local.kv_visit[v] == 0 || local.conv_visit[v] == 0 {
                return Err(format!("visit {v}: zero compared K/V or conv values"));
            }
        }
    }
    cov.merge(&local);
    Ok(r)
}

/// A trajectory against its own pre-state: rows no position of the chain wrote are byte-identical,
/// rows it wrote changed, conv changed, the read-only tables are untouched.
fn check_vs_pre(lay: &Layout, pre: &Snap, post: &Snap, ws: &WriteSet, cov: &mut Cov) -> Report {
    let mut r = Report::default();
    let n = lay.spec.n_visits;
    let mut written_changed = vec![[false; 2]; n];
    for spec in &lay.spec.kv {
        let (a, b) = (get(pre, spec.owner), get(post, spec.owner));
        let rb = spec.row_bytes;
        let v = spec.visit();
        let mut start = 0usize;
        let mut untouched = 0usize;
        let rows = &ws.rows[v];
        for &w in rows.iter().chain(std::iter::once(&spec.rows)) {
            if w > start {
                diff_bytes(&a[start * rb..w * rb], &b[start * rb..w * rb], |i, x, y| {
                    r.push(
                        kv_site(lay.spec.q8, spec, start * rb + i),
                        x as u64,
                        y as u64,
                    )
                });
                untouched += (w - start) * rb;
            }
            if w < spec.rows {
                if a[w * rb..(w + 1) * rb] != b[w * rb..(w + 1) * rb] {
                    written_changed[v][spec.side() as usize] = true;
                }
                start = w + 1;
            }
        }
        cov.add("pre.kv_untouched", untouched as u64);
    }
    for (v, flags) in written_changed.iter().enumerate() {
        for (side, changed) in flags.iter().enumerate() {
            if !changed {
                r.push(
                    Site::NoWrite {
                        visit: v,
                        side: side as u8,
                    },
                    0,
                    0,
                );
            } else {
                cov.add("pre.written_changed", 1);
            }
        }
        let o = Owner::Conv(v as u8);
        if get(pre, o) == get(post, o) {
            r.push(Site::NoWrite { visit: v, side: 2 }, 0, 0);
        } else {
            cov.add("pre.conv_changed", 1);
        }
    }
    for (i, (_, len)) in lay.spec.ro.iter().enumerate() {
        let o = Owner::Ro(i as u8);
        diff_bytes(get(pre, o), get(post, o), |off, x, y| {
            r.push(Site::Ro { idx: i, off }, x as u64, y as u64)
        });
        cov.add("pre.ro", *len as u64);
    }
    r
}

// ---------------------------------------------------------------------------
// Device access: owners, snapshot, restore, seed
// ---------------------------------------------------------------------------

fn dev_tensors(b: &Inkling2Bundle) -> Vec<(Owner, &GpuTensor)> {
    let gs = b.gpu_state.as_ref().expect("gpu state");
    let mut v: Vec<(Owner, &GpuTensor)> = Vec::new();
    for vi in 0..gs.k_cache.len() {
        for (side, planes) in [(0u8, &gs.k_cache[vi]), (1u8, &gs.v_cache[vi])] {
            for (p, t) in planes.iter().enumerate() {
                v.push((
                    Owner::Kv {
                        visit: vi as u8,
                        side,
                        plane: p as u8,
                    },
                    t,
                ));
            }
        }
        v.push((Owner::Conv(vi as u8), &gs.conv[vi]));
    }
    v.push((Owner::Fa2Lse, &gs.fa2_lse));
    v.push((Owner::Fa2Oacc, &gs.fa2_oacc));
    if let Some(a) = gs.decode_arena.as_ref() {
        v.push((Owner::Slab, a.slab()));
    }
    v.extend(ro_tensors(b));
    v
}

fn ro_tensors(b: &Inkling2Bundle) -> Vec<(Owner, &GpuTensor)> {
    let gs = b.gpu_state.as_ref().expect("gpu state");
    let gw = b.gpu_weights.as_ref().expect("gpu weights");
    let mut v: Vec<(Owner, &GpuTensor)> = vec![
        (Owner::Ro(0), &gw.norm),
        (Owner::Ro(1), &gw.embed_norm),
        (Owner::Ro(2), &gw.output_query),
    ];
    for (i, t) in gw.cross_pass.iter().enumerate() {
        v.push((Owner::Ro(3 + i as u8), t));
    }
    if let Some(t) = gs.tau_table.as_ref() {
        v.push((Owner::Ro(3 + gw.cross_pass.len() as u8), t));
    }
    v
}

fn spec_from(b: &Inkling2Bundle) -> Spec {
    let gs = b.gpu_state.as_ref().expect("gpu state");
    let q8 = gs.kv_codec.is_q8();
    let row_bytes = if q8 { 1088 } else { 256 };
    let n = gs.k_cache.len();
    let mut kv = Vec::new();
    let mut conv_bytes = vec![0usize; n];
    let mut ro: Vec<(String, usize)> = Vec::new();
    for (o, t) in dev_tensors(b) {
        match o {
            Owner::Kv { visit, .. } => {
                let rows = gs.visit_rows[visit as usize];
                assert_eq!(
                    t.byte_size(),
                    rows * row_bytes,
                    "{o:?}: plane bytes != rows x row bytes"
                );
                kv.push(KvSpec {
                    owner: o,
                    rows,
                    row_bytes,
                });
            }
            Owner::Conv(v) => conv_bytes[v as usize] = t.byte_size(),
            Owner::Ro(i) => {
                assert_eq!(ro.len(), i as usize);
                ro.push((format!("ro{i}"), t.byte_size()));
            }
            _ => {}
        }
    }
    let arena = gs.decode_arena.as_ref().expect("decode arena");
    let slab = arena.slab();
    let base = slab.buf.as_ptr() as usize;
    let mut named: Vec<(String, usize, usize)> = arena
        .named_tensors()
        .into_iter()
        .map(|(name, t)| (name, t.buf.as_ptr() as usize - base, t.buf.size()))
        .collect();
    named.sort_by_key(|n| n.1);
    Spec {
        q8,
        max_seq: gs.max_seq,
        n_visits: n,
        visit_rows: gs.visit_rows.clone(),
        kv,
        conv_bytes,
        slab_len: slab.byte_size(),
        slab_named: named,
        fa2_lse: gs.fa2_lse.byte_size(),
        fa2_oacc: gs.fa2_oacc.byte_size(),
        ro,
    }
}

fn host_of(b: &Inkling2Bundle) -> Host {
    let gs = b.gpu_state.as_ref().expect("gpu state");
    Host {
        gs_seq_pos: gs.seq_pos,
        bundle_seq_pos: b.state.seq_pos,
        caps: gs.visit_cap.clone(),
        tags: gs.visit_pos_tags.clone(),
    }
}

/// Full snapshot of every owner (the arena slab and FA2 scratch only when `arena`), the host
/// cursors and the logits the trajectory returned.
fn snapshot(b: &Inkling2Bundle, gpu: &Gpu, arena: bool, logits: Vec<Vec<f32>>) -> Snap {
    let mut dev = BTreeMap::new();
    for (o, t) in dev_tensors(b) {
        if !arena && matches!(o, Owner::Slab | Owner::Fa2Lse | Owner::Fa2Oacc) {
            continue;
        }
        dev.insert(o, gpu.download_raw_bytes(t).expect("snapshot download"));
    }
    Snap {
        dev,
        host: host_of(b),
        logits,
    }
}

/// Restore the KV planes, conv histories and host cursors of `s0` (between trajectories only).
fn restore(b: &mut Inkling2Bundle, gpu: &Gpu, s0: &Snap) {
    for (o, t) in dev_tensors(b) {
        if matches!(o, Owner::Kv { .. } | Owner::Conv(_)) {
            gpu.memcpy_htod_auto(&t.buf, get(s0, o))
                .expect("restore upload");
        }
    }
    b.state.seq_pos = s0.host.bundle_seq_pos;
    let gs = b.gpu_state.as_mut().expect("gpu state");
    gs.seq_pos = s0.host.gs_seq_pos;
    gs.visit_cap = s0.host.caps.clone();
    gs.visit_pos_tags = s0.host.tags.clone();
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn fill(&mut self, out: &mut [u8]) {
        for c in out.chunks_mut(8) {
            let r = self.next().to_le_bytes();
            c.copy_from_slice(&r[..c.len()]);
        }
    }
}

/// Deterministic benign pattern into every physical KV byte: finite F16 values (|x| in
/// [0.125, 2)), Q8_0 blocks with finite scales and random quants. A step that reads a row
/// it should not read cannot hide behind zeros, and cannot produce NaN either.
fn seed_kv(b: &Inkling2Bundle, gpu: &Gpu, seed: u64) {
    let q8 = b.gpu_state.as_ref().unwrap().kv_codec.is_q8();
    for (o, t) in dev_tensors(b) {
        let Owner::Kv { visit, side, plane } = o else {
            continue;
        };
        let mut rng = Rng(seed
            ^ ((visit as u64) << 40 | (side as u64) << 32 | (plane as u64) << 24)
            ^ 0x9E37_79B9_7F4A_7C15);
        let mut buf = vec![0u8; t.byte_size()];
        rng.fill(&mut buf);
        if q8 {
            for blk in buf.chunks_mut(34) {
                if blk.len() == 34 {
                    blk[1] = (blk[1] & 0x80) | 0x30 | (blk[1] & 0x0F);
                }
            }
        } else {
            for pair in buf.chunks_mut(2) {
                pair[1] = (pair[1] & 0x80) | 0x30 | (pair[1] & 0x0F);
            }
        }
        gpu.memcpy_htod_auto(&t.buf, &buf).expect("seed upload");
    }
}

// ---------------------------------------------------------------------------
// Arms: the seam where O plugs in (C1)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ArmId {
    /// E: stock blocked HIP decode.
    Stock,
    /// F: the frozen one-row body through ordinary HIP launches.
    Frozen,
    /// R: the retained Redline PM4 tape.
    Redline,
    /// R through the load's serving state (C1, lab): the dormant tape beside O.
    #[cfg(feature = "lab")]
    ServedR,
    /// O: the owned whole-step program through the serving state's hook (C1, lab).
    #[cfg(feature = "lab")]
    Owned,
}

/// One arm id per position of a chain (E-only, R-only here; C1's mixed O,R,O / R,O,R plans use the
/// same type).
type Plan = Vec<ArmId>;

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct StepEv {
    arm: ArmId,
    route: &'static str,
    /// R evidence: the retained route actually replayed this position.
    replay: bool,
    launches: u64,
}

trait Arm {
    fn step(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv;
}

struct StockArm;
impl Arm for StockArm {
    fn step(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv {
        let fx = memory_effects::snapshot();
        *logits = forward_decode_gpu(b, gpu, tok, pos)
            .unwrap_or_else(|e| panic!("pos {pos}: stock decode: {e}"));
        let d = memory_effects::snapshot().since(fx);
        StepEv {
            arm: ArmId::Stock,
            route: "stock",
            replay: false,
            launches: d.launches as u64,
        }
    }
}

struct FrozenArm;
impl Arm for FrozenArm {
    fn step(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv {
        let fx = memory_effects::snapshot();
        forward_decode_frozen(b, gpu, tok, pos, logits)
            .unwrap_or_else(|e| panic!("pos {pos}: frozen decode: {e}"));
        let d = memory_effects::snapshot().since(fx);
        StepEv {
            arm: ArmId::Frozen,
            route: "frozen",
            replay: false,
            launches: d.launches as u64,
        }
    }
}

fn route_name(r: &Pm4Route) -> &'static str {
    match r {
        Pm4Route::Replay => "pm4-replay",
        Pm4Route::Recorded => "eager+record",
        Pm4Route::Warm => "eager(warm)",
        Pm4Route::Eager(_) => "eager(refused)",
    }
}

struct RedlineArm {
    p: DecodePm4,
    warm: bool,
    /// Measured (not arming) steps by route.
    replays: u64,
    recorded: u64,
    warm_steps: u64,
    arming_steps: u64,
    measuring: bool,
}

impl RedlineArm {
    fn new() -> Self {
        Self {
            p: DecodePm4::new(
                true,
                std::env::var("INKLING2_PM4_STREAM").as_deref() == Ok("1"),
            ),
            warm: false,
            replays: 0,
            recorded: 0,
            warm_steps: 0,
            arming_steps: 0,
            measuring: true,
        }
    }

    /// Hold a tape for the key of position `s` before the measured chain: real HIP tokens (warm,
    /// then record) at `s`, `s + 1` of the CURRENT state; the caller restores the pre-state
    /// afterwards. Returns the number of setup tokens.
    fn arm(&mut self, b: &mut Inkling2Bundle, gpu: &mut Gpu, toks: &[u32], s: usize) -> usize {
        ensure_decode_arena(gpu, b).expect("arena");
        let key = plan_decode_step(b, gpu, s)
            .expect("plan at the chain start")
            .key;
        self.measuring = false;
        let mut n = 0;
        for (q, &tok) in toks.iter().enumerate().skip(s).take(2) {
            let mut l = Vec::new();
            self.step(b, gpu, tok, q, &mut l);
            n += 1;
            if self.p.active_key() == Some(&key) {
                break;
            }
        }
        self.measuring = true;
        assert_eq!(
            self.p.active_key(),
            Some(&key),
            "could not arm the tape for the key of position {s} (the key changes within two tokens)"
        );
        n
    }
}

impl Arm for RedlineArm {
    fn step(
        &mut self,
        b: &mut Inkling2Bundle,
        gpu: &mut Gpu,
        tok: u32,
        pos: usize,
        logits: &mut Vec<f32>,
    ) -> StepEv {
        ensure_decode_arena(gpu, b).expect("arena");
        let plan = plan_decode_step(b, gpu, pos).expect("plan");
        let want = if self.p.active_key() == Some(&plan.key) {
            Pm4Route::Replay
        } else if self.warm {
            Pm4Route::Recorded
        } else {
            Pm4Route::Warm
        };
        gpu.replay.begin_replay_observation_window();
        let stats0 = self.p.stats().clone();
        let fx = memory_effects::snapshot();
        let rep = self
            .p
            .forward(b, gpu, tok, pos, logits)
            .unwrap_or_else(|e| panic!("pos {pos}: pm4 step failed: {e}"));
        let d = memory_effects::snapshot().since(fx);
        let stats1 = self.p.stats().clone();
        let obs = gpu.replay.replay_observation();
        assert_eq!(
            rep.route,
            want,
            "pos {pos}: route {} != predicted {}",
            route_name(&rep.route),
            route_name(&want)
        );
        match want {
            Pm4Route::Replay => {
                assert_eq!(
                    d.launches, 0,
                    "pos {pos}: a PM4 replay issues no HIP launch"
                );
                assert_eq!(
                    (d.htod, d.dtoh, d.dtod, d.memset),
                    (1, 1, 0, 0),
                    "pos {pos}: pm4 replay effects"
                );
                assert_eq!(
                    (obs.count, obs.first_position, obs.last_position, obs.failed),
                    (1, Some(pos), Some(pos), false),
                    "pos {pos}: retained-replay observation"
                );
                assert_eq!(
                    stats1.replays,
                    stats0.replays + 1,
                    "pos {pos}: replays counter delta"
                );
            }
            Pm4Route::Recorded => {
                assert!(
                    d.launches > 0,
                    "pos {pos}: a recording token is a real HIP token"
                );
                assert_eq!(
                    obs.count, 0,
                    "pos {pos}: a recording token is not a retained replay"
                );
                assert_eq!(stats1.recordings, stats0.recordings + 1);
                self.warm = true;
            }
            Pm4Route::Warm => {
                assert!(
                    d.launches > 0,
                    "pos {pos}: the warm token is a real HIP token"
                );
                assert_eq!(obs.count, 0);
                self.warm = true;
            }
            Pm4Route::Eager(_) => unreachable!(),
        }
        if self.measuring {
            match want {
                Pm4Route::Replay => self.replays += 1,
                Pm4Route::Recorded => self.recorded += 1,
                _ => self.warm_steps += 1,
            }
        } else {
            self.arming_steps += 1;
        }
        StepEv {
            arm: ArmId::Redline,
            route: route_name(&rep.route),
            replay: want == Pm4Route::Replay,
            launches: d.launches as u64,
        }
    }
}

struct Arms {
    stock: StockArm,
    frozen: FrozenArm,
    redline: RedlineArm,
}

impl Arms {
    fn new() -> Self {
        Self {
            stock: StockArm,
            frozen: FrozenArm,
            redline: RedlineArm::new(),
        }
    }
    fn get(&mut self, id: ArmId) -> &mut dyn Arm {
        match id {
            ArmId::Stock => &mut self.stock,
            ArmId::Frozen => &mut self.frozen,
            ArmId::Redline => &mut self.redline,
            #[cfg(feature = "lab")]
            ArmId::ServedR | ArmId::Owned => {
                panic!("{id:?} is a C1 arm; run it through the C1 arm set")
            }
        }
    }
}

/// Where `run_traj` gets its arms (the C0 set, or C1's serving-state set).
trait ArmSource {
    fn get(&mut self, id: ArmId) -> &mut dyn Arm;
}

impl ArmSource for Arms {
    fn get(&mut self, id: ArmId) -> &mut dyn Arm {
        Arms::get(self, id)
    }
}

struct Traj {
    logits: Vec<Vec<f32>>,
    evs: Vec<StepEv>,
}

/// Host cursors after a committed step at `pos`: every cap, the cursor and the written tag slot.
fn assert_committed(b: &Inkling2Bundle, pos: usize) {
    let gs = b.gpu_state.as_ref().unwrap();
    assert_eq!(gs.seq_pos, pos + 1, "pos {pos}: seq_pos");
    for v in 0..gs.visit_cap.len() {
        assert_eq!(gs.visit_cap[v], pos + 1, "pos {pos}: visit {v} cap");
        let slot = pos % gs.visit_rows[v];
        assert_eq!(
            gs.visit_pos_tags[v][slot], pos as u32,
            "pos {pos}: visit {v} tag"
        );
    }
}

/// One uninterrupted chain: no restore, scratch write or diagnostic read between positions; the
/// only device readback is each step's own product logits D2H.
fn run_traj(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    arms: &mut dyn ArmSource,
    plan: &Plan,
    toks: &[u32],
    (s, e): (usize, usize),
) -> Traj {
    assert_eq!(plan.len(), e - s + 1);
    let mut t = Traj {
        logits: Vec::new(),
        evs: Vec::new(),
    };
    for (i, pos) in (s..=e).enumerate() {
        let mut l = Vec::new();
        let ev = arms.get(plan[i]).step(b, gpu, toks[pos], pos, &mut l);
        assert_committed(b, pos);
        assert!(
            l.iter().all(|x| x.is_finite()),
            "pos {pos}: non-finite logits from {:?}",
            plan[i]
        );
        t.logits.push(l);
        t.evs.push(ev);
    }
    t
}

// ---------------------------------------------------------------------------
// Chains and required positions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct Chain {
    s: usize,
    e: usize,
    label: &'static str,
}

const BUCKET_EDGES: [usize; 6] = [128, 192, 1024, 2048, 4096, 8192];

/// Chains of one cap. `b` = the first position of a new live-context bucket (`n_full = b + 1`
/// opens it; 1024 is the SWA ring wrap); per `b`: prefill `b - 2` and feed `b - 2 ..= b + 2` (A,
/// crossing inside one tape: replay, replay, record, replay, replay) and prefill `b` and feed
/// `b ..= b + 2` (B: the first token after a real context-`b` prompt, replayed hot in the new
/// bucket), clipped to legal positions; a short prompt; 200 consecutive same-key steps; the last
/// three positions.
fn chains(cap: usize) -> Vec<Chain> {
    let mut v = vec![Chain {
        s: 3,
        e: 6,
        label: "short",
    }];
    for &b in BUCKET_EDGES.iter().filter(|&&b| b + 1 < cap) {
        v.push(Chain {
            s: b - 2,
            e: (b + 2).min(cap - 1),
            label: "edge-a",
        });
        v.push(Chain {
            s: b,
            e: (b + 2).min(cap - 1),
            label: "edge-b",
        });
    }
    if cap > 520 {
        v.push(Chain {
            s: 300,
            e: 499,
            label: "long200",
        });
    }
    v.push(Chain {
        s: cap - 3,
        e: cap - 1,
        label: "capm1",
    });
    v
}

/// Positions that must be measured as `Pm4Route::Replay` in both R runs of a cell.
fn required_replay_positions(cap: usize) -> BTreeSet<usize> {
    let mut s: BTreeSet<usize> = BTreeSet::new();
    s.insert(3);
    for &b in BUCKET_EDGES.iter().filter(|&&b| b + 1 < cap) {
        s.extend([b - 1, b, b + 1]);
    }
    s.extend([cap - 3, cap - 2, cap - 1]);
    if cap > 520 {
        s.extend([300, 499]);
    }
    s
}

// ---------------------------------------------------------------------------
// Receipts
// ---------------------------------------------------------------------------

struct Rec(Option<std::fs::File>);
impl Rec {
    fn new(name: &str) -> Self {
        Self::in_dir("M4BC0_OUT", name)
    }
    /// A receipt file in the directory named by the environment variable `var` (none when unset).
    fn in_dir(var: &str, name: &str) -> Self {
        Rec(std::env::var(var).ok().map(|d| {
            std::fs::create_dir_all(&d).ok();
            std::fs::File::create(std::path::Path::new(&d).join(name)).expect("receipt file")
        }))
    }
    fn line(&mut self, v: Value) {
        if let Some(f) = self.0.as_mut() {
            writeln!(f, "{v}").unwrap();
            f.flush().ok();
        }
    }
}

fn require(rec: &mut Rec, what: &str, r: &Result<Report, String>) -> Report {
    match r {
        Ok(rep) if rep.ok() => rep.clone(),
        Ok(rep) => {
            rec.line(json!({"fail": what, "report": rep.json()}));
            panic!(
                "MISMATCH {what}: {} differing values; first: {:?}",
                rep.total, rep.first
            );
        }
        Err(e) => {
            rec.line(json!({"fail": what, "error": e}));
            panic!("{what}: {e}");
        }
    }
}

// ---------------------------------------------------------------------------
// Cell driver
// ---------------------------------------------------------------------------

struct CellAcc {
    cov: Cov,
    replay_pos: [BTreeSet<usize>; 2],
    recorded_pos: BTreeSet<usize>,
    chains: usize,
    compares: u64,
    arming_tokens: u64,
}

const SEED_E_A: u32 = 11;
const SEED_FR_A: u32 = 12;
const SEED_E_B: u32 = 13;
const SEED_R_B: u32 = 14;

fn plan_of(arm: ArmId, n: usize) -> Plan {
    vec![arm; n]
}

fn evidence(evs: &[StepEv], s: usize) -> Value {
    json!(evs
        .iter()
        .enumerate()
        .map(|(i, e)| json!({"pos": s + i, "route": e.route, "replay": e.replay, "hip_launches": e.launches}))
        .collect::<Vec<_>>())
}

#[allow(clippy::too_many_arguments)]
fn run_chain(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    lay: &Layout,
    arms: &mut Arms,
    toks: &[u32],
    ch: &Chain,
    idx: usize,
    acc: &mut CellAcc,
    rec: &mut Rec,
) -> Option<(Snap, Snap, Snap, WriteSet)> {
    let (s, e) = (ch.s, ch.e);
    let n = e - s + 1;
    let ws = WriteSet::new(&lay.spec.visit_rows, s, e);
    eprintln!("chain {idx} {} {s}..={e}", ch.label);
    reset(b, gpu);
    seed_kv(b, gpu, 0xC0DE_0000 + idx as u64);
    prefill(b, gpu, &toks[..s]);
    let s0 = snapshot(b, gpu, false, Vec::new());
    let mut cov = Cov::new(lay.spec.n_visits);

    // E (stock), seed A.
    restore(b, gpu, &s0);
    poison(b, gpu, SEED_E_A);
    let t_ea = run_traj(b, gpu, arms, &plan_of(ArmId::Stock, n), toks, (s, e));
    let e_a = snapshot(b, gpu, false, t_ea.logits);

    // F (frozen eager), the equal-seed twin of R.
    restore(b, gpu, &s0);
    poison(b, gpu, SEED_FR_A);
    let t_f = run_traj(b, gpu, arms, &plan_of(ArmId::Frozen, n), toks, (s, e));
    let f = snapshot(b, gpu, true, t_f.logits);

    // R, seed A: arm, restore the prefix once, run.
    restore(b, gpu, &s0);
    acc.arming_tokens += arms.redline.arm(b, gpu, toks, s) as u64;
    restore(b, gpu, &s0);
    poison(b, gpu, SEED_FR_A);
    let t_ra = run_traj(b, gpu, arms, &plan_of(ArmId::Redline, n), toks, (s, e));
    let r_a = snapshot(b, gpu, true, t_ra.logits);

    // E again, seed B.
    restore(b, gpu, &s0);
    poison(b, gpu, SEED_E_B);
    let t_eb = run_traj(b, gpu, arms, &plan_of(ArmId::Stock, n), toks, (s, e));
    let e_b = snapshot(b, gpu, false, t_eb.logits);

    // R again, seed B.
    restore(b, gpu, &s0);
    acc.arming_tokens += arms.redline.arm(b, gpu, toks, s) as u64;
    restore(b, gpu, &s0);
    poison(b, gpu, SEED_R_B);
    let t_rb = run_traj(b, gpu, arms, &plan_of(ArmId::Redline, n), toks, (s, e));
    let r_b = snapshot(b, gpu, true, t_rb.logits);

    // R evidence per position.
    for (k, evs) in [&t_ra.evs, &t_rb.evs].into_iter().enumerate() {
        for (i, ev) in evs.iter().enumerate() {
            if ev.replay {
                acc.replay_pos[k].insert(s + i);
            } else {
                acc.recorded_pos.insert(s + i);
            }
        }
    }

    let mut line = json!({
        "chain": idx, "label": ch.label, "s": s, "e": e,
        "layout_digest": lay.digest,
        "r_a": evidence(&t_ra.evs, s), "r_b": evidence(&t_rb.evs, s),
        "logits_sha256_e": e_a.logits.iter().map(|l| sha(f32_bytes(l))).collect::<Vec<_>>(),
    });
    let mut results = serde_json::Map::new();
    let pairs: [(&str, &Snap, &Snap, Classes); 5] = [
        ("E_a vs R_a", &e_a, &r_a, PAIR_STATE),
        ("E_b vs R_b", &e_b, &r_b, PAIR_STATE),
        ("E_a vs E_b", &e_a, &e_b, PAIR_STATE),
        ("R_a vs R_b (named arena rows)", &r_a, &r_b, PAIR_SEEDS),
        (
            "F vs R_a (equal seed, full slab + FA2)",
            &f,
            &r_a,
            PAIR_EQSEED,
        ),
    ];
    for (name, w, g, cl) in pairs {
        let r = compare_checked(lay, w, g, &cl, &ws, &mut cov);
        let rep = require(rec, &format!("chain {idx} {s}..={e}: {name}"), &r);
        results.insert(name.into(), rep.json());
        acc.compares += 1;
    }
    for (name, snap) in [
        ("E_a", &e_a),
        ("F", &f),
        ("R_a", &r_a),
        ("E_b", &e_b),
        ("R_b", &r_b),
    ] {
        let rep = check_vs_pre(lay, &s0, snap, &ws, &mut cov);
        let r: Result<Report, String> = Ok(rep);
        let rep = require(
            rec,
            &format!("chain {idx} {s}..={e}: {name} vs pre-state"),
            &r,
        );
        results.insert(format!("{name} vs pre"), rep.json());
        acc.compares += 1;
    }
    line["compares"] = Value::Object(results);
    line["replays_measured"] = json!([
        t_ra.evs.iter().filter(|e| e.replay).count(),
        t_rb.evs.iter().filter(|e| e.replay).count()
    ]);
    rec.line(line);
    acc.cov.merge(&cov);
    acc.chains += 1;
    if ch.label == "capm1" || ch.label == "long200" {
        Some((e_b, r_b, r_a, ws))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Mechanism (d): post-run byte flips and their clean controls
// ---------------------------------------------------------------------------

enum Target {
    Dev { owner: Owner, off: usize },
    Tag { visit: usize, slot: usize },
    Cap { visit: usize },
    Cursor,
    Logit { step: usize, idx: usize },
    SlabRow { name: String, rel: usize },
}

struct FlipSpec {
    name: String,
    target: Target,
    expect: Site,
    /// Which reference the flipped R' is compared against.
    vs_state: bool,
}

fn flip_specs(lay: &Layout, e: usize, n_steps: usize, full: bool) -> Vec<FlipSpec> {
    let s = &lay.spec;
    let q8 = s.q8;
    let v_full = (0..s.n_visits)
        .find(|&v| s.visit_rows[v] == s.max_seq)
        .unwrap();
    let v_swa = (0..s.n_visits)
        .find(|&v| s.visit_rows[v] < s.max_seq)
        .unwrap();
    let kv = |visit: usize, side: u8, plane: usize, row: usize, in_row: usize| {
        let spec =
            s.kv.iter()
                .find(|k| {
                    k.owner
                        == Owner::Kv {
                            visit: visit as u8,
                            side,
                            plane: plane as u8,
                        }
                })
                .unwrap();
        (
            Target::Dev {
                owner: spec.owner,
                off: row * spec.row_bytes + in_row,
            },
            kv_site(q8, spec, row * spec.row_bytes + in_row),
        )
    };
    let plane_of = |p: usize| if q8 { 0 } else { p };
    let (row_k, row_v) = (e % s.visit_rows[v_full], e % s.visit_rows[v_swa]);
    let unused = if e + 1 < s.max_seq { s.max_seq - 1 } else { 0 };
    let mut out = Vec::new();
    let mut add = |name: &str, t: (Target, Site), vs_state: bool| {
        out.push(FlipSpec {
            name: name.into(),
            target: t.0,
            expect: t.1,
            vs_state,
        })
    };
    add(
        "K write slot, full visit",
        kv(v_full, 0, plane_of(2), row_k, if q8 { 209 } else { 17 }),
        true,
    );
    add(
        "V write slot, SWA visit",
        kv(v_swa, 1, plane_of(5), row_v, if q8 { 777 } else { 100 }),
        true,
    );
    add(
        if e + 1 < s.max_seq {
            "K unused row (past the last position), full visit"
        } else {
            "K row 0 (live, unwritten by the chain), full visit"
        },
        kv(v_full, 0, plane_of(0), unused, 3),
        true,
    );
    if q8 {
        // First byte of the scale of block 1 of head 3: one Q8_0 scale.
        add(
            "Q8 scale, V write slot, full visit",
            kv(v_full, 1, 0, row_k, 3 * 136 + 34),
            true,
        );
    }
    add(
        "conv word",
        (
            Target::Dev {
                owner: Owner::Conv(20),
                off: 6656 * 4 + 5 * 4 + 3,
            },
            Site::Conv {
                visit: 20,
                elem: 6656 + 5,
                byte: 3,
            },
        ),
        true,
    );
    add(
        "logit bit, last position",
        (
            Target::Logit {
                step: n_steps - 1,
                idx: 12345,
            },
            Site::Logit {
                step: n_steps - 1,
                idx: 12345,
            },
        ),
        true,
    );
    add(
        "tag slot",
        (
            Target::Tag { visit: 3, slot: 5 },
            Site::Tag { visit: 3, slot: 5 },
        ),
        true,
    );
    add(
        "visit cap",
        (Target::Cap { visit: 7 }, Site::Cap { visit: 7 }),
        true,
    );
    add(
        "host cursor",
        (Target::Cursor, Site::Cursor { name: "gs.seq_pos" }),
        true,
    );
    add(
        "named arena row (hidden)",
        (
            Target::SlabRow {
                name: "hidden".into(),
                rel: 5,
            },
            Site::Slab {
                name: "hidden".into(),
                off: 5,
            },
        ),
        false,
    );
    if !full {
        out.retain(|f| f.name.contains("unused"));
    }
    out
}

/// Flip one byte/word of the post-run state of R', localise it, pair it with a clean control.
#[allow(clippy::too_many_arguments)]
fn sensitivity(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    lay: &Layout,
    ws: &WriteSet,
    e_b: &Snap,
    r_b: &Snap,
    r_a: &Snap,
    e: usize,
    full: bool,
    rec: &mut Rec,
    cov: &mut Cov,
) -> usize {
    let specs = flip_specs(lay, e, r_b.logits.len(), full);
    let mut n = 0;
    for f in &specs {
        let (refsnap, cl) = if f.vs_state {
            (e_b, PAIR_STATE)
        } else {
            (r_a, PAIR_SEEDS)
        };
        // Clean control first (the same pair, nothing flipped).
        let c = compare_checked(lay, refsnap, r_b, &cl, ws, cov);
        let control = require(rec, &format!("sensitivity control before {}", f.name), &c);
        // Apply.
        let mut orig_byte = 0u8;
        let mut orig_u64 = 0u64;
        match &f.target {
            Target::Dev { owner, off } => {
                orig_byte = get(r_b, *owner)[*off];
                let (_, t) = dev_tensors(b)
                    .into_iter()
                    .find(|(o, _)| o == owner)
                    .unwrap();
                gpu.memcpy_htod_auto(&t.buf.byte_view(*off, 1), &[orig_byte ^ 0x01])
                    .expect("flip");
            }
            Target::SlabRow { name, rel } => {
                let (_, off, _) = lay.spec.slab_named.iter().find(|n| &n.0 == name).unwrap();
                orig_byte = get(r_b, Owner::Slab)[off + rel];
                let (_, t) = dev_tensors(b)
                    .into_iter()
                    .find(|(o, _)| *o == Owner::Slab)
                    .unwrap();
                gpu.memcpy_htod_auto(&t.buf.byte_view(off + rel, 1), &[orig_byte ^ 0x01])
                    .expect("flip");
            }
            Target::Tag { visit, slot } => {
                let gs = b.gpu_state.as_mut().unwrap();
                orig_u64 = gs.visit_pos_tags[*visit][*slot] as u64;
                gs.visit_pos_tags[*visit][*slot] ^= 1;
            }
            Target::Cap { visit } => {
                let gs = b.gpu_state.as_mut().unwrap();
                orig_u64 = gs.visit_cap[*visit] as u64;
                gs.visit_cap[*visit] ^= 1;
            }
            Target::Cursor => {
                let gs = b.gpu_state.as_mut().unwrap();
                orig_u64 = gs.seq_pos as u64;
                gs.seq_pos ^= 1;
            }
            Target::Logit { .. } => {}
        }
        let mut flipped = snapshot(b, gpu, true, r_b.logits.clone());
        if let Target::Logit { step, idx } = &f.target {
            let l = &mut flipped.logits[*step][*idx];
            *l = f32::from_bits(l.to_bits() ^ 0x0040_0000);
        }
        let got = compare_checked(lay, refsnap, &flipped, &cl, ws, cov);
        // Revert before judging, so a failed judgement leaves the state sound.
        match &f.target {
            Target::Dev { owner, off } => {
                let (_, t) = dev_tensors(b)
                    .into_iter()
                    .find(|(o, _)| o == owner)
                    .unwrap();
                gpu.memcpy_htod_auto(&t.buf.byte_view(*off, 1), &[orig_byte])
                    .expect("unflip");
            }
            Target::SlabRow { name, rel } => {
                let (_, off, _) = lay.spec.slab_named.iter().find(|n| &n.0 == name).unwrap();
                let (_, t) = dev_tensors(b)
                    .into_iter()
                    .find(|(o, _)| *o == Owner::Slab)
                    .unwrap();
                gpu.memcpy_htod_auto(&t.buf.byte_view(off + rel, 1), &[orig_byte])
                    .expect("unflip");
            }
            Target::Tag { visit, slot } => {
                b.gpu_state.as_mut().unwrap().visit_pos_tags[*visit][*slot] = orig_u64 as u32;
            }
            Target::Cap { visit } => {
                b.gpu_state.as_mut().unwrap().visit_cap[*visit] = orig_u64 as usize;
            }
            Target::Cursor => {
                b.gpu_state.as_mut().unwrap().seq_pos = orig_u64 as usize;
            }
            Target::Logit { .. } => {}
        }
        let rep = got.unwrap_or_else(|er| panic!("sensitivity {}: {er}", f.name));
        let located = rep.total == 1 && rep.first.first().map(|d| &d.site) == Some(&f.expect);
        // Clean control after the revert: the state is the run's again.
        let back = snapshot(b, gpu, true, r_b.logits.clone());
        let c2 = compare_checked(lay, refsnap, &back, &cl, ws, cov);
        let after = require(rec, &format!("sensitivity control after {}", f.name), &c2);
        rec.line(json!({
            "sensitivity": f.name,
            "expected_site": format!("{:?}", f.expect),
            "flip_report": rep.json(),
            "localised_exactly": located,
            "control_before_total": control.total,
            "control_after_total": after.total,
        }));
        assert!(
            located,
            "sensitivity {}: expected exactly one difference at {:?}, got {} differences, first {:?}",
            f.name, f.expect, rep.total, rep.first
        );
        n += 1;
    }
    n
}

#[allow(clippy::too_many_arguments)]
fn refusal_at_cap(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    lay: &Layout,
    arms: &mut Arms,
    toks: &[u32],
    cap: usize,
    after_chain: &Snap,
    rec: &mut Rec,
) {
    let before_stats = arms.redline.p.stats().clone();
    let mut l = Vec::new();
    let er = arms
        .redline
        .p
        .forward(b, gpu, toks[cap - 1], cap, &mut l)
        .expect_err("pm4 at p = cap must refuse");
    let es =
        forward_decode_gpu(b, gpu, toks[cap - 1], cap).expect_err("stock at p = cap must refuse");
    let s = arms.redline.p.stats();
    assert_eq!(
        (s.replays, s.recordings, s.eager_steps, s.releases),
        (
            before_stats.replays,
            before_stats.recordings,
            before_stats.eager_steps,
            before_stats.releases
        ),
        "a refusal at p = cap executed nothing"
    );
    let ws = WriteSet::new(&lay.spec.visit_rows, cap - 1, cap - 1);
    let now = snapshot(b, gpu, false, Vec::new());
    let mut cov = Cov::new(lay.spec.n_visits);
    let cl = Classes {
        logits: false,
        host: true,
        kv_conv: true,
        ro: true,
        slab: SlabMode::Off,
        fa2: false,
    };
    let r = compare_checked(lay, after_chain, &now, &cl, &ws, &mut cov);
    require(rec, "state unchanged after the refusals at p = cap", &r);
    rec.line(json!({"refusal_at_cap": cap, "pm4": er, "stock": es, "state_unchanged": true}));
}

fn env_flag(k: &str) -> bool {
    std::env::var(k).as_deref() == Ok("1")
}

fn run_cell(codec: Inkling2KvCodec, cap: usize) {
    let tag = format!(
        "{}_{cap}",
        if codec == Inkling2KvCodec::Q8 {
            "q8"
        } else {
            "f16"
        }
    );
    let mut rec = Rec::new(&format!("c0-{tag}.jsonl"));
    let mut gpu = Gpu::init().expect("gpu");
    assert!(
        pm4_dev_opt_in(&gpu),
        "run with HIPFIRE_REPLAY_BACKEND=redline HIPFIRE_REPLAY_TRANSPORT=pm4 on gfx1201 or gfx1100"
    );
    assert!(
        !graph_dev_opt_in(&gpu),
        "the oracle runs with HIPFIRE_GRAPH=0; the graph opt-in must read false"
    );
    let mut b = load_kv(&mut gpu, cap, codec);
    ensure_decode_arena(&mut gpu, &mut b).expect("arena");
    let toks = tokens(cap + 16);
    // Prime the shared scratch to its prefill high-water and the modules of both eager bodies;
    // later growth would only re-key the tape (the arm step re-records, the route is predicted
    // from the live key).
    reset(&mut b, &mut gpu);
    seed_kv(&b, &gpu, 0xC0DE_FFFF);
    let n0 = (cap - 1).min(2052);
    prefill(&mut b, &mut gpu, &toks[..n0]);
    forward_decode_gpu(&mut b, &mut gpu, toks[n0], n0).expect("prime stock");
    let spec = spec_from(&b);
    let lay = Layout::freeze(spec);
    eprintln!(
        "cell {tag}: layout digest {}, {} KV planes, slab {} B, {} named arena rows",
        lay.digest,
        lay.spec.kv.len(),
        lay.spec.slab_len,
        lay.spec.slab_named.len()
    );
    let mut arms = Arms::new();
    let mut acc = CellAcc {
        cov: Cov::new(lay.spec.n_visits),
        replay_pos: [BTreeSet::new(), BTreeSet::new()],
        recorded_pos: BTreeSet::new(),
        chains: 0,
        compares: 0,
        arming_tokens: 0,
    };
    rec.line(json!({
        "cell": tag, "cap": cap, "codec": format!("{codec:?}"), "layout_digest": lay.digest,
        "n_kv_planes": lay.spec.kv.len(), "slab_len": lay.spec.slab_len,
        "named_arena_rows": lay.spec.slab_named.iter().map(|n| json!([n.0, n.1, n.2])).collect::<Vec<_>>(),
        "chains": chains(cap).iter().map(|c| json!([c.label, c.s, c.e])).collect::<Vec<_>>(),
    }));
    let mut last = None;
    let mut flips = 0usize;
    for (i, ch) in chains(cap).iter().enumerate() {
        if let Some((e_b, r_b, r_a, ws)) = run_chain(
            &mut b, &mut gpu, &lay, &mut arms, &toks, ch, i, &mut acc, &mut rec,
        ) {
            if ch.label == "capm1" {
                last = Some(((e_b, r_b, r_a, ws), ch.clone()));
            } else {
                // The device holds R's final state of this chain (positions below the cap, so
                // rows past the last position are unused): flip one such row only.
                flips += sensitivity(
                    &mut b,
                    &mut gpu,
                    &lay,
                    &ws,
                    &e_b,
                    &r_b,
                    &r_a,
                    ch.e,
                    false,
                    &mut rec,
                    &mut acc.cov,
                );
            }
        }
    }
    let ((e_b, r_b, r_a, ws), ch) = last.expect("the cap-1 chain ran");
    // The device holds R's final state of the cap-1 chain: the sensitivity rows flip it in place.
    flips += sensitivity(
        &mut b,
        &mut gpu,
        &lay,
        &ws,
        &e_b,
        &r_b,
        &r_a,
        ch.e,
        true,
        &mut rec,
        &mut acc.cov,
    );
    refusal_at_cap(
        &mut b, &mut gpu, &lay, &mut arms, &toks, cap, &r_b, &mut rec,
    );

    // Cell-level coverage and evidence.
    let mut problems: Vec<String> = Vec::new();
    for k in [
        "logits",
        "kv.k",
        "kv.v",
        "kv.written",
        "kv.untouched",
        "conv",
        "host.cursors",
        "host.caps",
        "host.tags",
        "slab.named",
        "slab.full",
        "fa2",
        "ro",
        "pre.kv_untouched",
        "pre.written_changed",
        "pre.conv_changed",
        "pre.ro",
    ] {
        if acc.cov.get(k) == 0 {
            problems.push(format!("owner class {k}: zero compared values"));
        }
    }
    for v in 0..lay.spec.n_visits {
        if acc.cov.kv_visit[v] == 0 || acc.cov.conv_visit[v] == 0 {
            problems.push(format!("visit {v}: zero K/V or conv coverage"));
        }
    }
    for (k, set) in acc.replay_pos.iter().enumerate() {
        for p in required_replay_positions(cap) {
            if !set.contains(&p) {
                problems.push(format!(
                    "required position {p} never measured as Pm4Route::Replay in R run {k}"
                ));
            }
        }
    }
    let r = &arms.redline;
    if r.replays == 0 {
        problems.push("no measured replay".into());
    }
    if r.p.stats().replays < r.replays {
        problems.push("replays counter below the measured replays".into());
    }
    let summary = json!({
        "summary": tag, "cap": cap, "chains": acc.chains, "compares": acc.compares,
        "flips_localised": flips,
        "measured_replays": r.replays, "measured_recorded": r.recorded, "measured_warm": r.warm_steps,
        "arming_tokens": acc.arming_tokens, "replays_counter": r.p.stats().replays,
        "recordings_counter": r.p.stats().recordings,
        "coverage_bytes": acc.cov.by_class.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>(),
        "kv_visit_bytes_min": acc.cov.kv_visit.iter().min(), "conv_visit_bytes_min": acc.cov.conv_visit.iter().min(),
        "replay_positions": acc.replay_pos[0].iter().collect::<Vec<_>>(),
        "recorded_positions": acc.recorded_pos.iter().collect::<Vec<_>>(),
        "problems": problems.clone(),
        "arming_steps": r.arming_steps,
    });
    rec.line(summary.clone());
    eprintln!("{summary}");
    arms.redline.p.release(&mut gpu).expect("release the tape");
    assert!(problems.is_empty(), "cell {tag}: {problems:?}");
    eprintln!("m4b_handover_hw {tag}: E == R bitwise (full state), {flips} flips localised with clean controls");
}

fn cell(codec: Inkling2KvCodec, cap: usize) {
    if env_flag("M4BC0_SKIP") {
        return;
    }
    run_cell(codec, cap);
}

macro_rules! cells {
    ($($name:ident: $codec:expr, $cap:expr;)*) => {$(
        #[test]
        #[ignore = "needs the typed-XTS artifact on a gfx1100 (or gfx1201) card, PM4 opt-in"]
        fn $name() { cell($codec, $cap); }
    )*};
}

cells! {
    m4b_c0_f16_2053: Inkling2KvCodec::F16, 2053;
    m4b_c0_f16_4100: Inkling2KvCodec::F16, 4100;
    m4b_c0_f16_8200: Inkling2KvCodec::F16, 8200;
    m4b_c0_q8_2053: Inkling2KvCodec::Q8, 2053;
    m4b_c0_q8_4100: Inkling2KvCodec::Q8, 4100;
    m4b_c0_q8_8200: Inkling2KvCodec::Q8, 8200;
}

// ---------------------------------------------------------------------------
// C1: the owned program's cells, handover edges and plants (lab)
// ---------------------------------------------------------------------------

#[cfg(feature = "lab")]
#[path = "m4b_c1/mod.rs"]
mod c1;

// ---------------------------------------------------------------------------
// CPU self-checks (no hardware)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod cpu {
    use super::*;

    fn spec(q8: bool) -> Spec {
        let (n_visits, max_seq) = (4usize, 40usize);
        let visit_rows = vec![max_seq, 16, max_seq, 16];
        let row_bytes = if q8 { 1088 } else { 256 };
        let planes = if q8 { 1 } else { 2 };
        let mut kv = Vec::new();
        for (v, &rows) in visit_rows.iter().enumerate() {
            for side in 0..2u8 {
                for p in 0..planes {
                    kv.push(KvSpec {
                        owner: Owner::Kv {
                            visit: v as u8,
                            side,
                            plane: p as u8,
                        },
                        rows,
                        row_bytes,
                    });
                }
            }
        }
        Spec {
            q8,
            max_seq,
            n_visits,
            visit_rows,
            kv,
            conv_bytes: vec![96; n_visits],
            slab_len: 512,
            slab_named: vec![("x0".into(), 0, 64), ("hidden".into(), 128, 64)],
            fa2_lse: 32,
            fa2_oacc: 64,
            ro: vec![("ro0".into(), 16), ("ro1".into(), 8)],
        }
    }

    fn random_snap(lay: &Layout, seed: u64, steps: usize) -> Snap {
        let mut rng = Rng(seed | 1);
        let mut dev = BTreeMap::new();
        let mut put = |o: Owner, n: usize| {
            let mut v = vec![0u8; n];
            rng.fill(&mut v);
            dev.insert(o, v);
        };
        for k in &lay.spec.kv {
            put(k.owner, k.bytes());
        }
        for v in 0..lay.spec.n_visits {
            put(Owner::Conv(v as u8), lay.spec.conv_bytes[v]);
        }
        put(Owner::Slab, lay.spec.slab_len);
        put(Owner::Fa2Lse, lay.spec.fa2_lse);
        put(Owner::Fa2Oacc, lay.spec.fa2_oacc);
        for (i, (_, l)) in lay.spec.ro.iter().enumerate() {
            put(Owner::Ro(i as u8), *l);
        }
        let host = Host {
            gs_seq_pos: 20,
            bundle_seq_pos: 0,
            caps: vec![20; lay.spec.n_visits],
            tags: lay
                .spec
                .visit_rows
                .iter()
                .map(|&r| (0..r as u32).collect())
                .collect(),
        };
        let logits = (0..steps)
            .map(|s| (0..64).map(|i| (s * 64 + i) as f32 * 0.25).collect())
            .collect();
        Snap { dev, host, logits }
    }

    fn all() -> Classes {
        PAIR_EQSEED
    }

    #[test]
    fn clean_pair_passes_with_exact_nonzero_coverage() {
        for q8 in [false, true] {
            let lay = Layout::freeze(spec(q8));
            let a = random_snap(&lay, 7, 3);
            let b = a.clone();
            let ws = WriteSet::new(&lay.spec.visit_rows, 18, 20);
            let mut cov = Cov::new(lay.spec.n_visits);
            let r = compare_checked(&lay, &a, &b, &all(), &ws, &mut cov).unwrap();
            assert!(r.ok(), "{r:?}");
            for k in [
                "logits",
                "kv.k",
                "kv.v",
                "kv.written",
                "kv.untouched",
                "conv",
                "slab.full",
                "fa2",
                "ro",
                "host.tags",
            ] {
                assert!(cov.get(k) > 0, "{k}");
            }
            assert!(cov.kv_visit.iter().all(|&x| x > 0));
        }
    }

    #[test]
    fn zero_compared_values_is_not_a_pass() {
        let mut sp = spec(false);
        sp.kv.clear();
        sp.conv_bytes = vec![0; sp.n_visits];
        let lay = Layout::freeze(sp);
        let a = random_snap(&lay, 3, 2);
        let ws = WriteSet::new(&lay.spec.visit_rows, 18, 20);
        let mut cov = Cov::new(lay.spec.n_visits);
        let e = compare_checked(&lay, &a, &a.clone(), &PAIR_STATE, &ws, &mut cov).unwrap_err();
        assert!(e.contains("zero compared"), "{e}");
        // No logits at all is not a pass either.
        let lay = Layout::freeze(spec(false));
        let mut a = random_snap(&lay, 3, 0);
        a.logits.clear();
        let e = compare_checked(&lay, &a, &a.clone(), &PAIR_STATE, &ws, &mut cov).unwrap_err();
        assert!(e.contains("zero compared"), "{e}");
    }

    /// Every mechanism-(d) flip is localised exactly (one difference, its own coordinates); the
    /// clean control passes before and after.
    #[test]
    fn single_flips_are_localised_exactly() {
        for q8 in [false, true] {
            let lay = Layout::freeze(spec(q8));
            let ws = WriteSet::new(&lay.spec.visit_rows, 18, 20);
            let base = random_snap(&lay, 11, 3);
            let mut cov = Cov::new(lay.spec.n_visits);
            let clean = compare_checked(&lay, &base, &base.clone(), &all(), &ws, &mut cov).unwrap();
            assert!(clean.ok());
            let row_bytes = if q8 { 1088 } else { 256 };
            let planes = if q8 { 1 } else { 2 };
            let mut cases: Vec<(Owner, usize)> = Vec::new();
            for visit in [0u8, 1] {
                for side in 0..2u8 {
                    for plane in 0..planes as u8 {
                        for row in [0usize, 4, 15] {
                            for in_row in [0usize, 3, 33, 34, 135, 136, row_bytes - 1] {
                                cases.push((
                                    Owner::Kv { visit, side, plane },
                                    row * row_bytes + in_row,
                                ));
                            }
                        }
                    }
                }
            }
            for (owner, off) in cases {
                let mut got = base.clone();
                got.dev.get_mut(&owner).unwrap()[off] ^= 0x01;
                let r = compare_checked(&lay, &base, &got, &all(), &ws, &mut cov).unwrap();
                assert_eq!(r.total, 1, "{owner:?}+{off}");
                let spec = lay.spec.kv.iter().find(|k| k.owner == owner).unwrap();
                assert_eq!(r.first[0].site, kv_site(q8, spec, off), "{owner:?}+{off}");
                let Site::Kv {
                    visit,
                    side,
                    plane,
                    row,
                    in_row,
                    ..
                } = &r.first[0].site
                else {
                    panic!()
                };
                let Owner::Kv {
                    visit: v,
                    side: s,
                    plane: p,
                } = owner
                else {
                    panic!()
                };
                assert_eq!(
                    (*visit, *side, *plane, *row, *in_row),
                    (v as usize, s, p as usize, off / row_bytes, off % row_bytes)
                );
                if q8 {
                    let Site::Kv { head, blk, .. } = &r.first[0].site else {
                        panic!()
                    };
                    assert_eq!(*head, Some((off % row_bytes) / 136));
                    assert_eq!(*blk, Some(((off % row_bytes) % 136) / 34));
                }
            }
            // Conv, logits, tags, caps, cursors, slab, FA2, read-only tables.
            let mut got = base.clone();
            got.dev.get_mut(&Owner::Conv(2)).unwrap()[13] ^= 0x80;
            let r = compare_checked(&lay, &base, &got, &all(), &ws, &mut cov).unwrap();
            assert_eq!(
                (r.total, &r.first[0].site),
                (
                    1,
                    &Site::Conv {
                        visit: 2,
                        elem: 3,
                        byte: 1
                    }
                )
            );
            let mut got = base.clone();
            got.logits[2][17] = f32::from_bits(got.logits[2][17].to_bits() ^ 1);
            let r = compare_checked(&lay, &base, &got, &all(), &ws, &mut cov).unwrap();
            assert_eq!(
                (r.total, &r.first[0].site),
                (1, &Site::Logit { step: 2, idx: 17 })
            );
            let mut got = base.clone();
            got.host.tags[1][9] ^= 1;
            got.host.caps[3] += 1;
            got.host.gs_seq_pos += 1;
            let r = compare_checked(&lay, &base, &got, &all(), &ws, &mut cov).unwrap();
            assert_eq!(r.total, 3);
            let mut got = base.clone();
            got.dev.get_mut(&Owner::Slab).unwrap()[130] ^= 1;
            let named = compare_checked(&lay, &base, &got, &PAIR_SEEDS, &ws, &mut cov).unwrap();
            assert_eq!(
                (named.total, &named.first[0].site),
                (
                    1,
                    &Site::Slab {
                        name: "hidden".into(),
                        off: 2
                    }
                )
            );
            got.dev.get_mut(&Owner::Slab).unwrap()[130] ^= 1;
            got.dev.get_mut(&Owner::Slab).unwrap()[300] ^= 1;
            // Dead slab bytes differ across seeds by design: the named mask does not see them,
            // the equal-seed full compare does.
            assert!(
                compare_checked(&lay, &base, &got, &PAIR_SEEDS, &ws, &mut cov)
                    .unwrap()
                    .ok()
            );
            let full = compare_checked(&lay, &base, &got, &PAIR_EQSEED, &ws, &mut cov).unwrap();
            assert_eq!(
                (full.total, &full.first[0].site),
                (1, &Site::SlabDead { off: 300 })
            );
            let mut got = base.clone();
            got.dev.get_mut(&Owner::Fa2Oacc).unwrap()[5] ^= 4;
            let r = compare_checked(&lay, &base, &got, &PAIR_EQSEED, &ws, &mut cov).unwrap();
            assert_eq!(
                (r.total, &r.first[0].site),
                (
                    1,
                    &Site::Fa2 {
                        which: "oacc",
                        off: 5
                    }
                )
            );
            let mut got = base.clone();
            got.dev.get_mut(&Owner::Ro(1)).unwrap()[2] ^= 1;
            let r = compare_checked(&lay, &base, &got, &all(), &ws, &mut cov).unwrap();
            assert_eq!(
                (r.total, &r.first[0].site),
                (1, &Site::Ro { idx: 1, off: 2 })
            );
        }
    }

    #[test]
    fn pre_state_check_catches_stray_and_missing_writes() {
        let lay = Layout::freeze(spec(false));
        let ws = WriteSet::new(&lay.spec.visit_rows, 18, 20);
        let pre = random_snap(&lay, 5, 0);
        // A clean trajectory: written rows changed, conv changed, everything else untouched.
        let mut post = pre.clone();
        for k in &lay.spec.kv {
            for &r in &ws.rows[k.visit()] {
                for i in 0..k.row_bytes {
                    post.dev.get_mut(&k.owner).unwrap()[r * k.row_bytes + i] ^= 0x55;
                }
            }
        }
        for v in 0..lay.spec.n_visits {
            post.dev.get_mut(&Owner::Conv(v as u8)).unwrap()[0] ^= 1;
        }
        let mut cov = Cov::new(lay.spec.n_visits);
        assert!(check_vs_pre(&lay, &pre, &post, &ws, &mut cov).ok());
        assert!(cov.get("pre.kv_untouched") > 0 && cov.get("pre.ro") > 0);
        // A stray write to an unused row (visit 0 is full: row 30 is past the chain).
        let mut stray = post.clone();
        stray
            .dev
            .get_mut(&Owner::Kv {
                visit: 0,
                side: 0,
                plane: 1,
            })
            .unwrap()[30 * 256 + 9] ^= 1;
        let r = check_vs_pre(&lay, &pre, &stray, &ws, &mut cov);
        assert_eq!(r.total, 1);
        assert_eq!(
            r.first[0].site,
            kv_site(
                false,
                lay.spec
                    .kv
                    .iter()
                    .find(|k| k.owner
                        == Owner::Kv {
                            visit: 0,
                            side: 0,
                            plane: 1
                        })
                    .unwrap(),
                30 * 256 + 9
            )
        );
        // A missing write: visit 2's V rows unchanged.
        let mut missing = post.clone();
        for k in lay
            .spec
            .kv
            .iter()
            .filter(|k| k.visit() == 2 && k.side() == 1)
        {
            missing.dev.insert(k.owner, pre.dev[&k.owner].clone());
        }
        let r = check_vs_pre(&lay, &pre, &missing, &ws, &mut cov);
        assert_eq!(
            (r.total, &r.first[0].site),
            (1, &Site::NoWrite { visit: 2, side: 1 })
        );
        // A modified read-only table.
        let mut ro = post.clone();
        ro.dev.get_mut(&Owner::Ro(0)).unwrap()[1] ^= 2;
        assert_eq!(check_vs_pre(&lay, &pre, &ro, &ws, &mut cov).total, 1);
    }

    #[test]
    fn chains_cover_the_required_positions_for_every_cap() {
        for cap in [2053usize, 4100, 8200] {
            let cs = chains(cap);
            for c in &cs {
                assert!(c.s <= c.e && c.e < cap, "{c:?}");
            }
            // Every required position lies in a chain, and its predecessor start allows arming
            // (the chain has at least two positions or the position before the cap).
            for p in required_replay_positions(cap) {
                assert!(
                    cs.iter().any(|c| (c.s..=c.e).contains(&p)),
                    "cap {cap}: no chain covers {p}"
                );
            }
            // Reachable bucket edges of this cap.
            let edges: Vec<usize> = BUCKET_EDGES
                .iter()
                .copied()
                .filter(|&b| b + 1 < cap)
                .collect();
            assert_eq!(
                edges.len(),
                match cap {
                    2053 => 4,
                    4100 => 5,
                    _ => 6,
                }
            );
            for &b in &edges {
                assert!(cs.iter().any(|c| c.label == "edge-a" && c.s == b - 2));
                assert!(cs.iter().any(|c| c.label == "edge-b" && c.s == b));
            }
            // The cap-1 triple ends at cap - 1.
            assert!(cs.iter().any(|c| c.label == "capm1" && c.e == cap - 1));
            // The SWA ring wrap (1023 / 1024 / 1025) and the τ crossing are inside chains.
            assert!(required_replay_positions(cap).is_superset(&BTreeSet::from([1023, 1024, 1025])));
        }
        assert!(required_replay_positions(8200).is_superset(&BTreeSet::from([8191, 8192, 8193])));
        assert!(required_replay_positions(2053).contains(&2048));
    }

    #[test]
    fn seeded_kv_pattern_is_finite() {
        let mut rng = Rng(0xABCD);
        let mut buf = vec![0u8; 1088 * 4];
        rng.fill(&mut buf);
        for blk in buf.chunks_mut(34) {
            if blk.len() == 34 {
                blk[1] = (blk[1] & 0x80) | 0x30 | (blk[1] & 0x0F);
                let scale = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                assert!(
                    scale.is_finite() && scale.abs() >= 0.125 && scale.abs() < 2.5,
                    "{scale}"
                );
            }
        }
    }
}

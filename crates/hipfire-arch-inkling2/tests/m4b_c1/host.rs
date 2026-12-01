// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! C1 lab host: build, mutate, prepare and run the owned program outside the serving state.
//!
//! The production hook (`DecodeServe::owned_step`, private) runs O for the compared chains. Plants and the
//! sticky-decline test need a different thing: a lab-only COPY of the authored program that is mutated
//! (mechanism (a) of change 6) and then pushed through the real admission (`prepare_owned`: ledger, strict
//! plan, G4 attach, lowering with planguard) and the real transport (`run_admitted`), or a real
//! `OwnedController` over a host that does exactly what the production host does. This module is that
//! host. Nothing here changes product code; every product function it calls is public under `lab`.

use std::sync::Arc;

use hipfire_arch_inkling2::arch_model::Inkling2Bundle;
use hipfire_arch_inkling2::decode_step::{plan_decode_step_with, DecodeStepKey};
use hipfire_arch_inkling2::gpu::DecodeHealth;
use hipfire_arch_inkling2::owned_program::{approved_census, build_program, census_of, Authored};
use hipfire_arch_inkling2::owned_route::{BucketKey, HostPrepared, OwnedHost};
use hipfire_arch_inkling2::railgun_decode::{
    grant_current, prepare_owned, revalidate, run_admitted, AdmittedProgram, DeclineReason,
    DeclineScope, Declined, FailStep, FailureRecord, OwnedBindings, Phase, Prepared, RunOutcome,
};
use railgun::kernel::{Arg, KernelProgram};
use railgun::sealed_table::SealedTableRegistry;
use rdna_compute::owned_subst::OwnedTables;
use rdna_compute::{Gpu, GpuTensor};
use serde_json::{json, Value};

use super::served::Book;
use crate::{dev_tensors, Owner};

/// The shape facts of one built program that the gate names ("the 8 hilo dyn-tap (M=32, P=2) and the 48
/// sink occurrences are on the compared path").
pub const SINK_SYMBOL: &str = "inkling2_gemm_hilo_f32_r1_own_gfx11";
pub const HILO_DOWN_SYMBOL: &str = "inkling2_hilo_down_pm_gfx1100";

/// Build (collect, author, seal, witness) the program of the step at `pos` (the cursor must be `pos`).
pub fn build(
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    tables: &Arc<OwnedTables>,
    pos: usize,
) -> Result<(Authored, DecodeStepKey), String> {
    let plan = plan_decode_step_with(b, gpu, pos, false)?;
    let cfg = &b.config;
    let gw = b.gpu_weights.as_ref().ok_or("lab host: no gpu weights")?;
    let gs = b.gpu_state.as_mut().ok_or("lab host: no gpu state")?;
    let arena = gs.decode_arena.take().ok_or("lab host: no decode arena")?;
    let r = build_program(gpu, cfg, gw, gs, &arena, &plan, tables);
    gs.decode_arena = Some(arena);
    r.map(|a| (a, plan.key))
}

/// Register the owned objects once per process (what the production host does on its first prepare).
pub fn tables(book: &mut Book, gpu: &mut Gpu) -> Arc<OwnedTables> {
    if book.tables.is_none() {
        book.tables = Some(
            gpu.owned_subst_register()
                .unwrap_or_else(|e| panic!("owned_subst_register: {e}")),
        );
    }
    Arc::clone(book.tables.as_ref().expect("registered above"))
}

/// Build the program of a first-seen key and check what the gate says is on the compared path. The authored
/// program is retained in the book (its sealed tables and order token must outlive nothing else; keeping
/// them also keeps the registry free counter still, so the serving state's grant is not disturbed).
pub fn census_key(
    book: &mut Book,
    b: &mut Inkling2Bundle,
    gpu: &mut Gpu,
    pos: usize,
    key: &DecodeStepKey,
) {
    let t = tables(book, gpu);
    let (authored, k) = build(b, gpu, &t, pos).unwrap_or_else(|e| {
        panic!("census: the owned program of the step at {pos} did not build: {e}")
    });
    assert!(&k == key, "census: the key moved while building");
    let kv_f16 = key.recipe.kv_f16;
    let nodes = &authored.program.nodes;
    let symbols: Vec<&str> = nodes.iter().map(|n| n.symbol.as_str()).collect();
    let census = census_of(symbols.iter().copied());
    let approved = approved_census(kv_f16);
    let sinks = nodes.iter().filter(|n| n.symbol == SINK_SYMBOL).count();
    let hilo: Vec<[u32; 3]> = nodes
        .iter()
        .filter(|n| n.symbol == HILO_DOWN_SYMBOL)
        .map(|n| n.grid)
        .collect();
    let dyn_tap = hilo.iter().filter(|g| **g == [2, 1, 2]).count();
    let ctl_p3 = hilo.iter().filter(|g| **g == [4, 1, 3]).count();
    let ctl_p1 = hilo.iter().filter(|g| **g == [4, 1, 1]).count();
    let mut ok = census == approved;
    ok &= sinks == 48 && dyn_tap == 8 && ctl_p3 == 24 && ctl_p1 == 24;
    book.census.push(json!({
        "pos": pos, "bucket": [key.bucket.lo, key.bucket.hi],
        "nodes": nodes.len(), "census_equals_approved": census == approved,
        "sink_m24_occurrences": sinks, "hilo_dyn_tap_m32_p2_occurrences": dyn_tap,
        "hilo_controller_p3": ctl_p3, "hilo_controller_p1": ctl_p1,
        "hilo_down_total": hilo.len(),
        "discharged_conditionals": authored.discharged.len(),
        "ok": ok,
    }));
    if !ok {
        book.problems.push(format!(
            "census at {pos}: sinks {sinks} (want 48), dyn-tap {dyn_tap} (want 8), controller {ctl_p3}/{ctl_p1} (want 24/24), census equal {}",
            census == approved
        ));
    }
    book.censused.insert(key.clone());
    book.graveyard.push(authored);
}

// ---------------------------------------------------------------------------
// Address probe (owner labels of program resources)
// ---------------------------------------------------------------------------

/// Address ranges of the decode state's allocations, for naming what a program resource or argument is.
pub struct Probe {
    planes: Vec<(u64, u64, Owner)>,
    named: Vec<(u64, u64, String)>,
    slab: (u64, u64),
}

impl Probe {
    pub fn of(b: &Inkling2Bundle) -> Self {
        let planes = dev_tensors(b)
            .into_iter()
            .map(|(o, t)| (t.buf.as_ptr() as u64, t.byte_size() as u64, o))
            .collect();
        let gs = b.gpu_state.as_ref().expect("gpu state");
        let a = gs.decode_arena.as_ref().expect("arena");
        let slab = a.slab();
        let named = a
            .named_tensors()
            .into_iter()
            .map(|(n, t)| (t.buf.as_ptr() as u64, t.buf.size() as u64, n))
            .collect();
        Self {
            planes,
            named,
            slab: (slab.buf.as_ptr() as u64, slab.byte_size() as u64),
        }
    }

    /// `(label, offset inside it)` of an absolute address; `("?", 0)` when no known allocation holds it.
    pub fn label(&self, addr: u64) -> (String, u64) {
        for (base, len, o) in &self.planes {
            if addr >= *base && addr < base + len.max(&1) {
                return (format!("{o:?}"), addr - base);
            }
        }
        for (base, len, n) in &self.named {
            if addr >= *base && addr < base + len.max(&1) {
                return (format!("arena:{n}"), addr - base);
            }
        }
        if addr >= self.slab.0 && addr < self.slab.0 + self.slab.1 {
            return ("arena:slab".into(), addr - self.slab.0);
        }
        ("?".into(), 0)
    }

    /// The plane (owner) of an address and the byte offset in it.
    pub fn plane_of(&self, addr: u64) -> Option<(Owner, u64)> {
        self.planes
            .iter()
            .find(|(base, len, _)| addr >= *base && addr < base + len.max(&1))
            .map(|(base, _, o)| (*o, addr - base))
    }
}

/// One JSON line per node: symbol, grid, every argument (constant / resource+interior with its owner label /
/// word) and every effect. The program-structure dump the plants are designed from.
pub fn dump_program(p: &KernelProgram, probe: &Probe) -> Vec<Value> {
    let res_label = |r: u32| -> (String, u64) {
        let bnd = p.resources[r as usize];
        probe.label(bnd.base)
    };
    let mut out = Vec::new();
    out.push(json!({
        "program": {
            "nodes": p.nodes.len(), "resources": p.resources.len(), "words": p.words.len(),
            "conditionals": p.conditionals.len(), "groups": p.groups.len(),
        }
    }));
    for (i, n) in p.nodes.iter().enumerate() {
        let args: Vec<Value> = n
            .args
            .iter()
            .map(|(off, a)| match a {
                Arg::Const(bytes) => {
                    let h: String = bytes.iter().map(|x| format!("{x:02x}")).collect();
                    json!([off, "c", h])
                }
                Arg::Resource { resource, interior } => {
                    let abs = p.resources[resource.0 as usize].base + interior;
                    let (l, rel) = probe.label(abs);
                    json!([off, "r", resource.0, interior, l, rel])
                }
                Arg::Word(w) => json!([off, "w", w.0]),
            })
            .collect();
        let eff: Vec<Value> = n
            .effects
            .iter()
            .map(|e| {
                let (l, _) = res_label(e.resource.0);
                json!([e.arg_offset, e.resource.0, l, format!("{:?}", e.classes)])
            })
            .collect();
        out.push(json!({
            "i": i, "sym": n.symbol, "grid": n.grid, "block": n.block,
            "explicit": n.explicit_bytes, "args": args, "eff": eff,
        }));
    }
    out
}

// ---------------------------------------------------------------------------
// The lab OwnedHost (production host semantics, with an optional program mutation)
// ---------------------------------------------------------------------------

/// A prepared program with what its witness rests on (the sealed tables, the order token, the registered
/// objects), as the production program holds them.
pub struct LabProgram {
    pub admitted: AdmittedProgram,
    _registry: SealedTableRegistry,
    _order_token: Option<GpuTensor>,
    _tables: Arc<OwnedTables>,
}

/// A program mutation: applied to the lab COPY of the authored program before admission. `Err` = the
/// mutation could not be applied (a harness fault, never a pass).
pub type Mutation<'a> = dyn Fn(&mut KernelProgram) -> Result<(), String> + 'a;

pub struct LabHost<'a> {
    pub bundle: &'a mut Inkling2Bundle,
    pub gpu: &'a mut Gpu,
    pub tables: Arc<OwnedTables>,
    pub warmed: bool,
    /// Applied to every program this host prepares (the sticky test scopes it by bucket).
    pub inject: Option<&'a Mutation<'a>>,
    /// Mechanism (b): the staged record's `(token, pos)` replaces the step's (stale position / embedding).
    pub stage_override: Option<(u32, u32)>,
    pub prepare_declines: Vec<String>,
}

fn pre_stage_failure(why: &str, pos: u32) -> RunOutcome {
    RunOutcome::Failed(FailureRecord {
        phase: Phase::PreStage,
        step: FailStep::Refusal,
        quiescence: None,
        reason: why.into(),
        position: pos,
    })
}

impl LabHost<'_> {
    /// Build, mutate (if `inject`), admit and lower the program of `key`.
    pub fn prepare_at(&mut self, key: &DecodeStepKey, pos: usize) -> HostPrepared<LabProgram> {
        let tables = Arc::clone(&self.tables);
        let (authored, k) = match build(self.bundle, self.gpu, &tables, pos) {
            Ok(x) => x,
            Err(e) => {
                return HostPrepared::Declined(Declined {
                    scope: DeclineScope::BucketSticky,
                    reason: DeclineReason::Other(e),
                })
            }
        };
        assert!(&k == key, "lab host: the key moved while building");
        let mut program = authored.program.clone();
        if let Some(m) = self.inject {
            if let Err(e) = m(&mut program) {
                return HostPrepared::Fatal(format!("lab host: mutation not applied: {e}"));
            }
        }
        let Authored {
            registry,
            order_token,
            ..
        } = authored;
        let gw = self.bundle.gpu_weights.as_ref().expect("gpu weights");
        let gs = self.bundle.gpu_state.as_mut().expect("gpu state");
        let mut arena = gs.decode_arena.take().expect("decode arena");
        let bindings = OwnedBindings {
            weights: gw,
            arena: &mut arena,
            state: &*gs,
            program: &program,
            order_token: order_token.as_ref().map(|t| t.buf.as_ptr() as u64),
        };
        let out = match prepare_owned(self.gpu, key, bindings) {
            Prepared::Ready(admitted) => HostPrepared::Ready(LabProgram {
                admitted,
                _registry: registry,
                _order_token: order_token,
                _tables: tables,
            }),
            Prepared::Declined(d) => {
                self.prepare_declines
                    .push(format!("{:?}: {:?}", d.scope, d.reason));
                HostPrepared::Declined(d)
            }
            Prepared::Fatal { reason } => HostPrepared::Fatal(reason),
        };
        gs.decode_arena = Some(arena);
        out
    }

    /// One token through `run_admitted` with the staged record as the lab asks.
    pub fn run_at(
        &mut self,
        program: &mut LabProgram,
        token: u32,
        pos: u32,
        logits: &mut Vec<f32>,
    ) -> RunOutcome {
        let (t, p) = self.stage_override.unwrap_or((token, pos));
        let Some(gw) = self.bundle.gpu_weights.as_ref() else {
            return pre_stage_failure("lab host: no gpu weights", pos);
        };
        let Some(gs) = self.bundle.gpu_state.as_mut() else {
            return pre_stage_failure("lab host: no gpu state", pos);
        };
        let Some(mut arena) = gs.decode_arena.take() else {
            return pre_stage_failure("lab host: no decode arena", pos);
        };
        let r = run_admitted(
            self.gpu,
            gs,
            &mut program.admitted,
            &mut arena,
            gw,
            t,
            p,
            logits,
        );
        gs.decode_arena = Some(arena);
        r
    }
}

impl OwnedHost for LabHost<'_> {
    type Program = LabProgram;
    type Key = DecodeStepKey;

    fn warmed(&self) -> bool {
        self.warmed
    }

    fn free_count(&self) -> u64 {
        hip_bridge::registry::free_count()
    }

    fn plan(&mut self, token: u32, pos: usize) -> Result<(DecodeStepKey, BucketKey), String> {
        let plan = plan_decode_step_with(self.bundle, self.gpu, pos, false)?;
        u32::try_from(pos).map_err(|_| "lab host: pos exceeds u32".to_string())?;
        self.bundle
            .gpu_weights
            .as_ref()
            .ok_or("lab host: no gpu weights")?
            .embed_packed
            .check_token(token)?;
        let k = &plan.key;
        let bucket = BucketKey {
            load_generation: k.load_generation,
            kv_f16: k.recipe.kv_f16,
            max_seq: k.capacity.max_seq,
            lo: k.bucket.lo,
            hi: k.bucket.hi,
        };
        Ok((plan.key, bucket))
    }

    fn prepare(&mut self, key: &DecodeStepKey) -> HostPrepared<LabProgram> {
        let pos = self
            .bundle
            .gpu_state
            .as_ref()
            .map(|gs| gs.seq_pos)
            .unwrap_or(0);
        self.prepare_at(key, pos)
    }

    fn current(&self, program: &LabProgram) -> bool {
        grant_current(&program.admitted)
    }

    fn revalidate(&mut self, program: &mut LabProgram) -> Result<(), Declined> {
        let (Some(gw), Some(gs)) = (
            self.bundle.gpu_weights.as_ref(),
            self.bundle.gpu_state.as_ref(),
        ) else {
            return Err(Declined {
                scope: DeclineScope::LoadSticky,
                reason: DeclineReason::Other("lab host: no gpu weights or state".into()),
            });
        };
        revalidate(self.gpu, gw, gs, &mut program.admitted)
    }

    fn run(
        &mut self,
        program: &mut LabProgram,
        token: u32,
        pos: u32,
        logits: &mut Vec<f32>,
    ) -> RunOutcome {
        self.run_at(program, token, pos, logits)
    }

    fn latch(&mut self, health: DecodeHealth, reason: &str) {
        if let Some(gs) = self.bundle.gpu_state.as_mut() {
            match health {
                DecodeHealth::Usable => {}
                DecodeHealth::NeedsReset => gs.latch_decode_needs_reset(reason),
                DecodeHealth::Quarantined => gs.latch_decode_quarantined(reason),
            }
        }
    }
}

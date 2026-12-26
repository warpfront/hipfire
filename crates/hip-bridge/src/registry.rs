//! Live device-allocation registry (railgun design §2.4).
//!
//! Every device allocation this crate hands out is recorded here while it is
//! live: `hipMalloc`, `hipExtMallocWithFlags(signal)` and every mapped VMM
//! chunk. railgun's check mode takes its comparison surfaces from this
//! registry, never from a kernel effect list, so a write the effect list does
//! not know about is still compared.
//!
//! Each allocation carries the role that was in force when it was made.
//! Model loaders mark weight uploads [`AllocationRole::Weights`]; checkers
//! mark their own snapshot buffers [`AllocationRole::Internal`]; everything
//! else is [`AllocationRole::State`] (mutable model state: KV, recurrent
//! state, scratch, logits, control words, pool slots). `State` entries are
//! numbered in allocation order so two processes that run the same program
//! can pair their surfaces.
//!
//! The registry records only while railgun check mode or the G2 state digest
//! is configured (`HIPFIRE_RAILGUN_CHECK` other than `off`, or
//! `HIPFIRE_RAILGUN_DIGEST=1`), or [`enable_programmatic`] was called;
//! otherwise every allocation path returns before taking the lock.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{LazyLock, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AllocationRole {
    State,
    Weights,
    Internal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationKind {
    Malloc,
    Signal,
    FineGrained,
    VmmChunk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveAllocation {
    pub base: usize,
    pub bytes: usize,
    pub kind: AllocationKind,
    pub role: AllocationRole,
    /// Allocation order within the role (per process).
    pub seq: u64,
}

struct Registry {
    live: BTreeMap<usize, LiveAllocation>,
    next_seq: [u64; 3],
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    live: BTreeMap::new(),
    next_seq: [0; 3],
});
static ROLE: AtomicU8 = AtomicU8::new(0);

fn role_from(v: u8) -> AllocationRole {
    match v {
        1 => AllocationRole::Weights,
        2 => AllocationRole::Internal,
        _ => AllocationRole::State,
    }
}

fn role_index(role: AllocationRole) -> usize {
    match role {
        AllocationRole::State => 0,
        AllocationRole::Weights => 1,
        AllocationRole::Internal => 2,
    }
}

/// Restores the previous role on drop.
pub struct RoleGuard {
    previous: u8,
}

impl Drop for RoleGuard {
    fn drop(&mut self) {
        ROLE.store(self.previous, Ordering::SeqCst);
    }
}

/// Tag every allocation made until the guard drops with `role`
/// (process-wide; loaders and checkers run on the owning thread).
pub fn role_scope(role: AllocationRole) -> RoleGuard {
    let previous = ROLE.swap(role_index(role) as u8, Ordering::SeqCst);
    RoleGuard { previous }
}

static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    let var = |name: &str| {
        hipfire_config::developer_var(name)
            .ok()
            .filter(|v| !v.trim().is_empty())
    };
    var("HIPFIRE_RAILGUN_CHECK").is_some_and(|v| v.trim() != "off")
        || var("HIPFIRE_RAILGUN_DIGEST").as_deref() == Some("1")
});

/// Set by [`enable_programmatic`]; OR-ed with the environment latch.
static PROGRAMMATIC: AtomicBool = AtomicBool::new(false);

/// Process-wide count of `forget` calls that removed an entry.
static FREE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Idempotent programmatic enable, OR-ed with the environment latch
/// ([`enabled`] is true if either is set). The lab launcher calls it before
/// the first device allocation of the process: a call after the first
/// allocation does not retroactively record it.
pub fn enable_programmatic() {
    PROGRAMMATIC.store(true, Ordering::SeqCst);
}

/// Process-wide count of `forget` calls that removed a live entry. Monotone;
/// a grant that stored it is stale once it changes.
pub fn free_count() -> u64 {
    FREE_COUNT.load(Ordering::SeqCst)
}

/// Whether allocations are being recorded (the environment latch is read at
/// first use; the programmatic enable may be set at any time).
pub fn enabled() -> bool {
    *ENABLED || PROGRAMMATIC.load(Ordering::SeqCst)
}

/// Whether allocations must pair one to one with the checker/digest
/// diagnostics: the environment latch alone. The programmatic latch records
/// provenance only and never forces individual allocations, so a weight-slab
/// scope may keep packing while it is set.
pub fn requires_individual_allocations() -> bool {
    *ENABLED
}

pub(crate) fn record(base: usize, bytes: usize, kind: AllocationKind) {
    if enabled() {
        insert(base, bytes, kind);
    }
}

pub(crate) fn forget(base: usize) {
    if enabled() {
        remove(base);
    }
}

fn insert(base: usize, bytes: usize, kind: AllocationKind) {
    if base == 0 || bytes == 0 {
        return;
    }
    let role = role_from(ROLE.load(Ordering::SeqCst));
    let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let seq = registry.next_seq[role_index(role)];
    registry.next_seq[role_index(role)] += 1;
    registry.live.insert(
        base,
        LiveAllocation {
            base,
            bytes,
            kind,
            role,
            seq,
        },
    );
}

/// Remove the live entry at `base`; counts a free only if one was removed.
fn remove(base: usize) {
    let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    if registry.live.remove(&base).is_some() {
        FREE_COUNT.fetch_add(1, Ordering::SeqCst);
    }
}

/// Every live allocation, in address order.
pub fn live_allocations() -> Vec<LiveAllocation> {
    let registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    registry.live.values().copied().collect()
}

/// Live allocations of one role, in allocation order.
pub fn live_allocations_with_role(role: AllocationRole) -> Vec<LiveAllocation> {
    let mut v: Vec<_> = live_allocations()
        .into_iter()
        .filter(|a| a.role == role)
        .collect();
    v.sort_by_key(|a| a.seq);
    v
}

/// Successful HIP creates and releases on the calling thread. Kept separate
/// from device allocation ranges: neither handles nor pinned host pointers
/// belong in the device-address registry.
#[cfg(feature = "test-resource-tracking")]
pub mod test_resources {
    use std::cell::RefCell;
    use std::collections::BTreeSet;

    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    pub struct Live {
        pub pinned: BTreeSet<usize>,
        pub streams: BTreeSet<usize>,
        pub events: BTreeSet<usize>,
    }

    thread_local! {
        static LIVE: RefCell<Live> = RefCell::default();
    }

    pub fn snapshot() -> Live {
        LIVE.with_borrow(Clone::clone)
    }

    pub(crate) fn update(f: impl FnOnce(&mut Live)) {
        LIVE.with_borrow_mut(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn roles_scope_and_pairing_order() {
        let _l = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _g = role_scope(AllocationRole::Weights);
        insert(0x7000_0000, 64, AllocationKind::Malloc);
        {
            let _i = role_scope(AllocationRole::Internal);
            insert(0x7000_1000, 64, AllocationKind::Malloc);
        }
        insert(0x7000_2000, 64, AllocationKind::Malloc);
        let weights: Vec<_> = live_allocations_with_role(AllocationRole::Weights)
            .into_iter()
            .filter(|a| a.base >= 0x7000_0000 && a.base < 0x7000_3000)
            .collect();
        assert_eq!(
            weights.iter().map(|a| a.base).collect::<Vec<_>>(),
            vec![0x7000_0000, 0x7000_2000]
        );
        assert!(weights[0].seq < weights[1].seq);
        assert!(live_allocations()
            .iter()
            .any(|a| a.base == 0x7000_1000 && a.role == AllocationRole::Internal));
        for base in [0x7000_0000, 0x7000_1000, 0x7000_2000] {
            remove(base);
        }
        assert!(!live_allocations()
            .iter()
            .any(|a| (0x7000_0000..0x7000_3000).contains(&a.base)));
    }

    #[test]
    fn registry_free_count_increments_in_forget() {
        let _l = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        enable_programmatic();
        insert(0x7100_0000, 64, AllocationKind::Malloc);
        let before = free_count();
        forget(0); // base 0: never recorded
        forget(0x7100_1000); // unknown
        assert_eq!(free_count(), before);
        forget(0x7100_0000);
        assert_eq!(free_count(), before + 1);
        forget(0x7100_0000); // already gone
        assert_eq!(free_count(), before + 1);
    }

    #[test]
    fn registry_enable_programmatic_is_idempotent() {
        let _l = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        enable_programmatic();
        enable_programmatic();
        assert!(enabled());
        assert!(PROGRAMMATIC.load(Ordering::SeqCst));
        // The programmatic latch alone is enough: `*ENABLED` is false unless
        // the developer environment asks for it.
        assert_eq!(enabled(), *ENABLED || PROGRAMMATIC.load(Ordering::SeqCst));
        record(0x7200_1000, 64, AllocationKind::Malloc);
        assert!(live_allocations().iter().any(|a| a.base == 0x7200_1000));
        forget(0x7200_1000);
    }
}

//! Lab only: the route proof log of the row-exact verify gates.
//!
//! Every sealed MoE call the forward program builds pushes `(layer, rows sealed, label)`;
//! [`take_routes`] drains the log. Eager and recording forwards build their program and log it;
//! a replayed retained body builds nothing and logs nothing. Process-global on purpose: the
//! acceptance runs are single-threaded and the product forward has no per-call lab argument.

use std::sync::Mutex;

static ROUTES: Mutex<Vec<(usize, usize, String)>> = Mutex::new(Vec::new());

pub(crate) fn record(layer: usize, rows: usize, label: String) {
    ROUTES.lock().expect("route log").push((layer, rows, label));
}

/// Drain the recorded `(layer, rows sealed, label)` MoE routes of the forwards since the last
/// take.
pub fn take_routes() -> Vec<(usize, usize, String)> {
    std::mem::take(&mut *ROUTES.lock().expect("route log"))
}

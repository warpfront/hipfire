### Fixed: Inkling-2 owned decode loads its kernels before planning on every corpus path

- **Fixed: a fresh kernel cache no longer makes the owned decode decline when a
  receipt corpus is already present** (named explicitly, shipped beside the
  installed kernel pack, or built by an earlier load). The owner compiled and
  loaded the program's kernels only when it was about to build the corpus, so
  with a corpus already in place a kernel the warm-up token never ran (on
  gfx1201 the grouped SiTU down producer, replaced in prefill by its v2 twin)
  was first compiled inside the plan-mode collection, which refuses it. Every
  path that can serve now loads every kernel the program names first; an
  existing corpus is never rebuilt. Kernels and outputs are unchanged.

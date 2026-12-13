### Engine loop: Qwen4 DFlash2 window lanes

- Greedy Qwen4 DFlash2 turns keep their cached prefix after a resident abort or an unrelated turn. Dormant records preserve the open GDN state and draft features so a warm retry produces the same tokens as its uncancelled control (HIPF-778).

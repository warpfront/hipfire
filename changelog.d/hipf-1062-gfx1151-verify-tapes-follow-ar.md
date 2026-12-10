### Qwen4: verify tapes on by default for gfx1201 and gfx1151

- **Fixed: the default verify keys (`HIPFIRE_QWEN4_VERIFY_TAPE_ROWS` unset) follow
  the AR launch reference on a QSA shape whose attention arithmetic depends on it
  (HIPF-1062).** Before, the default latched the recorded QSA reference on every
  decode tile. On gfx1151 a recording closes the eager q8 split-KV decode
  attention that Flash-Next (24 heads, 2 KV heads) takes, so on a load whose AR
  runs eager (Flash-Next DFlash2, engine-loop loads with the retained default
  withheld) the singleton gave other greedy ids than with the knob off, and the
  engine lanes did not match the singleton. Such a load now keeps the eager
  reference and admits no key, as with the knob off. A shape the reference does
  not change (Qwen4-35B-A3B, and every shape on gfx1201) keeps the keys and their
  gfx1151 DFlash2 decode gain (about 10 to 13%). An explicit knob value is
  unchanged. `rdna_compute::tensor_ops::qsa_decode_reference_changes_arithmetic`
  gives the shape test.

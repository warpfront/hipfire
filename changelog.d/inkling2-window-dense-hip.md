### Changes

- **Inkling-2-Mini gains a hipcc few-row dense entry for the 8-row verify window on gfx1201 (not selected by any default route).** `verify_rows::rows_x4_window_hip` computes up to four MQ4G256V2 matrices over 1..=8 activation rows with a hipcc kernel and no PeaceMaker object; every output bit equals the per-row one-row GEMV, checked on all 193 window use sites including the LM head. It is the dense building block of a future recorded window tape; plain decode and the eager verify window are unchanged.

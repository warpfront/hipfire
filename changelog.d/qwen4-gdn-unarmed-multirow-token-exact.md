### Fixes: an unarmed multi-row Qwen4 target forward keeps the AR recurrence on a Q8 GDN state

- **Fixed: a native-MTP terminal repair, and the replay of a consumed prefix after a restore, now run the same GDN recurrence as AR decode on a Q8 (and Q8Ef) GDN state.**
  Those forwards are multi-row but carry no verify capture. On a Q8-family GDN state they ran the batched recurrence
  that requantizes the state once at the end of the launch, so every row after the first read an unquantized state
  the AR decode never sees, and the state left after the repair differed from the sequential one (on an R9700 Q8
  state the rows differed from the captured verify by up to 1.46 in logit, and every word of the next logits
  differed). A multi-row forward outside prefill now binds the token-canonical recurrence (a requantization after
  every row, as decode and the captured verify do) whenever it has no capture. Captured verify windows, prefill
  chunks, single-row decode and F32 states keep their kernels.

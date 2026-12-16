### Changed: sampled native MTP on Qwen4-35B-A3B runs row-exact on gfx1201 with the F32 GDN state

- **Changed: the gfx1201 × F32 GDN cell is qualified for the row-exact verify.** Sampled requests on that cell run native MTP with each verify row equal to AR decode instead of falling back to AR (sampled law 0/60 rejected; six-prompt T=0.7 mean 1.45× sampled AR, slowest prompt 0.995×). Greedy keeps the grouped verify.

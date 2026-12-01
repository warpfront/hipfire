### Internal: Inkling-2 owned decode build is arch-parametric (lab)

- **The lab-only owned whole-step decode build now targets an exact arch (`OwnedArch`): gfx1100 (unchanged, G4 attach) or gfx1151 (strict, no G4 table, nothing attached).** Every other card is refused. gfx1151 has its own substitution set, approved census and strict hazard table; no product path changes.

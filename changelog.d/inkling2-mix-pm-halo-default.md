### Changes

- **Changed: the certified Inkling-2-Mini mix/norm/rotate PeaceMaker family is now the default eager decode binding on exact gfx1151 (Strix Halo).** `HIPFIRE_INKLING2_MIX_PM` becomes a kill switch: `=0` leaves the family unbound and the unchanged hipcc kernels run; unset or `=1` binds the 11 sha-pinned objects once at model load (immutable afterwards). Every other architecture binds nothing by default, and an explicit `=1` off gfx1151 is still refused. Decision function unit-tested (`load_binds`).

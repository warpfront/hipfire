### Fixes

- Qwen4-35B-A3B lanes on gfx1151 now run the MoE stage per lane instead of once over all rows (#1360). The shared MoE was admitted by a Flash-Next receipt and is not byte-identical to the singleton on the 35B, so lane text could diverge from the serialized route. The lane proof table now narrows that row by model profile; Flash-Next is unchanged.
- The 35B's native-MTP lanes are refused on gfx1151 (the load falls back to sequential): their committed ids diverge from the AR singleton even with one lane, on every route.
- `fn_lane_oracle --policy bound` drives the policy the lane store resolved from its bound weights.

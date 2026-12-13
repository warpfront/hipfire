### Fixes: DeepSeek V4

- **Fixed: DSpark verify replay after legacy cache growth.** On gfx1151, the PM4 and AQL routes now discard tapes before a dense compressor cache moves, even when the score buffer does not grow.

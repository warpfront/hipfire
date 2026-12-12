### Fixes

- Added a precompiled kernel route for the Qwen4-35B-A3B GPTQ3 Q8-trunk layout on gfx1201 with VMM, FP8 QSA, Q8 recurrent state, and context limits up to 4096 tokens. The route preloads the walked AR and native MTP bindings and retains lazy fallback for requests outside that coverage.

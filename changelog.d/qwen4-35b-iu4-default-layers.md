### Qwen4-35B-A3B: int4-activation expert prefill on layers 18-39 by default (gfx1201)

- **Changed: on gfx1201 the Qwen4-35B-A3B routed-expert prefill runs the faster int4-activation (A4) numerics on layers 18-39 and the int8-activation (A8) numerics on layers 0-17 by default.** The set is chosen on both quality routes. On the prompt route every A4 layer adds roughly the same error. On the decode route a generated token sees the prompt only through the K/V and GDN state of the layers after an A4 layer, so late A4 layers cost almost nothing there and early ones cost the most. The earlier set, layers 0-24 and 35-39, was chosen on the prompt route alone and added +0.0049 (code) / +0.0020 (WikiText-2) to the decode-route KLD.
- **Quality against the BF16 reference (code 24 × 512 / WikiText-2 24 × 2048 windows):**
  - Decode route: 0.041568 / 0.073006 with layers 18-39. All-A8 scores 0.040609 / 0.072080, so the new set adds +0.0010 / +0.0009. The earlier set scored 0.045490 / 0.074083.
  - Prompt route: 0.047700 / 0.084405 with layers 18-39. All-A8 scores 0.039071 / 0.063370 and the earlier set 0.054387 / 0.085033.
  - Layers 15-39 go over the prompt-route budget on WikiText-2 (0.0885).
- **Speed on one R9700 (prefill tokens/s, six fresh processes per arm):**
  - Against all-A8: +6.5% at 2048 tokens (-10.7 ms) and +6.8% at 18432 tokens.
  - Against the earlier 30-layer set: -1.9% at 2048 tokens and -2.3% at 18432 tokens. That is the price of the decode-route quality.
  - Single-token decode never runs the routed-expert prefill kernels, so the layer set does not touch its code path.
- `developer.moe_sym_iu4 = true` still puts every layer on A4. Verify and append windows still run A8 on every layer.

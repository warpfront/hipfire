### Qwen4-35B-A3B in the registry

- **Added: `qwen4:35b-a3b-mq4-xts` (aliases `qwen4`, `qwen4:35b-a3b`), the published Qwen4-35B-A3B artifact `qwen4-35b-a3b.mq4-xts` in `hipfire-models/qwen4-35b-a3b` (42,370,588,696 B).** Symmetric Hessian-GPTQ routed experts (gate/up MQ4G256V2, down MQ4G128V2) and an MQ6G256V2 trunk; the 128 PLE n-gram shards and the native MTP head (upstream revision `c93e56b8`) are inside the file. The entry declares the DFlash2 draft `qwen4-35b-a3b-dflash2.mq4v2.hfq`, which `hipfire pull` fetches and `--spec dflash` uses; the default route stays native MTP under `speculation.mtp = auto` (gfx1201, gfx1151, gfx1100). Needs a build at or after `a392714c71`.
- **Added: `qwen4:35b-a3b-mq4-xts-rtn-sym`, the earlier published RTN-expert, Q8F16-trunk file of the same model.**
- **Added: `qwen4:35b-a3b-draft`, the DFlash2 draft as its own registry entry, so the target's `dflash` sidecar names a pullable file.**
- **Added: Qwen4-35B-A3B KLD pins for gfx1201 and gfx1151 (prompt and decode routes, code24 and WikiText-2, BF16 teacher) in `fixtures/pins.toml`, with the model, both references and the evaluator build.**
- **Changed: `scripts/registry_gen.py` maps the `qwen4` family to arch 16 and reads the `-rtn-sym` file suffix as its MQ4 quant.**

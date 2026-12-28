### Docs: which ROCm versions run Qwen4-35B-A3B at full speed

- `docs/SERVE.md` lists, per card, the ROCm versions under which the 35B keeps sampled native MTP and (on Strix Halo) shared lane stages: R9700 under ROCm 10.1, 10.2.0, 7.2.0 and 7.2.1; Strix Halo under ROCm 10.1 and 10.2.0. Other versions take a slower safe path. The RX 7900 XTX has no such check.
- It quotes the load-log lines that show which path a load took, and explains that a tested ROCm version installed in a non-standard location can be refused.

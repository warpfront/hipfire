### Performance

- **Faster HFQ6 grouped MoE on gfx1151.** The WMMA kernel loads four packed K tiles at a time and dequantizes pairs in FP16. The kernel keeps the accumulation order and does not read past the packed group (HIPF-694).

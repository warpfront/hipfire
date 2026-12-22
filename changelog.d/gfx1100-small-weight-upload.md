### Correctness — gfx1100 weight loading

- Use synchronous uploads for device weight ranges up to 64 KiB on the gfx1100 direct-load path. This avoids the small-tensor upload faults and incorrect norm weights observed on a Radeon RX 7900 XTX. Larger ranges keep the pipelined reader.

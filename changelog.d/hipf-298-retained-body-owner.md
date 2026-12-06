### Redline: Qwen4 retained bodies

- **Moved Qwen4 retained decode and MTP verify lifecycle into dispatch (HIPF-298).** The single-row body stays resident on the GPU controller. The shared owner selects, closes, and releases both kinds of body. The supported transports and model defaults are unchanged.

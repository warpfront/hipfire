### Redline: Qwen4 retained bodies

- **Moved Qwen4 retained decode and MTP verify lifecycle into dispatch (HIPF-298).** The single-row body stays resident on the GPU controller. The shared owner selects, closes, and releases both kinds of body. The supported transports and model defaults are unchanged.
- **Hardened the opt-in Qwen4 MTP verify path.** A storage generation change invalidates parked tapes. The retained path requires the QSA pool launch and proves the full frozen MoE pointer tables. The drafter warms PLE for the last kept draft. The MTP floor does not price verify windows that record or prepare a tape.

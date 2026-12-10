### Redline: Qwen4 retained bodies

- **Moved the Qwen3.5 DFlash2 retained verify route into dispatch (HIPF-303).** `hipfire_dispatch::dflash_verify_pm4` now owns the route state and the capture, preparation and replay of a window (`DflashVerifyPm4::run_window`). The qwen35 arch crate keeps the binding fingerprint and the forward body. The admission, the arithmetic and the defaults are unchanged.

### Changed: the sampled law gate covers adaptive arms on a row-exact cell

- **Changed: the sampled law gate (`sampled_mtp_distribution_hw`) no longer expects the adaptive arm to open with an AR calibration window when the load admits sampled MTP as exact** (qualified 35B cell, retire-to-AR on acceptance counts); it requires batched native windows within the exact row cap instead.

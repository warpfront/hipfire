### Refactor: DeepSeek4 DSpark verify bodies in hipfire-dispatch

- **Changed: the DeepSeek4 DSpark retained verify bodies moved to `hipfire-dispatch`.** `BatchBodies` (`hipfire-dispatch/src/batch_bodies.rs`) now holds the per-batch manual PM4/AQL controllers and runs the replay, record, contract-probe and prepare steps of a verify window. The arch crate keeps the knobs, the input upload, the rollback arm and the forward body. Routes, log lines and tapes do not change (HIPF-302).

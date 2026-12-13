### Fixes

- **Fixed:** A client can immediately reuse the same request ID and attempt ID after the engine batch driver cancels a request in the scheduler queue. The same applies after an admission refusal or execution error.

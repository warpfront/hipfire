### Fixes

- **Fixed:** The engine batch retires a request before it publishes `done`. A client can immediately reuse the same request ID and attempt ID after completion or cancellation.

### Fixes

- **Fixed:** A client can immediately reuse the same request ID and attempt ID after a driver failure on the engine batch loop (`engine_loop=engine`). The same applies after a failed record park that follows a resident commit. Each error line now retires its own admission when it goes out. Before, the driver wrote every error first and retired the admissions after, so the daemon dropped a same-key retry in that gap with no reply.

### Dependencies

- Removes the unused `tiny_http` dependency, which RUSTSEC-2026-0730 flags. hipfire never called it (`hipfire serve` uses `hyper`), so no release was exposed.

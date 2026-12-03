### Fixes: engine-loop validation

- **Fixed: The concurrency gate rejects failed requests on all arms.** Routes that expect the engine also fail if no engine arm ran.

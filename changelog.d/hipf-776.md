### Fixes: G12 engine loop

- **Fixed Qwen4 state transfer failures.** The engine quarantines the load if a lane transfer changes state ownership and cannot finish.
- **Fixed late engine cancellation.** An abort or deadline that wins the commit check releases the resident state before the next request can use it.

### Fixes: G12 engine loop

- **Fixed Qwen4 batch draft admission.** Requests that cannot fit a full draft block after the generation budget now decode without speculation.

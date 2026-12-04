### G12 engine loop

- The strict concurrency reuse gate now requires an explicit positive `--num-prompts` in either CLI form. It detects requests missing from both arms and keeps bench failures in the receipt when the count is invalid.

### Fixes

- Qwen4 lanes (Flash-Next and Qwen4-35B-A3B): a request with a `stop` string that is moved into a lane while it runs (another client arrived) now still stops on that string. The move rebuilt the request's output state without its stop strings, so it ran on to `max_tokens` with finish reason `length`. Requests that start in a lane were not affected. The moved request now streams the same text as when it runs alone, with the same finish reason and token counts.

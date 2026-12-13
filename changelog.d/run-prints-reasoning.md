### Fixes: `hipfire run` prints reasoning on semantic-v2 routes

- **Fixed: `hipfire run` without a running service printed nothing when the turn spent its
  budget thinking.** Routes on semantic contract v2 (Inkling-2-Mini's message frames, the Qwen
  router) send their thinking as `reasoning` events and only the answer as `token` events. The
  daemon-direct `run` printed `token` events only, so an Inkling-2-Mini turn still thinking at
  `--max-tokens` (for example `hipfire run inkling2:mini --temp 0 -n 256`) decoded every token
  and printed an empty line, while the same command through `hipfire serve` printed the
  reasoning. The local stream now prints both kinds in order, as the served route does; `--json`
  `content` and `--no-stream` stay the answer alone, as the served `message.content`.

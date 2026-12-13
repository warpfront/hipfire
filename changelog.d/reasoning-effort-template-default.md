### Fixes: reasoning effort resolves against the loaded template's own ladder

- **Fixed: an unset reasoning effort no longer forces `medium` into a template that lacks it.**
  For an effort-native Qwen-style template, a request or config with no explicit
  effort (or `auto`) still sends hipfire's default `medium` when the template
  advertises it (or advertises nothing), and omits `reasoning_effort` otherwise
  so the template renders its own default. Qwen4-35B-A3B's template (`xhigh`,
  `high`, `low`) previously failed to render with the forced `medium`; Qwen3.8's
  default render is unchanged. An explicit effort is forwarded only when the
  template advertises that exact value; anything else is a request error that
  lists the supported values, with no rewrite across rungs (`high` and `max` are
  no longer mapped to `xhigh`, `minimal` to `low`). `med` still resolves to an
  advertised `medium`. A template that advertises no efforts keeps the previous
  behavior.

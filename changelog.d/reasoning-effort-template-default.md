### Fixes: reasoning effort resolves to the loaded template's own ladder

- **Fixed: an unset reasoning effort no longer forces `medium` into a template.**
  For an effort-native Qwen-style template that advertises its efforts, a
  request or config with no explicit effort (or `auto`) now omits
  `reasoning_effort`, so the template renders its own default (Qwen4-35B-A3B's
  template, which has no `medium`, previously failed to render; Qwen3.8's now
  renders its template default instead of `medium`). An explicit effort is
  forwarded only when the template advertises that exact value; anything else is
  a request error that lists the supported values, with no rewrite across rungs
  (`high` and `max` are no longer mapped to `xhigh`, `minimal` to `low`). `med`
  still resolves to an advertised `medium`. A template that advertises no
  efforts keeps the previous behavior.

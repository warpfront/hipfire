### Fixes: reasoning effort resolves to the loaded template's own ladder

- **Fixed: an unset reasoning effort no longer forces `medium` on a template that lacks it.**
  For an effort-native Qwen-style template, a request or config with no explicit
  effort (or `auto`) now resolves to the model's own default: hipfire's `medium`
  where the template advertises it (or advertises nothing), otherwise the
  variable is omitted so the template default renders. An explicit effort the
  template does not advertise is now a request error that lists the supported
  values instead of being mapped to another rung or to `medium`; the legacy
  aliases `minimal`, `med`, `high` and `max` still resolve to their nearest rung
  when the template advertises it. Templates that take `medium` (the Qwen3.8
  ladder) are unchanged; a template without one, such as Qwen4-35B-A3B's
  (`xhigh`, `high`, `low`), previously failed to render with the default.

### Fixes

- **Fixed (Muse Glimmer): a 1.5 chat template no longer fails the load with "expected 2 ATEM tails, found 0" (#1392).** The Onyx template rewrite matched the end of `render_atem` as one exact string, closing tags and `{%- endmacro -%}` on the same line. Glimmer 1.5 writes the template over several lines, so the string never matched and every 1.5 load stopped there. The rewrite now finds the end of the `render_atem` macro itself and checks that its body ends with the ATEM closing tags, so it accepts both the 1.0 and the 1.5 layout and still fails loudly on any other drift.

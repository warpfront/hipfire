### Fixes: Q8_0 F16 shadow cache

- **Fixed: MTP on gfx1151 with vision loaded could fail on a text request after image requests.** The cached Q8_0 F16 shadow is now matched by its element count instead of the capacity of its buffer, which the pool may round up; a shadow with another element count or a too small buffer is still refused.

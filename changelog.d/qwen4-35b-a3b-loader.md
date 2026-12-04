### Added: Qwen4-35B-A3B on the Qwen4 architecture (arch 16): config, manifest and artifact admission

- **Added: arch 16 admits `qwen4_moe` / `qwen4_moe_text` /
  `Qwen4MoeForConditionalGeneration` (Qwen4-35B-A3B).** The checkpoint's
  config selects a new `qwen4-35b-a3b` profile by its model type (never by
  geometry); its layer count, widths, heads, expert count and top-k, shared
  expert, hyper-connection rank and PLE rows are read from the config and
  validated structurally (hidden a multiple of the 256-weight MQ4G256V2 group,
  expert intermediate a multiple of the 128-weight MQ4G128V2 group, Q8F16-
  addressable PLE rows, the native one-layer MTP head) instead of pinned to
  Flash-Next's constants. The manifest declares the checkpoint's text tensors
  exactly (1,133 source records, 128 PLE shards of 1,250,028 x 128 rows) under
  the existing packed MQ4-XTS recipe (qt44 gate/up, qt53 down). Flash-Next
  parsing and validation are unchanged. The safetensors probe and the reserved
  arch table classify the new model types as arch 16. Text only: the vision
  tower is not read, and the forward route for the new geometry is a separate
  change.

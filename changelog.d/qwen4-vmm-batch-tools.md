### Added

- **Serve:** enable concurrent VMM `fn-lanes` batching for OpenAI/Anthropic/Responses tool-calling requests (`tools`, `tool_choice`, assistant `tool_calls`, `role: "tool"` turns) on Qwen4 (penalties remain on the singleton route for a follow-up PR).

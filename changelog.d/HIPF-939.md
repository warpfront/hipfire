### Speculative decode on engine lanes

- The runtime now verifies Gemma 4 EAGLE and greedy n-gram windows in one forward across active lanes. Exact modes and single lanes keep the singleton verifier. Gemma 4 accepts an explicit n-gram request without an EAGLE sidecar.
- Gemma 4 n-gram drafts use only the current request: each prompt starts a fresh bigram cache, on the singleton route and on engine lanes. Equal bigram counts propose the lowest token ID.

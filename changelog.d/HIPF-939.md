### Speculative decode on engine lanes

- The runtime now verifies Gemma 4 EAGLE and greedy n-gram windows in one forward across active lanes. Exact modes and single lanes keep the singleton verifier. Gemma 4 accepts an explicit n-gram request without an EAGLE sidecar.

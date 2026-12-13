### Workload case identity is content, not location

- A `WorkloadCaseV1` `case_id` no longer depends on where a file lived or how the case was reached: `compute_id` now excludes the whole `provenance` (source kind, path, hash, extractor, commit) and every fixture `path`. A fixture is its name, kind, sha256 and seed. `ProvenanceV1` gains an optional `details` map (absent when empty, so existing cases still deserialize) for source locators and descriptive source text.
- `pm-census extract programs` keeps `golden.source` and `nodes_from.{capture,note}` in `provenance.details` instead of `config`, and names `pm_decode_twins.rs` by its repo-relative path in each node's join text. The same manifest read from another checkout, path or commit now gives the same ids.
- `crates/railgun-jitcorpus/programs.json` names each capture and golden source by commit, arch and what was captured, not by host or home path; the lab-provenance guard test now scans it too.
- One-time break: every case id changes once (corpora sealed under the old rule fail `verify_id` and must be re-extracted).

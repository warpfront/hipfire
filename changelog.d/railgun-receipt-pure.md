### Fixes: railgun receipts are a pure function of the object and the certifier

- **Fixed: a railgun receipt no longer embeds the repository's HEAD.** `railgun-cert`
  stamped every receipt with `git rev-parse HEAD` of its build-time source directory,
  run when the corpus tool ran. The receipt's SHA-256 is part of every node's
  mixed-profile digest (`railgun::g4::mixed_profile_digest`), so one fixed binary
  named a different digest of one program in each worktree (and a shipped binary, on a
  host without that directory, a third): a digest pinned from a capture could only hold
  in the checkout it was captured in. The field is now the constant `not-recorded`
  (the corpus index's `source_commit` still names the building commit; no digest covers
  it). `railgun-jit-corpus native-receipts` prints the receipt digests of the embedded
  objects, `crates/railgun-jitcorpus/tests/receipt_pure.rs` pins that they ignore git,
  and `scripts/check-digest-repro.sh` builds the tool twice from one commit and
  requires them equal. Lab mixed-profile digests captured before this change are
  stale and must be re-captured (`scripts/b3-inventory.sh run`).

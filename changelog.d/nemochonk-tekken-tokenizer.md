### Added: NemoChonk Tekken tokenizer loading

- **Added: Tekken JSON metadata loading for NemoChonk.** `Tokenizer::from_hfq_metadata` now reads the converter's `tekken` blob with raw-byte BPE ranks, Tekken special placeholders, exact pretokenization, and BOS/EOS handling; malformed layouts are refused instead of silently mis-tokenizing.

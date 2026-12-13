### G12 engine loop

- **Fixed the A/B evidence judges (HIPF-773).** Missing concurrency cells or request rows fail the receipt. Batch and native MTP controls must finish normally, and native MTP abort and control runs must agree on B0 token IDs. A missing native MTP capability now produces a failed receipt.

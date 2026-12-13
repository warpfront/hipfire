### Changes

- **Lab: the gfx1100 G4 parity census reads real command streams.** `scripts/railgun/g4-ib-census.py` parses the submitted gfx11 PM4 dwords of the retained Redline tape and of the served owned program, dispatch-indexed, into a per-boundary (wait, acquire) table, aligns the two and lists every boundary where the owned stream is weaker. The Inkling-2 hardware suite gains a lab capture (`xtx_g4_parity_capture`) that dumps both streams and the owned parity digest from one process. No product behavior changes.

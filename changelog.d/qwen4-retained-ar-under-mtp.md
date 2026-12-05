### Flash-Next one-row decode stays retained with the MTP head attached

- On gfx1201 a Flash-Next load with the native MTP head now keeps the retained Redline tape for its one-row autoregressive step, including the step that also captures the wide hidden row. Before, any attached drafter turned the retained default off, so every fallback and retired token ran eagerly and `--spec auto` lost throughput to spec off.
- The tape is recorded per GDN ring half and per wide-capture destination: a drafter that moves the live recurrent state between ring halves replays the matching tape instead of running that step on plain HIP. Multi-row verify windows stay eager.
- Other drafter kinds and the drafter-off load are unchanged.

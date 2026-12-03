### Changed: Inkling-2-Mini says at load why the owned decode route is unavailable

- **Changed: one info line at load when the owned decode route cannot run.** When no receipt
  corpus resolves and none can be built (the `railgun-jit-corpus` tool is not beside the daemon,
  in `$HIPFIRE_HOME/bin` or on `PATH`, or an explicitly named corpus directory holds no corpus),
  the load now prints `[inkling2] owned decode unavailable: <cause>; decoding on retained PM4`.
  Before, only the first decode token logged a decline that did not name the cause. Decoding
  itself is unchanged.

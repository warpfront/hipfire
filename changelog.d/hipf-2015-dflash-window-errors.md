### G12 engine loop

- **DFlash window sync errors and guard feed on the CPU** (HIPF-2015). A
  device whose synchronize fails pins the prefixes of the guard and probe sync
  errors and the one abort of the step. Further tests pin the refusal of a step
  off the target rows, the guard feed of `run_step` and the forward of the
  request config through `Speculator::configure_request`. Token streams do not
  change.

# Engine-loop A/B parity harness

`scripts/engine_loop_ab.py` is the parity gate for the G12 engine loop
(HIPF-468). It runs **one daemon binary as two processes**, one with
`HIPFIRE_ENGINE_LOOP=legacy` and one with `HIPFIRE_ENGINE_LOOP=engine`,
drives the same scenario matrix through both and diffs what they produce.

The harness also works on a binary that does not know the flag yet: both arms
then run the legacy loop and must come out all-equal. That run proves the
harness itself reports no false diffs. Repeat it after any harness change.

## Run

Every run loads a model, so hold the halo GPU lock:

```sh
flock ~/.halo-gpu.lock python3 scripts/engine_loop_ab.py \
    --daemon target/release/daemon \
    --route qwen4-ar.json \
    --out ~/mesh-validation/<KEY> [--perf] [--conc | --conc-only] [--batch | --batch-only]
```

The separate LFM3 fallback A/B check:

```sh
PYTHONPATH=scripts python3 scripts/tests/lfm3_fallback.py DAEMON MODEL OUT_DIR
```

The harness takes the fixture digest from `fixture-sha256` (one global cache,
HIPF-1131), found on `PATH` or in `~/.local/bin`. It writes the digest of the
tool to the receipt as it is, after a check of the format (64 lowercase hex
characters). A tool that fails or prints another format stops the run with
exit `2`. Without the tool, the harness hashes the file and keeps the digest in
a per-`--out` cache. That cache keys on path, size and mtime, so a same-size
rewrite with the old mtime keeps the old digest.

Exit code `0` means every gate passed (see Gates). `1` means a gate failed, and
`2` means a harness or daemon failure (load error, daemon exit, event timeout).
`--self-test` checks the diff rules and gates without a GPU. `--conc` also runs
the route's concurrency matrix (see Concurrency), `--conc-only` runs only that;
both need the `hipfire` CLI (`--hipfire`, default: next to `--daemon`).
`--conc`, `--conc-only` and `--self-test` also need `bash`, `tee`, `sha256sum`
and `python3` on `PATH`. The wire tap (`daemon-tap.sh`) runs them from `PATH`;
it does not use the interpreter that runs the harness. Without `python3` on
`PATH`, the tap sends no request to the daemon, and `--self-test` fails with a
`JSONDecodeError`.
`--batch` also runs the batch-path cache scenario (see Batch-path cache
scenario), `--batch-only` runs only that; `--conc-only --batch` runs both
without the A/B scenarios. Outputs in `--out`:

- `<route>.json` (`<route>.conc.json`, `.batch.json` or `.conc-batch.json`
  without the A/B scenarios): the receipt. It holds the verdict, the
  per-scenario status and notes, the sampled, loop, isolation, G-spec, G-perf,
  concurrency and batch results, the daemon (and CLI) md5, the fixture sha256,
  the harness sha256 (plus git head and a dirty flag when run from a checkout),
  the host state and every arm's raw results.
- `<route>.<arm>.jsonl` / `.stderr`: each daemon's raw stdout and stderr
  (`<route>.batch.<arm>.*` for the batch scenario).
- `<route>.conc.<loop>-<backend>.{json,log,wire.jsonl,wire.jsonl.in}`: each
  concurrency arm's bench JSON, bench stderr (with the daemon's stderr), the
  tapped daemon stdout and the tapped requests the bench sent (`.in`: check a
  prompt there, not in the configuration).
- `EVIDENCE.md`: one row per run, with the harness sha256, daemon md5, fixture
  sha256, exact command, receipt path, result and disposition.

Both arms run with `HIPFIRE_EMIT_TOKEN_IDS=1` (except the perf arm), so every
request also records its committed token ids and positions; tokens are then
compared on ids as well as text. A family that emits no ids is compared on text
only.

Every daemon that the harness starts (A/B, perf and `--batch`), and the
`hipfire` CLI of `--conc`, runs with `HIPFIRE_CHAT_CURRENT_DATE=2026-12-19`
(`CHAT_DATE` in the script). This value replaces a value in the caller env.
`hipfire bench` starts the `--conc` daemon through `daemon-tap.sh`, and that
daemon gets the env of the CLI. To use a different date, set it in the route
`env`. A route value that is empty or only white space removes the pin. The
daemon then uses the UTC day of the wall clock (`render_time_date`).

The chat render adds the date to a leading system message
(`JinjaChatFrame::render_messages`). A template that reads it puts it in the
prompt. For example, MiniMax-M2 renders `Current date: 2026-12-19`.

Without the pin, each request with a system turn gets a new prompt on each UTC
day, and its ids can change (HIPF-1556). Thus the receipts of a template that
reads the date compare across days only with the pin. A receipt from a harness
without the pin (before HIPF-1557) holds the UTC date of its run day. Compare
its ids only with a run on that day, or with a run that sets that date in the
route `env`.

## Route file

```json
{
  "name": "qwen4-mtp",
  "model": "~/.hipfire/models/<fixture>",
  "load": {"max_seq": 8192, "mtp_mode": "on"},
  "env": {"HIPFIRE_PLE_FORMAT": "q4"},
  "max_tokens": 64,
  "perf_decode_tokens": 256,
  "spec_noise": true,
  "eos_ids": [248046, 248044],
  "expect_engine": true
}
```

`load` is passed verbatim as the daemon `load` params. Spec variants are their
own route files: Qwen4 native MTP via `"mtp_mode": "on"`, a DFlash drafter via
`"draft": "<path>"`. `env` is applied to both arms. Never put
`HIPFIRE_ENGINE_LOOP` in it, because the harness sets that per arm. A
`HIPFIRE_CHAT_CURRENT_DATE` in it replaces the date pin (see Run).

- `spec_noise` (default false): compare the speculation counters loosely (see
  below). Set it only for a route whose legacy counters are nondeterministic
  (Qwen4 native MTP, HIPF-474).
- `expect_engine` (default false): every engine-arm done envelope must carry
  `"loop": "engine"`. Set it on every route on the engine allowlist, so that
  an engine arm that silently fell back to legacy fails.
- `expect_sampled_legacy` (default false): with `expect_engine`, the engine
  arm's sampled scenarios (`seeded_repro`, `seeded_sweep`) must instead carry
  `"loop": "legacy"` with a `fallback`. Set it only on a load whose load log
  line reads `qwen4 native MTP sampled: off …` (sampled requests run AR and
  fall back to legacy). Where the load logs `native MTP sampled: on`, the
  drafter verifies the sampled windows and the engine serves them, so the
  route omits the key and `expect_engine` requires `"loop": "engine"` on the
  sampled scenarios too (HIPF-2195).
- `tool_call`: send the specified `prompt` and `tools` on both arms. Check
  that each emits one call with `expected_name` and `expected_arguments`, with
  matching event and terminal payloads, a `tool_calls` finish, and no protocol
  markup in the answer. Identical wrong output on both arms still fails.
- `load_opt_in` (default false): for LFM3, require `cache_capable: false` on
  legacy and `true` on engine. Only that validated field difference is ignored
  in the load comparison.
- `require_token_ids` (default false): validate each committed token-id and
  position as a nonnegative integer and check the engine's token count even
  for an empty id list (with the terminal-EOS allowance).
- `require_exercised` (default empty): explicitly gate named scenarios. Abort
  retry success is checked separately from prefix reuse; a cold retry is
  recovery, not proof of reuse.
- `sampled` (default true): LFM3 sets this to false because the legacy sampler
  uses the wall clock instead of the request seed. Greedy checks still compare
  committed token IDs and positions.
- `conc`: the concurrency matrix, see Concurrency.
- `batch_load` (default `{"continuous_batch_size": 4, "serve_vmm_batch": {}}`):
  merged over `load` for the batch-path cache scenario.
- `batch_pair_decode_twins` (default false): on Qwen3.5 27B AR, send P1, P~1
  and D1 in step 2. In step 3, send P1r alone, then D1r and D~1 together.
  The long P prompt can otherwise start one twin a decode epoch later.
  With non-exact lanes, the two states can then differ even without an abort.
  All token, abort and reuse checks still apply.
- `batch_reuse` (default `"turn"`): what a batch-path follow-up must reuse.
  `"turn"`: its conversation's whole committed previous turn. `"prompt"`: a
  prefix of the previous prompt only, at least legacy's reuse; set it on the
  Gemma 4 routes, whose template re-renders earlier replies (see Batch-path
  cache scenario).
- `chat_system` (default false): open every multi-turn, interleaved and batch
  conversation, and both abort scenarios, with a long system message (about
  430 tokens) whose first line names the conversation, so every prompt is
  longer than the 256-row prefill chunk and a first-chunk reuse comes only from
  the same conversation. `--conc` sends it as `hipfire bench --system` (the
  bench's `Q<round>-<i>.` tag names each conversation) and runs one bench
  process per k: a round sends the same conversations at every k, so in one
  process a k>1 request would reuse its k=1 twin's prefix (Loki HIPF-645 B1). Set it on the Gemma 4 routes: a
  Gemma 4 follow-up reuses only the previous prompt rounded down to the chunk
  (or a 1024-token stride snapshot), so short prompts reuse nothing (HIPF-598).
- `perf_decode_gain` (default false): G-perf labels a decode gain above +2 % as
  `intended`. The label does not change the pass condition.
- `legacy_cold` (default false): the legacy loop of the route restarts every
  turn cold and reuses nothing. `multi_turn` turns after the first are then
  judged like intended diff 4: the engine must reuse a prefix, and more reuse
  than legacy over the same prompt is `intended`. Set it on the Inkling-2
  route (HIPF-574).
- `multi_turn_eos_row` (default false): after a `multi_turn` turn that stopped
  on EOS, the legacy loop of the route keeps one more row of the next prompt
  (the template's row after the EOS) than the engine. The engine then reuses
  exactly one token fewer of the same prompt, which is `intended`. Set it on
  the LLaMA, Qwen2 and Qwen3.5 AR routes (HIPF-986, HIPF-1286).
- `multi_turn_eos_row_drift` (default false, needs `multi_turn_eos_row`): on
  the turn that reuses one row fewer, the engine prefills the row after the EOS
  in its prompt batch. The legacy loop decoded that row through its one-row
  path. The different numerics can change the tokens of that turn. A token
  diff on that turn is then `intended` when both arms end it on a normal
  finish and both the text and the token ids differ (other event boundaries
  with the same text resend the same history, so the later turns stay
  compared). The later turns answer another history: the harness does not
  compare them, it fails one that does not end on a normal finish on both
  arms, and it fails one whose engine `cached_tokens` is below the whole
  prompt (`cached_tokens` + `prefill_tokens`) of the previous engine turn.
  Set it on the
  `qwen38-27b-ar` route (HIPF-1600). On MQ4G256V2 its `mt1` reused 47 rows
  against 48 and gave other text. The legacy loop on the engine `mt0` state
  gave the engine text, and a cold engine prefill gave the legacy text
  (HIPF-1598).
- `legacy_spec_eos` (default false): the legacy speculative window of the
  route commits and counts the terminal EOS that it ends on (intended diff 8).
  Applied in both the A/B judge and the `--conc` judge. Set it on the Muse
  Glimmer DFlash route (HIPF-1363) and the LFM2.5 n-gram routes (HIPF-1281).
- `eos_ids` (default `[]`): the terminal EOS ids of the route's model, which a
  committed-id stream ends with and the engine does not count in `tokens`
  (intended diff 2). Set it to the `eos_token_id` list of the model's
  generation_config. On Qwen4 that is `[248046, 248044]` (`<|im_end|>` and
  `<|endoftext|>`): both loops stop on either one. A Gemma 4 route needs
  none, because its stream never commits the EOS. The `--batch` and `--conc`
  gates check that every finished engine request has `tokens` = its committed
  ids minus a terminal EOS id. The last id is terminal when it is in `eos_ids`
  and the request ran past `min_tokens` (default 0). The request decides this,
  not the engine `finish_reason`. A finished request with a count but no
  committed ids fails. `compare` checks this for engine rows with ids, and for
  empty or missing ids on `require_token_ids` routes; other routes may remain
  text-only when their family emits no ids.

## Scenarios

| Scenario | Requests | Compared |
|---|---|---|
| `load` | the `loaded` envelope | non-timing fields |
| `cold` | first greedy request on a fresh load | token events, done fields |
| `multi_turn` | 4 turns, each resending the history | token events, done fields incl. `cached_tokens` |
| `interleaved` | two 2-turn conversations sent A1 B1 A2 B2: each turn 2 must reuse its own conversation's prefix with the other's state live in between | token events, done fields incl. `cached_tokens` |
| `abort_prefill` | long prompt with the abort queued right behind it, then the same prompt again | abort result and the follow-up incl. `cached_tokens`. The abort lands at the loop's first stdin poll, which on some families comes after decode tokens |
| `abort_decode` | abort after the 8th token or reasoning event, then the same prompt again | both arms must report `done`/`aborted` with a nonempty committed prefix; compare that common prefix and the follow-up exactly |
| `eos_budget` | probe the natural length `n` on the legacy arm, then rerun both arms with `max_tokens` `n` and `n+1` (the engine arm reuses the legacy `n`, because its own probe does not count EOS) | token events, done fields |
| `seeded_repro` | the same seed twice at T=0.8 | each arm must reproduce itself; `cached_tokens`/`prefill_tokens` exact |
| `seeded_sweep` | `--seeds` seeds at T=0.8 | the engine must give as many distinct outputs as legacy (it honours the seed); TVD of the first-8-token mix `<= --tvd-max` (0.35); `cached_tokens`/`prefill_tokens` exact |
| `isolation` | the `cold` prompt again, after every scenario above | cross-arm like `cold`; within each arm its tokens and ids must equal `cold`'s (state-leak check) |

When a route requires `abort_decode`, each A/B daemon uses a 4096-byte stdout
pipe and a one-line reader queue. The LFM3 bound on read-ahead assumes one
`committed` record per token. The self-test stalls the reader after event 7
and checks that the abort stops a burst within 8 to 128 events out of 256.

For `abort_decode`, the receipt pairs each event's `recv_ms` with its daemon
`t_ms` if present. `recv_ms` and `abort_send_ms` start at the generate request.
If each visible event has one commit, the first commit past half the budget
marks the end of the window. A later abort send indicates harness lag.
The scenario stays unexercised and a required gate fails. On LFM3, a reader
stall can also block the daemon. If the harness sends the abort on time but
decode continues past the window, the harness reports `decode exceeded the
window despite timely abort`, not `harness lag`. It counts this as a difference
and does not replace a failed run with a later result.

The aborted stream's length is not compared, because the abort lands
asynchronously and a run may emit a few more tokens before it sees it. Done
fields are compared except timing keys (`*_ms`, `*_s`, `*tok_s`, `*_us`,
`*_us_per_token`, `*timings`, `dflash_profit_ratio` (a wall-time ratio), ...,
at any nesting depth), `floor.source` (cold vs cached floor snapshot provenance),
`floor.cold_windows` (first-use graph/JIT/VMM timing counter)
and `loop`. On `load`, live free-RAM `card_cap` (and the `card <N>` clause of
`load_summary`) is normalized so unified-memory page churn does not flake the
comparison while `max_seq` and all static load fields stay strictly compared.

**Scenario status** is `equal`, `intended` (only whitelisted diffs),
`unexercised` or `diff`. Only `diff` fails a scenario. `unexercised` means the
scenario did not test what its name says: the `eos_budget` probe hit its
budget before EOS, a `multi_turn` turn after the first reused no prefix
(`cached_tokens` 0), a prefill abort missed or landed after visible events,
or a decode abort landed before 8 events or past half the budget.
Committed IDs on a prefill cancel, a missing decode cancel or an empty
decode prefix fail the comparison. A required cancel must pass the timing
check too. An `interleaved` turn 2 or an abort follow-up with no engine
prefix hit leaves reuse unexercised. A completed
abort retry proves recovery, not reuse. The legacy loop keeps one live session
record and drops it on an abort (Qwen4 AR on halo: `interleaved` turn 2 and
both abort follow-ups reuse 0, HIPF-472), so these measure the engine's N
records. The receipt verdict is `pass-partial` (exit 0) whenever a passing run
has any unexercised scenario or partial isolation; EVIDENCE names them. A gate
that relies on one needs another route or fixture. Baseline: on Gemma 4
26B-A4B, `multi_turn`, `abort_prefill` and `abort_decode` are all
`unexercised` (HIPF-475).

**Speculation counters** (`tau`, `cycles`, `rounds`, `accepted`,
`mtp_windows`, `floor_ar_windows`, `ar_windows`, `mtp_retired`, `ngram_mod_*`,
`dflash_retired`, `dflash_retire_cycle`) are compared
exactly by default. With `"spec_noise": true` a differing value is a
`spec-stat` note and only G-spec judges it. On Qwen4 native MTP these counters
differ between two **legacy** processes even when the tokens are identical,
with or without the AR floor (HIPF-474). A counter present on one arm only is
a diff in both modes. These comparisons cover the greedy scenarios; the
`seeded*` scenarios compare only the prompt-side fields.

### EOS at the minimum token count (HIPF-902)

If `min_tokens = max_tokens = n`, an EOS id at position `n` (count from 1)
is an ordinary token. The request cannot stop on EOS yet. The budget ends
the request, so the correct `finish_reason` is `length` and `done.tokens` is `n`.

In the HIPF-572 probe on `beta` `0f66580aa`, Qwen4 Flash-Next ended with
id `248046` at `n = 7` and `n = 26`. Legacy MTP and DFlash2 reported `stop`.
The engine reported `length` for both singleton and batch requests. Both
loops reported `length` for AR. The ids and counts matched across loops.
`compare` reports the `stop` versus `length` mismatch as a `diff`.
The `eos_budget` exception below applies only in the opposite direction.

## Intended diffs (whitelist)

These are reported as `intended` and do not fail the run:

1. **Per-request RNG.** The engine seeds a per-request RNG instead of the
   global `reset_cpu_sampler_rng`. Sampled output is therefore never compared
   bitwise across arms: only `seeded_repro` (within an arm) and the
   `seeded_sweep` distribution are checked.
2. **Terminal EOS not counted in `tokens`.** When the committed ids of both
   arms are equal and end with an id in the route's `eos_ids`, engine
   `tokens` = legacy `tokens - 1` = the number of ids − 1. The finish reason
   does not decide it: a `tool_calls` finish on EOS gets the allowance, and a
   stop string does not. An EOS below the request's `min_tokens` does not get
   it either: it is an ordinary token, which both loops count (HIPF-669).
   The finish reason of the engine does not matter, so a `length` finish on
   a terminal EOS is counted like a `stop` finish (HIPF-903). This applies to every engine request, on the resident state or
   in a lane (`serve.vmm_batch`), because both count the request's run, not
   the lane's stream (HIPF-572). Legacy counts the EOS on the singleton and in
   the batch.
3. **Stop on the last budget token** is `finish_reason: "stop"` on the engine,
   following the `qwen_dflash_hit_length_cap` semantics. Legacy `length` vs
   engine `stop` is allowed in `eos_budget`.
4. **More prefix reuse where legacy drops its record.** In `interleaved`
   turn 2 and the abort follow-ups, engine `cached_tokens` above legacy's is
   allowed when `cached_tokens + prefill_tokens` (the prompt) is equal and the
   tokens are equal (M1 gate: N live records, a reusable session after an
   abort). Less reuse than legacy is a diff.
5. **Gemma 4 at the cache cap** (not a harness scenario; judged by hand,
   HIPF-546). A request whose `max_tokens` exceeds the context left is clamped
   to `max_seq - prompt - 1` on the engine and ends `length` 2 tokens before
   legacy (whose last picks are emitted without running); the ids are a prefix
   of legacy's. A prompt of `max_seq - 1` tokens is refused on the engine.
6. **Committed positions.** Every engine route and legacy Gemma 4 AR stamp each
   `committed` token with its conversation position. A legacy Gemma 4 EAGLE or
   n-gram request starts at the first generated token. Every position
   difference is a diff (HIPF-552), except in these two cases:
   - A/B scenarios: on a route whose `load` names a `drafter` (Gemma 4 EAGLE),
     equal token ids at different positions are `intended` (HIPF-471).
   - `--conc`: the `ref` arm is legacy, its load ack has `arch` `gemma4`, and
     the `ref` request ran speculation (its `done` has `spec`). Then the engine
     position must equal the legacy position plus the ref's `cached_tokens` and
     `prefill_tokens` (HIPF-1466). A receipt without `arch` gets this rule only
     on a `"gemma4_eagle"` route, so an old n-gram receipt still fails.
7. **Gemma 4 AR decode gain.** The engine greedy decode reads back only the
   device argmax. Legacy `generate_gemma4` reads back all 262144 logits per
   token and samples on the host. The engine decode is therefore faster: about
   +2.3 % on Gemma 4 26B-A4B on halo, with equal tokens (HIPF-589). On a route
   with `perf_decode_gain`, G-perf labels a decode delta above +2 % as
   `intended`. This label does not affect the pass rule: either metric below
   −2 % fails, and any gain passes.
8. **Glimmer legacy DFlash counts its terminal EOS.** On a route with
   `legacy_spec_eos`, a legacy speculative window that ends on an id in
   `eos_ids` commits that id and counts it. The legacy Glimmer AR loop and
   the engine end the turn on it and do not commit it (HIPF-1363). Legacy
   ids = engine ids + that EOS id, with legacy `tokens` = its ids and engine
   `tokens` = its ids, is `intended`. Any other count is a diff. The text
   events stay equal.
Every other difference is a diff.

## Gates

A run passes when all of these hold:

- **G-tok:** no scenario is `diff`.
- **Sampled:** both arms reproduce `seeded_repro`, and `seeded_sweep` passes.
- **Loop:** every done envelope carries `loop` once an arm emits it at all;
  the value is `legacy` or the arm's own. With `expect_engine`, every
  engine-arm done envelope is `engine`, the sampled scenarios included:
  where the load logs `qwen4 native MTP sampled: on`, the drafter verifies
  the sampled windows and the engine serves them, so the route omits
  `expect_sampled_legacy` (HIPF-2195). A route sets that key only for a load
  whose load line logs `sampled: off`, and then the engine arm's
  `seeded_repro` and `seeded_sweep` dones must carry `legacy` with a
  `fallback`. A pre-engine binary emits no `loop`
  and passes. When the engine arm's load ack declares an engine route
  (`engine.ar` or `engine.verify` with `engine: true`), every engine-arm
  `legacy` done must carry `fallback`; only an aborted done with an explicit
  integer `completion_tokens: 0` is exempt. This count does not establish whether
  the request was admitted.
- **Isolation:** within each arm, `isolation` gives `cold`'s tokens and ids
  when it prefilled cold or restored the whole prompt. A partial prefix reuse
  is not token-exact with a cold prefill (see Concurrency), so it is
  `unexercised`.
- **G-spec:** for a route whose legacy arm reports `tau`, the engine reports
  `tau` on the same requests and its mean over every greedy request is at
  least legacy tau − 1 %. On a `spec_noise` route (Qwen4 MTP) G-spec is
  report-only: its ~150 windows spread ~1 % sd run to run on one binary
  (HIPF-474, HIPF-615), so a 1 % bound cannot tell a clean engine from a
  ~3 % regression. Run `--conc` there; its k=1 cells (500+ windows each) gate
  tau. A `spec_noise` A/B run without a conc k=1 G-spec cell is
  `pass-partial` (unexercised `G-spec`). Set `spec_noise` only on routes whose
  counters really differ between same-binary runs (Qwen4 MTP), not EAGLE or
  DFlash2.
- **G-perf** (`--perf`): a resident-daemon smoke gate. One daemon for each arm,
  legacy first and then engine (the arms are not interleaved). Each daemon
  serves a warm request and then `--perf-reps` (3) requests. Rep N sends the
  same prompt to both arms. The prompt starts with N, so no rep reuses the
  prefix of another. The reps are different workloads: the generated text and
  the speculation change with the prompt. The gate takes the delta of the two
  arms for each rep and then the median of these deltas, so it never compares
  two arm medians that come from different prompts. The gate reads the
  unrounded medians; the receipt keeps four decimals. Each median delta must be
  at least −2 %: exactly 98 % of legacy passes (the check allows 1e-9 of float
  noise). Gains of any size pass, and one metric cannot offset a loss in the
  other. Each rep records the loadavg, foreign `/dev/kfd` holders, the current
  gfxclk, `cached_tokens` and the sha256 of its prompt. The receipt names the
  policy: `perf.policy` is `resident-daemon`. Take perf numbers only under the
  lock with no foreign
  `cargo`/`rustc`, and treat a single delta under ~5 % on halo as noise until
  it repeats.
  - The run stops with exit code 2 and writes no receipt (the raw daemon logs
    stay in `--out`) when a perf request fails or ends with a finish reason
    that is not normal, when a rate is missing, when a route that is
    `cache_capable` in its load ack reports no `cached_tokens`, or when a rep
    reuses more than 5 % of its prompt. It stops too when a perf daemon does
    not shut down clean: the unload gets an `error` event, the daemon sends no
    `unloaded`, the daemon exits with a status other than 0 (a signal counts),
    or it must be killed (status -9). The harness always closes the stdin of
    the daemon and reaps it. A failed request keeps its own error. A cleanup
    failure after a failed request is added to that error. Without a failed
    request, a cleanup failure (a daemon log that cannot be closed) is an
    error of its own. `--perf-reps` must be 1 or more.
  - `Daemon.close` does the same for every stage: an `error` event with no
    request id, a JSON answer that is not an object or a missing `unloaded` is
    an unload problem. A line that is not JSON is skipped, as everywhere in the
    harness. A daemon that exits 0 after such a problem gives `daemon_rc` 256
    (no real exit status), so the A/B stage, the engine arm of the batch stage
    and the MTP prefill pair, which compare the status with 0, fail on it too.
    The legacy arm of the batch stage is a reference row and does not gate the
    run. A late `error` event that carries the id of an earlier request is not
    an unload problem.
  - A resident daemon cannot show a load-time effect or a first-request
    effect, and the arm order is fixed. The gate is not a fresh-process commit
    A/B. A number that you cite later still needs the matched fresh-process
    samples of `docs/methodology/perf-benchmarking.md`.
  - The prompt text differs from a receipt that was made before HIPF-1129, so
    the absolute tok/s differs too (Gemma 4 EAGLE: 64 to 69 decode tok/s
    against 79). Compare the two arms inside one receipt only.
- Both daemons exit 0.
- With `--conc`: every concurrency gate below.

## Concurrency (`--conc`)

The route's `conc` block runs `hipfire bench --concurrency` once per arm, the
daemon behind a wire tap (`daemon-tap.sh`, `HIPFIRE_DAEMON_BIN`): the bench
JSON gives each request's wire times, the tapped stdout its tokens, ids and
done envelope. Before each arm the harness waits (at most 120 s) until no
hipfire GPU reservation lock is held, because the previous arm's daemon can
still hold it after its bench returned.

```json
"conc": {
  "k": "1,2,4",
  "workloads": ["stateless", "multiturn"],
  "runs": 3,
  "arms": [["legacy", "noslots"], ["engine", "batch"], ["legacy", "batch"]],
  "ack_exact_greedy": false,
  "ref": ["legacy", "noslots"],
  "target": ["legacy", "batch"],
  "tol_pct": 2.0,
  "args": ["--num-prompts", "16", "--max-tokens", "128", "--max-seq", "16384", "--spec", "off"]
}
```

- `arms`: `[loop, backend]` pairs; `backend` is the bench `--backend`
  (`noslots`, `batch` = the `serve.vmm_batch` route, fn-lanes on Qwen4, or
  `slots`). Each arm is one bench process, `--workload both` unless
  `workloads` names one. Defaults: legacy and engine on `noslots`.

- `ack_exact_greedy` (required when `arms` includes `["engine", "batch"]`):
  declares whether Greedy requests are row-exact for every phase this load
  can run. Each bench capture records `arch` and the continuous-batch fields
  from only the first daemon `loaded` frame; later `loaded` frames in that
  capture are not recorded, and separate captures produce separate group
  acknowledgements.
  A missing `continuous_batch_exact_greedy`, a non-boolean exactness flag,
  a route/load mismatch or differing group acknowledgements fails `engine-batch` only;
  `engine-noslots` and `legacy-batch` are not checked. Outside `lane_drift`,
  an engine-batch C1 mismatch fails regardless of this key or cached-prefix
  reuse. On `lane_drift`, an exact-true load makes every C1 != CN and every
  mismatch with `ref` fail at every k; exact-false keeps the bounded lane
  drift. A follow-up whose earlier turn drifted keeps the HIPF-931
  per-request exemption and still counts against the drift bound.

- `args`: extra bench arguments, e.g. `--spec mtp` for a spec route.
  `--runs`, `--concurrency`, `--backend`, `--workload` and `-j` are set by the
  harness.
- `ref` (default legacy-noslots): the serialized legacy loop, the token
  reference at every k.
- `target`: the arm an engine arm must match at k>1 (Qwen4: legacy fn-lanes;
  Gemma4, which has no batched route: legacy-noslots). Omitted, no
  throughput/TTFT gate.
  For Raon on one gfx1151, use `raon-ar.json` and `raon-dflash2.json` in
  `benchmarks/engine-loop-ab/` with `--conc`. Both compare engine lanes
  with `legacy-noslots` at k=1,2,3,4. The DFlash2 route keeps the singleton
  proposal width. Compare window counts and tau per request, not just
  the mean tau. The exact modes use singleton kernels for exact rows.
  `HIPFIRE_QWEN4_LANE_ROW_EXACT` controls the shared lane store, including
  Raon. For the seeded check, omit top-k, top-p, min-p and penalty controls
  so that the request uses the model defaults. An accepted EOS ends the
  window. The target and the drafter keep the input rows before EOS.
  The `auto` policy still selects legacy for Raon.

  A route with no lanes serializes its k>1 requests on both
  loops, so the aggregate out tok/s of one sample varies by more than the 2 %
  tolerance. For such a route, run the k>1 cells in both arm orders (AB and
  BA). Judge them on the engine/legacy ratio of each request's daemon
  `prefill_ms` and `decode_ms`, paired by request id. Record load,
  cargo/rustc processes and sclk at 1 Hz. Use only the rounds in which
  **both** arms ran with at most 2 cargo/rustc processes and no sclk dip
  below 2300 MHz (ticks below 700 MHz are idle), and keep at least one such
  round per arm order. The route passes when, per workload, the median paired
  ratio of `prefill_ms` and of `decode_ms` is within ±2 %. The harness does
  not compute this gate: it still reports `target` and exits 1 on a `target`
  failure, so judge the route by hand and treat that aggregate result as
  report-only.
- Each configured arm must contain every workload/k cell. Each cell needs at
  least one measured sample. Every group must include its full planned
  population of conversations and turns, including the default prompt count.
  Each measured attempt on every arm must have one terminal: `done` with a
  `stop`, `length`, or `tool_calls` finish reason. A second terminal fails the
  gate; the receipt keeps the first. The first terminal must match an exact
  submitted `generate` key and the client's pending-key routing decision.
  The `.wire.jsonl.pending` sidecar lists the output line numbers routed to
  pending requests. The raw output still exposes late duplicate terminals.
  The harness writes a new `.invocation` ID for each bench process. Before
  replay, match it against the CLI report and both `.complete` EOF markers.
  Then verify each tape's SHA-256 against its marker.
  The matching CLI parses both tapes with the live client parser, including
  terminal frames that arrived after release. An offline read error stops
  replay and invalidates the entire capture. The judge verifies the sidecar's
  ordered ordinals against the CLI report. It requires one cell per scheduled
  workload and concurrency, every scheduled round, and a one-to-one match
  between measured submissions, routed terminals, and CLI streams. It checks
  the success flags, token counts, token text digest, and whether `t_first`
  agrees with routed token presence, even for rejected samples. The configured
  backend must match all report cells and submitted IDs. Each submitted
  warmup needs one routed successful `done`; any duplicate warmup terminal
  fails capture. The parser retains the first warmup error and scans the
  rest of a trusted tape for diagnostic rows. It publishes no metrics from
  that group. After reconciliation, an incomplete population rejects only
  its cell; valid sibling cells still count.
  The population uses the configured count or the CLI shape default (steady: 64;
  BetterBench: 48), not the number of captured rows. Each configured arm
  needs the full set of canonical request keys. Keep rejected rows for diagnosis.
  Historical tapes without this evidence cannot certify a live gate.
  The traced reader flushes terminal markers before delivery. This can affect
  benchmark timing; CPU protocol controls do not establish its GPU overhead.
  Every legacy `done` must stamp `loop: "legacy"`. An `expect_engine` route
  needs an engine arm with `loop: "engine"`. Other engine arms accept either
  known stamp, or omit the field throughout the arm. Explicit null is invalid.
- `lane_tau`: a stored engine baseline for the k>1 lane tau gate, as a path
  relative to the route file. Omitted, k>1 tau is report-only. Write it from
  the `--conc` receipts (`runs` ≥ 3) of the accepted build:
  `engine_loop_ab.py --lane-tau-baseline OUT SOURCE_SHA RECEIPT...`.
  Each receipt needs a passing stored verdict, a passing current concurrency
  verdict, and validated engine measurements at k>1. A capture error rejects
  the receipt before the file is written. Pooled receipts must match the
  resolved inputs, execution settings, fixture and build digests. The inputs
  include first-turn requests, configuration and load parameters. The harness
  hashes the runtime environment settings and rejects repeated captures.
  A historical steady receipt without capture identity can export alone.
  The file records source digests, bench parameters, means and counts.
  The Qwen4 MTP, Flash-Next DFlash2 and Qwen4-35B-A3B DFlash2 routes and their
  baselines are in `benchmarks/engine-loop-ab/`.
- `require_reuse`: the cache cell is strict. Every multi-turn follow-up on the
  engine arm and on `ref` must reuse a prefix, every first turn must start cold
  (cached 0), both arms must hold the same requests and every request the
  route asks for (each route k, round 1..`runs`, conversation
  0..`--num-prompts`−1, turn 0 and the multi-turn follow-up), and each
  k>1 request must equal its k=1 request. A refused lane record or
  earlier-turn reuse is reported but exempts nothing. The gate asks for a
  reuse above 0, not a stated boundary: follow-ups that all reuse 256 instead
  of 512 on both loops pass (only a k>1 drop below its C1 request fails).
  Set a positive `--num-prompts N` or `--num-prompts=N` in `conc.args`, before `--` if present.
  A strict route without this option fails. The gate does not infer the count
  from the received requests.
  Without the key, zero prefix hits only mark the run `pass-partial`. Use it
  on a route whose conversations open with a long prefix of their own, e.g. a
  `--bench-shape betterbench --bb-corpus` corpus whose system messages are
  longer than 256 tokens (Gemma 4 records 256-token boundaries, HIPF-632).
  The bench reuses each conversation's prompts in every sample, so the harness
  runs one bench (and daemon) per k on such a route, as on a `chat_system`
  route, and judges the merged arms. Add `require_overlap` to keep a
  serialized engine k>1 cell failing.
  An older receipt without overlap data marks overlap unexercised. A batch
  arm with a required overlap gate must supply that evidence.
- `load`: params merged into every `load` request the bench sends, by the wire
  tap (the requests on `<wire>.in` show them; a leading `~` in a string value
  is expanded). For a load knob the bench lacks, e.g. the Gemma 4 EAGLE
  drafter: `{"drafter": "<path>.hfq", "spec": 3}` (HIPF-633). The Gemma 4
  EAGLE route is `benchmarks/engine-loop-ab/gemma4-26b-eagle.json`. Its
  top-level `load.drafter` (a leading `~` is expanded) loads the drafter for
  the A/B and `--batch` daemons too.
- `image` (HIPF-2050): the path of an image. The bench sends text only, so the
  wire tap adds it as the top-level `image` of every `generate` request. A
  leading `~` is expanded. A relative path starts at the route file. Add the
  vision sidecar in `load` (`{"vision": "<path>.hfq", "vision_mode":
  "resident"}`). The capture fails when a `generate` request on `<wire>.in`
  has another `image`. The receipt lists the sha256 of the image and of
  `load.vision` under `conc_fixtures`, and the EVIDENCE.md row adds both to
  the fixture cell. Use `workloads: ["stateless"]`: a follow-up turn would
  send the image again. The route
  `benchmarks/engine-loop-ab/qwen4-flash-next-image.json` is the Qwen4
  Flash-Next image lane gate (HIPF-1625). The route tests overlap, not
  promotion. The probe of HIPF-1625 uses one image, a text peer and
  `HIPFIRE_VMM_PROMOTE_AT=8`. The route sends an image on every request. An
  image peer can act as a barrier (`crates/hipfire-generate/src/batch.rs:589-596`).
  Thus an all-image k>1 cell can report `executed=true` and still fail
  `require_overlap`. That result is a feature gap, not a harness error. The
  route has no `target`: the gate checks the tokens against `ref` only.
- `gate_arms`: `[loop, backend]` pairs of legacy arms that the engine-arm
  gates judge: C1 == CN, tokens == `ref`, cache, `require_overlap` and
  `require_lane_exec`. Without the key, only an engine arm gets these gates.
  A legacy arm gets only the shared checks: every request finishes, the loop
  stamp and the population. Use the key for lanes on the legacy loop. The
  HIPF-1625 promotion of a Qwen4 image turn is wired there, and the engine
  loop does not admit an image request into a lane.
- `require_lane_exec`: each k>1 cell of a gated `batch` arm has at least one
  request whose `done.continuous_batch.executed` is true. Tokens that equal
  `ref` prove nothing when every request ran as a singleton. The receipt
  lists the count of each cell as `lane_exec`.
- `spec`: the `done.spec` every request of every arm must report, with at least
  one window (`rounds` > 0) and no `done.fallback` other than
  `lane_to_resident` (that one keeps running windows on the resident state).
  A cell that fails this check supplies no measurements.
  An AR fallback fails the run instead of counting as a spec row (e.g.
  `"gemma4_eagle"`, HIPF-633). With a Gemma 4 legacy `ref`, G-tok checks
  intended diff 6 exactly: engine position = legacy position + the ref's
  `cached_tokens` + `prefill_tokens` (Loki HIPF-646 S2, HIPF-690 N2).
- `require_overlap`: a k>1 cell of an engine `batch` arm fails when a sample
  is serialized (`serialized_samples`): all k streams decode together for less
  than half of the steady window (`frac_all_decoding` < 0.5), or a first-wave
  stream (the first k dispatched) gets its first token only after another
  first-wave stream that decoded more than one token has ended (later waves
  can overlap, Loki HIPF-690 S1). The bench's TTFT-linearity rejection is not
  used: it
  rejects a correct engine near its R² limit (Loki HIPF-646 S1). The gate
  measures stream overlap, not batched compute: step-interleaved decode with
  no throughput gain passes it, so read out tok/s against the target. A
  `noslots` arm runs one request at a time by design and is not gated.
  The bench still exits 1 on that rule; with `require_overlap`, an engine
  `batch` arm whose bench failed only that way (its only error is the whole
  `overlap check failed` diagnostic, every cell present) does not fail as `bench rc`, and the
  receipt lists the error under the arm's `bench_overlap_fail` (Loki HIPF-672
  B1). Every other arm keeps the bench rc as its overlap gate (HIPF-688 S1).
  Without the key the cell is listed as `serialized` only. The receipt also
  lists `max_active_lanes` per cell (the most requests that held state at the
  same time as any request of the cell); it is a measurement only from daemons
  at or after `f2dd6695c` (HIPF-642), earlier daemons report a constant 1.
- `expect_serialized` (lanes that must decline every request of the route):
  a k>1 cell of an engine `batch` arm fails when a sample overlapped
  (`overlapped_samples` > 0). The count covers every sample of every round,
  also a sample with no token and a sample that the bench rejected by its
  TTFT rule. A cell without the count fails. The bench's overlap-only exit 1
  does not fail the arm, as with `require_overlap`. The route
  `benchmarks/engine-loop-ab/qwen38-27b-mtp-smoke.json` uses it: with
  `HIPFIRE_MTP_NGRAM=on` (route `env`), each Qwen3.5 MTP request may arm the
  n-gram modifier, so the MTP window lanes decline it
  (`LaneDrafter::takes`) and it stays resident (`done.fallback`
  `lane_to_resident`). A lane that takes such a request fails the k=2 bench
  (HIPF-1597 B1, HIPF-1801). Run it with `--conc-only`.
- `exact_rounds` (lanes that run the singleton's windows, Gemma 4 EAGLE): each
  k>1 request that equals its k=1 request (C1 == CN) also reports the same
  `done.rounds`. Greedy verify keeps the ids exact whatever the drafter
  proposes, so only the window count shows a lane drafter-state defect (Loki
  HIPF-660 S2). `--batch` applies it to the twins and to S0/S1.
- `lane_drift` (lanes that share one verify forward, Gemma 4 EAGLE at
  `serve.batch_exact = off`, HIPF-700; route
  `benchmarks/engine-loop-ab/gemma4-26b-eagle-shared.json`, run with
  `--conc-only`): the accepted tokens of a k>1 request may differ from the
  k=1 request and from `ref`. The receipt counts them under `lane_drift`
  (`requests` at k>1, `c1_ne_cn`, `rounds_ne_c1`, `ne_ref`) and fails none of
  them. It fails: any k=1 request that differs from `ref`; tau below the
  `ref` cell − 2 % in any cell (not only k=1); a k>1 cell whose
  `max_active_lanes` is not k; out tok/s of a k>1 cell below
  (1 + `lane_drift_min_gain`, default 0.05) × the k=1 cell of the same
  workload in the same run, so the shared verify must beat one lane by 5 %.
  The harness counts the seconds in which a `rustc` or `cargo` process ran
  during each bench phase (`phases.k<k>.foreign_build_s` in the arm). A foreign
  build costs a phase 10-24 % tok/s (halo, HIPF-964), and a build ran in about
  half of a halo day (HIPF-965). So a foreign build only lowers the clause
  when it hits the k=1 phase. Rules per cell: a k=1 phase with more than
  `lane_drift_busy_s` (default 5) seconds of foreign build, or no record,
  leaves the clause unexercised (`pass-partial`), because it inflates the
  ratio. A busy k>1 phase that still beats the gain passes, because a build
  only lowers its tok/s; so does a k>1 phase with no record. A busy or
  unrecorded k>1 phase below the gain is unexercised: it neither passes nor
  fails, so rerun on a quiet host. The gate compares the unrounded ratio.
  The `target` clause (engine against legacy) reads no host record: a busy
  legacy phase makes it easier to pass. A bench that runs all k
  in one process (a route without `chat_system` or `require_reuse`) gives every
  k the same seconds. The count sees only `rustc` and `cargo`, not other CPU
  load. The receipt lists `shared_gain_ratio` per cell.
  A drifted k>1 request (C1 != CN) must still start
  with the first id of its k=1 request and end like it: the same
  `finish_reason`, and for `stop` the same last id, for `length` the same
  length. A follow-up whose earlier turn in the same conversation drifted
  is exempt from this check, because it answers another prompt; it still
  counts in the bound. More than `lane_drift_max_frac` (default 0.25) of the
  k>1 requests drifted fails the run (HIPF-700 receipt: 63 of 432, 14.6 %; the
  drift is deterministic). The route pins `HIPFIRE_QWEN4_LANE_ROW_EXACT=off`,
  so a caller env or `~/.hipfire/config.toml` cannot switch it to exact mode.
  Route decision (HIPF-986): the `smollm2-360m-ar` and `qwen25-0.5b-ar` routes
  set `lane_drift_max_frac` 0.30. Their off-mode lanes drift 41 and 40 of 144
  k>1 requests (28.5 % and 27.8 %), and the smollm2 drifted set is the same
  41 requests on two builds (`1be75211b` and `b5892e11a`).
  Route decision (HIPF-1600): the `qwen38-27b-ar` route sets
  `lane_drift_max_frac` 0.30 and `lane_drift_after_length`. Its off-mode lanes
  drift 25 and 26 of 96 k>1 requests (26.0 % and 27.1 %), all on Turn 1. The
  `legacy-noslots` reference drifts 24 of 96 on the same receipt.
  `lane_drift_after_length` (default false) exempts a drifted follow-up from
  the first-id and ending check when the k=1 twin of its earlier turn ended
  on `length`. The follow-up then asks about a cut-off answer, and its first
  id can tie ("The previous response was cut off…" against "I apologize…").
  The request still counts in the bound. All 48 Turn-0 answers of that route
  end at the 64-token cap.
  Route decision (HIPF-1295): the Inkling-2-Mini routes `inkling2-ar`,
  `inkling2-dflash2` and `inkling2-dspark` compare engine lanes with
  `legacy-noslots` at k=1,2,3,4 on one gfx1151. `inkling2-ar` sets
  `lane_drift_max_frac` 0.70 (receipt of head `50627b262a`: 68 of 108 k>1
  requests drift, 63 %). Turn-0 requests drift 42 of 72 (58 %), a little above
  the HIPF-1825 receipts and their beta control (36 to 41 of 72). Of the 36
  multi-turn follow-ups, 26 drift. 24 of these 26 reuse a different prefix
  than their k=1 request: at k>1 the engine reuses 64 tokens of the c0, c1 and
  c2 follow-ups, at k=1 it prefills them cold. A cold prefill is not
  token-exact with a reused prefix, but `c1_ne_cn_exempt` exempts only a
  follow-up whose earlier turn reused more. Without the 27 requests whose
  reuse differs from k=1, 44 of 81 drift (54 %). Thus the step above 0.60
  absorbs this reuse difference, not lane drift. Legacy is cold on every
  follow-up, so the k=1 reuse gap is no regression against legacy.
  `inkling2-dflash2` and `inkling2-dspark` keep the default 0.25: both drift
  0 of 108 after #1567 (HIPF-2014). On `inkling2-dspark`, the k=2 cells can
  fail `target` (stateless/2 36.2 vs legacy 37.3 tok/s) and the shared gain
  (stateless/2 0.974, multiturn/2 1.041, below 1.05). HIPF-1295 extends
  Björn's acceptance of DSpark speed regressions (HIPF-1825, 2026-12-28:
  DSpark is experimental) to these k=2 cells.
  When an `engine-batch` arm uses an `engine-noslots` `ref`, `engine-batch` is
  the lane arm. Lane-drift allowances, lane-count, shared-gain and C1-cache
  checks apply only to that arm; the reference keeps the ordinary C1/ref checks.

Per cell (workload, k) the receipt reports the median over runs of output
tok/s (Σ tokens / sample wall), TTFT p50/p99 from `t_send` (a client-side queue
wait counts, so a serialized loop shows it) and TPOT p50/p99. Overlap-rejected
samples are measured too. Gates, on every engine arm (legacy arms are reference
rows; legacy fn-lanes are not row-exact by default):

- every request ends in `done`; `loop` stamps as in the Loop gate
- **C1 == CN:** each request at k>1 has the tokens and ids of the same
  request (round, conversation, turn) at k=1. Legacy rows report their count
  as `reference_c1_ne_cn`: the legacy loop keeps one session record, so at k>1
  a multi-turn follow-up prefills cold, and a cold prefill is not token-exact
  with a reused prefix (Qwen4 AR mq4-xts, halo: 75 of 96 follow-ups at k=2/4
  differ from k=1, every stateless request and first turn is equal, HIPF-472).
  Non-batch engine arms may exempt (`c1_ne_cn_exempt`, with the reason) an
  earlier turn of the same conversation reused a shared prefix at k>1 that
  k=1 ran cold (Loki HIPF-597 N1). `engine-batch` never gets this prefix-reuse
  exemption. Both cells must be valid; a failure in another cell does not
  affect the exemption.
  Without a validated k=1 cell, C1 parity is unexercised for that workload.
- **G-tok:** tokens and ids equal the `ref` arm's request with the same
  `cached_tokens`, at the same k first, else at another k. A request whose
  reuse no `ref` request matched is listed (`ref_reuse_unmatched`) and marks
  the run `pass-partial`.
- **cache:** every multi-turn follow-up reuses at least the `ref` arm's
  `cached_tokens`, and at k>1 at least the same request at k=1
  (`cache_below_c1`; legacy-noslots reuses nothing at k>1, so only C1 sees a
  lost lane record, Loki HIPF-586 S3). A daemon refusal log names the record
  owner, not the consumer. Its tag is `refusals_unmapped` and exempts nothing.
  `cache_hits` counts paired follow-ups from cells that both arms validated.
  It is `null` when there is no such measurement. Zero engine hits on measured
  follow-ups marks the run `pass-partial` (fails it with `require_reuse`).
- **G-spec:** mean tau per k=1 cell at least the `ref` cell's − 2 % (a
  clean multiturn/1 cell spreads ~2 % per bench run, HIPF-619; use `runs` ≥ 3).
  Both cells must be valid and report tau for the same complete request-key population.
  Every required speculative request needs finite numeric tau. AR-only requests
  do not need tau.
  Cells at k>1 are report-only (`tau` in the receipt: both means, n, pass). At k>1,
  tau measures the lane window policy, and engine lanes and legacy fn-lanes
  split tokens between windows and AR rows differently (−9 to −13 % on
  Qwen4 MTP, HIPF-615), while the singleton `ref` is no lane reference at
  all (HIPF-604). The lane tau gate below judges k>1 tau
- **lane tau** (k>1, with `lane_tau`): every request of the cell reports tau,
  and the cell mean over its runs is at least the baseline mean − 15 %. On
  Qwen4 MTP clean runs-3 cell means spread up to 3.4 % sd between receipts
  (multiturn/2; ~4.2 % sd against a 2-receipt baseline, worst clean ratio
  0.945); a lane draft mutant that drops lane tau 38–41 % fails every k>1
  cell (HIPF-604). The gate compares the engine with its own accepted build, not
  with legacy fn-lanes, whose window policy differs (HIPF-615). A cell not in
  the baseline, an engine arm with no baseline, or bench params (`k`, `runs`,
  `workloads`, `args`) that differ from the baseline's mark the run
  `pass-partial`: the cell order and the run count move lane tau (in the
  multiturn cells the first run drafts highest). The gate cannot see a lane
  tau loss below ~15 %, and the k>1 targets do not catch one either (a −41 %
  mutant passed the multiturn/4 target, HIPF-604). A change that moves the
  lane window policy writes a new baseline and records why
- **target** (k>1): output tok/s at least the target's − `tok_tol_pct`
  (default `tol_pct`), TTFT p50 and p99 at most the target's + `tol_pct`. Set
  `tok_tol_pct` to the measured same-binary spread on a route whose lanes add
  no batched compute (Gemma 4 EAGLE: 10 %, HIPF-642).
  Both arms must have validated the cell to publish a target comparison.

An arm whose bench exits non-zero or yields no cells fails the run. A
`noslots` engine arm holds requests client-side, so it cannot overlap them.
On Qwen4 the engine's N-request scheduler serves the `batch` backend
(`serve.vmm_batch`, HIPF-505): the engine arm is `["engine", "batch"]`.

## Batch-path cache scenario (`--batch`)

Plain `generate` requests run the singleton route, which keeps one session
record, so the A/B scenarios cannot show what the N-request scheduler's lane
records keep. `--batch` loads one more daemon per arm with `load` +
`batch_load` and sends greedy chat turns as `hipfire bench --backend batch`
does (`serve_continuous_batch`, neutral penalties, thinking off). Two twin
pairs of conversations (identical messages): P (abort in the prompt) and D
(abort in decode, in a lane at turn 1 and on the resident state at turn 2; at
its terminal at turn 3; in the prompt on the resident state at turn 4).

| step | requests, sent together | abort |
|---|---|---|
| 1 | turn 0 of P, P~, D, D~ | – |
| 2 | turn 1 of P (a ~3k-token user turn), P~, D (counting to 100, 4× budget), D~ | P on its `gen_start` (admitted, so it lands in the prompt); D after 8 token events |
| 3 | turn 1 of P and D again (`P1r`, `D1r`) | – |
| 4 | turn 2 of D alone (counting again, 4× budget: it decodes on the resident state); P's turn 2 is sent right behind D2's abort, so it takes the resident state next | D after 8 token events |
| 5 | turn 2 of D again (`D2r`) and of D~ (`D~2`, the control) | – |
| 6 | turn 3 of D alone: it finishes on the resident state and the client aborts on `commit_ready`; P's turn 3 is sent right behind the abort | D on `commit_ready` |
| 7 | turn 3 of D again (`D3r`) and of D~ (`D~3`) | – |
| 7a | turn 4 of D alone (a ~3k-token user turn: it runs its prompt on the resident state); P's turn 4 is sent right behind D4's abort | D on its `gen_start` |
| 7b | turn 4 of D~ alone (`D~4`), then of D again alone (`D4r`). The twins' turn-3 records hold equal tokens and `continued_record` takes the last of equal records, so D~4 continues the lane D4's cancel rewound and D4r D3r's record; both must reuse turn 3 | – |
| 7c | turn 0 of a new conversation C (a ~3k-token user turn, cold: no record) alone; P's turn 5 is sent right behind C0's abort. C0 keeps nothing, so its cancel rolls the resident state back | C on its `gen_start` |
| 7d | turn 0 of a cold conversation C1 (4× budget) alone, then P~'s turn 2 alone. On Qwen4 AR or native MTP with four record lanes, the cancel must not free the oldest record (P~1) | C1 after 8 token or reasoning events |
| 8 | turn 0 of D alone (`S0c`), then turn 0 of P alone (`S1c`): the controls | – |
| 9 | turn 0 of D (`S0`); turn 0 of P (`S1`) is sent after S0's 8th token event, so S0 moves into a lane mid-decode | – |

Gates, on the engine arm (the legacy arm is a reference row: legacy fn-lanes
keep no records):

- every request ends in `done`; P1 and D1 `aborted`; `loop` is `engine` with
  `expect_engine`
- the twins' turn 0 are token-exact
- **reuse** (`batch_reuse` `"turn"`, the default): P~1, D~1 (concurrent
  follow-ups) and the retries P1r, D1r (after the aborts) reuse at least their
  conversation's committed turn 0; P2, D~2 and D2r (after the resident abort
  and P2's turn) at least their committed turn 1; P3, D~3 and D3r their
  committed turn 2; P4, D~4 and D4r (after D4's prompt abort) their committed
  turn 3; P5 (after C0's rollback) its committed turn 4; P~2 (after C1's cancel) its
  committed turn 1 (HIPF-610: before, D4r
  reused 0 and P4 0; P5 tests that the rollback keeps the assistant-turn cache,
  because P's replies re-tokenize differently once the cache is cleared):
  `cached_tokens` >= its prompt plus every committed id (a follow-up that
  reuses the whole turn reports exactly that). The receipt lists
  `reuse[turn] = [cached, committed previous turn]`. D2r and D~2 have identical
  prompts, so either may continue either record: both reuse only when D's
  record survived D2's abort and P2's turn.
- **reuse** (`batch_reuse` `"prompt"`, Gemma 4): the chat template drops the
  thinking-off primer of earlier model turns, so a reply never sits at its
  decoded positions in the next prompt and no follow-up can reuse its committed
  turn. Gemma 4 reuses the previous prompt rounded down to the 256-row
  chunk, or a stride snapshot of it (the
  snapshot pool may have dropped the deepest ones: P2 2048 of a 3017-token
  previous prompt, on both loops). The harness has no prompt token ids to
  compute that floor, so every follow-up must reuse more than 0 tokens and at
  least the legacy arm's reuse of the same request (`reuse[turn] = [cached,
  committed previous turn, legacy cached]`). HIPF-598 head `a3a1f4354` passes
  it; its base `3f0594c3c` fails P~1, D~1, D1r, D~2, D2r and D3r (0 reused).
  P~2 tests snapshot reuse in this mode, not lane record survival.
  For this mode, the batch fixture adds a system message to P and P~ so
  their first prompts can supply a grid snapshot to the long follow-up.
  If the route does not set `chat_system`, D and D~ keep their short prompts.
- every retry (P1r, D1r, D2r, D3r, D4r) reuses at least its control (P~1, D~1,
  D~2, D~3, D~4): the abort lost nothing a twin without an abort kept. With the
  control's reuse it has the control's tokens and ids (identical prompts);
  with more reuse the pair is only noted. With `batch_reuse` `"prompt"`, a
  control that reused more than its own committed turn restored its twin's
  prompt snapshots (the twin ran first); the pair is only noted
- with `expect_engine`, the engine logged the D2, D3, D4, C0 and C1 aborts on the resident
  state (`[engine] request <tag> cancelled on the resident state`, receipt
  `resident_cancels`). A changed timing that cancels D2, D3, D4, C0 or C1 in a lane can
  pass every reuse gate, but it does not test the resident cancel, so it fails
  here (HIPF-616)
- with `expect_engine`, S0 equals S0c and S1 equals S1c (tokens and ids) when
  each pair reuses the same prefix (otherwise only noted). For routes other than
  native Qwen4 MTP, the step is unexercised if S0 reports `max_active_lanes` below 2
  (HIPF-642).

For native Qwen4 MTP, the `batch.occupancy` receipt checks S0/S1 on both loops
(HIPF-736). A `committed` event from either request between two commits from the
other proves overlap. Each terminal must then report `max_active_lanes` of at least 2.
If the wire does not show overlap, the pair is unexercised, not an occupancy failure.
The isolated controls S0c and S1c must each report 1 on the engine loop.
On the legacy singleton path, they must omit `continuous_batch`.
This check is separate from `conc.require_overlap`. Neither occupancy nor `executed`
measures the number of rows in one forward pass.

The notes list the owners of records that the engine did not continue
(`refused`, tag N = the N-th `gen_start` on the daemon's stdout).
A refusal log does not identify the consumer or exempt a failure.

Unexercised (`pass-partial`): an abort that did not land, P1, D4 or C0 after
decode events, D1, D2 or C1 past half its budget, C1 before eight token or
reasoning events, or a normally completed request that did not run batched
(`continuous_batch.executed`). In `"turn"` mode with `expect_engine`, C1's
eviction check needs a Qwen4 AR or native MTP load that reports exactly four
record lanes. If C1 stops before event eight, the harness sends no abort and
does not require a resident cancel log. An aborted C1 still needs that log.
The P~2 reuse floor applies in every case.
An uncancelled request with an abnormal finish reason fails the batch gate,
including on the reference arm.

### Warm native Qwen4 MTP prefill abort

`--batch` selects this strict subcase from the existing engine batch load ack:
`arch: "qwen4"`, `engine.verify: {engine: true, drafter: "mtp", route:
"qwen4_spec"}` and `engine.lanes.windows` / `engine.lanes.records` true. An
active Qwen4 MTP ack also selects it when mode was `auto`. If a Qwen4 route
explicitly requests `load.mtp_mode: "on"` without an explicit different
`draft`/`drafter`, the subcase still runs and fails closed if the expected
MTP/window ack is missing. Explicit MTP on another architecture and explicit
other drafters are unchanged. The canonical `qwen4-mq4xts-mtp.json` route
remains explicitly `mtp_mode: "on"`.

The check uses two independent fresh engine daemons, so the control has no
shared cache or exact-prompt twin:

1. **Abort arm:** commit A0; send A1 with the existing `LONG` user turn; abort
   on A1's first correlated `prefill_progress` where `0 < done < total`; wait
   for its terminal event; finish a distinct B turn; retry the same A1.
2. **Control arm:** on a separate load, run A0, the same B turn, and A1 without
   cancellation.

Both isolated loads set `HIPFIRE_PREFILL_CHUNK_ROWS=512`, making the existing
LONG (2936 suffix rows on the route fixture) reports intermediate progress
without changing the prompt.

The two isolated load acks must identify the same native-MTP route, and A0's
token IDs must match across loads. In both arms, B0 must finish with a normal
success reason (`stop`, `length` or `tool_calls`) and have nonempty committed
token IDs. A1 abort must finish with `loop: "engine"`,
`finish_reason: "aborted"`, `done.completion_tokens: 0`, no token/reasoning
events and no committed IDs. It must carry the engine stderr phase witness
`[engine] speculative prefill abort: {"id":"A1","attempt_id":1}`. The witness's
JSON carries the exact `(id, attempt_id)` pair, so the check does not infer
request identity from `gen_start` order. Its progress `total` must equal the
no-cancel A1's `prefill_tokens`, proving it started with the same warm suffix.
Both retry and control must reuse the full committed A0 turn, and their
nonempty token-ID sequences must match exactly. A missing or mis-correlated
phase witness and lost A0 reuse fail independently.
All uncancelled requests must finish normally. B0 must commit the same token IDs
on the abort and control arms.

The receipt stores `batch.native_mtp_prefill` (`ok`, `fails`, `reuse`,
`checks`, `test`, `control`); it is `null` outside native Qwen4 MTP selection,
but present and failing if an explicitly enabled Qwen4 route lacks the expected
MTP/window ack. Each run includes its load ack, daemon status, request results
and parsed `prefill_abort_witnesses` as JSON objects containing `id` and
`attempt_id`; A1 abort also records `abort_sent` and the triggering `prefill_progress`.
`--self-test` includes cancelled B0 and missing B0 IDs on both isolated arms,
missing/mis-correlated phase witnesses, reuse-loss, late-cancel, wrong-attempt
and token-ID mismatch cases.

Run the canonical route with:

```sh
flock ~/.halo-gpu.lock python3 scripts/engine_loop_ab.py \
    --daemon target/release/daemon \
    --route benchmarks/engine-loop-ab/qwen4-mq4xts-mtp.json \
    --out ~/mesh-validation/HIPF-719/mtp-prefill --batch-only
```

## Fallback regressions

The generic `loop_checks` gate exempts an abort only when `completion_tokens`
is the integer `0`; that count does not prove the request was unadmitted, and
the generic gate does not verify fallback order or reasons. This focused live
check requires the verify-only Qwen4 MTP load ack and the ordered `spec_to_ar`,
`engine_to_legacy` steps with nonempty reasons. It requires no `token`,
`reasoning`, or `committed` events before the terminal. It saves the daemon
wire as `<out>/<route>.jsonl` and stderr beside it.

Run under the GPU lock:

```sh
flock ~/.halo-gpu.lock python3 scripts/tests/check-engine-fallback.py \
    --daemon target/release/daemon \
    --route benchmarks/engine-loop-ab/qwen4-mq4xts-mtp.json \
    --out ~/mesh-validation/HIPF-706/zero-fallback
```

Add `--glimmer ~/.hipfire/models/muse-glimmer-30b.mq4` to check both
reload cases in one daemon. Before each reload, a Qwen4 `done` for `(x, 1)`
must carry the two fallback steps. The Glimmer completion must use two
active lanes and have no fallback on either terminal. The cancel sends
generate with `seed: -1` and abort together during peer decode. The invalid
seed would fail validation if the request reached admission. The cancel must
finish at zero tokens with no `commit_ready` or fallback. Its events must
match `(x, 1)`, and `(other, 1)` must emit more tokens afterward. The probe
requires an integer `attempt_id`; booleans and floats do not match.

## Coverage gaps

- Gemma 4 EAGLE has no concurrency arm: `hipfire bench` cannot pass a
  drafter (the drafter itself is a HIPF-522 fixture since HIPF-542).

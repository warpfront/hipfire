# Models

**Owner:** registry-backed model surface (`docs/INDEX.md`).
**Machine sources:** curated `registry/models.json`; generated and bundled
`registry/v1.json` (loaded by `hipfire-registry`).
**Last checked:** 2026-10-16 against `registry/models.json` (92 tags, 83 aliases) on the 0.4.2 beta line.

This page projects **registry availability**: tags, default artifact filenames, declared download size, and declared VRAM floor. It is **not** a product admission table and **not** a guarantee that every GPU/route runs every tag.

| Concept | Meaning |
|---|---|
| Registry tag | Pull/list name resolved through the bundled v1 registry or a refreshed remote/cache registry (+ aliases). |
| Default artifact | Validated registry `file` field — what `hipfire pull <tag>` fetches into `~/.hipfire/models/`; the Flash-Next MQ4 XTS tags name a split base, and the compiled-in grandfathering of the old monolithic file is described below. |
| Runtime support | Whether the daemon/loader/arch crate can load and run the artifact shape (`arch_id`, kernels, Cargo features). Source-of-truth: runtime crates + [`architecture-ids.md`](architecture-ids.md). |
| Admission | Explicit product decision in [`admissions.yml`](admissions.yml). Schema v2 holds exactly one evidence-bound record; no inferred admissions beyond that row. |

`hipfire list -r` prints the live registry plus local availability. Prefer that command when sizes change; this page is a checked narrative, not a second registry.

The binary embeds `registry/v1.json` and may refresh the remote registry into
`~/.hipfire/registry.cache.json` (24-hour TTL). Offline or invalid remote
payloads fall back to cache then the bundle; `HIPFIRE_NO_REGISTRY_FETCH=1`
forces the bundle. The Flash-Next grandfathered monolithic pin is compiled into
the client, so it applies whichever registry source is in use.

---

## Pull and run

```bash
hipfire pull qwen3.5:9b
hipfire run qwen3.5:9b "hello"
hipfire list -r
```

Default serve pre-warm tag is `qwen3.5:9b` (`CONFIG.md` → `default_model`). Per-tag sampling defaults come from registry `recommended_settings` only (applied by the native CLI request resolver). Cards may set intentional `reasoning_effort` (semantic prompt strength only — never a budget). Effort-native families (Qwen3.8, Ornith 1.5, DeepSeek V4, Muse Glimmer) omit `thinking_budget`; absence means no implicit cap. Qwen3.8 and Ornith 1.5 accept hipfire's explicit integer Qwen continuation cap. DeepSeek V4 and Muse Glimmer cap fields are dropped+warned rather than translated into hand-written tokenizer closure. Registry `sampling` blocks are legacy metadata and are not promoted by the native request resolver. Full contract: [`CONFIG.md`](CONFIG.md); HTTP examples: [`SERVE.md`](SERVE.md).

---

## Registry tags (from `registry/models.json`)

Fields: **Tag**, **File** (`file`), **Size GB** (`size_gb`), **Min VRAM GB** (`min_vram_gb`), **Default KV** (registry `default_kv_mode` when set; else empty), **Notes** (`desc`, condensed). `default_kv_mode = "q8"` is the universal fallback and is **not** lowered into config: the global `kv_cache=auto` resolves per [`CONFIG.md`](CONFIG.md#mode-k-and-v) (Qwen: native `fp8` on eligible exact gfx1201, otherwise q8). A non-q8 registry value (DeepSeek V4 `f32`, Maple-Preview `bf16`) is lowered to `kv_cache`. KV names `asymN` / `turboN` / `legacy-asymN` were **removed in 0.5.0** and are rejected; use `fwhtN` or `q8`.

**Tags that need a specific GPU:** a few files load only on exact GPU architectures (for example `gfx1201`), some with every expert in one card's VRAM (no host-RAM expert spill, so `min_vram_gb` is a hard floor). The requirement is compiled into the client (`GPU_REQUIREMENT_PINS` in `hipfire-registry`, keyed by tag, `sha256` and size), not published in `registry/v1.json`, so older clients keep parsing the registry. `hipfire pull` (and the auto-pull of `hipfire run`) checks the pin against the GPUs the run can use (`hardware.devices` / `HIPFIRE_DEVICES` applied) before any download or prompt: one card must have the architecture and the VRAM together, otherwise it refuses in plain words unless `--force` is given. A host with no detectable GPU gets a warning and the download proceeds. `hipfire registry show <tag>` prints a `requires:` line, `hipfire list` marks the tag (for example `[gfx1201 only]`), and `hipfire fit <tag>` reports it without fetching the header.

Optional split-base PLE map (`ple`, an object keyed by format token: lowercase letters and digits such as `q4` = 4-bit Lloyd-Max rows and `q8` = the exact Q8F16 rows; each value is `{file, sha256, size_bytes}`) names the PLE row sidecars of a split entry; `registry_gen.py` pins every one from the live Hugging Face tree (an LFS sha256 is required). The entry's `file` must be a split base (`<name>-base.<ext>`). A sidecar's `file` is either the per-base `<file>.ple-<key>` or, for the Flash-Next split family (`qwen3.8-flash-next-base.<ext>`) only, the shared `qwen3.8-flash-next.ple-<key>`, which every entry naming it must pin identically. An unknown key (a future `q2`) parses and validates, so a newer registry stays readable; a client plans only the formats it can load (today `q4` and `q8`) and ignores the rest with a note. `q8` is the exact reference: a verified grandfathered monolithic embeds it, and it is the fallback when a lossy format a client wants is unpublished; an explicit `--ple q8` never falls back. `hipfire pull` and the on-demand load download a shared file once, verify it against the pin, and install `<base file>.ple-<key>` (the name the loader opens) as a hard link to it, never a second copy; an existing file under that name that is not the verified shared file is left untouched and reported. `hipfire rm` removes the shared file with the last base that links it. Entries without a `ple` map are unchanged. (This replaces the earlier fixed `ple_q4` / `ple_q8` fields.)

### Qwen 3.5 dense / hybrid

| Tag | File | Size GB | Min VRAM | Default KV | Notes |
|---|---|---:|---:|---|---|
| `qwen3.5:0.8b` | `qwen3.5-0.8b.mq4` | 0.55 | 2.0 | q8 | MQ4 default small |
| `qwen3.5:0.8b-mq6` | `qwen3.5-0.8b.mq6` | 0.67 | 2.2 | q8 | MQ6 |
| `qwen3.5:2b` | `qwen3.5-2b.mq4` | 1.29 | 2.8 | | MQ4 (MQ4G256 v1, qt=13) |
| `qwen3.5:2b-hf6` | `qwen3.5-2b.hf6` | 1.6 | 3 | | HF6 |
| `qwen3.5:2b-mq3` | `qwen3.5-2b.mq3` | 1.16 | 2.7 | | MQ3 |
| `qwen3.5:2b-mq6` | `qwen3.5-2b.mq6` | 1.63 | 3.1 | | MQ6 |
| `qwen3.5:4b` | `qwen3.5-4b.mq4` | 2.59 | 4.1 | q8 | MQ4 |
| `qwen3.5:4b-mq3` | `qwen3.5-4b.mq3` | 2.25 | 3.8 | q8 | MQ3 |
| `qwen3.5:4b-mq6` | `qwen3.5-4b.mq6` | 3.48 | 5.0 | q8 | MQ6 |
| `qwen3.5:9b` | `qwen3.5-9b.mq4` | 5.31 | 6.8 | q8 | MQ4; common default |
| `qwen3.5:9b-mq3` | `qwen3.5-9b.mq3` | 4.57 | 6.1 | q8 | MQ3 alpha (gfx11/gfx12 noted in desc) |
| `qwen3.5:9b-mq6` | `qwen3.5-9b.mq6` | 7.3 | 8.8 | q8 | MQ6 |
| `qwen3.5:27b` | `qwen3.5-27b.mq4` | 15.0 | 16 | q8 | MQ4 |
| `qwen3.5:27b-mq3` | `qwen3.5-27b.mq3` | 10.7 | 12 | | MQ3 alpha |
| `qwen3.5:27b-mq6` | `qwen3.5-27b.mq6` | 21.4 | 24 | | MQ6 |

### Qwen 3.5 / 3.6 MoE (A3B)

Sizes below are **registry declarations**, not a substitute for runtime MoE layout checks.

| Tag | File | Size GB | Min VRAM | Default KV | Notes |
|---|---|---:|---:|---|---|
| `qwen3.5:35b-a3b` | `qwen3.5-35b-a3b.mq4` | 19.7 | 22 | q8 | 35B / 3B-active |
| `qwen3.6:35b-a3b` | `qwen3.6-35b-a3b.mq4p` | 19.8 | 22 | q8 | Default graded mq4p SKU |
| `qwen3.6:35b-a3b-mq2` | `qwen3.6-35b-a3b.mq2` | 11.6 | 14 | | Floor SKU |
| `qwen3.6:35b-a3b-mq3p` | `qwen3.6-35b-a3b.mq3p` | 17.2 | 20 | | MQ3+P graded |
| `qwen3.6:35b-a3b-mq4p` | (alias of `qwen3.6:35b-a3b`) | | | | Same `qwen3.6-35b-a3b.mq4p` file; kept as an alias so the old tag still resolves |
| `qwen3.6:35b-a3b-mfp4` | `qwen3.6-35b-a3b.mfp4` | 20.2 | 22 | | MFP4-E8 |
| `qwen3.6:35b-a3b-mq4r` | `qwen3.6-35b-a3b.mq4r` | 18.7 | 22 | | Uniform MQ4G256V1/qt13 Redline speed SKU; zero qt44/graded experts. Dated tok/s in registry text is not a live baseline. |
| `qwen3.6:35b-a3b-mq4rs` | `qwen3.6-35b-a3b-d53.mq4rs` | 18.7 | 22 | q8 | Symmetric-expert MQ4 (qt44 gate/up + qt53 down, MQ4G256V2/MQ4G128V2). Loads on gfx1100, gfx1151 and gfx1201, where it takes the int4-activation expert prefill (gfx1150 has the NT1 objects admitted but is pending qualification, never the default) (vs the qt53 F32 fallback: 3.25x at pp512 and 2.03x at pp16384 on gfx1100, 3.37x and 2.80x on gfx1151, about 5x on gfx1201); other GPUs refuse it unless `HIPFIRE_MOE_SYM_IU4=0` accepts the fallback. No MTP sidecar registered. |
| `qwen3.6:35b-a3b-mq5` | `qwen3.6-35b-a3b.mq5` | 23.7 | 26 | | Quality SKU |
| `qwen3.6:35b-a3b-mq6` | `qwen3.6-35b-a3b.mq6` | 27.7 | 30 | | Max quality |

The `qwen3.6:35b-a3b*` entries and both `ornith-1.5:35b-a3b*` entries carry an `mtp.file` sidecar name (`qwen3.6-35b-a3b.mtp`, `ornith-1.5-35b-a3b.mtp`). MTP enablement is config/runtime gated (`mtp_mode`, env); registry presence alone is not admission.

### Qwen 3.6 dense

| Tag | File | Size GB | Min VRAM | Default KV | Notes |
|---|---|---:|---:|---|---|
| `qwen3.6:27b` | `qwen3.6-27b.mq4` | 15.0 | 16 | q8 | **Retired** in 0.5.0; replacement `qwen3.8:27b`; a verified local copy still loads (see the retirement rules under Flash-Next) |
| `qwen3.6:27b-mq3` | `qwen3.6-27b.mq3` | 10.7 | 12 | | MQ3 alpha |

### Qwen 3.8 dense

| Tag | File | Size GB | Min VRAM | Default KV | Notes |
|---|---|---:|---:|---|---|
| `qwen3.8:27b-mq3-xt` | `qwen3.8-27b.mq3-xt` | 11.78 | 13 | q8 | MQ3V2 XT |
| `qwen3.8:27b-mq3-xts` | `qwen3.8-27b.mq3-xts` | 11.78 | 13 | q8 | MQ3V2 XT, symmetric (qt49 `mq3v2.symmetric`); W3A4 prefill on gfx1201/gfx1100, F16 on gfx1151; paired KLD about -0.07 vs `qwen3.8:27b-mq3-xt` |
| `qwen3.8:27b-mq3` | `qwen3.8-27b.mq3` | 12.62 | 14 | q8 | MQ3V2 base |
| `qwen3.8:27b-mq3-pro` | `qwen3.8-27b.mq3-pro` | 13.18 | 15 | q8 | MQ3V2 Pro |
| `qwen3.8:27b-mq4-xt` | `qwen3.8-27b.mq4-xt` | 14.99 | 16 | q8 | MQ4V2 XT (speed; supersedes legacy `.mq4r`) |
| `qwen3.8:27b-mq4-xts` | `qwen3.8-27b.mq4-xts` | 14.99 | 16 | q8 | MQ4V2 XT, symmetric (H2); **default 27B** (`qwen3.8`, `qwen3.8:latest`, `qwen3.8:27b`; since 0.5.0, paired KLD +0.0008 vs the asymmetric file on the gfx1201 A4 route, decode 4.8% faster, pp8192 prefill 1.39-1.54x faster, 0.67 GB smaller); int4-activation prefill on gfx1201/gfx1100/gfx1151; canonical dense fixture (`pin:model/qwen3.8-27b.mq4-xts`, [`fixtures.md`](fixtures.md)) |
| `qwen3.8:27b-mq4` | `qwen3.8-27b.mq4` | 15.66 | 17 | q8 | MQ4V2 base, asymmetric (the default before 0.5.0; explicit tag only); effort-native (`low`/`medium`/`xhigh`, default `xhigh`); uncapped think span unless explicit integer cap |
| `qwen3.8:27b-mq4-pro` | `qwen3.8-27b.mq4-pro` | 16.46 | 18 | q8 | MQ4V2 Pro |
| `qwen3.8:27b-mq5-xt` | `qwen3.8-27b.mq5-xt` | 18.18 | 20 | q8 | MQ5V2 XT |
| `qwen3.8:27b-mq5` | `qwen3.8-27b.mq5` | 18.71 | 20 | q8 | MQ5V2 base |
| `qwen3.8:27b-mq5-pro` | `qwen3.8-27b.mq5-pro` | 19.32 | 21 | q8 | MQ5V2 Pro |
| `qwen3.8:27b-mq6-xt` | `qwen3.8-27b.mq6-xt` | 21.39 | 23 | q8 | MQ6V2 XT |
| `qwen3.8:27b-mq6` | `qwen3.8-27b.mq6` | 21.75 | 23 | q8 | MQ6V2 base |
| `qwen3.8:27b-mq6-pro` | `qwen3.8-27b.mq6-pro` | 22.17 | 24 | q8 | MQ6V2 Pro |

MQ2V2 is not registered. Explicit `qwen3.8:27b-mq4` aliases to `qwen3.8:27b`. Legacy `qwen3.8:27b-fast` / `qwen3.8:fast` alias to `qwen3.8:27b-mq4-xt`. Reasoning contract: [`CONFIG.md`](CONFIG.md) (effort is semantic only; named `thinking_budget` dropped on this family).

### Qwen 3.8 Flash-Next (MQ4 XTS)

| Tag | File (wire registry) | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `qwen3.8:flash-next` (aliases `qwen3.8:flash`, `qwen3.8:flash-next-mq4`, `qwen3.8:flash-next-gptq3`, `qwen3.8:flash-next-mq4-xts`) | `qwen3.8-flash-next-base.mq4-xts` | 70.9 | 72 | MQ4 XTS split base; PLE rows from the shared sidecar pair (below) |
| `qwen3.8:flash-next-mq3-xts` | `qwen3.8-flash-next-base.mq3-xts` | 59.1 | 64 | MQ3 XTS split base: W3 GPTQ on 16,839 of 24,576 routed experts, PLE rows from the shared sidecar (below) |
| `qwen3.8:flash-next-mq2-xts` | `qwen3.8-flash-next-base.mq2-xts` | 46.9 | 48 | MQ2 XTS split base: 6,306 hot MQ4 XTS experts, E8P 2-bit on the other 18,270, PLE rows from the shared sidecar (below) |
| `qwen3.8:flash-next-mq2-xts-4500` | `qwen3.8-flash-next-base.mq2-xts-4500` | 44.5 | 48 | MQ2 XTS split base: 4,500 hot MQ4 XTS experts, E8P 2-bit on the other 20,076, PLE rows from the shared sidecar (below) |

The short user-facing name is `qwen3.8:flash`, an alias for `qwen3.8:flash-next`.
For example: `hipfire pull qwen3.8:flash` and
`hipfire run qwen3.8:flash "hello" --stats`.

All four MQ4 tags and the `qwen3.8:flash` alias name the split base
`qwen3.8-flash-next-base.mq4-xts` in `hipfire-models/qwen3.8-flash-next`
(70,888,270,360 B, SHA-256
`eafaff94fb9c6bb51282942e0ea6441cbdc266b634bb003b5913cfe2ccb90f45`). It has no
PLE rows of its own; they come from the shared sidecar pair described below.
It is the `hipfire ple split` of the previous monolithic file: 1,197 tensors
are byte-identical to it, and only the 128 PLE n-gram shards were removed (a
`hipfire_ple_rows` marker was added). The base plus the shared q8 rows is
therefore the same model as the monolithic file; with the q4 rows the rows are
not exact. The previous monolith is `qwen3.8-flash-next.mq4-xts` (also
published as `qwen3.8-flash-next-gptq3.mq4`; 125,288,544,792 B, SHA-256
`8b15b6fede7d7c5bfed0db4720a8295bedda51bc93e545fa242bd50d0f200972`).

Existing monolithic installs are grandfathered, with no automatic local split.
The client carries a compiled-in pin of that file, under both spellings
(`qwen3.8-flash-next.mq4-xts` and `qwen3.8-flash-next-gptq3.mq4`). Under every
Flash-Next MQ4 tag, a verified local copy (SHA-256, as for any pinned file) is
served when the split base is absent. For such an install `hipfire pull <tag>`
downloads no base: a planned q8 is skipped, because the monolith embeds the q8
rows, and a planned q4 (gfx1151 `auto`, or `--ple q4`) fetches the shared q4 and
links it as `<monolithic file>.ple-q4`, which binds the monolith natively. Its
overlay and hot set come from the monolith-bound pins below, installed beside
it. `hipfire pull <tag> --force` pulls the split base instead, and
`hipfire ple split <tag>` remains the manual converter.

The four tag names are unchanged, and the registry no longer references the
monolithic files. v0.4.2.1 clients reject a registry that names the shared
sidecar pair and fall back to their cached or bundled registry, which still
points at the monolithic files. No Hugging Face files are deleted or altered
by the tag retirement below.
The historical RTN-asymmetric `qwen3.8-flash-next.mq4`
(`qwen3.8:flash-next-rtn-asym`) is a different artifact and is never migrated.
Fixture identity and recipe history: [`fixtures.md`](fixtures.md#pinned-flash-next-bench-fixture) (values: `pin:model/qwen3.8-flash-next-base.mq4-xts` in [`fixtures/pins.toml`](../fixtures/pins.toml)).

**Known limit: host RAM on a 16 GB card.** Measured sizing finding: an RX 9070 XT (16 GB) host with 64 GB RAM (TTM cap 31 GiB) cannot load Qwen3.8 Flash-Next, whose 38–61 GB of host-mapped routed experts exceed that cap. Flash-Next on a 16 GB card needs at least 128 GB of host RAM. (Details and the `HIPFIRE_EMU=rx9070xt` capacity profile: [`EMU.md`](EMU.md#measured-sizing-finding-flash-next-on-a-16-gb-card).)

Other Flash-Next identities, retained for provenance and not the default:

| Tag | File | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `qwen3.8:flash-next-rtn-asym` | `qwen3.8-flash-next.mq4` | 125.3 | 128 | **Retired**; previous RTN-asymmetric rung; existing verified local file still supported |
| `qwen3.8:flash-next-mq6q8-pleq8` | `qwen3.8-flash-next.mq6q8-pleq8` | 125.5 | 128 | **Retired**; earlier rung; existing verified local file still supported |

Only the tags marked **Retired** are retired (these two and, since 0.5.0, the
dense `qwen3.6:27b`, its draft `qwen3.6:27b-draft` and Raufaser's
`inkling2:mini-mq4`). New clients refuse
`hipfire pull <retired-tag>` and name the replacement (`qwen3.8:flash-next`;
`qwen3.8:27b` / `qwen3.8:27b-draft-mq4` for the 3.6 27B pair;
`inkling2:mini-mq4-xts` for the Inkling RTN);
this also applies when the old file is already installed or `--force` is used.
`run` and `serve` accept the old tag, bare filename or installed model path
after SHA-256 and size verification, without redownloading it. An explicit
path to a copy elsewhere remains a plain-file load, not a name-based retired
identity. A missing retired file produces a clear error, never an automatic
download. Local `hipfire list` marks installed models `[retired]` (JSON:
`"retired": true`); the new client's bundled and loaded available views
exclude them.

A compiled `RETIRED_MODELS` table preserves the repository, filename, SHA-256
and size independently of the available catalog. No retired artifact had
sidecar, overlay or hotset pins; none are invented. Local
verification reuses the existing `VerifiedCache` in
`<HIPFIRE_HOME>/cache/verified-artifacts.json`; unchanged verified files avoid
another full hash. Retirement does not invent overlay or hotset identities
where none existed, migrate the old bytes, or delete or alter any Hugging Face
object.

All retired entries are removed from the raw remote registry as well as the
new client's bundled/loaded available view; no retirement wire fields are
added. Source inspection shows that 0.4.2 rejects the new generic `ple` schema
and falls back to its cache or bundle, not that it accepts the current wire
registry. This is code-derived behavior, not an exercised old-binary test.
The monolithic Hugging Face files **must stay published while 0.4.2 clients
exist**, because their bundled entries still point to them. The split-base
MQ4 aliases and the MQ2/MQ3 tiers above are unchanged. The obsolete local-only
`qwen3.8:flash-next-mq4-xts-zab` entry is removed outright with no retired pin;
the overlay pins and the `gfx1151-zab-v1` default stay as they are.

**Split bases and the shared PLE pair.** The Flash-Next MQ4 XTS base
(`qwen3.8-flash-next-base.mq4-xts`, 70.9 GB, the four MQ4 tags above) and the
MQ3 XTS base (`qwen3.8-flash-next-base.mq3-xts`, 59.1 GB,
`qwen3.8:flash-next-mq3-xts`) are split bases with no PLE rows of their own;
the MQ2 XTS bases follow below. The MQ3 base has 16,839 of the 24,576 trunk
routed experts as 3-bit GPTQ (W3), its 108 linear-attention input projections
use 4-bit QT44 encoding instead of 6-bit MQ6, and its other 7,737 experts and
every other tensor are the MQ4 XTS bytes. Sidecars use
the existing `hipfire pull <tag> --ple q4|q8|auto` pick: a plain pull follows
`memory.ple_format` (`auto` = q4 on gfx1151, q8 elsewhere; on a host with
several GPU archs, such as a gfx1100 next to a gfx1151, `--ple auto` fetches
the union of what each card defaults to, here q4 and q8), `--ple q4` pulls
the q4 rows explicitly, and `--ple q8` opts in to the exact Q8 rows, which
`memory.ple_format = q8` then requires. All split bases share one published
pair of row files in `hipfire-models/qwen3.8-flash-next`, `qwen3.8-flash-next.ple-q4`
(29,120,146,432 B, 29.12 GB, 4-bit Lloyd-Max rows in rank order) and
`qwen3.8-flash-next.ple-q8` (54,400,269,312 B, 54.4 GB, exact Q8F16 rows), bound
by the base marker's row geometry and the q8 source-rows SHA-256 (`18e2fef1…`,
not derived). The shared q8 rows are byte-identical to the monolithic MQ4 XTS
file's embedded rows, which binds natively and needs no sidecar.

| Tier | Base | Download with q4 (gfx1151 default) | Download with q8 |
|---|---:|---:|---:|
| MQ4 XTS | 70.9 GB | 100.0 GB (100,008,416,792 B) | 125.3 GB (125,288,539,672 B) |
| MQ3 XTS | 59.1 GB | about 88.23 GB | about 113.51 GB |
| MQ2 XTS | 46.9 GB | about 76.0 GB | about 101.3 GB |
| MQ2 XTS 4500 | 44.5 GB | about 73.7 GB | about 98.9 GB |

The old monolithic MQ4 XTS file was 125.3 GB with the q8 rows embedded. The q4
rows save about 25.28 GB of disk and download, not VRAM (the PLE rows are
external). They are not exact: a fresh pull on gfx1151 previously ran the
embedded Q8 rows and now runs q4 rows (WT2 KLD 0.104865 with q4 rows against
0.103252 with q8 rows, a v0.4.2 measurement); `hipfire pull qwen3.8:flash-next
--ple q8` keeps exact rows. Loader gates on hipfire a6f241ce2's split-base
loader (MQ3 tier): greedy AR token ids equal the `qwen4_kld` reference on 8
prompts, MTP output equals AR, and the q4 and q8 sidecars both load.
Row-table semantics: [`CONFIG.md`](CONFIG.md#qwen4-ple-row-tables).

**MQ3 XTS on Strix Halo (gfx1151), native.** All 59.1 GB stay resident; W3
experts run the slab route (K1 decode GEMV with F32 activations, K2 IU4
prefill with A4 activations). Measured on hipfire ff859c360 with the q4 rows
(row order) against the published BF16 teacher refs (WT2
`bf16src-wt2-c512x32`, code24 `fn-bf16-code24-24x512.v3`). The matched
reference is the MQ4 XTS monolith with its `.trunk-overlay`, which gives it
the same QT44 linear-attention trunk as the MQ3 base, so the difference is
the W3 experts alone. Prefill (all-row) KLD, MQ4 → W3: WT2 0.1073 → 0.1369
(+0.030, 95% chunk bootstrap [+0.021, +0.038]); code24 0.1075 → 0.1393 (+0.032
[+0.021, +0.043]). Decode (`--decode`, 8 chunks), MQ4 → W3: WT2 0.0750 →
0.1150; code24 0.0754 → 0.1358. The overlay alone moves the plain monolith's
code24 prefill KLD by +0.0072 (95% t [+0.0001, +0.0143]). Tool calls (12
cases) and reasoning answers (18 problems, up to 6.3K reasoning tokens) passed
with every one of seeds 1–3 on both models; reasoning length shows no
detectable difference on the long set (10 problems × 3 seeds; mean W3 844 vs
MQ4 931 tokens, W3/MQ4 ratio 0.91, 95% CI 0.75–1.17). Decode throughput:
greedy W3 34.3 vs MQ4 33.8 tok/s, but sampled (T=1, top-k 20, top-p 0.95) W3
30.0 vs MQ4 32.1 tok/s. The K1 slab GEMV matches its CPU twin byte for byte on
real layers 0, 31 and 47 and over every wide R=1–8 slab cell, with C1 on and off.

**MQ2 XTS tier (split bases).** `qwen3.8:flash-next-mq2-xts`
(`qwen3.8-flash-next-base.mq2-xts`, 46.9 GB) keeps 6,306 hot routed experts as
MQ4 XTS bytes; the other 18,270 trunk routed experts are E8P 2-bit (an
E8-lattice codebook with one FP16 scale per 128 weights), solved on a
chat-mix calibration set. `qwen3.8:flash-next-mq2-xts-4500`
(`qwen3.8-flash-next-base.mq2-xts-4500`, 44.5 GB) keeps 4,500 hot experts and
runs E8P on the other 20,076. In both, the 108 linear-attention input
projections use 4-bit QT44 encoding instead of 6-bit MQ6. Both carry no PLE
rows and use the same shared
`qwen3.8-flash-next.ple-q4` / `.ple-q8` pair and the same `--ple q4|q8|auto`
behaviour as the MQ3 XTS tier above. The download is about 76.0 GB with the q4
rows and 101.3 GB with the q8 rows for `-mq2-xts`, and about 73.7 GB and
98.9 GB for `-mq2-xts-4500`. Supported on the 7900 XTX (gfx1100) and R9700
(gfx1201) only; Strix Halo (gfx1151) refuses these tags cleanly in 0.4.3.

**MQ3 XTS tier on the 7900 XTX (gfx1100), opt-in, DRAFT pending card gates.** The MQ3 XTS tag
(`qwen3.8:flash-next-mq3-xts`) also loads on gfx1100 (previously refused: no W3 kernels). It is a
lossy tier (W3 cold experts, MQ4 hot experts): its quality contract is the measured paired KLD
against `mq4` on the engine ruler (`qwen4_kld`, WT2 and code24), recorded next to the throughput
when the card runs land. Resident layers run the gfx1100 W3 K1 (decode) and K2 (prefill) kernels;
layers mapped from host RAM run through the D2 CPU planar W3 decoders (or K1 over the link when D2
is off). Nothing changes for any other tag; the tier exists only for users who pull it.

**Grandfathered monolithics.**
The client carries a compiled-in pin for the Flash-Next MQ4 XTS split base
(`qwen3.8-flash-next-base.mq4-xts`, sha256 `eafaff94…`, 70,888,270,360 B), a
byte-exact `hipfire ple split` of the monolithic MQ4 XTS file (sha256
`8b15b6fe…`, 125,288,544,792 B): when a registry entry carries that split
identity, a verified local monolithic (canonical or `-gptq3.mq4` name) keeps
serving its tags, `hipfire pull` downloads no base for it, and the exact q8 rows
it embeds satisfy `q8`. The four published MQ4 tags carry that split identity,
so a stock install with the monolithic keeps serving it. A
resolved monolithic is hashed once: the result is cached by path, device,
inode, size and mtime in `<HIPFIRE_HOME>/cache/verified-artifacts.json`, so
later loads skip the 125 GB read until the file changes.

### Qwen 4 35B-A3B (arch 16)

| Tag | File (wire registry) | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `qwen4:35b-a3b-mq4-xts` (aliases `qwen4`, `qwen4:35b-a3b`) | `qwen4-35b-a3b.mq4-xts` | 42.37 | 32 | Default. Symmetric Hessian-GPTQ routed experts (gate/up MQ4G256V2, down MQ4G128V2), MQ6G256V2 trunk; paired DFlash2 draft `qwen4-35b-a3b-dflash2.mq4v2.hfq` |
| `qwen4:35b-a3b-mq4-xts-rtn-sym` | `qwen4-35b-a3b.mq4-xts-rtn-sym` | 42.74 | 32 | First published file: symmetric RTN routed experts (no calibration), Q8F16 trunk, `lm_head` MQ6G256V2 |

Both files are monolithic: the 128 PLE n-gram shards (Q8 rows, 21.76 GB) and the
native MTP head (31 `mtp.*` tensors from upstream `Qwen/Qwen4-35B-A3B` revision
`c93e56b8`) are inside the file, so there is no PLE or MTP sidecar. Neither
carries the vision tower. They load through the same arch-16 loader as
Flash-Next.

- **Speculation.** The in-file MTP head arms under the default
  `speculation.mtp = auto` on gfx1201, gfx1151 and gfx1100 (the GPUs its measured
  AR floor covers); other GPUs run plain AR unless `--spec mtp`. The default tag
  declares the DFlash2 draft (396,882,944 B, also the tag `qwen4:35b-a3b-draft`),
  which `hipfire pull` fetches with the trunk; it runs with `--spec dflash` and is
  not the default route (the `dflash_mode` schema default stays `off` for this tag).
- **Quality.** KLD against the BF16 source, 24 chunks, code24 (24 x 512) and
  WikiText-2 (24 x 2048) references, `qwen4_kld eval`: gfx1201 prompt route
  0.0391 / 0.0634, decode route 0.0439 / 0.0718 (every expert layer on int8
  activations; `kernel.qwen4_moe_iu4_layers 18-39` trades 0.0477 / 0.0844 prompt
  KLD for about 6% faster prefill); gfx1151 prompt route
  0.0406 / 0.0629, decode route 0.0396 / 0.0627. The pins (`.kldseq` hashes,
  evaluator build) are in [`fixtures.md`](fixtures.md#qwen4-35b-a3b-arch-16-quality-pins)
  and the one-command reproduction is `kld/VERIFY.md` in
  `hipfire-models/qwen4-35b-a3b`.
- **Build.** The default tag needs hipfire at or after `a392714c71` (the MTP
  prompt fill on the head's Q8G256 decode copies).
- **Sub-4-bit W2/W3 residency (all experts in VRAM).** Qwen4-35B-A3B files with
  `W2` (`W2G256`/`W2G128`, qt=66/67) or `W3` (`W3G256`/`W3G128`, qt=60/61)
  routed experts run only on exact `gfx1201` with **all 40 routed expert layers
  device-resident in VRAM** — they have no host-mapped / PCIe-spill fallback
  (`qwen4_wide_experts_a8_ok`). Consequently, 16 GB cards refuse W2/W3 35B-A3B
  files at load time; use a ≥24–32 GB `gfx1201` GPU (e.g. R9700 32 GB).

### DFlash draft artifacts (registry)

| Tag | File | Size GB | Min VRAM | Pairs with (by name) |
|---|---|---:|---:|---|
| `qwen3.5:9b-draft` | `qwen35-9b-dflash-mq4.hfq` | 0.55 | 6 | `qwen3.5:9b` |
| `qwen3.5:27b-draft` | `qwen35-27b-dflash-mq4.hfq` | 0.92 | 16 | `qwen3.5:27b` |
| `qwen3.5:27b-draft-mq3` | `qwen35-27b-dflash-mq3.hfq` | 0.67 | 12 | `qwen3.5:27b` (mq3 draft) |
| `qwen3.6:27b-draft` | `qwen36-27b-dflash-mq4.hfq` | 0.92 | 16 | **Retired** in 0.5.0 with `qwen3.6:27b`; replacement `qwen3.8:27b-draft-mq4` |
| `qwen3.6:27b-draft-mq3` | `qwen36-27b-dflash-mq3.hfq` | 0.67 | 12 | `qwen3.6:27b-mq3` |
| `qwen3.8:27b-draft-mq3` | `qwen38-27b-dflash-mq3.hfq` | 0.98 | 16 | `qwen3.8:27b*` (same-bit alt) |
| `qwen3.8:27b-draft-mq4` | `qwen38-27b-dflash-mq4.hfq` | 1.21 | 16 | `qwen3.8:27b*` (recommended controller) |
| `qwen3.8:27b-draft-mq5` | `qwen38-27b-dflash-mq5.hfq` | 1.43 | 16 | `qwen3.8:27b*` (same-bit alt) |
| `qwen3.8:27b-draft-mq6` | `qwen38-27b-dflash-mq6.hfq` | 1.66 | 16 | `qwen3.8:27b*` (same-bit alt) |
| `muse-glimmer:draft` | `muse-glimmer-30b-dflash.mq4` | 1.36 | 26 | `muse-glimmer` / `muse-glimmer:fast` (no filename auto-pairing: attach with `HIPFIRE_DFLASH_DRAFT`) |
| `qwen4:35b-a3b-draft` | `qwen4-35b-a3b-dflash2.mq4v2.hfq` | 0.40 | 32 | `qwen4:35b-a3b-mq4-xts` (DFlash2, `--spec dflash`) |

DSpark draft sidecars are declared on the DeepSeek V4 Flash entries (`deepseek-v4-flash` → `deepseek-v4-flash-0731-dspark.mq2r`, `deepseek-v4-flash:mq2lloyd` → `deepseek-v4-flash-0731-dspark.mq2lloyd`, `deepseek-v4-flash-preview` → `deepseek-v4-flash-dspark.mq2lloyd`); the preview entry also declares an MTP sidecar (`deepseek-v4-flash-mtp.mq2lloyd`). `speculation` accepts `dspark` ([`CONFIG.md`](CONFIG.md#speculative-decode)); see [`GLOSSARY.md`](GLOSSARY.md) for the DSpark path.

The Inkling-2-Mini default trunk (`inkling2:mini-mq4-xts`, artifact C) declares two draft sidecars, pulled with the trunk and pinned to it (neither is listed as a standalone trunk):

- **DFlash 2** (`dflash`): `inkling2-mini-dflash2.hfq` (990,032,896 bytes, Inco's `incoai/Inkling-2-Mini-DFlash2`, Apache-2.0, converted to HFQ; also `inkling2:mini-draft`) and its identity manifest `inkling2-mini-dflash2.manifest.json`, which binds the draft to this trunk. The tag lowers `speculation.dflash = auto`, which arms it on exact gfx1201, gfx1100 and gfx1151 (route `dflash`, mechanism `dflash2`, K<=7, the measured retirement line per GPU × KV codec, the window tape on gfx1201): 1.21-1.40× owned plain decode over a 64-prompt mix on both KV codecs, greedy output identical to `--spec off`. Other GPUs and a load without the draft run plain AR; `speculation.dflash = off` opts out. Raufaser's `inkling2:mini-mq4` pairs no draft.
- **DSpark** (`dspark`): `inkling2-mini-dspark.hfq` (739,130,272 bytes). It opens only for an explicit `--spec mtp` / `speculation.mtp = on` / `--spec dspark` (the registry slot resolves the same file the loader expects beside the trunk, `<stem>-dspark.hfq`; `inkling2-mini-dspark.mq4-xts` is also accepted). That route attaches the bundled draft head through the shared MTP stack (route `mtp`, mechanism `dspark`, K<=7). It is **exact for greedy decoding and slower than AR**: measured 70 vs 108 tok/s on gfx1201, 46.5 vs 72.4 on gfx1100, 31.8 vs 41.9 on gfx1151. `auto` never attaches it (no measured AR floor, `mtp_measured_ar_floor = false`), the retained PM4 default is withheld while a drafter is attached (logged), and sampled requests are verified by rejection sampling (law-equivalent, not seed-equivalent; K fixed per request). See [`CONFIG.md`](CONFIG.md#speculative-decode).

Draft **loading** is registry-driven: `hipfire pull <tag>` fetches the draft sidecar alongside the target, and `dflash_mode` / `speculation` ([`CONFIG.md`](CONFIG.md), [`env-vars.md`](env-vars.md)) decides what happens next — the schema default `dflash_mode` is **`off`** (pull ≠ enable) with one registry-scoped exception: the Qwen3.8-27B tiers that declare a paired draft (`qwen3.8:27b` and the `mq3*` / `mq4*` / `mq5*` tiers) get `auto` from the registry layer, so the draft is used when its file is present and the load keeps MTP `auto` when it is absent (which arms the head when the dense load passes the load-time context check and runs AR otherwise; `--spec mtp` always arms it; an explicit `dflash_mode=off` wins; [`CONFIG.md`](CONFIG.md#qwen38-27b-paired-dflash-default)). The `mq5*` tiers also have a 28 GiB DFlash VRAM floor (built into the client, not a registry field): on a device with less total VRAM (a 24 GB card), `auto` skips their draft with one log line, because the draft plus KV growth runs out of memory there at ~5k context (#1151). The `mq3*` tiers have an 18 GiB floor: on a 16 GB card the mq3 draft leaves about 1.9K tokens of context (the 8-turn chain fails at turn 3), while a 20 GB card runs the chain to 35.5K with it. `dflash_mode on` still forces either draft. The `mq4*` tiers carry no floor (a 24 GB card reports 23.98 GiB and keeps its draft). The `mq6*` tiers declare no draft. Elsewhere `auto` uses the sidecar when present (AR otherwise); `on` requires it and fails the load without it. Override the sidecar with `developer.dflash_draft` / `HIPFIRE_DFLASH_DRAFT` or `run --model-draft`. Watch for `DFlash draft loaded:` in load output. Several tags may share one `dflash.file`; `hipfire rm` keeps that file while another installed declarer still needs it ([`CLI.md`](CLI.md)).

Vision-tower **loading** is registry-driven the same way: every `qwen3.8:27b*` tier declares the shared `vision.file` (`qwen3.8-27b-vision.hfq`, llama.cpp mmproj-style), so `hipfire pull <tag>` fetches the tower once and every text quant tier serves images without requantizing the trunk. The loader opens the sidecar as a separate pack and applies it with the trunk's vision config. `vision_mode` ([`CONFIG.md`](CONFIG.md#vision-tower), [`env-vars.md`](env-vars.md)) decides what happens next — **`off`** never loads the tower (even an explicit `--vision` is skipped, the daemon's `dflash_mode=off`-style hard override, so those loads pay no tower VRAM); **`auto`** (the default) uses the registry/sibling sidecar when present and stays silently text-only when absent — the Qwen3.5/3.8-VL tower is loaded on demand from host/disk and streamed per block through two small VRAM staging buffers during each image encode, so a text load pays no resident tower VRAM; **`resident`** uploads the whole tower into VRAM at load (~0.94 GiB on the 27B) for the lowest first-image latency, with the same sidecar-missing behaviour as `auto`; `on` streams like `auto` but requires the declared sidecar and fails the load closed without it. A trunk with an embedded tower declares no sidecar and is unaffected by this key. Override per load with `run --vision` / `serve --vision` or `HIPFIRE_VISION_SIDECAR` (empty opts out); a `<trunk-stem>-vision.hfq` file beside the trunk is also discovered. `hipfire rm` keeps the shared file while another installed declarer still needs it ([`CLI.md`](CLI.md)).

MTP-head **loading** is registry-driven too. Every Qwen3.8-27B trunk tier above (`mq3*`, `mq4*`, `mq5*`, `mq6*`) declares the shared `mtp.file` `qwen3.8-27b.mtp` (225,716,224 B, sha256 `f0d46d07ded75abc095ebfdbccc167c68418a6515b187bf810395faa460bd32e`), so `hipfire pull <tag>` fetches it once for all tiers. It is the native `mtp.*` layer of the public `Qwen/Qwen3.8-27B` checkpoint, packed by `hipfire-quantize`'s `mtp_extract --quant mq4` (arch 21). It carries no trunk weights: the head reuses the trunk's embeddings and `lm_head`, which is why one file serves every tier. The DFlash drafts declare no head.
- `speculation` and `mtp_mode` ([`CONFIG.md`](CONFIG.md#speculative-decode)) both default to `auto`. For the Qwen3.8-27B head (a dense Qwen35 producer) `auto` arms it when the load passes one load-time check ([`mtp_mode`](CONFIG.md#speculative-decode)): exact gfx1100 or gfx1201, a single-GPU singleton load with every weight resident, VMM KV, a resolved head and no paired DFlash draft, and then a context **with** the head of at least 95 % of the context without it, or at least 131,072 tokens, or an authored `max_seq` that fits unchanged. The load logs `mtp auto: attach|decline reason=… cap_off=… cap_on=…`; an armed load then logs `MTP head loaded (sidecar …)` and each request logs `drafter=mtp`, while a declined load frees the head and is exactly the no-head AR load. `--spec mtp` / `speculation.mtp=on` always arms the head (and fails the load without it); `off` never loads it. `hipfire fit` reports the same verdict at planned capacities.
- Lookup order: `mtp.file` in the models directory, then `<file>.mtp` beside the model path as typed, then beside the canonical (symlink-resolved) trunk. A head placed beside a symlinked trunk is therefore found.
- The loader refuses a head whose hidden size or vocab differs from the trunk's (for example a 35B-A3B head beside a 27B trunk). `auto` falls back to AR with one log line, and `on` fails the load with the two sets of dimensions.
- On gfx1201 with H2 (`qwen3.8:27b-mq4-xts`), MTP decode against AR measured 1.09–1.65× on six of eight task genres, 0.96× on a tool answer and 0.95× on code editing. Greedy MTP output matches its own verifier's argmax, but it can differ from greedy AR output.
- Under `auto` with no draft present (`qwen3.8:27b-mq4-xts`, cp20 C1 story/code, T=1, 4 fresh loads per arm), the head arms on an R9700 / gfx1201 (262,144 tokens with and without it) and on a 7900 XTX / gfx1100 (246,150 → 185,042 tokens, above the 131,072 floor), and at an authored `max_seq` of 8,192 or 32,768 on both. Decode against AR: gfx1201 1.31× story, 2.22× code; gfx1100 1.22× story, 2.24× code. The armed text equals explicit `--spec mtp` text.
- `hipfire rm` keeps the shared head while another installed tier still declares it ([`CLI.md`](CLI.md)).

Flash-Next trunk-overlay **loading** is pinned in the client, not declared in the registry. The four stock Flash-Next MQ4 XTS tags (`qwen3.8:flash-next`, `-mq4`, `-gptq3`, `-mq4-xts`) resolve to the split base (sha256 `eafaff94…`, 70888270360 B), and the client carries a compiled-in pin for it naming the re-bound overlay `qwen3.8-flash-next-base.mq4-xts.trunk-overlay` (305543168 B, sha256 `e3e352ca…`, always the base file name plus `.trunk-overlay`) in `hipfire-models/qwen3.8-flash-next`. Its payload is identical to the pre-split overlay; only the base binding changed. `hipfire pull <tag>` fetches it next to the base on a host with a gfx1151 GPU or no detected GPU (the loader applies it only on gfx1151; gfx1100 and gfx1201 hosts skip the download, and `HIPFIRE_QWEN4_TRUNK_OVERLAY=1` keeps it). The client also keeps the pre-split pin, bound to the monolithic file (sha256 `8b15b6fe…`, 125288544792 B): `qwen3.8-flash-next.mq4-xts.trunk-overlay` (sha256 `df49bc0a…`), installed beside a grandfathered monolithic install instead. There is no registry schema change: older clients keep parsing the published `registry/v1.json`. It is the zab tier as an overlay: an HFQM container with the 108 GDN `in_proj_{z,a,b}` projections encoded as symmetric QT44, bound to the base by file size and index SHA-256, that the Qwen4 loader substitutes for the base's MQ6 tensors and then arms the `gfx1151-zab-v1` A4 trunk route. The bytes are the ones the developer map `HIPFIRE_QWEN4_REQUANT="...=qt44:<dir>"` applies.
- `HIPFIRE_QWEN4_TRUNK_OVERLAY` unset or `auto` applies the overlay only on gfx1151 (the exact architecture of the `gfx1151-zab-v1` trunk default); `0` never applies it (kill switch, the stock base weights load); `1` applies it on any architecture (the A4 route itself still arms by default only on gfx1151; elsewhere `HIPFIRE_QWEN4_TRUNK_IU4` must select it); any other value is a load error.
- `hipfire rm` removes the overlay with its base. The obsolete local-only `qwen3.8:flash-next-mq4-xts-zab` baked tier is removed from the registry (no retired pin); the overlay on the stock tags supersedes it.

Flash-Next on exact gfx1201 can also load an optional `<model>.hc8` sidecar next to the base: the hyper-connection mixer BF16 weights (`*input_mix_weight_{down,up}.weight`) requantized offline to 8-bit (OCP E4M3, per-row power-of-two scale; every dequantized weight is exactly a BF16). It is built locally with `hipfire-quantize hc8 build --model <base>`, applies when present on exact gfx1201, and without it the BF16 HC mixer weights load. See [`CLI.md`](CLI.md#flash-next-hc8-sidecar) and [`quant-formats/hc8-e4m3-row.md`](quant-formats/hc8-e4m3-row.md). HC8 fetching is pinned in the client, not declared in the registry: the symmetric-trunk base (sha256 `27dfff66…`, 70888270360 B) resolves to `qwen3.8-flash-next-base.mq4-xts-symtrunk.hc8` (659649536 B, sha256 `2adf32e5…`, always the base file name plus `.hc8`) in `hipfire-models/qwen3.8-flash-next`; `hipfire pull` installs it next to that base on gfx1201 or GPU-less hosts. The stock split base (`eafaff94…`) has no HC8 pin.

Flash-Next expert-hotset **fetching** is likewise pinned in the client, not declared in the registry. The same four stock tags resolve through the split base identity (sha256 `eafaff94…`, 70888270360 B) to the re-bound `qwen3.8-flash-next-base.mq4-xts.expert-hotset` (217675 B, ~213 KiB, sha256 `91143074…`, always the base file name plus `.expert-hotset`) in `hipfire-models/qwen3.8-flash-next`. The pre-split pin, bound to the monolithic file (sha256 `8b15b6fe…`, 125288544792 B; `qwen3.8-flash-next.mq4-xts.expert-hotset`, 217676 B, sha256 `7f6760e1…`), is kept for grandfathered monolithic installs. `hipfire pull <tag>` selects it by default; the interactive `hipfire pull` prompt offers it as an independent default-on yes/no **Expert hot set (R9700 and 7900 XTX decode, 213 KB)** choice (the "213 KB" is the rounded display label; the file is about 217.7 KB), shown in the summary only when selected; `--yes` and the TUI's Models-tab pull keep the default. It is verified by SHA-256 and stored at the sidecar path of the local base file, which may be a renamed local file that matches a pinned base identity. `registry/v1.json` is unchanged. At runtime it applies by default on a single R9700 (gfx1201) when present and bound to the base by size and index SHA-256. `hipfire rm` removes it with its base, and `*.expert-hotset` files are sidecars, never listed or served as models. See [`CLI.md`](CLI.md#flash-next-expert-hotset).

A separate, optional Flash-Next EP2 sidecar, `<model file name>.ep.hot-units` (the hot-unit loan: calibrated host-read counts that let each rank keep its hottest host-demand experts VRAM-resident on top of the static placement; `HIPFIRE_EP_HOT_UNITS`, `HIPFIRE_EP_HOT_LOAN_MIB`, `docs/env-vars.md`), is written offline by `scripts/ep_hot_units.py` from a `HIPFIRE_EP_SKEW_LOG` calibration on held-out mixed prompts and bound to the base file and the `.ep.expert-hotset` it was calibrated under. It is discovered next to the model when present. Its fetching is pinned in the client like the HC8 sidecar (`HOT_UNITS_SIDECAR_PINS`, `hipfire_registry::hot_units_sidecar_in`; `registry/v1.json` unchanged): the symmetric-trunk base (sha256 `27dfff66…`, 70888270360 B) resolves to `qwen3.8-flash-next-base.mq4-xts-symtrunk.ep.hot-units` (67526 B, sha256 `a50317cf…`) in `hipfire-models/qwen3.8-flash-next`, calibrated under the symmetric-trunk `.ep.expert-hotset` with sha256 `c27a8ebf…`. The pin is marked unpublished (the Hugging Face upload happens at release): `hipfire pull` never requests it, a local copy beside the model is verified against the pinned size and sha256 and reported, one that differs is left untouched (the loader still declines any file that does not bind this base and ranking), and with no file the loan stays off. The symmetric-trunk `.ep.expert-hotset` it binds to (`c27a8ebf…`, 312036 B) is pinned in `EP_EXPERT_HOTSET_PINS` the same way and is likewise unpublished (`UNPUBLISHED_PIN_FILES`); both upload together at release. Once the pin is flipped to published, `hipfire pull` fetches it beside the base with the EP expert hot set; a missing or failed download only warns. `hipfire rm` removes it with its base.

### Qwen3 (non-3.5) dense HF4

| Tag | File | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `qwen3:0.6b` | `qwen3-0.6b.hf4` | 0.4 | 1 | standard attention |
| `qwen3:8b` | `qwen3-8b.hf4` | 4.1 | 6 | standard attention |

### Fine-tunes on Qwen 3.5 / 3.6 families

| Tag | File | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `carnice:9b` | `carnice-9b.mq4` | 5.0 | 6 | Hermes tool-use; `default_tool_format=hermes` |
| `carnice:9b-mq6` | `carnice-9b.mq6` | 7.3 | 8 | Hermes MQ6 |
| `carnice:27b` | `carnice-27b.mq4` | 15.0 | 16 | Hermes 27B |
| `carnice:27b-mq6` | `carnice-27b.mq6` | 21.4 | 24 | Hermes 27B MQ6 |
| `decider:4b` | `decider-4b.mq4` | 2.6 | 4.1 | registry `default_kv_mode` q8 (`auto` still applies); dense Qwen3.5-4B decision judge for `POST /v1/systemone` (upstream Mapika/decider-4b, Apache-2.0); symmetric MQ4G256V2, uncalibrated — no calibration profile ships with the tag |
| `qwopus:4b` | `qwopus-4b.mq4` | 2.6 | 4 | Qwopus3.5 v3 |
| `qwopus:4b-mq6` | `qwopus-4b.mq6` | 3.8 | 5 | |
| `qwopus:9b` | `qwopus-9b.mq4` | 5.3 | 6 | |
| `qwopus:9b-mq6` | `qwopus-9b.mq6` | 7.3 | 8 | |
| `qwopus:27b` | `qwopus-27b.mq4` | 15.0 | 16 | |
| `qwopus:27b-mq6` | `qwopus-27b.mq6` | 21.4 | 24 | |
| `qwopus3.6:27b-coder` | `qwopus3.6-27b-coder.mq4` | 15.0 | 16 | registry `default_kv_mode` q8 (`auto` still applies); agentic coder finetune |
| `nex-n2:mini` | `nex-n2-mini.mq4p` | 19.82 | 22 | registry `default_kv_mode` q8 (`auto` still applies); Qwen3.5-35B-A3B agentic MoE finetune |
| `ornith-1.5:35b-a3b` | `ornith-1.5-35b-a3b.mq4` | 19.02 | 22 | registry `default_kv_mode` q8 (`auto` still applies); MQ4G256V2 quality trunk with selective MQ6/Q8 protection; semantic `low`/`medium`/`xhigh` effort (default `xhigh`), uncapped unless an explicit integer cap is set |
| `ornith-1.5:35b-a3b-mq4r` | `ornith-1.5-35b-a3b.mq4r` | 18.70 | 22 | registry `default_kv_mode` q8 (`auto` still applies); uniform MQ4G256V2 Redline SKU, 20,871 qt44 and zero qt13/qt15; same effort contract as the quality trunk. Speed SKU aliases: `ornith-1.5:fast` / `ornith-1.5:35b-a3b-fast` → this tag (Muse/Qwen3.8 `:fast` pattern) |

### Other families (registry)

| Tag | File | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `deepseek-v4-flash` | `deepseek-v4-flash-0731.mq2r` | 82 | 96 | Current 0731 release, MQ2R (default SKU); KV `f32`; target-aligned DSpark sidecar; default low `reasoning_effort`, uncapped think span (no named budget) |
| `deepseek-v4-flash:mq2lloyd` | `deepseek-v4-flash-0731.mq2lloyd` | 86.2 | 96 | Previous default (MQ2-Lloyd), retained; KV `f32`; DSpark sidecar |
| `deepseek-v4-flash-preview` | `deepseek-v4-flash.mq2lloyd` | 82 | 96 | Prior preview package, retained under an explicit preview identity; declares MTP and DSpark sidecars. Same tensor census as `deepseek-v4-flash:mq2lloyd` but a different file (`nwoolmer/hipfire-deepseek-v4-flash`, sha256 `ab8a8900…` vs 0731 `521c9687…`), so it is not an alias |
| `minimax-m2.7` | `MiniMax-M2.7.mq2` | 79.2 | 96 | arch_id=10 Mixtral-style MoE |
| `inkling2:mini-mq4-xts` | `inkling2-mini.mq4-xts` | 14.44 | 16 | Inkling-2-Mini arch_id=24, MQ4V2 XT symmetric (H2 GPTQ + AWQ, F16 routers); **default Inkling** (`inkling2`, `inkling2:mini`); paired KLD vs the RTN on gfx1201: WT2 0.0202 vs 0.0328, code24 0.0144 vs 0.0229; text-only, single-stream; declares the paired DFlash 2 draft `inkling2-mini-dflash2.hfq` (armed by `auto` on gfx1201 / gfx1100 / gfx1151) and the `dspark` sidecar `inkling2-mini-dspark.hfq` (see below) |
| `inkling2:mini-mq4` | `inkling2-mini-mq4.hfq` | 13.93 | 16 | **Retired** in 0.5.0; Raufaser's uniform MQ4 RTN (`Raufaser/Inkling-2-Mini-hipfire-MQ4`, the first Inkling-2 artifact). The upstream repo deleted the file on 2026-12-04, so it is no longer downloadable at all; replacement `inkling2:mini-mq4-xts`; a verified local copy still loads (retirement rules under Flash-Next) |
| `north-mini-code` | `north-mini-code.mq4.hfq` | 16 | 24 | Cohere2-MoE arch_id=12; registry `sampling` block is **inert metadata** today |
| `vibethinker:3b` | `vibethinker-3b.mq4.hfq` | 1.82 | 3.5 | Qwen2 MQ4 |
| `vibethinker:3b-mq6` | `vibethinker-3b.mq6.hfq` | 2.51 | 5.0 | Qwen2 MQ6 |
| `muse-glimmer` | `muse-glimmer-30b.mq4` | 18.61 | 26 | 30B dense + perception encoder; MQ4 quality trunk; always-on Onyx reasoning with strength dial; default uncapped think span |
| `muse-glimmer:fast` | `muse-glimmer-30b.mq4r` | 16.26 | 24 | MQ4R speed SKU (MQ4 body and attention, Q8 lm_head); same Onyx reasoning contract as `muse-glimmer` |

### Bonsai 27B (1-bit / ternary)

| Tag | File | Size GB | Min VRAM | Default KV | Notes |
|---|---|---:|---:|---|---|
| `bonsai:27b-bq1` | `bonsai-27b.bq1` | 3.8 | 5 | q8 | BQ1G128, 1.14 bpw; smallest 27B in the registry |
| `bonsai:27b-tq2` | `bonsai-27b.tq2` | 7.16 | 8 | q8 | TQ2G128 ternary, 2.125 bpw; the `bonsai` alias target |

Registry `desc` carries dated KLD and tok/s figures for these tags; they are registry text, not a live baseline.

These artifacts cannot be re-quantized with the current tree: they are passthroughs of PrismML's GGUF Q1_0 / Q2_0 blocks, and GGUF weight input to the quantizer was removed in 0.5.0 (see [GGUF](#gguf)). The published files keep loading; rebuilding them needs a pre-0.5.0 quantizer.

### Maple-Preview (natively ternary MoE)

| Tag | File | Size GB | Min VRAM | Default KV | Notes |
|---|---|---:|---:|---|---|
| `maple-preview` | `maple-preview.mq2lloydu` | 6.5 | 12 | bf16 | 20B-A1B natively ternary MoE (arch 15); MQ2G256LloydU packs the body value-exactly; optional `q4k` / `bf16` head packs; reasoning model |

### Raon-1-mini-preview (arch 19)

| Tag | File | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `raon-1-mini-preview` | `raon-1-mini-preview.mq4-xts` | 17.9 | 20 | KRAFTON Raon-1-mini-preview, 28.8B / 4.3B-active MoE (arch 19; RDA gated-delta + MLA + mHC, SiTU experts). MQ4 XTS v2: routed experts symmetric MQ4V2 (qt 44) with AWQ + GPTQ refit; the always-active shared-expert and dense layer-0 FFN, attention and `lm_head` Q8F16; 20 GB-card fit pending real-hardware measurement (32K+ context admitted under 7900 XT capacity emulation). Reasoning model (thinking on by default), XML `<tool_call>` tools. Registry sampling defaults: temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0.5, repeat_penalty 1.0 (presence applies to generated tokens only; an explicit request value wins). This deviates from KRAFTON's card value 1.5 (its coding / math setting is 0): a pre-registered sweep over presence 0 / 0.5 / 1.0 / 1.5 on R9700 and 7900 XTX (`raon/dflash2/evidence/p4_report.md`, decision rule `P4-PREREG.md`) selected 0.5. Repetition-loop rate 2/120 = 1.7% [0.5, 5.9] vs 5/296 = 1.7% [0.7, 3.9] at 1.5, code pass 59/64 = 92.2% vs 174/192 = 90.6%, DFlash2 acceptance code 5.02 vs 4.91 tokens per window. The differences are within noise; the change follows the pre-registered rule, not a measured quality win. Requests that send no sampling keys straight to the daemon (not through `hipfire serve` / `run`) still use the artifact's `generation_config` (1.5). |
| `raon-1-mini-preview:draft` | `raon-1-mini-preview-dflash2.mq4` | 0.75 | 20 | KRAFTON Raon-1-mini-preview-dflash2 DFlash2 draft, MQ4V2 with F16 `fc`; sidecar of `raon-1-mini-preview`, pulled with it; the paired auto draft (opt out with `speculation.dflash = off`). |

### Image generation (FLUX.1, arch 40)

| Tag | File | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `flux.schnell:1` | `flux-schnell-transformer.hfq` | 23.8 | 24 | Step-distilled (4 default steps); pull fetches the trunk plus T5 / CLIP / VAE sidecars |
| `flux.dev:1` | `flux-dev-transformer.hfq` | 23.8 | 24 | **Not currently downloadable**: `hipfire-models/flux` was never published (HTTP 404, even for org members), so the row has no sha256 or size and `hipfire pull` fails. FLUX.1-dev packs are not redistributable; place locally built packs by hand |

Served by `hipfire img <tag>` and `/v1/images/generations`; see [`IMAGEGEN.md`](IMAGEGEN.md) and [`CLI.md`](CLI.md).

### LFM2.5 (registry)

| Tag | File | Size GB | Min VRAM | Notes (registry `desc`) |
|---|---|---:|---:|---|
| `lfm2.5:350m` | `lfm2.5-350m.q8` | 0.38 | 1.9 | 350M dense; every tensor Q8F16 |
| `lfm2.5:1.2b` | `lfm2.5-1.2b.mq4` | 0.7 | 2.2 | 1.2B Instruct dense; MQ4 (qt=13) with Q8F16 non-matmul tensors |
| `lfm2.5:1.2b-thinking` | `lfm2.5-1.2b-thinking.mq4` | 0.7 | 2.2 | 1.2B Thinking dense; MQ4 (qt=13) with Q8F16 non-matmul tensors |
| `lfm2.5:8b-a1b` | `lfm2.5-8b-a1b.mq4` | 4.66 | 6.2 | 8B-A1B MoE |

Registry `recommended_settings` for LFM tags is low temperature (0.05–0.2) with `repeat_penalty` 1.05 — applied by the CLI resolver. Do not treat a registry `sampling` field as active defaults.

### LFM2.5-24B-A2B — loadable, **no published artifact**

`LiquidAI/LFM2.5-24B-A2B` (40 layers, 64 experts top-4, hidden 2048, 128k vocab,
`conv_L_cache` 3, `num_dense_layers` 2, `use_expert_bias` true) loads on arch 11.
There is **no registry tag and no `hipfire pull` target**: no artifact has been
published, so add nothing to `registry/models.json` until one is.

Recipe that works today (local, `--format mq4`):

```bash
hipfire-quantize --input <LFM2.5-24B-A2B dir> \
                 --output ~/.hipfire/models/lfm2.5-24b-a2b.mq4 --format mq4
# 12,758,948,048 B output: experts + dense projections MQ4G256, embedding
# MQ4G256V2, 38 expert_bias tensors F32, norms Q8F16.
```

Because the model is ~98% routed experts by bytes (11.6 GiB of 12.7 GiB), it does
not fit VRAM on a 12 GB card (or a 16 GB one) whole; it needs the partial-offload
expert tier:

```bash
HIPFIRE_GPU_LAYER_BUDGET=auto HIPFIRE_MOE_EXPERT_BUDGET=auto \
  hipfire run ~/.hipfire/models/lfm2.5-24b-a2b.mq4 "..."
# measured on gfx1101 (12.9 GB): "routed experts host on 13 layers ... device
# weights 9781 MiB of 9947 MiB available", 3366 MiB pinned host RAM.
```

**Verified on this branch** (gfx1100 RX 7900 XT, HIP 7.15): a locally quantized
`lfm2.5-24b-a2b.mq4` (12,758,948,048 B, md5 `542f7998…f422`, quantized with
`--format mq4` from `LiquidAI/LFM2.5-24B-A2B` bf16 safetensors) loads fully
resident and generates coherently — `serve_harness battery` passes all five
turns (think-disabled, ~78 tok/s decode, daemon md5 `b9c04329…ab05`), and a
forced expert-tier spill (`HIPFIRE_MOE_EXPERT_BUDGET=16`, 24 MoE layers
host-placed, 6,732 MiB pinned host) stays coherent. Earlier gfx1101 work on
this branch also ran the model under `gpu_layer_budget=auto` +
`moe_expert_budget=auto` on a 12.9 GB card. A spill changes no numerics —
greedy decode is byte-identical across placements on the fixtures where a
non-degenerate comparison is possible (see
`crates/hipfire-arch-lfm2moe/tests/offload_parity.rs`: 2.6B dense and 8B-A1B
MoE both match a resident baseline byte-for-byte, whole-layer and
routed-expert tiers, with a prompt-variety guard that rejects a saturated
oracle).

**Resolved blocker — LFM2.5 MoE incoherence.** On gfx1100/gfx1101 the published
`lfm2.5:8b-a1b` artifact used to emit degenerate text (saturated to 1–3 distinct
tokens under greedy) while the dense 2.6B stayed coherent, and the 24B showed
the same class of failure. Root cause was
`kernels/src/gemv_hfq4g256_moe_down_k8_indexed_batched_expanded.hip`: the
atomic-free MoE down GEMV was hardcoded to K=512 (two 256-weight groups),
summing only the first 512 columns of each expert's down projection. LFM2's
`moe_inter` (1792 on the 8B, 1536 on the 24B) dropped 5/7–6/7 of the dot
product. The kernel now keeps the K=512 fast path verbatim and loops
`groups_per_row = K/256` groups otherwise; the gfx1151 buffer/row variants were
already `k == 512`-gated in `gemv.rs` and are untouched. Verified on gfx1100:
per-stage intermediates (router sigmoid, top-k, gate/up, rot, down-expanded,
combine) match a NumPy replay of the HFQ weights to cos=1.0000 on every MoE
stage, `prompt_probe` emits 36–41 distinct tokens per 48 greedy steps, and
`hipfire run` on `lfm2.5-8b-a1b.mq4` produces coherent code + reasoning text.
The same K-hardcoding affected every consumer with `moe_inter != 512` — e.g.
MiniMax-M2 (`moe_inter` 1536) reads through this kernel too.

**Reasoning + tool calls (arch 11, sequential + VL paths).** LFM2.5 is a pure
reasoning model — its chat template ends the generation prompt with a literal
`<think>` opener, so generated tokens begin *inside* the reasoning block and
only `</think>` is generated. The arch-11 generate paths detect that opener
(`render_tail_opens_think`) and re-emit `<think>` as display-only text before
the first generated token, giving downstream consumers a well-formed
`<think>…</think>…` block: `serve` splits `reasoning_content`/`content`
(matching vLLM's deepseek_r1-class reasoning parser semantics), the run/chat
stripper works, and `finish_reason` reports `length` (not `stop`) when a
turn is still thinking at max_tokens. Tool calls use LFM's dedicated special
tokens (`\x3C\x7Ctool_call_start\x7C\x3E` / `\x3C\x7Ctool_call_end\x7C\x3E`)
wrapping a Pythonic `[f(k=v, ...)]` call list. Both generate paths suppress
the span at the token level (markers and body never reach the client
stream), parse the body into `tool_calls` on span close
(`emit_text::parse_lfm_tool_call_body`, mirroring vLLM's `pythonic` tool
parser: kwargs → JSON object, positional args dropped, malformed body →
treat-as-text fallback), and emit the calls through the standard
`{"type":"tool_calls"}` event + `finish_reason: "tool_calls"`. An unclosed
span at EOS/max_tokens is re-emitted as raw text and never fabricates a
call. Verified on gfx1100: `serve` returns
`reasoning_content` + `tool_calls[0].function.arguments =
"{\"city\":\"Tokyo\"}"` with `finish_reason: "tool_calls"` for a
system-prompt tool list; streaming emits `reasoning_content` deltas.
### Gemma4 (registry — no published artifact yet)

> **No hipfire-quantized Gemma4 `.hfq`/`.mq4` artifact has been published.**
> The current `registry/models.json` intentionally lists **zero** `gemma4:`
> tags so that no registry row can point at a 404. The architecture notes below
> describe the runtime crate only.

**Architecture ground truth** (`crates/hipfire-arch-gemma4/src/config.rs`
and `crates/hipfire-arch-gemma4/src/gemma4.rs`):

- **Hybrid 5:1 sliding:global** — every 6th layer is global (full) attention.
  The per-layer `layer_types` array is authoritative; on the 12B dense text
  config (`hidden_size=3840`, `num_hidden_layers=48`, `vocab_size=262144`) that
  is 40 sliding + 8 full. Do not assume the period in code.
- **Sliding-window layers:** `window = 1024` (`sliding_window`), `head_dim = 256`
  (`sliding_head_dim` / `head_dim`), `RoPE θ = 10_000` (`sliding_rope_theta`),
  `RopeType::Default` on full head_dim, `attention scale = 1.0` (kernels bake
  `1/√d` so decode pre-scales Q by `√head_dim`), Q/K per-head RMSNorm.
- **Global (full) layers:** `head_dim = 512` (`global_head_dim` / `full_head_dim`),
  `window = 0` (full causal), `RoPE θ = 1_000_000` (`full_rope_theta`),
  `RopeType::Proportional` with `partial_rotary_factor = 0.25` (only first 64 of
  512 dims rotate; remainder NoPE), `attention_k_eq_v = true` — **V shares the
  pre-`k_norm` output of `k_proj`** (no `v_proj` on those layers; `v_norm` is
  weight-less, implemented with a ones-filled scratch buffer).
- **KV head counts (variant-dependent):** 12B text — `num_attention_heads = 16`,
  `num_key_value_heads = 8` (sliding) and `num_global_key_value_heads` defaults
  to sliding when absent; 31B target — `n_heads = 32`,
  `sliding_n_kv_heads = 16`, `full_n_kv_heads = 4`, `sliding_head_dim = 256`,
  `full_head_dim = 512`, `hidden_dim = 21504`. The 12B `hidden_dim` is
  `intermediate_size = 15360`, `dim = 3840`.
- **FFN:** SwiGLU with `gelu_pytorch_tanh` activation, `intermediate_size`
  (above) per-layer.
- **Norms:** Sandwich RMSNorm — `input_layernorm`, `post_attention_layernorm`,
  `pre_feedforward_layernorm`, `post_feedforward_layernorm` per layer plus a
  learned scalar `layer_scalar [1]` at layer end. Gemma4 uses plain `x * w`
  (weights init 1.0); the `HIPFIRE_GEMMA4_NORM_PLUS_ONE=1` toggle bakes the
  Gemma-2/3 `x * (1+w)` form at load time.
- **Embeddings:** `embed_scale = sqrt(hidden_size)` multiplied on every lookup;
  **`lm_head` is TIED to `embed_tokens`** (single GPU allocation, aliased
  `WeightTensor`; `free` skips the head to avoid double-free).
- **Output:** `final_logit_softcapping = 30.0` — `tanh(logits/30)*30` before
  sampling. `norm_eps = 1e-6`, `max_position_embeddings = 262144` (12B).
- **Stop / EOS:** HF `eos_token_id` is the **list** `[1, 106]` (`<eos>` = 1 and
  `<end_of_turn>` / `<turn|>` = 106); parsing it as a scalar drops 106 and lets
  decode loop on `<turn|>` forever. The loader resolves `eos_tok` against
  `["<end_of_turn>", …]` and masks both.
- **Sampling defaults (Gemma card):** `temperature 1.0`, `top_p 0.95`,
  `top_k 64` — the registry will carry these in `recommended_settings` /
  `sampling_profiles` when tags land (today no Gemma rows exist to carry them).
- **Thinking:** boolean only (official default **off**). No native
  `reasoning_effort`; unsupported effort/named-budget values are dropped with a
  warning. See [`CONFIG.md`](CONFIG.md) / [`SERVE.md`](SERVE.md).
- **Crate:** `hipfire-arch-gemma4` (`Gemma4Config`, `Gemma4Weights`,
  `Gemma4State`), `Gemma4Bundle { config, weights, state, eos_tok }` in
  `hipfire-loader`. `Gemma4Carrier` claims arch ids **13** (`gemma4_text`) and
  **22** (`gemma4_unified_assistant` EAGLE drafter) — see
  [`architecture-ids.md`](architecture-ids.md).

The Gemma4 EAGLE drafter (arch 22) is currently gated off (`HIPFIRE_GEMMA4_EAGLE=1` to enable; see [`architecture-ids.md`](architecture-ids.md)).
To build a drafter file, run `hipfire-quantize --format q8f16` on the stock HF dir (`google/gemma-4-{E2B,E4B,26B-A4B,31B}-it-assistant`). Its `model_type: gemma4_assistant` / `Gemma4AssistantForCausalLM` maps to arch 22 as shipped; no `config.json` edits are needed.

No Gemma4 rows are registered until a quantized artifact is actually on the Hub and passes `scripts/registry_gen.py` probing: that script checks LFS presence and `size_gb` against the real file and fails the run on a mismatch.

---

### EmbeddingGemma 2 (arch 18 — local-only rows, no Hub artifact)

Two `embeddinggemma-2:` rows are registered with an **empty `repo`**, which the
registry reads as *local-only*: `hipfire pull` refuses them with "place \<file\>
in \<models dir\>" instead of 404ing, and `hipfire embed`/`list` resolve them
from your models directory. Digests are of the bytes the command below
reproduces (a re-quantized artifact carries different ones). Nothing needs to be
published for this to work.

| Tag | File | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `embeddinggemma-2:q8f16` | `embeddinggemma-2-q8f16.hfq` | 0.33 | 2 | Arch-18 default tier: worst fixture 2.0e-2 rel-L2 against the float32 reference (band 3e-2). Also reachable as the `embeddinggemma-2` alias |
| `embeddinggemma-2:mq4v2` | `embeddinggemma-2-mq4v2.hfq` | 0.25 | 2 | MQ4G256V2 trunk, worst fixture 2.8e-1 (band 5e-1) |

**Media needs the tower pack as a sibling.** Both rows declare their
`<trunk>.vl` pack in the registry's `vision` slot (963 tensors: the checkpoint's
vision + audio towers), and the loader also finds a `<trunk>.vl` sibling on its
own. `vision_mode` defaults to `auto`, so a present pack is loaded and media is
served; `hipfire config set vision_mode off` keeps the load text-only (media
refused per modality, naming the knob).

```bash
# One command, from the HF snapshot: quantize, install both files, register the tag.
hipfire quantize ~/.cache/huggingface/hub/models--google--embeddinggemma-2/snapshots/<rev> \
  --format q8f16 --install --register embeddinggemma-2:q8f16
hipfire embed embeddinggemma-2:q8f16 --kind query "what is in this picture <|image|>" \
  --image photo.png -j
```

`--format mq4v2` produces the smaller tier (`--install --register
embeddinggemma-2:mq4v2`). `--install` copies the trunk **and** the `.vl` pack it
was written beside into the models directory — the originals stay in the working
directory, so run it somewhere disposable or delete them afterwards. `--format
q4k` is refused at load: Q4K (qt=4) is a GGUF/Maple-side container outside the
dense HFQ decode set, which this encoder's host decoder does not implement.

### LightOnOCR-3 0.8B (arch 5 — local-only row, no Hub artifact)

`lightonai/LightOnOCR-3-0.8B` — Apache-2.0 document-OCR VLM on the
Qwen3.5-VL architecture (24 hybrid DeltaNet/`full_attention` layers, tied
248,320 vocab, `model.visual.*` patch-16 ViT tower). Registered local-only
as `lightonocr3:0.8b` (aliases `lightonocr3`, `lightonocr3:0.8b-mq4`); the
family `lightonocr3`/`lightonocr` maps to arch 5 in `scripts/registry_gen.py`.

| Tag | File | Size GB | Min VRAM | Notes |
|---|---|---:|---:|---|
| `lightonocr3:0.8b` | `lightonocr3-0.8b.mq4` | 0.56 | 2 | MQ4G256V2 trunk (0.52 GiB); `--vision-only` sidecar `lightonocr3-0.8b.vl` (0.21 GiB, F16 tower) declared in the `vision` slot |
| `lightonocr3:0.8b-q8` | `lightonocr3-0.8b.q8` | 0.82 | 2 | Q8 trunk (all weights Q8 interleaved, embed/norms F16; 0.77 GiB) — the high-fidelity tier; same shared `lightonocr3-0.8b.vl` tower pack (byte-identical F16 bytes) |

Build from a flat copy of the whole HF snapshot, in one directory:
`model.safetensors`, `config.json`, `generation_config.json`,
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
`vocab.json`, `merges.txt`, `preprocessor_config.json` and
`processor_config.json`. The trunk quantizer reads `config.json` from that
directory (a `source/` subdirectory is not descended into), and it folds
`chat_template.jinja` into the embedded `tokenizer_config` when the latter
carries no inline template — so the template file is an input, not decoration.

```bash
hipfire quantize <snapshot-dir> --format mq4 --output <out>/lightonocr3-0.8b.mq4
hipfire quantize <snapshot-dir> --format q8  --output <out>/lightonocr3-0.8b.q8
# vision tower, once per quant dir — <stem>.vl (the quant suffix is stripped):
hipfire-quantize --input <snapshot-dir> --vision-only \
    --output <out>/lightonocr3-0.8b.vl          # one pack, both trunks
```

The registry pins are exactly what those three commands emit:

| File | Size (B) | SHA-256 |
|---|---:|---|
| `lightonocr3-0.8b.mq4` | 557,869,696 | `578bc68062822f960823d5fe987ea1e5125d3e56b81f489ef27e2e877a1189c0` |
| `lightonocr3-0.8b.q8` | 822,227,584 | `8fa2093744a69d67b553875bcc1695fd039665938bcddaa29072005639fc2a4e` |
| `lightonocr3-0.8b.vl` | 227,722,240 | `708c7b798b075c3b6f1a2c50b0d4fca3ffd4eebb8ff220baadcb5762360e9079` |

`sha256sum` the outputs against that table after building. The **embedded
metadata is part of the identity**: `config.json`, `generation_config.json`,
`tokenizer.json`, `tokenizer_config.json` (with `chat_template.jinja` folded
in) are serialized into the container, and the data starts on a 4096-byte
boundary after them. Dropping `chat_template.jinja` alone takes the MQ4 file
to 557,865,600 B / `3db40068…` — one page smaller, no weight changed — which is
exactly how a build from an incomplete snapshot ends up "not reproducing" the
row. Keep the snapshot complete, and re-pin only if the table above stops
matching.

Put the artifacts wherever your local catalog points: register them in
`~/.hipfire/models.toml` with absolute paths (one quant per directory, the
store convention), or drop them in `~/.hipfire/models/`, which the registry
lookup falls back to — either tag then resolves from there.

The model card's trained default is thinking **off**; the registry row lowers
it as `recommended_settings` (`reasoning_effort: none`, temperature 0.2,
top_p 0.9), and a request that wants the card's sampling sends those fields
itself. (Measured on gfx1100: a request that omits `reasoning_effort` returns
the same page text in `content`, so this is the card's setting, not a
requirement for getting text back.) The card's prompt modes work verbatim: an
empty prompt transcribes the page, `grounding` returns
`![label](x0,y0,x1,y1)` bounding boxes in 0–1000 coordinates. Image turns need
the tower; `vision_mode` defaults to `auto`, so a `<stem>.vl` beside the trunk
loads with no configuration:

```bash
hipfire config lightonocr3:0.8b set vision.mode auto        # auto is the default
# One-shot: transcription is an empty prompt (add "grounding" for boxes).
hipfire run lightonocr3:0.8b "" --image page.png
hipfire run lightonocr3:0.8b grounding --image page.png
# Served, with the card's sampling:
hipfire serve lightonocr3:0.8b-q8 127.0.0.1:9425
curl -s 127.0.0.1:9425/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"lightonocr3:0.8b-q8","reasoning_effort":"none","temperature":0.2,
       "top_p":0.9,
       "messages":[{"role":"user","content":[{"type":"image_url",
       "image_url":{"url":"data:image/png;base64,<page bytes>"}}]}]}'
```

Measured on gfx1100 with a 7812-patch page: `run --image` on the MQ4 tier
prefills 1908 vision rows in 121 ms and decodes 1107 tokens in 2.7 s; the q8
serve request returns the same text with `finish_reason: length` at the token
budget.

---

## Aliases

String redirects in `registry/models.json` → `aliases` (not separate
downloads). **Partial table** — for the complete surface read that file or run
`hipfire list -r`.

| Alias | Resolves to |
|---|---|
| `qwen3.5` | `qwen3.5:4b` |
| `qwen3.5:latest` | `qwen3.5:9b` |
| `qwen3.5:small` | `qwen3.5:0.8b` |
| `qwen3.5:large` | `qwen3.5:27b` |
| `qwen3.6` / `qwen3.6:a3b` / `qwen3.6:35b-a3b-mq4p` | `qwen3.6:35b-a3b` |
| `ornith` / `ornith-1.5` / `ornith1.5` / `ornith1.5:35b-a3b` | `ornith-1.5:35b-a3b` |
| `ornith-1.5:fast` / `ornith-1.5:35b-a3b-fast` | `ornith-1.5:35b-a3b-mq4r` |
| `qwen3.8` / `qwen3.8:latest` / `qwen3.8:27b` | `qwen3.8:27b-mq4-xts` |
| `inkling2` / `inkling2:mini` | `inkling2:mini-mq4-xts` |
| `qwen3.8:fast` / `qwen3.8:27b-fast` | `qwen3.8:27b-mq4-xt` |
| `qwen3.8:draft` / `qwen3.8:27b-draft` | `qwen3.8:27b-draft-mq4` |
| `qwen4` / `qwen4:35b-a3b` | `qwen4:35b-a3b-mq4-xts` |
| `muse-glimmer:latest` / `muse-glimmer:quality` / `muse-glimmer:30b` | `muse-glimmer` |
| `qwen3` | `qwen3:8b` |
| `carnice` | `carnice:9b` |
| `decider` | `decider:4b` |
| `qwopus` | `qwopus:9b` |
| `qwopus:{4b,9b,27b}-{mq4,hf4}` | matching primary `qwopus:{4b,9b,27b}` tag |
| `deepseek4` / `deepseek-v4` / `deepseek-v4-flash-0731` / `ds4` (also `:0731`) | `deepseek-v4-flash` |
| `deepseek4:mq2r` / `deepseek-v4:mq2r` / `deepseek-v4-flash:mq2r` / `ds4:mq2r` (also `-0731:mq2r`, `:0731-mq2r`) | `deepseek-v4-flash` (MQ2R is the default SKU) |
| `deepseek4:mq2lloyd` / `deepseek-v4:mq2lloyd` / `deepseek-v4-flash-0731:mq2lloyd` / `ds4:mq2lloyd` (also `:0731-mq2lloyd`) | `deepseek-v4-flash:mq2lloyd` |
| `deepseek4:preview` / `deepseek-v4:preview` / `ds4:preview` | `deepseek-v4-flash-preview` |
| `bonsai` | `bonsai:27b-tq2` |
| `qwen3.8:flash` / `qwen3.8:flash-next-mq4` / `qwen3.8:flash-next-gptq3` / `qwen3.8:flash-next-mq4-xts` | `qwen3.8:flash-next` |
| `muse-glimmer:30b-draft` / `muse-glimmer:30b:draft` / `muse-glimmer-30b:draft` | `muse-glimmer:draft` |
| `vibethinker` | `vibethinker:3b` |
| `qwen3.5:*-mq4` / `*-hf4` / several `*-hf6` | same-size primary or mq6 tag (see registry) |
| `qwen3.5:9b:draft` etc. | matching `*-draft` tags |
| `lightonocr3` / `lightonocr3:0.8b-mq4` | `lightonocr3:0.8b` |
| `lightonocr3:q8` | `lightonocr3:0.8b-q8` |

---

## Runtime family map (source, not registry)

Runtime dispatch uses HFQ `arch_id` ([`architecture-ids.md`](architecture-ids.md)). Summary for operators:

| Family | arch_id | Crate | Registry examples |
|---|---:|---|---|
| LLaMA / Mistral / plain Qwen3 path | 0 / 1 | `hipfire-arch-llama` | `qwen3:8b`, `qwen3:0.6b` (HF4 dense) |
| Qwen3.5 dense hybrid | 5 | `hipfire-arch-qwen35` | `qwen3.5:*`, `qwen3.6:27b-mq3` (and the retired `qwen3.6:27b`), `qwen3.8:27b*`, carnice/qwopus dense, `lightonocr3:0.8b` (VL) |
| Qwen3.5 / 3.6 MoE A3B | 6 | `hipfire-arch-qwen35` | `*:35b-a3b*`, `ornith-1.5:35b-a3b*`, `nex-n2:mini` |
| Qwen2 | 7 | `hipfire-arch-qwen2` | `vibethinker:3b`, `vibethinker:3b-mq6` (support, not admission) |
| DeepSeek V4 Flash | 9 | `hipfire-arch-deepseek4` | `deepseek-v4-flash`, `deepseek-v4-flash:mq2lloyd`, `deepseek-v4-flash-preview` |
| MiniMax-M2 | 10 | `hipfire-arch-minimax` | `minimax-m2.7` |
| LFM2.5 dense **and** MoE | 11 | `hipfire-arch-lfm2moe` | all `lfm2.5:*` |
| Cohere2-MoE | 12 | `hipfire-arch-cohere2moe` | `north-mini-code` |
| Gemma4 text (dense) | 13 | `hipfire-arch-gemma4` | *(no registry tag yet)* |
| Gemma4 unified-assistant (EAGLE drafter) | 22 | `hipfire-arch-gemma4` `drafter` | *(no registry tag; drafter gated off)* |
| Muse Glimmer (dense text, 1.0 & 1.5) | 14 | `hipfire-arch-muse-glimmer` | `muse-glimmer`, `muse-glimmer:fast` (draft: arch 23 for 1.0, arch 20 DFlash-2 for 1.5) |
| Maple-Preview (ternary MoE) | 15 | `hipfire-arch-maple` | `maple-preview` |
| Qwen3.8-Flash-Next / Qwen4 | 16 | `hipfire-arch-qwen4` | `qwen3.8:flash-next*`, `qwen4:35b-a3b*` |
| Inkling-2-Mini (looped MoE) | 24 | `hipfire-arch-inkling2` | `inkling2:mini`, `inkling2:mini-mq4-xts` |
| FLUX.1 MMDiT | 40 | `hipfire-arch-diffusion` | `flux.schnell:1`, `flux.dev:1` |

**Dense LFM2.5 is supported on arch_id 11.** The LFM config parser treats `num_experts == 0` as dense SwiGLU on every layer (`crates/hipfire-arch-lfm2moe/src/config.rs`). Do **not** claim dense LFM is unsupported.

`hipfire-arch-lfm2moe` is a **non-optional** dependency of `hipfire-loader` / daemon load paths on this tree (see crate `Cargo.toml` graphs). Feature flags on `hipfire-runtime` default set do not list a separate `arch-lfm2moe` toggle the way some other arches do — loader always links the crate.

Capability features (DFlash, PP, MTP, batched prefill, n-gram) are **per-path and often narrower than “model loads”**. Speculation capability inventory: [`speculation-support-inventory.md`](speculation-support-inventory.md) (current inventory; capability is not admission). Product claims need source + [`admissions.yml`](admissions.yml).

### LFM optimized prefill — branch-only, not in this tree

**Branch-only; not shipped.** This tree has no environment-selectable batched LFM prefill path and no LFM2 prefill-batch, prefill-chunk, or gfx1201 decode-fusion environment variables: nothing under `crates/` reads them. LFM prefill and decode use the eager per-token path on every GPU.

Audited branch wording allowed for the optimized path that exists only on a separate branch (and nothing broader):

- Exact cohort: the **350M dense MQ4** fixture (`lfm2.5-350m.mq4`), **not** a generic “all LFM” claim.
- GPU: **gfx1201** only.
- Pin when citing the branch implementation: `lfm-redline@692a726dde53508cb53de1a74c720e75a7c9f33e` (or later branch commits only if re-grounded).

**Planned (not implemented claims here):** Q8-first generic completion of the optimized path, wider LFM cohorts (1.2B / 8B-A1B), multi-GPU, and Phase-4 default-on.
**Admitted (exact one row):** [`admissions.yml`](admissions.yml) schema v2 admits only the sealed gfx1201 LFM2.5-350M MQ4 retained-PM4 plain-AR product route; nothing else. That admission is the sole authority and does not imply a batched-prefill product path.
**Not a current baseline:** any exploratory tok/s tables in designs/plans.

---

## Bring your own

### HuggingFace → quantize → register

```bash
hipfire quantize Jackrong/Qwopus3.5-4B-v3 \
  --format mq4 --install --register qwopus:4b
```

See [`QUANTIZE.md`](QUANTIZE.md) and [`QUANTIZATION.md`](QUANTIZATION.md).

### Local safetensors directory

Requires `config.json` + `.safetensors`. Architectures the **engine** loads are those with arch crates / loaders above; the quantizer may accept more shapes than inference can run.

### GGUF

GGUF **weight** input to the quantizer was removed in 0.5.0: GGUF→mqN is lossy double quantization; quantize from the original safetensors, or use llama.cpp for GGUF. `hipfire quantize` refuses a `.gguf` input with an error naming the removal.

#### GGUF-native serving (developer tools, gfx1201, default off)

With `HIPFIRE_GGUF_NATIVE=1`, `eval_hipfire`, `bench_qwen35_mq4` and `gguf_native_gen` load a dense Qwen3.5 / 3.6 / 3.8 `.gguf` as it is: the ggml blocks (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0) are uploaded unchanged, never re-quantised, and the value-head order the exporter changed is undone on the host (row permutations) or carried with the weight (the `out_proj` K axis). Decode runs the `ggml.a8q81` route (activations quantised per 32 to q8_1, integer dot, f32 scale fold); prefill dequantises each weight to F16 and uses the F16 WMMA GEMM. The load log prints the model's bits per weight (summed over every tensor), the route and `kld_class=UNMEASURED` until a KLD run against a pinned teacher exists for the file. A GGUF whose MTP block holds a type outside the admitted set loads trunk-only with the reason named. The product CLI, daemon and `hipfire serve` do not load GGUF yet, and the legacy Q4_K / Q6_K kernels used by the quantizer path are unchanged. Env switches: [env-vars.md](env-vars.md) "GGUF-native".

---

## On-disk layout

```text
~/.hipfire/models/
  <registry file names>
  optional sibling drafts (DFlash / DSpark / MTP / vision sidecars)
```

Extension hints (loader recognizes several): `.mq4`, `.mq6`, `.mq4p`, `.mq4r`, `.mq2`, `.mq2lloyd`, `.mq2r`, `.mfp4`, `.hf4`, `.hf6`, `.hfq`, `.q8`, and related graded names as produced by quant tooling. Exact dtype routing is loader/kernel source, not this table. Selecting the MQ4R / MQ4RS and DeepSeek V4 MQ2R routes by file extension was **removed in 0.5.0**: the route is selected by HFQ metadata, falling back to the registry card `quant`.

---

## Thinking / chat framing

Reasoning is a **three-axis contract** (mode / semantic effort / hard cap) owned
by config and the OpenAI request layer — not by inventing per-tag field meanings:

- Axes, defaults, and family table — [`CONFIG.md`](CONFIG.md)
- HTTP fields, warn+drop metadata, curl examples — [`SERVE.md`](SERVE.md)
- Chat template overrides — `chat_template`, `default_chatml` / env in [`env-vars.md`](env-vars.md)

Registry cards may publish `reasoning_effort` defaults. Effort-native tags should
**not** pin a hipfire named `thinking_budget`; absence means uncapped. Ornith 1.5
uses Qwen3.8-compatible `low`/`medium`/`xhigh` semantic prompt steering (default
`xhigh`) — never a budget reinterpretation. Qwen `<think>` framing is not
universal — Gemma uses boolean thinking (default off), Glimmer uses Onyx channel
strength, DeepSeek uses `thinking.type` + its own effort ladder.

---

## Related

| Topic | Owner |
|---|---|
| Config keys / defaults | [`CONFIG.md`](CONFIG.md) |
| Env vars | [`env-vars.md`](env-vars.md) |
| CLI pull/run/list | [`CLI.md`](CLI.md) |
| Arch IDs | [`architecture-ids.md`](architecture-ids.md) |
| Admissions | [`admissions.yml`](admissions.yml) (schema v2; exactly one earned record) |
| Validation routes | [`VALIDATION.md`](VALIDATION.md) |
| Dated benches | [`BENCHMARKS.md`](BENCHMARKS.md) (tables remain **historical** regardless of admission; admission and measurement classification are independent) |

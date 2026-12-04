# PR #1258 body draft (local only — supervisor applies with `gh pr edit`)

Proposed title: Inkling2-mini MQ3/MQ5/MQ6 symmetric rungs (-xts fast, -bases quality)

## What this adds

This PR builds the Inkling2-mini quant ladder out to three symmetric rungs: MQ3 (qt49, 3-bit), MQ5 (qt48, 5-bit) and MQ6 (qt47, 6-bit), all 256-group FWHT-rotated symmetric with mid-code zero and AWQ sidecars. Each rung resolves through the same certify/load/route machinery, serves prefill through grouped A8 expert cores and decode through one-row M1 twins, and admits the fast path on exact gfx1100 only. Defaults stay F16-control everywhere; nothing here changes default behavior on other models or arches.

The branch (`mq-pr-rebase`, onto beta tip `02fb0ab2d`) already carried the D1 MQ4 base, the D5/D6 slow rungs, the grouped cores with their oracles, and the M1 decode admissions. This extension adds the dense-split -xts artifacts, the full MQ6 rung (encoder, recipe, census, loader, grouped W6A8 core with M1 twin, dispatch, admission), and the uniform -bases artifacts with their KLD pins and served A/B. The rebase dropped three loader hunks on the way over and they are restored here: the qt48 (MQ5) load path, the full-qt49-body (MQ3) load path, and the default-path guard for repacked full bodies (named refusals without the grouped flag / off-admission devices).

## Why two shapes

-prefill on these files is dense-bound at long context, so dense is the prefill lever. Lifting dense attention to qt44 through the existing A8 path while experts keep the body width gave +14.3% (MQ3) and +8.3% (MQ5) prefill on the same 5302-token prompt. Those files are the -xts shape: fastest prefill in each rung.

The uniform -bases shape keeps dense at the body width on F16 with the same fast experts. It pins better KLD in every rung where both exist. Its served speed is unmeasured (projection: within a few percent of -xts on decode, since the experts match and only dense differs). The two shapes answer different asks (speed vs quality), so both ship wherever the pair differs meaningfully.

MQ3 ships -xts only, and the uniform file was cut on purpose. Its KLD measured strictly worse (0.1187 against 0.0737, paired 24/24 chunks), and it has no speed to trade back: both shapes run the same fast experts, and uniform's F16 dense can only trail the -xts A8 dense. The size gap is noise either way (+80 MB for -xts on an 11 GB file). With quality and speed both lost and size a wash, no mq3-bases file exists. The keeper rule stands throughout: unembed rides max(body, 44), tier xt is refused at lifted widths, and no whole-qt47 dense path was built.

## Quality (KLD, WT2 24x2048, prefill route, paired same-binary CIs, gfx1100)

| artifact | KLD | note |
|---|---|---|
| mq6-bases | 0.004981 | best in ladder; pair vs mq6-xts Δ -0.01265 CI [-0.01340,-0.01189], 24/24 |
| mq5-bases | 0.011171 | pair holds from the D5 matrix (ON-OFF CI contains 0 for the route itself) |
| mq6-xts | 0.017627 | pair vs mq5-xts Δ -0.00308 CI [-0.00360,-0.00256], 24/24 |
| mq5-xts | 0.020707 | control re-run identical to 6dp under the new binary |
| MQ4 D1 | 0.029148 | reference rung |
| mq3-xts | 0.073698 | pair vs mq3-base Δ -0.0450 CI [-0.0483,-0.0416], 24/24 |
| mq3-base | 0.118663 | 3-bit dense is the weak link; -xts removes it |

Uniform served speed is measured at top-up grade (table below; cross-day arms, mq5-xts side n=2): decode ties -xts on both rungs, prefill trails by 4 to 8%. Code24 has no usable ruler: the teacher files on disk carry uninitialized logit blocks with valid tokens, so all pins are WT2 until a teacher re-run from source with a recorpus.

## Speed (gfx1100, 5302-token prompt md5 874d4343, spec off, max-seq 8192, fresh loads, bootstrap CIs)

| artifact | prefill tok/s | decode tok/s |
|---|---|---|
| mq4-base | 4269 | 67.1 |
| mq3-xts | 3686 | 68.9 |
| mq5-xts | 3588 | 65.0 |
| mq6-xts | 3610 | 60.4 |
| mq5-bases | 3311 | 63.0 |
| mq6-bases | 3463 | 60.2 |

Prefill gaps to MQ4 (-14% MQ3, -16% MQ5/MQ6) are intrinsic expert-width cost plus the shared F32-producer chain, per the node-bench receipts. Decode stays within 10% except where the byte count says otherwise (200 B groups move 1.47x the bytes/row of qt44).

## Files (Raufaser/Inkling-2-Mini-hipfire-MQ4)

| file | bytes | shape |
|---|---|---|
| inkling2-mini-mq3-xts.hfq | 11155429376 | dense qt44 + qt49 experts |
| inkling2-mini-mq5-xts.hfq | 17728796672 | dense qt44 + qt48 experts |
| inkling2-mini-mq5-bases.hfq | 17809307648 | uniform qt48 |
| inkling2-mini-mq6-xts.hfq | 21015480320 | dense qt44 + qt47 experts |
| inkling2-mini-mq6-bases.hfq | 21176502272 | uniform qt47 |

SHA-256 for each file is recorded in the upload commits and the KLD pair receipts (short digests: mq3-xts e0864604, mq5-xts ea4b847d, mq5-bases 7879ab22, mq6-xts a7b165b1, mq6-bases f9eadfbe). All five are live at Raufaser/Inkling-2-Mini-hipfire-MQ4; the superseded mq3-base, mq4 and mq4l files were pruned from that repo. These files need a branch build (this PR); a stock release refuses them at load cert. Registry pull entries (`inkling2:mini-mq3-xts`, `-mq5-xts`, `-mq5-bases`, `-mq6-xts`, `-mq6-bases`) ship in this branch; the default (`inkling2`, `inkling2:mini`) stays `mini-mq4-xts`. The dead uniform-`mini-mq4` tag is retired with `mini-mq4-xts` as its replacement (pin carries the published digest, so local copies keep running).

## Gates (unchanged by this extension)

Grouped prefill stays opt-in per width (HIPFIRE_INKLING2_QT4{7,8,9}_GROUPED, default off), exact gfx1100 — qt49 additionally requires the grouped core to be admitted on the device (gfx1100/gfx1201 + symmetric experts, otherwise a named refusal) — all-layers-symmetric, registered decode tuple. M1 decode twins are product-default on exact gfx1100 where admitted (qt48/qt49/qt47); frozen eager decode is product-default on exact gfx1100 (ABBA +141us with CI excluding 0, KLD pair byte-identical, harness 10/10, refused rows keep stock). gfx1201/gfx1151 admission follows proof, not this PR. No cross-width greedy equality is claimed anywhere; A8 and F16 arms stay in separate claim cells.

## Owed, not in this PR

Strict-ABBA uniform served speed (top-up grade only so far: cross-day arms, mq5-xts side n=2), code24 KLD (no usable teacher ref), gfx1201/gfx1151 widening by proof, and any fast dense for 168/200 B groups (dense is 1.8% of params; the decode case does not pay).

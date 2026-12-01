#!/bin/bash
# Sourced inside a fabric job: when the reservation is a card SET (halo + xtx held so nothing overlaps), narrow this
# job's own children to the Halo device only. No-op for a halo-only reservation.
case "${ROCR_VISIBLE_DEVICES:-}" in
  *,*)
    idx=$(env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES rocminfo 2>/dev/null | awk '/^ *Name:/ && $2 ~ /^gfx/ {if ($2=="gfx1151") {print n; exit} n++}')
    if [ -z "$idx" ]; then echo "halo-only: no gfx1151 agent found" >&2; exit 4; fi
    export ROCR_VISIBLE_DEVICES=$idx HIPFIRE_DEVICES=gfx1151
    unset HIP_VISIBLE_DEVICES
    echo "halo-only: ROCR_VISIBLE_DEVICES=$idx" >&2
    ;;
esac

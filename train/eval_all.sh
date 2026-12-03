#!/usr/bin/env bash
# Cache pipeline outputs for every dev set with one reader (and locator), for offline decoder runs.
# usage: [LD_LOCATOR=CKPT] [LD_READER=CKPT] ./eval_all.sh TAG [sets...]   (default: the shipped models)
# sets: devtilt devhand bsides realdev keynet bigtilt bigclear bighand (default: the first five)
set -e
cd "$(dirname "$0")"
TAG=$1; shift
SETS=${*:-devtilt devhand bsides realdev keynet}
OUT=../runs/analysis/$TAG
mkdir -p "$OUT"
PY=../.venv/bin/python
for s in $SETS; do
  case $s in
    devtilt)  LD_CACHE_ONLY=1 $PY cache_bench.py ../data/synth/dev_tilt "$OUT/devtilt" ;;
    devhand)  LD_CACHE_ONLY=1 $PY cache_bench.py ../data/synth/dev_hand "$OUT/devhand" ;;
    bigtilt)  LD_CACHE_ONLY=1 $PY cache_bench.py ../data/synth/big_tilt "$OUT/bigtilt" ;;
    bigclear) LD_CACHE_ONLY=1 $PY cache_bench.py ../data/synth/big_clear "$OUT/bigclear" ;;
    bighand)  LD_CACHE_ONLY=1 $PY cache_bench.py ../data/synth/big_hand "$OUT/bighand" ;;
    bsides)   LD_CACHE_ONLY=1 $PY cache_photos.py pxl "$OUT/bsides" ;;
    realdev)  $PY cache_real.py ../data/real_web/dev_links "$OUT/realdev" ;;
    keynet)   LD_CACHE_ONLY=1 $PY cache_keynet.py "${LD_LOCATOR:-}" "${LD_READER:-}" "$OUT/keynet" ;;
  esac
  echo "cached $s"
done

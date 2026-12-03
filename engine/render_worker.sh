#!/usr/bin/env bash
# Runs engine/render.py in short-lived processes (MAX_SCENES per process, default 150) until the
# range is done. Same arguments as render.py. Most per-scene memory growth is glibc heap
# fragmentation from Blender's threaded mesh operations (render.py calls malloc_trim and we cap the
# arena count); the remaining 4-6 MB per scene is native growth in Blender's scene construction,
# bounded here by restarting the process. Crashes (e.g. CUDA out of memory while the GPU is shared)
# are retried a few times; finished scenes are skipped on restart.
cd "$(dirname "$0")/.."
export MAX_SCENES=${MAX_SCENES:-150}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
fails=0
while true; do
  .venv-blender/bin/python engine/render.py "$@"
  rc=$?
  [ $rc -eq 0 ] && exit 0
  if [ $rc -ne 3 ]; then
    fails=$((fails + 1))
    [ $fails -gt 5 ] && exit $rc
    echo "render.py exited with $rc; retry $fails in 30 s" >&2
    sleep 30
  fi
done

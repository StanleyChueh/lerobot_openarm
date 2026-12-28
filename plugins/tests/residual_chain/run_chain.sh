#!/bin/bash
# The whole residual-RL round without a robot: the real residual_run, policy server (your GR00T), robot client and trainer; only the
# arms, the cameras and the person are stand-ins. In a network space of its own, so the robot's CAN bus cannot be reached.
#
#   plugins/tests/residual_chain/run_chain.sh <residual dir, e.g. outputs/residual/battery> [plan ...]
#
# Plans: round (3 runs with help, then training), compare_stopped, compare (4 runs, stopped with q and resumed), trial (takeover.py alone).
# Default: all, about 6 minutes. Needs 20 GB of free RAM (capped at 11), 8 GB of GPU memory. Works on a copy of <residual dir>.
set -e
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); dir=$(realpath "$1"); shift
out=${CHAIN_OUT:-$(mktemp -d)}; mkdir -p "$out"; echo "output: $out"
clean() { env -i HOME="$HOME" PATH="$PATH" HF_HUB_OFFLINE=1 LD_LIBRARY_PATH="${CUDA_LIBS:-/usr/local/cuda/lib64}" REHEARSAL_OUT="$out" "$@"; }
cd "$root"; python=$root/.venv/bin/python
[ -f "$out/images.npy" ] || clean "$python" -W ignore "$here/frames.py" "$out"
[ -d "$out/residual" ] || { mkdir "$out/residual"; cp -r "$dir"/{learner.pt,actor.pt,actor_000_episodes.pt,cache} "$out/residual/"; }
for plan in "${@:-round compare_stopped compare trial}"; do for p in $plan; do
  echo "== $p"
  systemd-run --user --quiet --collect --wait --pipe -p MemoryMax=11G -p MemorySwapMax=0 -p WorkingDirectory="$root" \
    unshare --map-root-user --net bash -c "ip link set lo up; exec env -i HOME=$HOME PATH=$PATH HF_HUB_OFFLINE=1 PYTHONPATH=$here \
      LD_LIBRARY_PATH=${CUDA_LIBS:-/usr/local/cuda/lib64} REHEARSAL_OUT=$out $python $here/drive.py $p $out/residual $out"
  clean "$python" -W ignore "$here/check.py" "$p" "$out/residual" "$out"
done; done

#!/bin/bash
cd /tmp/claude-1000/-home-stanley-Stanley-ws-lerobot-openarm/0aa6c3ee-22f4-4ade-82e2-5815a84aa9cd/scratchpad/margin_sweep/code/research/sim_free_augmentation/sfagen
for m in 20 10 05; do for g in all extra; do
  systemd-run --user --scope -q -p MemoryMax=8G env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2     /home/stanley/Stanley_ws/lerobot_openarm/.venv/bin/python -B -m sfagen generate /tmp/claude-1000/-home-stanley-Stanley-ws-lerobot-openarm/0aa6c3ee-22f4-4ade-82e2-5815a84aa9cd/scratchpad/margin_sweep/cfg/m${m}_${g}.yaml --work-dir /tmp/claude-1000/-home-stanley-Stanley-ws-lerobot-openarm/0aa6c3ee-22f4-4ade-82e2-5815a84aa9cd/scratchpad/margin_sweep/run/m$m/$g --device cuda:1 > /tmp/claude-1000/-home-stanley-Stanley-ws-lerobot-openarm/0aa6c3ee-22f4-4ade-82e2-5815a84aa9cd/scratchpad/margin_sweep/run/m$m/gen_$g.log 2>&1 &
done; done
wait; echo ALLDONE

#!/bin/bash
# E2E-65: generation with R65 render + R65c in-pipeline quality gate (reject-and-replace), sequential tasks.
export QG='{"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}'
cd /home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/r65e2e
for t in "$@"; do bash e2e_task.sh $t >> driver.log 2>&1; echo "$t done $(date +%H:%M)" >> status.txt; done

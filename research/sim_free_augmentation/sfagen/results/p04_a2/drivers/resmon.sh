#!/bin/bash
# P0-4 Amendment 2 resource log (informative): every 5 s, GPU mem/util per GPU + p04gen cgroup CPU (cumulative usec) and RAM.
E=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2
CG=/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/p04a2gen.service
O=$E/resources.csv; [ -f $O ] || echo "unix,gpu0_mem_mib,gpu0_util,gpu1_mem_mib,gpu1_util,cpu_usage_usec,ram_bytes,ram_peak_bytes,sys_mem_used_mib" > $O
while [ -d $CG ]; do
  g=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | tr '\n' ',')
  c=$(awk '/usage_usec/{print $2}' $CG/cpu.stat); m=$(cat $CG/memory.current); p=$(cat $CG/memory.peak)
  s=$(free -m | awk '/Mem:/{print $3}')
  echo "$(date +%s),${g}${c},${m},${p},${s}" >> $O; sleep 5
done

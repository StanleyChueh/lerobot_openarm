#!/bin/bash
# 2 s samples of host memory (cgroup of the named unit), CPU load and per-process GPU memory, until the unit ends.
U=$1; M=$(dirname $0)/monitor; CG=/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/$U.service
while systemctl --user is-active -q $U; do
  echo "$(date +%s) $(cat $CG/memory.current 2>/dev/null) $(cut -d' ' -f1 /proc/loadavg)" >> $M/${U}_host.log
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader >> $M/${U}_gpu.log
  sleep 2
done

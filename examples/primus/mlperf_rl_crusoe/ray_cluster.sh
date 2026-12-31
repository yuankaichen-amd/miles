#!/bin/bash
# One task per node (srun --ntasks-per-node=1): start Ray in the run container. The head is the node given as the
# first argument, else the first node of the job. Pass it: a step's SLURM_JOB_NODELIST is always the job's own.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
HEAD=${1:-$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)}
# Some nodes resolve their own hostname to 127.0.1.1 (/etc/hosts) first; Ray must get a routable address.
node_ip() { getent ahostsv4 $1 | awk '$1 !~ /^127\./{print $1; exit}'; }
HEAD_IP=$(ip_of ${HEAD}); [ -n "${HEAD_IP}" ] || HEAD_IP=$(node_ip ${HEAD})
MY_IP=$(ip_of $(hostname)); [ -n "${MY_IP}" ] || MY_IP=$(node_ip $(hostname))
[ -n "${MY_IP}" ] || MY_IP=$(ip -4 -o addr show ${SOCKET_IFNAME} | awk '{split($4,a,"/"); print a[1]; exit}')
docker exec ${CNAME} bash ${SCRIPTS}/clean_inside.sh
if [ "$(hostname)" = "${HEAD}" ]; then
  docker exec ${CNAME} ray start --head --node-ip-address ${MY_IP} --port 6379 --num-gpus 8 --disable-usage-stats >/dev/null
else
  sleep 20
  docker exec ${CNAME} ray start --address ${HEAD_IP}:6379 --node-ip-address ${MY_IP} --num-gpus 8 --disable-usage-stats >/dev/null
fi
echo "$(hostname) ray up (head ${HEAD})"

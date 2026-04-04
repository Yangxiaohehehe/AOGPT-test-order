#!/usr/bin/env bash
set -u

cd /home/admin/ych/nanogpt_learned_order

watch_random_pid=461319
watch_learned_pid=460369

echo "[$(date '+%F %T')] supervisor started"
echo "[$(date '+%F %T')] watching random pid=${watch_random_pid}, learned pid=${watch_learned_pid}"

while true; do
  random_alive=0
  learned_alive=0
  if kill -0 "${watch_random_pid}" 2>/dev/null; then
    random_alive=1
  fi
  if kill -0 "${watch_learned_pid}" 2>/dev/null; then
    learned_alive=1
  fi

  if [[ "${random_alive}" -eq 0 && "${learned_alive}" -eq 0 ]]; then
    break
  fi

  echo "[$(date '+%F %T')] waiting... random_alive=${random_alive}, learned_alive=${learned_alive}"
  sleep 60
done

ts="$(date +%Y%m%d_%H%M%S)"
echo "[$(date '+%F %T')] detected both runs finished, launching reruns at ${ts}"

random_run_name="wikitext103-random-bs128-rerun-${ts}"
random_out_dir="out-wikitext103-random-bs128-rerun-${ts}"
random_log="exp_logs/random_bs128_gpu0_rerun_${ts}.log"

learned_run_name="wikitext103-learned-bs128-warmup300-rerun-${ts}"
learned_out_dir="out-wikitext103-learned-bs128-warmup300-rerun-${ts}"
learned_log="exp_logs/learned_bs128_gpu1_warmup300_rerun_${ts}.log"

CUDA_VISIBLE_DEVICES=0 nohup python train.py config/WikiText103/random.py \
  --wandb_run_name="${random_run_name}" \
  --out_dir="${random_out_dir}" \
  > "${random_log}" 2>&1 &
random_pid=$!

CUDA_VISIBLE_DEVICES=1 nohup python train.py config/WikiText103/learned.py \
  --wandb_run_name="${learned_run_name}" \
  --out_dir="${learned_out_dir}" \
  > "${learned_log}" 2>&1 &
learned_pid=$!

echo "[$(date '+%F %T')] reruns launched: random_pid=${random_pid}, learned_pid=${learned_pid}"
echo "[$(date '+%F %T')] random_log=${random_log}"
echo "[$(date '+%F %T')] learned_log=${learned_log}"

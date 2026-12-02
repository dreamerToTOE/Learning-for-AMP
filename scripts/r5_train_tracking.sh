#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
  echo "Usage: $0 single|multi DATASET RUN_DIR NUM_ENVS ENVIRONMENT_STEPS" >&2
  exit 2
fi

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
r2=$(realpath "$project/../r2")
r5=$(realpath "$project/../r5")
upstream="$r2/upstream/MimicKit"
mode=$1
dataset=$(realpath -e "$2")
run=$(realpath -m "$3")
envs=$4
steps=$5
if [[ $dataset != "$r5/"* || $run != "$r5/"* ]]; then
  echo "Dataset and run must be under ../r5" >&2
  exit 2
fi

mkdir -p -- "$(dirname -- "$run")"
mkdir -- "$run"
snapshot() {
  TZ=Asia/Seoul date -Is
  nvidia-smi --id=0 --query-gpu=index,name,uuid,driver_version,memory.total,memory.used,memory.free,utilization.gpu --format=csv
  nvidia-smi --id=0 --query-compute-apps=pid,process_name,used_memory --format=csv
}
snapshot > "$run/gpu_before.txt"
read -r free_mib < <(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
if [[ ! $free_mib =~ ^[0-9]+$ ]] || (( free_mib < 5500 )); then
  echo "Training gate closed. Free memory: $free_mib MiB. Required: 5500 MiB." >&2
  printf 'blocked_gpu_memory\n' > "$run/status.txt"
  exit 75
fi
gpu_uuid=$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)

printf '%q ' bash "$project/scripts/r5_train_tracking.sh" "$@" > "$run/command.txt"
printf '\n' >> "$run/command.txt"
git -C "$project" rev-parse HEAD > "$run/project_commit.txt"
git -C "$upstream" rev-parse HEAD > "$run/upstream_commit.txt"
git -C "$upstream" diff > "$run/upstream.patch"
nvidia-smi --id=0 --query-gpu=timestamp,memory.used,memory.free,utilization.gpu --format=csv,nounits \
  --loop-ms=500 > "$run/gpu.csv" 2>&1 &
sampler_pid=$!
trap 'kill "$sampler_pid" 2>/dev/null || true' EXIT

cd "$upstream"
status=0
/usr/bin/time -f '%e' -o "$run/wall_seconds.txt" timeout --kill-after=10s 30m \
  env -u PYTHONHOME PYTHONPATH="$upstream/mimickit" PYTHONDONTWRITEBYTECODE=1 \
  XDG_CACHE_HOME="$r5/cache" WARP_CACHE_PATH="$r5/cache/warp" CUDA_CACHE_PATH="$r5/cache/cuda" \
  CUDA_VISIBLE_DEVICES="$gpu_uuid" \
  PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1 \
  "$r2/mimickit-venv/bin/python" "$project/scripts/r5_train_tracking.py" \
  --dataset "$dataset" --mode "$mode" --output "$run" --envs "$envs" --steps "$steps" \
  > "$run/stdout.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$run/exit_code.txt"
snapshot > "$run/gpu_after.txt"
if (( status == 0 )); then
  sha256sum "$run/model.pt" > "$run/model.sha256"
fi
exit "$status"

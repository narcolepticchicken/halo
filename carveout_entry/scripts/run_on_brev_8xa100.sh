#!/usr/bin/env bash
# End-to-End 8x A100-80GB Parallel Runner on Brev (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).
# Uses `/data` (478 GB NVMe) for HF_HOME, TMPDIR, checkpoints, and scratch; `--shm-size=128g`.
# Partitions 8 x A100-80GB simultaneously:
#   - GPUs 0,1,2,3 -> Stage A + Stage B (RealWeb v2, ContractNLI, val/test k=2 blind router, 96 companies)
#   - GPUs 4,5     -> Stage D (Multi-turn Ministral-3-8B Tekken [TOOL_CALLS] rebuild + 0.5x/1.0x val + 3-seed test)
#   - GPUs 6,7     -> Stage C (Round-3 v21 EXIT/TIER_GATED trajectory collection + r=16 reinforce DAPO + val/test)
set -euo pipefail

INSTANCE_NAME="${1:-carveout-8xa100}"
HALO_IMAGE="public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BREV_BIN="${BREV_BIN:-$(command -v brev || echo "$HOME/.local/bin/brev")}"

echo "[1/5] Running local outbound security audit..."
PYTHONPATH="$REPO_ROOT" python3 "$REPO_ROOT/scripts/outbound_security_audit.py"

echo "[2/5] Preparing /data (478G) and verifying 8x A100-80GB on ${INSTANCE_NAME}..."
if ! grep -q "Host ${INSTANCE_NAME}" "$HOME/.ssh/config" 2>/dev/null; then
  "$BREV_BIN" refresh
fi
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$INSTANCE_NAME" \
  "sudo chown -R \$(id -un):\$(id -gn) /data && mkdir -p /data/carveout_sync /data/carveout_work/ab/company_bundles_96 /data/carveout_work/c /data/carveout_work/d /data/hf_cache /data/tmp /data/mirror && nvidia-smi --query-gpu=index,name,memory.total --format=csv && df -h / /data"

echo "[3/5] Pulling ${HALO_IMAGE} and syncing secret-free CARVEOUT workspace in parallel..."
ssh "$INSTANCE_NAME" "docker pull ${HALO_IMAGE}" &
PULL_PID=$!

rsync -az --delete \
  --exclude='.env' \
  --exclude='.git' \
  --exclude='halo-upstream' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='*.pyc' \
  "$REPO_ROOT/" "${INSTANCE_NAME}:/data/carveout_sync/"

if [ -d "/tmp/carveout_company_bundles_96" ]; then
  rsync -az "/tmp/carveout_company_bundles_96/" "${INSTANCE_NAME}:/data/carveout_work/ab/company_bundles_96/"
fi

wait "$PULL_PID"

echo "[4/5] Starting halo_runner container (--shm-size=128g, -v /data:/data) & running SM80 kernel smoke check..."
ssh "$INSTANCE_NAME" "sudo sed -i 's/^mode = .*/mode = \"legacy\"/' /etc/nvidia-container-runtime/config.toml && docker rm -f halo_runner 2>/dev/null || true && docker run -d --name halo_runner --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all --ipc=host --shm-size=128g -v /data:/data -v /data/carveout_sync:/carveout -e HF_HOME=/data/hf_cache -e TMPDIR=/data/tmp -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -w /carveout ${HALO_IMAGE} sleep infinity"
ssh "$INSTANCE_NAME" "mkdir -p /data/bin && cp /usr/local/cuda*/bin/ptxas /data/bin/ptxas 2>/dev/null || true"
ssh "$INSTANCE_NAME" "docker exec halo_runner bash -lc 'python -c \"import torch; assert torch.cuda.is_available()\" 2>/dev/null || (uv pip install --system --reinstall-package torch --reinstall-package torchvision --reinstall-package triton --index-url https://download.pytorch.org/whl/cu126 \"torch==2.11.0\" \"torchvision==0.26.0\" && uv pip uninstall --system causal-conv1d flash-attn flash-attn-4 || true && [ -f /data/bin/ptxas ] && cp /data/bin/ptxas /usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/bin/ptxas)'"

ssh "$INSTANCE_NAME" "docker exec halo_runner python -c '
import torch, torch.nn.functional as F
from halo.hardware import supports_grouped_mm
print(\"GPUs:\", torch.cuda.device_count(), torch.cuda.get_device_name(0), \"cap=\", torch.cuda.get_device_capability(0), \"grouped_mm=\", supports_grouped_mm())
q = torch.randn(2, 4, 32, 64, device=\"cuda:0\", dtype=torch.bfloat16, requires_grad=True)
out = F.scaled_dot_product_attention(q, q, q)
out.sum().backward()
print(\"SM80 SDPA fwd+bwd OK:\", tuple(out.shape), q.grad is not None)
'"

echo "[5/5] Pre-caching Inkling-2-Mini & Ministral-3-8B to /data/hf_cache, then launching all 8 GPUs..."
ssh "$INSTANCE_NAME" "docker exec halo_runner python -c '
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
with ThreadPoolExecutor(max_workers=2) as pool:
    f1 = pool.submit(snapshot_download, \"thinkingmachines/Inkling-2-Mini\")
    f2 = pool.submit(snapshot_download, \"mistralai/Ministral-3-8B-Instruct-2512-BF16\")
    print(\"Cached Inkling-2-Mini:\", f1.result(), flush=True)
    print(\"Cached Ministral-3-8B:\", f2.result(), flush=True)
'"

ssh "$INSTANCE_NAME" "docker exec -d halo_runner bash -lc 'TRITON_PTXAS_PATH=/data/bin/ptxas CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 python scripts/run_full_eval_gpu_suite.py --stages=A,B --no-live-scrape --work-dir=/data/carveout_work/ab --sync-dir=/data/mirror > /data/carveout_work/stage_ab.log 2>&1'"
ssh "$INSTANCE_NAME" "docker exec -d halo_runner bash -lc 'TRITON_PTXAS_PATH=/data/bin/ptxas CUDA_VISIBLE_DEVICES=4,5 HF_HUB_OFFLINE=1 python scripts/run_full_eval_gpu_suite.py --stages=D --work-dir=/data/carveout_work/d --sync-dir=/data/mirror > /data/carveout_work/stage_d.log 2>&1'"
ssh "$INSTANCE_NAME" "docker exec -d halo_runner bash -lc 'TRITON_PTXAS_PATH=/data/bin/ptxas CUDA_VISIBLE_DEVICES=6,7 HF_HUB_OFFLINE=1 python scripts/run_full_eval_gpu_suite.py --stages=C --work-dir=/data/carveout_work/c --sync-dir=/data/mirror > /data/carveout_work/stage_c.log 2>&1'"

echo "[ALL 8 GPUS LAUNCHED] Logs at /data/carveout_work/stage_{ab,d,c}.log; incremental artifacts mirrored in /data/mirror"

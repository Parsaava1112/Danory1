#!/usr/bin/env bash
set -Eeuo pipefail

# Run from the cloned repository root:
#   sudo bash deployer/install_models.sh

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run with sudo: sudo bash deployer/install_models.sh" >&2
  exit 1
fi

ROOT="/opt/danory-local"
MODEL_DIR="${ROOT}/models"
LLAMA_DIR="${ROOT}/llama.cpp"
SERVICE_USER="danory"
# Public GitHub Release containing model files. Override these variables if needed.
MODELS_REPO="${DANORY_MODELS_REPO:-${GITHUB_REPOSITORY:-}}"
MODELS_TAG="${DANORY_MODELS_TAG:-danory-models-v1}"

if [[ -z "${MODELS_REPO}" ]]; then
  echo "Set DANORY_MODELS_REPO=OWNER/REPOSITORY before running this installer." >&2
  echo "Example: sudo DANORY_MODELS_REPO=owner/danory-ai bash deployer/install_models.sh" >&2
  exit 1
fi

RELEASE_BASE="https://github.com/${MODELS_REPO}/releases/download/${MODELS_TAG}"

if [[ ! -f /etc/os-release ]]; then
  echo "Unsupported Linux distribution: /etc/os-release not found" >&2
  exit 1
fi
. /etc/os-release
if [[ "${ID}" != "ubuntu" && "${ID}" != "debian" ]]; then
  echo "This installer currently supports Ubuntu and Debian." >&2
  exit 1
fi

echo "[1/7] Installing build and runtime dependencies..."
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  git git-lfs curl ca-certificates cmake build-essential pkg-config \
  libopenblas-dev python3 python3-venv python3-pip

if ! id "${SERVICE_USER}" >/dev/null 2>&1; then
  useradd --system --create-home --home-dir "${ROOT}" --shell /usr/sbin/nologin "${SERVICE_USER}"
fi
mkdir -p "${MODEL_DIR}/qwen3" "${MODEL_DIR}/e5-small" "${MODEL_DIR}/reranker"
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${ROOT}"

echo "[2/7] Building llama.cpp for CPU (two build jobs to limit RAM use)..."
if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
else
  git -C "${LLAMA_DIR}" pull --ff-only
fi
cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=OpenBLAS
cmake --build "${LLAMA_DIR}/build" --config Release -j2 --target llama-server

echo "[3/7] Downloading model bundle from GitHub Release ${MODELS_REPO}@${MODELS_TAG}..."
QWEN_DOWNLOAD="${MODEL_DIR}/Qwen3-1.7B-Q4_K_M.gguf"
E5_ARCHIVE="${MODEL_DIR}/e5-small.tar.gz"
RERANK_DOWNLOAD="${MODEL_DIR}/multilingual-reranker-small-v1.2-Q8_0.gguf"
QWEN_FILE="${MODEL_DIR}/qwen3/Qwen3-1.7B-Q4_K_M.gguf"
RERANK_FILE="${MODEL_DIR}/reranker/multilingual-reranker-small-v1.2-Q8_0.gguf"
CHECKSUM_FILE="${MODEL_DIR}/SHA256SUMS"

# Resume interrupted downloads. All model bytes are served by GitHub Releases,
# not downloaded directly from Hugging Face by the user's server.
curl -fL --retry 8 --retry-delay 3 -C - "${RELEASE_BASE}/Qwen3-1.7B-Q4_K_M.gguf" -o "${QWEN_DOWNLOAD}"
curl -fL --retry 8 --retry-delay 3 -C - "${RELEASE_BASE}/e5-small.tar.gz" -o "${E5_ARCHIVE}"
curl -fL --retry 8 --retry-delay 3 -C - "${RELEASE_BASE}/multilingual-reranker-small-v1.2-Q8_0.gguf" -o "${RERANK_DOWNLOAD}"
curl -fL --retry 8 --retry-delay 3 "${RELEASE_BASE}/SHA256SUMS" -o "${CHECKSUM_FILE}"

# Verify every downloaded asset before extracting or starting any service.
(
  cd "${MODEL_DIR}"
  sha256sum -c SHA256SUMS
)

mv "${QWEN_DOWNLOAD}" "${QWEN_FILE}"
mv "${RERANK_DOWNLOAD}" "${RERANK_FILE}"
echo "[4/7] Extracting multilingual E5-small embedding model..."
tar -xzf "${E5_ARCHIVE}" -C "${MODEL_DIR}/e5-small"
rm -f "${E5_ARCHIVE}"

echo "[6/7] Installing systemd services..."
cat > /etc/systemd/system/danory-local-llm.service <<EOF
[Unit]
Description=Danory Local Qwen3 Chat Model
After=network.target

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_USER}
WorkingDirectory=${ROOT}
ExecStart=${LLAMA_DIR}/build/bin/llama-server --model ${QWEN_FILE} --alias danory-qwen3-1.7b --host 127.0.0.1 --port 8088 --ctx-size 4096 --threads 4 --parallel 1 --n-gpu-layers 0
Restart=on-failure
RestartSec=5
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
EOF

cat > /etc/systemd/system/danory-local-reranker.service <<EOF
[Unit]
Description=Danory Local Multilingual Reranker
After=network.target

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_USER}
WorkingDirectory=${ROOT}
ExecStart=${LLAMA_DIR}/build/bin/llama-server --model ${RERANK_FILE} --reranking --host 127.0.0.1 --port 8089 --ctx-size 2048 --threads 2 --parallel 1 --n-gpu-layers 0
Restart=on-failure
RestartSec=5
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
EOF

chown -R "${SERVICE_USER}:${SERVICE_USER}" "${ROOT}"
systemctl daemon-reload
systemctl enable --now danory-local-llm.service
systemctl enable --now danory-local-reranker.service

echo "[7/7] Checking local model API..."
for attempt in $(seq 1 30); do
  if curl -fsS https://danory.ir/health >/dev/null; then
    break
  fi
  sleep 2
done
curl -fsS https://danory.ir/health >/dev/null

echo
echo "Danory local model services installed."
echo "Chat model:    https://danory.ir/v1"
echo "Reranker:      https://danory.ir"
echo "Embedding:     ${MODEL_DIR}/e5-small (downloaded; not yet wired into chat retrieval)"
echo "Model source:  ${MODELS_REPO} release ${MODELS_TAG}"
echo "Logs:          journalctl -u danory-local-llm -f"
echo "Reranker logs: journalctl -u danory-local-reranker -f"

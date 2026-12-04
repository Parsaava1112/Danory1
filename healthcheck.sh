#!/usr/bin/env bash
set -euo pipefail
echo "== Chat model =="
curl -fsS https://danory.ir/health || true
echo
echo "== Chat models =="
curl -fsS https://danory.ir/v1/models || true
echo
echo "== Reranker service =="
curl -fsS https://danory.ir/health || true
echo

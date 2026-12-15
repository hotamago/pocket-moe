#!/usr/bin/env bash
# Điểm vào của container: chạy scripts/run.sh với config.env được gắn vào /config/config.env.
#
# Trong container, mạng và đường dẫn là cố định nên được ghi đè sau config của người dùng:
#   HOST=0.0.0.0, PORT=8080 (compose.yaml publish ra máy chủ theo BIND / PUBLIC_PORT),
#   MODELS_DIR=/models (thư mục model gắn vào), BIN_DIR=bin (llama.cpp trong image).
# Mọi khoá khác (QUANT, CTX, KV_TYPE, CPU_MOE_LAYERS, MOE_CACHE_MIB, API_KEY...) lấy từ config.env.
# Tham số của container (command:) đi tiếp vào llama-server, như "bash scripts/run.sh -- <cờ>".
set -euo pipefail
src="${POCKET_MOE_CONFIG:-/config/config.env}"
eff="$(mktemp /tmp/config.XXXXXX.env)"
chmod 600 "$eff"
if [ -f "$src" ]; then
    cat "$src" > "$eff"
else
    echo "[entrypoint] không thấy $src: dùng config.example.env" >&2
fi
printf '\nHOST=0.0.0.0\nPORT=8080\nMODELS_DIR=/models\nBIN_DIR=bin\n' >> "$eff"
exec bash /app/scripts/run.sh --config "$eff" -- "$@"

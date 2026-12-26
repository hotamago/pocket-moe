#!/usr/bin/env bash
# Chạy llama-server (và proxy omp nếu PROXY=1) theo config.env.
#
#   bash scripts/run.sh                       # dùng config.env (hoặc config.example.env nếu chưa có)
#   bash scripts/run.sh --config my.env       # file config khác
#   bash scripts/run.sh --model openuncensored   # profile: dùng config.openuncensored.env (mỗi model một file config)
#   bash scripts/run.sh -- --verbose          # cờ llama-server thêm, sau dấu --
#   bash scripts/run.sh --print-cmd           # chỉ in lệnh llama-server, mỗi dòng một tham số
#
# Ctrl+C (hoặc systemd stop) dừng cả server lẫn proxy.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

cfg="" print_cmd=0
while [ $# -gt 0 ]; do
    case "$1" in
        --config) [ $# -ge 2 ] || die "--config cần đường dẫn"; cfg="$2"; shift 2 ;;
        --model) [ $# -ge 2 ] || die "--model cần tên profile"; cfg="$(profile_config "$2")"; shift 2 ;;
        --model=*) cfg="$(profile_config "${1#--model=}")"; shift ;;
        --print-cmd) print_cmd=1; shift ;;
        --) shift; break ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        *) die "tham số lạ: $1 (cờ llama-server đặt sau --)" ;;
    esac
done

load_config "$cfg"
build_server_args "$@"
BIN="$(server_bin)"
if [ "$print_cmd" = 1 ]; then printf '%s\n' "$BIN" "${SERVER_ARGS[@]}"; exit 0; fi

cd "$Q4_ROOT"
[ -x "$BIN" ] || [ -f "$BIN" ] || die "thiếu $BIN — chạy: bash scripts/download.sh"
for i in "${!SERVER_ARGS[@]}"; do
    case "${SERVER_ARGS[$i]}" in -m|--mmproj|--lora|--spec-draft-model)
        f="${SERVER_ARGS[$((i + 1))]}"
        if [ ! -f "$f" ]; then
            case "$f" in */mmproj-quant/*) die "thiếu $f — chạy: bash tools/quantize_mmproj.sh $CFG_MMPROJ_QUANT" ;; esac
            die "thiếu $f — chạy: bash scripts/download.sh"
        fi ;;
    esac
done
if [ "$CFG_PROXY" = 1 ]; then ports="$CFG_PORT $CFG_INTERNAL_PORT"; else ports="$CFG_PORT"; fi
for p in $ports; do port_busy "$p" && die "cổng $p đang có tiến trình khác nghe"; done
if ! is_loopback "$CFG_HOST" && [ -z "$CFG_API_KEY" ]; then
    echo "[CẢNH BÁO] HOST=$CFG_HOST mở ra mạng mà không có API_KEY: ai vào được cổng $CFG_PORT cũng dùng được model." >&2
fi
if [ "$CFG_PROXY" = 1 ]; then PY="$(python_cmd)" || die "PROXY=1 cần Python >= 3.8 (đặt PYTHON trong config.env)"; fi

server_port="$CFG_PORT"; [ "$CFG_PROXY" = 1 ] && server_port="$CFG_INTERNAL_PORT"
echo "=== Qwen4-35B-A3B-Uncensored ($CFG_MODEL $CFG_QUANT) | config: $CONFIG_FILE"
echo "    llama-server 127.0.0.1:$server_port  alias=$CFG_ALIAS  ctx=$CFG_CTX  cpu-moe=$CFG_CPU_MOE_LAYERS  cache=${CFG_MOE_CACHE_MIB}MiB  mtp=$CFG_MTP_N_MAX"
[ "$CFG_PROXY" = 1 ] && echo "    proxy $CFG_HOST:$CFG_PORT -> 127.0.0.1:$CFG_INTERNAL_PORT"

if [ "$(q4_os)" = linux ]; then
    BIN_ABS="$(cd "$(dirname "$BIN")" && pwd)"
    export LD_LIBRARY_PATH="$BIN_ABS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

SERVER_PID="" PROXY_PID=""
cleanup() {
    trap - EXIT INT TERM
    [ -n "$PROXY_PID" ] && kill "$PROXY_PID" 2>/dev/null || true
    [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Khoá và cờ CUDA UVM đi qua biến môi trường của riêng tiến trình server, không nằm trên dòng lệnh.
env_vars=()
if [ -n "$CFG_API_KEY" ]; then env_vars+=("LLAMA_API_KEY=$CFG_API_KEY"); fi
if [ "$CFG_CUDA_UNIFIED_MEMORY" = 1 ]; then env_vars+=("GGML_CUDA_ENABLE_UNIFIED_MEMORY=1"); fi
if [ "${#env_vars[@]}" -gt 0 ]; then
    env "${env_vars[@]}" "$BIN" "${SERVER_ARGS[@]}" &
else
    "$BIN" "${SERVER_ARGS[@]}" &
fi
SERVER_PID=$!

echo "[run] đang nạp model..."
for _ in $(seq 1 900); do
    kill -0 "$SERVER_PID" 2>/dev/null || { wait "$SERVER_PID" || true; die "llama-server thoát khi đang nạp (xem log ở trên)"; }
    if health_ok "$server_port"; then break; fi
    sleep 1
done
health_ok "$server_port" || die "hết giờ chờ llama-server"
echo "[run] llama-server sẵn sàng"

if [ "$CFG_PROXY" = 1 ]; then
    OMP_PROXY_HOST="$CFG_HOST" OMP_PROXY_PORT="$CFG_PORT" OMP_UPSTREAM_HOST=127.0.0.1 OMP_UPSTREAM_PORT="$CFG_INTERNAL_PORT" \
        "$PY" "$Q4_ROOT/scripts/omp_vision_proxy.py" &
    PROXY_PID=$!
    set +e; wait -n "$SERVER_PID" "$PROXY_PID"; status=$?; set -e
    echo "[run] một tiến trình đã dừng (mã $status), dừng nốt phần còn lại" >&2
    exit "$status"
fi
set +e; wait "$SERVER_PID"; exit $?

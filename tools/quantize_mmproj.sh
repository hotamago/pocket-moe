#!/usr/bin/env bash
# Sinh mmproj quant cục bộ từ file F16 trong scripts/models.tsv. llama-quantize không hỗ trợ K-quant cho clip:
# dùng Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0. Kết quả: models/mmproj-quant/<tên mmproj bỏ .gguf>-<QUANT>.gguf
# Bật bằng MMPROJ_QUANT=<QUANT> trong config (thêm MMPROJ_OFFLOAD=1 để chạy bộ mã hoá ảnh trên GPU).
#
#   bash tools/quantize_mmproj.sh                     # Q4_1 cho model trong config.env
#   bash tools/quantize_mmproj.sh Q8_0                # quant khác
#   bash tools/quantize_mmproj.sh --model museglimmer Q4_1
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

cfg="" quant="Q4_1"
while [ $# -gt 0 ]; do
    case "$1" in
        --config) cfg="$2"; shift 2 ;;
        --model) [ $# -ge 2 ] || die "--model cần tên profile"; cfg="$(profile_config "$2")"; shift 2 ;;
        --model=*) cfg="$(profile_config "${1#--model=}")"; shift ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        -*) die "tham số lạ: $1" ;;
        *) quant="$1"; shift ;;
    esac
done
case "$quant" in Q4_0|Q4_1|Q5_0|Q5_1|Q8_0) ;; *) die "quant không hỗ trợ cho clip: $quant (Q4_0|Q4_1|Q5_0|Q5_1|Q8_0)" ;; esac
load_config "$cfg"
mf="$(model_file mmproj)"
[ -n "$mf" ] || die "MODEL=$CFG_MODEL không có mmproj trong scripts/models.tsv"
src="$(join_path "$CFG_MODELS_DIR" "$mf")"
[ -f "$src" ] || die "không thấy $src — chạy: bash scripts/download.sh --models-only"
out="mmproj-quant/${mf%.gguf}-$quant.gguf"
dst="$(join_path "$CFG_MODELS_DIR" "$out")"
mkdir -p "$(dirname "$dst")"
exe=""
[ "$(q4_os)" = windows ] && exe=".exe"
bin="$(join_path "$CFG_BIN_DIR" "llama-quantize$exe")"
[ -x "$bin" ] || die "không thấy $bin — chạy: bash scripts/download.sh --bin-only"
echo "[quantize] $src -> $dst ($quant)"
"$bin" "$src" "$dst" "$quant"
echo "[xong] $dst"
echo "[dùng] đặt MMPROJ_QUANT=$quant trong config (và MMPROJ_OFFLOAD=1 nếu muốn chạy trên GPU)"

#!/usr/bin/env bash
# Tải llama.cpp (bản build cố định) và model Qwen4-35B-A3B-Uncensored theo config.env.
# Linux: bash thường. Windows: Git Bash.
#
#   bash scripts/download.sh                      # binary + quant trong config + mmproj/LoRA nếu bật
#   bash scripts/download.sh --quant IQ4_XS       # quant khác config
#   bash scripts/download.sh --bin-only | --models-only
#   bash scripts/download.sh --backend cuda-12.8  # bỏ qua tự dò
#   bash scripts/download.sh --dry-run            # chỉ in sẽ tải gì
#
# An toàn: chỉ theo redirect tới host đã biết của Hugging Face / GitHub, tải tiếp khi đứt,
# kiểm SHA-256 từng file theo scripts/models.tsv và scripts/llama-assets.tsv,
# kiểm đường dẫn trong file nén trước khi giải nén.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

cfg="" quant="" backend="" os_name="" cuda_ver="" want_bin=1 want_models=1 dry=0
while [ $# -gt 0 ]; do
    case "$1" in
        --config) cfg="$2"; shift 2 ;;
        --quant) quant="$2"; shift 2 ;;
        --backend) backend="$2"; shift 2 ;;
        --os) os_name="$2"; shift 2 ;;
        --cuda-version) cuda_ver="$2"; shift 2 ;;
        --bin-only) want_models=0; shift ;;
        --models-only) want_bin=0; shift ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) die "tham số lạ: $1" ;;
    esac
done

load_config "$cfg"
quant="${quant:-$CFG_QUANT}"
model_file "$quant" >/dev/null || die "QUANT lạ: $quant (xem scripts/models.tsv)"
os_name="${os_name:-$(q4_os)}"
case "$os_name" in linux|windows) ;; *) die "hệ điều hành chưa hỗ trợ: $os_name" ;; esac
backend="${backend:-$CFG_LLAMA_BACKEND}"

# ver_ge A B: phiên bản A >= B (dạng X.Y)
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" = "$2" ]; }

detect_cuda_version() {
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    # Driver mới in "CUDA UMD Version: X.Y", driver cũ in "CUDA Version: X.Y"
    nvidia-smi 2>/dev/null | sed -nE 's/.*CUDA (UMD )?Version: *([0-9]+\.[0-9]+).*/\2/p' | head -n 1
}

if [ "$backend" = auto ]; then
    [ -n "$cuda_ver" ] || cuda_ver="$(detect_cuda_version || true)"
    [ -n "$cuda_ver" ] || die "không dò được GPU NVIDIA (nvidia-smi). Đặt LLAMA_BACKEND=vulkan hoặc cpu trong config.env (chưa được kiểm với repo này)."
    if [ "$os_name" = linux ]; then
        if ver_ge "$cuda_ver" 13.5; then backend=cuda-13.5; elif ver_ge "$cuda_ver" 12.8; then backend=cuda-12.8
        else die "driver chỉ hỗ trợ CUDA $cuda_ver; bản build cần >= 12.8. Nâng driver NVIDIA."; fi
    else
        if ver_ge "$cuda_ver" 13.5; then backend=cuda-13.5; elif ver_ge "$cuda_ver" 12.4; then backend=cuda-12.4
        else die "driver chỉ hỗ trợ CUDA $cuda_ver; bản build cần >= 12.4. Nâng driver NVIDIA."; fi
    fi
fi
assets="$(awk -F'\t' -v o="$os_name" -v b="$backend" '$0 !~ /^#/ && $1 == o && $2 == b { print $3 "\t" $5 }' "$Q4_ROOT/scripts/llama-assets.tsv")"
[ -n "$assets" ] || die "không có bản build '$backend' cho $os_name (xem scripts/llama-assets.tsv)"

model_list() {
    awk -F'\t' -v k="$1" '$0 !~ /^#/ && $1 == k { print $2 "\t" $4 }' "$Q4_ROOT/scripts/models.tsv"
}
models="$(model_list "$quant")"
if [ "$CFG_MMPROJ" = 1 ]; then models="$models"$'\n'"$(model_list mmproj-F16)"; fi
if [ "$CFG_LORA" = 1 ]; then models="$models"$'\n'"$(model_list lora-repair)"; fi

abs_dir() { case "$1" in /*|[A-Za-z]:[\\/]*) echo "$1" ;; *) echo "$Q4_ROOT/$1" ;; esac; }
DL="$Q4_ROOT/downloads"
MODELS="$(abs_dir "$CFG_MODELS_DIR")"
BINDIR="$(abs_dir "$CFG_BIN_DIR")"
GH="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG"
HF="https://huggingface.co/$HF_REPO/resolve/$HF_REV"
UA="generic-client"

echo "os=$os_name backend=$backend quant=$quant mmproj=$CFG_MMPROJ lora=$CFG_LORA"
if [ "$dry" = 1 ]; then
    if [ "$want_bin" = 1 ]; then
        while IFS=$'\t' read -r f _; do echo "fetch $GH/$f -> downloads/$f"; done <<< "$assets"
        echo "install -> $CFG_BIN_DIR"
    fi
    if [ "$want_models" = 1 ]; then
        while IFS=$'\t' read -r f _; do if [ -n "$f" ]; then echo "fetch $HF/$f -> $CFG_MODELS_DIR/$f"; fi; done <<< "$models"
    fi
    exit 0
fi

ok_host() {
    case "$1" in
        huggingface.co|*.huggingface.co|*.hf.co|github.com|objects.githubusercontent.com|release-assets.githubusercontent.com) return 0 ;;
        *) return 1 ;;
    esac
}

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

# fetch URL DEST SHA256
fetch() {
    local url="$1" dest="$2" sha="$3" try hop loc next host
    if [ -f "$dest" ] && [ "$(sha_of "$dest")" = "$sha" ]; then echo "[có sẵn] $(basename "$dest")"; return 0; fi
    rm -f "$dest"
    for try in 1 2 3 4 5 6 7 8; do
        loc="$url"
        for hop in 1 2 3 4; do
            next="$(curl -sS -o /dev/null -w '%{redirect_url}' -I -A "$UA" "$loc" || true)"
            [ -z "$next" ] && break
            host="$(printf '%s' "$next" | sed -E 's#^https://([^/:?]+).*#\1#')"
            if [[ "$next" != https://* ]] || ! ok_host "$host"; then echo "[DỪNG] redirect tới host lạ: $host" >&2; return 1; fi
            loc="$next"
        done
        echo "[tải] $(basename "$dest") (lần $try)"
        if curl -sS -f -C - -A "$UA" --proto =https --retry 3 --retry-delay 5 -o "$dest.part" "$loc"; then break; fi
        sleep 10
    done
    [ -f "$dest.part" ] || { echo "[LỖI] không tải được $(basename "$dest")" >&2; return 1; }
    local got; got="$(sha_of "$dest.part")"
    if [ "$got" != "$sha" ]; then
        rm -f "$dest.part"
        echo "[LỖI] sai SHA-256 $(basename "$dest"): $got (đã xoá bản tải)" >&2; return 1
    fi
    mv -f "$dest.part" "$dest"
    echo "[xong] $(basename "$dest") sha256 khớp"
}

# Kiểm danh sách file trong gói: không có đường dẫn tuyệt đối, không có "..", symlink chỉ trỏ trong cùng thư mục.
check_archive() {
    local a="$1" names
    case "$a" in
        *.zip) names="$(unzip -Z1 "$a")" ;;
        *.tar.gz)
            names="$(tar -tzf "$a")"
            if tar -tzvf "$a" | grep -E '^l' | sed -E 's/.* -> //' | grep -qE '/'; then
                echo "[DỪNG] $a có symlink trỏ ra ngoài thư mục của nó" >&2; return 1
            fi ;;
        *) echo "[DỪNG] không biết giải nén $a" >&2; return 1 ;;
    esac
    if printf '%s\n' "$names" | grep -qE '^/|^[A-Za-z]:|(^|/|\\)\.\.(/|\\|$)'; then
        echo "[DỪNG] $a chứa đường dẫn nguy hiểm" >&2; return 1
    fi
}

install_bin() {
    local stamp="$LLAMA_TAG $os_name $backend" tmp a root top
    if [ -f "$BINDIR/.installed" ] && [ "$(cat "$BINDIR/.installed")" = "$stamp" ]; then
        echo "[có sẵn] $CFG_BIN_DIR ($stamp)"; return 0
    fi
    tmp="$DL/extract.$$"; rm -rf "$tmp"; mkdir -p "$BINDIR"
    while IFS=$'\t' read -r a _; do
        check_archive "$DL/$a"
        mkdir -p "$tmp"
        case "$a" in
            *.zip) unzip -q -o "$DL/$a" -d "$tmp" ;;
            *.tar.gz) tar -xzf "$DL/$a" -C "$tmp" --no-same-owner ;;
        esac
        # Gói Linux có một thư mục gốc, gói Windows để file ngay ở gốc
        root="$tmp"
        top="$(find "$tmp" -mindepth 1 -maxdepth 1)"
        if [ "$(printf '%s\n' "$top" | wc -l)" = 1 ] && [ -d "$top" ]; then root="$top"; fi
        cp -a "$root"/. "$BINDIR"/
        rm -rf "$tmp"
    done <<< "$assets"
    local exe=""; [ "$os_name" = windows ] && exe=".exe"
    [ -f "$BINDIR/llama-server$exe" ] || die "gói không có llama-server$exe"
    echo "$stamp" > "$BINDIR/.installed"
    echo "[xong] cài llama.cpp $stamp vào $CFG_BIN_DIR"
}

need_space() {
    local dir="$1" list="$2" need=0 f size avail
    while IFS=$'\t' read -r f _; do
        [ -n "$f" ] || continue
        [ -f "$dir/$f" ] && continue
        size="$(awk -F'\t' -v f="$f" '$2 == f { print $3; exit }' "$Q4_ROOT/scripts/models.tsv")"
        need=$((need + ${size:-0}))
    done <<< "$list"
    avail=$(( $(df -Pk "$dir" | awk 'NR == 2 { print $4 }') * 1024 ))
    if [ "$need" -gt "$avail" ]; then
        die "cần $((need / 1073741824)) GiB trống ở $dir, chỉ còn $((avail / 1073741824)) GiB"
    fi
}

mkdir -p "$DL" "$MODELS"
if [ "$want_bin" = 1 ]; then
    while IFS=$'\t' read -r f sha; do fetch "$GH/$f" "$DL/$f" "$sha"; done <<< "$assets"
    install_bin
fi
if [ "$want_models" = 1 ]; then
    need_space "$MODELS" "$models"
    while IFS=$'\t' read -r f sha; do if [ -n "$f" ]; then fetch "$HF/$f" "$MODELS/$f" "$sha"; fi; done <<< "$models"
fi
echo "TẤT CẢ ĐÃ XONG"

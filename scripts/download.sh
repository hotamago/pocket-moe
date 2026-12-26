#!/usr/bin/env bash
# Tải llama.cpp (bản build cố định) và model Qwen4-35B-A3B-Uncensored theo config.env.
# Linux: bash thường. Windows: Git Bash.
#
#   bash scripts/download.sh                      # binary + quant trong config + mmproj/LoRA nếu bật
#   bash scripts/download.sh --quant IQ4_XS       # quant khác config
#   bash scripts/download.sh --model openuncensored   # tải theo profile config.openuncensored.env
#   bash scripts/download.sh --bin-only | --models-only
#   bash scripts/download.sh --backend cuda-12.8  # bỏ qua tự dò
#   bash scripts/download.sh --docker             # thêm gói .deb mà image Docker cần (docker/Dockerfile)
#   bash scripts/download.sh --connections 1      # tải một luồng bằng curl dù máy có aria2c
#   bash scripts/download.sh --dry-run            # chỉ in sẽ tải gì
#
# An toàn: chỉ theo redirect tới host đã biết của Hugging Face / GitHub / Debian, tải tiếp khi đứt,
# kiểm SHA-256 từng file theo scripts/models.tsv và scripts/llama-assets.tsv,
# kiểm đường dẫn trong file nén trước khi giải nén.
# Tốc độ: có aria2c thì mỗi file tải song song nhiều kết nối (mặc định 16), không thì curl một luồng.
# Kết nối đứng yên (dưới 1 KB/s trong 60 giây) bị bỏ và tải tiếp ở lần thử sau, không treo mãi.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

cfg="" quant="" backend="" os_name="" cuda_ver="" want_bin=1 want_models=1 want_docker=0 dry=0 conn=16
while [ $# -gt 0 ]; do
    case "$1" in
        --config) cfg="$2"; shift 2 ;;
        --model) [ $# -ge 2 ] || die "--model cần tên profile"; cfg="$(profile_config "$2")"; shift 2 ;;
        --model=*) cfg="$(profile_config "${1#--model=}")"; shift ;;
        --quant) quant="$2"; shift 2 ;;
        --backend) backend="$2"; shift 2 ;;
        --os) os_name="$2"; shift 2 ;;
        --cuda-version) cuda_ver="$2"; shift 2 ;;
        --bin-only) want_models=0; shift ;;
        --models-only) want_bin=0; shift ;;
        --docker) want_docker=1; shift ;;
        --connections) conn="$2"; shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) die "tham số lạ: $1" ;;
    esac
done

[[ "$conn" =~ ^[1-9][0-9]*$ ]] || die "--connections phải là số nguyên dương"
load_config "$cfg"
quant="${quant:-$CFG_QUANT}"
need_quant "$quant"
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

# Chỉ cần dò GPU khi tải bản build (--models-only chạy được trên máy không có GPU)
assets=""
if [ "$want_bin" = 1 ] && [ "$backend" = auto ]; then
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
if [ "$want_bin" = 1 ]; then
    assets="$(awk -F'\t' -v o="$os_name" -v b="$backend" '$0 !~ /^#/ && $1 == o && $2 == b { print $3 "\t" $5 }' "$Q4_ROOT/scripts/llama-assets.tsv")"
    [ -n "$assets" ] || die "không có bản build '$backend' cho $os_name (xem scripts/llama-assets.tsv)"
fi
# Gói cho image Docker: cột file là đường dẫn dưới DEBIAN, lưu vào downloads/ theo tên file
docker_deps="$(awk -F'\t' '$0 !~ /^#/ && $1 == "docker" { print $3 "\t" $5 }' "$Q4_ROOT/scripts/llama-assets.tsv")"

model_list() {
    awk -F'\t' -v m="$CFG_MODEL" -v k="$1" '$0 !~ /^#/ && $1 == m && $2 == k { print $3 "\t" $5 }' "$Q4_ROOT/scripts/models.tsv"
}
models="$(model_list "$quant")"
if [ "$CFG_MMPROJ" = 1 ]; then models="$models"$'\n'"$(model_list mmproj)"; fi
if [ "$CFG_LORA" = 1 ]; then models="$models"$'\n'"$(model_list lora)"; fi
if [ "$CFG_DFLASH" = 1 ]; then models="$models"$'\n'"$(model_list dflash)"; fi

abs_dir() { case "$1" in /*|[A-Za-z]:[\\/]*) echo "$1" ;; *) echo "$Q4_ROOT/$1" ;; esac; }
DL="$Q4_ROOT/downloads"
MODELS="$(abs_dir "$CFG_MODELS_DIR")"
BINDIR="$(abs_dir "$CFG_BIN_DIR")"
GH="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG"
read -r hf_repo hf_rev <<< "$(hf_source "$CFG_MODEL")"
HF="https://huggingface.co/$hf_repo/resolve/$hf_rev"
DEBIAN="https://deb.debian.org/debian"
UA="generic-client"
use_aria2=0
if [ "$conn" -gt 1 ] && command -v aria2c >/dev/null 2>&1; then use_aria2=1; fi

echo "os=$os_name backend=$backend model=$CFG_MODEL quant=$quant mmproj=$CFG_MMPROJ lora=$CFG_LORA"
if [ "$dry" = 1 ]; then
    if [ "$want_bin" = 1 ]; then
        while IFS=$'\t' read -r f _; do echo "fetch $GH/$f -> downloads/$f"; done <<< "$assets"
        echo "install -> $CFG_BIN_DIR"
    fi
    if [ "$want_docker" = 1 ]; then
        while IFS=$'\t' read -r f _; do echo "fetch $DEBIAN/$f -> downloads/${f##*/}"; done <<< "$docker_deps"
    fi
    if [ "$want_models" = 1 ]; then
        while IFS=$'\t' read -r f _; do if [ -n "$f" ]; then echo "fetch $HF/$f -> $CFG_MODELS_DIR/$f"; fi; done <<< "$models"
    fi
    exit 0
fi

ok_host() {
    case "$1" in
        huggingface.co|*.huggingface.co|*.hf.co|github.com|objects.githubusercontent.com|release-assets.githubusercontent.com|deb.debian.org) return 0 ;;
        *) return 1 ;;
    esac
}

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

# fetch_body URL PART: tải URL (đã theo redirect, host đã kiểm) vào PART, tiếp tục từ phần đã có.
fetch_body() {
    local url="$1" part="$2"
    if [ "$use_aria2" = 1 ]; then
        aria2c -q -c -x "$conn" -s "$conn" -k 32M --file-allocation=none --allow-overwrite=true \
            --auto-file-renaming=false --lowest-speed-limit=1K --timeout=60 --max-tries=3 --retry-wait=5 \
            --user-agent="$UA" -d "$(dirname "$part")" -o "$(basename "$part")" "$url"
    else
        curl -sS -f -C - -A "$UA" --proto =https --retry 3 --retry-delay 5 \
            --speed-limit 1024 --speed-time 60 -o "$part" "$url"
    fi
}

# fetch URL DEST SHA256
fetch() {
    local url="$1" dest="$2" sha="$3" try hop loc next host
    if [ -f "$dest" ] && [ "$(sha_of "$dest")" = "$sha" ]; then echo "[có sẵn] $(basename "$dest")"; return 0; fi
    rm -f "$dest"
    mkdir -p "$(dirname "$dest")"   # quant nhiều phần (vd bartowski Q8_0) nằm trong thư mục con
    for try in 1 2 3 4 5 6 7 8; do
        loc="$url"
        for hop in 1 2 3 4; do
            next="$(curl -sS -o /dev/null -w '%{redirect_url}' -I -A "$UA" --max-time 60 "$loc" || true)"
            [ -z "$next" ] && break
            host="$(printf '%s' "$next" | sed -E 's#^https://([^/:?]+).*#\1#')"
            if [[ "$next" != https://* ]] || ! ok_host "$host"; then echo "[DỪNG] redirect tới host lạ: $host" >&2; return 1; fi
            loc="$next"
        done
        echo "[tải] $(basename "$dest") (lần $try)"
        if fetch_body "$loc" "$dest.part"; then break; fi
        sleep 10
    done
    [ -f "$dest.part" ] || { echo "[LỖI] không tải được $(basename "$dest")" >&2; return 1; }
    rm -f "$dest.part.aria2"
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
        size="$(awk -F'\t' -v f="$f" '$3 == f { print $4; exit }' "$Q4_ROOT/scripts/models.tsv")"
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
if [ "$want_docker" = 1 ]; then
    while IFS=$'\t' read -r f sha; do fetch "$DEBIAN/$f" "$DL/${f##*/}" "$sha"; done <<< "$docker_deps"
fi
if [ "$want_models" = 1 ]; then
    need_space "$MODELS" "$models"
    while IFS=$'\t' read -r f sha; do if [ -n "$f" ]; then fetch "$HF/$f" "$MODELS/$f" "$sha"; fi; done <<< "$models"
fi
echo "TẤT CẢ ĐÃ XONG"

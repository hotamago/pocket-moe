# Hàm dùng chung cho download.sh và run.sh. Chỉ source, không chạy trực tiếp.
# Quy tắc đọc config phải giống hệt scripts/run.ps1 (tests/test_config.py kiểm tra điều này).

Q4_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_TAG="b13718"

# hf_source MODEL: in "repo revision" trên Hugging Face. Revision cố định, mã băm từng file ở scripts/models.tsv.
hf_source() {
    case "$1" in
        atomicchat) echo "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd" ;;
        bartowski) echo "bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF e5f9144f581c49e996fcd679039991ca77d894e1" ;;
        museglimmer) echo "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2" ;;
        *) return 1 ;;
    esac
}

# default_alias MODEL: tên model mặc định trả về ở /v1/models khi ALIAS để trống
default_alias() {
    case "$1" in
        museglimmer) echo "muse-glimmer-1.5-30b" ;;
        *) echo "qwen4-35b-a3b" ;;
    esac
}

die() { echo "[LỖI] $*" >&2; exit 1; }

q4_os() {
    case "$(uname -s)" in
        Linux) echo linux ;;
        MINGW*|MSYS*|CYGWIN*) echo windows ;;
        *) echo "unsupported-$(uname -s)" ;;
    esac
}

CONFIG_KEYS=()

# _cfg_parse FILE ALLOW_NEW: đọc KEY=VALUE vào biến CFG_<KEY>. ALLOW_NEW=1 chỉ với file mẫu.
_cfg_parse() {
    local file="$1" allow_new="$2" n=0 line key val
    [ -f "$file" ] || die "không thấy file config: $file"
    while IFS= read -r line || [ -n "$line" ]; do
        n=$((n + 1))
        line="${line%$'\r'}"
        line="$(printf '%s' "$line" | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//')"
        [ -z "$line" ] && continue
        case "$line" in \#*) continue ;; esac
        [[ "$line" =~ ^([A-Z_][A-Z0-9_]*)=(.*)$ ]] || die "$file dòng $n: không đúng dạng KEY=VALUE"
        key="${BASH_REMATCH[1]}"
        val="$(printf '%s' "${BASH_REMATCH[2]}" | sed -E 's/[[:space:]]+#.*$//; s/^[[:space:]]+//; s/[[:space:]]+$//')"
        if [[ "$val" =~ ^\"(.*)\"$ ]] || [[ "$val" =~ ^\'(.*)\'$ ]]; then val="${BASH_REMATCH[1]}"; fi
        if [ "$allow_new" = 1 ]; then
            [[ " ${CONFIG_KEYS[*]} " == *" $key "* ]] || CONFIG_KEYS+=("$key")
        elif [[ " ${CONFIG_KEYS[*]} " != *" $key "* ]]; then
            die "$file dòng $n: khoá lạ '$key' (xem config.example.env)"
        fi
        printf -v "CFG_$key" '%s' "$val"
    done < "$file"
}

_need_int() { [[ "${!1}" =~ ^[0-9]+$ ]] || die "$2 phải là số nguyên không âm, đang là '${!1}'"; }
_need_bool() { [[ "${!1}" =~ ^[01]$ ]] || die "$2 phải là 0 hoặc 1, đang là '${!1}'"; }

# profile_config NAME: đường dẫn config.NAME.env ở gốc repo (cờ --model NAME của các script). Mỗi profile là một
# file config đầy đủ cho một model: quant, alias, sampling, bộ nhớ. Không có cờ thì dùng config.env như cũ.
profile_config() {
    [[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] || die "tên profile chỉ gồm chữ, số, - và _: '$1'"
    local f="$Q4_ROOT/config.$1.env" have
    if [ ! -f "$f" ]; then
        have="$(cd "$Q4_ROOT" && ls config.*.env 2>/dev/null | grep -v '^config\.example\.env$' | sed -E 's/^config\.(.*)\.env$/\1/' | tr '\n' ' ')"
        die "không có config.$1.env (profile hiện có: ${have:-chưa có}; không cờ --model thì dùng config.env)"
    fi
    echo "$f"
}

# load_config [FILE]: mặc định từ config.example.env, rồi FILE (hoặc config.env nếu có) ghi đè.
load_config() {
    local user_cfg="${1:-}"
    _cfg_parse "$Q4_ROOT/config.example.env" 1
    if [ -z "$user_cfg" ] && [ -f "$Q4_ROOT/config.env" ]; then user_cfg="$Q4_ROOT/config.env"; fi
    if [ -n "$user_cfg" ]; then _cfg_parse "$user_cfg" 0; fi
    CONFIG_FILE="${user_cfg:-$Q4_ROOT/config.example.env}"
    local k
    for k in CTX CPU_MOE_LAYERS MOE_CACHE_MIB GPU_LAYERS MTP_N_MAX DFLASH_N_MAX PARALLEL PORT INTERNAL_PORT; do _need_int "CFG_$k" "$k"; done
    for k in LORA MMPROJ MMPROJ_OFFLOAD PROXY CUDA_UNIFIED_MEMORY SPEC_NGRAM DFLASH; do _need_bool "CFG_$k" "$k"; done
    if [ -n "$CFG_THREADS" ]; then _need_int CFG_THREADS THREADS; fi
    if [ -n "$CFG_IMAGE_MAX_TOKENS" ]; then _need_int CFG_IMAGE_MAX_TOKENS IMAGE_MAX_TOKENS; fi
    if [ -n "$CFG_IMAGE_MIN_TOKENS" ]; then _need_int CFG_IMAGE_MIN_TOKENS IMAGE_MIN_TOKENS; fi
    if [ -n "$CFG_DFLASH_DEVICE" ] && [[ ! "$CFG_DFLASH_DEVICE" =~ ^[A-Za-z0-9_,:-]+$ ]]; then
        die "DFLASH_DEVICE không hợp lệ: '$CFG_DFLASH_DEVICE'"
    fi
    if [ -n "$CFG_DFLASH_GPU_LAYERS" ] && [[ ! "$CFG_DFLASH_GPU_LAYERS" =~ ^([0-9]+|auto|all)$ ]]; then
        die "DFLASH_GPU_LAYERS phải là số nguyên không âm, auto hoặc all, đang là '$CFG_DFLASH_GPU_LAYERS'"
    fi
    case "$CFG_MMPROJ_QUANT" in ""|Q4_0|Q4_1|Q5_0|Q5_1|Q8_0) ;; *) die "MMPROJ_QUANT lạ: $CFG_MMPROJ_QUANT (Q4_0|Q4_1|Q5_0|Q5_1|Q8_0 hoặc để trống)" ;; esac
    case "$CFG_KV_TYPE" in f16|bf16|q8_0|q5_1|q5_0|q4_1|q4_0|iq4_nl) ;; *) die "KV_TYPE lạ: $CFG_KV_TYPE" ;; esac
    case "$CFG_LOAD_MODE" in none|mmap|mlock|mmap+mlock|dio) ;; *) die "LOAD_MODE lạ: $CFG_LOAD_MODE" ;; esac
    hf_source "$CFG_MODEL" >/dev/null || die "MODEL lạ: $CFG_MODEL (atomicchat | bartowski | museglimmer)"
    if [ -z "$CFG_ALIAS" ]; then CFG_ALIAS="$(default_alias "$CFG_MODEL")"; fi
    need_quant "$CFG_QUANT"
    if [ "$CFG_LORA" = 1 ]; then
        model_file lora >/dev/null || die "LORA=1 nhưng MODEL=$CFG_MODEL không có LoRA kèm theo (đặt LORA=0)"
    fi
    if [ "$CFG_DFLASH" = 1 ]; then
        model_file dflash >/dev/null || die "DFLASH=1 nhưng MODEL=$CFG_MODEL không có dflash kèm theo (đặt DFLASH=0)"
        [ "$CFG_MTP_N_MAX" = 0 ] || die "không dùng đồng thời MTP_N_MAX>0 và DFLASH=1 (đặt MTP_N_MAX=0)"
    fi
}

# need_quant QUANT: dừng nếu model đang chọn không có quant này
need_quant() {
    model_file "$1" >/dev/null || die "QUANT lạ: $1 (MODEL=$CFG_MODEL không có quant này, xem scripts/models.tsv)"
}

# model_files KIND: in mọi file của KIND thuộc model đang chọn, theo thứ tự (cột 3 của models.tsv)
model_files() {
    awk -F'\t' -v m="$CFG_MODEL" -v k="$1" '$0 !~ /^#/ && $1 == m && $2 == k { print $3 }' "$Q4_ROOT/scripts/models.tsv"
}
model_file() { local f; f="$(model_files "$1" | head -n 1)"; [ -n "$f" ] && echo "$f"; }

# Đường dẫn tương đối giữ nguyên (server chạy với thư mục làm việc là gốc repo), dấu "/" dùng được cả trên Windows.
join_path() { local d="$1"; while [[ "$d" == */ || "$d" == *\\ ]]; do d="${d%?}"; done; echo "$d/$2"; }

server_bin() {
    local exe=""
    [ "$(q4_os)" = windows ] && exe=".exe"
    join_path "$CFG_BIN_DIR" "llama-server$exe"
}

# build_server_args [cờ thêm...]: điền mảng SERVER_ARGS
build_server_args() {
    local host port extra=()
    if [ "$CFG_PROXY" = 1 ]; then host=127.0.0.1; port="$CFG_INTERNAL_PORT"; else host="$CFG_HOST"; port="$CFG_PORT"; fi
    SERVER_ARGS=(-m "$(join_path "$CFG_MODELS_DIR" "$(model_file "$CFG_QUANT")")")
    if [ "$CFG_MMPROJ" = 1 ]; then
        local mf; mf="$(model_file mmproj)"
        if [ -n "$CFG_MMPROJ_QUANT" ]; then mf="mmproj-quant/${mf%.gguf}-$CFG_MMPROJ_QUANT.gguf"; fi
        SERVER_ARGS+=(--mmproj "$(join_path "$CFG_MODELS_DIR" "$mf")")
        if [ "$CFG_MMPROJ_OFFLOAD" = 0 ]; then SERVER_ARGS+=(--no-mmproj-offload); fi
        if [ -n "$CFG_IMAGE_MAX_TOKENS" ]; then SERVER_ARGS+=(--image-max-tokens "$CFG_IMAGE_MAX_TOKENS"); fi
        if [ -n "$CFG_IMAGE_MIN_TOKENS" ]; then SERVER_ARGS+=(--image-min-tokens "$CFG_IMAGE_MIN_TOKENS"); fi
    fi
    if [ "$CFG_LORA" = 1 ]; then SERVER_ARGS+=(--lora "$(join_path "$CFG_MODELS_DIR" "$(model_file lora)")"); fi
    SERVER_ARGS+=(--host "$host" --port "$port" --alias "$CFG_ALIAS" -np "$CFG_PARALLEL" -c "$CFG_CTX"
                  -fa on --jinja -ngl "$CFG_GPU_LAYERS" --n-cpu-moe "$CFG_CPU_MOE_LAYERS")
    if [ "$CFG_MOE_CACHE_MIB" -gt 0 ]; then SERVER_ARGS+=(--moe-cache-mib "$CFG_MOE_CACHE_MIB"); fi
    SERVER_ARGS+=(--load-mode "$CFG_LOAD_MODE" --lazy-mode on -ot per_layer_token_embd=CPU
                  -ctk "$CFG_KV_TYPE" -ctv "$CFG_KV_TYPE")
    if [ -n "$CFG_THREADS" ]; then SERVER_ARGS+=(-t "$CFG_THREADS"); fi
    SERVER_ARGS+=(--temp "$CFG_TEMP" --top-p "$CFG_TOP_P" --top-k "$CFG_TOP_K" --min-p "$CFG_MIN_P")
    local spec_types=()
    if [ "$CFG_SPEC_NGRAM" = 1 ]; then spec_types+=(ngram-mod); fi
    if [ "$CFG_MTP_N_MAX" -gt 0 ]; then spec_types+=(draft-mtp); fi
    if [ "$CFG_DFLASH" = 1 ]; then spec_types+=(draft-dflash2); fi
    if [ "${#spec_types[@]}" -gt 0 ]; then
        # IFS=, trong ngoặc con để không rò sang read -a của EXTRA_ARGS bên dưới
        local spec_csv
        spec_csv="$(IFS=,; printf '%s' "${spec_types[*]}")"
        SERVER_ARGS+=(--spec-type "$spec_csv")
    fi
    if [ "$CFG_MTP_N_MAX" -gt 0 ]; then SERVER_ARGS+=(--spec-draft-n-max "$CFG_MTP_N_MAX"); fi
    if [ "$CFG_DFLASH" = 1 ]; then
        SERVER_ARGS+=(--spec-draft-model "$(join_path "$CFG_MODELS_DIR" "$(model_file dflash)")"
                      --spec-draft-n-max "$CFG_DFLASH_N_MAX")
        if [ -n "$CFG_DFLASH_DEVICE" ]; then SERVER_ARGS+=(--spec-draft-device "$CFG_DFLASH_DEVICE"); fi
        if [ -n "$CFG_DFLASH_GPU_LAYERS" ]; then SERVER_ARGS+=(-ngld "$CFG_DFLASH_GPU_LAYERS"); fi
    fi
    if [ -n "$CFG_EXTRA_ARGS" ]; then read -r -a extra <<< "$CFG_EXTRA_ARGS"; SERVER_ARGS+=("${extra[@]}"); fi
    SERVER_ARGS+=("$@")
}

# python_cmd: in đường dẫn Python >= 3.8 dùng được
python_cmd() {
    local c
    for c in ${CFG_PYTHON:+"$CFG_PYTHON"} python3 python; do
        if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then
            echo "$c"; return 0
        fi
    done
    return 1
}

port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

# health_ok PORT: GET /health ở 127.0.0.1:PORT trả 200. Chỉ dùng bash (image Docker không có curl).
health_ok() {
    (
        exec 3<>"/dev/tcp/127.0.0.1/$1" || exit 1
        printf 'GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n' >&3
        IFS= read -r -t 10 line <&3 || exit 1
        [[ "$line" == HTTP/*" 200"* ]]
    ) 2>/dev/null
}

is_loopback() { case "$1" in 127.*|localhost|::1) return 0 ;; *) return 1 ;; esac; }

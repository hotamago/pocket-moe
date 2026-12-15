# Qwen4-35B-A3B-Uncensored trên GPU 12 GB

Script triển khai [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)
bằng [llama.cpp](https://github.com/ggml-org/llama.cpp) trên card NVIDIA 12 GB + 32 GB RAM, đạt ~66 token/giây.

Model là MoE 35B nhưng mỗi token chỉ dùng ~3B tham số, nên có thể để phần lớn expert ở RAM:

- **Expert ở RAM, cache expert trên GPU** (`--n-cpu-moe` + `--moe-cache-mib`): các tầng đầu để expert ở RAM,
  VRAM còn lại làm cache cho những expert hay được chọn. Cùng lượng VRAM, cache nhanh hơn ~50% so với đặt tĩnh.
- **Bảng n-gram 10,7 GB đọc lười từ SSD** (`--lazy-mode on`): không chiếm RAM.
- **MTP có sẵn trong GGUF** (`--spec-type draft-mtp`): đoán trước 1 token, không cần model nháp.
- **Nhận ảnh** (mmproj) và **Repair LoRA** khuyên dùng cho bản v6.

Repo không chứa model hay binary: `scripts/download.sh` tải đúng bản đã kiểm, kiểm SHA-256 từng file.

## Kết quả trên máy tham chiếu

RTX 4070 SUPER 12 GB, i5-14600K, 32 GB DDR5-4800, Windows 11, quant AD-IQ3_S, context 96K:

| Cấu hình | Tốc độ sinh chữ | RAM trống thấp nhất |
|---|---|---|
| Mặc định của repo: 35 tầng expert ở RAM, cache 1800 MiB, MTP 1 | ~66 tok/s | ~4,8 GB |
| 37 tầng ở RAM, cache 2500 MiB, MTP 2 | ~70 tok/s | ~4,3 GB |
| 30 tầng ở RAM, không cache, MTP 1 | ~43 tok/s | ~6,9 GB |

Prefill ~640 tok/s. Bảng đầy đủ, cách chọn cấu hình cho máy khác và các bẫy đã gặp: [AGENTS.md](AGENTS.md).

## Yêu cầu

- GPU NVIDIA, driver hỗ trợ CUDA ≥ 12.8 (Linux) hoặc ≥ 12.4 (Windows). Card 12 GB trở lên cho cấu hình mặc định.
- RAM 32 GB (IQ3_S). SSD/NVMe, ~33 GB trống cho IQ3_S + mmproj.
- Linux x64: `bash`, `curl`, `tar`, `sha256sum`, Python ≥ 3.8 (cho proxy và công cụ đo).
- Windows x64: Git Bash (để chạy `download.sh`), PowerShell, Python ≥ 3.8.

Bản Windows đã chạy thật. Bản Linux mới được kiểm bằng test (dựng lệnh, kế hoạch tải), chưa chạy với GPU thật.

## Bắt đầu

```bash
git clone https://github.com/hotamago/qwen4-35b-a3b-lowvram.git
cd qwen4-35b-a3b-lowvram
cp config.example.env config.env      # sửa theo máy, xem chú thích trong file
bash scripts/download.sh              # llama.cpp b13269 + model (~32 GB với IQ3_S)
bash scripts/run.sh                   # Linux
```

Windows (PowerShell, sau khi tải bằng Git Bash):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
```

Mặc định server nghe `127.0.0.1:8080`, API kiểu OpenAI tại `/v1`, tên model `qwen4-35b-a3b`, web UI của llama.cpp ở `/`.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Xin chào"}]}'
```

Mở ra mạng: đặt `HOST=0.0.0.0` và `API_KEY=...` trong `config.env`. Chạy như service: `examples/systemd/qwen4.service`.

## Cấu hình

Mọi khoá nằm trong [config.example.env](config.example.env). Hay chỉnh nhất:

| Khoá | Ý nghĩa |
|---|---|
| `QUANT` | IQ2_XXS … Q8_0; mặc định IQ3_S |
| `CTX`, `KV_TYPE` | context và kiểu KV cache (q8_0, q4_0, f16) |
| `CPU_MOE_LAYERS` | số tầng để expert ở RAM; tăng khi thiếu VRAM |
| `MOE_CACHE_MIB` | cache expert trên GPU; dồn VRAM còn dư vào đây |
| `MTP_N_MAX` | 0 tắt MTP (nhả ~1,3 GB VRAM), 1 nhanh nhất trên máy tham chiếu |

Tìm cấu hình tốt nhất cho máy:

```bash
python3 tools/bench.py thu1 --set CPU_MOE_LAYERS=37 --set MOE_CACHE_MIB=2500
```

## Dùng với omp

`scripts/omp_vision_proxy.py` (bật bằng `PROXY=1`, mặc định) đứng trước llama-server để omp gửi được ảnh
qua Responses API. Mẫu cấu hình provider: [examples/omp-models.example.yml](examples/omp-models.example.yml).
Model chỉ nhận mức suy nghĩ `low`, `high`, `xhigh` (và `off`).

## Test

```bash
python3 -m unittest discover -s tests -v
```

Không cần GPU, model hay mạng. Kiểm tra cách đọc config, lệnh llama-server (bash và PowerShell phải giống nhau),
kế hoạch tải theo driver, bảng mã băm, proxy SSE.

## Giấy phép

Script trong repo: MIT. Model: Apache-2.0 theo model card của AtomicChat (gốc Qwen/Qwen4-35B-A3B).
llama.cpp: MIT.

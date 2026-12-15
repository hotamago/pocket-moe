# pocket-moe

Chạy model MoE lớn trên GPU 12 GB bằng [llama.cpp](https://github.com/ggml-org/llama.cpp): expert để ở RAM,
GPU giữ phần lõi, cache expert và MTP. Có script chạy trực tiếp (Linux / Windows), Docker Compose tự khởi động lại
cho máy chủ, công cụ đo tốc độ và công cụ đo chất lượng (suy luận, code, agent gọi tool, tiếng Việt, ngữ cảnh dài).

Model hiện tại: [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF),
~66 token/giây trên card NVIDIA 12 GB + 32 GB RAM (máy tham chiếu bên dưới).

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

## Kết quả trên máy chủ Linux (Docker)

RTX 3080 12 GB nhưng cắm khe PCIe Gen3 x4 của chipset, i9-11900K, 91 GB DDR4-2133, quant AD-IQ3_S, context 131072:

| Cấu hình | Sinh chữ | Prefill 29,5K token |
|---|---|---|
| Mặc định của repo (cache expert 1800 MiB) | ~25 tok/s | ~210 tok/s |
| 33 tầng expert ở RAM, không cache, `-ub 2048` | ~43 tok/s | ~600 tok/s |

Đường PCIe hẹp làm cache expert chậm đi thay vì nhanh lên, nên máy này để expert tĩnh và cho CPU tính phần ở RAM.
Cấu hình mẫu cho loại máy này: [examples/config.linux-pcie-x4.env](examples/config.linux-pcie-x4.env).
Chi tiết và cách đọc: mục "Máy chủ Linux" trong [AGENTS.md](AGENTS.md).

## Yêu cầu

- GPU NVIDIA, driver hỗ trợ CUDA ≥ 12.8 (Linux) hoặc ≥ 12.4 (Windows). Card 12 GB trở lên cho cấu hình mặc định.
- RAM 32 GB (IQ3_S). SSD/NVMe, ~33 GB trống cho IQ3_S + mmproj.
- Linux x64: `bash`, `curl`, `tar`, `sha256sum`, Python ≥ 3.8 (cho proxy và công cụ đo).
- Windows x64: Git Bash (để chạy `download.sh`), PowerShell, Python ≥ 3.8.

Cả Windows lẫn Linux (chạy thẳng và Docker) đã chạy thật; xem bảng trạng thái trong [AGENTS.md](AGENTS.md).

## Bắt đầu

```bash
git clone https://github.com/hotamago/pocket-moe.git
cd pocket-moe
cp config.example.env config.env      # sửa theo máy, xem chú thích trong file
bash scripts/download.sh              # llama.cpp b13269 + model (~32 GB với IQ3_S)
bash scripts/run.sh                   # Linux
```

Có `aria2c` thì `download.sh` tải mỗi file bằng 16 kết nối song song (nhanh hơn rõ khi một kết nối bị giới hạn tốc độ).

Windows (PowerShell, sau khi tải bằng Git Bash):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
```

Mặc định server nghe `127.0.0.1:8080`, API kiểu OpenAI tại `/v1`, tên model `qwen4-35b-a3b`, web UI của llama.cpp ở `/`.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Xin chào"}]}'
```

Mở ra mạng: đặt `HOST=0.0.0.0` và `API_KEY=...` trong `config.env`. Chạy như service: Docker (dưới đây)
hoặc systemd `examples/systemd/pocket-moe.service`.

## Docker (máy chủ Linux)

Cần Docker Compose v2 và NVIDIA Container Toolkit. Image dựng **không cần mạng** trong container: mọi thứ tải
và kiểm SHA-256 trên máy chủ trước, rồi được chép vào (nhiều máy chủ có Docker nhưng container không ra được internet).

```bash
bash scripts/download.sh --docker     # llama.cpp + model + gói libgomp1 cho image
cp config.example.env config.env && chmod 600 config.env   # sửa: CTX, KV_TYPE, CPU_MOE_LAYERS, MOE_CACHE_MIB, API_KEY...
docker compose up -d --build
docker compose ps                     # llm "healthy" sau khi nạp model, autoheal chạy kèm
```

- Container chạy chính `scripts/run.sh` với `config.env` gắn vào (chỉ đọc), nên lệnh llama-server giống hệt
  khi chạy thẳng. Trong container, `HOST`/`PORT`/`MODELS_DIR` được đặt cố định; cổng ra máy chủ là
  `BIND:PUBLIC_PORT` (mặc định `127.0.0.1:8080`, đổi bằng biến môi trường hoặc file `.env` cạnh `compose.yaml`).
- Model nằm ngoài image (`MODELS_HOST_DIR`, mặc định `./models`, gắn chỉ đọc).
- Tự khởi động lại: tiến trình thoát thì Docker chạy lại (`restart: unless-stopped`); treo thì healthcheck
  (đi qua proxy tới llama-server) báo `unhealthy` và `autoheal` khởi động lại, chỉ với container có nhãn
  `pocket-moe.autoheal`.
- Đổi cấu hình: sửa `config.env` rồi `docker compose restart llm`. Cập nhật: `git pull && docker compose up -d --build`.
- Dừng: `docker compose down` (chỉ đụng project `pocket-moe`).

## Cấu hình

Mọi khoá nằm trong [config.example.env](config.example.env). Hay chỉnh nhất:

| Khoá | Ý nghĩa |
|---|---|
| `QUANT` | IQ2_XXS … Q8_0; mặc định IQ3_S |
| `CTX`, `KV_TYPE` | context và kiểu KV cache (q8_0, q4_0, f16) |
| `CPU_MOE_LAYERS` | số tầng để expert ở RAM; tăng khi thiếu VRAM |
| `MOE_CACHE_MIB` | cache expert trên GPU; dồn VRAM còn dư vào đây |
| `MTP_N_MAX` | 0 tắt MTP (nhả ~1,3 GB VRAM), 1 nhanh nhất trên máy tham chiếu |

Tìm cấu hình tốt nhất cho máy (tốc độ, VRAM, RAM):

```bash
python3 tools/bench.py thu1 --set CPU_MOE_LAYERS=37 --set MOE_CACHE_MIB=2500
```

## Đo chất lượng

`tools/evals.py` hỏi server đang chạy qua API và chấm, để so hai cấu hình trên **cùng bộ câu, cùng seed**
(vd `KV_TYPE=q8_0` với `q4_0`). Chỉ chấm câu trả lời cuối, không chấm phần suy nghĩ. Đề và bộ test lấy nguyên
từ nguồn (revision cố định); riêng bộ `agent` viết sẵn trong `tools/evals.py`.

| Bộ | Nguồn | Đạt khi |
|---|---|---|
| `mmlu_pro` | MMLU-Pro, 3 câu mỗi chuyên mục | đúng lựa chọn (A–J) |
| `humaneval` | HumanEval+ | qua bộ test mở rộng |
| `mbpp` | MBPP+ | qua bộ test mở rộng |
| `agent` | 12 ca viết sẵn: gọi tool (thời tiết, giờ, máy tính, email, lịch) và sửa file trên hệ file ảo (sửa cấu hình, sửa lỗi, thêm hàm, đổi tên, file sai đường dẫn) | gọi đúng tool với đúng tham số, file đúng nội dung / qua test |
| `codeforces` | open-r1/codeforces (split test), rating ≤ 2000, ≥ 5 test chính thức | qua mọi test, Python. Chậm: model nghĩ tới 16K token mỗi bài, trên máy chủ PCIe x4 mất 2–20 phút / bài |
| `vi` | Global-MMLU tiếng Việt, đề bảo trả lời bằng tiếng Việt | đúng đáp án **và** câu trả lời cuối là tiếng Việt |
| `long_vi` | sổ kho tiếng Việt tổng hợp 30K–120K token, 3 chi tiết giấu ở đầu / giữa / cuối | tìm đủ 3 chi tiết |

```bash
python3 tools/evals.py prepare                                    # cần pyarrow (apt install python3-pyarrow)
python3 tools/evals.py run kv-q8 --api-key-file key.txt -j 4      # -j <= PARALLEL của server
python3 tools/evals.py run kv-q8 --api-key-file key.txt --suites long_vi
python3 tools/evals.py score kv-q8                                # code của model chạy trong container không mạng
python3 tools/evals.py report kv-q8 kv-q4 --diff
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
kế hoạch tải theo driver, bảng mã băm, proxy SSE, phần chấm của công cụ đo chất lượng.

## Giấy phép

Script trong repo: MIT. Model: Apache-2.0 theo model card của AtomicChat (gốc Qwen/Qwen4-35B-A3B).
llama.cpp: MIT.

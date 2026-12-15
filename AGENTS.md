# Hướng dẫn cho agent triển khai

Tài liệu này dành cho agent (và người) dựng repo này trên một máy mới. Mục tiêu: chạy
`Qwen4-35B-A3B-Uncensored` (MoE 35B, ~3B tham số hoạt động mỗi token) bằng llama.cpp với tốc độ
cao nhất mà máy cho phép, không làm treo máy vì hết RAM hay tràn VRAM.

Mọi con số dưới đây đo thật trên **RTX 4070 SUPER 12 GB, i5-14600K (14 nhân / 20 luồng),
32 GB DDR5-4800 hai kênh, NVMe PCIe 4, Windows 11** với các app desktop chiếm ~0,8 GB VRAM,
ngày 15/12/2026. Máy khác phải đo lại bằng `tools/bench.py` trước khi hứa hẹn tốc độ.

## Trạng thái kiểm thử

| Phần | Windows 11 + CUDA 13.5 | Linux |
|---|---|---|
| `scripts/download.sh` tải, kiểm SHA-256 | hàm tải đã chạy thật ở bản trước (cùng logic); bản hiện tại chỉ kiểm `--dry-run` bằng test | chỉ kiểm `--dry-run` bằng test |
| Giải nén bản build vào `bin/` (`install_bin`) | **chưa chạy** (bin/ trên máy tham chiếu được giải nén tay) | **chưa chạy**: gói `.tar.gz` có một thư mục gốc `llama-b13269/` chứa file và symlink `.so`; gói cudart có thư mục gốc chứa `libcudart.so.13`, `libcublas*.so.13` |
| `scripts/run.ps1` / `scripts/run.sh` dựng lệnh | test so khớp hai bản | test bash |
| Chạy server thật, omp, ảnh | đã chạy thật với đúng lệnh mà `run.ps1 -PrintCmd` in ra; bản `run.ps1` mới chưa tự khởi động lần nào | **chưa chạy** |
| `tools/bench.py` | các phép đo trong tài liệu này dùng bản tiền thân của nó | **chưa chạy** |

Trên Linux, agent tự chạy, tự sửa, rồi cập nhật bảng này. Các điểm cần để ý: `LD_LIBRARY_PATH`
(run.sh đã thêm `bin/`), quyền thực thi sau giải nén, `wait -n` cần bash >= 4.3, `curl` và `sha256sum` phải có.

## Bố cục repo

| Đường dẫn | Vai trò |
|---|---|
| `config.example.env` | mọi khoá cấu hình kèm giải thích; là giá trị mặc định. Chép thành `config.env` (gitignore) để sửa |
| `scripts/download.sh` | tải llama.cpp `b13269` + model theo config, kiểm SHA-256, cài vào `bin/` |
| `scripts/models.tsv`, `scripts/llama-assets.tsv` | danh sách file, kích thước, SHA-256 (nguồn duy nhất cho mọi script) |
| `scripts/run.sh` / `scripts/run.ps1` | chạy llama-server (+ proxy). Hai bản phải dựng lệnh giống hệt nhau |
| `scripts/common.sh` | hàm đọc config dùng chung cho bash |
| `scripts/omp_vision_proxy.py` | proxy sửa lỗi omp gửi ảnh qua Responses API, chuyển SSE không đệm |
| `tools/bench.py` | đo một cấu hình, có ngắt an toàn khi RAM xuống thấp |
| `tools/gguf_sizes.py` | đọc header GGUF: dung lượng theo nhóm, expert mỗi tầng |
| `tests/` | `python3 -m unittest discover -s tests` (không cần GPU / model / mạng) |

Sửa cách dựng lệnh thì sửa **cả** `scripts/common.sh` lẫn `scripts/run.ps1`, rồi chạy test.

## Model: những gì quyết định bộ nhớ

Kiến trúc `qwen4exp` (đọc từ GGUF bằng `tools/gguf_sizes.py`):

- 41 block có expert: tầng 0-39 và tầng 40 là tầng MTP (multi-token prediction, `nextn_predict_layers=1`).
- 256 expert mỗi tầng, chọn 8 + 1 expert chung. Hidden 2048, FFN expert 512.
- Cứ 4 tầng có 1 tầng full attention, còn lại Gated DeltaNet. Vì vậy KV cache rất nhỏ: context 96K với KV q8_0 vẫn vừa.
- Context gốc 1.048.576 token.
- Shard 2 của mỗi quant là bảng n-gram / per-layer embedding (`per_layer_token_embd`, ~10,7 GiB với IQ3_S).
  Với `--lazy-mode on -ot per_layer_token_embd=CPU`, bảng này **không nạp vào RAM**: llama.cpp đọc từng dòng
  từ đĩa khi cần. Cần SSD; RAM thực dùng cho nó rất nhỏ.

Dung lượng shard 1 bản IQ3_S:

| Nhóm | Dung lượng |
|---|---|
| Expert (routed), 41 tầng | 15,29 GiB |
| Lõi: attention, expert chung, norm | 1,91 GiB |
| Embed / output | 1,01 GiB |

Expert mỗi tầng của IQ3_S **không đều**: tầng 3-32 là 356 MiB, tầng 0-2 và 33-39 là 416 MiB,
tầng 40 (MTP) là 816 MiB vì để ở Q8_0. `--n-cpu-moe N` đẩy expert của tầng 0..N-1 sang RAM,
nên N=35 để lại tầng 35-40 trên GPU (5 × 416 + 816 ≈ 2,9 GiB). IQ4_XS: expert 18,14 GiB (~442 MiB/tầng).
Chạy `python3 tools/gguf_sizes.py <shard 1>` cho quant khác.

## Chọn cấu hình cho máy mới

1. **Đo phần cứng**: `nvidia-smi` (VRAM tổng, VRAM đang bị app khác dùng, "CUDA UMD Version"),
   `free -g`, `nproc`, `df -h` (model IQ3_S cần ~32 GB đĩa, xem `scripts/models.tsv` cho quant khác).
2. **Chọn quant**:
   - VRAM + RAM trống tổng cộng phải chứa được shard 1 + ~4 GB dư. Shard 2 nằm trên đĩa.
   - Theo đánh giá của AtomicChat trên model card: IQ3_S v6 được 267/300, IQ4_XS được 259/300.
     Độ trùng token top-1 với bản gốc là 86,5% so với 88,0%. IQ3_S là lựa chọn mặc định của repo này.
   - Card ≥ 24 GB: ước tính IQ3_S vừa hết trên GPU (`CPU_MOE_LAYERS=0`, `MOE_CACHE_MIB=0`), chưa đo; card lớn hơn có thể lên Q4_K_M trở lên.
3. **Ước lượng VRAM** (IQ3_S, ctx 96K, KV q8_0, mmproj trên GPU, MTP bật). Đo được 11 441 MiB VRAM dùng trên
   toàn máy (gồm ~0,8 GB của desktop) với `CPU_MOE_LAYERS=35`, `MOE_CACHE_MIB=1800`. Từ đó:
   - mỗi tầng chuyển sang RAM nhả 356-416 MiB VRAM, tốn thêm chừng đó RAM (pinned);
   - tắt MTP (`MTP_N_MAX=0`) nhả ~1,3 GB VRAM (đo: 11 508 so với 10 178 MiB);
   - `MMPROJ_OFFLOAD=0` nhả cỡ dung lượng file mmproj (~0,85 GiB, chưa đo), ảnh chậm hơn;
   - để chừa ≥ 300 MiB VRAM trên máy không có màn hình, ≥ 600 MiB trên máy desktop Windows.
4. **Ưu tiên cache hơn đặt tĩnh**: cùng một lượng VRAM, `--moe-cache-mib` nhanh hơn hẳn so với để thêm tầng
   expert cố định trên GPU, vì cache giữ các expert hay được chọn của **mọi** tầng ở RAM. Hướng đúng là đẩy
   thêm tầng sang RAM và dồn VRAM cho cache, miễn RAM còn đủ.
5. **Giữ RAM trống ≥ 4 GB** lúc chạy. Ước tính RAM của server ≈ số tầng ở RAM × ~380 MiB + 1-2 GB.
6. **Đo** từng ứng viên, giữ server thật đã tắt nếu không đủ bộ nhớ cho hai bản:
   ```bash
   python3 tools/bench.py n37_c2500 --set CPU_MOE_LAYERS=37 --set MOE_CACHE_MIB=2500
   ```
   So `decode_avg`, `min_avail_MiB`, `peak.vram_used_MiB`. Có `aborted` là cấu hình làm RAM cạn.
   Ghi cấu hình thắng vào `config.env`.

## Kết quả đo trên máy tham chiếu

4 prompt (code, chat, TypeScript, toán), mỗi prompt 500 token, `cache_prompt=false`:

| Quant | Context | Tầng ở RAM | Cache GPU | MTP | tok/s | RAM trống thấp nhất |
|---|---|---|---|---|---|---|
| IQ4_XS | 131072 | 32 | 0 | 2 | 48,1 | 2,9 GB |
| IQ3_S | 131072 | 31 | 0 | 2 | 37,3 | 4,9 GB |
| IQ3_S | 96000 | 30 | 0 | 2 | 38,8 | 6,5 GB |
| IQ3_S | 96000 | 30 | 0 | 1 | 42,6 | 6,9 GB |
| IQ3_S | 96000 | 30 | 0 | tắt | 38,5 | 7,2 GB |
| IQ3_S | 96000 | 35 | 3000 MiB | tắt | 61,0 | 5,4 GB |
| IQ3_S | 96000 | 35 | 1800 MiB | 2 | 65,4 | 4,9 GB |
| **IQ3_S** | **96000** | **35** | **1800 MiB** | **1** | **65,9** | **4,8 GB** (cấu hình mặc định) |
| IQ3_S | 96000 | 37 | 2500 MiB | 2 | 69,6 | 4,3 GB |
| IQ3_S | 96000 | 35 | 1800 MiB, cpu-share 0,3 | 2 | 60,2 | 4,2 GB |

Đo khác:

- Prefill ~17,8K token: ~640 tok/s cho cả IQ4_XS lẫn IQ3_S (cấu hình đặt tĩnh). Sinh chữ sau prompt dài vẫn ~36-57 tok/s.
- Thời gian nạp ~24 giây từ NVMe khi file đã nằm trong cache đĩa.
- Luồng CPU: mặc định (14) là nhanh nhất. `-t 6` hoặc `-t 12` ghim vào nhân P, hay `-t 8`, đều chậm hơn 2-6 tok/s.
- Qua omp: prompt hệ thống của omp ~10K token, lượt đầu ~57 giây (prefill + suy nghĩ), các lượt sau 17-23 giây
  nhờ cache tiền tố. Ảnh 1080p qua omp ~6 giây.
- Tỉ lệ nhận token MTP ~42-68% tuỳ loại prompt; MTP 1 nhanh hơn hoặc bằng MTP 2 trên máy này.

## Bẫy đã gặp

- **Đặt `-ot` hoặc `-ngl` bằng tay thì `--fit` (tự chia GPU/CPU) bị tắt.** Thiếu `--n-cpu-moe` thì toàn bộ
  expert lên GPU. Trên Windows phần dư tràn sang "shared GPU memory" (tức RAM), máy gần treo và người dùng
  thấy "quá tải RAM". Trên Linux sẽ là lỗi hết bộ nhớ CUDA. Script luôn truyền `-ngl` và `--n-cpu-moe`.
- **Windows + `--load-mode mmap`**: các trang mmap của tensor đã chép lên GPU vẫn nằm trong working set
  (~8 GB), RAM phình dần khi sinh chữ cho tới khi cạn. Dùng `LOAD_MODE=none`. Trên Linux, mmap đi qua page
  cache có thể bị thu hồi nên có thể tiết kiệm RAM hơn, nhưng **chưa đo**; đổi thì đo bằng bench.
- Với `LOAD_MODE=none`, expert ở RAM là bộ nhớ pinned (CUDA host). Trên Windows nó hiện trong bộ đếm
  "shared GPU memory" của Task Manager (12-15 GB tuỳ quant). Đó **không** phải tràn VRAM; tràn VRAM thật là khi
  VRAM dedicated chạm trần.
- `--moe-cache-cpu-share` > 0 (để CPU tự tính một phần expert không có trong cache) chậm hơn trên máy này.
- **reasoning_effort**: chat template chỉ nhận `xhigh`, `high`, `low`, `off`. Gửi `medium` thì server báo
  lỗi. Không gửi thì template dùng `high`. Client như omp phải khai đúng danh sách này.
- Proxy cũ đọc `resp.read(65536)` làm SSE bị dồn cục (chữ hiện từng đợt). Bản trong repo dùng `read1`; có test.
- Cổng 8080/8081 đã bị chiếm (một bản server khác đang chạy) thì run script dừng với lỗi rõ ràng, không chạy chồng.
- WSL2 ở chế độ mạng NAT: từ WSL gọi server trên Windows qua IP gateway (`ip route | grep default`),
  không phải `127.0.0.1`; IP này có thể đổi sau khi khởi động lại. Server phải nghe `HOST=0.0.0.0`.

## Mở ra mạng

- `HOST=0.0.0.0` + `API_KEY=<chuỗi ngẫu nhiên dài>`. Khoá đi vào server qua biến môi trường `LLAMA_API_KEY`
  của riêng tiến trình server, không hiện trên dòng lệnh. `/health` không cần khoá.
- Proxy chuyển nguyên header `Authorization` xuống llama-server.
- Nên đặt sau reverse proxy có TLS nếu đi qua Internet.

## Kiểm tra sau khi chạy

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Thủ đô của Việt Nam là gì?"}],"max_tokens":400}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"]); print(d["timings"])'
```

`timings.predicted_per_second` là tốc độ sinh chữ, `prompt_per_second` là tốc độ prefill,
`draft_n_accepted / draft_n` là tỉ lệ nhận token MTP.

Server có `/slots` để xem số token prompt và cache của lượt gần nhất.

## Cấu hình omp

Mẫu ở `examples/omp-models.example.yml`. Thêm provider vào `~/.omp/agent/models.yml`, rồi đặt
`modelRoles.default: qwen4-local/qwen4-35b-a3b` trong `~/.omp/agent/config.yml` nếu muốn dùng mặc định.
Thử nhanh: `omp -p --model qwen4-local/qwen4-35b-a3b "1+1=?"`.

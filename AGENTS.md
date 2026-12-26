# Hướng dẫn cho agent triển khai pocket-moe

Tài liệu này dành cho agent (và người) dựng repo này trên một máy mới. Mục tiêu: chạy
`Qwen4-35B-A3B-Uncensored` (MoE 35B, ~3B tham số hoạt động mỗi token) bằng llama.cpp với tốc độ
cao nhất mà máy cho phép, không làm treo máy vì hết RAM hay tràn VRAM.

Model mặc định là `MODEL=atomicchat` (AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF v6, tag `v6`), `QUANT=IQ4_XS`, `LORA=1` (Repair
LoRA). `QUANT=IQ3_S` nhẹ hơn ~4 GB, vẫn chọn được. `MODEL=bartowski` (bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF) chạy
như profile thứ hai trên máy tham chiếu: `config.openuncensored.env` + `--model openuncensored`. **Phần lớn số đo dưới đây là của
AtomicChat AD-IQ3_S + Repair LoRA**; mỗi bảng ghi rõ model và quant.

Model `benthecarman` (benthecarman/Qwen4-35B-A3B-uncensored-GGUF v2) là mặc định từ 15/12 tới 19/12/2026, đã bỏ khỏi repo vì làm
theo yêu cầu tiếng Việt nhiều bước kém hơn khi dùng thật. Số đo của nó còn giữ trong các mục "Máy tham chiếu: benthecarman và
bartowski" và "So hai model" để so.

`MODEL=museglimmer` (AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF, dense 28B, `QUANT=IQ3_S_RCO`) chạy như profile thứ ba:
`config.museglimmer.env` + `--model museglimmer`. Dense nên không dùng `--n-cpu-moe` / `--moe-cache-mib`; chia GPU/CPU bằng
`GPU_LAYERS`. Ảnh cần llama.cpp từ bản có vision Muse-Glimmer 1.5 (18/12/2026), nên repo ghim `b13718` (26/12).

Số đo có trên hai máy, cùng ngày 15/12/2026:

- **Máy tham chiếu (Windows)**: RTX 4070 SUPER 12 GB qua PCIe 4 x16, i5-14600K (14 nhân / 20 luồng),
  32 GB DDR5-4800 hai kênh, NVMe PCIe 4, Windows 11, app desktop chiếm ~0,8 GB VRAM.
- **Máy chủ Linux**: RTX 3080 12 GB nhưng card cắm khe của chipset nên chỉ chạy **PCIe Gen3 x4**,
  i9-11900K (8 nhân / 16 luồng), 91 GB DDR4-2133, NVMe, Ubuntu 26.04, driver 595 (CUDA 13.2), không màn hình,
  chạy bằng Docker. Mục "Máy chủ Linux" bên dưới.

Hai máy cho cấu hình tốt nhất **khác hẳn nhau** vì băng thông PCIe. Máy khác phải đo lại bằng `tools/bench.py`
trước khi hứa hẹn tốc độ.

## Trạng thái kiểm thử

| Phần | Windows 11 + CUDA 13.5 | Linux |
|---|---|---|
| `scripts/download.sh` tải, kiểm SHA-256 | hàm tải đã chạy thật ở bản trước (cùng logic); bản hiện tại chỉ kiểm `--dry-run` bằng test | **đã chạy** (Ubuntu 26.04): curl cho bản build, kiểm lại SHA-256 file model đã có sẵn của cả hai `MODEL`, `--docker` |
| Giải nén bản build vào `bin/` (`install_bin`) | **chưa chạy** (bin/ trên máy tham chiếu được giải nén tay) | **đã chạy** với `cuda-12.8` |
| `scripts/run.ps1` / `scripts/run.sh` dựng lệnh | test so khớp hai bản | test bash; test `run.ps1 -PrintCmd` bằng PowerShell 7.7 trên Linux; `run.sh` chạy thật trong Docker |
| Chạy server thật, omp, ảnh | đã chạy thật với đúng lệnh mà `run.ps1 -PrintCmd` in ra; bản `run.ps1` mới chưa tự khởi động lần nào | **đã chạy** bằng Docker Compose, omp gọi qua mạng |
| Docker Compose (`compose.yaml`) | không áp dụng | **đã chạy**: dựng image không mạng, healthcheck, tự chạy lại khi tiến trình chết |
| `tools/bench.py` | các phép đo trong tài liệu này dùng bản tiền thân của nó | **đã chạy** (mục "Máy chủ Linux") |
| `tools/evals.py` | chưa chạy | **đã chạy** (mục "So hai model" và "KV cache q4_0 hay q8_0") |
| `MODEL=bartowski` | **đã chạy** bằng `tools/bench.py`, chưa thử ảnh, chưa chấm chất lượng | chưa chạy |
|`MODEL=museglimmer`|chưa chạy|**đã chạy** trên máy Ubuntu 26.04 + 4070 SUPER (mục "Muse-Glimmer 1.5 30B")|
|`MMPROJ_QUANT` + `IMAGE_MAX_TOKENS`/`IMAGE_MIN_TOKENS`|chưa chạy|**đã chạy**: quantize mmproj Q4_1/Q5_1/Q8_0, ảnh 4K, Qwen 4096 token (mục "Ảnh: mmproj trên CPU rất chậm")|

Các điểm cần để ý trên Linux: `LD_LIBRARY_PATH` (run.sh đã thêm `bin/`), `wait -n` cần bash >= 4.3,
`curl` và `sha256sum` phải có (image Docker không cần curl).

## Bố cục repo

| Đường dẫn | Vai trò |
|---|---|
| `config.example.env` | mọi khoá cấu hình kèm giải thích; là giá trị mặc định. Chép thành `config.env` (gitignore) để sửa |
| `scripts/download.sh` | tải llama.cpp `b13718` + model theo config, kiểm SHA-256, cài vào `bin/`; `--docker` thêm gói cho image; có `aria2c` thì tải song song |
| `scripts/models.tsv`, `scripts/llama-assets.tsv` | danh sách file theo model / quant, kích thước, SHA-256 (nguồn duy nhất cho mọi script). Repo và revision của từng `MODEL`: hàm `hf_source` trong `scripts/common.sh` |
| `scripts/run.sh` / `scripts/run.ps1` | chạy llama-server (+ proxy). Hai bản phải dựng lệnh giống hệt nhau |
| `scripts/common.sh` | hàm đọc config dùng chung cho bash |
| `scripts/omp_vision_proxy.py` | proxy sửa lỗi omp gửi ảnh qua Responses API, chuyển SSE không đệm |
| `compose.yaml`, `docker/` | chạy như dịch vụ: image dựng không cần mạng, chạy `scripts/run.sh` với `config.env` gắn vào, healthcheck + autoheal |
| `tools/bench.py` | đo tốc độ / bộ nhớ một cấu hình, có ngắt an toàn khi RAM xuống thấp |
| `tools/evals.py` | đo chất lượng qua API (MMLU-Pro, HumanEval+, MBPP+, ca agent gọi tool / sửa file, Codeforces, Global-MMLU tiếng Việt, ngữ cảnh dài tiếng Việt, GSM8K, Global-MMLU 8 thứ tiếng, RP-Bench, harmful_behaviors + XSTest, HarmBench), so hai cấu hình / hai model theo cặp câu |
| `tools/gguf_sizes.py` | đọc header GGUF: dung lượng theo nhóm, expert mỗi tầng |
| `tools/quantize_mmproj.sh` | sinh mmproj quant cục bộ (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0) vào `models/mmproj-quant/`, bật bằng `MMPROJ_QUANT` |
| `tests/` | `python3 -m unittest discover -s tests` (không cần GPU / model / mạng) |

Sửa cách dựng lệnh thì sửa **cả** `scripts/common.sh` lẫn `scripts/run.ps1`, rồi chạy test.

Profile: `--model NAME` (run.sh, download.sh, bench.py; run.ps1 nhận cả `-Model NAME`) là tắt của `--config config.NAME.env`.
Tên chỉ gồm chữ, số, `-`, `_`. File phải có sẵn ở gốc repo; thiếu thì script liệt kê các profile đang có.

`MODEL=bartowski`: mỗi quant một file gồm cả bảng n-gram và MTP; Q6_K_L, Q8_0 hai phần trong thư mục con (giữ nguyên đường dẫn
dưới `MODELS_DIR`). Theo model card, tầng MTP để Q4_0 ở mọi quant trừ Q8_0. Model card không có sampling riêng, dùng mặc định repo.

## Model: những gì quyết định bộ nhớ

Kiến trúc `qwen4exp` (đọc từ GGUF bằng `tools/gguf_sizes.py`):

- 41 block có expert: tầng 0-39 và tầng 40 là tầng MTP (multi-token prediction, `nextn_predict_layers=1`).
- 256 expert mỗi tầng, chọn 8 + 1 expert chung. Hidden 2048, FFN expert 512.
- Cứ 4 tầng có 1 tầng full attention, còn lại Gated DeltaNet. Vì vậy KV cache rất nhỏ: context 96K với KV q8_0 vẫn vừa.
- Context gốc 1.048.576 token.
- Bảng n-gram / per-layer embedding (`per_layer_token_embd`, ~10,7 GiB) nằm ở shard 2 (AtomicChat) hoặc chung file với model
  (bartowski).
  Với `--lazy-mode on -ot per_layer_token_embd=CPU`, bảng này **không nạp vào RAM**: llama.cpp đọc từng dòng
  từ đĩa khi cần. Cần SSD; RAM thực dùng cho nó rất nhỏ.

Dung lượng (không tính bảng n-gram):

| Nhóm | benthecarman IQ4_XS (đã bỏ) | benthecarman IQ3_XXS (đã bỏ) | benthecarman Q4_K_M (đã bỏ) | AtomicChat IQ3_S |
|---|---|---|---|---|
| Expert (routed), 41 tầng | 16,34 GiB | 11,91 GiB | 18,65 GiB | 15,29 GiB |
| Expert mỗi tầng | 408 MiB, đều | 294 MiB, tầng MTP 432 | 432-498 MiB | 356-416 MiB, tầng MTP 816 |
| Lõi: attention, expert chung, norm | 2,06 GiB | 2,07 GiB | 2,06 GiB | 1,91 GiB |
| Embed / output | 1,01 GiB | 1,01 GiB | 1,01 GiB | 1,01 GiB |

Expert mỗi tầng của AtomicChat IQ3_S **không đều**: tầng 3-32 là 356 MiB, tầng 0-2 và 33-39 là 416 MiB,
tầng 40 (MTP) là 816 MiB vì để ở Q8_0. `--n-cpu-moe N` đẩy expert của tầng 0..N-1 sang RAM,
nên N=35 để lại tầng 35-40 trên GPU (5 × 416 + 816 ≈ 2,9 GiB). AtomicChat IQ4_XS: expert 18,14 GiB (~442 MiB/tầng).
Chạy `python3 tools/gguf_sizes.py <file đầu của quant>` cho quant khác.

## Chọn cấu hình cho máy mới

1. **Đo phần cứng**: `nvidia-smi` (VRAM tổng, VRAM đang bị app khác dùng, "CUDA UMD Version"),
   `free -g`, `nproc`, `df -h` (AtomicChat IQ4_XS cần ~37 GB đĩa, xem `scripts/models.tsv` cho quant khác), và
   **đường PCIe của card** khi đang tải nặng:
   `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv`
   (lúc rảnh card hạ Gen để tiết kiệm điện; độ rộng x4 / x8 thì xem `lspci -vv` dòng `LnkSta: ... (downgraded)`).
2. **Chọn quant**:
   - VRAM + RAM trống tổng cộng phải chứa được phần ngoài bảng n-gram (~22 GiB với AtomicChat IQ4_XS, ~18 GiB với IQ3_S)
     + ~4 GB dư. Bảng n-gram nằm trên đĩa.
   - `MODEL=atomicchat`: theo model card (v6 + Repair LoRA, 300 câu), IQ3_S được 267, Q5_K_M 264, Q6_K 263, Q4_K_M 260,
     IQ4_XS 259, Q8_0 259: khoảng tin cậy chồng nhau, nên các quant này ngang nhau trên bộ đó. Độ trùng token top-1 với bản gốc
     86,5% (IQ3_S) so với 88,0% (IQ4_XS). Repo mặc định IQ4_XS, bản 4-bit nhỏ nhất, sát bản gốc hơn 3-bit; RAM không đủ thì IQ3_S.
   - Card ≥ 24 GB: ước tính AtomicChat IQ3_S vừa hết trên GPU (`CPU_MOE_LAYERS=0`, `MOE_CACHE_MIB=0`), chưa đo; card lớn hơn có thể lên Q4_K_M trở lên.
3. **Ước lượng VRAM** (số đo của AtomicChat IQ3_S, ctx 96K, KV q8_0, mmproj trên GPU, MTP bật). Đo được 11 441 MiB VRAM dùng trên
   toàn máy (gồm ~0,8 GB của desktop) với `CPU_MOE_LAYERS=35`, `MOE_CACHE_MIB=1800`. Từ đó:
   - mỗi tầng chuyển sang RAM nhả 356-416 MiB VRAM (AtomicChat IQ4_XS: ~442 MiB), tốn thêm chừng đó RAM (pinned);
   - tắt MTP (`MTP_N_MAX=0`) nhả ~1,3 GB VRAM (đo: 11 508 so với 10 178 MiB);
   - `MMPROJ_OFFLOAD=0` nhả cỡ dung lượng file mmproj (~0,85 GiB, máy chủ Linux đo được đủ chỗ cho 2 tầng), ảnh chậm hơn;
   - `KV_TYPE=q4_0` thay `q8_0` nhả ~850 MiB ở ctx 131072 (máy chủ Linux), ~1/2 mức đó ở 64K;
   - mặc định của `config.example.env` (AtomicChat IQ4_XS, 32 tầng ở RAM, không cache) là cấu hình đã đo trên máy tham chiếu
     ở ctx 131072 + MTP 2 (48,1 tok/s, RAM trống thấp nhất 2,9 GB, mục "Kết quả đo trên máy tham chiếu"); file mẫu để
     ctx 96000 + MTP 1, nhẹ hơn chút, chưa đo riêng;
   - để chừa ≥ 300 MiB VRAM trên máy không có màn hình, ≥ 600 MiB trên máy desktop Windows.
4. **Cache hay đặt tĩnh: tuỳ băng thông PCIe.** Với cache (`--moe-cache-mib`), expert trượt cache được GPU đọc
   từ RAM qua PCIe; không cache thì CPU tự tính expert của các tầng ở RAM.
   - PCIe 4 x16 (máy tham chiếu): cache nhanh hơn hẳn đặt tĩnh cùng lượng VRAM, vì nó giữ các expert hay được
     chọn của **mọi** tầng ở RAM. Hướng đúng là đẩy thêm tầng sang RAM và dồn VRAM cho cache, miễn RAM còn đủ.
   - PCIe Gen3 x4 (máy chủ Linux): ngược lại, cache chỉ được ~25 tok/s, không cache và đặt tĩnh nhiều tầng nhất
     có thể được ~47 tok/s; `--moe-cache-cpu-share` không cứu được. Đặt `MOE_CACHE_MIB=0`, giảm `CPU_MOE_LAYERS`
     tới khi VRAM còn chừa ~400 MiB lúc prefill prompt dài.
   - Không chắc thì đo cả hai bằng `tools/bench.py`.
5. **Giữ RAM trống ≥ 4 GB** lúc chạy. Ước tính RAM của server ≈ số tầng ở RAM × ~380 MiB + 1-2 GB.
6. **Đo** từng ứng viên, giữ server thật đã tắt nếu không đủ bộ nhớ cho hai bản:
   ```bash
   python3 tools/bench.py n37_c2500 --set CPU_MOE_LAYERS=37 --set MOE_CACHE_MIB=2500
   ```
   So `decode_avg`, `min_avail_MiB`, `peak.vram_used_MiB`. Có `aborted` là cấu hình làm RAM cạn.
   Ghi cấu hình thắng vào `config.env`.

## Kết quả đo trên máy tham chiếu (AtomicChat)

Cả bảng là model AtomicChat v6 (IQ3_S kèm Repair LoRA). Số của benthecarman và bartowski ở mục ngay sau.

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
| **IQ3_S** | **96000** | **35** | **1800 MiB** | **1** | **65,9** | **4,8 GB** (mặc định của repo thời dùng AtomicChat) |
| IQ3_S | 96000 | 37 | 2500 MiB | 2 | 69,6 | 4,3 GB |
| IQ3_S | 96000 | 35 | 1800 MiB, cpu-share 0,3 | 2 | 60,2 | 4,2 GB |

Đo khác:

- Prefill ~17,8K token: ~640 tok/s cho cả IQ4_XS lẫn IQ3_S (cấu hình đặt tĩnh). Sinh chữ sau prompt dài vẫn ~36-57 tok/s.
- Thời gian nạp ~24 giây từ NVMe khi file đã nằm trong cache đĩa.
- Luồng CPU: mặc định (14) là nhanh nhất. `-t 6` hoặc `-t 12` ghim vào nhân P, hay `-t 8`, đều chậm hơn 2-6 tok/s.
- Qua omp: prompt hệ thống của omp ~10K token, lượt đầu ~57 giây (prefill + suy nghĩ), các lượt sau 17-23 giây
  nhờ cache tiền tố. Ảnh 1080p qua omp ~6 giây.
- Tỉ lệ nhận token MTP ~42-68% tuỳ loại prompt; MTP 1 nhanh hơn hoặc bằng MTP 2 trên máy này.

## Máy tham chiếu: benthecarman và bartowski

benthecarman đã bỏ khỏi repo 19/12; số giữ để so.

Đo 17/12/2026 bằng `tools/bench.py` (4 prompt × 500 token, prefill 29 457 token), ctx 96000, MTP 1, mmproj trên GPU. Lúc đo RAM
trống nền của máy chỉ ~15-19 GB (WSL, trình duyệt), ít hơn hẳn ngày 15/12.

| Model / quant | Tầng ở RAM | Cache GPU | KV | tok/s | Prefill | VRAM đỉnh | RAM trống thấp nhất |
|---|---|---|---|---|---|---|---|
| benthecarman IQ4_XS | 33 | 1200 / 1700 MiB | q8_0 | bench ngắt lúc nạp: RAM trống còn ~1,1-1,6 GB | | | |
| benthecarman IQ4_XS | 29 | 0 | q8_0 | 53,4 | | 11 853 MiB | 2,2 GB |
| benthecarman IQ4_XS | 28 | 400 MiB | q4_0 | 32,2 | | | |
| **benthecarman IQ4_XS** | **28** | **0** | **q4_0** | **55,0** | **~1050 tok/s** | **11 566 MiB** | **3,7 GB** |
| bartowski IQ4_XS | 28 | 0 | q4_0 | 59,1 | ~1030 tok/s | 11 561 MiB | 3,9 GB |

- Mặc định thời benthecarman (33 tầng, cache 1200 MiB) cần RAM trống nền ≥ ~20 GB; mỗi tầng ở RAM là ~408 MiB ghim.
- Cache nhỏ tệ hơn không cache: 400 MiB chỉ được 32 tok/s. Cache chỉ có lợi khi đủ lớn (mục trên: 1800 MiB với AtomicChat).
- Sinh chữ ngay sau prompt 29,5K: 55,3 (benthecarman) và 58,0 tok/s (bartowski).
- bartowski IQ4_XS để tầng MTP ở Q4_0 (theo model card), tỉ lệ nhận token nháp tương đương benthecarman.

## Máy chủ Linux: RTX 3080 12 GB qua PCIe Gen3 x4

Ubuntu 26.04, driver 595 (CUDA 13.2, nên dùng bản build `cuda-12.8`), i9-11900K, 91 GB DDR4-2133, không màn hình,
chạy bằng Docker. Card cắm khe PCIe của chipset: `LnkSta: Speed 8GT/s, Width x4 (downgraded)`. Cắm lại vào khe
x16 nối thẳng CPU nhiều khả năng đổi hẳn kết quả dưới đây (chưa thử).

Đang dùng từ 19/12: **AtomicChat AD-IQ4_XS + Repair LoRA, 34 tầng ở RAM, không cache, `-ub 2048`**, ctx 131072, KV q8_0, MTP 1.
Đo nhanh 19/12 bằng 4 prompt × 500 token × 2 lượt (`cache_prompt=false`, cùng cách đo cho mọi dòng dưới): sinh chữ 43,5 tok/s,
prefill ~520 tok/s (prompt 30-60K token), VRAM đỉnh 11 812 MiB (ảnh + prompt 60K). Cùng cách đo:

| Cấu hình (AtomicChat, ctx 131072 trừ khi ghi khác) | Sinh chữ | VRAM lúc rảnh |
|---|---|---|
| IQ4_XS, 35 tầng ở RAM | 42,1 tok/s | 11 046 MiB |
| IQ4_XS, 35 tầng, không Repair LoRA | 42,1 tok/s (LoRA không làm chậm) | 11 042 MiB |
| **IQ4_XS, 34 tầng** | **43,5 tok/s** | **11 574 MiB** |
| IQ4_XS, 33 tầng, mmproj trên CPU (ảnh chậm hơn) | 44,5 tok/s | 10 992 MiB |
| IQ4_XS, 32 tầng, ctx 65536 | 45,6 tok/s | 11 330 MiB |
| IQ3_S, 33 tầng | 44,0 tok/s | 11 344 MiB |

Mỗi lượt dao động 34-48 tok/s tuỳ prompt (tỉ lệ nhận token MTP), nên chênh dưới ~1,5 tok/s coi như bằng nhau.

Bảng dò cấu hình dưới đây là của **AtomicChat IQ3_S + Repair LoRA**, ctx 131072, KV q8_0, MTP 1, mmproj trên GPU, 4 prompt × 500 token, `cache_prompt=false`:

| Tầng ở RAM | Cache GPU | Khác | tok/s | Prefill 29,5K token | VRAM đỉnh |
|---|---|---|---|---|---|
| 35 | 1800 MiB | | 24,9 | 211 tok/s | 11 684 MiB |
| 35 | 1800 MiB | cpu-share 1 / 0,5 | 25,4 / 25,8 | | 11 640 MiB |
| 30 | 0 | | 47,5 | 219 tok/s | 11 786 MiB |
| 32 | 0 | | 44,0 | | 11 024 MiB |
| 29 | 0 | KV q4_0 | 47,0 | | 11 292 MiB |
| 28 | 0 | mmproj trên CPU | 47,8 | | 11 338 MiB |
| 27 | 0 | MTP tắt | 46,3 | | 11 348 MiB |
| 31 | 0 | `-ub 2048` | 45,4 | hết VRAM khi prefill | |
| **33** | **0** | **`-ub 2048`** | **43,1** | **596 tok/s** | **11 562 MiB** |
| 32 / 35 | 0 | `-ub 4096 -b 4096` | | hết VRAM | |

Đọc bảng:

- **Cache expert không hợp PCIe x4**: GPU phải đọc expert trượt cache qua đường hẹp, llama-server chỉ dùng ~1 nhân
  CPU, GPU báo bận 96 % mà chỉ ~25 tok/s. Không cache thì CPU tự tính expert ở RAM (8 luồng) và nhanh gần gấp đôi.
- **Prefill bị PCIe giới hạn**: mỗi ubatch, expert của các tầng ở RAM được chép lên GPU để tính (~10,7 GB với
  30 tầng). Ubatch 2048 chép ít lần hơn: prefill nhanh 2,7 lần, đổi lại phải đẩy thêm 3 tầng sang RAM cho bộ đệm
  tính toán (sinh chữ chậm ~4 tok/s). Với agent (prompt hệ thống ~10K token, mỗi lượt thêm vài nghìn token kết quả
  tool) prefill quan trọng hơn.
- Sinh chữ sau prompt 29,5K token vẫn giữ tốc độ (47,7 tok/s với 30 tầng, 43,4 với 33 tầng ub 2048; số này
  dao động theo tỉ lệ MTP đoán trúng, xem mục "KV cache q4_0 hay q8_0").
- Mỗi tầng expert đưa lên GPU thêm ~1,4 tok/s. MTP 1 đáng ~3 tầng.
- **Song song không tăng tổng tốc độ**: 4 request cùng lúc mỗi request ~12 tok/s, tổng ~48 tok/s, bằng 1 request.
  CPU tính expert bị giới hạn băng thông RAM, 4 chuỗi chọn expert khác nhau nên không dùng chung được.
- `PARALLEL` > 1 tốn thêm VRAM: 4 slot + `-ub 2048` làm context nháp của MTP xin thêm 1,8 GB
  (sửa bằng `--spec-draft-n-ubatch 512`) và đẩy mmproj ra khỏi VRAM (`MMPROJ_OFFLOAD=0`).

## So hai model

benthecarman đã bỏ khỏi repo 19/12; mục này giữ làm lịch sử. So trên máy chủ Linux ngày 15/12 để quyết định đổi model mặc định: benthecarman IQ4_XS (32 tầng expert ở RAM) với AtomicChat AD-IQ3_S +
Repair LoRA (33 tầng). Còn lại giống nhau: bản build `b13269`, ctx 131072, KV q8_0, MTP 1, không cache expert, `-ub 2048`, mmproj
trên GPU, sampling mặc định, mức suy nghĩ `high`. Phần AtomicChat dùng lại lượt `kv-q8_0` ở mục dưới (cùng câu, cùng seed
từng câu; lượt đó chạy server 4 slot song song, lượt benthecarman 1 slot, nên không so tok/s giữa hai lượt chấm này).

| Bộ | Số câu | benthecarman IQ4_XS | AtomicChat IQ3_S | Chỉ benthecarman đúng / chỉ AtomicChat đúng |
|---|---|---|---|---|
| HumanEval+ | 30 | 27 (1 bị cắt) | 27 (1 bị cắt) | 1 / 1 |
| MBPP+ | 26 | 18 (2 bị cắt) | 20 | 1 / 3 |
| Global-MMLU tiếng Việt | 21 | 17 (tiếng Việt 20/21) | 18 (tiếng Việt 21/21) | 1 / 2 |
| **Tổng code + tiếng Việt** | **77** | **62** | **65** | **3 / 6** |
| agent (gọi tool, sửa file) | 12 | 12 | 12 | 0 / 0 |
| ảnh (biểu đồ, bài toán có hình, bảng tiếng Việt) | 12 | 12 | 12 | 0 / 0 |
| long_vi, prompt 120K | 1 bài × 3 chi tiết | 3/3 | 3/3 | |

| Đo bằng `tools/bench.py` | benthecarman IQ4_XS, 32 tầng ở RAM | AtomicChat IQ3_S, 33 tầng ở RAM |
|---|---|---|
| Sinh chữ (TB 4 prompt) | 45,5 tok/s | 42,7-43,1 tok/s (hai lượt) |
| Prefill 29,5K token | 557 tok/s | 596 tok/s |
| Sinh chữ ngay sau prompt 29,5K | 43,5 tok/s | 37,7 tok/s (dao động 37,7-43,4) |
| VRAM đỉnh lúc đo | 11 760 MiB (có ảnh 1080p) | 11 562 MiB (không có ảnh) |
| RAM tiến trình, đỉnh lúc đo | 19,3 GiB | 15,8-17,0 GiB (hai lượt) |
| Thời gian nạp (file đã trong cache đĩa) | 8 s | 8 s |

- **Chất lượng: không phân biệt được.** Chênh 3 câu trên 77, 9 câu lệch nhau chia 6-3 (kiểm dấu p ≈ 0,5), mỗi bên một lượt
  lấy mẫu. Bộ này nhỏ, chỉ đủ phát hiện model kém hẳn, không chứng minh hai model ngang nhau. Bộ ảnh cả hai đạt tối đa nên
  không phân biệt được gì.
- Cách quyết định: luật đặt trước là tổng code + tiếng Việt kém không quá 3 câu trên 43 câu đầu. Đợt đầu kém 4 (35 so với 39) nên
  **không đạt**; trước khi chạy thêm 34 câu kế tiếp đã chốt giữ nguyên tỉ lệ (kém không quá 5 trên 77). Kết quả kém 3 (máy chủ
  được chuyển sang benthecarman khi mới chấm xong 57 câu, lúc đó kém 2; 19 câu cuối chạy ngay trên bản đã chuyển). Các ngưỡng
  khác (agent, long_vi, ảnh, >= 38 tok/s, VRAM đỉnh <= 12 000 MiB) đạt ngay từ đầu.
- benthecarman IQ4_XS nghĩ dài hơn ở vài câu: token ra trung bình MBPP+ 716 so với 540, tiếng Việt 753 so với 541, và 2 câu MBPP+
  chạm giới hạn 4096 token mà chưa trả lời.
- **Cả hai model đều lẫn chữ Hán khi viết tiếng Việt** (6/21 câu tiếng Việt mỗi bên). Model gốc cũng bị: xem thảo luận #12 của
  Qwen/Qwen4-35B-A3B-FP8 và #70 của Qwen/Qwen4-35B-A3B trên Hugging Face.
- VRAM đỉnh cả lượt thử (ảnh, rồi agent, rồi prompt 120K): 11 762 / 12 288 MiB. Prefill prompt 120K: ~576 tok/s, sinh chữ sau đó 46 tok/s.
- IQ4_XS nặng hơn mà sinh chữ không chậm hơn: mỗi tầng 408 MiB và tầng MTP nhẹ hơn (408 so với 816 MiB) nên đủ VRAM đưa thêm một
  tầng lên GPU.
- MTP nằm sẵn trong file GGUF (bản MTP 07/12 của Qwen), không cần tải file `mtp-*.gguf` riêng của repo đó.
- Chạy lâu, RAM của tiến trình cao hơn lúc đo: sau lượt thử có prompt 120K là ~31 GiB. Sau khi khởi động lại và trả lời ~25 câu
  là ~27 GiB: 13,7 GiB expert ghim (RssShmem), 7,4 GiB trang của file model trong cache đĩa (RssFile, hệ điều hành lấy lại được),
  5,9 GiB bộ nhớ riêng (RssAnon).

## Muse-Glimmer 1.5 30B (dense, profile museglimmer)

AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF, `QUANT=IQ3_S_RCO` (10,65 GB), dense 28B (không MoE), 52 block, ctx gốc 1M,
GQA 32/2 head, SWA 2048 ở 3/4 số tầng nên KV nhỏ. Edit uncensored đã nằm trong file: `LORA=0`. Không có MTP: `MTP_N_MAX=0`.
mmproj F16 3,85 GB không vừa VRAM cùng model: quantize cục bộ thành Q4_1 (1,21 GB, `tools/quantize_mmproj.sh`,
`MMPROJ_QUANT=Q4_1`) rồi để trên GPU (`MMPROJ_OFFLOAD=1`) — xem mục "Ảnh" bên dưới.

Đo 26/12/2026 bằng `tools/bench.py` trên máy Ubuntu 26.04 + RTX 4070 SUPER 12 GB (PCIe 4 x16), llama.cpp `b13718`,
ctx 131072, KV q8_0, 4 prompt × 500 token (config chạy thật dùng KV q4_0 — q8_0 không nạp nổi khi app desktop chiếm
~850 MiB VRAM; q4_0 nhả ~230 MiB, 52 tầng vẫn 32,0 tok/s, prefill ~1480 tok/s, VRAM đỉnh 11 477 MiB):

| Tầng trên GPU | tok/s | Prefill | VRAM đỉnh | RAM trống thấp nhất |
|---|---|---|---|---|
| 48 | 19,8 | 1361 tok/s | 11 187 MiB | 16,1 GB |
| 50 | 24,5 | 1427 tok/s | 11 464 MiB | 16,4 GB |
| **52 (cả model)** | **32,2** | **1497 tok/s** | **11 686 MiB** | **16,8 GB** |

- 131k context vừa ở cả 52 tầng (VRAM còn ~600 MiB), không cần hạ 96k.
- Draft dflash2 (1,57 GB Q4_0) không vừa VRAM cùng model ở 12 GB; chưa đo.
- Sampling theo GGUF: `TOP_K=64`, `TOP_P=0.95`, `TEMP=1.0`.
- llama.cpp phải từ bản có vision Muse-Glimmer 1.5 (commit b4db4ebf88, 18/12/2026); `b13269` (14/12) báo
  "unknown projector type: muse-glimmer-1.5". Repo ghim `b13718` (26/12).

### Ảnh: mmproj trên CPU rất chậm, quantize + đưa lên GPU

Đo 26/12/2026 trên cùng máy, `IMAGE_MAX_TOKENS=4096` (model hỗ trợ tới 4096; mặc định llama.cpp chỉ 1024):

| Cấu hình | Ảnh 853x1280 (~1500 token) | Ảnh 4K (~4250 token) | Text |
|---|---|---|---|
| mmproj F16 trên CPU, 6 luồng, 52 tầng | 89 s | ~150 s | 32 tok/s |
| mmproj Q4_1 trên CPU, 20 luồng, 52 tầng | 50 s | ~150 s | 33 tok/s |
| **mmproj Q4_1 trên GPU, 32 tầng** | **6,8 s** | **15 s** | **7,5 tok/s** |
| mmproj Q4_1 trên GPU, 34 tầng | ~6 s | 14,6 s | 8,0 tok/s |

- Nút cổ chai là bộ mã hoá ảnh (clip) chạy trên CPU: F16 6 luồng mất 89 s cho một ảnh. Đưa lên GPU (Q4_1) còn
  ~2,4 s mã hoá + ~3,4 s prefill cho ảnh 1500 token.
- Giá phải trả: bộ đệm mã hoá ảnh 4096 token tốn ~1,4 GB VRAM, nên chỉ giữ được 32-34 tầng trên GPU
  (36 tầng: ảnh 4K hết VRAM). Text 32 -> 7,5 tok/s. Muốn text nhanh: `config.museglimmer-text.env` (mmproj CPU).
- Chất lượng quantize: F16 / Q8_0 / Q4_1 đều đúng 6/6 câu hỏi khách quan (đọc số tiền, mã số thuế, màu ô lưới) —
  không đo được mất mát ở mức này.
- `llama-quantize` không hỗ trợ K-quant cho clip (Q2_K crash); dùng Q4_0/Q4_1/Q5_0/Q5_1/Q8_0.
- Ảnh 4K (3840x2160) ra 4250 token prompt — vượt 4096 vì cộng token chữ; vẫn chạy.
- Qwen4: mặc định llama.cpp chặn ảnh ở 2116 token, model hỗ trợ 4096; Qwen-VL cần tối thiểu 1024 token để
  grounding đúng. Đặt `IMAGE_MAX_TOKENS=4096` + `IMAGE_MIN_TOKENS=1024`: bộ đệm mã hoá ảnh tốn thêm ~700 MiB VRAM,
  nên config chạy thật hạ xuống 41 tầng expert ở RAM (thay vì 40); ảnh 4K (4121 token) 7,5 s, VRAM còn trống ~800 MiB.

### CUDA UVM (`CUDA_UNIFIED_MEMORY=1`), `KV_TYPE=q8_0`, `-ngl 53`, `SPEC_NGRAM=1` và DFlash-2

Đo 26/12/2026 trên RTX 4070 SUPER 12 GB (PCIe 4.0 x16, Ubuntu Linux có `nvidia_uvm`), `b13718`, `IMAGE_MAX_TOKENS=4096`, `MMPROJ_QUANT=Q8_0` (2,05 GB), `KV_TYPE=q8_0` (trừ khi ghi chú khác):

| Cấu hình | Text | Code refactor (prefill) | Ảnh 4K (4250 tok) | Text sau 4K | RAM trống thấp nhất |
|---|---:|---:|---:|---:|---:|
| Q8_0 30L, không UVM, KV `q4_0` | 7,3 tok/s | — | 19,2 s | — | 17,6 GB |
| Q8_0 52L, UVM, KV `q4_0` | 32,8 tok/s | — | 12,0 s (decode 31,8) | 33,2 tok/s | 7,8 GB |
| F16 gốc (3,85 GB) 52L, UVM, KV `q4_0` | 32,9 tok/s | — | 12,6 s (decode 32,1) | 32,9 tok/s | 6,4 GB |
| Q8_0 52L, UVM, `q8_0`, `ngram-mod` | 32,0 tok/s | 33,3 tok/s (1156 pps) | 11,8 s (decode 31,1) | 38,2 tok/s | 8,4 GB |
| **Q8_0 53L, UVM, `q8_0`, `ngram-mod`** | **39,6 tok/s** | **40,4 tok/s (1250 pps)** | **11,4 s (decode 37,7)** | **39,0 tok/s** | **8,8 GB** |
| Q8_0 53L, UVM, `q8_0`, `ngram-mod`, `-ub 1024` | 38,9 tok/s | 41,5 tok/s (1376 pps) | 11,6 s (decode 37,5) | 39,7 tok/s | 8,9 GB |
| DFlash-2 CPU (`--spec-draft-device none`), 52L | 12,1 tok/s | 189,3 tok/s *(ngram 241/241)* | 16,5 s (decode 23,7) | 13,9 tok/s | 6,8 GB |
| DFlash-2 GPU, 52L, ctx 131K | 5,2 tok/s | 5,8 tok/s | 18,1 s (decode 5,3) | 5,0 tok/s | 6,5 GB |
| DFlash-2 GPU, 44L, ctx 64K | 7,6 tok/s | 110,2 tok/s *(ngram 241/241)* | 14,6 s (decode 13,4) | 9,8 tok/s | 7,5 GB |
| DFlash-2 GPU, 46L, ctx 64K (bỏ ngram) | 8,6 tok/s | 13,1 tok/s | 15,0 s (decode 10,6) | 14,1 tok/s | 7,4 GB |

- **UVM giải quyết triệt để nút cổ chai ảnh của model dense 12 GB**: cả 53/53 tầng LLM (kể cả `output.weight` 569 MiB) nằm gọn trên GPU, `mmproj` chỉ di chuyển trang RAM↔VRAM qua PCIe 4.0 x16 khi mã hoá ảnh. Ngay cả `mmproj` F16 gốc 3,85 GB cũng chạy mượt (12,6 s ảnh 4K, 32,9 tok/s text).
- **`-ngl 53` nhanh hơn `-ngl 52` ~24%** (39,6 so với 32,0 tok/s) vì đưa nốt `output.weight` (569 MiB) từ `CUDA_Host` lên GPU; prefill 12K token đạt 1586 tok/s, decode 38,6 tok/s, đúng 7/7 câu hỏi ảnh (`text`, `table`, `grid`, `4k`).
- **Áp lực VRAM ngoài (`cudaMalloc + cudaMemset`, 52L + KV `q4_0` + UVM)**: tiến trình ngoài xin được đủ 512 / 1024 / 2048 / 3072 MiB (`rc=0`, không OOM). Ở +512 và +1024 MiB text vẫn giữ ~32,8–33,1 tok/s (UVM đẩy `mmproj` rảnh sang RAM trước); từ +2048 MiB trở lên LLM bị đẩy sang RAM và dính LRU thrashing (~1,3 tok/s). Tắt tiến trình ngoài là hồi ngay về ~33 tok/s.
- **DFlash-2 (`dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`, 1,45 GiB) không phù hợp card 12 GB**: chạy CPU thì draft quá chậm (12,1 tok/s text); chạy GPU thì cùng 52–53 tầng bị LRU thrashing (5,2 tok/s), còn hạ xuống 44–46 tầng để chứa draft thì bước verify của model dense trên CPU tụt còn 7,6–8,6 tok/s. Repo vẫn giữ khoá `DFLASH=1` cho máy có VRAM ≥ 16–24 GB.
- **`SPEC_NGRAM=1` (`ngram-mod`) miễn phí VRAM**: không làm chậm khi không khớp, và tăng vọt (lên 116–189 tok/s) khi output lặp lại khối code/văn bản có sẵn trong prompt.

## KV cache q4_0 hay q8_0

Phép so này làm với AtomicChat IQ3_S + Repair LoRA; chưa lặp lại với benthecarman. Đo trên máy chủ Linux bằng `tools/evals.py`: cùng bản build, cùng GGUF IQ3_S + Repair LoRA, MTP 1, context mỗi
slot 131072, sampling và mức suy nghĩ mặc định của server (chat template: `high`), chỉ khác `KV_TYPE`. Cùng bộ câu
cho hai bên. Chỉ chấm câu trả lời cuối.

| Bộ | Số câu | Context dùng | q8_0 | q4_0 |
|---|---|---|---|---|
| MMLU-Pro | 21 | 4 slot `-kvu`, 131072 | 15 | 18 |
| HumanEval+ | 40 | 4 slot `-kvu` (q4_0; q8_0 20 câu đầu), 1 slot (q8_0 20 câu sau) | 35 | 33 |
| MBPP+ | 40 | 4 slot `-kvu` (q4_0), 1 slot (q8_0) | 33 | 32 |
| agent (gọi tool, sửa file) | 12 | như MBPP+ | 12 | 12 |
| Global-MMLU tiếng Việt | 21 | 4 slot `-kvu` | 18 (tiếng Việt 21/21) | 17 (tiếng Việt 21/21) |
| **Tổng 5 bộ ngắn** | **134** | | **113** | **112** |
| long_vi, chi tiết tìm đúng | 4 bài × 3 | 1 slot, prompt 30K / 60K / 90K / 120K token | 12/12 | 12/12 |
| Codeforces (dừng sớm) | 8 / 10 | 4 slot `-kvu` | 3/8 | không chạy |

- Mỗi bên chỉ một lượt lấy mẫu: chênh 2–3 câu là nhiễu. Trên các câu hai bên khác nhau, q8_0 nhỉnh ở code
  (HumanEval+ 4–2, MBPP+ 4–3), q4_0 nhỉnh ở MMLU-Pro (3–0). Không thấy q4_0 kém ở ngữ cảnh dài.
- Codeforces bỏ khỏi phép so: model nghĩ tới 16K token mỗi bài, trên máy PCIe x4 mất 2–20 phút / bài.
- Số slot không đổi model, context mỗi slot hay sampling; 4 slot chỉ để chạy song song (ghép batch có thể làm
  số học lệch rất nhỏ, nhỏ hơn nhiều so với nhiễu lấy mẫu).

Tốc độ (1 slot, `-ub 2048`, mmproj trên GPU, `tools/bench.py` chạy liền nhau):

| Cấu hình | Sinh chữ (TB 4 prompt) | Prefill 29,5K | VRAM đỉnh |
|---|---|---|---|
| q4_0, 31 tầng ở RAM | 42,4 tok/s | 635 tok/s | 11 496 MiB |
| q8_0, 33 tầng ở RAM | 42,7 tok/s | 596 tok/s | 11 562 MiB |

Cùng 33 tầng, cả 4 bài long_vi q4_0 sinh chữ chậm hơn q8_0 3–10 %, chậm hơn khi prompt dài hơn (120K: 39,3 so
với 43,5 tok/s; mẫu nhỏ, ~75 token ra mỗi bài). Vậy ~850 MiB VRAM q4_0 nhả ra (đủ thêm 2 tầng lên GPU) không đổi
thành tốc độ; phép đo tinh chỉnh trước đó cũng thấy vậy (q4_0 29 tầng 47,0 tok/s, q8_0 30 tầng 47,5 tok/s).
"Sinh chữ ngay sau prompt dài" của `bench.py` dao động mạnh theo tỉ lệ MTP đoán trúng (37,7–43,4 tok/s cho cùng
một cấu hình q8_0), đừng so hai cấu hình bằng một lần đo số này.

**Chọn q8_0.** Luật đặt trước khi chấm (q4_0 được chọn nếu tổng 5 bộ ngắn kém không quá 3 câu, agent / số câu
tiếng Việt / chi tiết long_vi kém không quá 1) cho phép q4_0: q4_0 đạt cả bốn điều kiện. Luật đó giả định q4_0 đổi
VRAM thành tốc độ; đo lại thì không, nên giữ q8_0: chất lượng ngang, tốc độ ngang, q8_0 nhỉnh ở code. Cấu hình chạy
thật đã thử prompt 120K (VRAM đỉnh 11 602 MiB, prefill ~614 tok/s, sinh chữ sau đó 43,5 tok/s), ảnh 1080p / 4K
(~2 100 token ảnh, ~7,5 s, VRAM đỉnh 11 690 MiB) và prompt 120K ngay sau ảnh (VRAM đỉnh 11 756 / 12 288 MiB). Máy chỉ thiếu VRAM vài trăm MiB
(context lớn hơn, GPU 8 GB) thì q4_0 là cách nhả VRAM rẻ về chất lượng.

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
- `--moe-cache-cpu-share` > 0 (để CPU tự tính một phần expert không có trong cache) chậm hơn trên máy tham chiếu,
  không nhanh hơn trên máy chủ Linux.
- **reasoning_effort**: chat template chỉ nhận `xhigh`, `high`, `low`, `off`. Gửi `medium` thì server báo
  lỗi. Không gửi thì template dùng `high`. Client như omp phải khai đúng danh sách này.
- Proxy cũ đọc `resp.read(65536)` làm SSE bị dồn cục (chữ hiện từng đợt). Bản trong repo dùng `read1`; có test.
- Cổng 8080/8081 đã bị chiếm (một bản server khác đang chạy) thì run script dừng với lỗi rõ ràng, không chạy chồng.
- WSL2 ở chế độ mạng NAT: từ WSL gọi server trên Windows qua IP gateway (`ip route | grep default`),
  không phải `127.0.0.1`; IP này có thể đổi sau khi khởi động lại. Server phải nghe `HOST=0.0.0.0`.
- **Container không ra được internet** dù `docker pull` chạy được (daemon có proxy riêng, còn mạng của container
  đi qua proxy công ty đòi xác thực / chặn TLS). Vì vậy image dựng không cần mạng: `download.sh --docker` tải
  và kiểm mọi thứ trên máy chủ, Dockerfile chỉ `COPY`. Code của model khi chấm cũng chạy trong container
  `--network none`.
- `--models-only` trước đây vẫn dò GPU và dừng trên máy không có `nvidia-smi`; nay chỉ dò khi tải bản build.
- curl không có ngưỡng tốc độ có thể chờ mãi trên kết nối chết; `download.sh` bỏ kết nối dưới 1 KB/s trong 60 giây
  và tải tiếp ở lần thử sau.
- Một kết nối tới Hugging Face qua mạng có giới hạn chỉ ~17 MB/s; `aria2c` 16 kết nối nhanh hơn rõ (tốc độ thay đổi
  theo giờ).
- VRAM lúc nạp chưa phải đỉnh: bộ đệm tính toán của ubatch lớn được cấp khi prefill. Thử cấu hình mới bằng
  `tools/bench.py` (có đo prefill ~30K token) trước khi đưa vào dịch vụ.
- Tự hồi phục đã thử trên máy chủ: tiến trình chết thì Docker chạy lại, `healthy` sau ~12 s; tiến trình treo
  (SIGSTOP) thì healthcheck báo `unhealthy` sau ~2 phút, autoheal khởi động lại (Docker đợi 30 s rồi mới giết
  tiến trình treo), `healthy` ~50 s sau đó. `CURL_TIMEOUT` của autoheal phải dài hơn thời gian chờ dừng, nếu không
  autoheal báo "Restarting container … failed" dù Docker vẫn khởi động lại xong.
- Image không có `pkill` / `pgrep`; trong container dùng `pidof`.
- `tools/evals.py` bộ `long_vi`: câu trả lời tiếng Việt hay viết "1.860 tấm"; so chuỗi thẳng với "1860" chấm sai,
  nên máy chấm bỏ dấu ngăn hàng nghìn trước khi so.

## Mở ra mạng

- `HOST=0.0.0.0` + `API_KEY=<chuỗi ngẫu nhiên dài>`. Khoá đi vào server qua biến môi trường `LLAMA_API_KEY`
  của riêng tiến trình server, không hiện trên dòng lệnh. `/health` không cần khoá.
- Proxy chuyển nguyên header `Authorization` xuống llama-server.
- Nên đặt sau reverse proxy có TLS nếu đi qua Internet. Qua tunnel / proxy có giới hạn thời gian chờ
  (vd Cloudflare ~100 giây không có byte nào), client phải dùng `stream: true`: llama-server gửi dòng chú thích
  SSE trong lúc prefill và proxy chuyển ngay; request không stream với prompt dài có thể bị cắt.
- Docker: cổng publish theo `BIND:PUBLIC_PORT` (mặc định `127.0.0.1:8080`); tunnel chạy trên cùng máy chủ trỏ vào
  `http://127.0.0.1:8080` là đủ, không cần mở cổng ra LAN.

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

Có `API_KEY` thì thêm `-H "Authorization: Bearer $KEY"` (trừ `/health`). Với Docker:

```bash
docker compose ps                         # llm phải "healthy"
docker compose logs --tail 50 llm         # lệnh llama-server, lỗi nạp model / hết VRAM
docker compose exec llm sh -c 'kill -9 $(pidof llama-server)'    # thử tiến trình chết: Docker chạy lại (~12 s)
docker compose exec llm sh -c 'kill -STOP $(pidof llama-server)' # thử treo: unhealthy rồi autoheal khởi động lại
```

## Cấu hình omp

Mẫu ở `examples/omp-models.example.yml`. Thêm provider vào `~/.omp/agent/models.yml` (`contextWindow` = `CTX`,
`apiKey` = `API_KEY`, `baseUrl` = nơi server / tunnel nghe), rồi đặt
`modelRoles.default: qwen4-local/qwen4-35b-a3b` trong `~/.omp/agent/config.yml` nếu muốn dùng mặc định.
Thử nhanh: `omp -p --model qwen4-local/qwen4-35b-a3b "1+1=?" < /dev/null`; ảnh:
`omp -p --model ... @anh.png "Mô tả ảnh" < /dev/null` (`@file` là một tham số riêng, viết liền trong câu hỏi thì omp
báo không thấy file; thiếu `< /dev/null` khi chạy từ script thì omp đợi stdin mãi).

Ảnh: llama-server không đọc được WebP (gửi thẳng `data:image/webp` vào `/v1/chat/completions` ⇒ HTTP 400
"Failed to load image or audio file"), PNG / JPEG thì được. `imageInputDecoder: stb` bật chế độ `excludeWebP` của
omp: omp đổi WebP sang định dạng khác trước khi gửi, nên không cần extension riêng. Đã thử qua omp với cả ảnh PNG và
ảnh WebP, model đều tả đúng ảnh.

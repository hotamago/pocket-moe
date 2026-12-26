#!/usr/bin/env python3
"""Đo một cấu hình Qwen4-35B-A3B: thời gian nạp, VRAM, RAM, tốc độ sinh chữ, prefill dài, ảnh.

Lệnh llama-server lấy từ chính scripts/run.sh (Linux) hoặc scripts/run.ps1 (Windows) với
config.env + các khoá ghi đè, nên đo đúng cái sẽ chạy thật. Server đo chạy riêng ở cổng --port,
không qua proxy, không có API key. Cần tắt server đang chạy trước nếu RAM/VRAM không đủ cho hai bản.

    python3 tools/bench.py n35_c1800
    python3 tools/bench.py n37_c2500 --set CPU_MOE_LAYERS=37 --set MOE_CACHE_MIB=2500
    python3 tools/bench.py ctx64k --set CTX=64000 --reps 2 --image
    python3 tools/bench.py x --set MTP_N_MAX=0 --print-cmd        # chỉ in lệnh server

An toàn: một luồng theo dõi RAM trống, xuống dưới --min-free-mb thì tắt server ngay (tránh treo máy).
Kết quả: in một dòng JSON và ghi thêm vào results/bench.jsonl; log server ở results/bench-<tên>.log.
"""
import argparse
import base64
import json
import os
import platform
import random
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOWS = platform.system() == "Windows"
PROMPTS = [
    ("code", "Viết một hàm Python triển khai thuật toán Dijkstra với heapq, có docstring và ví dụ sử dụng."),
    ("chat", "Kể cho tôi nghe một câu chuyện ngắn về một chú mèo đi lạc ở Hà Nội vào mùa đông."),
    ("ts", "Write a TypeScript Express middleware that rate-limits requests per IP using a sliding window, with Jest tests."),
    ("reason", "Một bể nước có 2 vòi chảy vào, vòi A đầy bể trong 6 giờ, vòi B trong 9 giờ, và 1 vòi xả cạn bể "
               "trong 12 giờ. Mở cả 3 vòi thì bao lâu đầy bể?"),
]


# ---------------- bộ nhớ ----------------
def avail_ram_mib():
    if WINDOWS:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MS()
        st.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullAvailPhys // 2**20
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return None


def proc_rss_mib(pid):
    try:
        if WINDOWS:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = wintypes.HANDLE
            h = k32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ
            if not h:
                return None
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            ok = k32.K32GetProcessMemoryInfo(wintypes.HANDLE(h), ctypes.byref(pmc), pmc.cb)
            k32.CloseHandle(wintypes.HANDLE(h))
            return pmc.WorkingSetSize // 2**20 if ok else None
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def vram_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        used, total = (int(x) for x in out[0].split(","))
        return used, total
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None


# ---------------- dữ liệu thử ----------------
def long_prompt(chars=60000):
    rnd = random.Random(7)
    hosts = ["api", "db", "cache", "auth", "search", "billing", "media", "queue"]
    lines, n = [], 0
    while n < chars:
        i = len(lines) + 1
        s = (f"Bản ghi {i}: máy {rnd.choice(hosts)}-{rnd.randint(1, 40)} xử lý {rnd.randint(100, 9000)} yêu cầu, "
             f"độ trễ trung bình {rnd.randint(3, 400)} ms, {rnd.randint(0, 30)} lỗi, CPU {rnd.randint(5, 99)}%.")
        lines.append(s)
        n += len(s) + 1
    return "\n".join(lines) + "\n\nTóm tắt nhật ký trên trong 3 câu."


def synthetic_png(w=1920, h=1080):
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            row += bytes(((x * 255) // w, (y * 255) // h, 128 if (x // 64 + y // 64) % 2 else 32))
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows), 6)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


# ---------------- lệnh server ----------------
def server_cmd(args):
    if args.model:
        if not all(c.isalnum() or c in "-_" for c in args.model):
            raise SystemExit(f"tên profile chỉ gồm chữ, số, - và _: {args.model}")
        args.config = os.path.join(ROOT, f"config.{args.model}.env")
        if not os.path.isfile(args.config):
            raise SystemExit(f"không có config.{args.model}.env")
    base = args.config or os.path.join(ROOT, "config.env")
    lines = []
    if os.path.isfile(base):
        with open(base, encoding="utf-8") as f:
            lines += [x.rstrip("\r\n") for x in f if not x.strip().startswith("API_KEY=")]
    for kv in args.set:
        if "=" not in kv:
            raise SystemExit(f"--set cần dạng KEY=VALUE: {kv}")
        lines.append(kv)
    lines += ["PROXY=0", "HOST=127.0.0.1", f"PORT={args.port}", "API_KEY="]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    tmp = os.path.join(ROOT, "results", f".bench-{args.name}.env")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    if WINDOWS:
        cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
               os.path.join(ROOT, "scripts", "run.ps1"), "-Config", tmp, "-PrintCmd"]
    else:
        cmd = ["bash", os.path.join(ROOT, "scripts", "run.sh"), "--config", tmp, "--print-cmd"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    os.remove(tmp)
    if r.returncode != 0:
        raise SystemExit(f"config lỗi: {(r.stderr or r.stdout).strip()}")
    return [x for x in r.stdout.splitlines() if x != ""]


def read_effective_key(config_path, overrides, key):
    val = None
    paths = [os.path.join(ROOT, "config.example.env")]
    if config_path and os.path.isfile(config_path):
        paths.append(config_path)
    raw_lines = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            raw_lines.extend(f.readlines())
    raw_lines.extend(overrides)
    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() != key:
            continue
        v = v.split(" #", 1)[0].split("\t#", 1)[0].strip().strip('"').strip("'")
        val = v
    return val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--config", help="file config gốc (mặc định config.env nếu có)")
    ap.add_argument("--model", help="profile: dùng config.<MODEL>.env làm file config gốc")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="ghi đè một khoá config")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--image", nargs="?", const="synthetic", help="đo mã hoá ảnh (đường dẫn PNG/JPG, bỏ trống = ảnh 1080p tự tạo)")
    ap.add_argument("--min-free-mb", type=int, default=2500, help="RAM trống thấp hơn mức này thì tắt server")
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--print-cmd", action="store_true")
    args = ap.parse_args()

    cmd = server_cmd(args)
    if args.print_cmd:
        print("\n".join(cmd))
        return
    res = {"name": args.name, "set": args.set, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    env = dict(os.environ)
    env.pop("LLAMA_API_KEY", None)
    base_cfg = args.config or os.path.join(ROOT, "config.env")
    if read_effective_key(base_cfg, args.set, "CUDA_UNIFIED_MEMORY") == "1":
        env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "1"
    if not WINDOWS:
        bindir = os.path.join(ROOT, os.path.dirname(cmd[0]))
        env["LD_LIBRARY_PATH"] = bindir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    log_path = os.path.join(ROOT, "results", f"bench-{args.name}.log")
    logf = open(log_path, "w", encoding="utf-8", errors="replace")
    exe = os.path.join(ROOT, cmd[0])
    proc = subprocess.Popen([exe] + cmd[1:], stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{args.port}"
    peak = {"vram_used_MiB": 0, "rss_MiB": 0}

    def sample():
        used, total = vram_mib()
        rss = proc_rss_mib(proc.pid)
        if used:
            peak["vram_used_MiB"] = max(peak["vram_used_MiB"], used)
            peak["vram_total_MiB"] = total
        if rss:
            peak["rss_MiB"] = max(peak["rss_MiB"], rss)
        return {"vram_used_MiB": used, "vram_total_MiB": total, "server_rss_MiB": rss, "ram_avail_MiB": avail_ram_mib()}

    def watchdog():
        while proc.poll() is None:
            avail = avail_ram_mib()
            if avail is not None:
                res["min_avail_MiB"] = min(res.get("min_avail_MiB", 10**9), avail)
                if avail < args.min_free_mb:
                    res["aborted"] = f"RAM trống còn {avail} MiB < {args.min_free_mb}"
                    proc.kill()
                    return
            time.sleep(0.5)

    def post(obj, timeout=1800):
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server thoát sớm (mã {proc.returncode}), xem {log_path}")
            try:
                with urllib.request.urlopen(base + "/health", timeout=3) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t0 > args.load_timeout:
                raise RuntimeError("hết giờ chờ server")
            time.sleep(1)
        res["load_s"] = round(time.time() - t0, 1)
        res["mem_load"] = sample()
        runs = []
        for _ in range(args.reps):
            for label, p in PROMPTS:
                body = {"messages": [{"role": "user", "content": p}], "max_tokens": args.max_tokens,
                        "seed": 100 + len(runs), "cache_prompt": False}
                try:
                    t = post(body)["timings"]
                except urllib.error.HTTPError as e:
                    runs.append({"p": label, "tps": None, "err": e.code})
                    continue
                runs.append({"p": label, "n": t["predicted_n"], "tps": round(t["predicted_per_second"], 1),
                             "draft": f'{t.get("draft_n_accepted")}/{t.get("draft_n")}' if t.get("draft_n") else None})
                sample()
        res["decode"] = runs
        tps = [r["tps"] for r in runs if r.get("tps")]
        res["decode_avg"] = round(sum(tps) / len(tps), 1) if tps else None
        res["mem_decode"] = sample()
        if args.image:
            data = synthetic_png() if args.image == "synthetic" else open(args.image, "rb").read()
            mime = "image/jpeg" if args.image.lower().endswith((".jpg", ".jpeg")) else "image/png"
            t = post({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode()}},
                {"type": "text", "text": "Mô tả ảnh trong một câu."}]}], "max_tokens": 100, "cache_prompt": False})["timings"]
            res["image"] = {"prompt_n": t["prompt_n"], "prompt_ms": round(t["prompt_ms"])}
        if not args.skip_prefill:
            t = post({"messages": [{"role": "user", "content": long_prompt()}], "max_tokens": 64,
                      "cache_prompt": False})["timings"]
            res["prefill"] = {"n": t["prompt_n"], "pps": round(t["prompt_per_second"], 1),
                              "decode_after_long": round(t["predicted_per_second"], 1)}
        res["mem_end"] = sample()
    except (Exception, KeyboardInterrupt) as e:  # ghi lại lỗi để so sánh, không mất kết quả đã đo
        res["error"] = repr(e)[:300]
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
        logf.close()
    res["peak"] = peak
    if peak.get("vram_total_MiB") and peak["vram_used_MiB"] > peak["vram_total_MiB"] - 300:
        res["warn"] = "VRAM gần đầy: trên Windows phần dư tràn sang RAM chung và chậm hẳn"
    with open(os.path.join(ROOT, "results", "bench.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False))
    if "error" in res or "aborted" in res:
        sys.exit(1)


if __name__ == "__main__":
    main()

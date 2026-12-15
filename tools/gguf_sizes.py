#!/usr/bin/env python3
"""In dung lượng tensor theo nhóm và dung lượng expert mỗi tầng của file GGUF (chỉ đọc phần header).

    python3 tools/gguf_sizes.py models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf

Con số "expert mỗi tầng" là lượng VRAM nhả ra (hoặc RAM tốn thêm) khi tăng CPU_MOE_LAYERS thêm 1.
"""
import os
import re
import struct
import sys

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, f):
        self.f = f

    def rd(self, fmt):
        n = struct.calcsize(fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise SystemExit("file cụt hoặc không phải GGUF")
        v = struct.unpack(fmt, b)
        return v[0] if len(v) == 1 else v

    def rstr(self):
        n = self.rd("<Q")
        if n > 1 << 24:
            raise SystemExit("chuỗi quá dài, file lạ")
        return self.f.read(n).decode("utf-8", "replace")

    def rval(self, t):
        if t in SCALAR:
            return self.rd(SCALAR[t])
        if t == 8:
            return self.rstr()
        if t == 9:
            et, n = self.rd("<I"), self.rd("<Q")
            if n > 50_000_000:
                raise SystemExit("mảng quá dài, file lạ")
            vals = [self.rval(et) for _ in range(n)]
            return vals if n <= 8 else f"<mảng {n} phần tử>"
        raise SystemExit(f"kiểu {t} lạ")


def summarize(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: không phải GGUF")
        r = Reader(f)
        ver, n_t, n_kv = r.rd("<I"), r.rd("<Q"), r.rd("<Q")
        kv = {}
        for _ in range(n_kv):
            k = r.rstr()
            kv[k] = r.rval(r.rd("<I"))
        tensors = []
        for _ in range(n_t):
            name = r.rstr()
            nd = r.rd("<I")
            dims = [r.rd("<Q") for _ in range(nd)]
            tensors.append((name, dims, r.rd("<I"), r.rd("<Q")))
        align = kv.get("general.alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
    arch = kv.get("general.architecture", "?")
    print(f"{os.path.basename(path)}: GGUF v{ver}, {n_t} tensor, arch={arch}")
    for k, v in kv.items():
        if re.search(r"block_count|expert_(count|used|shared|feed)|context_length|embedding_length|nextn|split\.count|full_attention", k):
            print(f"  {k} = {v}")
    tensors.sort(key=lambda t: t[3])
    groups, per_layer = {}, {}
    for i, (name, _dims, _typ, off) in enumerate(tensors):
        nbytes = (tensors[i + 1][3] if i + 1 < len(tensors) else size - data_start) - off
        if "exps" in name:
            g = "expert (routed)"
            layer = int(name.split(".")[1])
            per_layer[layer] = per_layer.get(layer, 0) + nbytes
        elif "per_layer_token_embd" in name:
            g = "bảng n-gram / per-layer embedding (đọc lười từ đĩa)"
        elif name.startswith(("token_embd", "output")):
            g = "embed / output"
        else:
            g = "lõi (attention, expert chung, norm...)"
        groups.setdefault(g, [0, 0])
        groups[g][0] += nbytes
        groups[g][1] += 1
    for g, (s, n) in sorted(groups.items(), key=lambda x: -x[1][0]):
        print(f"  {s / 2**30:7.2f} GiB  {n:5d} tensor  {g}")
    if per_layer:
        vals = list(per_layer.values())
        print(f"  expert mỗi tầng: {sum(vals) / len(vals) / 2**20:.0f} MiB trung bình "
              f"({min(vals) / 2**20:.0f}-{max(vals) / 2**20:.0f}), {len(vals)} tầng có expert")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        summarize(p)

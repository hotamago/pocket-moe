"""Kiểm tra đọc config, dựng lệnh llama-server và kế hoạch tải. Không cần GPU, model hay mạng.

Chạy: python3 -m unittest discover -s tests -v
Trên Windows cần Git Bash (bash.exe của Git) cho phần bash; phần PowerShell chạy trên Windows
hoặc máy có pwsh. Thiếu shell nào thì bỏ qua phần của shell đó.
"""
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOWS = platform.system() == "Windows"
EXE = ".exe" if WINDOWS else ""


def find_bash():
    if WINDOWS:
        for c in (shutil.which("bash"), r"C:\Program Files\Git\bin\bash.exe"):
            # bash.exe trong System32 là WSL, không phải Git Bash
            if c and os.path.isfile(c) and "system32" not in c.lower():
                return c
        return None
    return shutil.which("bash")


BASH = find_bash()
PWSH = shutil.which("pwsh") or (shutil.which("powershell") if WINDOWS else None)

DEFAULT_CMD = [
    f"bin/llama-server{EXE}",
    "-m", "models/Qwen4-35B-A3B-uncensored-IQ4_XS.gguf",
    "--mmproj", "models/mmproj-BF16.gguf",
    "--host", "127.0.0.1", "--port", "8081", "--alias", "qwen4-35b-a3b", "-np", "1", "-c", "96000",
    "-fa", "on", "--jinja", "-ngl", "99", "--n-cpu-moe", "33", "--moe-cache-mib", "1200",
    "--load-mode", "none", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU", "-ctk", "q8_0", "-ctv", "q8_0",
    "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "1",
]

# Model cũ của repo vẫn chọn được bằng ba khoá này
ATOMICCHAT = "MODEL=atomicchat\nQUANT=IQ3_S\nLORA=1\n"
BARTOWSKI = "MODEL=bartowski\nQUANT=IQ4_XS\n"
ATOMICCHAT_CMD = [
    DEFAULT_CMD[0],
    "-m", "models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
    "--mmproj", "models/mmproj-Qwen4-35B-A3B-F16.gguf",
    "--lora", "models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
] + DEFAULT_CMD[5:]

OVERRIDES = (
    "# chú thích\r\n"
    "  CTX=64000   # chú thích sau giá trị\r\n"
    "MTP_N_MAX=0\r\n"
    "MOE_CACHE_MIB=0\r\n"
    "PROXY=0\r\n"
    'HOST="0.0.0.0"\r\n'
    "PORT=9000\r\n"
    "THREADS=8\r\n"
    "MMPROJ_OFFLOAD=0\r\n"
    "LORA=0\r\n"
    "MODEL=atomicchat\r\n"
    "QUANT=Q8_0\r\n"
    "MODELS_DIR=/data/models/\r\n"
    "EXTRA_ARGS=--verbose  -ub 1024\r\n"
    "\r\n"
    "CTX=72000\r\n"
)
OVERRIDES_CMD = [
    f"bin/llama-server{EXE}",
    "-m", "/data/models/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf",
    "--mmproj", "/data/models/mmproj-Qwen4-35B-A3B-F16.gguf", "--no-mmproj-offload",
    "--host", "0.0.0.0", "--port", "9000", "--alias", "qwen4-35b-a3b", "-np", "1", "-c", "72000",
    "-fa", "on", "--jinja", "-ngl", "99", "--n-cpu-moe", "33",
    "--load-mode", "none", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU", "-ctk", "q8_0", "-ctv", "q8_0",
    "-t", "8", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    "--verbose", "-ub", "1024",
]
BAD_CONFIGS = {
    "UNKNOWN_KEY=1\n": "UNKNOWN_KEY",
    "CTX=abc\n": "CTX",
    "PROXY=2\n": "PROXY",
    "QUANT=FOO\n": "FOO",
    "MODEL=foo\n": "foo",
    "QUANT=IQ3_S\n": "IQ3_S",                        # quant của model khác
    "MODEL=atomicchat\nQUANT=IQ3_XXS\n": "IQ3_XXS",
    "LORA=1\n": "LORA",                             # benthecarman không có LoRA kèm
    "KV_TYPE=q3\n": "q3",
    "THREADS=x\n": "THREADS",
    "this is not a pair\n": "KEY=VALUE",
}


def write_cfg(text):
    fd, path = tempfile.mkstemp(suffix=".env")
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return path


def run_bash(script, *args):
    return subprocess.run([BASH, os.path.join(ROOT, "scripts", script), *args],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def run_ps(*args):
    return subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                           os.path.join(ROOT, "scripts", "run.ps1"), *args],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def bash_path(p):
    return p.replace("\\", "/")


class ConfigBash(unittest.TestCase):
    def setUp(self):
        if not BASH:
            self.skipTest("không có bash")

    def cmd(self, text, *extra):
        path = write_cfg(text)
        try:
            r = run_bash("run.sh", "--config", bash_path(path), "--print-cmd", *extra)
        finally:
            os.remove(path)
        return r

    def test_default_config(self):
        r = self.cmd("")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), DEFAULT_CMD)

    def test_atomicchat_model(self):
        r = self.cmd(ATOMICCHAT)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), ATOMICCHAT_CMD)

    def test_overrides_comments_quotes_crlf_last_wins(self):
        r = self.cmd(OVERRIDES)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), OVERRIDES_CMD)

    def test_cli_extra_args_appended(self):
        r = self.cmd("", "--", "--seed", "7")
        self.assertEqual(r.stdout.splitlines(), DEFAULT_CMD + ["--seed", "7"])

    def test_bad_configs_rejected(self):
        for text, needle in BAD_CONFIGS.items():
            with self.subTest(text=text):
                r = self.cmd(text)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(needle, r.stderr)


class ConfigPowerShellMatchesBash(unittest.TestCase):
    def setUp(self):
        if not PWSH:
            self.skipTest("không có PowerShell")

    def cmd(self, text, *extra):
        path = write_cfg(text)
        try:
            return run_ps("-Config", path, "-PrintCmd", *extra)
        finally:
            os.remove(path)

    def test_same_commands_as_bash(self):
        for text, expected in (("", DEFAULT_CMD), (ATOMICCHAT, ATOMICCHAT_CMD), (OVERRIDES, OVERRIDES_CMD)):
            with self.subTest(text=text[:20]):
                r = self.cmd(text)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(r.stdout.splitlines(), expected)

    def test_cli_extra_args_appended(self):
        r = self.cmd("", "--seed", "7")
        self.assertEqual(r.stdout.splitlines(), DEFAULT_CMD + ["--seed", "7"])

    def test_bad_configs_rejected(self):
        for text, needle in BAD_CONFIGS.items():
            with self.subTest(text=text):
                r = self.cmd(text)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(needle, r.stderr)


class ModelProfileFlag(unittest.TestCase):
    """--model NAME (run.sh, download.sh) và -Model / --model (run.ps1) chọn config.NAME.env ở gốc repo."""
    NAME = "zz-unittest"

    def setUp(self):
        self.path = os.path.join(ROOT, f"config.{self.NAME}.env")
        with open(self.path, "w", encoding="utf-8", newline="\n") as f:
            f.write("CTX=1234\nALIAS=hoso\n")

    def tearDown(self):
        os.remove(self.path)

    def check(self, r):
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("-c\n1234\n", r.stdout.replace("\r", ""))
        self.assertIn("--alias\nhoso\n", r.stdout.replace("\r", ""))

    def test_bash(self):
        if not BASH:
            self.skipTest("không có bash")
        self.check(run_bash("run.sh", "--model", self.NAME, "--print-cmd"))
        self.check(run_bash("run.sh", f"--model={self.NAME}", "--print-cmd"))
        r = run_bash("run.sh", "--model", "khong-co", "--print-cmd")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(self.NAME, r.stderr)  # báo các profile đang có
        r = run_bash("download.sh", "--model", self.NAME, "--dry-run", "--models-only")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_powershell(self):
        if not PWSH:
            self.skipTest("không có PowerShell")
        self.check(run_ps("-Model", self.NAME, "-PrintCmd"))
        self.check(run_ps("-PrintCmd", "--model", self.NAME))
        r = run_ps("-Model", "khong-co", "-PrintCmd")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(self.NAME, r.stderr)


class DownloadPlan(unittest.TestCase):
    def setUp(self):
        if not BASH:
            self.skipTest("không có bash")

    def plan(self, *args, cfg=""):
        path = write_cfg(cfg)
        try:
            return run_bash("download.sh", "--config", bash_path(path), "--dry-run", *args)
        finally:
            os.remove(path)

    def fetched(self, r):
        return [line.split(" -> ")[1] for line in r.stdout.splitlines() if line.startswith("fetch ")]

    def test_backend_follows_driver_cuda_version(self):
        cases = [("linux", "13.5", "ubuntu-cuda-13.5"), ("linux", "13.0", "ubuntu-cuda-12.8"),
                 ("linux", "12.8", "ubuntu-cuda-12.8"), ("windows", "13.6", "win-cuda-13.5"),
                 ("windows", "12.6", "win-cuda-12.4")]
        for os_name, ver, needle in cases:
            with self.subTest(os=os_name, cuda=ver):
                r = self.plan("--os", os_name, "--cuda-version", ver, "--bin-only")
                self.assertEqual(r.returncode, 0, r.stderr)
                files = self.fetched(r)
                self.assertTrue(files and all(needle in f for f in files), files)

    def test_old_driver_rejected(self):
        r = self.plan("--os", "linux", "--cuda-version", "12.4")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("12.8", r.stderr)

    def test_docker_deps(self):
        r = self.plan("--os", "linux", "--cuda-version", "13.2", "--bin-only", "--docker")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("downloads/libgomp1_14.2.0-19_amd64.deb", self.fetched(r))
        self.assertIn("fetch https://deb.debian.org/debian/pool/main/g/gcc-14/libgomp1_14.2.0-19_amd64.deb", r.stdout)
        dockerfile = open(os.path.join(ROOT, "docker", "Dockerfile"), encoding="utf-8").read()
        deb = [row for row in DataTables.rows(None, "llama-assets.tsv") if row[0] == "docker"][0]
        self.assertIn(f"LIBGOMP1_DEB={os.path.basename(deb[2])}", dockerfile)
        self.assertIn(f"LIBGOMP1_SHA256={deb[4]}", dockerfile)

    def test_models_only_needs_no_gpu(self):
        r = self.plan("--models-only", "--os", "linux", cfg="LLAMA_BACKEND=auto\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("github.com", r.stdout)

    def test_models_follow_config(self):
        r = self.plan("--models-only", "--quant", "Q8_0")
        self.assertEqual(self.fetched(r), [
            "models/Qwen4-35B-A3B-uncensored-Q8_0.gguf",
            "models/mmproj-BF16.gguf"])
        r = self.plan("--models-only", "--quant", "Q8_0", cfg=ATOMICCHAT)
        self.assertEqual(self.fetched(r), [
            "models/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf",
            "models/Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf",
            "models/mmproj-Qwen4-35B-A3B-F16.gguf",
            "models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"])
        r = self.plan("--models-only", cfg=ATOMICCHAT + "MMPROJ=0\nLORA=0\n")
        self.assertEqual(self.fetched(r), [
            "models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
            "models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf"])
        r = self.plan("--models-only", "--quant", "IQ3_S")  # quant không có trong model mặc định
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("IQ3_S", r.stderr)

    def test_bartowski_paths(self):
        r = self.plan("--models-only", cfg=BARTOWSKI)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.fetched(r), [
            "models/OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf",
            "models/mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-bf16.gguf"])
        r = self.plan("--models-only", "--quant", "Q8_0", cfg=BARTOWSKI)  # quant hai phần nằm trong thư mục con
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.fetched(r)[:2], [
            "models/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q8_0/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf",
            "models/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q8_0/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf"])

    def test_download_source_matches_models_table(self):
        """URL tải dùng đúng repo + revision ghi ở đầu scripts/models.tsv."""
        with open(os.path.join(ROOT, "scripts", "models.tsv"), encoding="utf-8") as f:
            src = dict((m, (repo, rev)) for m, repo, rev in re.findall(
                r"^#\s+(\w+)\s+= (\S+) @ ([0-9a-f]{40})", f.read(), re.M))
        self.assertEqual(sorted(src), ["atomicchat", "bartowski", "benthecarman"])
        for model, cfg in (("benthecarman", ""), ("atomicchat", ATOMICCHAT), ("bartowski", BARTOWSKI)):
            with self.subTest(model=model):
                r = self.plan("--models-only", cfg=cfg)
                urls = [line.split()[1] for line in r.stdout.splitlines() if line.startswith("fetch ")]
                prefix = "https://huggingface.co/%s/resolve/%s/" % src[model]
                self.assertTrue(urls and all(u.startswith(prefix) for u in urls), urls)


class DataTables(unittest.TestCase):
    def rows(self, name):
        with open(os.path.join(ROOT, "scripts", name), encoding="utf-8") as f:
            return [line.rstrip("\n").split("\t") for line in f if not line.startswith("#")]

    def test_models_table(self):
        quants, sha_of = {"benthecarman": {}, "atomicchat": {}, "bartowski": {}}, {}
        for model, kind, file, size, sha in self.rows("models.tsv"):
            self.assertRegex(sha, r"^[0-9a-f]{64}$")
            self.assertTrue(size.isdigit())
            self.assertEqual(sha_of.setdefault(file, sha), sha, file)  # chung thư mục models/: trùng tên thì phải cùng file
            self.assertNotRegex(file, r"(^|/)\.\.(/|$)|^/|\\")  # đường dẫn tương đối, không thoát khỏi MODELS_DIR
            if not kind.startswith(("mmproj", "lora")):
                quants[model].setdefault(kind, []).append(file)
        for kind, files in quants["benthecarman"].items():  # một file gồm cả bảng n-gram và MTP
            self.assertEqual(files, [f"Qwen4-35B-A3B-uncensored-{kind}.gguf"])
        p = "OpenUncensored_Qwen4-35B-A3B-Uncensored-"
        for kind, files in quants["bartowski"].items():  # một file, hoặc hai phần trong thư mục con giữ nguyên dưới MODELS_DIR
            self.assertIn(files, ([f"{p}{kind}.gguf"],
                                  [f"{p}{kind}/{p}{kind}-0000{i}-of-00002.gguf" for i in (1, 2)]), kind)
        for kind, files in quants["atomicchat"].items():
            self.assertEqual(len(files), 2, kind)
            self.assertTrue(files[0].endswith("-00001-of-00002.gguf"), files[0])
            self.assertTrue(files[1].endswith("-00002-of-00002.gguf"), files[1])
        with open(os.path.join(ROOT, "config.example.env"), encoding="utf-8") as f:
            text = f.read()
        for model, kinds in quants.items():
            listed = re.search(rf"^#\s+{model}: (.*)$", text, re.M).group(1).split()
            self.assertEqual(listed, list(kinds))

    def test_assets_table(self):
        seen = set()
        for os_name, backend, file, size, sha in self.rows("llama-assets.tsv"):
            self.assertIn(os_name, ("linux", "windows", "docker"))
            self.assertRegex(sha, r"^[0-9a-f]{64}$")
            self.assertTrue(size.isdigit())
            if file.startswith("llama-"):
                seen.add((os_name, backend))
        self.assertIn(("linux", "cuda-13.5"), seen)
        self.assertIn(("windows", "cuda-13.5"), seen)


class BenchCommand(unittest.TestCase):
    def test_bench_uses_run_script_with_overrides(self):
        if not (PWSH if WINDOWS else BASH):
            self.skipTest("thiếu shell")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "bench.py"), "unit", "--config",
                            os.path.join(ROOT, "config.example.env"), "--set", "CPU_MOE_LAYERS=36",
                            "--set", "MTP_N_MAX=0", "--print-cmd"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertEqual(r.returncode, 0, r.stderr)
        cmd = r.stdout.splitlines()
        joined = " ".join(cmd)
        self.assertIn("--n-cpu-moe 36", joined)
        self.assertIn("--host 127.0.0.1 --port 8097", joined)
        self.assertNotIn("draft-mtp", joined)


if __name__ == "__main__":
    unittest.main()

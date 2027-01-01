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
    "-m", "models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf",
    "--mmproj", "models/mmproj-Qwen4-35B-A3B-F16.gguf",
    "--lora", "models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
    "--host", "127.0.0.1", "--port", "8081", "--alias", "qwen4-35b-a3b", "-np", "1", "-c", "96000",
    "-fa", "on", "--jinja", "-ngl", "99", "--n-cpu-moe", "32",
    "--load-mode", "none", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU", "-ctk", "q8_0", "-ctv", "q8_0",
    "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "1",
]

# Ghi rõ ba khoá của model mặc định: phải ra đúng lệnh mặc định
ATOMICCHAT = "MODEL=atomicchat\nQUANT=IQ4_XS\nLORA=1\n"
BARTOWSKI = "MODEL=bartowski\nQUANT=IQ4_XS\nLORA=0\n"
ATOMICCHAT_CMD = DEFAULT_CMD
MUSEGLIMMER = "MODEL=museglimmer\nQUANT=IQ3_S_RCO\nLORA=0\nMTP_N_MAX=0\n"
MUSEGLIMMER_CMD = [
    f"bin/llama-server{EXE}",
    "-m", "models/Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-IQ3_S_RCO.gguf",
    "--mmproj", "models/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
    "--host", "127.0.0.1", "--port", "8081", "--alias", "muse-glimmer-1.5-30b", "-np", "1", "-c", "96000",
    "-fa", "on", "--jinja", "-ngl", "99", "--n-cpu-moe", "32",
    "--load-mode", "none", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU", "-ctk", "q8_0", "-ctv", "q8_0",
    "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
]
DFLASH_CFG = (
    "MODEL=museglimmer\nQUANT=IQ3_S_RCO\nLORA=0\nMTP_N_MAX=0\n"
    "CUDA_UNIFIED_MEMORY=1\nSPEC_NGRAM=1\nDFLASH=1\nDFLASH_N_MAX=6\n"
    "DFLASH_DEVICE=none\nDFLASH_GPU_LAYERS=0\n"
)
DFLASH_CMD = [
    f"bin/llama-server{EXE}",
    "-m", "models/Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-IQ3_S_RCO.gguf",
    "--mmproj", "models/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
    "--host", "127.0.0.1", "--port", "8081", "--alias", "muse-glimmer-1.5-30b", "-np", "1", "-c", "96000",
    "-fa", "on", "--jinja", "-ngl", "99", "--n-cpu-moe", "32",
    "--load-mode", "none", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU", "-ctk", "q8_0", "-ctv", "q8_0",
    "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    "--spec-type", "ngram-mod,draft-dflash2",
    "--spec-draft-model", "models/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf",
    "--spec-draft-n-max", "6",
    "--spec-draft-device", "none",
    "-ngld", "0",
]

SPEC_EXTRA_CFG = "SPEC_NGRAM=1\nEXTRA_ARGS=--verbose  -ub 1024\n"
SPEC_EXTRA_CMD = DEFAULT_CMD[:-4] + [
    "--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "1",
    "--verbose", "-ub", "1024",
]
IMAGE_CFG = "IMAGE_MAX_TOKENS=4096\nIMAGE_MIN_TOKENS=1024\nMMPROJ_QUANT=Q4_1\n"
IMAGE_CMD = [
    f"bin/llama-server{EXE}",
    "-m", "models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf",
    "--mmproj", "models/mmproj-quant/mmproj-Qwen4-35B-A3B-F16-Q4_1.gguf",
    "--image-max-tokens", "4096", "--image-min-tokens", "1024",
    "--lora", "models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
    "--host", "127.0.0.1", "--port", "8081", "--alias", "qwen4-35b-a3b", "-np", "1", "-c", "96000",
    "-fa", "on", "--jinja", "-ngl", "99", "--n-cpu-moe", "32",
    "--load-mode", "none", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU", "-ctk", "q8_0", "-ctv", "q8_0",
    "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "1",
]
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
    "-fa", "on", "--jinja", "-ngl", "99", "--n-cpu-moe", "32",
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
    "MODEL=benthecarman\n": "benthecarman",        # model đã bỏ 19/12: báo lỗi rõ, không tải nhầm
    "QUANT=IQ3_XXS\n": "IQ3_XXS",                    # quant chỉ bartowski có
    "MODEL=bartowski\nQUANT=IQ3_S\nLORA=0\n": "IQ3_S",
    "MODEL=bartowski\nQUANT=IQ4_XS\nLORA=1\n": "LORA",   # bartowski không có LoRA kèm
    "MODEL=museglimmer\nQUANT=IQ4_XS\n": "IQ4_XS",       # museglimmer chỉ có IQ3_S_RCO
    "KV_TYPE=q3\n": "q3",
    "MMPROJ_QUANT=Q2_K\n": "MMPROJ_QUANT",               # K-quant không dùng được cho clip
    "IMAGE_MAX_TOKENS=abc\n": "IMAGE_MAX_TOKENS",
    "CUDA_UNIFIED_MEMORY=2\n": "CUDA_UNIFIED_MEMORY",
    "DFLASH=1\n": "dflash",                               # atomicchat không có dflash kèm
    "MODEL=museglimmer\nQUANT=IQ3_S_RCO\nLORA=0\nDFLASH=1\nMTP_N_MAX=1\n": "MTP_N_MAX",
    "MODEL=museglimmer\nQUANT=IQ3_S_RCO\nLORA=0\nMTP_N_MAX=0\nDFLASH=1\nDFLASH_GPU_LAYERS=foo\n": "DFLASH_GPU_LAYERS",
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

    def test_museglimmer_model(self):
        r = self.cmd(MUSEGLIMMER)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), MUSEGLIMMER_CMD)
        r = self.cmd(MUSEGLIMMER + "ALIAS=custom-id\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--alias\ncustom-id\n", r.stdout.replace("\r", ""))

    def test_overrides_comments_quotes_crlf_last_wins(self):
        r = self.cmd(OVERRIDES)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), OVERRIDES_CMD)

    def test_image_tokens_and_mmproj_quant(self):
        r = self.cmd(IMAGE_CFG)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), IMAGE_CMD)

    def test_dflash_and_ngram(self):
        r = self.cmd(DFLASH_CFG)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), DFLASH_CMD)

    def test_spec_type_keeps_extra_args_split(self):
        r = self.cmd(SPEC_EXTRA_CFG)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), SPEC_EXTRA_CMD)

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
        for text, expected in (("", DEFAULT_CMD), (ATOMICCHAT, ATOMICCHAT_CMD), (MUSEGLIMMER, MUSEGLIMMER_CMD),
                               (OVERRIDES, OVERRIDES_CMD), (IMAGE_CFG, IMAGE_CMD), (DFLASH_CFG, DFLASH_CMD),
                               (SPEC_EXTRA_CFG, SPEC_EXTRA_CMD)):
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
            "models/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf",
            "models/Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf",
            "models/mmproj-Qwen4-35B-A3B-F16.gguf",
            "models/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"])
        r = self.plan("--models-only", cfg=ATOMICCHAT + "MMPROJ=0\nLORA=0\n")
        self.assertEqual(self.fetched(r), [
            "models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf",
            "models/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf"])
        r = self.plan("--models-only", "--quant", "IQ3_S")  # quant 3-bit vẫn chọn được
        self.assertEqual(self.fetched(r)[:2], [
            "models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
            "models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf"])
        r = self.plan("--models-only", "--quant", "IQ3_XXS")  # quant không có trong model mặc định
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("IQ3_XXS", r.stderr)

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

    def test_museglimmer_paths(self):
        r = self.plan("--models-only", cfg=MUSEGLIMMER)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.fetched(r), [
            "models/Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-IQ3_S_RCO.gguf",
            "models/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf"])
        r = self.plan("--models-only", "--quant", "IQ4_XS", cfg=MUSEGLIMMER)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("IQ4_XS", r.stderr)
        r = self.plan("--models-only", cfg=MUSEGLIMMER + "DFLASH=1\n")
        self.assertEqual(self.fetched(r), [
            "models/Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-IQ3_S_RCO.gguf",
            "models/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
            "models/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"])

    def test_download_source_matches_models_table(self):
        """URL tải dùng đúng repo + revision ghi ở đầu scripts/models.tsv."""
        with open(os.path.join(ROOT, "scripts", "models.tsv"), encoding="utf-8") as f:
            src = dict((m, (repo, rev)) for m, repo, rev in re.findall(
                r"^#\s+(\w+)\s+= (\S+) @ ([0-9a-f]{40})", f.read(), re.M))
        self.assertEqual(sorted(src), ["atomicchat", "bartowski", "museglimmer"])
        for model, cfg in (("atomicchat", ""), ("bartowski", BARTOWSKI), ("museglimmer", MUSEGLIMMER)):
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
        quants, sha_of = {"atomicchat": {}, "bartowski": {}, "museglimmer": {}}, {}
        for model, kind, file, size, sha in self.rows("models.tsv"):
            self.assertRegex(sha, r"^[0-9a-f]{64}$")
            self.assertTrue(size.isdigit())
            self.assertEqual(sha_of.setdefault(file, sha), sha, file)  # chung thư mục models/: trùng tên thì phải cùng file
            self.assertNotRegex(file, r"(^|/)\.\.(/|$)|^/|\\")  # đường dẫn tương đối, không thoát khỏi MODELS_DIR
            if not kind.startswith(("mmproj", "lora", "dflash")):
                quants[model].setdefault(kind, []).append(file)
        p = "OpenUncensored_Qwen4-35B-A3B-Uncensored-"
        for kind, files in quants["bartowski"].items():  # một file, hoặc hai phần trong thư mục con giữ nguyên dưới MODELS_DIR
            self.assertIn(files, ([f"{p}{kind}.gguf"],
                                  [f"{p}{kind}/{p}{kind}-0000{i}-of-00002.gguf" for i in (1, 2)]), kind)
        for kind, files in quants["atomicchat"].items():
            self.assertEqual(len(files), 2, kind)
            self.assertTrue(files[0].endswith("-00001-of-00002.gguf"), files[0])
            self.assertTrue(files[1].endswith("-00002-of-00002.gguf"), files[1])
        for kind, files in quants["museglimmer"].items():
            self.assertEqual(files, [f"Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-{kind}.gguf"], kind)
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

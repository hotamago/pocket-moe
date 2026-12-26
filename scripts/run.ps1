# Chạy llama-server (và proxy omp nếu PROXY=1) theo config.env. Bản Windows của scripts/run.sh.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Config my.env
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Model openuncensored   # profile config.openuncensored.env (--model cũng được)
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -PrintCmd      # chỉ in lệnh llama-server
#   powershell -ExecutionPolicy Bypass -File scripts\run.ps1 --verbose      # cờ llama-server thêm
#
# Quy tắc đọc config phải giống hệt scripts/common.sh (tests/test_config.py kiểm tra điều này).
param(
    [string]$Config = "",
    [string]$Model = "",
    [switch]$PrintCmd,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Extra = @()
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$OnWindows = ($PSVersionTable.PSEdition -eq "Desktop") -or $IsWindows

function Stop-WithError([string]$Msg) { [Console]::Error.WriteLine("[LỖI] $Msg"); exit 1 }

$script:Cfg = [ordered]@{}
function Read-ConfigFile([string]$File, [bool]$AllowNew) {
    if (-not (Test-Path -LiteralPath $File -PathType Leaf)) { Stop-WithError "không thấy file config: $File" }
    $n = 0
    foreach ($raw in [System.IO.File]::ReadAllLines((Resolve-Path -LiteralPath $File).Path)) {
        $n++
        $line = $raw.Trim()
        if ($line -eq "" -or $line.StartsWith("#")) { continue }
        if ($line -cnotmatch '^([A-Z_][A-Z0-9_]*)=(.*)$') { Stop-WithError "$File dòng ${n}: không đúng dạng KEY=VALUE" }
        $key = $Matches[1]
        $val = ($Matches[2] -replace '\s+#.*$', '').Trim()
        if ($val -match '^"(.*)"$' -or $val -match "^'(.*)'$") { $val = $Matches[1] }
        if (-not $AllowNew -and -not $script:Cfg.Contains($key)) { Stop-WithError "$File dòng ${n}: khoá lạ '$key' (xem config.example.env)" }
        $script:Cfg[$key] = $val
    }
}

function Get-ModelFile([string]$Kind) {
    foreach ($l in [System.IO.File]::ReadAllLines((Join-Path $Root "scripts/models.tsv"))) {
        if ($l.StartsWith("#")) { continue }
        $c = $l.Split("`t")
        if ($c.Count -ge 3 -and $c[0] -ceq $script:Cfg["MODEL"] -and $c[1] -ceq $Kind) { return $c[2] }
    }
    return $null
}

function Join-ConfigPath([string]$Dir, [string]$File) { return ($Dir -replace '[\\/]+$', '') + "/" + $File }

# ---- profile: -Model NAME / --model NAME / --model=NAME chọn config.NAME.env ----
$rest = New-Object System.Collections.Generic.List[string]
for ($i = 0; $i -lt $Extra.Count; $i++) {
    if ($Extra[$i] -ceq "--model") {
        if ($i + 1 -ge $Extra.Count) { Stop-WithError "--model cần tên profile" }
        $Model = $Extra[$i + 1]; $i++
    } elseif ($Extra[$i].StartsWith("--model=")) { $Model = $Extra[$i].Substring(8) }
    else { $rest.Add($Extra[$i]) }
}
$Extra = $rest.ToArray()
if ($Model -ne "") {
    if ($Model -cnotmatch '^[A-Za-z0-9_-]+$') { Stop-WithError "tên profile chỉ gồm chữ, số, - và _: '$Model'" }
    $Config = Join-Path $Root "config.$Model.env"
    if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) {
        $have = (Get-ChildItem -LiteralPath $Root -Filter "config.*.env" | Where-Object { $_.Name -ne "config.example.env" } |
                ForEach-Object { $_.Name -replace '^config\.(.*)\.env$', '$1' }) -join " "
        if (-not $have) { $have = "chưa có" }
        Stop-WithError "không có config.$Model.env (profile hiện có: $have; không cờ --model thì dùng config.env)"
    }
}

# ---- đọc config: mặc định từ file mẫu, rồi config.env (hoặc -Config) ghi đè ----
Read-ConfigFile (Join-Path $Root "config.example.env") $true
if ($Config -eq "" -and (Test-Path -LiteralPath (Join-Path $Root "config.env"))) { $Config = Join-Path $Root "config.env" }
if ($Config -ne "") { Read-ConfigFile $Config $false }
$ConfigFile = if ($Config -ne "") { $Config } else { Join-Path $Root "config.example.env" }
$C = $script:Cfg
foreach ($k in "CTX", "CPU_MOE_LAYERS", "MOE_CACHE_MIB", "GPU_LAYERS", "MTP_N_MAX", "DFLASH_N_MAX", "PARALLEL", "PORT", "INTERNAL_PORT") {
    if ($C[$k] -notmatch '^[0-9]+$') { Stop-WithError "$k phải là số nguyên không âm, đang là '$($C[$k])'" }
}
foreach ($k in "LORA", "MMPROJ", "MMPROJ_OFFLOAD", "PROXY", "CUDA_UNIFIED_MEMORY", "SPEC_NGRAM", "DFLASH") {
    if ($C[$k] -notmatch '^[01]$') { Stop-WithError "$k phải là 0 hoặc 1, đang là '$($C[$k])'" }
}
if ($C.THREADS -ne "" -and $C.THREADS -notmatch '^[0-9]+$') { Stop-WithError "THREADS phải là số nguyên không âm, đang là '$($C.THREADS)'" }
foreach ($k in "IMAGE_MAX_TOKENS", "IMAGE_MIN_TOKENS") {
    if ($C[$k] -ne "" -and $C[$k] -notmatch '^[0-9]+$') { Stop-WithError "$k phải là số nguyên không âm, đang là '$($C[$k])'" }
}
if ($C.DFLASH_DEVICE -ne "" -and $C.DFLASH_DEVICE -cnotmatch '^[A-Za-z0-9_,:-]+$') { Stop-WithError "DFLASH_DEVICE không hợp lệ: '$($C.DFLASH_DEVICE)'" }
if ($C.DFLASH_GPU_LAYERS -ne "" -and $C.DFLASH_GPU_LAYERS -cnotmatch '^([0-9]+|auto|all)$') { Stop-WithError "DFLASH_GPU_LAYERS phải là số nguyên không âm, auto hoặc all, đang là '$($C.DFLASH_GPU_LAYERS)'" }
if (@("", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0") -cnotcontains $C.MMPROJ_QUANT) { Stop-WithError "MMPROJ_QUANT lạ: $($C.MMPROJ_QUANT) (Q4_0|Q4_1|Q5_0|Q5_1|Q8_0 hoặc để trống)" }
if (@("f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl") -cnotcontains $C.KV_TYPE) { Stop-WithError "KV_TYPE lạ: $($C.KV_TYPE)" }
if (@("none", "mmap", "mlock", "mmap+mlock", "dio") -cnotcontains $C.LOAD_MODE) { Stop-WithError "LOAD_MODE lạ: $($C.LOAD_MODE)" }
if (@("atomicchat", "bartowski", "museglimmer") -cnotcontains $C.MODEL) { Stop-WithError "MODEL lạ: $($C.MODEL) (atomicchat | bartowski | museglimmer)" }
if ($C.ALIAS -eq "") { $C.ALIAS = if ($C.MODEL -ceq "museglimmer") { "muse-glimmer-1.5-30b" } else { "qwen4-35b-a3b" } }
if (-not (Get-ModelFile $C.QUANT)) { Stop-WithError "QUANT lạ: $($C.QUANT) (MODEL=$($C.MODEL) không có quant này, xem scripts/models.tsv)" }
if ($C.LORA -eq "1" -and -not (Get-ModelFile "lora")) { Stop-WithError "LORA=1 nhưng MODEL=$($C.MODEL) không có LoRA kèm theo (đặt LORA=0)" }
if ($C.DFLASH -eq "1") {
    if (-not (Get-ModelFile "dflash")) { Stop-WithError "DFLASH=1 nhưng MODEL=$($C.MODEL) không có dflash kèm theo (đặt DFLASH=0)" }
    if ($C.MTP_N_MAX -ne "0") { Stop-WithError "không dùng đồng thời MTP_N_MAX>0 và DFLASH=1 (đặt MTP_N_MAX=0)" }
}

# ---- dựng lệnh llama-server (cùng thứ tự với build_server_args trong common.sh) ----
if ($C.PROXY -eq "1") { $SrvHost = "127.0.0.1"; $SrvPort = $C.INTERNAL_PORT } else { $SrvHost = $C.HOST; $SrvPort = $C.PORT }
$A = New-Object System.Collections.Generic.List[string]
$A.AddRange([string[]]@("-m", (Join-ConfigPath $C.MODELS_DIR (Get-ModelFile $C.QUANT))))
if ($C.MMPROJ -eq "1") {
    $Mf = Get-ModelFile "mmproj"
    if ($C.MMPROJ_QUANT -ne "") {
        $Mf = "mmproj-quant/" + ($Mf -replace '\.gguf$', '') + "-" + $C.MMPROJ_QUANT + ".gguf"
    }
    $A.AddRange([string[]]@("--mmproj", (Join-ConfigPath $C.MODELS_DIR $Mf)))
    if ($C.MMPROJ_OFFLOAD -eq "0") { $A.Add("--no-mmproj-offload") }
    if ($C.IMAGE_MAX_TOKENS -ne "") { $A.AddRange([string[]]@("--image-max-tokens", $C.IMAGE_MAX_TOKENS)) }
    if ($C.IMAGE_MIN_TOKENS -ne "") { $A.AddRange([string[]]@("--image-min-tokens", $C.IMAGE_MIN_TOKENS)) }
}
if ($C.LORA -eq "1") { $A.AddRange([string[]]@("--lora", (Join-ConfigPath $C.MODELS_DIR (Get-ModelFile "lora")))) }
$A.AddRange([string[]]@("--host", $SrvHost, "--port", $SrvPort, "--alias", $C.ALIAS, "-np", $C.PARALLEL, "-c", $C.CTX,
        "-fa", "on", "--jinja", "-ngl", $C.GPU_LAYERS, "--n-cpu-moe", $C.CPU_MOE_LAYERS))
if ([int]$C.MOE_CACHE_MIB -gt 0) { $A.AddRange([string[]]@("--moe-cache-mib", $C.MOE_CACHE_MIB)) }
$A.AddRange([string[]]@("--load-mode", $C.LOAD_MODE, "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "-ctk", $C.KV_TYPE, "-ctv", $C.KV_TYPE))
if ($C.THREADS -ne "") { $A.AddRange([string[]]@("-t", $C.THREADS)) }
$A.AddRange([string[]]@("--temp", $C.TEMP, "--top-p", $C.TOP_P, "--top-k", $C.TOP_K, "--min-p", $C.MIN_P))
$SpecTypes = New-Object System.Collections.Generic.List[string]
if ($C.SPEC_NGRAM -eq "1") { $SpecTypes.Add("ngram-mod") }
if ([int]$C.MTP_N_MAX -gt 0) { $SpecTypes.Add("draft-mtp") }
if ($C.DFLASH -eq "1") { $SpecTypes.Add("draft-dflash2") }
if ($SpecTypes.Count -gt 0) { $A.AddRange([string[]]@("--spec-type", ($SpecTypes -join ","))) }
if ([int]$C.MTP_N_MAX -gt 0) { $A.AddRange([string[]]@("--spec-draft-n-max", $C.MTP_N_MAX)) }
if ($C.DFLASH -eq "1") {
    $A.AddRange([string[]]@("--spec-draft-model", (Join-ConfigPath $C.MODELS_DIR (Get-ModelFile "dflash")),
            "--spec-draft-n-max", $C.DFLASH_N_MAX))
    if ($C.DFLASH_DEVICE -ne "") { $A.AddRange([string[]]@("--spec-draft-device", $C.DFLASH_DEVICE)) }
    if ($C.DFLASH_GPU_LAYERS -ne "") { $A.AddRange([string[]]@("-ngld", $C.DFLASH_GPU_LAYERS)) }
}
if ($C.EXTRA_ARGS -ne "") { $A.AddRange([string[]]($C.EXTRA_ARGS -split '\s+' | Where-Object { $_ -ne "" })) }
if ($Extra) { $A.AddRange([string[]]$Extra) }
$Bin = Join-ConfigPath $C.BIN_DIR $(if ($OnWindows) { "llama-server.exe" } else { "llama-server" })

if ($PrintCmd) { Write-Output $Bin; foreach ($x in $A) { Write-Output $x }; exit 0 }

# ---- kiểm tra trước khi chạy ----
Set-Location -LiteralPath $Root
if (-not (Test-Path -LiteralPath $Bin)) { Stop-WithError "thiếu $Bin - chạy: bash scripts/download.sh (Git Bash)" }
for ($i = 0; $i -lt $A.Count - 1; $i++) {
    if (@("-m", "--mmproj", "--lora", "--spec-draft-model") -contains $A[$i] -and -not (Test-Path -LiteralPath $A[$i + 1])) {
        if ($A[$i + 1] -like "*/mmproj-quant/*") {
            Stop-WithError "thiếu $($A[$i + 1]) - chạy: bash tools/quantize_mmproj.sh $($C.MMPROJ_QUANT) (Git Bash)"
        }
        Stop-WithError "thiếu $($A[$i + 1]) - chạy: bash scripts/download.sh (Git Bash)"
    }
}
function Test-PortBusy([int]$Port) {
    $c = New-Object System.Net.Sockets.TcpClient
    try { return $c.ConnectAsync("127.0.0.1", $Port).Wait(300) } catch { return $false } finally { $c.Dispose() }
}
$Ports = if ($C.PROXY -eq "1") { @($C.PORT, $C.INTERNAL_PORT) } else { @($C.PORT) }
foreach ($p in $Ports) { if (Test-PortBusy ([int]$p)) { Stop-WithError "cổng $p đang có tiến trình khác nghe" } }
if (@("127.0.0.1", "localhost", "::1") -notcontains $C.HOST -and -not $C.HOST.StartsWith("127.") -and $C.API_KEY -eq "") {
    Write-Host "[CẢNH BÁO] HOST=$($C.HOST) mở ra mạng mà không có API_KEY: ai vào được cổng $($C.PORT) cũng dùng được model." -ForegroundColor Yellow
}
$Py = $null
if ($C.PROXY -eq "1") {
    $cands = @()
    if ($C.PYTHON -ne "") { $cands += $C.PYTHON }
    $cands += "python3", "python", "py"
    foreach ($cand in $cands) {
        if (-not (Get-Command $cand -ErrorAction SilentlyContinue)) { continue }
        try { & $cand -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" 2>$null | Out-Null } catch { continue }
        if ($LASTEXITCODE -eq 0) { $Py = (Get-Command $cand).Source; break }
    }
    if (-not $Py) { Stop-WithError "PROXY=1 cần Python >= 3.8 (đặt PYTHON trong config.env)" }
}

# Ghép tham số theo quy tắc của Windows (CommandLineToArgvW)
function ConvertTo-ArgLine([string[]]$Items) {
    ($Items | ForEach-Object {
            if ($_ -ne "" -and $_ -notmatch '[\s"]') { $_ }
            else { '"' + (($_ -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"' }
        }) -join " "
}
function Start-Child([string]$Exe, [string[]]$ArgList, [hashtable]$Env) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = ConvertTo-ArgLine $ArgList
    $psi.WorkingDirectory = $Root
    $psi.UseShellExecute = $false
    foreach ($k in $Env.Keys) { $psi.EnvironmentVariables[$k] = $Env[$k] }
    return [System.Diagnostics.Process]::Start($psi)
}

Write-Host "=== $($C.ALIAS) ($($C.MODEL) $($C.QUANT)) | config: $ConfigFile" -ForegroundColor Cyan
Write-Host "    llama-server 127.0.0.1:$SrvPort  alias=$($C.ALIAS)  ctx=$($C.CTX)  cpu-moe=$($C.CPU_MOE_LAYERS)  cache=$($C.MOE_CACHE_MIB)MiB  mtp=$($C.MTP_N_MAX)"
if ($C.PROXY -eq "1") { Write-Host "    proxy $($C.HOST):$($C.PORT) -> 127.0.0.1:$($C.INTERNAL_PORT)" }

$SrvEnv = @{}
if ($C.API_KEY -ne "") { $SrvEnv["LLAMA_API_KEY"] = $C.API_KEY }   # không nằm trên dòng lệnh
if ($C.CUDA_UNIFIED_MEMORY -eq "1") { $SrvEnv["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "1" }
$BinFull = (Resolve-Path -LiteralPath $Bin).Path
$server = $null; $proxy = $null
try {
    $server = Start-Child $BinFull $A.ToArray() $SrvEnv
    Write-Host "[run] đang nạp model..." -ForegroundColor Yellow
    $ready = $false
    for ($i = 0; $i -lt 900; $i++) {
        if ($server.HasExited) { Stop-WithError "llama-server thoát khi đang nạp (mã $($server.ExitCode), xem log ở trên)" }
        try {
            if ((Invoke-WebRequest -Uri "http://127.0.0.1:$SrvPort/health" -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200) { $ready = $true; break }
        } catch {}
        Start-Sleep -Seconds 1
    }
    if (-not $ready) { Stop-WithError "hết giờ chờ llama-server" }
    Write-Host "[run] llama-server sẵn sàng" -ForegroundColor Green
    if ($C.PROXY -eq "1") {
        $proxy = Start-Child $Py @((Join-Path $Root "scripts/omp_vision_proxy.py")) @{
            OMP_PROXY_HOST = $C.HOST; OMP_PROXY_PORT = $C.PORT; OMP_UPSTREAM_HOST = "127.0.0.1"; OMP_UPSTREAM_PORT = $C.INTERNAL_PORT
        }
    }
    while (-not $server.HasExited -and ($null -eq $proxy -or -not $proxy.HasExited)) { Start-Sleep -Milliseconds 500 }
    Write-Host "[run] một tiến trình đã dừng, dừng nốt phần còn lại" -ForegroundColor Yellow
} finally {
    foreach ($p in @($proxy, $server)) {
        if ($p -and -not $p.HasExited) { try { $p.Kill(); $p.WaitForExit(10000) | Out-Null } catch {} }
    }
}

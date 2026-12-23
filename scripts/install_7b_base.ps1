param(
    [string]$Target = "",
    [ValidateSet("modelscope", "huggingface")]
    [string]$Backend = "modelscope",
    [string]$Endpoint = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $Target) {
    $Target = Join-Path $root ".cache\base_models\Qwen2.5-7B-Instruct"
}
if ($Endpoint -and $Backend -eq "huggingface") {
    $env:HF_ENDPOINT = $Endpoint
}

$drive = (Get-Item -LiteralPath $root).PSDrive
$freeGb = [math]::Round((Get-PSDrive -Name $drive.Name).Free / 1GB, 2)
if ($freeGb -lt 30) {
    throw "At least 30 GB free disk space is recommended; current free: $freeGb GB"
}

if ($Backend -eq "modelscope") {
    python -c @"
from modelscope import snapshot_download
snapshot_download(
    model_id='Qwen/Qwen2.5-7B-Instruct',
    local_dir=r'$Target',
)
"@
} else {
    python -c @"
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Qwen/Qwen2.5-7B-Instruct',
    local_dir=r'$Target',
)
"@
}
if ($LASTEXITCODE -ne 0) {
    throw "Model download failed with exit code $LASTEXITCODE"
}
if (-not (Test-Path -LiteralPath (Join-Path $Target "config.json"))) {
    throw "Download finished without config.json in $Target"
}

Write-Host "Qwen2.5-7B-Instruct installed at $Target"

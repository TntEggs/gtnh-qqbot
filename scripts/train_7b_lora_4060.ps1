param(
    [string]$BaseModel = "",
    [string]$DatasetDir = "",
    [string]$OutputDir = "",
    [string]$ResumeAdapter = "",
    [double]$Epochs = 1.0,
    [int]$MaxLength = 0,
    [int]$LoraR = 0,
    [int]$LoraAlpha = 0,
    [switch]$LowRam,
    [int]$MaxTrain = 0,
    [int]$MaxValidation = 0
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location -LiteralPath $root

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:TOKENIZERS_PARALLELISM = "false"
$env:PYTHONWARNINGS = "ignore::FutureWarning"

if (-not $BaseModel) {
    $BaseModel = Join-Path $root ".cache\base_models\Qwen2.5-7B-Instruct"
}
if (-not $DatasetDir) {
    $DatasetDir = Join-Path $root "datasets\gtnh_full_v1"
}
if (-not $OutputDir) {
    $OutputDir = Join-Path $root "models\gtnh_7b_lora_v1"
}
if (-not (Test-Path -LiteralPath $BaseModel)) {
    throw "7B base model not found. Run scripts\install_7b_base.ps1 first."
}
if (-not (Test-Path -LiteralPath (Join-Path $DatasetDir "train.jsonl"))) {
    throw "Training dataset not found. Run scripts\build_full_gtnh_dataset.py first."
}

$arguments = @(
    "scripts\train_base_situation_lora.py",
    "--profile", "7b-8gb",
    "--dataset-dir", $DatasetDir,
    "--base-model", $BaseModel,
    "--output-dir", $OutputDir,
    "--epochs", "$Epochs",
    "--seed", "20261204"
)
if ($ResumeAdapter) {
    $arguments += @("--resume-adapter", $ResumeAdapter)
}
if ($MaxLength -gt 0) {
    $arguments += @("--max-length", "$MaxLength")
}
if ($LoraR -gt 0) {
    $arguments += @("--lora-r", "$LoraR")
}
if ($LoraAlpha -gt 0) {
    $arguments += @("--lora-alpha", "$LoraAlpha")
}
if ($LowRam) {
    $arguments += "--low-ram"
}
if ($MaxTrain -gt 0) {
    $arguments += @("--max-train", "$MaxTrain")
}
if ($MaxValidation -gt 0) {
    $arguments += @("--max-validation", "$MaxValidation")
}

python @arguments
exit $LASTEXITCODE

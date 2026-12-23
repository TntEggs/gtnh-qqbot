param(
    [string]$BaseModel = "",
    [string]$ShardedModel = "",
    [string]$DatasetDir = "",
    [string]$OutputDir = "",
    [string]$ResumeAdapter = "",
    [double]$Epochs = 1.0,
    [int]$MaxLength = 512,
    [int]$LoraR = 8,
    [int]$LoraAlpha = 16,
    [int]$MaxTrain = 0,
    [int]$MaxValidation = 0,
    [switch]$SkipPrepare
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
if (-not $ShardedModel) {
    $ShardedModel = Join-Path $root ".cache\base_models\Qwen2.5-7B-Instruct-1g-shards"
}
if (-not $DatasetDir) {
    $DatasetDir = Join-Path $root "datasets\gtnh_full_v1"
}
if (-not $OutputDir) {
    $OutputDir = Join-Path $root "models\gtnh_7b_lora_v1"
}
if (-not (Test-Path -LiteralPath (Join-Path $DatasetDir "train.jsonl"))) {
    throw "Training dataset not found: $DatasetDir"
}

if (-not $SkipPrepare) {
    if (-not (Test-Path -LiteralPath (Join-Path $BaseModel "config.json"))) {
        & (Join-Path $PSScriptRoot "install_7b_base.ps1") -Target $BaseModel
        if ($LASTEXITCODE -ne 0) {
            throw "7B base model download failed."
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $ShardedModel "config.json"))) {
        $env:KMP_DUPLICATE_LIB_OK = "TRUE"
        python (Join-Path $PSScriptRoot "reshard_safetensors.py") `
            --source $BaseModel `
            --output $ShardedModel `
            --max-shard-gb 1.0
        if ($LASTEXITCODE -ne 0) {
            throw "Safetensors resharding failed."
        }
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $ShardedModel "config.json"))) {
    throw "Sharded 7B model not found: $ShardedModel"
}

$arguments = @(
    (Join-Path $PSScriptRoot "train_base_situation_lora.py"),
    "--profile", "7b-8gb",
    "--dataset-dir", $DatasetDir,
    "--base-model", $ShardedModel,
    "--output-dir", $OutputDir,
    "--epochs", "$Epochs",
    "--max-length", "$MaxLength",
    "--lora-r", "$LoraR",
    "--lora-alpha", "$LoraAlpha",
    "--low-ram",
    "--seed", "20261204"
)
if ($ResumeAdapter) {
    $arguments += @("--resume-adapter", $ResumeAdapter)
}
if ($MaxTrain -gt 0) {
    $arguments += @("--max-train", "$MaxTrain")
}
if ($MaxValidation -gt 0) {
    $arguments += @("--max-validation", "$MaxValidation")
}

python @arguments
exit $LASTEXITCODE

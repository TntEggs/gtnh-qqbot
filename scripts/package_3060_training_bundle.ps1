param(
    [string]$OutputDir = "",
    [string]$Name = "gtnh_3060_lowram_training_bundle"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $OutputDir) {
    $OutputDir = Join-Path $root "dist"
}
$packageDir = Join-Path $OutputDir $Name
$archive = Join-Path $OutputDir "$Name.zip"
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
if (Test-Path -LiteralPath $packageDir) {
    throw "Package directory already exists: $packageDir"
}
if (Test-Path -LiteralPath $archive) {
    throw "Archive already exists: $archive"
}

$datasetDir = Join-Path $root "datasets\gtnh_full_v1"
$required = @(
    (Join-Path $datasetDir "train.jsonl"),
    (Join-Path $datasetDir "validation.jsonl"),
    (Join-Path $datasetDir "test.jsonl"),
    (Join-Path $datasetDir "dataset_manifest.json"),
    (Join-Path $root "handoff\3060_lowram\README.md"),
    (Join-Path $root "handoff\3060_lowram\AGENTS.md")
)
foreach ($path in $required) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required bundle input missing: $path"
    }
}

$directories = @(
    $packageDir,
    (Join-Path $packageDir "scripts"),
    (Join-Path $packageDir "datasets\gtnh_full_v1"),
    (Join-Path $packageDir "docs"),
    (Join-Path $packageDir "tests")
)
foreach ($directory in $directories) {
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
}

Copy-Item -LiteralPath (Join-Path $root "handoff\3060_lowram\README.md") `
    -Destination (Join-Path $packageDir "README.md")
Copy-Item -LiteralPath (Join-Path $root "handoff\3060_lowram\AGENTS.md") `
    -Destination (Join-Path $packageDir "AGENTS.md")
Copy-Item -LiteralPath (Join-Path $root "LICENSE") `
    -Destination (Join-Path $packageDir "LICENSE")
Copy-Item -LiteralPath (Join-Path $root "requirements-lora.txt") `
    -Destination (Join-Path $packageDir "requirements-lora.txt")
Copy-Item -LiteralPath (Join-Path $root "requirements-test.txt") `
    -Destination (Join-Path $packageDir "requirements-test.txt")

$scriptNames = @(
    "__init__.py",
    "install_7b_base.ps1",
    "reshard_safetensors.py",
    "train_base_situation_lora.py",
    "train_7b_lora_3060_lowram.ps1",
    "train_7b_lora_4060.ps1"
)
foreach ($name in $scriptNames) {
    $source = Join-Path $root "scripts\$name"
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination (Join-Path $packageDir "scripts\$name")
    }
}

foreach ($name in @(
    "train.jsonl",
    "validation.jsonl",
    "test.jsonl",
    "dataset_manifest.json"
)) {
    Copy-Item -LiteralPath (Join-Path $datasetDir $name) `
        -Destination (Join-Path $packageDir "datasets\gtnh_full_v1\$name")
}

Copy-Item -LiteralPath (Join-Path $root "docs\full-dataset-and-7b-qlora.md") `
    -Destination (Join-Path $packageDir "docs\full-dataset-and-7b-qlora.md")
foreach ($name in @(
    "test_lora_training_truncation.py",
    "test_reshard_safetensors.py"
)) {
    Copy-Item -LiteralPath (Join-Path $root "tests\$name") `
        -Destination (Join-Path $packageDir "tests\$name")
}

$manifest = [ordered]@{
    schema = "gtnh_3060_lowram_training_bundle.v1"
    created_at = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    target = [ordered]@{
        gpu = "NVIDIA RTX 3060 12GB"
        available_ram = "about 3GB"
        base_model = "Qwen/Qwen2.5-7B-Instruct"
        shard_size_gb = 1.0
        training_mode = "low-ram streamed tokenization"
    }
    data = [ordered]@{
        train = 45339
        validation = 11335
        validation_ratio = 0.200004
    }
    excluded = @(
        "base model weights (download separately)",
        "raw QQ chat exports",
        "runtime databases and caches"
    )
}
$manifest |
    ConvertTo-Json -Depth 8 |
    Set-Content -LiteralPath (Join-Path $packageDir "bundle_manifest.json") `
        -Encoding utf8

Compress-Archive -LiteralPath $packageDir -DestinationPath $archive `
    -CompressionLevel Optimal
$hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -LiteralPath "$archive.sha256" `
    -Value "$hash  $([IO.Path]::GetFileName($archive))" `
    -Encoding ascii

[pscustomobject]@{
    package_dir = $packageDir
    archive = $archive
    archive_bytes = (Get-Item -LiteralPath $archive).Length
    archive_sha256 = $hash
} | ConvertTo-Json

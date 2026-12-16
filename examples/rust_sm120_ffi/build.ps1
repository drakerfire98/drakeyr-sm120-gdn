$ErrorActionPreference = 'Stop'
$eRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent (Split-Path -Parent $eRoot)
$kBuild = Join-Path $repoRoot 'build'
if (-not (Test-Path "$kBuild\drakeyr_sm120_v2.lib")) {
    throw "Build core library first from repo root: .\build.ps1"
}
$nvcc = (Get-Command nvcc -ErrorAction Stop).Source
$cudaLib = Join-Path (Split-Path (Split-Path $nvcc -Parent) -Parent) 'lib\x64'

$outDir = Join-Path $eRoot 'build'
New-Item -ItemType Directory -Force $outDir | Out-Null
Copy-Item "$kBuild\drakeyr_sm120_v2.dll" "$outDir\drakeyr_sm120_v2.dll" -Force

rustc --edition 2021 -O -C target-cpu=native "$eRoot\src\sm120_ffi_bench.rs" `
    -o "$outDir\sm120_ffi_bench.exe" `
    -L native="$kBuild" -L native="$cudaLib" `
    -l drakeyr_sm120_v2 -l cudart
if ($LASTEXITCODE -ne 0) { throw "rustc failed ($LASTEXITCODE)" }
Write-Host "Built $outDir\sm120_ffi_bench.exe cleanly!"

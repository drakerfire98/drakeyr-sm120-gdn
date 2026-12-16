$ErrorActionPreference = 'Stop'
$vRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent (Split-Path -Parent $vRoot)
$kBuild = Join-Path $repoRoot 'build'
if (-not (Test-Path "$kBuild\drakeyr_sm120_v2.lib")) {
    throw "Build core library first from repo root: .\build.ps1"
}
$nvcc = (Get-Command nvcc -ErrorAction Stop).Source
$cudaLib = Join-Path (Split-Path (Split-Path $nvcc -Parent) -Parent) 'lib\x64'
$vsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = (& $vsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
$msvcVer = (Get-ChildItem "$vs\VC\Tools\MSVC" | Sort-Object Name -Descending | Select-Object -First 1).Name
$clBin = "$vs\VC\Tools\MSVC\$msvcVer\bin\Hostx64\x64"
$env:PATH = "$clBin;$env:PATH"

$outDir = Join-Path $vRoot 'build'
New-Item -ItemType Directory -Force $outDir | Out-Null
Copy-Item "$kBuild\drakeyr_sm120_v2.dll" "$outDir\drakeyr_sm120_v2.dll" -Force

& $nvcc -O3 -arch=sm_120 -std=c++17 -Xcompiler "/MD /EHsc" -c "$vRoot\cuda\gpu_ab.cu" -o "$outDir\gpu_ab.obj"
if ($LASTEXITCODE -ne 0) { throw "nvcc failed" }
& "$clBin\lib.exe" /NOLOGO /OUT:"$outDir\gpu_ab.lib" "$outDir\gpu_ab.obj"
if ($LASTEXITCODE -ne 0) { throw "lib.exe failed" }

rustc --edition 2021 -O -C target-cpu=native "$vRoot\src\ouro_ab.rs" `
    -o "$outDir\ouro_ab.exe" `
    -L native="$outDir" -L native="$kBuild" -L native="$cudaLib" `
    -l static=gpu_ab -l drakeyr_sm120_v2 -l cudart -l cublas
if ($LASTEXITCODE -ne 0) { throw "rustc failed" }
Write-Host "Built $outDir\ouro_ab.exe cleanly!"

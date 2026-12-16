param(
    [string]$Arch = "sm_120"
)
$ErrorActionPreference = "Stop"

# Auto-load MSVC x64 environment if cl.exe isn't already on PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vsPath) {
            $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $vcvars) {
                cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
                    if ($_ -match "^([^=]+)=(.*)$") { [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process") }
                }
            }
        }
    }
}

New-Item -ItemType Directory -Force -Path "$PSScriptRoot\build" | Out-Null
Write-Host "Building drakeyr_sm120.dll (v1) and drakeyr_sm120_v2.dll (v2A+) for $Arch..."
nvcc -O3 "-arch=$Arch" --shared "$PSScriptRoot\cuda\drakeyr_sm120.cu" -o "$PSScriptRoot\build\drakeyr_sm120.dll"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
nvcc -O3 "-arch=$Arch" --shared "$PSScriptRoot\cuda\drakeyr_sm120_v2.cu" -o "$PSScriptRoot\build\drakeyr_sm120_v2.dll"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built: $PSScriptRoot\build\drakeyr_sm120.dll & drakeyr_sm120_v2.dll"

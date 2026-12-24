# Reproducible build script for official dblalock/sprintz 16-bit C++ CLI wrapper (R14)
# Uses existing MinGW-w64 g++ (C:/mingw64/bin/g++.exe) with R14-local temp directory.
$ErrorActionPreference = "Stop"

$r14 = Split-Path -Parent $PSScriptRoot
$srcDir = Join-Path $r14 "third_party\sprintz\cpp\Compress"
$objDir = Join-Path $r14 "bin\obj"
$tmpDir = Join-Path $r14 "bin\tmp"
New-Item -ItemType Directory -Force -Path $objDir, $tmpDir | Out-Null

$env:TEMP = $tmpDir
$env:TMP = $tmpDir

$gxx = "C:\mingw64\bin\g++.exe"
$flags = @("-O3", "-std=c++14", "-mavx2", "-mbmi2", "-mlzcnt", "-Wno-ignored-attributes", "-I", $srcDir)

$coreFiles = @(
    "format.cpp",
    "sprintz.cpp",
    "sprintz_delta.cpp",
    "sprintz_delta_lowdim.cpp",
    "sprintz_delta_rle.cpp",
    "sprintz_xff.cpp",
    "sprintz_xff_lowdim.cpp",
    "sprintz_xff_rle.cpp"
)

$objs = @()
foreach ($f in $coreFiles) {
    $inPath = Join-Path $srcDir $f
    $outPath = Join-Path $objDir "$f.o"
    & $gxx @flags -c $inPath -o $outPath
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling $f" }
    $objs += $outPath
}

$cliIn = Join-Path $r14 "scripts\sprintz_cli.cpp"
$cliObj = Join-Path $objDir "sprintz_cli.cpp.o"
& $gxx @flags -c $cliIn -o $cliObj
if ($LASTEXITCODE -ne 0) { throw "Failed compiling sprintz_cli.cpp" }
$objs += $cliObj

$exeOut = Join-Path $r14 "bin\sprintz_cli.exe"
& $gxx -O3 -std=c++14 -mavx2 -mbmi2 -mlzcnt @objs -o $exeOut
if ($LASTEXITCODE -ne 0) { throw "Failed linking sprintz_cli.exe" }

Write-Host "[BUILD OK] $exeOut"
& $exeOut selftest
if ($LASTEXITCODE -ne 0) { throw "Selftest failed" }

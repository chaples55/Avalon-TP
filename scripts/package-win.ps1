<#
.SYNOPSIS
    Build and package a Windows RDNA2+3+4 HIP release of Valinor (portable zip + Inno Setup .exe installer).
.DESCRIPTION
    Builds llama-server.exe, valinor-launcher.exe, and valinor-updater.exe targeting RDNA2+3+4
    (gfx10-3-generic;gfx11-generic;gfx12-generic) with --offload-compress, stages all required DLLs
    and draft-vocab files, creates dist\valinor-win-x64-hip.zip + .sha256, and runs Inno Setup (ISCC.exe)
    if installed to build dist\Valinor-Setup-win-x64.exe + .sha256.
#>
param(
    [string]$RocmPath = "",
    [string]$GpuTargets = "gfx10-3-generic;gfx11-generic;gfx12-generic",
    [string]$BuildDir = "build-release-win",
    [string]$OutDir = "dist",
    [switch]$SkipBuild,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Find-Tool([string[]]$Candidates, [string]$CmdName) {
    $c = Get-Command $CmdName -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($p in $Candidates) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

$GitExe = Find-Tool @(
    'C:\Program Files\Git\cmd\git.exe',
    'C:\Users\Chris\AppData\Local\GitHubDesktop\app-4.0.1\resources\app\git\cmd\git.exe',
    'C:\Users\Chris\AppData\Local\GitHubDesktop\app-4.0.0\resources\app\git\cmd\git.exe'
) 'git'

$CmakeExe = Find-Tool @(
    'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe',
    'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe',
    'C:\Program Files\CMake\bin\cmake.exe'
) 'cmake'

$NinjaExe = Find-Tool @(
    'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe',
    'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
) 'ninja'

$IsccExe = Find-Tool @(
    'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
    'C:\Program Files\Inno Setup 6\ISCC.exe',
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) 'iscc'

$SevenZipExe = Find-Tool @(
    'C:\Program Files\7-Zip\7z.exe',
    'C:\Program Files (x86)\7-Zip\7z.exe'
) '7z'

if (-not $RocmPath) {
    if ($env:ROCM_PATH -and (Test-Path $env:ROCM_PATH)) {
        $RocmPath = $env:ROCM_PATH
    } else {
        $hint = 'C:\Users\Chris\StrataBuild\q4lite\saatvik-viniak-Strata-8edd104\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
        if (Test-Path $hint) { $RocmPath = $hint }
    }
}

$CommitSha = "unknown"
if ($GitExe) {
    $CommitSha = (& $GitExe -C $RepoRoot rev-parse HEAD).Trim()
}
$ShortSha = if ($CommitSha.Length -gt 9) { $CommitSha.Substring(0, 9) } else { $CommitSha }
Write-Host "=== Packaging Valinor Windows Release ($ShortSha) ==="
Write-Host "  Repo:       $RepoRoot"
Write-Host "  Targets:    $GpuTargets"
Write-Host "  ROCm SDK:   $RocmPath"

$FullBuildDir = Join-Path $RepoRoot $BuildDir
$FullOutDir   = Join-Path $RepoRoot $OutDir
$StageDir     = Join-Path $FullOutDir "stage-win"

if (-not $SkipBuild) {
    if (-not $CmakeExe -or -not $NinjaExe) { throw "CMake and Ninja are required." }
    if (-not $SevenZipExe) { throw "7-Zip (7z.exe) is required for GGML_OPENMP_FETCH (install via: winget install 7zip.7zip)." }
    if (-not $RocmPath -or -not (Test-Path $RocmPath)) { throw "ROCm SDK not found; pass -RocmPath <dir>." }

    # Locate vcvars64.bat to initialize MSVC CRT/SDK headers cleanly
    $VsWhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
    $VsPath = (& $VsWhere -latest -products * -property installationPath).Trim()
    $VcVars = Join-Path $VsPath 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path $VcVars)) { throw "Could not locate vcvars64.bat under $VsPath" }

    $RocmCmake = $RocmPath -replace '\\', '/'
    $ClangC    = "$RocmCmake/lib/llvm/bin/clang.exe"
    $ClangCXX  = "$RocmCmake/lib/llvm/bin/clang++.exe"
    $HipFlags  = "--rocm-path=$RocmCmake --rocm-device-lib-path=$RocmCmake/lib/llvm/amdgcn/bitcode"

    $BatchScript = @"
@echo off
call "$VcVars" >nul
set "PATH=$RocmPath\bin;$RocmPath\lib\llvm\bin;$(Split-Path $NinjaExe);$(Split-Path $SevenZipExe);%PATH%"
"$CmakeExe" -S "$RepoRoot" -B "$FullBuildDir" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_NATIVE=OFF ^
  -DGGML_CPU_MULTI_VARIANT=ON ^
  -DGGML_HIP=ON ^
  -DGGML_HIP_OFFLOAD_COMPRESS=ON ^
  -DGGML_OPENMP=ON ^
  -DGGML_OPENMP_FETCH=ON ^
  -DGPU_TARGETS="$GpuTargets" ^
  -DAMDGPU_TARGETS="$GpuTargets" ^
  -DLLAMA_BUILD_SERVER=ON ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DVALINOR_GIT_SHA_OVERRIDE="$CommitSha" ^
  -DCMAKE_PREFIX_PATH="$RocmCmake" ^
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$RocmCmake" ^
  -DCMAKE_C_COMPILER="$ClangC" ^
  -DCMAKE_CXX_COMPILER="$ClangCXX" ^
  -DCMAKE_HIP_COMPILER="$ClangCXX" ^
  -DCMAKE_HIP_FLAGS="$HipFlags"
if errorlevel 1 exit /b 1
"$CmakeExe" --build "$FullBuildDir" --target llama-server valinor-launcher valinor-updater
"@
    $TmpBat = Join-Path $env:TEMP "valinor-build-win.bat"
    Set-Content -Path $TmpBat -Value $BatchScript -Encoding ASCII
    & cmd.exe /c $TmpBat
    if ($LASTEXITCODE -ne 0) { throw "Windows build failed (exit $LASTEXITCODE)" }
    Remove-Item $TmpBat -ErrorAction SilentlyContinue
}

# Stage release payload
New-Item -ItemType Directory -Force -Path $FullOutDir | Out-Null
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$BinDir = Join-Path $FullBuildDir "bin"
$RequiredFiles = @(
    "valinor-launcher.exe",
    "valinor-updater.exe",
    "llama-server.exe",
    "llama-common.dll",
    "llama-server-impl.dll",
    "llama.dll",
    "mtmd.dll",
    "ggml.dll",
    "ggml-base.dll",
    "ggml-cpu.dll",
    "ggml-cpu-sse42.dll",
    "ggml-cpu-haswell.dll",
    "ggml-cpu-alderlake.dll",
    "ggml-cpu-icelake.dll",
    "ggml-cpu-zen4.dll",
    "ggml-cpu-sapphirerapids.dll",
    "ggml-hip.dll",
    "libomp.dll",
    "LICENSE-LLVM-OpenMP"
)
foreach ($f in $RequiredFiles) {
    $src = Join-Path $BinDir $f
    if (-not (Test-Path $src)) { throw "Missing built artifact: $src" }
    Copy-Item $src (Join-Path $StageDir $f)
}

# Verify no staged PE binary accidentally links MSVC's non-redistributable libomp140.x86_64.dll
# and verify no Valinor-built binary emits AVX-512 / EVEX / AVX-VNNI / AMX opcodes (Issue #13: Zen 3 crash).
$LlvmObjdump = if ($RocmPath) { Join-Path $RocmPath "lib\llvm\bin\llvm-objdump.exe" } else { $null }
if ($LlvmObjdump -and (Test-Path $LlvmObjdump)) {
    Write-Host "==> Verifying staged PE DLL imports..."
    $StagedBinaries = Get-ChildItem $StageDir -File | Where-Object { $_.Extension -in @(".exe", ".dll") }
    foreach ($bin in $StagedBinaries) {
        $imports = & $LlvmObjdump -p $bin.FullName 2>$null | Select-String "DLL Name:" | ForEach-Object { ($_ -split "DLL Name:\s*")[1].Trim() }
        foreach ($imp in $imports) {
            if ($imp -match '^libomp140(\.|d\.)' -or $imp -match '^vcomp140') {
                throw "Staged binary $($bin.Name) imports non-bundled OpenMP DLL '$imp'! Ensure GGML_OPENMP_FETCH=ON."
            }
        }
    }
    Write-Host "  OK: all staged binaries are free of libomp140*/vcomp140* imports."

    Write-Host "==> Verifying per-tier x86-64 CPU multi-variant ISA boundaries..."
    # First audit our own baseline/SSE4.2 compiled object files strictly for ANY ymm/zmm/FMA/VNNI/AMX instruction
    # (linked Windows DLLs pull in MSVC libvcruntime's CPUID-guarded memcpy/memcmp vmovdqu %ymm, so auditing .obj proves
    # our own compiled code has zero AVX/AVX2/AVX-512 instructions).
    $PatObjStrict = '\bymm\d+\b|\bzmm\d+\b|\b[xy]mm(1[6-9]|2\d|3[01])\b|\{k[1-7]\}|\bk(mov|and|or|xor|not|test|add|shift)[bwdq]\b|\bvfmadd|\bvfnmadd|\bvfmsub|\bvfnmsub|\bvcvtph2ps|\bvcvtps2ph|\bvpdp(busd|busds|wssd|wssds)\b|\bvdpbf16ps\b|\btile(loadd|loaddt1|stored|zero|release)\b|\btdp(bssd|bsud|busd|buud|bf16ps)\b'
    $dispObj = Join-Path $FullBuildDir "ggml\src\CMakeFiles\ggml-cpu.dir\ggml-cpu\ggml-cpu-dispatch.cpp.obj"
    if (Test-Path $dispObj) {
        $ohit = & $LlvmObjdump -d --no-show-raw-insn $dispObj 2>$null | Select-String -Pattern $PatObjStrict | Select-Object -First 3
        if ($ohit) {
            $sample = ($ohit | ForEach-Object { $_.Line.Trim() }) -join "; "
            throw "Object ggml-cpu-dispatch.cpp.obj emitted banned AVX/AVX2/AVX-512 instruction: $sample"
        }
    }
    $sseDir = Join-Path $FullBuildDir "ggml\src\CMakeFiles\ggml-cpu-sse42.dir"
    if (Test-Path $sseDir) {
        $objs = Get-ChildItem $sseDir -Recurse -Filter "*.obj"
        foreach ($o in $objs) {
            $ohit = & $LlvmObjdump -d --no-show-raw-insn $o.FullName 2>$null | Select-String -Pattern $PatObjStrict | Select-Object -First 3
            if ($ohit) {
                $sample = ($ohit | ForEach-Object { $_.Line.Trim() }) -join "; "
                throw "Object $($o.Name) in ggml-cpu-sse42 (.obj) emitted banned AVX/AVX2/AVX-512 instruction: $sample"
            }
        }
    }

    # On final linked PE DLLs, ban AVX-512/VNNI/BF16/AMX + AVX/AVX2/FMA/F16C compute ops on baseline/SSE4.2
    # (allowing MSVC CRT's runtime CPUID-guarded memcpy/memcmp vmovdqu/vpcmpeqb).
    $PatAvx512   = '\bzmm\d+\b|\b[xy]mm(1[6-9]|2\d|3[01])\b|\{k[1-7]\}|\bk(mov|and|or|xor|not|test|add|shift)[bwdq]\b'
    $PatVnni     = '\bvpdp(busd|busds|wssd|wssds)\b'
    $PatBf16     = '\bvdpbf16ps\b'
    $PatAmx      = '\btile(loadd|loaddt1|stored|zero|release)\b|\btdp(bssd|bsud|busd|buud|bf16ps)\b'
    $PatAvxComp  = "$PatAvx512|$PatVnni|$PatBf16|$PatAmx|\bvfmadd|\bvfnmadd|\bvfmsub|\bvfnmsub|\bvcvtph2ps|\bvcvtps2ph|\bvaddp[sd]\b|\bvmulp[sd]\b|\bvsubp[sd]\b|\bvdivp[sd]\b"
    $PatNoV3Plus = "$PatAvx512|$PatVnni|$PatBf16|$PatAmx"
    $PatNoAvx512 = "$PatAvx512|$PatBf16|$PatAmx"
    $PatNoBf16Amx = "$PatBf16|$PatAmx"

    $ValinorBinaries = $StagedBinaries | Where-Object { $_.Name -ne "libomp.dll" }
    foreach ($bin in $ValinorBinaries) {
        $disasm = & $LlvmObjdump -d --no-show-raw-insn $bin.FullName 2>$null
        $banPat = $PatNoV3Plus
        $tierDesc = "portable x86-64-v3 (no AVX-512/VNNI/BF16/AMX)"
        $requirePat = $null
        $requireDesc = $null
        switch ($bin.Name) {
            "ggml-cpu.dll"               { $banPat = $PatAvxComp;    $tierDesc = "baseline x86-64 dispatcher (no AVX/AVX2/AVX-512/VNNI/AMX compute)" }
            "ggml-cpu-sse42.dll"         { $banPat = $PatAvxComp;    $tierDesc = "SSE4.2 variant (no AVX/AVX2/AVX-512/VNNI/AMX compute)" }
            "ggml-cpu-haswell.dll"       { $banPat = $PatNoV3Plus;   $tierDesc = "Haswell/Zen1-3 AVX2 variant"; $requirePat = '\bymm([0-9]|1[0-5])\b'; $requireDesc = "AVX2 ymm0-15" }
            "ggml-cpu-alderlake.dll"     { $banPat = $PatNoAvx512;   $tierDesc = "AlderLake AVX2+VNNI variant"; $requirePat = $PatVnni; $requireDesc = "AVX-VNNI vpdp*" }
            "ggml-cpu-icelake.dll"       { $banPat = $PatNoBf16Amx;  $tierDesc = "IceLake AVX-512+VBMI+VNNI variant"; $requirePat = '\bzmm\d+\b'; $requireDesc = "AVX-512 zmm*" }
            "ggml-cpu-zen4.dll"          { $banPat = $PatAmx;        $tierDesc = "Zen4/5 AVX-512+VBMI+VNNI+BF16 variant"; $requirePat = '\bzmm\d+\b'; $requireDesc = "AVX-512 zmm*" }
            "ggml-cpu-sapphirerapids.dll" { $banPat = $null;         $tierDesc = "SapphireRapids AVX-512+AMX variant"; $requirePat = '\btile|\btdp|\bzmm\d+\b'; $requireDesc = "AVX-512/AMX" }
        }
        if ($banPat) {
            $hit = $disasm | Select-String -Pattern $banPat | Select-Object -First 3
            if ($hit) {
                $sample = ($hit | ForEach-Object { $_.Line.Trim() }) -join "; "
                throw "Staged binary $($bin.Name) violated $tierDesc ISA boundary: $sample"
            }
        }
        if ($requirePat) {
            $reqHit = $disasm | Select-String -Pattern $requirePat | Select-Object -First 1
            if (-not $reqHit) {
                throw "Staged binary $($bin.Name) ($tierDesc) is missing expected $requireDesc instructions!"
            }
        }
    }
    Write-Host "  OK: all staged binaries & CPU variants passed strict per-tier ISA verification."
}

# Bundle draft-vocab files if present
$VocabSrc = Join-Path $RepoRoot "data\draft-vocab"
if (Test-Path $VocabSrc) {
    $VocabDst = Join-Path $StageDir "data\draft-vocab"
    New-Item -ItemType Directory -Force -Path $VocabDst | Out-Null
    Copy-Item "$VocabSrc\*" $VocabDst -Recurse -Force
}

Set-Content -Path (Join-Path $StageDir "VERSION.txt") -Value $ShortSha -Encoding ASCII

# Create portable / self-updater zip
$ZipPath = Join-Path $FullOutDir "valinor-win-x64-hip.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath }
Write-Host "==> Creating $ZipPath ..."
Push-Location $StageDir
& tar.exe -a -c -f $ZipPath *
Pop-Location
if (-not (Test-Path $ZipPath)) { throw "Failed to create $ZipPath" }

$ZipSha = (Get-FileHash $ZipPath -Algorithm SHA256).Hash.ToLower()
Set-Content -Path "$ZipPath.sha256" -Value "$ZipSha  valinor-win-x64-hip.zip" -Encoding ASCII
Write-Host "  ZIP: $([math]::Round((Get-Item $ZipPath).Length/1MB, 1)) MiB  SHA256=$ZipSha"

# Build Inno Setup installer if ISCC.exe is installed
if (-not $SkipInstaller) {
    if ($IsccExe) {
        Write-Host "==> Building Windows Inno Setup installer with $IsccExe ..."
        $IssPath = Join-Path $RepoRoot "packaging\windows\valinor-setup.iss"
        & $IsccExe "/DAppCommit=$ShortSha" "/DStageDir=$StageDir" "/DOutputDir=$FullOutDir" $IssPath
        if ($LASTEXITCODE -ne 0) { throw "ISCC failed (exit $LASTEXITCODE)" }
        $SetupExe = Join-Path $FullOutDir "Valinor-Setup-win-x64.exe"
        $ExeSha = (Get-FileHash $SetupExe -Algorithm SHA256).Hash.ToLower()
        Set-Content -Path "$SetupExe.sha256" -Value "$ExeSha  Valinor-Setup-win-x64.exe" -Encoding ASCII
        Write-Host "  SETUP: $([math]::Round((Get-Item $SetupExe).Length/1MB, 1)) MiB  SHA256=$ExeSha"
    } else {
        Write-Warning "Inno Setup (ISCC.exe) not installed. Portable zip built; install Inno Setup 6 (winget install JRSoftware.InnoSetup) to build Valinor-Setup-win-x64.exe."
    }
}
Write-Host "=== Done! Artifacts in $FullOutDir ==="

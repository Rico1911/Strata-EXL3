[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('hip','cuda')][string]$Backend,
    [Parameter(Mandatory)][string]$SdkRoot,
    [string]$BuildDir = '',
    [ValidateRange(1,16)][int]$Jobs = 2
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$sdk = (Resolve-Path $SdkRoot).Path
if (!$BuildDir) { $BuildDir = Join-Path $root "build-windows-$Backend" }
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
if (Test-Path (Join-Path $BuildDir 'CMakeCache.txt')) { throw 'Use a fresh build directory.' }
$vswhere = Join-Path "${env:ProgramFiles(x86)}" 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Install Visual Studio 2022 C++ Build Tools.' }
$vc = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
& cmd.exe /d /c "call `"$vc`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1],$Matches[2],'Process') }
}
if ($LASTEXITCODE -ne 0) { throw 'MSVC environment initialization failed.' }
Get-Command cl.exe,cmake.exe,ninja.exe,rc.exe -ErrorAction Stop | Out-Null
$flags = @('-G','Ninja','-S',(Join-Path $root 'engine'),'-B',$BuildDir,
    '-DCMAKE_BUILD_TYPE=Release','-DSTRATA_PORTABLE=ON','-DSTRATA_GEOMETRY=flash_next',
    '-DSTRATA_NATIVE_EXPERTS=ON','-DSTRATA_OWN_CPU_QUANT=ON','-DSTRATA_Q6K_EXPERTS=ON',
    '-DSTRATA_ENABLE_SYCL=OFF','-DSTRATA_BUILD_TESTS=OFF','-DSTRATA_BUILD_SPLIT=OFF',
    '-DSTRATA_BUILD_CONVERSATION_TESTS=OFF','-DSTRATA_WINDOW_MAX_T=auto','-DSTRATA_WERROR=OFF')
if ($Backend -eq 'hip') {
    $clang = Join-Path $sdk 'lib\llvm\bin\clang++.exe'
    $cc = Join-Path $sdk 'lib\llvm\bin\clang.exe'
    $bitcode = Join-Path $sdk 'lib\llvm\amdgcn\bitcode'
    if (!(Test-Path $clang) -or !(Test-Path $bitcode)) { throw 'ROCm SDK development root is incomplete.' }
    $env:HIP_PATH = $sdk
    $env:ROCM_PATH = $sdk
    $env:PATH = (Join-Path $sdk 'bin') + ';' + $env:PATH
    $sdkUnix = $sdk.Replace('\','/')
    $flags += @('-DSTRATA_ENABLE_HIP=ON','-DSTRATA_ENABLE_CUDA=OFF',
        "-DCMAKE_C_COMPILER=$cc","-DCMAKE_CXX_COMPILER=$clang","-DCMAKE_HIP_COMPILER=$clang",
        "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$sdkUnix","-DCMAKE_PREFIX_PATH=$sdkUnix",
        "-DCMAKE_HIP_FLAGS=--rocm-path=$sdkUnix --rocm-device-lib-path=$sdkUnix/lib/llvm/amdgcn/bitcode",
        '-DCMAKE_HIP_ARCHITECTURES=gfx1201','-DHIP_PLATFORM=amd',
        '-DSTRATA_AMD_COMMUNITY_TUNING=ON','-DSTRATA_HIP_GFX906=OFF')
    & $clang --version
} else {
    $nvcc = Join-Path $sdk 'bin\nvcc.exe'
    if (!(Test-Path $nvcc)) { throw 'CUDA toolkit not found.' }
    $env:CUDA_PATH = $sdk
    $env:PATH = (Join-Path $sdk 'bin') + ';' + $env:PATH
    $flags += @('-DSTRATA_ENABLE_CUDA=ON','-DSTRATA_ENABLE_HIP=OFF',
        '-DCMAKE_C_COMPILER=cl','-DCMAKE_CXX_COMPILER=cl',"-DCMAKE_CUDA_COMPILER=$nvcc",
        "-DCUDAToolkit_ROOT=$sdk",'-DCMAKE_CUDA_ARCHITECTURES=86')
    & $nvcc --version
}
& cmake.exe @flags
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }
& cmake.exe --build $BuildDir --target strata --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw "Native build failed ($LASTEXITCODE)" }
$exe = Join-Path $BuildDir 'strata.exe'
if (!(Test-Path $exe -PathType Leaf)) { throw 'Expected strata.exe not found.' }
Get-FileHash $exe -Algorithm SHA256

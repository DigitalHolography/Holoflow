$ErrorActionPreference = 'Stop'
if ($env:GITHUB_REPOSITORY_ID -notmatch '^[1-9][0-9]*$') {
    throw 'GITHUB_REPOSITORY_ID must be a positive numeric repository ID.'
}
$workspace = (Resolve-Path -LiteralPath $env:GITHUB_WORKSPACE).Path

# Share a build across PRs on the same runner. CMake records absolute source and tool paths.
$identity = @($env:RUNNER_NAME, $workspace)
foreach ($name in 'CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'CUDAFLAGS', 'LDFLAGS',
                 'CUDACXX', 'CUDAHOSTCXX', 'CUDA_PATH', 'CMAKE_TOOLCHAIN_FILE',
                 'VCToolsInstallDir', 'WindowsSdkDir', 'WindowsSDKVersion', 'INCLUDE', 'LIB',
                 'Qt6_DIR', 'Qt6_ROOT', 'QTDIR', 'CMAKE_PREFIX_PATH') {
    $identity += "$name=$([Environment]::GetEnvironmentVariable($name))"
}
foreach ($name in 'cmake.exe', 'ninja.exe', 'cl.exe', 'link.exe', 'rc.exe', 'nvcc.exe', 'python.exe') {
    $tool = Get-Command $name -CommandType Application | Select-Object -First 1
    $identity += $tool.Source, (Get-FileHash -LiteralPath $tool.Source).Hash
}
$numpyVersion = python -c 'import numpy; print(numpy.__version__)'
if ($LASTEXITCODE -ne 0) { throw 'Could not determine the NumPy version.' }
$identity += "numpy=$numpyVersion"

# A build-system edit can change CMake defaults already recorded in the cache.
$buildInputs = git -C $workspace -c core.quotepath=false ls-files --cached --others --exclude-standard -- `
    ':(glob)**/CMakeLists.txt' ':(glob)**/*.cmake' 'CMakePresets.json' '.gitmodules' `
    '.github/workflows/testing.yml' 'tools/get_windows_pr_build_dir.ps1'
if ($LASTEXITCODE -ne 0) { throw 'Could not list the CMake and CI inputs.' }
foreach ($path in $buildInputs | Sort-Object -Unique) {
    $identity += $path, (Get-FileHash -LiteralPath (Join-Path $workspace $path)).Hash
}

$identityBytes = [Text.Encoding]::UTF8.GetBytes(($identity -join "`n"))
$key = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($identityBytes))
"C:/.fc/pr-builds/$env:GITHUB_REPOSITORY_ID/shared/$($key.Substring(0, 16).ToLowerInvariant())"

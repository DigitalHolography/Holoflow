param(
    [string]$BuildDirectory = 'build/msvc-multi',
    [string]$OutputDirectory,
    [ValidateSet('check', 'release')]
    [string]$Mode = 'check',
    [string]$StagingRoot = $env:USERPROFILE
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$config = Join-Path (Resolve-Path -LiteralPath $BuildDirectory).Path 'CPackConfig.cmake'
$parent = Get-Item -LiteralPath $StagingRoot
if (-not $parent.PSIsContainer) { throw "Staging root is not a directory: $StagingRoot" }
$name = 'hfp-' + [Guid]::NewGuid().ToString('N').Substring(0, 12)
$scratch = New-Item -ItemType Directory -Path (Join-Path $parent.FullName $name)

try {
    $arguments = @('--config', $config, '-C', 'Release',
        '-D', "CPACK_HOLOFLOW_PACKAGE_MODE=$Mode",
        '-D', "CPACK_HOLOFLOW_STAGING_ROOT=$($scratch.FullName)")
    if ($OutputDirectory) { $arguments += '-B', $OutputDirectory }
    cpack @arguments
    $packageExit = $LASTEXITCODE
} finally {
    $target = Get-Item -LiteralPath $scratch.FullName
    if (-not $target.PSIsContainer -or $target.Parent.FullName -ne $parent.FullName -or
        $target.Name -ne $name -or ($target.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Unexpected NSIS scratch directory: $($scratch.FullName)"
    }
    Remove-Item -LiteralPath $target.FullName -Recurse -Force
}
exit $packageExit

@echo off
setlocal DisableDelayedExpansion
if "%~1"=="" (
    echo Usage: .codex-msvc.cmd command [arguments...] 1>&2
    exit /b 2
)
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" if defined VCINSTALLDIR goto run

set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" (
    echo Cannot find "%vswhere%". 1>&2
    exit /b 1
)

rem Prefer a Visual Studio IDE installation, then try standalone Build Tools.
set "vsdevcmd="
call :find_vs
if not defined vsdevcmd call :find_vs -products *
if not defined vsdevcmd (
    echo Cannot find Visual Studio or Build Tools with the MSVC x64 tools. 1>&2
    exit /b 1
)
call "%vsdevcmd%" -no_logo -arch=x64 -host_arch=x64
if errorlevel 1 exit /b %errorlevel%

:run
%*
exit /b %errorlevel%

:find_vs
for /f "usebackq delims=" %%i in (`"%vswhere%" -latest %* -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    if exist "%%i\Common7\Tools\VsDevCmd.bat" set "vsdevcmd=%%i\Common7\Tools\VsDevCmd.bat"
)
exit /b

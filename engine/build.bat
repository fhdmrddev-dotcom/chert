@echo off
rem Build chert.exe for Turing (sm_75, RTX 20) and Ampere (sm_86, RTX 30) with CUDA 13 + MSVC 2022.
setlocal
rem the former names E2080_DEFS / E2080_OUT / E2080_ARCH still work
if not defined CHERT_DEFS if defined E2080_DEFS set "CHERT_DEFS=%E2080_DEFS%"
if not defined CHERT_OUT if defined E2080_OUT set "CHERT_OUT=%E2080_OUT%"
if not defined CHERT_ARCH if defined E2080_ARCH set "CHERT_ARCH=%E2080_ARCH%"
rem Visual Studio 2022 (any edition, or the Build Tools): found with vswhere, else the Build Tools' default folder
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || exit /b 1
rem CUDA: CUDA_PATH (set by the CUDA installer), else v13.0's default folder
set "NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\nvcc.exe"
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
cd /d "%~dp0"
if not exist build mkdir build
rem optional: CHERT_DEFS (extra -D flags), CHERT_OUT (exe name), CHERT_ARCH=75 (Turing only, faster for experiments)
set "OUT=chert.exe"
if defined CHERT_OUT set "OUT=%CHERT_OUT%"
set "ARCH=-gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86"
set "TAG=75_86"
if "%CHERT_ARCH%"=="75" set "ARCH=-gencode arch=compute_75,code=sm_75"
if "%CHERT_ARCH%"=="75" set "TAG=75"
set "FLAGS=-O3 -std=c++17 %ARCH% %CHERT_DEFS% -lineinfo -Xcompiler "/O2 /EHsc /MD" -Xptxas -v"
rem kernels.cu is compiled again only when it, kernels.h or env.h is newer than its object (always with CHERT_DEFS)
set "KOBJ=build\kernels_%TAG%.obj"
set NEED=1
if not defined CHERT_DEFS if exist %KOBJ% for /f %%i in ('powershell -NoProfile -Command "$o=(Get-Item '%KOBJ%').LastWriteTime; if ((Get-Item src\kernels.cu).LastWriteTime -gt $o -or (Get-Item src\kernels.h).LastWriteTime -gt $o -or (Get-Item src\env.h).LastWriteTime -gt $o) {1} else {0}"') do set NEED=%%i
if defined CHERT_DEFS set "KOBJ=build\kernels_defs.obj"
if "%NEED%"=="1" (
  "%NVCC%" %FLAGS% -c -o %KOBJ% src\kernels.cu 2> build\ptxas.log || (findstr /C:"error" build\ptxas.log & exit /b 1)
)
rem prefill.cu likewise (prompt chunks)
set "POBJ=build\prefill_%TAG%.obj"
set NEEDP=1
if not defined CHERT_DEFS if exist %POBJ% for /f %%i in ('powershell -NoProfile -Command "$o=(Get-Item '%POBJ%').LastWriteTime; if ((Get-Item src\prefill.cu).LastWriteTime -gt $o -or (Get-Item src\prefill.h).LastWriteTime -gt $o -or (Get-Item src\kernels.h).LastWriteTime -gt $o -or (Get-Item src\env.h).LastWriteTime -gt $o) {1} else {0}"') do set NEEDP=%%i
if defined CHERT_DEFS set "POBJ=build\prefill_defs.obj"
if "%NEEDP%"=="1" (
  "%NVCC%" %FLAGS% -c -o %POBJ% src\prefill.cu 2> build\ptxas_prefill.log || (findstr /C:"error" build\ptxas_prefill.log & exit /b 1)
)
"%NVCC%" %FLAGS% -o build\%OUT% src\engine.cpp %KOBJ% %POBJ% 2> build\ptxas_engine.log
set ERR=%ERRORLEVEL%
findstr /C:"error" build\ptxas.log build\ptxas_prefill.log build\ptxas_engine.log
exit /b %ERR%

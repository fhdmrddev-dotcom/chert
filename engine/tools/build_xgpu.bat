@echo off
rem Build the cross-GPU latency test for sm_75 (2080 Ti) and sm_86 (3080 Ti).
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\nvcc.exe"
cd /d "%~dp0.."
if not exist build mkdir build
"%NVCC%" -O3 -std=c++17 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -Xcompiler "/O2 /EHsc /MD" ^
  -o build\xgpu_lat.exe tools\xgpu_lat.cu > build\xgpu.log 2>&1
exit /b %ERRORLEVEL%

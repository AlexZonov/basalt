@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_PATH=E:\cuda\v13.5
cd /d E:\Projects\Mine\basalt-src-full
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=E:/cuda/v13.5/bin/nvcc.exe -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF -DBASALT_CUDA_RUNPATH=OFF
if errorlevel 1 exit /b 1
cmake --build build -j 8

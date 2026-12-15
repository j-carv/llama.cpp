@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (echo vcvars64 FALHOU & exit /b 1)
cd /d C:\dev\llama
cmake --build build-msvc --target llama-cli -j 4
exit /b %errorlevel%

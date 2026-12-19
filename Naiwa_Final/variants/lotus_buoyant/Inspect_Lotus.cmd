@echo off
setlocal
set "LotusBlenderExe=%LOTUS_BLENDER%"
if defined LotusBlenderExe if exist "%LotusBlenderExe%" goto launch
set "LotusBlenderExe=%ProgramFiles%\Blender Foundation\Blender 5.2\blender.exe"
if exist "%LotusBlenderExe%" goto launch
for /f "delims=" %%B in ('where blender.exe 2^>nul') do (
    set "LotusBlenderExe=%%B"
    goto launch
)
echo Blender 5.2 was not found. Install Blender or set LOTUS_BLENDER to blender.exe.
pause
exit /b 1
:launch
start "" "%LotusBlenderExe%" --factory-startup --python-exit-code 1 --python "%~dp0rendering\inspect_lotus.py"

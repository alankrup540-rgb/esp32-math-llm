@echo off
rem Copies the model onto the board's "model" partition.   Usage:  flash_model.bat COM5
rem Uses mathllm.bin (made by export.py) if it exists, otherwise the ready-made models\mathllm_v3.bin.
if "%1"=="" (
  echo Usage: flash_model.bat COMx     ^(use the port number from the chip-id step, e.g. COM5^)
  exit /b 1
)
set MODEL=%~dp0..\..\models\mathllm_v3.bin
if exist "%~dp0..\..\mathllm.bin" set MODEL=%~dp0..\..\mathllm.bin
echo Flashing %MODEL%
"%~dp0..\..\.venv\Scripts\python" -m esptool --chip esp32s3 --port %1 --baud 460800 write-flash 0x210000 "%MODEL%"

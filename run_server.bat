@echo off
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WORKAROUND=1
mkdir "%~dp0.venv\Lib\site-packages\_rocm_sdk_core\bin" 2>nul
mkdir "%~dp0.venv\Lib\site-packages\_rocm_sdk_libraries_custom\bin" 2>nul
"%~dp0.venv\Scripts\python.exe" "%~dp0clipsai_mcp_server.py"

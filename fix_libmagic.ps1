# Fix libmagic so ClipsAI can load on Windows.
# Run this with MCP Inspector CLOSED. Then restart the inspector and connect again.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Fixing libmagic for ClipsAI (Windows)..." -ForegroundColor Cyan
Write-Host ""

Write-Host "Syncing environment..." -ForegroundColor Yellow
uv sync

# clipsai depends on python-magic (no DLLs); it overwrites python-magic-bin. Remove it and reinstall -bin so the DLL is present.
Write-Host "Removing python-magic (no Windows DLLs)..." -ForegroundColor Yellow
cmd /c "uv pip uninstall python-magic 2>nul"

Write-Host "Installing python-magic-bin (includes libmagic.dll)..." -ForegroundColor Yellow
uv pip install python-magic-bin --force-reinstall

Write-Host ""
Write-Host "Testing ClipsAI import..." -ForegroundColor Yellow
# Use venv Python via cmd so stderr (e.g. pynvml warning) doesn't abort PowerShell
$testOut = "_test_out.txt"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $py) {
    cmd /c "cd /d `"$PSScriptRoot`" && .venv\Scripts\python.exe _test_clipsai.py > _test_out.txt 2>&1"
} else {
    cmd /c "cd /d `"$PSScriptRoot`" && uv run python _test_clipsai.py > _test_out.txt 2>&1"
}
$out = Get-Content $testOut -Raw -ErrorAction SilentlyContinue
Remove-Item $testOut -Force -ErrorAction SilentlyContinue
if ($out -match "OK") {
    $launcher = (Join-Path $PSScriptRoot "run_server.bat")
    Write-Host ""
    Write-Host "Success! ClipsAI loads." -ForegroundColor Green
    Write-Host ""
    Write-Host "In MCP Inspector, connect with (path has spaces - use cmd + quoted path):" -ForegroundColor Cyan
    Write-Host "  Command:  cmd.exe" -ForegroundColor Yellow
    Write-Host "  Arguments:  /C `"$launcher`"" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Do NOT use 'uv run' - it reinstalls python-magic and breaks libmagic." -ForegroundColor Gray
} else {
    Write-Host ""
    Write-Host "Import test output:" -ForegroundColor Yellow
    Write-Host $out
    Write-Host ""
    Write-Host "If you still see errors, run the tool again in Inspector - the error message will now show the exact reason." -ForegroundColor Cyan
}

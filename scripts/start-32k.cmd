@echo off
rem Qwen4-35B-A3B 32K tier launcher
rem Requires: WSL2 + the repo cloned inside WSL; set STRATA_API_KEY before running.
setlocal
if "%STRATA_API_KEY%"=="" (
  echo.
  echo   STRATA_API_KEY is not set. Run:  set STRATA_API_KEY=your-secret-key
  echo.
  pause
  exit /b 1
)
set "DISTRO=%WSL_DISTRO%"
if "%DISTRO%"=="" set "DISTRO=Ubuntu-24.04"
set "REPO=%REPO_IN_WSL%"
if "%REPO%"=="" set "REPO=$HOME/qwen4-repo"

echo Stopping any running instance ...
wsl -d %DISTRO% -- pkill -f "terminal/serve/server.py" >nul 2>&1
timeout /t 2 >nul

echo Starting Qwen4-35B-A3B 32K tier (context 32768, KV all in VRAM)
wsl -d %DISTRO% -- bash -lc "bash %REPO%/scripts/serve-tier.sh 32k"
echo.
echo Server exited.
pause

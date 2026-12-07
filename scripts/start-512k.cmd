@echo off
rem Qwen4-35B-A3B 512K tier launcher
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

echo Starting Qwen4-35B-A3B 512K tier (context 524288, 5.16 GiB KV in pinned RAM)
wsl -d %DISTRO% -- bash -lc "bash %REPO%/scripts/serve-tier.sh 512k"
echo.
echo Server exited.
pause

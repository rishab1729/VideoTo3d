@echo off
REM Usage: view_model.bat <path to trained model folder>
REM Example: view_model.bat output\baseline_truck_7k
REM You can also drag a model folder (e.g. from output\) onto this .bat file in Explorer.

if "%~1"=="" (
  echo Usage: view_model.bat ^<path to trained model folder^>
  echo Example: view_model.bat output\baseline_truck_7k
  echo.
  echo Available models in output\:
  dir /b "%~dp0output"
  pause
  exit /b 1
)

"%~dp0viewers\bin\SIBR_gaussianViewer_app.exe" -m "%~1"

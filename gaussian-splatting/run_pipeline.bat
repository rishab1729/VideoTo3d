@echo off
REM One command: video walkthrough -> trained 3D Gaussian Splatting scene.
REM Usage: run_pipeline.bat --video path\to\video.mp4 --name living_room [--fps 5] [--iterations 30000]

set CUDA_HOME=C:\External Programs\anaconda\envs\real_estate_seg\Library
set PATH=%CUDA_HOME%\bin;C:\External Programs\COLMAP\bin;C:\ffmpeg\bin;%PATH%
cd /d "%~dp0"

"C:\External Programs\anaconda\envs\real_estate_seg\python.exe" run_pipeline.py %*

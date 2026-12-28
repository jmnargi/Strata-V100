@echo off
REM Serve Muse-Glimmer 1.5 30B natively with Strata-V100 (strata-glimmer engine + Strata web UI/server).
REM 262k context, full weights on GPU, DFlash-2 K=4, q8_0 global KV (14.27 GiB VRAM), no API key.
REM Model name: local.  Web UI: http://100.88.152.61:8095/  OpenAI API: http://100.88.152.61:8095/v1
REM Anyone on your Tailscale tailnet can reach it; restrict in Tailscale Admin Console -> Access Controls.
cd /d "C:\Users\Jonathan\Desktop\Strata-V100-muse"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;%PATH%"
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
set "CUDA_VISIBLE_DEVICES=0"
python -m serve.server --engine strata --config muse-glimmer-v100-tailscale.json --host 0.0.0.0 --port 8095
if errorlevel 1 (
  echo Server exited with error %errorlevel%
  pause
)

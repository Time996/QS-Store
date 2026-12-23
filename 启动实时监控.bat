@echo off
cd /d "%~dp0"
echo Starting QuantLab realtime service on http://127.0.0.1:8767/realtime.html ...
echo Keep this window open while watching. Press Ctrl+C to stop.
python -X utf8 -m quantlab live

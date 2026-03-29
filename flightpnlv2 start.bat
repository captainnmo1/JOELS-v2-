@echo off
cd /d "C:\Users\Mohib\Desktop\flight pnL and ops gpt project\flightpnl_v2"
start "FlightPnL API" .\venv\Scripts\python.exe -m uvicorn api.main:app --port 8000
timeout /t 3
start "" "http://127.0.0.1:8000"
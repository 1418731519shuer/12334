@echo off
echo Starting Nail Detection API...
echo.

cd /d %~dp0

echo Setting environment variables...
set HF_ENDPOINT=https://hf-mirror.com

echo Activating Python environment...
call C:\Users\chen\PycharmProjects\pythonProject2\yolo\Scripts\activate.bat

echo Starting FastAPI server...
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause

@echo off
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
echo Done. Now run train.bat

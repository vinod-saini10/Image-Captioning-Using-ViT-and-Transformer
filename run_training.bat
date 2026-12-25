@echo off
call E:\Python_Environments\ImageCaptioning\Scripts\activate.bat
cd /d "%~dp0"
python -m src.train
pause

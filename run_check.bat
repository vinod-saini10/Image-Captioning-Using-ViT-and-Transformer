@echo off
call E:\Python_Environments\ImageCaptioning\Scripts\activate.bat
cd /d "%~dp0"
python -m scripts.check_dataset
pause

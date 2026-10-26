@echo off
rem Windows 개발용: engine 폴더를 PYTHONPATH에 넣고 엔진을 켠다. Python 환경은 engine\requirements.txt로 따로 만든다.
set HERE=%~dp0
set PYTHONPATH=%HERE%;%HERE%.deps;%PYTHONPATH%
if "%FACEGUARD_PYTHON%"=="" (set FACEGUARD_PYTHON=python)
"%FACEGUARD_PYTHON%" -m faceguard_engine %*

@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo Запуск информационно-аналитической системы WB VoC Analytics...
echo Пожалуйста, подождите 3 секунды, приложение откроется в браузере.
py -m streamlit run app.py
pause

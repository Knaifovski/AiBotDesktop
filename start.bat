@echo off
chcp 65001 >nul
title Нейросаня
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
  echo Не найден uv — установщик зависимостей. Установите его одной командой в PowerShell:
  echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  echo После установки закройте и заново откройте это окно.
  pause
  exit /b 1
)

if not exist "config.toml" (
  copy /y "config.example.toml" "config.toml" >nul
  echo Создан config.toml из примера.
)

echo Запускаю Нейросаню… Браузер с панелью управления откроется сам.
echo Чтобы остановить — закройте это окно или нажмите Ctrl+C.
echo.
uv run --extra all voice-assistant -c config.toml run
if errorlevel 1 (
  echo.
  echo Ассистент завершился с ошибкой. Смотрите сообщения выше и logs\assistant.log
  pause
)

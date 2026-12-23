@echo off
setlocal EnableExtensions
chcp 65001 >nul
title GTNH QQBot v12 - 单模型 Qwen2.5 1.5B
cd /d "%~dp0"

set "KMP_DUPLICATE_LIB_OK=TRUE"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONDONTWRITEBYTECODE=1"
set "TF_ENABLE_ONEDNN_OPTS=0"
set "PYTHONWARNINGS=ignore::FutureWarning"
set "TORCH_LOGS=-torch.utils.flop_counter"
set "GTNH_BASE_MODEL=%CD%\.cache\base_models\Qwen2.5-1.5B-Instruct"
set "GTNH_UNIFIED_ADAPTER=%CD%\dist\gtnh_unified_1p5b_v1\adapters\gtnh"
set "GTNH_WIKI_CATALOG_DIR=%CD%\dist\gtnh_unified_1p5b_v1\knowledge"

if not "%~1"=="" (
    set "CHOICE=%~1"
    goto dispatch
)

:menu
cls
echo ============================================================
echo          GTNH QQBot v12 - 单模型 Qwen2.5 1.5B
echo ============================================================
echo.
echo   [1] 群聊模式
echo   [2] 私聊模式
echo   [0] 退出
echo.
set "CHOICE="
set /p "CHOICE=请选择: "

:dispatch
if "%CHOICE%"=="1" goto group
if "%CHOICE%"=="2" goto private
if "%CHOICE%"=="0" goto end
echo.
echo 无效选项：%CHOICE%
pause
goto menu

:group
python scripts\qqbot_simulator.py --mode group
goto finished

:private
python scripts\qqbot_simulator.py --mode private
goto finished

:finished
if errorlevel 1 (
    echo.
    echo 模拟器异常退出，代码：%ERRORLEVEL%
)
if "%~1"=="" pause
exit /b %ERRORLEVEL%

:end
echo.
echo 已退出。
endlocal

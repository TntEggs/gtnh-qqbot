@echo off
setlocal EnableExtensions
chcp 65001 >nul
title GTNH QQBot v11 - 双模型证据推理与 Wiki 优先
cd /d "%~dp0..\.."

set "KMP_DUPLICATE_LIB_OK=TRUE"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONDONTWRITEBYTECODE=1"
set "TF_ENABLE_ONEDNN_OPTS=0"
set "PYTHONWARNINGS=ignore::FutureWarning"
set "TORCH_LOGS=-torch.utils.flop_counter"
set "GTNH_BASE_MODEL=%CD%\.cache\base_models\Qwen3-0.6B"
set "GTNH_REASONING_MODEL=%CD%\.cache\base_models\Qwen2.5-1.5B-Instruct"
set "GTNH_REASONING_ADAPTER=%CD%\dist\gtnh_qqbot_dual_lora_v11_grounded\adapters\reasoning"
set "GTNH_KNOWLEDGE_ADAPTER=%CD%\dist\gtnh_qqbot_dual_lora_v11_grounded\adapters\knowledge"
set "GTNH_STYLE_ADAPTER=%CD%\dist\gtnh_qqbot_dual_lora_v11_grounded\adapters\style"
set "GTNH_CHAT_CLASSIFIER=%CD%\dist\gtnh_qqbot_dual_lora_v11_grounded\classifiers\gtnh_chat_classifier.joblib"
set "GTNH_IMAGE_CLASSIFIER=%CD%\dist\gtnh_qqbot_dual_lora_v11_grounded\classifiers\gtnh_screenshot_classifier.pt"
set "GTNH_QUESTION_NLP=%CD%\dist\gtnh_qqbot_dual_lora_v11_grounded\nlp\gtnh_question_nlp_v1.pt"
set "GTNH_SEMANTIC_ROUTER=%CD%\dist\gtnh_qqbot_dual_lora_v11_grounded\router\gtnh_semantic_router_v1.npz"
set "GTNH_WIKI_CATALOG_DIR=%CD%\dist\gtnh_qqbot_dual_lora_v11_grounded\knowledge"

if not "%~1"=="" (
    set "CHOICE=%~1"
    goto dispatch
)

:menu
cls
echo ============================================================
echo             GTNH QQBot v11 - 双模型证据推理
echo ============================================================
echo.
echo   [1] 群聊模式
echo       普通消息忽略，只有 @GTNHBot 才回复
echo.
echo   [2] 私聊模式
echo       每条私聊消息都回复
echo.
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

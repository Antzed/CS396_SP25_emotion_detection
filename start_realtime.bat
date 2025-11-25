@echo off
echo 🎵 声音分类系统 - 实时麦克风识别
echo ================================
echo.

REM 检查Python是否可用
py --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python未安装或未正确配置
    echo 请确保Python已正确安装并添加到PATH环境变量
    pause
    exit /b 1
)

REM 检查模型文件
if not exist "models\best_real_data_model.pth" (
    if not exist "models\final_real_data_model.pth" (
        echo ❌ 未找到模型文件
        echo 请确保以下任一模型文件存在:
        echo - models\best_real_data_model.pth
        echo - models\final_real_data_model.pth
        pause
        exit /b 1
    ) else (
        set MODEL_PATH=models\final_real_data_model.pth
    )
) else (
    set MODEL_PATH=models\best_real_data_model.pth
)

echo 💡 使用模型: %MODEL_PATH%
echo.
echo 🎤 准备启动实时识别...
echo 💭 提示: 程序运行后请对着麦克风发出声音
echo ⏹️  按 Ctrl+C 可以停止程序
echo.
pause

echo 🚀 启动中...
py realtime_recognition.py --model %MODEL_PATH%

echo.
echo 🔇 程序已结束
pause 
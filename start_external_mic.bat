@echo off
chcp 65001 >nul
title 声音分类系统 - 外部麦克风 + 实时频谱

echo.
echo 🎵 声音分类系统 - 外部麦克风版
echo ===================================
echo.
echo 🎯 使用外部麦克风 (设备1)
echo 📊 显示实时频谱图
echo 💡 可视化音频信号和频谱
echo.

echo 🚀 启动中...
py simple_realtime.py --device 1 --spectrum

echo.
echo 按任意键退出...
pause >nul 
@echo off
chcp 65001 >nul
title 声音分类系统 - 简化版实时识别

echo.
echo 🎵 声音分类系统 - 简化版
echo ========================
echo.
echo 💡 这是一个简化版的实时麦克风识别程序
echo 🎯 支持识别 7 种声音类型
echo ⚡ 快速启动，易于使用
echo.

py simple_realtime.py

echo.
echo 按任意键退出...
pause >nul 
# 实时麦克风音频识别系统

## 功能介绍

这是一个基于训练好的声音分类模型的实时麦克风音频识别系统。系统可以：

- 🎤 实时录制麦克风输入
- 🔊 识别7种不同的声音类型
- 📊 显示识别结果和置信度
- ⚡ 提供实时反馈

## 支持的声音类型

1. **laughing** (笑声) - 正向反馈
2. **sighing** (叹气) - 负向情绪  
3. **tongue_clicking** (咂舌) - 焦躁/不耐烦
4. **throat_clearing** (清嗓) - 焦虑/紧张
5. **teeth_grinding** (磨牙) - 挫败/生气
6. **yawning** (打哈欠) - 厌烦/无聊
7. **lip_smacking** (抿嘴/咂嘴) - 期待/轻度愉悦

## 安装依赖

首先确保已安装所有必要的依赖：

```bash
pip install -r requirements.txt
```

如果遇到 `sounddevice` 相关问题，可以单独安装：

```bash
pip install sounddevice
```

### Windows 用户注意事项

在 Windows 上，可能需要安装额外的音频驱动：

```bash
# 如果遇到问题，尝试安装这些包
pip install pyaudio
# 或者
conda install portaudio
```

## 快速开始

### 1. 基础使用

```bash
python realtime_recognition.py
```

### 2. 指定模型

```bash
python realtime_recognition.py --model models/final_real_data_model.pth
```

### 3. 调整参数

```bash
python realtime_recognition.py \
    --buffer-seconds 4.0 \
    --overlap-seconds 1.5 \
    --confidence-threshold 0.7
```

### 4. 查看音频设备

```bash
python realtime_recognition.py --list-devices
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `models/best_real_data_model.pth` | 模型文件路径 |
| `--buffer-seconds` | `3.0` | 音频缓冲区长度（秒） |
| `--overlap-seconds` | `1.0` | 音频片段重叠时间（秒） |
| `--confidence-threshold` | `0.6` | 置信度阈值，低于此值的预测将被忽略 |
| `--list-devices` | - | 列出可用的音频设备 |

## 工作原理

1. **音频采集**: 系统持续录制麦克风输入，采样率为16kHz
2. **缓冲处理**: 音频被分割成3秒的片段，片段间有1秒重叠
3. **预处理**: 音频被归一化并转换为模型期望的格式
4. **模型推理**: 使用预训练的AST模型进行声音分类
5. **结果显示**: 显示识别结果、置信度和概率分布

## 输出示例

```
🔊 [14:23:45] 检测到: laughing
   📈 置信度: 0.873
   😊 情绪: positive
   📝 描述: 顾客满意或享受体验时常会发出的正向反馈
   📊 概率分布 (前3名):
      laughing: 0.873
      lip_smacking: 0.089
      sighing: 0.025
--------------------------------------------------
```

## 性能优化建议

### 1. 硬件要求
- **CPU**: 推荐4核心以上
- **内存**: 至少4GB RAM
- **GPU**: 可选，会自动检测CUDA可用性

### 2. 参数调优
- **降低延迟**: 减少 `buffer-seconds` (如2.0秒)
- **提高准确性**: 增加 `buffer-seconds` (如4.0秒)
- **减少误报**: 提高 `confidence-threshold` (如0.8)

### 3. 环境优化
- 安静的环境以减少背景噪音
- 使用质量好的麦克风
- 调整系统音频增益

## 故障排除

### 1. 找不到音频设备
```bash
# 列出可用设备
python realtime_recognition.py --list-devices

# 在某些系统上可能需要设置默认设备
export ALSA_PCM_DEVICE=0  # Linux
```

### 2. 模型加载失败
```bash
# 检查模型文件是否存在
ls -la models/

# 尝试使用另一个模型文件
python realtime_recognition.py --model models/final_real_data_model.pth
```

### 3. 权限问题
```bash
# Linux/Mac上可能需要音频权限
sudo usermod -a -G audio $USER
# 然后重新登录
```

### 4. 依赖问题
```bash
# 重新安装音频相关依赖
pip uninstall sounddevice pyaudio
pip install sounddevice

# 或者使用conda
conda install -c conda-forge sounddevice
```

## 高级功能

### 自定义音频设备
如果需要使用特定的音频设备，可以修改代码中的设备设置。

### 保存识别结果
系统会自动保存最近10次的识别结果，程序结束时会显示统计摘要。

### 集成到其他应用
`RealTimeAudioRecognizer` 类可以轻松集成到其他Python应用中：

```python
from realtime_recognition import RealTimeAudioRecognizer

# 创建识别器
recognizer = RealTimeAudioRecognizer(
    model_path='models/best_real_data_model.pth',
    confidence_threshold=0.7
)

# 开始识别
recognizer.start_recording()
```

## 联系与支持

如果遇到问题或需要技术支持，请检查：

1. 确保所有依赖都已正确安装
2. 检查音频设备是否正常工作
3. 确认模型文件完整且可访问
4. 查看控制台输出的错误信息

## 更新日志

- **v1.0**: 初始版本，支持实时麦克风识别
- 支持7种声音类型的分类
- 可调参数和设备列表功能 
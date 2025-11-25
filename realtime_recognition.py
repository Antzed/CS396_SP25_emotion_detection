#!/usr/bin/env python3
"""
实时麦克风音频识别程序
使用训练好的声音分类模型对麦克风输入进行实时识别
"""

import os
import sys
import time
import threading
import queue
import numpy as np
import torch
import librosa
import sounddevice as sd
from collections import deque
import argparse
from datetime import datetime

from config import Config, EMOTION_MAPPING, SOUND_DESCRIPTIONS
from model import create_model

class RealTimeAudioRecognizer:
    def __init__(self, model_path: str, config: Config = None, buffer_seconds: float = 3.0, 
                 overlap_seconds: float = 1.0, confidence_threshold: float = 0.6):
        """
        初始化实时音频识别器
        
        Args:
            model_path: 模型文件路径
            config: 配置对象
            buffer_seconds: 音频缓冲区长度（秒）
            overlap_seconds: 音频片段重叠时间（秒）
            confidence_threshold: 置信度阈值，低于此值的预测将被忽略
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🎯 使用设备: {self.device}")
        
        # 加载模型
        self._load_model(model_path, config)
        
        # 音频参数
        self.sample_rate = self.config.sample_rate
        self.buffer_seconds = buffer_seconds
        self.overlap_seconds = overlap_seconds
        self.confidence_threshold = confidence_threshold
        
        # 计算缓冲区大小
        self.buffer_size = int(self.sample_rate * buffer_seconds)
        self.overlap_size = int(self.sample_rate * overlap_seconds)
        self.hop_size = self.buffer_size - self.overlap_size
        
        # 音频缓冲区
        self.audio_buffer = deque(maxlen=self.buffer_size)
        self.audio_queue = queue.Queue()
        
        # 识别结果历史
        self.recognition_history = deque(maxlen=10)
        
        # 控制标志
        self.is_recording = False
        self.is_recognizing = False
        
        print(f"📊 音频参数:")
        print(f"   - 采样率: {self.sample_rate} Hz")
        print(f"   - 缓冲区长度: {buffer_seconds} 秒")
        print(f"   - 重叠时间: {overlap_seconds} 秒")
        print(f"   - 置信度阈值: {confidence_threshold}")
        print(f"   - 支持的类别: {', '.join(self.config.class_names)}")
    
    def _load_model(self, model_path: str, config: Config):
        """加载模型"""
        try:
            print(f"📥 加载模型: {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except Exception as e:
            print(f"⚠️  模型加载警告: {e}")
            try:
                # 导入Config类以便添加到安全全局变量
                torch.serialization.add_safe_globals([Config])
                checkpoint = torch.load(model_path, map_location=self.device)
            except:
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # 使用配置
        if config is None:
            self.config = checkpoint.get('config', Config())
        else:
            self.config = config
        
        # 创建并加载模型
        self.model = create_model(self.config, model_type="ast")
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ 模型加载成功!")
    
    def _audio_callback(self, indata, frames, time, status):
        """音频输入回调函数"""
        if status:
            print(f"⚠️  音频状态: {status}")
        
        # 将音频数据添加到队列
        audio_data = indata[:, 0]  # 使用单声道
        self.audio_queue.put(audio_data.copy())
    
    def _preprocess_audio(self, audio_data: np.ndarray) -> torch.Tensor:
        """预处理音频数据"""
        # 确保音频长度符合要求
        target_length = self.config.sample_rate * self.config.max_audio_length
        
        if len(audio_data) > target_length:
            # 截取中间部分
            start = (len(audio_data) - target_length) // 2
            audio_data = audio_data[start:start + target_length]
        elif len(audio_data) < target_length:
            # 零填充
            padding = target_length - len(audio_data)
            audio_data = np.pad(audio_data, (0, padding), mode='constant', constant_values=0)
        
        # 归一化
        if np.max(np.abs(audio_data)) > 0:
            audio_data = librosa.util.normalize(audio_data)
        
        # 转换为tensor
        audio_tensor = torch.tensor(audio_data, dtype=torch.float32).unsqueeze(0)
        return audio_tensor.to(self.device)
    
    def _recognize_audio(self, audio_data: np.ndarray) -> dict:
        """识别音频片段"""
        try:
            # 预处理音频
            audio_tensor = self._preprocess_audio(audio_data)
            
            # 进行推理
            with torch.no_grad():
                logits = self.model(audio_tensor)
                probabilities = torch.softmax(logits, dim=1)
                predicted_class_idx = torch.argmax(logits, dim=1).item()
                confidence = probabilities[0][predicted_class_idx].item()
            
            # 获取预测结果
            predicted_class = self.config.class_names[predicted_class_idx]
            emotion = EMOTION_MAPPING.get(predicted_class, "unknown")
            description = SOUND_DESCRIPTIONS.get(predicted_class, "无描述")
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'emotion': emotion,
                'description': description,
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'all_probabilities': {
                    self.config.class_names[i]: probabilities[0][i].item()
                    for i in range(len(self.config.class_names))
                }
            }
        
        except Exception as e:
            print(f"❌ 识别错误: {e}")
            return None
    
    def _audio_processor(self):
        """音频处理线程"""
        while self.is_recording:
            try:
                # 获取音频数据（设置超时避免阻塞）
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # 添加到缓冲区
                self.audio_buffer.extend(audio_chunk)
                
                # 当缓冲区满时进行识别
                if len(self.audio_buffer) >= self.buffer_size:
                    # 提取音频进行识别
                    audio_array = np.array(list(self.audio_buffer))
                    
                    # 识别音频
                    if self.is_recognizing:
                        result = self._recognize_audio(audio_array)
                        
                        if result and result['confidence'] >= self.confidence_threshold:
                            self.recognition_history.append(result)
                            self._display_result(result)
                    
                    # 移除旧的音频数据（保持重叠）
                    for _ in range(self.hop_size):
                        if self.audio_buffer:
                            self.audio_buffer.popleft()
            
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ 音频处理错误: {e}")
    
    def _display_result(self, result: dict):
        """显示识别结果"""
        print(f"\n🔊 [{result['timestamp']}] 检测到: {result['predicted_class']}")
        print(f"   📈 置信度: {result['confidence']:.3f}")
        print(f"   😊 情绪: {result['emotion']}")
        print(f"   📝 描述: {result['description']}")
        
        # 显示所有类别的概率（仅显示前3名）
        sorted_probs = sorted(result['all_probabilities'].items(), 
                            key=lambda x: x[1], reverse=True)[:3]
        print(f"   📊 概率分布 (前3名):")
        for class_name, prob in sorted_probs:
            print(f"      {class_name}: {prob:.3f}")
        print("-" * 50)
    
    def start_recording(self):
        """开始录音"""
        print("🎤 初始化麦克风...")
        
        try:
            # 检查音频设备
            devices = sd.query_devices()
            print("🔌 可用音频设备:")
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    print(f"   {i}: {device['name']} (输入通道: {device['max_input_channels']})")
            
            # 启动录音
            self.is_recording = True
            self.is_recognizing = True
            
            # 启动音频处理线程
            processor_thread = threading.Thread(target=self._audio_processor, daemon=True)
            processor_thread.start()
            
            print(f"\n🎵 开始实时音频识别...")
            print(f"💡 提示: 对着麦克风说话或发出声音，系统将实时识别")
            print(f"⚡ 按 Ctrl+C 停止识别\n")
            
            # 开始音频流
            with sd.InputStream(callback=self._audio_callback,
                              channels=1,
                              samplerate=self.sample_rate,
                              blocksize=int(self.sample_rate * 0.1)):  # 100ms blocks
                
                # 保持运行
                while self.is_recording:
                    time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n\n⏹️  用户停止录音")
        except Exception as e:
            print(f"❌ 录音错误: {e}")
        finally:
            self.stop_recording()
    
    def stop_recording(self):
        """停止录音"""
        self.is_recording = False
        self.is_recognizing = False
        print("🔇 录音已停止")
        
        # 显示识别历史摘要
        if self.recognition_history:
            print(f"\n📊 识别历史摘要 (最近{len(self.recognition_history)}次):")
            class_counts = {}
            for result in self.recognition_history:
                class_name = result['predicted_class']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"   {class_name}: {count} 次")
    
    def toggle_recognition(self):
        """切换识别状态"""
        self.is_recognizing = not self.is_recognizing
        status = "启用" if self.is_recognizing else "暂停"
        print(f"🔄 识别功能已{status}")

def check_dependencies():
    """检查必要的依赖"""
    required_packages = ['torch', 'librosa', 'sounddevice', 'transformers']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ 缺少依赖包: {', '.join(missing_packages)}")
        print(f"请运行: pip install {' '.join(missing_packages)}")
        return False
    
    return True

def main():
    parser = argparse.ArgumentParser(description="实时麦克风音频识别")
    parser.add_argument('--model', type=str, default='models/best_real_data_model.pth',
                       help='模型文件路径')
    parser.add_argument('--buffer-seconds', type=float, default=3.0,
                       help='音频缓冲区长度（秒）')
    parser.add_argument('--overlap-seconds', type=float, default=1.0,
                       help='音频重叠时间（秒）')
    parser.add_argument('--confidence-threshold', type=float, default=0.6,
                       help='置信度阈值')
    parser.add_argument('--list-devices', action='store_true',
                       help='列出音频设备')
    
    args = parser.parse_args()
    
    # 列出音频设备
    if args.list_devices:
        print("🔌 可用音频设备:")
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            device_type = []
            if device['max_input_channels'] > 0:
                device_type.append(f"输入({device['max_input_channels']})")
            if device['max_output_channels'] > 0:
                device_type.append(f"输出({device['max_output_channels']})")
            print(f"   {i}: {device['name']} - {', '.join(device_type)}")
        return
    
    # 检查依赖
    if not check_dependencies():
        return
    
    # 检查模型文件
    if not os.path.exists(args.model):
        print(f"❌ 模型文件不存在: {args.model}")
        print("可用的模型文件:")
        model_dir = "models"
        if os.path.exists(model_dir):
            for file in os.listdir(model_dir):
                if file.endswith('.pth'):
                    print(f"   {os.path.join(model_dir, file)}")
        return
    
    print("🎵 实时声音分类系统")
    print("=" * 50)
    
    try:
        # 创建识别器
        recognizer = RealTimeAudioRecognizer(
            model_path=args.model,
            buffer_seconds=args.buffer_seconds,
            overlap_seconds=args.overlap_seconds,
            confidence_threshold=args.confidence_threshold
        )
        
        # 开始录音和识别
        recognizer.start_recording()
        
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 
#!/usr/bin/env python3
"""
简化版实时麦克风音频识别程序
更容易使用的版本，适合快速演示
"""

import os
import time
import threading
import queue
import numpy as np
import torch
import librosa
import sounddevice as sd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
from datetime import datetime
import argparse

class SimpleRealTimeRecognizer:
    def __init__(self, device_id=None, show_spectrum=False):
        """初始化简化版识别器"""
        print("🎵 简化版声音分类系统")
        print("=" * 40)
        
        # 设备检测
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🎯 使用设备: {self.device}")
        
        # 音频设备设置
        self.audio_device_id = device_id
        self.show_spectrum = show_spectrum
        
        # 加载模型
        self._load_model()
        
        # 音频参数
        self.sample_rate = 16000
        self.buffer_seconds = 3.0
        self.confidence_threshold = 0.6
        
        # 缓冲区设置
        self.buffer_size = int(self.sample_rate * self.buffer_seconds)
        self.audio_buffer = deque(maxlen=self.buffer_size)
        self.audio_queue = queue.Queue()
        
        # 频谱显示相关
        if self.show_spectrum:
            self.spectrum_buffer = deque(maxlen=100)  # 保存最近100帧的频谱
            self.spectrum_queue = queue.Queue()
            self._setup_spectrum_plot()
        
        # 控制标志
        self.is_running = False
        
        # 声音类别描述
        self.class_descriptions = {
            "laughing": "😄 笑声 - 开心/满意",
            "sighing": "😔 叹气 - 失望/疲惫", 
            "tongue_clicking": "😤 咂舌 - 不耐烦",
            "throat_clearing": "😰 清嗓 - 紧张/焦虑",
            "teeth_grinding": "😠 磨牙 - 生气/挫败",
            "yawning": "😴 打哈欠 - 无聊/困倦",
            "lip_smacking": "😋 抿嘴 - 期待/满足"
        }
        
        print("✅ 初始化完成!")
    
    def _setup_spectrum_plot(self):
        """设置频谱图"""
        plt.ion()  # 开启交互模式
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # 时域波形图
        self.ax1.set_title('实时音频波形')
        self.ax1.set_xlabel('时间 (样本)')
        self.ax1.set_ylabel('幅度')
        self.ax1.grid(True)
        
        # 频域频谱图
        self.ax2.set_title('实时频谱 (0-8kHz)')
        self.ax2.set_xlabel('频率 (Hz)')
        self.ax2.set_ylabel('幅度 (dB)')
        self.ax2.grid(True)
        self.ax2.set_xlim(0, 8000)
        self.ax2.set_ylim(-80, 0)
        
        # 初始化空线条
        self.line1, = self.ax1.plot([], [])
        self.line2, = self.ax2.plot([], [])
        
        plt.tight_layout()
        plt.show(block=False)
    
    def _update_spectrum(self, audio_data):
        """更新频谱显示"""
        if not self.show_spectrum:
            return
        
        try:
            # 时域波形
            time_axis = np.arange(len(audio_data))
            self.line1.set_data(time_axis, audio_data)
            self.ax1.set_xlim(0, len(audio_data))
            self.ax1.set_ylim(np.min(audio_data) * 1.1, np.max(audio_data) * 1.1)
            
            # 频域频谱
            if len(audio_data) > 0:
                # 计算FFT
                fft = np.fft.rfft(audio_data)
                magnitude = np.abs(fft)
                
                # 转换为dB
                magnitude_db = 20 * np.log10(magnitude + 1e-10)
                
                # 频率轴
                freq_axis = np.fft.rfftfreq(len(audio_data), 1/self.sample_rate)
                
                # 只显示0-8kHz
                max_freq_idx = np.where(freq_axis <= 8000)[0][-1]
                
                self.line2.set_data(freq_axis[:max_freq_idx], magnitude_db[:max_freq_idx])
            
            # 刷新图像
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
        except Exception as e:
            pass  # 忽略绘图错误
    
    def _load_model(self):
        """加载模型"""
        # 查找可用的模型文件
        model_files = [
            "models/best_real_data_model.pth",
            "models/final_real_data_model.pth"
        ]
        
        model_path = None
        for path in model_files:
            if os.path.exists(path):
                model_path = path
                break
        
        if not model_path:
            raise FileNotFoundError("❌ 未找到模型文件! 请确保模型文件存在于models目录中")
        
        print(f"📥 加载模型: {model_path}")
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except:
            try:
                from config import Config
                torch.serialization.add_safe_globals([Config])
                checkpoint = torch.load(model_path, map_location=self.device)
            except:
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # 获取配置
        self.config = checkpoint.get('config')
        if self.config is None:
            from config import Config
            self.config = Config()
        
        # 创建模型
        from model import create_model
        self.model = create_model(self.config, model_type="ast")
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ 模型加载成功! 支持 {len(self.config.class_names)} 种声音类型")
    
    def _select_audio_device(self):
        """选择音频设备"""
        devices = sd.query_devices()
        input_devices = [(i, d) for i, d in enumerate(devices) if d['max_input_channels'] > 0]
        
        if not input_devices:
            raise Exception("❌ 未找到可用的音频输入设备!")
        
        print("\n🔌 可用的音频输入设备:")
        for i, (device_id, device_info) in enumerate(input_devices):
            channels = device_info['max_input_channels']
            name = device_info['name']
            print(f"   {i}: [设备{device_id}] {name} (输入通道: {channels})")
        
        # 如果指定了设备ID，直接使用
        if self.audio_device_id is not None:
            # 检查设备ID是否有效
            device_ids = [d_id for d_id, _ in input_devices]
            if self.audio_device_id in device_ids:
                selected_device = self.audio_device_id
                device_name = devices[selected_device]['name']
                print(f"🎯 使用指定设备: [设备{selected_device}] {device_name}")
                return selected_device
            else:
                print(f"⚠️  指定的设备ID {self.audio_device_id} 无效，将手动选择")
        
        # 手动选择设备
        while True:
            try:
                choice = input(f"\n请选择音频设备 (0-{len(input_devices)-1}): ").strip()
                if choice.isdigit():
                    choice = int(choice)
                    if 0 <= choice < len(input_devices):
                        selected_device = input_devices[choice][0]
                        device_name = input_devices[choice][1]['name']
                        print(f"✅ 已选择: [设备{selected_device}] {device_name}")
                        return selected_device
                print("❌ 请输入有效的设备编号")
            except KeyboardInterrupt:
                raise Exception("用户取消设备选择")
    
    def _audio_callback(self, indata, frames, time, status):
        """音频输入回调"""
        if not self.is_running:
            return
        
        if status:
            print(f"⚠️  音频状态: {status}")
        
        audio_data = indata[:, 0]  # 单声道
        self.audio_queue.put(audio_data.copy())
        
        # 如果需要显示频谱，也放入频谱队列
        if self.show_spectrum:
            self.spectrum_queue.put(audio_data.copy())
    
    def _preprocess_audio(self, audio_data):
        """预处理音频"""
        target_length = self.config.sample_rate * self.config.max_audio_length
        
        if len(audio_data) > target_length:
            start = (len(audio_data) - target_length) // 2
            audio_data = audio_data[start:start + target_length]
        elif len(audio_data) < target_length:
            padding = target_length - len(audio_data)
            audio_data = np.pad(audio_data, (0, padding), mode='constant')
        
        if np.max(np.abs(audio_data)) > 0:
            audio_data = librosa.util.normalize(audio_data)
        
        return torch.tensor(audio_data, dtype=torch.float32).unsqueeze(0).to(self.device)
    
    def _recognize_audio(self, audio_data):
        """识别音频"""
        try:
            audio_tensor = self._preprocess_audio(audio_data)
            
            with torch.no_grad():
                logits = self.model(audio_tensor)
                probabilities = torch.softmax(logits, dim=1)
                predicted_idx = torch.argmax(logits, dim=1).item()
                confidence = probabilities[0][predicted_idx].item()
            
            if confidence >= self.confidence_threshold:
                predicted_class = self.config.class_names[predicted_idx]
                description = self.class_descriptions.get(predicted_class, predicted_class)
                
                return {
                    'class': predicted_class,
                    'confidence': confidence,
                    'description': description,
                    'time': datetime.now().strftime("%H:%M:%S")
                }
        except Exception as e:
            print(f"⚠️ 识别错误: {e}")
        
        return None
    
    def _spectrum_processor(self):
        """频谱处理线程"""
        spectrum_data = deque(maxlen=1600)  # 约0.1秒的数据用于频谱显示
        
        while self.is_running:
            try:
                audio_chunk = self.spectrum_queue.get(timeout=0.1)
                spectrum_data.extend(audio_chunk)
                
                # 当有足够数据时更新频谱
                if len(spectrum_data) >= 1600:
                    self._update_spectrum(np.array(list(spectrum_data)))
                    # 清理一半数据，保持重叠
                    for _ in range(800):
                        if spectrum_data:
                            spectrum_data.popleft()
            
            except queue.Empty:
                continue
            except Exception as e:
                pass  # 忽略频谱处理错误
    
    def _audio_processor(self):
        """音频处理线程"""
        while self.is_running:
            try:
                audio_chunk = self.audio_queue.get(timeout=0.1)
                self.audio_buffer.extend(audio_chunk)
                
                if len(self.audio_buffer) >= self.buffer_size:
                    audio_array = np.array(list(self.audio_buffer))
                    result = self._recognize_audio(audio_array)
                    
                    if result:
                        print(f"\n🔊 [{result['time']}] {result['description']}")
                        print(f"   置信度: {result['confidence']:.2f}")
                        print("-" * 40)
                    
                    # 清理一半缓冲区，保持重叠
                    for _ in range(self.buffer_size // 2):
                        if self.audio_buffer:
                            self.audio_buffer.popleft()
            
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ 处理错误: {e}")
    
    def start(self):
        """开始识别"""
        print("\n🎤 检查音频设备...")
        
        # 选择音频设备
        try:
            selected_device = self._select_audio_device()
        except Exception as e:
            print(f"❌ 设备选择失败: {e}")
            return
        
        self.is_running = True
        
        # 启动音频处理线程
        processor_thread = threading.Thread(target=self._audio_processor, daemon=True)
        processor_thread.start()
        
        # 如果需要频谱显示，启动频谱处理线程
        if self.show_spectrum:
            spectrum_thread = threading.Thread(target=self._spectrum_processor, daemon=True)
            spectrum_thread.start()
            print("📊 实时频谱显示已启动")
        
        print(f"\n🎵 开始实时识别...")
        print("💡 对着麦克风发出以下声音:")
        for class_name, desc in self.class_descriptions.items():
            print(f"   • {desc}")
        print(f"\n⚡ 按 Ctrl+C 停止\n")
        
        try:
            with sd.InputStream(
                callback=self._audio_callback,
                device=selected_device,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=int(self.sample_rate * 0.1)
            ):
                while self.is_running:
                    time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n\n⏹️ 用户停止")
        except Exception as e:
            print(f"❌ 录音错误: {e}")
        finally:
            self.stop()
    
    def stop(self):
        """停止识别"""
        self.is_running = False
        print("🔇 识别已停止")
        
        if self.show_spectrum:
            plt.close('all')

def main():
    parser = argparse.ArgumentParser(description="简化版实时麦克风音频识别")
    parser.add_argument('--device', type=int, default=None,
                       help='音频设备ID (使用 --list-devices 查看可用设备)')
    parser.add_argument('--spectrum', action='store_true',
                       help='显示实时频谱')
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
    
    try:
        recognizer = SimpleRealTimeRecognizer(
            device_id=args.device,
            show_spectrum=args.spectrum
        )
        recognizer.start()
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        print("\n🔧 请检查:")
        print("1. Python环境是否正确安装")
        print("2. 依赖包是否已安装: pip install -r requirements.txt")
        print("3. 模型文件是否存在于models目录")
        print("4. 麦克风是否正常工作")

if __name__ == "__main__":
    main() 
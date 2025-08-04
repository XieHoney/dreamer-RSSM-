#!/usr/bin/env python3
"""
VSCode启动脚本 - 透明DreamerV2训练系统
"""

import sys
import os
sys.path.append('.')

def main():
    print("🎯 VSCode透明DreamerV2训练系统启动器")
    print("=" * 50)
    print("选择启动模式:")
    print("1. 交互式训练模式 (推荐)")
    print("2. 自动训练模式")
    print("3. 演示模式")
    print("4. 测试系统")
    print("5. 退出")
    print("=" * 50)
    
    while True:
        try:
            choice = input("请输入选择 (1-5): ").strip()
            
            if choice == '1':
                print("\n🚀 启动交互式训练模式...")
                from training_manager import interactive_training
                interactive_training()
                break
                
            elif choice == '2':
                print("\n🤖 启动自动训练模式...")
                import subprocess
                subprocess.run([sys.executable, "training_manager.py", "--auto", "--steps", "1000"])
                break
                
            elif choice == '3':
                print("\n🎮 启动演示模式...")
                import subprocess
                subprocess.run([sys.executable, "demo_transparent_training.py"])
                break
                
            elif choice == '4':
                print("\n🧪 启动系统测试...")
                import subprocess
                subprocess.run([sys.executable, "test_transparent_system.py"])
                break
                
            elif choice == '5':
                print("👋 退出")
                break
                
            else:
                print("❌ 无效选择，请输入1-5")
                
        except KeyboardInterrupt:
            print("\n👋 用户中断，退出")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")

if __name__ == "__main__":
    main() 
#!/usr/bin/env python3
"""
DreamerV2训练管理器 - 简化接口
提供易用的训练控制和管理功能
"""

import argparse
import json
import os
import time
import numpy as np
from datetime import datetime

class TrainingManager:
    """训练管理器 - 提供简化的训练控制接口"""
    
    def __init__(self, config_file=None):
        self.config = self.load_config(config_file)
        self.training_session = None
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        print(f"🎯 DreamerV2训练管理器")
        print(f"📋 会话ID: {self.session_id}")
    
    def load_config(self, config_file):
        """加载配置文件"""
        default_config = {
            'environment': {
                'domain': 'walker',
                'task': 'walk'
            },
            'training': {
                'total_steps': 1000,
                'batch_size': 10,
                'seq_len': 10,
                'eval_interval': 100,
                'seed_episodes': 2,
                'seed_steps': 100
            },
            'system': {
                'device': 'cpu',
                'save_interval': 100,
                'plot_interval': 50
            },
            'monitoring': {
                'real_time_plots': True,
                'detailed_logging': True,
                'checkpoint_frequency': 500
            }
        }
        
        if config_file and os.path.exists(config_file):
            with open(config_file, 'r', encoding='utf-8') as f:
                user_config = json.load(f)
                # 合并配置
                for key, value in user_config.items():
                    if key in default_config:
                        default_config[key].update(value)
                    else:
                        default_config[key] = value
        
        return default_config
    
    def start_training(self):
        """开始训练"""
        print("🚀 启动透明DreamerV2训练...")
        
        try:
            from transparent_dreamer_training import TransparentDreamerTraining
            from dreamerv2.training.config import DMCConfig
            from dreamerv2.utils.dmc_wrapper import DMCWrapper
            
            # 先创建环境获取观测和动作空间信息
            print("🌍 创建环境...")
            env = DMCWrapper(
                self.config['environment']['domain'],
                self.config['environment']['task']
            )
            obs, _ = env.reset()
            obs_shape = obs.shape
            action_size = env.action_space.shape[0]
            env.close()
            
            print(f"✅ 环境信息获取成功")
            print(f"   观测形状: {obs_shape}")
            print(f"   动作空间: {action_size}")
            
            # 创建配置
            config = DMCConfig(
                domain_name=self.config['environment']['domain'],
                task_name=self.config['environment']['task'],
                obs_shape=obs_shape,
                action_size=action_size,
                train_steps=self.config['training']['total_steps'],
                batch_size=self.config['training']['batch_size'],
                seq_len=self.config['training']['seq_len']
            )
            
            # 创建训练系统
            self.training_session = TransparentDreamerTraining(
                config, 
                self.config['system']['device']
            )
            
            # 设置环境
            obs_shape = self.training_session.setup_environment(
                self.config['environment']['domain'],
                self.config['environment']['task']
            )
            
            # 设置训练器
            action_size = self.training_session.env.action_space.shape[0]
            self.training_session.setup_trainer(obs_shape, action_size)
            
            # 收集种子数据
            self.training_session.collect_seed_data()
            
            print("✅ 训练系统初始化完成")
            return True
            
        except Exception as e:
            print(f"❌ 训练启动失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_training_step(self):
        """运行一步训练"""
        if not self.training_session:
            print("❌ 训练会话未初始化")
            return False
        
        try:
            self.training_session.train_step()
            return True
        except Exception as e:
            print(f"❌ 训练步骤失败: {e}")
            return False
    
    def run_evaluation(self):
        """运行评估"""
        if not self.training_session:
            print("❌ 训练会话未初始化")
            return False
        
        try:
            self.training_session.evaluate_step()
            return True
        except Exception as e:
            print(f"❌ 评估失败: {e}")
            return False
    
    def pause_training(self):
        """暂停训练"""
        print("⏸️ 训练已暂停")
        return True
    
    def resume_training(self):
        """恢复训练"""
        print("▶️ 训练已恢复")
        return True
    
    def save_checkpoint(self, description="手动检查点"):
        """保存检查点"""
        if not self.training_session:
            print("❌ 训练会话未初始化")
            return False
        
        try:
            checkpoint_info = {
                'description': description,
                'session_id': self.session_id,
                'config': self.config
            }
            self.training_session.transparent_trainer.log_checkpoint(checkpoint_info)
            print(f"💾 检查点已保存: {description}")
            return True
        except Exception as e:
            print(f"❌ 检查点保存失败: {e}")
            return False
    
    def get_training_status(self):
        """获取训练状态"""
        if not self.training_session:
            return {
                'status': '未初始化',
                'session_id': self.session_id
            }
        
        # 使用透明训练器的状态获取方法
        return self.training_session.transparent_trainer.get_training_status()
    
    def generate_report(self):
        """生成训练报告"""
        if not self.training_session:
            print("❌ 训练会话未初始化")
            return False
        
        try:
            self.training_session.transparent_trainer.generate_training_report()
            print("📋 训练报告已生成")
            return True
        except Exception as e:
            print(f"❌ 报告生成失败: {e}")
            return False

def interactive_training():
    """交互式训练模式"""
    print("🎮 交互式DreamerV2训练模式")
    print("=" * 50)
    print("可用命令:")
    print("  start    - 开始训练")
    print("  step     - 执行一步训练")
    print("  eval     - 执行评估")
    print("  pause    - 暂停训练")
    print("  resume   - 恢复训练")
    print("  status   - 查看训练状态")
    print("  save     - 保存检查点")
    print("  report   - 生成报告")
    print("  quit     - 退出")
    print("=" * 50)
    
    manager = TrainingManager()
    
    while True:
        try:
            command = input("\n🎯 请输入命令: ").strip().lower()
            
            if command == 'start':
                if manager.start_training():
                    print("✅ 训练已启动")
                else:
                    print("❌ 训练启动失败")
            
            elif command == 'step':
                if manager.run_training_step():
                    print("✅ 训练步骤完成")
                else:
                    print("❌ 训练步骤失败")
            
            elif command == 'eval':
                if manager.run_evaluation():
                    print("✅ 评估完成")
                else:
                    print("❌ 评估失败")
            
            elif command == 'pause':
                manager.pause_training()
            
            elif command == 'resume':
                manager.resume_training()
            
            elif command == 'status':
                status = manager.get_training_status()
                print("📊 训练状态:")
                for key, value in status.items():
                    print(f"  {key}: {value}")
            
            elif command == 'save':
                desc = input("请输入检查点描述: ").strip()
                if not desc:
                    desc = "手动检查点"
                manager.save_checkpoint(desc)
            
            elif command == 'report':
                manager.generate_report()
            
            elif command == 'quit':
                print("👋 再见!")
                break
            
            else:
                print("❓ 未知命令，请重试")
        
        except KeyboardInterrupt:
            print("\n👋 用户中断，退出程序")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")

def main():
    parser = argparse.ArgumentParser(description='DreamerV2训练管理器')
    parser.add_argument('--config', type=str, help='配置文件路径')
    parser.add_argument('--interactive', action='store_true', help='交互式模式')
    parser.add_argument('--auto', action='store_true', help='自动训练模式')
    parser.add_argument('--steps', type=int, default=1000, help='训练步数')
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_training()
    elif args.auto:
        print("🤖 自动训练模式")
        manager = TrainingManager(args.config)
        
        if manager.start_training():
            print(f"🚀 开始自动训练 {args.steps} 步...")
            
            for step in range(args.steps):
                if not manager.run_training_step():
                    print(f"❌ 训练在第 {step} 步失败")
                    break
                
                if step % 100 == 0:
                    print(f"📈 训练进度: {step}/{args.steps}")
                
                if step % args.steps // 10 == 0:  # 每10%保存一次检查点
                    manager.save_checkpoint(f"自动检查点_{step}")
            
            manager.generate_report()
            print("✅ 自动训练完成!")
        else:
            print("❌ 自动训练启动失败")
    else:
        print("请使用 --interactive 或 --auto 参数")

if __name__ == "__main__":
    main() 
#!/usr/bin/env python3
"""
测试透明训练系统的基本功能
"""

import sys
import os
sys.path.append('.')

import numpy as np
import torch

def test_basic_imports():
    """测试基本导入"""
    print("🔍 测试基本导入...")
    
    try:
        from dreamerv2.utils.dmc_wrapper import DMCWrapper
        print("✅ DMCWrapper 导入成功")
    except Exception as e:
        print(f"❌ DMCWrapper 导入失败: {e}")
        return False
    
    try:
        from dreamerv2.training.config import DMCConfig
        print("✅ DMCConfig 导入成功")
    except Exception as e:
        print(f"❌ DMCConfig 导入失败: {e}")
        return False
    
    try:
        from dreamerv2.training.trainer import Trainer
        print("✅ Trainer 导入成功")
    except Exception as e:
        print(f"❌ Trainer 导入失败: {e}")
        return False
    
    return True

def test_environment_creation():
    """测试环境创建"""
    print("\n🌍 测试环境创建...")
    
    try:
        from dreamerv2.utils.dmc_wrapper import DMCWrapper
        
        # 创建环境
        env = DMCWrapper('walker', 'walk')
        obs, _ = env.reset()
        
        print(f"✅ 环境创建成功")
        print(f"   观测形状: {obs.shape}")
        print(f"   动作空间: {env.action_space.shape}")
        
        return obs.shape, env.action_space.shape[0]
        
    except Exception as e:
        print(f"❌ 环境创建失败: {e}")
        return None, None

def test_config_creation():
    """测试配置创建"""
    print("\n⚙️ 测试配置创建...")
    
    try:
        from dreamerv2.training.config import DMCConfig
        
        # 创建配置
        config = DMCConfig(
            domain_name='walker',
            task_name='walk',
            obs_shape=(24,),  # 示例形状
            action_size=6,
            train_steps=100,
            batch_size=10,
            seq_len=10
        )
        
        print(f"✅ 配置创建成功")
        print(f"   训练步数: {config.train_steps}")
        print(f"   批次大小: {config.batch_size}")
        print(f"   序列长度: {config.seq_len}")
        
        return config
        
    except Exception as e:
        print(f"❌ 配置创建失败: {e}")
        return None

def test_trainer_creation():
    """测试训练器创建"""
    print("\n🧠 测试训练器创建...")
    
    try:
        from dreamerv2.training.config import DMCConfig
        from dreamerv2.training.trainer import Trainer
        
        # 创建配置
        config = DMCConfig(
            domain_name='walker',
            task_name='walk',
            obs_shape=(24,),
            action_size=6,
            train_steps=100,
            batch_size=10,
            seq_len=10
        )
        
        # 创建训练器
        device = torch.device('cpu')
        trainer = Trainer(config, device)
        
        print(f"✅ 训练器创建成功")
        print(f"   设备: {device}")
        print(f"   缓冲区已创建")
        
        return trainer
        
    except Exception as e:
        print(f"❌ 训练器创建失败: {e}")
        return None

def test_transparent_trainer():
    """测试透明训练器"""
    print("\n🎯 测试透明训练器...")
    
    try:
        from transparent_dreamer_training import TransparentTrainer
        from dreamerv2.training.config import DMCConfig
        
        # 创建配置
        config = DMCConfig(
            domain_name='walker',
            task_name='walk',
            obs_shape=(24,),
            action_size=6,
            train_steps=100,
            batch_size=10,
            seq_len=10
        )
        
        # 创建透明训练器
        transparent_trainer = TransparentTrainer(config, 'cpu')
        
        print(f"✅ 透明训练器创建成功")
        print(f"   保存目录: {transparent_trainer.save_dir}")
        
        # 测试日志记录
        transparent_trainer.log_phase("测试阶段", {"test": "value"})
        transparent_trainer.log_metrics({
            'episode_rewards': [1.0, 2.0, 3.0],
            'model_losses': [0.1, 0.09, 0.08]
        })
        
        print(f"✅ 日志记录功能正常")
        
        return transparent_trainer
        
    except Exception as e:
        print(f"❌ 透明训练器创建失败: {e}")
        return None

def main():
    """主测试函数"""
    print("🧪 开始测试透明训练系统")
    print("=" * 50)
    
    # 测试基本导入
    if not test_basic_imports():
        print("❌ 基本导入测试失败，停止测试")
        return
    
    # 测试环境创建
    obs_shape, action_size = test_environment_creation()
    if obs_shape is None:
        print("❌ 环境创建测试失败，停止测试")
        return
    
    # 测试配置创建
    config = test_config_creation()
    if config is None:
        print("❌ 配置创建测试失败，停止测试")
        return
    
    # 测试训练器创建
    trainer = test_trainer_creation()
    if trainer is None:
        print("❌ 训练器创建测试失败，停止测试")
        return
    
    # 测试透明训练器
    transparent_trainer = test_transparent_trainer()
    if transparent_trainer is None:
        print("❌ 透明训练器创建测试失败，停止测试")
        return
    
    print("\n🎉 所有测试通过!")
    print("=" * 50)
    print("系统可以正常启动训练")
    print("现在可以运行: python training_manager.py --interactive")

if __name__ == "__main__":
    main() 
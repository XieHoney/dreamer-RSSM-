#!/usr/bin/env python3
"""
简单测试脚本
"""

import sys
import os
sys.path.append('.')

def test_imports():
    """测试导入"""
    print("🔍 测试导入...")
    
    try:
        import torch
        print("✅ torch 导入成功")
    except Exception as e:
        print(f"❌ torch 导入失败: {e}")
        return False
    
    try:
        import numpy as np
        print("✅ numpy 导入成功")
    except Exception as e:
        print(f"❌ numpy 导入失败: {e}")
        return False
    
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
    
    return True

def test_actor_imports():
    """测试Actor模型导入"""
    print("\n🎭 测试Actor模型导入...")
    
    try:
        from dreamerv2.models.actor import DiscreteActionModel
        print("✅ DiscreteActionModel 导入成功")
    except Exception as e:
        print(f"❌ DiscreteActionModel 导入失败: {e}")
        return False
    
    try:
        from dreamerv2.models.actor import ContinuousActionModel
        print("✅ ContinuousActionModel 导入成功")
    except Exception as e:
        print(f"❌ ContinuousActionModel 导入失败: {e}")
        return False
    
    return True

def test_trainer_import():
    """测试训练器导入"""
    print("\n🧠 测试训练器导入...")
    
    try:
        from dreamerv2.training.trainer import Trainer
        print("✅ Trainer 导入成功")
    except Exception as e:
        print(f"❌ Trainer 导入失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

def main():
    """主函数"""
    print("🧪 开始简单测试")
    print("=" * 30)
    
    if not test_imports():
        print("❌ 基本导入测试失败")
        return
    
    if not test_actor_imports():
        print("❌ Actor模型导入测试失败")
        return
    
    if not test_trainer_import():
        print("❌ 训练器导入测试失败")
        return
    
    print("\n🎉 所有测试通过!")

if __name__ == "__main__":
    main() 
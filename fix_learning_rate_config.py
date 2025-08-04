#!/usr/bin/env python3
"""
修正学习率配置传递问题的脚本
"""

import json
import os

def fix_learning_rate_config():
    """修正学习率配置传递问题"""
    
    print("🔧 修正学习率配置传递问题")
    print("=" * 50)
    
    # 读取当前配置
    with open('training_config.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    print("📋 当前配置中的学习率设置:")
    optimization = config.get('optimization', {})
    print(f"   model_lr: {optimization.get('model_lr', '未设置')}")
    print(f"   actor_lr: {optimization.get('actor_lr', '未设置')}")
    print(f"   value_lr: {optimization.get('value_lr', '未设置')}")
    
    # 检查是否需要添加lr字段
    if 'lr' not in config:
        print("\n➕ 添加lr字段到配置中...")
        config['lr'] = {
            'model': optimization.get('model_lr', 2e-4),
            'actor': optimization.get('actor_lr', 4e-5),
            'critic': optimization.get('value_lr', 1e-4)
        }
    else:
        print("\n🔄 更新lr字段...")
        config['lr'] = {
            'model': optimization.get('model_lr', config['lr'].get('model', 2e-4)),
            'actor': optimization.get('actor_lr', config['lr'].get('actor', 4e-5)),
            'critic': optimization.get('value_lr', config['lr'].get('critic', 1e-4))
        }
    
    print("\n✅ 修正后的lr配置:")
    print(f"   model: {config['lr']['model']}")
    print(f"   actor: {config['lr']['actor']}")
    print(f"   critic: {config['lr']['critic']}")
    
    # 保存修正后的配置
    with open('training_config_fixed.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 修正后的配置已保存到: training_config_fixed.json")
    
    # 创建学习率衰减配置示例
    print("\n📝 创建学习率衰减配置示例...")
    lr_schedule_config = {
        "learning_rate_schedule": {
            "type": "step_decay",
            "initial_lr": {
                "model": 6e-4,
                "actor": 8e-5,
                "critic": 8e-5
            },
            "decay_steps": 500,
            "decay_rate": 0.9,
            "min_lr": {
                "model": 1e-5,
                "actor": 1e-6,
                "critic": 1e-6
            }
        }
    }
    
    with open('lr_schedule_example.json', 'w', encoding='utf-8') as f:
        json.dump(lr_schedule_config, f, indent=2, ensure_ascii=False)
    
    print(f"💾 学习率衰减配置示例已保存到: lr_schedule_example.json")
    
    return config

def create_learning_rate_scheduler():
    """创建学习率调度器示例"""
    
    print("\n🎯 学习率调度器实现建议:")
    print("=" * 50)
    
    scheduler_code = '''
# 学习率调度器实现示例
import torch.optim.lr_scheduler as lr_scheduler

class DreamerLRScheduler:
    """DreamerV2学习率调度器"""
    
    def __init__(self, config):
        self.config = config
        self.model_scheduler = None
        self.actor_scheduler = None
        self.critic_scheduler = None
        
    def setup_schedulers(self, model_optimizer, actor_optimizer, critic_optimizer):
        """设置学习率调度器"""
        
        # 模型学习率调度器 - 使用StepLR
        self.model_scheduler = lr_scheduler.StepLR(
            model_optimizer, 
            step_size=self.config.get('lr_decay_steps', 500),
            gamma=self.config.get('lr_decay_rate', 0.9)
        )
        
        # Actor学习率调度器 - 使用ExponentialLR
        self.actor_scheduler = lr_scheduler.ExponentialLR(
            actor_optimizer,
            gamma=self.config.get('actor_lr_decay_rate', 0.95)
        )
        
        # Critic学习率调度器 - 使用CosineAnnealingLR
        self.critic_scheduler = lr_scheduler.CosineAnnealingLR(
            critic_optimizer,
            T_max=self.config.get('total_steps', 1000)
        )
    
    def step(self):
        """更新学习率"""
        if self.model_scheduler:
            self.model_scheduler.step()
        if self.actor_scheduler:
            self.actor_scheduler.step()
        if self.critic_scheduler:
            self.critic_scheduler.step()
    
    def get_current_lr(self):
        """获取当前学习率"""
        return {
            'model': self.model_scheduler.get_last_lr()[0] if self.model_scheduler else None,
            'actor': self.actor_scheduler.get_last_lr()[0] if self.actor_scheduler else None,
            'critic': self.critic_scheduler.get_last_lr()[0] if self.critic_scheduler else None
        }
'''
    
    with open('lr_scheduler_example.py', 'w', encoding='utf-8') as f:
        f.write(scheduler_code)
    
    print("💾 学习率调度器示例已保存到: lr_scheduler_example.py")

def main():
    """主函数"""
    print("🚀 DreamerV2学习率配置修正工具")
    print("=" * 60)
    
    # 修正配置
    fixed_config = fix_learning_rate_config()
    
    # 创建学习率调度器示例
    create_learning_rate_scheduler()
    
    print("\n✅ 配置修正完成！")
    print("\n📋 下一步操作建议:")
    print("1. 使用 training_config_fixed.json 替换原配置文件")
    print("2. 参考 lr_scheduler_example.py 实现学习率衰减")
    print("3. 在训练器中集成学习率调度器")
    print("4. 重新运行训练以验证学习率变化")

if __name__ == "__main__":
    main() 
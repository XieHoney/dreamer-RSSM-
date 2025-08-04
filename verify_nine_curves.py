#!/usr/bin/env python3
"""
验证九个曲线功能的脚本
"""

import json
import os
from datetime import datetime

def verify_nine_curves():
    """验证九个曲线的数据是否完整"""
    
    # 找到最新的训练目录
    training_dirs = [d for d in os.listdir('.') if d.startswith('transparent_training_')]
    if not training_dirs:
        print("❌ 未找到训练目录")
        return
    
    latest_dir = max(training_dirs)
    print(f"📁 检查训练目录: {latest_dir}")
    
    # 读取最新的训练状态
    state_file = os.path.join(latest_dir, 'training_state_latest.json')
    if not os.path.exists(state_file):
        print("❌ 未找到训练状态文件")
        return
    
    with open(state_file, 'r', encoding='utf-8') as f:
        state = json.load(f)
    
    metrics = state.get('metrics', {})
    
    print("\n🔍 九个曲线数据验证:")
    print("=" * 50)
    
    # 1. Episode奖励曲线
    episode_rewards = metrics.get('episode_rewards', [])
    print(f"1. Episode奖励曲线: {'✅' if episode_rewards else '❌'} ({len(episode_rewards)} 个数据点)")
    
    # 2. 训练损失曲线 (model_loss, actor_loss, value_loss)
    model_loss = metrics.get('model_loss', [])
    actor_loss = metrics.get('actor_loss', [])
    value_loss = metrics.get('value_loss', [])
    print(f"2. 训练损失曲线: {'✅' if model_loss and actor_loss and value_loss else '❌'} (模型:{len(model_loss)}, Actor:{len(actor_loss)}, Critic:{len(value_loss)})")
    
    # 3. KL散度
    kl_loss = metrics.get('kl_loss', [])
    print(f"3. KL散度曲线: {'✅' if kl_loss else '❌'} ({len(kl_loss)} 个数据点)")
    
    # 4. 梯度范数
    grad_norms = metrics.get('grad_norms', {})
    model_grads = grad_norms.get('model', [])
    actor_grads = grad_norms.get('actor', [])
    critic_grads = grad_norms.get('critic', [])
    print(f"4. 梯度范数曲线: {'✅' if model_grads and actor_grads and critic_grads else '❌'} (模型:{len(model_grads)}, Actor:{len(actor_grads)}, Critic:{len(critic_grads)})")
    
    # 5. 学习率
    learning_rates = metrics.get('learning_rates', {})
    model_lr = learning_rates.get('model', [])
    actor_lr = learning_rates.get('actor', [])
    critic_lr = learning_rates.get('critic', [])
    print(f"5. 学习率曲线: {'✅' if model_lr and actor_lr and critic_lr else '❌'} (模型:{len(model_lr)}, Actor:{len(actor_lr)}, Critic:{len(critic_lr)})")
    
    # 6. 奖励分布
    print(f"6. 奖励分布: {'✅' if episode_rewards else '❌'} (基于Episode奖励数据)")
    
    # 7. 观测重建损失
    obs_loss = metrics.get('obs_loss', [])
    print(f"7. 观测重建损失曲线: {'✅' if obs_loss else '❌'} ({len(obs_loss)} 个数据点)")
    
    # 8. 策略熵
    policy_entropies = metrics.get('policy_entropies', [])
    print(f"8. 策略熵曲线: {'✅' if policy_entropies else '❌'} ({len(policy_entropies)} 个数据点)")
    
    # 9. 训练状态
    phase_history = state.get('phase_history', [])
    print(f"9. 训练状态: {'✅' if phase_history else '❌'} ({len(phase_history)} 个阶段记录)")
    
    # 检查监控图表文件
    png_files = [f for f in os.listdir(latest_dir) if f.endswith('.png')]
    print(f"\n📊 监控图表文件: {'✅' if png_files else '❌'} ({len(png_files)} 个图表文件)")
    
    # 统计信息
    print(f"\n📈 训练统计:")
    print(f"   总步数: {state.get('current_step', 0)}")
    print(f"   总Episode: {state.get('current_episode', 0)}")
    print(f"   平均奖励: {state.get('average_reward', 0):.4f}")
    
    # 检查是否有数据缺失
    missing_data = []
    if not episode_rewards:
        missing_data.append("Episode奖励")
    if not model_loss or not actor_loss or not value_loss:
        missing_data.append("训练损失")
    if not kl_loss:
        missing_data.append("KL散度")
    if not model_grads or not actor_grads or not critic_grads:
        missing_data.append("梯度范数")
    if not model_lr or not actor_lr or not critic_lr:
        missing_data.append("学习率")
    if not obs_loss:
        missing_data.append("观测重建损失")
    if not policy_entropies:
        missing_data.append("策略熵")
    if not phase_history:
        missing_data.append("训练状态")
    
    if missing_data:
        print(f"\n⚠️  缺失数据: {', '.join(missing_data)}")
    else:
        print(f"\n🎉 九个曲线功能完整实现！")

if __name__ == "__main__":
    verify_nine_curves() 
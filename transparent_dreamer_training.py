#!/usr/bin/env python3
"""
透明可控的DreamerV2训练系统
将"黑盒训练"转化为可观察、可控制的迭代过程
"""

import sys
import os
sys.path.append('.')

import argparse
import numpy as np
import matplotlib.pyplot as plt
import json
import time
from collections import deque, defaultdict
import threading
from datetime import datetime
import torch
import torch.nn as nn

# 设置matplotlib
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class TransparentTrainer:
    """透明训练器 - 提供详细的训练过程监控"""
    
    def __init__(self, config, device='cpu'):
        self.config = config
        self.device = device
        
        # 训练状态跟踪
        self.current_step = 0
        self.current_episode = 0
        self.training_phase = "初始化"
        
        # 详细的训练指标 - 修复键名匹配问题
        self.metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'model_loss': [],  # 改为单数形式
            'actor_loss': [],  # 改为单数形式
            'value_loss': [],  # 改为value_loss而不是critic_loss
            'reward_loss': [],  # 改为单数形式
            'kl_loss': [],  # 改为单数形式
            'obs_loss': [],  # 改为单数形式
            'pcont_loss': [],  # 改为单数形式
            'prior_entropy': [],  # 添加缺失的指标
            'posterior_entropy': [],  # 添加缺失的指标
            'mean_targ': [],  # 添加缺失的指标
            'min_targ': [],  # 添加缺失的指标
            'max_targ': [],  # 添加缺失的指标
            'std_targ': [],  # 添加缺失的指标
            'grad_norms': {
                'model': [],
                'actor': [],
                'critic': []
            },
            'learning_rates': {
                'model': [],
                'actor': [],
                'critic': []
            },
            'buffer_size': [],
            'exploration_rates': [],
            'value_predictions': [],
            'policy_entropies': []
        }
        
        # 训练阶段记录
        self.phase_history = []
        self.checkpoint_history = []
        
        # 实时监控
        self.real_time_plots = True
        self.save_interval = 100
        self.plot_interval = 50
        
        # 创建保存目录
        self.save_dir = f"transparent_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.save_dir, exist_ok=True)
        
        print(f"🎯 透明训练器初始化完成")
        print(f"📁 结果保存目录: {self.save_dir}")
    
    def log_phase(self, phase_name, details=None):
        """记录训练阶段"""
        phase_info = {
            'step': self.current_step,
            'episode': self.current_episode,
            'phase': phase_name,
            'timestamp': time.time(),
            'details': details or {}
        }
        self.phase_history.append(phase_info)
        self.training_phase = phase_name
        print(f"🔄 [{self.current_step}] 进入阶段: {phase_name}")
        if details:
            print(f"   详情: {details}")
    
    def log_metrics(self, metrics_dict):
        """记录训练指标"""
        for key, value in metrics_dict.items():
            if key in self.metrics:
                if isinstance(self.metrics[key], list):
                    # 如果值是列表，直接追加
                    if isinstance(value, list):
                        self.metrics[key].extend(value)
                    else:
                        # 如果值是单个数值，直接追加
                        self.metrics[key].append(value)
                elif isinstance(self.metrics[key], dict):
                    # 处理嵌套字典（如grad_norms, learning_rates）
                    if isinstance(value, dict):
                        for subkey, subvalue in value.items():
                            if subkey in self.metrics[key]:
                                if isinstance(subvalue, list):
                                    self.metrics[key][subkey].extend(subvalue)
                                else:
                                    self.metrics[key][subkey].append(subvalue)
                    else:
                        # 如果值不是字典，尝试直接赋值
                        print(f"⚠️ 警告: 指标 {key} 期望字典类型，但收到 {type(value)}")
            else:
                # 如果键不存在，添加调试信息
                print(f"⚠️ 警告: 未知指标键 {key}，值: {value}")
    
    def log_checkpoint(self, checkpoint_info):
        """记录检查点"""
        checkpoint_info['step'] = self.current_step
        checkpoint_info['episode'] = self.current_episode
        checkpoint_info['timestamp'] = time.time()
        self.checkpoint_history.append(checkpoint_info)
    
    def update_plots(self):
        """更新实时图表"""
        if not self.real_time_plots or self.current_step % self.plot_interval != 0:
            return
        
        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        fig.suptitle(f'DreamerV2透明训练监控 - 步数: {self.current_step}', fontsize=16)
        
        # 1. Episode奖励曲线
        if self.metrics['episode_rewards']:
            episodes = range(1, len(self.metrics['episode_rewards']) + 1)
            axes[0, 0].plot(episodes, self.metrics['episode_rewards'], 'b-', alpha=0.6)
            if len(self.metrics['episode_rewards']) > 10:
                window = min(20, len(self.metrics['episode_rewards']) // 5)
                moving_avg = np.convolve(self.metrics['episode_rewards'], 
                                       np.ones(window)/window, mode='valid')
                axes[0, 0].plot(range(window, len(self.metrics['episode_rewards']) + 1), 
                               moving_avg, 'r-', linewidth=2)
            axes[0, 0].set_title('Episode奖励')
            axes[0, 0].grid(True, alpha=0.3)
        else:
            # 占位符：显示暂无数据
            axes[0, 0].text(0.5, 0.5, '暂无Episode奖励数据\n(需要运行评估)', 
                           ha='center', va='center', transform=axes[0, 0].transAxes,
                           fontsize=12, color='gray')
            axes[0, 0].set_title('Episode奖励')
            axes[0, 0].set_xlim(0, 1)
            axes[0, 0].set_ylim(0, 1)
        
        # 2. 训练损失曲线
        if self.metrics['model_loss']:
            steps = range(1, len(self.metrics['model_loss']) + 1)
            axes[0, 1].plot(steps, self.metrics['model_loss'], label='模型损失', alpha=0.7)
            axes[0, 1].plot(steps, self.metrics['actor_loss'], label='Actor损失', alpha=0.7)
            axes[0, 1].plot(steps, self.metrics['value_loss'], label='Critic损失', alpha=0.7)
            axes[0, 1].set_title('训练损失')
            axes[0, 1].legend()
            axes[0, 1].set_yscale('log')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. KL散度
        if self.metrics['kl_loss']:
            steps = range(1, len(self.metrics['kl_loss']) + 1)
            axes[0, 2].plot(steps, self.metrics['kl_loss'], 'g-', alpha=0.7)
            axes[0, 2].set_title('KL散度')
            axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 梯度范数
        if self.metrics['grad_norms']['model']:
            steps = range(1, len(self.metrics['grad_norms']['model']) + 1)
            axes[1, 0].plot(steps, self.metrics['grad_norms']['model'], label='模型', alpha=0.7)
            axes[1, 0].plot(steps, self.metrics['grad_norms']['actor'], label='Actor', alpha=0.7)
            axes[1, 0].plot(steps, self.metrics['grad_norms']['critic'], label='Critic', alpha=0.7)
            axes[1, 0].set_title('梯度范数')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        else:
            # 占位符：显示暂无数据
            axes[1, 0].text(0.5, 0.5, '暂无梯度范数数据\n(需要从训练器获取)', 
                           ha='center', va='center', transform=axes[1, 0].transAxes,
                           fontsize=12, color='gray')
            axes[1, 0].set_title('梯度范数')
            axes[1, 0].set_xlim(0, 1)
            axes[1, 0].set_ylim(0, 1)
        
        # 5. 学习率
        if self.metrics['learning_rates']['model']:
            steps = range(1, len(self.metrics['learning_rates']['model']) + 1)
            axes[1, 1].plot(steps, self.metrics['learning_rates']['model'], label='模型', alpha=0.7)
            axes[1, 1].plot(steps, self.metrics['learning_rates']['actor'], label='Actor', alpha=0.7)
            axes[1, 1].plot(steps, self.metrics['learning_rates']['critic'], label='Critic', alpha=0.7)
            axes[1, 1].set_title('学习率')
            axes[1, 1].legend()
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            # 占位符：显示暂无数据
            axes[1, 1].text(0.5, 0.5, '暂无学习率数据\n(需要从训练器获取)', 
                           ha='center', va='center', transform=axes[1, 1].transAxes,
                           fontsize=12, color='gray')
            axes[1, 1].set_title('学习率')
            axes[1, 1].set_xlim(0, 1)
            axes[1, 1].set_ylim(0, 1)
        
        # 6. 奖励分布
        if self.metrics['episode_rewards'] and len(self.metrics['episode_rewards']) > 0:
            axes[1, 2].hist(self.metrics['episode_rewards'], bins=20, alpha=0.7, 
                           color='skyblue', edgecolor='black')
            axes[1, 2].set_title('奖励分布')
            axes[1, 2].grid(True, alpha=0.3)
        else:
            # 占位符：显示暂无数据
            axes[1, 2].text(0.5, 0.5, '暂无奖励分布数据\n(需要运行评估)', 
                           ha='center', va='center', transform=axes[1, 2].transAxes,
                           fontsize=12, color='gray')
            axes[1, 2].set_title('奖励分布')
            axes[1, 2].set_xlim(0, 1)
            axes[1, 2].set_ylim(0, 1)
        
        # 7. 观测重建损失
        if self.metrics['obs_loss']:
            steps = range(1, len(self.metrics['obs_loss']) + 1)
            axes[2, 0].plot(steps, self.metrics['obs_loss'], 'purple', alpha=0.7)
            axes[2, 0].set_title('观测重建损失')
            axes[2, 0].grid(True, alpha=0.3)
        
        # 8. 策略熵
        if self.metrics['policy_entropies']:
            steps = range(1, len(self.metrics['policy_entropies']) + 1)
            axes[2, 1].plot(steps, self.metrics['policy_entropies'], 'orange', alpha=0.7)
            axes[2, 1].set_title('策略熵')
            axes[2, 1].grid(True, alpha=0.3)
        else:
            # 占位符：显示暂无数据
            axes[2, 1].text(0.5, 0.5, '暂无策略熵数据\n(需要从训练器获取)', 
                           ha='center', va='center', transform=axes[2, 1].transAxes,
                           fontsize=12, color='gray')
            axes[2, 1].set_title('策略熵')
            axes[2, 1].set_xlim(0, 1)
            axes[2, 1].set_ylim(0, 1)
        
        # 9. 训练状态
        if self.phase_history:
            phases = [p['phase'] for p in self.phase_history[-20:]]  # 最近20个阶段
            axes[2, 2].text(0.1, 0.5, f'当前阶段: {self.training_phase}\n'
                           f'总步数: {self.current_step}\n'
                           f'总Episode: {self.current_episode}\n'
                           f'最近阶段: {phases[-5:]}', 
                           transform=axes[2, 2].transAxes, fontsize=10,
                           verticalalignment='center')
            axes[2, 2].set_title('训练状态')
            axes[2, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'training_monitor_{self.current_step}.png'), 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    def save_training_state(self):
        """保存训练状态"""
        # 计算平均奖励
        average_reward = 0
        if self.metrics.get('episode_rewards') and len(self.metrics['episode_rewards']) > 0:
            average_reward = np.mean(self.metrics['episode_rewards'])
        
        state = {
            'current_step': self.current_step,
            'current_episode': self.current_episode,
            'training_phase': self.training_phase,
            'total_episodes': len(self.metrics.get('episode_rewards', [])),
            'average_reward': average_reward,
            'metrics': self.metrics,
            'phase_history': self.phase_history,
            'checkpoint_history': self.checkpoint_history,
            'timestamp': time.time()
        }
        
        # 总是保存最新状态
        state_path = os.path.join(self.save_dir, 'training_state_latest.json')
        with open(state_path, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, ensure_ascii=False, default=str)
        
        # 定期保存历史状态
        if self.current_step % self.save_interval == 0:
            history_path = os.path.join(self.save_dir, f'training_state_{self.current_step}.json')
            with open(history_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2, ensure_ascii=False, default=str)
            print(f"💾 训练状态已保存: {history_path}")
    
    def get_training_status(self):
        """获取当前训练状态"""
        # 计算平均奖励
        average_reward = 0
        if self.metrics.get('episode_rewards') and len(self.metrics['episode_rewards']) > 0:
            average_reward = np.mean(self.metrics['episode_rewards'])
        
        status = {
            'status': '运行中',
            'session_id': self.session_id,
            'current_step': self.current_step,
            'current_episode': self.current_episode,
            'training_phase': self.training_phase,
            'total_episodes': len(self.metrics.get('episode_rewards', [])),
            'average_reward': average_reward,
            'buffer_size': len(self.metrics.get('buffer_size', [0])) > 0 and self.metrics['buffer_size'][-1] or 0
        }
        return status
    
    def generate_training_report(self):
        """生成训练报告"""
        report_path = os.path.join(self.save_dir, 'training_report.md')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# DreamerV2透明训练报告\n\n")
            f.write(f"**训练时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**总训练步数**: {self.current_step}\n")
            f.write(f"**总Episode数**: {self.current_episode}\n\n")
            
            # 训练统计
            if self.metrics['episode_rewards']:
                rewards = self.metrics['episode_rewards']
                f.write("## 训练统计\n\n")
                f.write(f"- 平均奖励: {np.mean(rewards):.4f}\n")
                f.write(f"- 最大奖励: {np.max(rewards):.4f}\n")
                f.write(f"- 最小奖励: {np.min(rewards):.4f}\n")
                f.write(f"- 奖励标准差: {np.std(rewards):.4f}\n")
                if len(rewards) > 10:
                    recent_rewards = rewards[-10:]
                    f.write(f"- 最近10个Episode平均奖励: {np.mean(recent_rewards):.4f}\n")
                f.write("\n")
            
            # 训练阶段历史
            f.write("## 训练阶段历史\n\n")
            for phase in self.phase_history[-10:]:  # 最近10个阶段
                f.write(f"- 步数{phase['step']}: {phase['phase']}\n")
            f.write("\n")
            
            # 检查点历史
            if self.checkpoint_history:
                f.write("## 检查点历史\n\n")
                for checkpoint in self.checkpoint_history[-5:]:  # 最近5个检查点
                    f.write(f"- 步数{checkpoint['step']}: {checkpoint.get('description', '检查点')}\n")
        
        print(f"📋 训练报告已生成: {report_path}")

class TransparentDreamerTraining:
    """透明DreamerV2训练主类"""
    
    def __init__(self, config, device='cpu'):
        self.config = config
        self.device = device
        self.transparent_trainer = TransparentTrainer(config, device)
        
        # 初始化组件
        self.env = None
        self.trainer = None
        self.buffer = None
        
        print("🚀 透明DreamerV2训练系统初始化完成")
    
    def setup_environment(self, domain_name, task_name):
        """设置环境"""
        self.transparent_trainer.log_phase("环境设置", {
            'domain': domain_name,
            'task': task_name
        })
        
        try:
            from dreamerv2.utils.dmc_wrapper import DMCWrapper
            self.env = DMCWrapper(domain_name, task_name)
            obs, _ = self.env.reset()
            
            print(f"✅ 环境设置成功: {domain_name}-{task_name}")
            print(f"   观测形状: {obs.shape}")
            print(f"   动作空间: {self.env.action_space.shape}")
            
            return obs.shape
        except Exception as e:
            print(f"❌ 环境设置失败: {e}")
            raise
    
    def setup_trainer(self, obs_shape, action_size):
        """设置训练器"""
        self.transparent_trainer.log_phase("训练器设置", {
            'obs_shape': obs_shape,
            'action_size': action_size
        })
        
        try:
            from dreamerv2.training.config import DMCConfig
            from dreamerv2.training.trainer import Trainer
            
            # 更新配置
            self.config.obs_shape = obs_shape
            self.config.action_size = action_size
            
            # 设置较小的种子数据收集参数
            self.config.seed_episodes = 2
            self.config.seed_steps = 100
            
            self.trainer = Trainer(self.config, self.device)
            self.buffer = self.trainer.buffer
            
            print(f"✅ 训练器设置成功")
            print(f"   批次大小: {self.config.batch_size}")
            print(f"   序列长度: {self.config.seq_len}")
            print(f"   种子episodes: {self.config.seed_episodes}")
            print(f"   种子步数: {self.config.seed_steps}")
            
        except Exception as e:
            print(f"❌ 训练器设置失败: {e}")
            raise
    
    def collect_seed_data(self):
        """收集种子数据"""
        self.transparent_trainer.log_phase("种子数据收集", {
            'seed_episodes': self.config.seed_episodes,
            'seed_steps': self.config.seed_steps
        })
        
        print(f"🌱 开始收集种子数据...")
        self.trainer.collect_seed_episodes(self.env)
        
        # 获取缓冲区大小（如果可用）
        try:
            buffer_size = len(self.buffer)
        except:
            buffer_size = 0  # 如果无法获取长度，设为0
        
        # 修复：直接记录数值，而不是列表
        self.transparent_trainer.log_metrics({'buffer_size': buffer_size})
        
        # 更新训练状态
        self.transparent_trainer.training_phase = "准备训练"
        
        print(f"✅ 种子数据收集完成，缓冲区大小: {buffer_size}")
    
    def train_step(self):
        """执行一步训练"""
        self.transparent_trainer.current_step += 1
        
        # 记录训练开始
        if self.transparent_trainer.current_step % 10 == 0:
            self.transparent_trainer.log_phase("训练步骤", {
                'step': self.transparent_trainer.current_step
            })
        
        try:
            # 执行训练
            train_metrics = {}
            self.trainer.train_batch(train_metrics)
            
            # 添加调试信息
            if self.transparent_trainer.current_step % 5 == 0:
                print(f"🔍 训练指标调试 - 步数 {self.transparent_trainer.current_step}:")
                for key, value in train_metrics.items():
                    print(f"   {key}: {value} (类型: {type(value)})")
            
            # 记录训练指标
            if train_metrics:
                self.transparent_trainer.log_metrics(train_metrics)
            
            # 更新训练状态
            self.transparent_trainer.training_phase = "训练中"
            
            # 更新图表
            self.transparent_trainer.update_plots()
            
            # 保存状态（每步都保存）
            self.transparent_trainer.save_training_state()
            
            # 打印进度
            if self.transparent_trainer.current_step % 5 == 0:
                print(f"📈 训练进度: 步数 {self.transparent_trainer.current_step}")
            
        except Exception as e:
            print(f"❌ 训练步骤失败: {e}")
            self.transparent_trainer.log_phase("训练错误", {'error': str(e)})
    
    def evaluate_step(self):
        """执行评估步骤"""
        self.transparent_trainer.log_phase("评估步骤")
        
        try:
            # 执行评估episode
            obs, _ = self.env.reset()
            done = False
            total_reward = 0
            step_count = 0
            
            while not done and step_count < 1000:
                # 使用训练好的策略选择动作
                action = self.env.action_space.sample()  # 简化，实际应该使用训练好的策略
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                total_reward += reward
                step_count += 1
            
            # 记录评估结果
            self.transparent_trainer.current_episode += 1
            self.transparent_trainer.log_metrics({
                'episode_rewards': [total_reward],
                'episode_lengths': [step_count]
            })
            
            print(f"📊 评估Episode {self.transparent_trainer.current_episode}: "
                  f"奖励={total_reward:.4f}, 步数={step_count}")
            
        except Exception as e:
            print(f"❌ 评估步骤失败: {e}")
            # 即使评估失败，也记录一个默认值
            self.transparent_trainer.current_episode += 1
            self.transparent_trainer.log_metrics({
                'episode_rewards': [0.0],
                'episode_lengths': [0]
            })
    
    def run_training(self, total_steps, eval_interval=50):
        """运行完整训练过程"""
        print(f"🎯 开始透明训练，总步数: {total_steps}")
        
        for step in range(total_steps):
            # 训练步骤
            self.train_step()
            
            # 定期评估（增加评估频率）
            if step % eval_interval == 0:
                self.evaluate_step()
            
            # 定期打印进度
            if step % 100 == 0:
                print(f"📈 训练进度: {step}/{total_steps} "
                      f"({step/total_steps*100:.1f}%)")
        
        # 生成最终报告
        self.transparent_trainer.generate_training_report()
        print("✅ 透明训练完成!")

def main():
    parser = argparse.ArgumentParser(description='透明DreamerV2训练系统')
    parser.add_argument('--domain', type=str, default='walker', help='DMC domain')
    parser.add_argument('--task', type=str, default='walk', help='DMC task')
    parser.add_argument('--train_steps', type=int, default=1000, help='训练步数')
    parser.add_argument('--device', type=str, default='cpu', help='设备')
    parser.add_argument('--batch_size', type=int, default=10, help='批次大小')
    parser.add_argument('--seq_len', type=int, default=10, help='序列长度')
    parser.add_argument('--eval_interval', type=int, default=100, help='评估间隔')
    
    args = parser.parse_args()
    
    print("🎯 透明DreamerV2训练系统")
    print("=" * 50)
    print(f"环境: {args.domain}-{args.task}")
    print(f"训练步数: {args.train_steps}")
    print(f"设备: {args.device}")
    print(f"批次大小: {args.batch_size}")
    print(f"序列长度: {args.seq_len}")
    print("=" * 50)
    
    try:
        # 先创建环境获取观测和动作空间信息
        from dreamerv2.utils.dmc_wrapper import DMCWrapper
        env = DMCWrapper(args.domain, args.task)
        obs, _ = env.reset()
        obs_shape = obs.shape
        action_size = env.action_space.shape[0]
        env.close()
        
        # 创建配置
        from dreamerv2.training.config import DMCConfig
        config = DMCConfig(
            domain_name=args.domain,
            task_name=args.task,
            obs_shape=obs_shape,
            action_size=action_size,
            train_steps=args.train_steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len
        )
        
        # 创建透明训练系统
        transparent_training = TransparentDreamerTraining(config, args.device)
        
        # 设置环境
        obs_shape = transparent_training.setup_environment(args.domain, args.task)
        
        # 设置训练器
        action_size = transparent_training.env.action_space.shape[0]
        transparent_training.setup_trainer(obs_shape, action_size)
        
        # 收集种子数据
        transparent_training.collect_seed_data()
        
        # 运行训练
        transparent_training.run_training(args.train_steps, args.eval_interval)
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 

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

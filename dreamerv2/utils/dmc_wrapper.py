import dm_control.suite as suite
import numpy as np
import gym
from gym import spaces

class DMCWrapper(gym.Env):
    """
    DeepMind Control Suite环境包装器
    将DMC环境适配为Gym API格式，支持DreamerV2训练
    """
    def __init__(self, domain_name, task_name, action_repeat=1):
        self.env = suite.load(domain_name, task_name)
        self.action_repeat = action_repeat
        self._action_spec = self.env.action_spec()
        self._observation_spec = self.env.observation_spec()
        
        # 设置动作空间
        self.action_space = spaces.Box(
            low=self._action_spec.minimum,
            high=self._action_spec.maximum,
            dtype=np.float32
        )
        
        # 设置观测空间（需要根据具体任务调整）
        obs_shape = self._get_obs_shape()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32
        )
    
    def _get_obs_shape(self):
        """根据DMC环境的观测规格确定形状"""
        # 先获取一个实际的观测来确定形状
        time_step = self.env.reset()
        obs = self._flatten_obs(time_step.observation)
        return obs.shape
    
    def reset(self, **kwargs):
        """重置环境"""
        time_step = self.env.reset()
        obs = self._flatten_obs(time_step.observation)
        return obs, {}
    
    def step(self, action):
        """执行动作"""
        reward = 0
        for _ in range(self.action_repeat):
            time_step = self.env.step(action)
            reward += time_step.reward or 0
            if time_step.last():
                break
        
        obs = self._flatten_obs(time_step.observation)
        done = time_step.last()
        terminated = done
        truncated = False
        info = {}
        
        return obs, reward, terminated, truncated, info
    
    def _flatten_obs(self, observation):
        """将DMC的观测字典展平为向量"""
        obs_list = []
        for obs_name, obs_value in observation.items():
            obs_list.append(obs_value.flatten())
        return np.concatenate(obs_list)
    
    def close(self):
        """关闭环境"""
        self.env.close()
    
    def render(self, mode='human'):
        """渲染环境（可选）"""
        if hasattr(self.env, 'physics'):
            return self.env.physics.render()
        return None 
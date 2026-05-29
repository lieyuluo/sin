import numpy as np
import torch


class PPORolloutBuffer:
    def __init__(self, obs_space, act_space, episode_length, num_threads, device="cpu"):
        """PPO专用的滚动缓冲区，存储完整轨迹用于计算GAE"""
        self.device = device
        self.episode_length = episode_length
        self.num_threads = num_threads

        # 观测空间维度
        if hasattr(obs_space, "shape"):
            self.obs_dim = int(np.prod(obs_space.shape))
        else:
            raise ValueError("Unsupported obs_space type")

        # 动作空间维度
        self.is_discrete = False
        if act_space.__class__.__name__ == "Discrete":
            self.is_discrete = True
            self.act_dim = 1
        else:
            self.act_dim = int(np.prod(act_space.shape))

        # 初始化缓冲区数组
        self.obs_buf = np.zeros((self.episode_length, self.num_threads, self.obs_dim), dtype=np.float32)
        self.acts_buf = np.zeros((self.episode_length, self.num_threads, self.act_dim), dtype=np.float32)
        self.rews_buf = np.zeros((self.episode_length, self.num_threads, 1), dtype=np.float32)
        self.values_buf = np.zeros((self.episode_length, self.num_threads, 1), dtype=np.float32)
        self.log_probs_buf = np.zeros((self.episode_length, self.num_threads, 1), dtype=np.float32)
        self.masks_buf = np.ones((self.episode_length, self.num_threads, 1), dtype=np.float32)
        self.returns = np.zeros((self.episode_length, self.num_threads, 1), dtype=np.float32)
        self.advantages = np.zeros((self.episode_length, self.num_threads, 1), dtype=np.float32)

        self.step = 0

    def insert(self, obs, act, rew, value, log_prob, mask):
        """插入单步数据"""
        self.obs_buf[self.step] = obs.reshape(self.num_threads, self.obs_dim)
        self.acts_buf[self.step] = act.reshape(self.num_threads, self.act_dim)
        self.rews_buf[self.step] = rew.reshape(self.num_threads, 1)
        self.values_buf[self.step] = value.reshape(self.num_threads, 1)
        self.log_probs_buf[self.step] = log_prob.reshape(self.num_threads, 1)
        self.masks_buf[self.step] = mask.reshape(self.num_threads, 1)
        self.step = (self.step + 1) % self.episode_length

    def compute_returns_and_advantages(self, next_value, gamma=0.99, gae_lambda=0.95):
        """计算回报和优势估计"""
        last_advantage = 0
        last_value = next_value
        for step in reversed(range(self.episode_length)):
            delta = self.rews_buf[step] + gamma * last_value * self.masks_buf[step] - self.values_buf[step]
            last_advantage = delta + gamma * gae_lambda * self.masks_buf[step] * last_advantage
            self.advantages[step] = last_advantage
            last_value = self.values_buf[step]

        # 计算回报
        self.returns = self.advantages + self.values_buf

    def get(self):
        """获取所有数据并展平为批次"""
        obs = torch.tensor(self.obs_buf, dtype=torch.float32, device=self.device).view(-1, self.obs_dim)
        acts = torch.tensor(self.acts_buf, dtype=torch.float32, device=self.device).view(-1, self.act_dim)
        returns = torch.tensor(self.returns, dtype=torch.float32, device=self.device).view(-1, 1)
        log_probs = torch.tensor(self.log_probs_buf, dtype=torch.float32, device=self.device).view(-1, 1)
        values = torch.tensor(self.values_buf, dtype=torch.float32, device=self.device).view(-1, 1)
        advantages = torch.tensor(self.advantages, dtype=torch.float32, device=self.device).view(-1, 1)

        # 优势归一化
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return obs, acts, returns, log_probs, values, advantages

    def reset(self):
        """重置缓冲区"""
        self.step = 0
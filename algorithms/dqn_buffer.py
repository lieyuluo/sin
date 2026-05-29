import numpy as np
import torch


class DQNReplayBuffer:
    """DQN专用经验回放缓冲区（内置容量参数）"""
    def __init__(self, obs_space, action_space, capacity=100000):  # 容量内部定义
        self.capacity = capacity  # 缓冲区最大容量
        self.obs_dim = obs_space.shape[0]
        self.action_dim = action_space.n

        # 初始化缓冲区数组
        self.obs = np.zeros((capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)  # 1表示终止
        self.ptr = 0  # 当前指针位置
        self.size = 0  # 当前存储数量

    def insert(self, obs, action, reward, next_obs, done):
        """插入单条经验"""
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """采样批次经验"""
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.obs[indices], dtype=torch.float32),
            torch.tensor(self.actions[indices], dtype=torch.int64),
            torch.tensor(self.rewards[indices], dtype=torch.float32),
            torch.tensor(self.next_obs[indices], dtype=torch.float32),
            torch.tensor(self.dones[indices], dtype=torch.float32)
        )

    def compute_returns(self, next_value, value_normalizer):
        """空实现，保持与Runner接口兼容"""
        pass
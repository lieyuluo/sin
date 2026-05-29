import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DQN(nn.Module):
    """离散动作空间的DQN网络"""

    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.q_values = nn.Linear(hidden, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.q_values(x)


class DQNPolicy(nn.Module):
    """对接Runner的DQN策略封装（内置参数管理）"""

    def __init__(self, args, obs_space, share_obs_space, act_space, device):
        super().__init__()
        self.device = device
        self.state_dim = obs_space.shape[0]
        self.action_dim = act_space.n  # 离散动作空间

        # DQN核心超参数（从内部定义，不再依赖config.py）
        self.gamma = 0.99  # 折扣因子
        self.epsilon = 1.0  # 初始探索率
        self.epsilon_min = 0.01  # 最小探索率
        self.epsilon_decay = 0.995  # 探索率衰减系数
        self.hidden_size = 256  # 网络隐藏层大小（可覆盖args参数）

        # 主网络和目标网络
        self.q_network = DQN(self.state_dim, self.action_dim, self.hidden_size).to(device)
        self.target_network = DQN(self.state_dim, self.action_dim, self.hidden_size).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

    def get_actions(self, share_obs, obs, rnn_state, rnn_state_critic, mask):
        """训练时的动作选择（带探索）"""
        s = torch.tensor(obs, dtype=torch.float32, device=self.device)
        q_vals = self.q_network(s)

        # epsilon-greedy探索
        if np.random.rand() < self.epsilon:
            action = torch.randint(0, self.action_dim, (s.shape[0],), device=self.device)
        else:
            action = torch.argmax(q_vals, dim=-1)

        # 衰减探索率
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        log_prob = torch.zeros((s.shape[0], 1), device=self.device)  # 占位
        value = torch.zeros((s.shape[0], 1), device=self.device)  # 占位
        return value, action, log_prob, rnn_state, rnn_state_critic

    def act(self, obs, rnn_state, mask, deterministic=True):
        """评估时的动作选择（确定性）"""
        s = torch.tensor(obs, dtype=torch.float32, device=self.device)
        q_vals = self.q_network(s)
        action = torch.argmax(q_vals, dim=-1)
        return action, rnn_state

    def get_values(self, obs, rnn_state_critic, mask):
        """获取Q值（用于计算回报）"""
        s = torch.tensor(obs, dtype=torch.float32, device=self.device)
        return self.q_network(s).max(dim=-1)[0].unsqueeze(-1)

    def update_target_network(self):
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())
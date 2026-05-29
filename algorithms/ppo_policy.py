import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class PPOActor(nn.Module):
    """独立的Actor模块，避免循环引用"""

    def __init__(self, state_dim, hidden_size, action_dim, device):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh()
        ).to(device)
        self.policy_head = nn.Linear(hidden_size, action_dim).to(device)

    def forward(self, x):
        x = self.shared(x)
        logits = self.policy_head(x)
        return Categorical(logits=logits)  # 返回分布对象


class PPOPolicy(nn.Module):
    """PPO策略（修复循环引用问题）"""

    def __init__(self, args, obs_space, share_obs_space, act_space, device):
        super().__init__()
        self.device = device
        self.state_dim = obs_space.shape[0]
        self.action_dim = act_space.n
        self.hidden_size = args.hidden_size

        # 实例化独立的actor模块（关键修改）
        self.actor = PPOActor(
            self.state_dim,
            self.hidden_size,
            self.action_dim,
            device
        )

        # 价值头（复用actor的共享网络权重）
        self.value_head = nn.Linear(self.hidden_size, 1).to(device)

    def get_actions(self, share_obs, obs, rnn_state, rnn_state_critic, mask):
        s = torch.tensor(obs, dtype=torch.float32, device=self.device)

        # 通过actor获取分布
        dist = self.actor(s)
        action = dist.sample()
        log_pi = dist.log_prob(action).unsqueeze(-1)

        # 价值计算（复用actor的共享网络）
        x = self.actor.shared(s)
        value = self.value_head(x)

        return value, action, log_pi, rnn_state, rnn_state_critic

    def act(self, obs, rnn_state, mask, deterministic=True):
        s = torch.tensor(obs, dtype=torch.float32, device=self.device)
        dist = self.actor(s)
        if deterministic:
            action = dist.probs.argmax(dim=-1)
        else:
            action = dist.sample()
        return action, rnn_state

    def get_values(self, obs, rnn_state_critic, mask):
        s = torch.tensor(obs, dtype=torch.float32, device=self.device)
        x = self.actor.shared(s)
        return self.value_head(x)
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DiscreteActor(nn.Module):
    """离散动作空间 Actor，输出动作概率分布"""
    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.logits = nn.Linear(hidden, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.logits(x)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        return dist


class DiscreteCritic(nn.Module):
    """离散动作空间 Critic，输入状态，输出所有动作的Q值"""
    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        # Q1
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.q1 = nn.Linear(hidden, action_dim)
        # Q2
        self.fc3 = nn.Linear(state_dim, hidden)
        self.fc4 = nn.Linear(hidden, hidden)
        self.q2 = nn.Linear(hidden, action_dim)
        self.q_scale = 1.0
    def forward(self, s):
        q1 = F.relu(self.fc1(s))
        q1 = F.relu(self.fc2(q1))
        q1 = self.q1(q1)

        q2 = F.relu(self.fc3(s))
        q2 = F.relu(self.fc4(q2))
        q2 = self.q2(q2)

        q1 = self.q_scale * q1
        q2 = self.q_scale * q2

        return q1, q2


class SACPolicy(nn.Module):
    """对接 Runner 的 Policy 封装"""
    def __init__(self, args, obs_space, share_obs_space, act_space, device):
        super().__init__()
        self.device = device
        self.state_dim = obs_space.shape[0]
        self.action_dim = act_space.n  # 离散动作空间
        self.actor = DiscreteActor(self.state_dim, self.action_dim).to(device)
        self.critic = DiscreteCritic(self.state_dim, self.action_dim).to(device)
        self.critic_target = DiscreteCritic(self.state_dim, self.action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

    def get_actions(self, share_obs, obs, rnn_state, rnn_state_critic, mask):
        s = torch.tensor(obs, dtype=torch.float32, device=self.device)
        dist = self.actor(s)
        action = dist.sample()
        log_pi = dist.log_prob(action).unsqueeze(-1)
        value = torch.zeros((s.shape[0], 1), device=self.device)  # dummy
        return value, action, log_pi, rnn_state, rnn_state_critic

    def act(self, obs, rnn_state, mask, deterministic=True):
        s = torch.tensor(obs, dtype=torch.float32, device=self.device)
        dist = self.actor(s)
        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()
        return action, rnn_state

    def get_values(self, obs, rnn_state_critic, mask):
        return torch.zeros((obs.shape[0], 1), device=self.device)

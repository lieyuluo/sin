import torch
import torch.nn.functional as F


class SACTrainer:
    def __init__(self, args, policy, device):
        self.policy = policy
        self.device = device
        self.gamma = 0.99
        self.tau = 0.005
        self.lr = 3e-4
        self.batch_size = 256

        # alpha 自动调节
        """
        self.target_entropy = -policy.action_dim
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.lr)
        self.alpha = self.log_alpha.exp()
        """
        import numpy as np


        self.target_entropy =  -0.5 * float(np.log(policy.action_dim))


        alpha_init = getattr(policy, "q_scale", 1.0)

        # ✅ 初始化 log_alpha
        self.log_alpha = torch.tensor(
            np.log(alpha_init), dtype=torch.float32, requires_grad=True, device=device
        )

        # ✅ 单独为 α 设置较小学习率，避免剧烈震荡
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.lr * 0.8)

        # ✅ 实时值
        self.alpha = self.log_alpha.exp()

        # 优化器
        self.actor_optimizer = torch.optim.Adam(self.policy.actor.parameters(), lr=self.lr)
        self.critic_optimizer = torch.optim.Adam(self.policy.critic.parameters(), lr=self.lr)

        # dummy
        self.value_normalizer = lambda x: x
        # 训练步数计数器
        self.train_step = 0

    def prep_rollout(self):
        self.policy.actor.eval()
        self.policy.critic.eval()

    def prep_training(self):
        self.policy.actor.train()
        self.policy.critic.train()

    def train(self, buffer):
        batch_s, batch_a, batch_r, batch_s_, batch_dw = buffer.sample(self.batch_size)
        batch_s = batch_s.to(self.device)
        batch_a = batch_a.long().to(self.device).squeeze(-1)
        batch_r = batch_r.to(self.device)
        batch_s_ = batch_s_.to(self.device)
        batch_dw = batch_dw.to(self.device)

        # === Critic 更新 ===
        #critic_loss = None
        if self.train_step % 2 == 0:
            with torch.no_grad():
                dist_next = self.policy.actor(batch_s_)
                a_next = dist_next.sample()
                log_pi_next = dist_next.log_prob(a_next).unsqueeze(-1)
                target_Q1, target_Q2 = self.policy.critic_target(batch_s_)
                target_Q = torch.min(target_Q1, target_Q2).gather(1, a_next.unsqueeze(-1))
                target = batch_r + self.gamma * (1 - batch_dw) * (target_Q - self.alpha * log_pi_next)

            current_Q1, current_Q2 = self.policy.critic(batch_s)
            current_Q1 = current_Q1.gather(1, batch_a.unsqueeze(-1))
            current_Q2 = current_Q2.gather(1, batch_a.unsqueeze(-1))
            critic_loss = F.mse_loss(current_Q1, target) + F.mse_loss(current_Q2, target)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

        # === Actor 更新 ===
        dist = self.policy.actor(batch_s)
        a = dist.sample()
        log_pi = dist.log_prob(a).unsqueeze(-1)
        Q1, Q2 = self.policy.critic(batch_s)
        Q = torch.min(Q1, Q2).gather(1, a.unsqueeze(-1))
        actor_loss = (self.alpha * log_pi - Q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # === alpha 更新 ===
        alpha_loss = -(self.log_alpha.exp() * (log_pi + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        self.alpha = self.log_alpha.exp()

        # === 软更新 Target Critic ===
        for param, target_param in zip(self.policy.critic.parameters(), self.policy.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha.item(),
        }

import torch
import torch.nn.functional as F


class PPOTrainer:
    def __init__(self, args, policy, device):
        self.policy = policy
        self.device = device
        self.lr = 3e-4
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_param = 0.2
        self.ppo_epoch = 10
        self.num_mini_batch = 4
        self.value_loss_coef = 0.5
        self.entropy_coef = 0.01

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr)
        self.value_normalizer = lambda x: x
        self.train_step = 0

    def prep_rollout(self):
        self.policy.eval()

    def prep_training(self):
        self.policy.train()

    def train(self, buffer):
        # 从PPO缓冲区获取数据
        obs, actions, returns, old_log_probs, values, advantages = buffer.get()
        actions = actions.long().squeeze(-1)  # 适配离散动作

        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0

        for _ in range(self.ppo_epoch):
            # 划分mini-batch
            indices = torch.randperm(obs.size(0))
            for start in range(0, obs.size(0), obs.size(0) // self.num_mini_batch):
                end = start + obs.size(0) // self.num_mini_batch
                batch_idx = indices[start:end]

                # 关键修改：通过actor访问共享网络
                x = self.policy.actor.shared(obs[batch_idx])  # 原代码为 self.policy.shared(...)
                logits = self.policy.actor.policy_head(x)  # 原代码为 self.policy.policy_head(...)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions[batch_idx]).unsqueeze(1)
                entropy = dist.entropy().mean()

                # 策略损失
                ratio = torch.exp(new_log_probs - old_log_probs[batch_idx])
                surr1 = ratio * advantages[batch_idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * advantages[batch_idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                # 价值损失（通过actor的共享网络计算）
                value_pred = self.policy.value_head(x)  # 价值头仍属于PPOPolicy
                value_loss = F.mse_loss(value_pred, returns[batch_idx])

                # 总损失
                loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

                # 优化
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy.item()

        # 计算平均损失
        avg_policy_loss = total_policy_loss / (self.ppo_epoch * self.num_mini_batch)
        avg_value_loss = total_value_loss / (self.ppo_epoch * self.num_mini_batch)
        avg_entropy_loss = total_entropy_loss / (self.ppo_epoch * self.num_mini_batch)

        return {
            "policy_loss": avg_policy_loss,
            "value_loss": avg_value_loss,
            "entropy_loss": avg_entropy_loss
        }
import torch
import torch.nn.functional as F


class DQNTrainer:
    def __init__(self, args, policy, device):
        self.policy = policy
        self.device = device

        # DQN训练超参数（内部定义）
        self.lr = 3e-4  # 学习率
        self.batch_size = 256  # 批大小
        self.target_update_interval = 100  # 目标网络更新间隔（步）
        self.gamma = self.policy.gamma  # 复用策略中的折扣因子

        # 优化器
        self.optimizer = torch.optim.Adam(self.policy.q_network.parameters(), lr=self.lr)

        # 训练步数计数器
        self.train_step = 0
        self.value_normalizer = lambda x: x  # 占位，保持接口兼容

    def prep_rollout(self):
        self.policy.q_network.eval()

    def prep_training(self):
        self.policy.q_network.train()

    def train(self, buffer):
        # 采样经验
        batch_s, batch_a, batch_r, batch_s_, batch_dw = buffer.sample(self.batch_size)
        batch_s = batch_s.to(self.device)
        batch_a = batch_a.long().to(self.device).squeeze(-1)
        batch_r = batch_r.to(self.device)
        batch_s_ = batch_s_.to(self.device)
        batch_dw = batch_dw.to(self.device)  # 1表示终止状态

        # 计算目标Q值
        with torch.no_grad():
            target_q = self.policy.target_network(batch_s_)
            max_target_q = target_q.max(dim=-1)[0].unsqueeze(-1)
            target = batch_r + self.gamma * (1 - batch_dw) * max_target_q

        # 计算当前Q值
        current_q = self.policy.q_network(batch_s)
        current_q_a = current_q.gather(1, batch_a.unsqueeze(-1))

        # 计算损失
        loss = F.mse_loss(current_q_a, target)

        # 优化更新
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 定期更新目标网络
        self.train_step += 1
        if self.train_step % self.target_update_interval == 0:
            self.policy.update_target_network()

        return {
            "q_loss": loss.item(),
            "epsilon": self.policy.epsilon
        }
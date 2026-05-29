import torch
import torch.nn as nn  # 新增导入语句
import numpy as np
from envs.UCCF import UCCF


class PPOActor(nn.Module):
    """保持与训练时一致的Actor结构（包含shared和policy_head）"""

    def __init__(self, state_dim=7, hidden_size=64, action_dim=5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh()
        )
        self.policy_head = nn.Linear(hidden_size, action_dim)

    def forward(self, x):
        x = self.shared(x)
        logits = self.policy_head(x)
        return torch.distributions.Categorical(logits=logits)


if __name__ == "__main__":
    num_episodes = 10
    max_steps = 20

    # 初始化Actor
    actor = PPOActor(state_dim=7, hidden_size=64, action_dim=5)

    # 加载完整policy并提取actor部分的参数
    full_policy = torch.load("ppo.pt", map_location="cpu")
    actor_state_dict = {
        k.replace("actor.", ""): v
        for k, v in full_policy.items()
        if k.startswith("actor.")
    }

    # 加载处理后的状态字典
    actor.load_state_dict(actor_state_dict)
    actor.eval()

    env = UCCF(render=False)

    all_E_total = []
    all_Rate = []
    all_Delay = []
    all_Reward = []

    for ep in range(num_episodes):
        obs_list = env.reset()
        obs = np.array(obs_list[0], dtype=np.float32)

        ep_E, ep_R, ep_D, ep_reward = [], [], [], []

        for step in range(max_steps):
            state_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                dist = actor(state_tensor)
                action_index = dist.probs.argmax(dim=-1).item()

            obs_next, reward, done, info = env.step([action_index])

            ep_E.append(info[0]["E_total"])
            ep_R.append(info[0]["Rate"])
            ep_D.append(info[0]["Delay"])
            ep_reward.append(reward[0][0])

            obs = np.array(obs_next[0], dtype=np.float32)

            if done[0]:
                break

        all_E_total.append(np.mean(ep_E))
        all_Rate.append(np.mean(ep_R))
        all_Delay.append(np.mean(ep_D))
        all_Reward.append(np.mean(ep_reward))

        print(f"Episode {ep + 1:02d}: "
              f"E={np.mean(ep_E):.4e}, "
              f"R={np.mean(ep_R):.4e}, "
              f"D={np.mean(ep_D):.4e}, "
              f"Reward={np.mean(ep_reward):.4e}")

    print("\n======== 平均性能结果 ========")
    print(f"平均能耗 E_total : {np.mean(all_E_total):.4e}")
    print(f"平均速率 Rate    : {np.mean(all_Rate):.4e}")
    print(f"平均时延 Delay   : {np.mean(all_Delay):.4e}")
    print(f"平均奖励 Reward  : {np.mean(all_Reward):.4e}")
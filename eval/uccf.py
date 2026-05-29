import torch
import numpy as np
from envs.UCCF import UCCF



class Actor(torch.nn.Module):
    def __init__(self, state_dim=7, action_dim=5):
        super(Actor, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, 256)
        self.fc2 = torch.nn.Linear(256, 256)
        self.logits = torch.nn.Linear(256, action_dim)
        self.relu = torch.nn.ReLU()
        self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, state):
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        x = self.softmax(self.logits(x))
        return x


if __name__ == "__main__":
    # 超参数
    num_episodes = 10      # 运行多少个 episode
    max_steps = 20         # 每个 episode 最大步数

    # 加载模型
    actor = Actor(state_dim=7, action_dim=5)
    actor.load_state_dict(torch.load("uccf.pt", map_location="cpu"))
    actor.eval()

    # 环境
    env = UCCF(render=False)

    # 统计指标
    all_E_total = []
    all_Rate = []
    all_Delay = []
    all_Reward = []

    for ep in range(num_episodes):
        obs_list = env.reset()
        obs = np.array(obs_list[0], dtype=np.float32)

        ep_E, ep_R, ep_D, ep_reward = [], [], [], []

        for step in range(max_steps):
            # 模型预测动作
            state_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action_prob = actor(state_tensor)
                action_index = torch.argmax(action_prob, dim=-1).item()

            # 环境交互
            obs_next, reward, done, info = env.step([action_index])

            ep_E.append(info[0]["E_total"])
            ep_R.append(info[0]["Rate"])
            ep_D.append(info[0]["Delay"])
            ep_reward.append(reward[0][0])

            obs = np.array(obs_next[0], dtype=np.float32)

            if done[0]:
                break

        # 记录每个 episode 的平均结果
        all_E_total.append(np.mean(ep_E))
        all_Rate.append(np.mean(ep_R))
        all_Delay.append(np.mean(ep_D))
        all_Reward.append(np.mean(ep_reward))

        print(f"Episode {ep+1:02d}: "
              f"E={np.mean(ep_E):.4e}, "
              f"R={np.mean(ep_R):.4e}, "
              f"D={np.mean(ep_D):.4e}, "
              f"Reward={np.mean(ep_reward):.4e}")

    # ====== 全局统计 ======
    print("\n======== 平均性能结果 ========")
    print(f"平均能耗 E_total : {np.mean(all_E_total):.4e}")
    print(f"平均速率 Rate    : {np.mean(all_Rate):.4e}")
    print(f"平均时延 Delay   : {np.mean(all_Delay):.4e}")
    print(f"平均奖励 Reward  : {np.mean(all_Reward):.4e}")

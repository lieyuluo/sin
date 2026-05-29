import torch
import numpy as np
from envs.UCCF import UCCF
from envs.MPO import MPO


class DQNNetwork(torch.nn.Module):
    def __init__(self, state_dim=7, action_dim=5, hidden_size=256):
        super(DQNNetwork, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, hidden_size)
        self.q_values = torch.nn.Linear(hidden_size, action_dim)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        return self.q_values(x)


if __name__ == "__main__":
    # 超参数
    num_episodes = 10      # 运行多少个 episode
    max_steps = 20         # 每个 episode 最大步数

    # 加载DQN模型（使用Q网络评估）
    q_network = DQNNetwork(state_dim=7, action_dim=5)
    q_network.load_state_dict(torch.load("dqn.pt", map_location="cpu"))  # DQN保存Q网络
    q_network.eval()

    # 环境初始化
    env = MPO(render=False)

    # 统计指标存储
    all_E_total = []
    all_Rate = []
    all_Delay = []
    all_Reward = []

    for ep in range(num_episodes):
        obs_list = env.reset()
        obs = np.array(obs_list[0], dtype=np.float32)

        ep_E, ep_R, ep_D, ep_reward = [], [], [], []

        for step in range(max_steps):
            # 模型预测动作（确定性选择，取Q值最大的动作）
            state_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                q_values = q_network(state_tensor)
                action_index = torch.argmax(q_values, dim=-1).item()

            # 环境交互
            obs_next, reward, done, info = env.step([action_index])

            # 记录指标
            ep_E.append(info[0]["E_total"])
            ep_R.append(info[0]["Rate"])
            ep_D.append(info[0]["Delay"])
            ep_reward.append(reward[0][0])

            obs = np.array(obs_next[0], dtype=np.float32)

            if done[0]:
                break

        # 记录每个episode的平均结果
        all_E_total.append(np.mean(ep_E) * 10.0)
        all_Rate.append(np.mean(ep_R))
        all_Delay.append(np.mean(ep_D))
        all_Reward.append(np.mean(ep_reward)*10.0)

        print(f"Episode {ep+1:02d}: "
              f"E={np.mean(ep_E):.4e}, "
              f"R={np.mean(ep_R):.4e}, "
              f"D={np.mean(ep_D):.4e}, "
              f"Reward={np.mean(ep_reward):.4e}")

    # 全局统计结果
    print("\n======== 平均性能结果 ========")
    print(f"平均能耗 E_total : {np.mean(all_E_total):.4e}")
    print(f"平均速率 Rate    : {np.mean(all_Rate):.4e}")
    print(f"平均时延 Delay   : {np.mean(all_Delay):.4e}")
    print(f"平均奖励 Reward  : {np.mean(all_Reward):.4e}")
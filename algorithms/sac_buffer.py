import numpy as np
import torch


class SACReplayBuffer:
    def __init__(self, obs_space, act_space, max_size=int(1e6), device="cpu"):
        """
        通用 SAC ReplayBuffer，支持 Box (连续) 和 Discrete (离散) 动作空间

        参数:
            obs_space : gym.Space
                环境的 observation_space
            act_space : gym.Space
                环境的 action_space
            max_size : int
                最大容量
            device : str
                返回张量所在设备
        """
        self.max_size = max_size
        self.device = device
        self.ptr = 0
        self.size = 0

        # 观测空间维度
        if hasattr(obs_space, "shape"):
            self.obs_dim = int(np.prod(obs_space.shape))
        else:
            raise ValueError("Unsupported obs_space type: {}".format(type(obs_space)))

        # 动作空间维度
        self.is_discrete = False
        if act_space.__class__.__name__ == "Box":   # 连续动作
            self.act_dim = int(np.prod(act_space.shape))
        elif act_space.__class__.__name__ == "Discrete":  # 离散动作
            self.is_discrete = True
            self.act_dim = 1   # 存储时只存索引
        else:
            raise ValueError("Unsupported act_space type: {}".format(type(act_space)))

        # 初始化缓冲区
        self.obs_buf = np.zeros((max_size, self.obs_dim), dtype=np.float32)
        self.next_obs_buf = np.zeros((max_size, self.obs_dim), dtype=np.float32)
        self.acts_buf = np.zeros((max_size, self.act_dim), dtype=np.float32)
        self.rews_buf = np.zeros((max_size, 1), dtype=np.float32)
        self.done_buf = np.zeros((max_size, 1), dtype=np.float32)

    def store(self, obs, act, rew, next_obs, done):
        """存储单条 transition"""
        obs = np.array(obs).reshape(-1)
        next_obs = np.array(next_obs).reshape(-1)

        self.obs_buf[self.ptr] = obs
        if self.is_discrete:
            self.acts_buf[self.ptr] = act  # act 是一个标量索引
        else:
            self.acts_buf[self.ptr] = np.array(act).reshape(-1)

        self.rews_buf[self.ptr] = rew
        self.next_obs_buf[self.ptr] = next_obs
        self.done_buf[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size=256):
        """采样一批数据，返回 torch.Tensor"""
        idxs = np.random.randint(0, self.size, size=batch_size)

        batch_obs = torch.tensor(self.obs_buf[idxs], dtype=torch.float32, device=self.device)
        batch_next_obs = torch.tensor(self.next_obs_buf[idxs], dtype=torch.float32, device=self.device)
        batch_acts = torch.tensor(self.acts_buf[idxs], dtype=torch.float32, device=self.device)
        batch_rews = torch.tensor(self.rews_buf[idxs], dtype=torch.float32, device=self.device)
        batch_done = torch.tensor(self.done_buf[idxs], dtype=torch.float32, device=self.device)

        return batch_obs, batch_acts, batch_rews, batch_next_obs, batch_done

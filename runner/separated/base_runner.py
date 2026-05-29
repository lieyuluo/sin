import time
import os
import numpy as np
from itertools import chain
import torch
from tensorboardX import SummaryWriter


def _t2n(x):
    return x.detach().cpu().numpy()


class Runner(object):
    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config["eval_envs"]
        self.device = config["device"]
        self.num_agents = config["num_agents"]

        # 环境空间参数
        if isinstance(self.envs.observation_space, (list, tuple)):
            self.num_agents = len(self.envs.observation_space)
            obs_spaces = self.envs.observation_space
            share_obs_spaces = getattr(self.envs, "share_observation_space", obs_spaces)
            act_spaces = self.envs.action_space
        else:
            self.num_agents = 1
            obs_spaces = [self.envs.observation_space]
            share_obs_spaces = [getattr(self.envs, "share_observation_space", self.envs.observation_space)]
            act_spaces = [self.envs.action_space]

        # 核心参数
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name  # 算法名称标识
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.hidden_size = self.all_args.hidden_size
        self.use_render = self.all_args.use_render
        self.recurrent_N = self.all_args.recurrent_N

        # 间隔参数
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval

        # 目录参数
        self.model_dir = self.all_args.model_dir

        # 可视化配置
        if self.use_render:
            import imageio
            self.run_dir = config["run_dir"]
            self.gif_dir = str(self.run_dir / "gifs")
            os.makedirs(self.gif_dir, exist_ok=True)
        else:
            self.run_dir = config["run_dir"]
            self.log_dir = str(self.run_dir / "logs")
            os.makedirs(self.log_dir, exist_ok=True)
            self.writter = SummaryWriter(self.log_dir)
            self.save_dir = str(self.run_dir / "models")
            os.makedirs(self.save_dir, exist_ok=True)

        # 根据算法选择策略和训练器
        if self.algorithm_name == "PPO":
            from algorithms.ppo_policy import PPOPolicy as Policy
            from algorithms.ppo_trainer import PPOTrainer as TrainAlgo
        elif self.algorithm_name == "DQN":
            from algorithms.dqn_policy import DQNPolicy as Policy
            from algorithms.dqn_trainer import DQNTrainer as TrainAlgo
        else:  # 默认SAC
            from algorithms.sac_policy import SACPolicy as Policy
            from algorithms.sac_trainer import SACTrainer as TrainAlgo

        # 初始化策略
        self.policy = []
        for agent_id in range(self.num_agents):
            share_observation_space = (
                self.envs.share_observation_space[agent_id]
                if self.use_centralized_V
                else self.envs.observation_space[agent_id]
            )
            po = Policy(
                self.all_args,
                obs_spaces[agent_id],
                share_obs_spaces[agent_id],
                act_spaces[agent_id],
                device=self.device,
            )
            self.policy.append(po)

        # 加载模型
        if self.model_dir is not None:
            self.restore()

        # 初始化训练器和缓冲区
        self.trainer = []
        self.buffer = []
        for agent_id in range(self.num_agents):
            # 训练器
            tr = TrainAlgo(self.all_args, self.policy[agent_id], device=self.device)
            self.trainer.append(tr)

            # 缓冲区（按算法类型选择）
            share_observation_space = (
                self.envs.share_observation_space[agent_id]
                if self.use_centralized_V
                else self.envs.observation_space[agent_id]
            )
            if self.algorithm_name == "PPO":
                from algorithms.ppo_buffer import PPORolloutBuffer
                bu = PPORolloutBuffer(
                    obs_spaces[agent_id],
                    act_spaces[agent_id],
                    episode_length=self.episode_length,
                    num_threads=self.n_rollout_threads,
                    device=self.device
                )
            elif self.algorithm_name == "DQN":
                from algorithms.dqn_buffer import DQNReplayBuffer
                bu = DQNReplayBuffer(
                    obs_spaces[agent_id],
                    act_spaces[agent_id]
                )
            else:  # SAC
                from algorithms.sac_buffer import SACReplayBuffer
                bu = SACReplayBuffer(
                    obs_spaces[agent_id],
                    act_spaces[agent_id],
                )
            self.buffer.append(bu)

    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError

    @torch.no_grad()
    def compute(self):
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()

            # 按算法类型计算回报
            if self.algorithm_name == "PPO":
                next_obs = self.current_obs
                next_value = self.trainer[agent_id].policy.get_values(
                    next_obs, None, None
                )
                next_value = _t2n(next_value)
                self.buffer[agent_id].compute_returns_and_advantages(
                    next_value,
                    gamma=self.all_args.gamma,
                    gae_lambda=self.all_args.gae_lambda
                )
            elif self.algorithm_name == "DQN":
                # DQN不需要显式计算回报（在训练时直接用TD目标）
                pass
            else:  # SAC
                next_value = self.trainer[agent_id].policy.get_values(
                    self.buffer[agent_id].share_obs[-1],
                    self.buffer[agent_id].rnn_states_critic[-1],
                    self.buffer[agent_id].masks[-1],
                )
                next_value = _t2n(next_value)
                self.buffer[agent_id].compute_returns(next_value, self.trainer[agent_id].value_normalizer)

    def train(self):
        train_infos = []
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_training()
            train_info = self.trainer[agent_id].train(self.buffer[agent_id])
            train_infos.append(train_info)
        return train_infos

    def save(self):
        for agent_id in range(self.num_agents):
            # 按算法类型保存模型
            if self.algorithm_name == "PPO":
                torch.save(
                    self.trainer[agent_id].policy.state_dict(),
                    f"{self.save_dir}/policy_agent{agent_id}.pt"
                )
            elif self.algorithm_name == "DQN":
                # DQN保存Q网络和目标网络
                torch.save(
                    self.trainer[agent_id].policy.q_network.state_dict(),
                    f"{self.save_dir}/q_network_agent{agent_id}.pt"
                )
                torch.save(
                    self.trainer[agent_id].policy.target_network.state_dict(),
                    f"{self.save_dir}/target_network_agent{agent_id}.pt"
                )
            else:  # SAC
                torch.save(
                    self.trainer[agent_id].policy.actor.state_dict(),
                    f"{self.save_dir}/actor_agent{agent_id}.pt"
                )
                torch.save(
                    self.trainer[agent_id].policy.critic.state_dict(),
                    f"{self.save_dir}/critic_agent{agent_id}.pt"
                )

    def restore(self):
        for agent_id in range(self.num_agents):
            # 按算法类型加载模型
            if self.algorithm_name == "PPO":
                state_dict = torch.load(f"{self.model_dir}/policy_agent{agent_id}.pt")
                self.policy[agent_id].load_state_dict(state_dict)
            elif self.algorithm_name == "DQN":
                q_state_dict = torch.load(f"{self.model_dir}/q_network_agent{agent_id}.pt")
                self.policy[agent_id].q_network.load_state_dict(q_state_dict)
                target_state_dict = torch.load(f"{self.model_dir}/target_network_agent{agent_id}.pt")
                self.policy[agent_id].target_network.load_state_dict(target_state_dict)
            else:  # SAC
                actor_state_dict = torch.load(f"{self.model_dir}/actor_agent{agent_id}.pt")
                self.policy[agent_id].actor.load_state_dict(actor_state_dict)
                critic_state_dict = torch.load(f"{self.model_dir}/critic_agent{agent_id}.pt")
                self.policy[agent_id].critic.load_state_dict(critic_state_dict)

    def log_train(self, train_infos, total_num_steps):
        for agent_id in range(self.num_agents):
            for k, v in train_infos[agent_id].items():
                agent_k = f"agent{agent_id}/{k}"
                self.writter.add_scalars(agent_k, {agent_k: v}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if isinstance(v, (list, np.ndarray)) and len(v) > 0:
                value = float(np.mean(v))
            elif not isinstance(v, (list, np.ndarray)):
                value = float(v)
            else:
                continue
            self.writter.add_scalar(k, value, total_num_steps)
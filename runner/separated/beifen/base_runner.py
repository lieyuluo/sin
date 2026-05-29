import time
import os
import numpy as np
from itertools import chain
import torch
from tensorboardX import SummaryWriter

from algorithms.sac_buffer import SACReplayBuffer


def _t2n(x):
    return x.detach().cpu().numpy()


class Runner(object):
    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config["eval_envs"]
        self.device = config["device"]
        self.num_agents = config["num_agents"]

        # parameters
        if isinstance(self.envs.observation_space, (list, tuple)):
            # 多智能体
            self.num_agents = len(self.envs.observation_space)
            obs_spaces = self.envs.observation_space
            share_obs_spaces = getattr(self.envs, "share_observation_space", obs_spaces)
            act_spaces = self.envs.action_space
        else:
            # 单智能体
            self.num_agents = 1
            obs_spaces = [self.envs.observation_space]
            share_obs_spaces = [getattr(self.envs, "share_observation_space", self.envs.observation_space)]
            act_spaces = [self.envs.action_space]
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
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

        # interval
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval

        # dir
        self.model_dir = self.all_args.model_dir

        if self.use_render:
            import imageio

            self.run_dir = config["run_dir"]
            self.gif_dir = str(self.run_dir / "gifs")
            if not os.path.exists(self.gif_dir):
                os.makedirs(self.gif_dir)
        else:
            # if self.use_wandb:
            #     self.save_dir = str(wandb.run.dir)
            # else:
            self.run_dir = config["run_dir"]
            self.log_dir = str(self.run_dir / "logs")
            if not os.path.exists(self.log_dir):
                os.makedirs(self.log_dir)
            self.writter = SummaryWriter(self.log_dir)
            self.save_dir = str(self.run_dir / "models")
            if not os.path.exists(self.save_dir):
                os.makedirs(self.save_dir)

        #from algorithms.dqn_policy import DQNPolicy as Policy
        #from algorithms.dqn_trainer import DQNTrainer as TrainAlgo
        # 根据算法选择策略和训练器
        if self.algorithm_name == "PPO":
            from algorithms.ppo_policy import PPOPolicy as Policy
            from algorithms.ppo_trainer import PPOTrainer as TrainAlgo
        elif self.algorithm_name == "UCCF":
            from algorithms.sac_policy import SACPolicy as Policy
            from algorithms.sac_trainer import SACTrainer as TrainAlgo
        elif self.algorithm_name == "DQN":
            from algorithms.dqn_policy import DQNPolicy as Policy
            from algorithms.dqn_trainer import DQNTrainer as TrainAlgo

        self.policy = []
        for agent_id in range(self.num_agents):
            share_observation_space = (
                self.envs.share_observation_space[agent_id]
                if self.use_centralized_V
                else self.envs.observation_space[agent_id]
            )
            # policy network
            po = Policy(
                self.all_args,
                obs_spaces[agent_id],
                share_obs_spaces[agent_id],
                act_spaces[agent_id],
                device=self.device,
            )
            self.policy.append(po)

        if self.model_dir is not None:
            self.restore()

        self.trainer = []
        self.buffer = []
        for agent_id in range(self.num_agents):
            tr = TrainAlgo(self.all_args, po, device=self.device)
            self.policy.append(po)
            self.trainer.append(tr)
            # buffer
            share_observation_space = (
                self.envs.share_observation_space[agent_id]
                if self.use_centralized_V
                else self.envs.observation_space[agent_id]
            )
            bu = SACReplayBuffer(
                obs_spaces[agent_id],
                act_spaces[agent_id],
            )
            self.buffer.append(bu)
            self.trainer.append(tr)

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
            policy_actor = self.trainer[agent_id].policy.actor
            torch.save(
                policy_actor.state_dict(),
                str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt",
            )
            policy_critic = self.trainer[agent_id].policy.critic
            torch.save(
                policy_critic.state_dict(),
                str(self.save_dir) + "/critic_agent" + str(agent_id) + ".pt",
            )

    def restore(self):
        for agent_id in range(self.num_agents):
            policy_actor_state_dict = torch.load(str(self.model_dir) + "/actor_agent" + str(agent_id) + ".pt")
            self.policy[agent_id].actor.load_state_dict(policy_actor_state_dict)
            policy_critic_state_dict = torch.load(
                str(self.model_dir) + "/critic_agent" + str(agent_id) + ".pt"
            )
            self.policy[agent_id].critic.load_state_dict(policy_critic_state_dict)

    def log_train(self, train_infos, total_num_steps):
        for agent_id in range(self.num_agents):
            for k, v in train_infos[agent_id].items():
                agent_k = "agent%i/" % agent_id + k
                # if self.use_wandb:
                #     pass
                # wandb.log({agent_k: v}, step=total_num_steps)
                # else:
                self.writter.add_scalars(agent_k, {agent_k: v}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        """
        将环境相关的指标写入 TensorBoard，例如 reward、E_total 等
        """
        for k, v in env_infos.items():
            # 如果是 list 或 array，就取均值
            if isinstance(v, (list, np.ndarray)):
                if len(v) > 0:
                    value = float(np.mean(v))
                else:
                    continue
            else:
                # 如果已经是 float 或 numpy.float64
                value = float(v)

            # 写入 TensorBoard
            self.writter.add_scalar(k, value, total_num_steps)
            """
            # 如果想区分不同 agent 的 E_total，可以扩展：
            if k == "E_total" and isinstance(v, (list, np.ndarray)):
                for agent_id, e_val in enumerate(v):
                    self.writter.add_scalar(f"E_total/agent_{agent_id}", float(e_val), total_num_steps)
            """

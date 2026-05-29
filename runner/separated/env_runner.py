import time
import os
import numpy as np
import torch
from scipy.io import savemat
from runner.separated.base_runner import Runner


def _t2n(x):
    if isinstance(x, np.ndarray):
        return x
    elif isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    else:
        raise TypeError(f"Unsupported type for _t2n: {type(x)}")


class EnvRunner(Runner):
    def __init__(self, config):
        super(EnvRunner, self).__init__(config)
        self.current_obs = None  # 当前观测

    def run(self):
        num = 0
        self.warmup()
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        reward_list = np.zeros([episodes, 1])
        e_total_list = np.zeros([episodes, 1])

        for episode in range(episodes):
            episode_rewards = []
            episode_e_totals = []
            episode_rate = []
            episode_delay = []

            for step in range(self.episode_length):
                state, action, reward, next_state, done, info = self.collect(step)
                self.insert((state, action, reward, next_state, done))

                # 记录episode信息
                episode_rewards.append(reward)
                #val = info[0][0]['E_total']
                #episode_e_totals.append(val)
                agent_info = info[0][0]
                E_total_val = agent_info.get("E_total", 0.0)
                uplink_rate_val = agent_info.get("Rate", 0.0)
                T_upload_val = agent_info.get("Delay", 0.0)
                episode_e_totals.append(E_total_val)
                episode_rate.append(uplink_rate_val)
                episode_delay.append(T_upload_val)

            # 训练步骤
            train_infos = self.train()

            # 总步数计算
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            # 保存模型
            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

            # 日志记录
            if episode % self.log_interval == 0:
                reward_list[episode, 0] = np.mean(episode_rewards)
                avg_reward = np.mean(episode_rewards)
                e_total_list[episode, 0] = np.mean(episode_e_totals)
                avg_e_total = np.mean(episode_e_totals)
                if num == 100:
                    num=0
                    print(f"Episode {episode}/{episodes} | Avg Reward {avg_reward}")
                num+=1
                end = time.time()

                # 写入TensorBoard
                self.log_env({"average_episode_Rewards": avg_reward}, total_num_steps)
                self.log_env({"average_episode_E_total": avg_e_total}, total_num_steps)
                self.log_env({"average_episode_Uplink_rate": uplink_rate_val}, total_num_steps)
                self.log_env({"average_episode_T_Delay": T_upload_val}, total_num_steps)

                self.log_train(train_infos, total_num_steps)

            # 评估
            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

        # 保存结果到mat文件
        savemat("reward_and_e_total.mat", {
            "reward": reward_list,
            "e_total": e_total_list,
            "Rate": np.mean(episode_rate),
            "Delay": np.mean(episode_delay)
        })

    def warmup(self):
        obs = self.envs.reset()
        self.current_obs = obs

    @torch.no_grad()
    def collect(self, step):
        state = self.current_obs
        state_tensor = torch.tensor(state, dtype=torch.float, device=self.device).unsqueeze(0)

        # 按算法类型生成动作
        if self.algorithm_name == "PPO":
            self.policy[0].eval()
            value, action, log_pi, _, _ = self.policy[0].get_actions(
                state, state, None, None, None
            )
            value = _t2n(value)
            log_pi = _t2n(log_pi)
            action = _t2n(action)
        elif self.algorithm_name == "DQN":
            # DQN使用epsilon-greedy策略
            self.policy[0].eval()
            _, action, log_pi, _, _ = self.policy[0].get_actions(
                state, state, None, None, None
            )
            action = _t2n(action)
            # 确保动作格式为 (n_rollout_threads, 1)，适配环境的批量处理
            if action.ndim == 1:
                action = action.reshape(-1, 1)  # 核心修复：增加维度，避免标量索引错误
            log_pi = _t2n(log_pi) if log_pi is not None else None
        else:  # SAC
            dist = self.policy[0].actor(state_tensor)
            action = dist.sample()
            log_pi = dist.log_prob(action)
            action = action.detach().cpu().numpy()

        # 环境交互（此时action格式已统一为批量列表）
        next_state, reward, done, info = self.envs.step(action)

        # 按算法类型插入缓冲区
        if self.algorithm_name == "PPO":
            mask = 1.0 - np.array(done).reshape(-1, 1)
            self.buffer[0].insert(
                np.array(state),
                np.array(action),
                np.array(reward),
                value,
                log_pi,
                mask
            )
        elif self.algorithm_name == "DQN":
            # DQN插入(s, a, r, s', done)
            self.buffer[0].insert(
                np.array(state).squeeze(),
                np.array(action).squeeze(),
                np.array(reward).squeeze(),
                np.array(next_state).squeeze(),
                np.array(done).squeeze()
            )
        else:  # SAC
            self.buffer[0].store(state, action, reward, next_state, done)

        self.current_obs = next_state
        return state, action, reward, next_state, done, info

    def insert(self, data):
        state, action, reward, next_state, done = data
        # DQN和PPO已在collect中处理插入，仅SAC需要额外处理
        if self.algorithm_name not in ["PPO", "DQN"]:
            self.buffer[0].store(state, action, reward, next_state, done)
        self.current_obs = next_state

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_rewards = []
        eval_e_totals = []
        eval_rate = []
        eval_delay = []

        for _ in range(self.all_args.eval_episodes):
            obs = self.eval_envs.reset()
            episode_reward = 0
            episode_e_total = 0
            episode_rate = 0
            episode_delay = 0
            done = False

            while not done:
                # 按算法类型生成评估动作（确定性）
                if self.algorithm_name == "PPO":
                    _, action, _, _, _ = self.policy[0].get_actions(
                        obs, obs, None, None, None, deterministic=True
                    )
                    action = _t2n(action)
                elif self.algorithm_name == "DQN":
                    action, _ = self.policy[0].act(obs, None, None, deterministic=True)
                    action = _t2n(action)
                else:  # SAC
                    action, _ = self.policy[0].actor(
                        torch.tensor(obs, dtype=torch.float, device=self.device).unsqueeze(0),
                        deterministic=True, with_logprob=False)
                    action = action.detach().cpu().numpy()

                obs, reward, done, info = self.eval_envs.step(action)
                episode_reward += reward[0] if isinstance(reward, list) else reward

                # 收集信息
                for agent_info in info:
                    episode_e_total += agent_info.get("E_total", 0.0)
                    episode_rate += agent_info.get("Rate", 0.0)
                    episode_delay += agent_info.get("Delay", 0.0)

            # 记录评估结果
            eval_rewards.append(episode_reward)
            eval_e_totals.append(episode_e_total)
            eval_rate.append(episode_rate)
            eval_delay.append(episode_delay)

        # 计算平均值
        avg_rew = np.mean(eval_rewards)
        avg_e_total = np.mean(eval_e_totals)
        avg_rate = np.mean(eval_rate)
        avg_delay = np.mean(eval_delay)

        # 打印和日志
        print(f"[Eval] Avg Reward = {avg_rew:.4f}")
        self.log_env({"eval_average_episode_rewards": avg_rew}, total_num_steps)
        self.log_env({"eval_average_episode_E_total": avg_e_total}, total_num_steps)
        self.log_env({"eval_average_episode_Uplink_rate": avg_rate}, total_num_steps)
        self.log_env({"eval_average_episode_T_Delay": avg_delay}, total_num_steps)

    @torch.no_grad()
    def render(self):
        import imageio
        all_frames = []

        for episode in range(self.all_args.render_episodes):
            obs = self.envs.reset()
            episode_reward = 0
            done = False

            if self.all_args.save_gifs:
                frame = self.envs.render(mode="rgb_array")
                all_frames.append(frame)

            while not done:
                # 按算法类型生成渲染动作
                if self.algorithm_name == "PPO":
                    _, action, _, _, _ = self.policy[0].get_actions(
                        obs, obs, None, None, None, deterministic=True
                    )
                    action = _t2n(action)[0]
                elif self.algorithm_name == "DQN":
                    action, _ = self.policy[0].act(obs, None, None, deterministic=True)
                    action = _t2n(action)[0]
                else:  # SAC
                    action, _ = self.policy[0].actor(
                        torch.tensor(obs, dtype=torch.float, device=self.device).unsqueeze(0),
                        deterministic=True, with_logprob=False)
                    action = action.detach().cpu().numpy()[0]

                obs, reward, done, _ = self.envs.step(action)
                episode_reward += reward[0] if isinstance(reward, list) else reward

                if self.all_args.save_gifs:
                    frame = self.envs.render(mode="rgb_array")
                    all_frames.append(frame)

            print(f"[Render] Episode Reward = {episode_reward:.4f}")

        if self.all_args.save_gifs:
            gif_path = f"{self.gif_dir}/render.gif"
            imageio.mimsave(gif_path, all_frames, duration=self.all_args.ifi)
            print(f"GIF saved to {gif_path}")
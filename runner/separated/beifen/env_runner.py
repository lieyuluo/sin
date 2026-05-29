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
        self.current_obs = None  # 存储当前观测

    def run(self):
        num=0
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


            # === 训练 ===
            train_infos = self.train()

            # === 日志与保存 ===
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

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

                self.log_env({"average_episode_Rewards": avg_reward}, total_num_steps)
                self.log_env({"average_episode_E_total": avg_e_total}, total_num_steps)
                self.log_env({"average_episode_Uplink_rate": uplink_rate_val}, total_num_steps)
                self.log_env({"average_episode_T_Delay": T_upload_val}, total_num_steps)

                self.log_train(train_infos, total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

        savemat("reward_and_e_total.mat", {
            "reward": reward_list,
            "e_total": e_total_list,
            "Rate": uplink_rate_val,
            "Delay": T_upload_val
        })

    def warmup(self):
        obs = self.envs.reset()
        self.current_obs = obs

    @torch.no_grad()
    def collect(self, step):
        state = self.current_obs
        state_tensor = torch.tensor(state, dtype=torch.float, device=self.device).unsqueeze(0)
        with torch.no_grad():
            dist = self.policy[0].actor(state_tensor)
            action = dist.sample()
            log_pi = dist.log_prob(action)
        action = action.detach().cpu().numpy()
        next_state, reward, done, info = self.envs.step(action)
        self.buffer[0].store(state, action, reward, next_state, done)
        self.current_obs = next_state

        return state, action, reward, next_state, done,info

    def insert(self, data):
        state, action, reward, next_state, done = data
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
                state_tensor = torch.tensor(obs, dtype=torch.float, device=self.device).unsqueeze(0)
                action, _ = self.policy[0].actor(state_tensor, deterministic=True, with_logprob=False)
                action = action.detach().cpu().numpy()

                obs, reward, done, info = self.eval_envs.step(action)
                episode_reward += reward
                for agent_info in info:
                    episode_e_total += agent_info["E_total"]
                    eval_rate += agent_info["Rate"]
                    eval_delay += agent_info["Delay"]
            eval_rewards.append(episode_reward)
            eval_rate.append(episode_rate)
            eval_delay.append(episode_delay)
            eval_e_totals.append(episode_e_total)
        avg_rew = np.mean(eval_rewards)
        avg_e_total = np.mean(eval_e_totals)
        avg_rate = np.mean(eval_rate)
        avg_delay = np.mean(eval_delay)
        print(f"[Eval] Avg Reward = {avg_rew}")
        self.log_env({"average_episode_e_total": avg_e_total}, total_num_steps)
        self.log_env({"eval_average_episode_rewards": avg_rew}, total_num_steps)
        self.log_env({"average_episode_Uplink_rate": avg_rate}, total_num_steps)
        self.log_env({"average_episode_T_Delay": avg_delay}, total_num_steps)
        self.log_train([{"eval_average_episode_rewards": avg_rew}], total_num_steps)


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
                state_tensor = torch.tensor(obs, dtype=torch.float, device=self.device).unsqueeze(0)
                action, _ = self.policy[0].actor(state_tensor, deterministic=True, with_logprob=False)
                action = action.detach().cpu().numpy()[0]

                obs, reward, done, _ = self.envs.step(action)
                episode_reward += reward

                if self.all_args.save_gifs:
                    frame = self.envs.render(mode="rgb_array")
                    all_frames.append(frame)

            print(f"[Render] Episode Reward = {episode_reward}")

        if self.all_args.save_gifs:
            gif_path = str(self.gif_dir) + "/render.gif"
            imageio.mimsave(gif_path, all_frames, duration=self.all_args.ifi)
            print(f"GIF saved to {gif_path}")

import gym
from gym import spaces
from gym.utils import seeding
import numpy as np
import math
# from stable_baselines3.common.env_checker import check_env
import cvxpy as cp
from imageio.v2 import sizes
from networkx.algorithms.bipartite.basic import density


class UCCF(object):
    def __init__(self, render: bool = False,seed: int = 376):
        self._render = render
        self.global_seed = seed
        np.random.seed(seed)
        self.init()


    def normalize_obs(self, obs):
        """对单个观测向量进行归一化到[0,1]"""
        obs = np.array(obs, dtype=np.float32)
        norm_obs = (obs - self.obs_low) / (self.obs_high - self.obs_low + 1e-8)
        # 裁剪到 [0,1]
        norm_obs = np.clip(norm_obs, 0.0, 1.0)
        return norm_obs

    def init(self):
        # Initialization
        #self.is_mobile = False  #用户位置是否发生变化
        gym.logger.set_level(40)
        self.X = 1  # number of users
        self.Y = 30  # number of APs
        self.varsig = 16  # number of antennas of each AP
        self.Z = 1  # number of CPUs
        self.P_max = 0.2  # maximum transmit power of user / pilot power
        self.p_level=[0,0.05,0.1,0.15,0.2]
        self.X_sim = 1  # number of users for simulation
        self.Y_sim = 5  # number of APs for simulation

        # locations of users and APs
        self.locations_users = np.random.random_sample([self.X, 2]) * 900  # 2-D location of users
        self.locations_aps = np.random.random_sample([self.Y, 2]) * 900  # 2-D location of APs
        # location of 3 CPUs
        self.locations_cpu = np.zeros([1, 2])
        self.locations_cpu[0, 0] = 600
        self.locations_cpu[0, 1] = 300

        # calculate distance between APs and users MxN matrix
        self.distance_matrix = np.zeros([self.X, self.Y])
        self.distance_matrix_front = np.zeros([self.Y, self.Z])
        for i in range(self.X):
            for j in range(self.Y):
                self.distance_matrix[i, j] = math.sqrt((self.locations_users[i, 0] - self.locations_aps[j, 0]) ** 2
                                                       + (self.locations_users[i, 1] - self.locations_aps[j, 1]) ** 2)

        for i in range(self.Y):
            for j in range(self.Z):
                self.distance_matrix_front[i, j] = math.sqrt((self.locations_aps[i, 0] - self.locations_cpu[j, 0]) ** 2
                                                                + (self.locations_aps[i, 1] - self.locations_cpu[
                    j, 1]) ** 2)

        # edge computing parameter
        # user parameter
        self.R_user = np.random.uniform(3e9, 6e9, [1, self.X])  # computing resource of users  in Hz
        self.Task_size = np.random.uniform(5e5, 1e6, [1, self.X])  # task size in bit
        self.Task_density = np.random.uniform(500, 1000, [1, self.X])  # task density cpu cycles per bit
        self.cluster_size = 2 # AP cluster size

        # edge server parameter
        self.R_edge = np.random.uniform(10e9, 20e9, [self.Z, 1])  # computing resource of edge server in CPU

        # access channel  X to Y

        self.access_chan = np.zeros([self.X, self.Y, self.varsig], dtype=complex)  # complex channel
        self.bandwidth_a = 4e5  # bandwidth of access channel
        self.kappa_1 = np.random.rand(1, self.Y)  # parameter in Eq. (5)
        self.kappa_2 = np.random.rand(1, self.X)  # parameter in Eq. (5)
        self.f_carrier = 1.9e9  # carrier frequency in Hz
        self.h_ap = 15  # antenna height of AP
        self.h_user = 120  # antenna height of user
        self.L = 140.7
        self.d_0 = 10  # path-loss distance threshold
        self.d_1 = 50  # path-loss distance threshold
        self.PL = np.zeros([self.X, self.Y])  # path-loss in dB
        self.beta = np.zeros([self.X, self.Y])  # large scale fading
        self.gamma = np.zeros([self.X, self.Y])
        self.sigma_s = 8  # standard deviation of shadow fading (dB)
        self.delta = 0.5  # parameter in Eq. (5)
        self.mu = np.zeros([self.X, self.Y])  # shadow fading parameter
        self.h = np.zeros([self.X, self.Y, self.varsig], dtype=complex)  # small scale fading
        self.noise_access = 3.9810717055349565e-21 * self.bandwidth_a  # noise of access channel -> -174 dbm/Hz

        for i in range(self.X):
            for j in range(self.Y):
                # three slope path-loss model
                if self.distance_matrix[i, j] > self.d_1:
                    self.PL[i, j] = -self.L - 35 * np.log10(self.distance_matrix[i, j] / 1000)
                elif self.d_0 <= self.distance_matrix[i, j] <= self.d_1:
                    self.PL[i, j] = -self.L - 10 * np.log10(
                        (self.d_1 / 1000) ** 1.5 * (self.distance_matrix[i, j] / 1000) ** 2)
                else:
                    self.PL[i, j] = -self.L - 10 * np.log10((self.d_1 / 1000) ** 1.5 * (self.d_0 / 1000) ** 2)

                # Eq. (5) shadow fading computation
                self.mu[i, j] = math.sqrt(self.delta) * self.kappa_1[0, j] + math.sqrt(1 - self.delta) * self.kappa_2[
                    0, i]  # MxN matrix as Eq. (5)

                # Eq. (2) channel computation
                self.beta[i, j] = pow(10, self.PL[i, j] / 10) * pow(10, (self.sigma_s * self.mu[i, j]) / 10)
                for k in range(self.varsig):
                    self.h[i, j, k] = np.random.normal(loc=0, scale=0.5) + 1j * np.random.normal(loc=0, scale=0.5)
                    self.access_chan[i, j, k] = np.sqrt(self.beta[i, j]) * self.h[i, j, k]

        # fronthaul channel
        # front_chan = np.zeros([N, K])
        self.bandwidth_f = 2e9  # bandwidth of fronthaul channel
        self.epsilon = 6e-4  # blockage density
        self.p_ap = 1  # transmit power of APs (30 dBm = 1 W)
        self.alpha_los = 2.5  # path-loss exponent for LOS links
        self.alpha_nlos = 4  # path-loss exponent for NLOS links
        self.psi_los = 3  # Nakagami fading parameter for LOS links
        self.psi_nlos = 2  # Nakagami fading parameter for NLOS links
        self.noise_front = 1.380649 * 10e-23 * 290 * 9 * self.bandwidth_f  # fronthaul channel noise variance
        self.G = np.zeros([self.Y, self.Z])  # random antenna gain
        self.fai = math.pi / 6  # Main lobe beamwidth
        self.Gm = 63.1  # Directivity gain of main lobes
        self.Gs = 0.631  # Directivity gain of side lobes
        self.Gain = np.array(
            [self.Gs * self.Gs, self.Gm * self.Gm, self.Gm * self.Gs])  # random antenna gain in Eq. (7)
        self.Gain_pro = np.array(
            [(self.fai / (2 * math.pi)) ** 2, 2 * self.fai * (2 * math.pi - self.fai) / (2 * math.pi) ** 2,
             ((2 * math.pi - self.fai) / (2 * math.pi)) ** 2])

        self.P_los = np.zeros([self.Y, self.Z])  # probability of LOS links
        self.link_type = np.zeros([self.Y, self.Z])  # type of fronthaul links
        for i in range(self.Y):
            for j in range(self.Z):
                self.P_los[i, j] = np.exp(-self.epsilon * self.distance_matrix_front[i, j] / 1000)
                self.link_type[i, j] = np.random.choice([0, 1], p=[self.P_los[i, j],
                                                                   1 - self.P_los[i, j]])  # 0 for LOS, 1 for NLOS
                # if link_type[i, j] == 0:  # LOS link
                #     front_chan[i, j] = np.random.gamma(2, 1 / psi_los)  # Nakagami channel gain
                # else:  # NLOS link
                #     front_chan[i, j] = np.random.gamma(2, 1 / psi_nlos)  # Nakagami channel gain
                self.G[i, j] = np.random.choice(self.Gain, p=self.Gain_pro.ravel())

        # parameter init
        self.n_agents = self.X_sim
        self.agent_num = self.n_agents
        self.obs_dim = 7  # set the observation dimension of agents。
        self.action_dim = 5

        # action space: [omega_1,omega_2,...,omega_K,p]  K+1 continuous vector for each agent
        # a in {0,1,2,3,4}, p in {0, 1, 2, 3, 4} (totally 5 levels (p+1)/5*100 mW)
        self.omega_last = np.zeros([self.X_sim])
        self.p_last = np.zeros([self.X_sim])
        self.energy_last = np.zeros([self.X_sim, 1])
        self.action_space = spaces.Tuple(tuple([spaces.Discrete(5)] * self.n_agents))
        # state space: 观测维度：[omega_last, p_last, energy_last, task_size, task_density, R_user, uplink_rate_access]
        self.obs_low = np.array([
            0,            # omega_last
            0,            # p_last
            0,            # energy_last
            5e5,          # task_size
            500,          # task_density
            3e9,          # R_user
            0             # uplink_rate_access
        ])
        # 各维上界
        self.obs_high = np.array([
            1,            # omega_last
            self.P_max,   # p_last
            0.2,          # energy_last
            1e6,          # task_size
            1000,         # task_density
            6e9,          # R_user
            2e6           # uplink_rate_access（可根据B×log2(1+SNR)调整）
        ])
        self.observation_space = spaces.Tuple(tuple(
            [spaces.Box(low=self.obs_low, high=self.obs_high, shape=(self.obs_dim,),
                        dtype=np.float32)] * self.n_agents))
        self.uplink_rate_access_b = np.zeros([self.X_sim, 1])
        self.step_num = 0
        self.cluster_matrix = self.cluster()

    def action_mapping(self, action_agent):
        #print("action:",action_agent)
        omega_agent = 0
        p_agent = 0
        # Transform the action space form MultiDiscrete to Discrete (1+3*3=10 cases)
        if action_agent == 0:  # local processing
            omega_agent = 0
            p_agent = 0
        elif action_agent == 1:
            omega_agent = 1
            p_agent = 1
        elif action_agent == 2:
            omega_agent = 1
            p_agent = 2
        elif action_agent == 3:
            omega_agent = 1
            p_agent = 3
        elif action_agent == 4:
            omega_agent = 1
            p_agent = 4

        return omega_agent, p_agent

    def cluster(self, p=None):
        """
        基于 SNR 的 AP cluster 选择
        每个用户选择 cluster_size 个 AP
        返回 cluster_matrix: 用户-AP 关联矩阵
        """
        cluster_matrix = np.zeros([self.X_sim, self.Y_sim])  # 用户-AP 关联矩阵

        # 常量
        a, b = 9.61, 0.16
        eta_LoS, eta_NLoS = 2, 30
        c = 3e8
        N0 = 10 ** (-174 / 10) / 1000
        B = self.bandwidth_a
        f_c = self.f_carrier

        # 如果没给发射功率，就假设所有用户功率相同
        if p is None:
            p = np.ones(self.X_sim) * 0.1  # 默认 0.1 W

        for i in range(self.X_sim):  # 遍历用户
            snr_list = np.zeros(self.Y_sim)

            for j in range(self.Y_sim):  # 遍历 AP
                d_h = self.distance_matrix[i, j]
                d_3d = np.sqrt(d_h ** 2 + (self.h_user - self.h_ap) ** 2)

                # 仰角
                theta = np.degrees(np.arctan2(abs(self.h_user - self.h_ap), d_h))

                # LoS 概率
                p_LoS = 1.0 / (1.0 + a * np.exp(-b * (theta - a)))
                p_NLoS = 1 - p_LoS

                # 自由空间路径损耗
                FSPL = 20 * np.log10(4 * np.pi * d_3d * f_c / c)

                # 平均路径损耗
                PL = p_LoS * (FSPL + eta_LoS) + p_NLoS * (FSPL + eta_NLoS)

                # 通道增益
                g = 10 ** (-PL / 10)

                # SNR
                snr_list[j] = p[i] * g / (N0 * B)

            # 选出 SNR 最大的 cluster_size 个 AP
            topk_index = snr_list.argsort()[::-1][:self.cluster_size]
            cluster_matrix[i, topk_index] = 1

        return cluster_matrix

    def uplink_rate_cal(self, p, omega):
        """
        计算用户上行速率（多 AP SNR 累加）
        """
        uplink_rate_access = np.zeros([self.X_sim, 1])

        # 常量
        a, b = 9.61, 0.16
        eta_LoS, eta_NLoS = 2, 30
        c = 3e8
        N0 = 10 ** (-174 / 10) / 1000
        B = self.bandwidth_a
        f_c = self.f_carrier

        for i in range(self.X_sim):
            if omega[i] == 0:
                uplink_rate_access[i, 0] = 0
            else:
                ap_indices = np.where(self.cluster_matrix[i, :] == 1)[0]

                snr_total = 0.0
                for ap_index in ap_indices:
                    d_h = self.distance_matrix[i, ap_index]
                    d_3d = np.sqrt(d_h ** 2 + (self.h_user - self.h_ap) ** 2)

                    theta = np.degrees(np.arctan2(abs(self.h_user - self.h_ap), d_h))
                    p_LoS = 1.0 / (1.0 + a * np.exp(-b * (theta - a)))
                    p_NLoS = 1 - p_LoS

                    FSPL = 20 * np.log10(4 * np.pi * d_3d * f_c / c)
                    PL = p_LoS * (FSPL + eta_LoS) + p_NLoS * (FSPL + eta_NLoS)

                    g = 10 ** (-PL / 10)
                    snr_total += p[i] * g / (N0 * B)

                uplink_rate_access[i, 0] = B * np.log2(1 + snr_total)

        return uplink_rate_access

    def front_rate_cal(self, omega):
        chi = np.zeros([self.Y_sim, self.Z])  # whether an AP transmit symbol to a CPU or not
        SINR_front = np.zeros([self.Y_sim, self.Z])  # SINR in Eq. (7)
        front_rate = np.zeros([self.Y_sim, self.Z])  # Eq. (12)
        front_rate_user = np.zeros([self.X_sim, self.Y_sim])
        I_sum = 0  # total sum of fronthaul interference
        for i in range(self.X_sim):
            if omega[i] == 0:
                continue
            CPU_id = int(omega[i] - 1)
            for j in range(self.Y_sim):
                if self.cluster_matrix[i, j] == 1:  # This AP is belonged to the cluster of user i
                    chi[j, CPU_id] = 1

        for i in range(self.Y_sim):
            for j in range(self.Z):
                if chi[i, j] == 1:
                    if self.link_type[j, j] == 0:  # LOS link
                        I_sum = I_sum + self.p_ap * pow(self.distance_matrix_front[i, j] / 1000, -self.alpha_los)
                    else:
                        I_sum = I_sum + self.p_ap * pow(self.distance_matrix_front[i, j] / 1000, -self.alpha_nlos)
                else:
                    pass

        for i in range(self.Y_sim):
            for j in range(self.Z):
                if chi[i, j] == 1:
                    if self.link_type[i, j] == 0:  # LOS link
                        SINR_front_mole = self.p_ap * self.G[i, j] * pow(self.distance_matrix_front[i, j] / 1000,
                                                                         -self.alpha_los)
                    else:
                        SINR_front_mole = self.p_ap * self.G[i, j] * pow(self.distance_matrix_front[i, j] / 1000,
                                                                         self.alpha_nlos)
                    SINR_front[i, j] = SINR_front_mole / (I_sum - SINR_front_mole / self.G[i, j] + self.noise_front)
                    front_rate[i, j] = self.bandwidth_f * np.log2(1 + SINR_front[i, j])

        for i in range(self.X_sim):
            if omega[i] == 0:
                pass
            else:
                CPU_id = int(omega[i] - 1)
                for j in range(self.Y_sim):
                    if self.cluster_matrix[i, j] == 1:
                        front_rate_user[i, j] = front_rate[j, CPU_id]

        return front_rate_user

    def seed(self, seed=None):
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def render(self, mode='human'):
        pass

    def reset(self):
        np.random.seed(self.global_seed + np.random.randint(0, 10000))
        self.init()
        sub_agent_obs = []
        for i in range(self.agent_num):
            sub_obs = np.array([
                0, 0, 0,
                float(self.Task_size[0, i]),
                float(self.Task_density[0, i]),
                float(self.R_user[0, i]),
                0  # uplink_rate_access 初始化为 0
            ], dtype=np.float32)
            sub_obs = self.normalize_obs(sub_obs)
            sub_agent_obs.append(sub_obs)

        return sub_agent_obs

    def step(self, action):
        self.step_num += 1
        """
        if self.is_mobile:  # 静止
            max_speed = 15 * self.tau_c  # maximum speed of users (m / tau_c second)
            min_speed = 5 * self.tau_c  # maximum speed of users (m / tau_c second)
            destination_users = np.random.random_sample([self.X, 2]) * 900
            user_speed = np.random.uniform(min_speed, max_speed, [self.X, 1])
            for i in range(self.X):
                slope = np.sqrt(np.abs(self.locations_users[i, 0] - destination_users[i, 0]) ** 2 + np.abs(
                    self.locations_users[i, 1] - destination_users[i, 1]) ** 2)
                self.locations_users[i, 0] = self.locations_users[i, 0] + user_speed[i, 0] * np.abs(
                    destination_users[i, 0] - self.locations_users[i, 0]) / slope
                self.locations_users[i, 1] = self.locations_users[i, 1] + user_speed[i, 0] * np.abs(
                    destination_users[i, 1] - self.locations_users[i, 1]) / slope

            for i in range(self.X):
                for j in range(self.Y):
                    self.distance_matrix[i, j] = math.sqrt((self.locations_users[i, 0] - self.locations_aps[j, 0]) ** 2
                                                           + (self.locations_users[i, 1] - self.locations_aps[
                        j, 1]) ** 2)
            # distance
            for i in range(self.X):
                for j in range(self.Y):
                    # three slope path-loss model
                    if self.distance_matrix[i, j] > self.d_1:
                        self.PL[i, j] = -self.L - 35 * np.log10(self.distance_matrix[i, j] / 1000)
                    elif self.d_0 <= self.distance_matrix[i, j] <= self.d_1:
                        self.PL[i, j] = -self.L - 10 * np.log10(
                            (self.d_1 / 1000) ** 1.5 * (self.distance_matrix[i, j] / 1000) ** 2)
                    else:
                        self.PL[i, j] = -self.L - 10 * np.log10((self.d_1 / 1000) ** 1.5 * (self.d_0 / 1000) ** 2)
        """
        # obtain and clip the action
        omega_current = np.zeros([self.X_sim])
        p_current = np.zeros([self.X_sim])
        p_l = np.zeros([self.X_sim])
        #p_level = self.P_max / 5
        # print("Step Index:", self.step_num)
        for i in range(self.X_sim):
            omega_current[i], p_l[i] = self.action_mapping(action[i])
            p_current[i] = self.p_level[int(p_l[i])]
            # print("Chosen CPU ID:", omega_current)
            # print("Power:", p_current)
        uplink_rate_access = self.uplink_rate_cal(p_current, omega_current)
        front_rate_user = self.front_rate_cal(omega_current)

        mu_x=1e-18
        E_tran = np.zeros([self.X_sim,1])
        E_local = np.zeros([self.X_sim,1])
        E_total = np.zeros([self.X_sim,1])
        T_delay = np.zeros([self.X_sim,1])
        T_tran = np.zeros([self.X_sim,1])
        T_local = np.zeros([self.X_sim, 1])
        # 数据上传消耗
        for i in range(self.X_sim):
            if omega_current[i] != 0:
                rate = uplink_rate_access[i, 0]
                if rate <= 1e-9 or not np.isfinite(rate):  # 避免除以零或NaN
                    uplink_energy = 0.0
                else:
                    uplink_energy = p_current[i] * (self.Task_size[0, i] / rate)
                    T_d=self.Task_size[0,i]/ rate
                T_tran[i,0] = T_d
                E_tran[i, 0] = uplink_energy * self.cluster_size
                E_tran[i, 0] =  np.nan_to_num(E_tran[i, 0], nan=0.0, posinf=1e9, neginf=0.0)
                #print("tran_energy:", E_tran[i, 0])

        # 本地计算能耗
        for i in range(self.X_sim):
            if omega_current[i] == 0:
                E_local[i, 0] = self.R_user[0, i] * (self.Task_density[0, i] * self.Task_size[0, i]) * mu_x
                E_local[i, 0] = np.nan_to_num(E_local[i, 0], nan=0.0, posinf=1e9, neginf=0.0)
                T_local[i, 0] = (self.Task_density[0, i] * self.Task_size[0, i]) / self.R_user
                #print("local_energy:", E_local[i, 0])

        # 总能耗
        for i in range(self.X_sim):
            E_total[i, 0] = E_local[i, 0] + E_tran[i, 0]
            E_total[i, 0] = np.nan_to_num(E_total[i, 0], nan=0.0, posinf=1e9, neginf=0.0)
            T_delay[i, 0] = T_local[i, 0] + T_tran[i, 0]
            T_delay[i, 0] = np.nan_to_num(T_delay[i, 0], nan=0.0, posinf=1e9, neginf=0.0)

        if self.step_num > 200:
            done = [1] * self.X_sim
        else:
            done = [0] * self.X_sim

        reward = np.zeros([self.X_sim, 1])

        for i in range(self.X_sim):
            reward[i, 0] = -1.0 * E_total[i, 0]



        sub_agent_obs = []
        sub_agent_reward = []
        sub_agent_done = []
        sub_agent_info = []
        observation = np.empty([self.obs_dim])
        for i in range(self.agent_num):
            # 构建新的观测
            if self.step_num == 1:
                omega_last = 0
                p_last = 0
                energy_last = 0
                size_last = 5e5
                density_last = 500
                user_last = 3e9
                rate_last = 0
            else:
                omega_last = self.omega_last[i]
                p_last = self.p_last[i]
                energy_last = self.energy_last[i, 0]
                size_last = self.Task_size[0, i]
                density_last = self.Task_density[0, i]
                user_last = self.R_user[0, i]
                rate_last = uplink_rate_access[i,0]
            # 拼接完整观测
            observation = np.array([
                omega_last,
                p_last,
                energy_last,
                size_last,
                density_last,
                user_last,
                rate_last
            ])
            observation = self.normalize_obs(observation)
            sub_agent_obs.append(observation.flatten())
            sub_agent_reward.append(reward[i])
            sub_agent_done.append(done[i])
            sub_agent_info.append({
                "E_total": float(E_total[i, 0]),
                "Rate": float(uplink_rate_access[i,0]),
                "Delay": float(T_delay[i,0])
            })

        self.energy_last = E_total
        self.omega_last = omega_current
        self.p_last = p_current

        return [sub_agent_obs, sub_agent_reward, sub_agent_done, sub_agent_info]

# if __name__ == "__main__":
#     env = MA_UCMEC_Static(render=False)
#     # check_env(env)
#     obs = env.reset()
#     n_steps = 50
#     for _ in range(n_steps):
#         # Random action
#         action = env.action_space.sample()
#         obs, reward, done, info = env.step(action)
#         if np.all(done):
#             obs = env.reset()
#         # print(f"state: {obs} \n")
#         print(f"action : {action}, reward : {reward}")

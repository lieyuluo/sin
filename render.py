import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from tensorboard.backend.event_processing import event_accumulator
import matplotlib
import os
import numpy as np
import sys
import matplotlib.ticker as mticker

matplotlib.rcParams["font.family"] = "Times New Roman"
matplotlib.rcParams["axes.unicode_minus"] = False

def moving_average(data, window_size):

    if window_size < 1:
        raise ValueError("窗口大小必须为正整数")
    if window_size == 1:
        return data

    data_np = np.array(data)
    weights = np.ones(window_size) / window_size
    smoothed = np.convolve(data_np, weights, mode='valid')
    prefix = [np.mean(data_np[:i + 1]) for i in range(window_size - 1)]
    return prefix + smoothed.tolist()

def load_tensorboard_data(log_dir, tag):
    ea = event_accumulator.EventAccumulator(
        log_dir,
        size_guidance={event_accumulator.SCALARS: 0}
    )
    ea.Reload()

    if tag not in ea.Tags()['scalars']:
        raise ValueError(f"标签 '{tag}' 不存在于 {log_dir}，可用标签：{ea.Tags()['scalars']}")

    scalar_events = ea.Scalars(tag)
    steps = [event.step for event in scalar_events]
    values = [event.value for event in scalar_events]
    return steps, values

def plot_comparison(log_dirs, labels, tag, xlabel, ylabel, figsize=(10, 6), smoothing_window=1,x_range=None):
    plt.figure(figsize=figsize)

    # 扩展样式列表以支持5组数据，使用不同颜色和线条样式区分
    styles = [
        {'color': '#1f77b4', 'linestyle': '-', 'marker': ''},    # 蓝色实线
        {'color': '#ff7f0e', 'linestyle': '-', 'marker': ''},    # 橙色实线
        {'color': '#2ca02c', 'linestyle': '-', 'marker': ''},    # 绿色实线
        {'color': '#d62728', 'linestyle': '-', 'marker': ''},    # 红色实线
        {'color': '#9467bd', 'linestyle': '-.', 'marker': ''}    # 紫色点划线
    ]

    for i, (log_dir, label) in enumerate(zip(log_dirs, labels)):
        steps, values = load_tensorboard_data(log_dir, tag)
        smoothed_values = moving_average(values, smoothing_window)
        scaled_values = [v * 100 for v in smoothed_values]
        adjusted_steps = steps[:len(scaled_values)]
        if x_range is not None:
            min_x, max_x = x_range
            mask = [i for i, step in enumerate(adjusted_steps) if min_x <= step <= max_x]
            adjusted_steps = [adjusted_steps[i] for i in mask]
            scaled_values = [scaled_values[i] for i in mask]

        plt.plot(adjusted_steps, scaled_values, label=label, linewidth=2.0, **styles[i % len(styles)])

        # 设置x轴显示范围（确保只显示指定区间）
    if x_range is not None:
        plt.xlim(x_range)

    ax = plt.gca()
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
    fmt = ax.xaxis.get_major_formatter()
    fmt.set_powerlimits((4, 4))
    fmt.set_scientific(True)
    ax.ticklabel_format(style='sci', axis='x', scilimits=(4, 4))
    # 放大坐标轴刻度字体（x轴和y轴）
    ax.tick_params(axis='both', which='major', labelsize=20)
    # 可选：调整偏移量（×10⁴）文字大小
    ax.xaxis.get_offset_text().set_fontsize(14)
    # 放大坐标轴标题字体
    plt.xlabel(xlabel, fontsize=25, labelpad=10)
    plt.ylabel(ylabel, fontsize=25, labelpad=10)
    # 放大图例（折线说明）字体
    plt.legend(prop={"family": "Times New Roman", "size": 30})
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    return plt


if __name__ == "__main__":
    save_dir = r"D:\Project\UCCF_SAC_Single\comparison_results"
    os.makedirs(save_dir, exist_ok=True)

    # 配置部分 - 修改为5组数据
    folder1 = r"D:\Project\Single_Beifen\uccf_base\logs"
    folder2 = r"D:\Project\Single_Beifen\dqn_base\logs"
    folder3 = r"D:\Project\Single_Beifen\PPO_base\logs"    # 新增第3组
    folder4 = r"D:\Project\Single_Beifen\mpo_base\logs"    # 新增第4组
    folder5 = r"D:\Project\Single_Beifen\uccf_base\logs"   # 新增第5组
    all_folders = [folder1, folder2, folder3, folder4, folder5]
    all_labels = ["Proposed", "DQN", "PPO", "MPO", "P1"]  # 5组数据的标签
    tags = [
        "average_episode_Rewards",
        "average_episode_E_total"
    ]
    plot_configs = [
        {
            "xlabel": "Steps",
            "ylabel": "Reward"
        },
        {
            "xlabel": "Steps",
            "ylabel": "Energy Consumption(mW)"
        }
    ]
    # 平滑窗口配置（与tags一一对应）
    smoothing_windows = [20, 20]
    # 设置x轴显示范围（160000到200000）
    x_display_range = (0, 150000)

    # 解析用户选择（命令行参数优先，其次交互式输入）
    def parse_selection(sel_str, max_n):
        sel = sel_str.strip().lower()
        if sel == "" or sel == "all":
            return list(range(1, max_n + 1))
        parts = [p.strip() for p in sel.split(",") if p.strip()]
        result = []
        for p in parts:
            if "-" in p:
                a, b = p.split("-", 1)
                a_i = max(1, min(max_n, int(a)))
                b_i = max(1, min(max_n, int(b)))
                if a_i <= b_i:
                    result.extend(list(range(a_i, b_i + 1)))
                else:
                    result.extend(list(range(b_i, a_i + 1)))
            else:
                idx = int(p)
                if 1 <= idx <= max_n:
                    result.append(idx)
        # 保持顺序且去重
        seen = set()
        ordered = []
        for x in result:
            if x not in seen:
                seen.add(x)
                ordered.append(x)
        return ordered

    max_groups = len(all_folders)

    # ---------- 修改此处 SELECTION 来选择要比较的组（1-5） ----------
    # 支持格式：
    #   "all" 或 ""       -> 全部组
    #   "1,3"             -> 第1组和第3组
    #   "2-4"             -> 第2到第4组
    #   [1,3,5]           -> 列表形式也可（会被转为 "1,3,5"）
    SELECTION = "1-4"   # <- 在此修改（示例："all" 或 "1,3" 或 "2-4" 或 [1,3]）
    # --------------------------------------------------------------------

    # 将 SELECTION 规范化为用于解析的字符串
    if isinstance(SELECTION, list):
        selection_input = ",".join(str(i) for i in SELECTION)
    else:
        selection_input = str(SELECTION).strip()

    selected_indices = parse_selection(selection_input, max_groups)
    if not selected_indices:
        # 如果解析后为空，则默认选择全部
        selected_indices = list(range(1, max_groups + 1))

    print(f"已选择要比较的组索引：{selected_indices}")

    selected_folders = [all_folders[i - 1] for i in selected_indices]
    selected_labels = [all_labels[i - 1] for i in selected_indices]

    if len(tags) != len(plot_configs) or len(tags) != len(smoothing_windows):
        raise ValueError("标签数量、配置数量和平滑窗口数量必须相同")

    for i, (tag, config, smooth_window) in enumerate(zip(tags, plot_configs, smoothing_windows)):
        try:
            plt = plot_comparison(
                log_dirs=selected_folders,
                labels=selected_labels,
                tag=tag,
                xlabel=config["xlabel"],
                ylabel=config["ylabel"],
                smoothing_window=smooth_window,
                x_range = x_display_range
            )

            # 生成包含所有标签的文件名
            labels_str = "_vs_".join(selected_labels)
            filename = f"{labels_str}_{tag}_smooth_{smooth_window}.png"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
            print(f"已保存 {filename}")
            plt.show()

        except Exception as e:
            print(f"绘制 {tag} 对比图时出错：{e}")
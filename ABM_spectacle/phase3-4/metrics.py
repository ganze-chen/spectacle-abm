"""
metrics.py: 涌现指标计算模块（增强版）
=========================================
模型的核心价值在于观察Agent层面的微观规则
如何在系统层面涌现出宏观结构。

四个核心涌现指标：
1. SMI（景观垄断度）← 德波命题三：弥散→集中景观
2. CHI（认知同质化指数）← 供给侧+需求侧双重垄断
3. DESR（直接体验存活率）← 德波"直接经历的生活"的存亡
4. 批判性衰减曲线 ← 卢曼选择性过滤机制的系统性退化

增强指标（支持论文级分析）：
- SDI/DEC的分布统计（标准差、四分位）
- 叙事多样性（Shannon熵）
- 内容池运行统计
- 相变检测工具
"""

import numpy as np
from numpy.typing import NDArray
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.simulation_config import SimulationConfig
    from model.human_agent import HumanAgent
    from model.content import ContentPool


# ══════════════════════════════════════════════════════
# 四个核心涌现指标
# ══════════════════════════════════════════════════════

def compute_smi(content_pool: 'ContentPool', n_narratives: int) -> float:
    """景观垄断度（Spectacle Monopoly Index, SMI）。

    归一化HHI ∈ [0, 1]：0=完全均匀，1=完全垄断。
    """
    shares = content_pool.get_narrative_shares(n_narratives)
    hhi = float(np.sum(shares ** 2))
    min_hhi = 1.0 / n_narratives
    if n_narratives <= 1:
        return 1.0
    return float(np.clip((hhi - min_hhi) / (1.0 - min_hhi), 0.0, 1.0))


def compute_hhi_raw(content_pool: 'ContentPool', n_narratives: int) -> float:
    """原始HHI值（未归一化），用于与反垄断经济学阈值(0.25)对比。"""
    shares = content_pool.get_narrative_shares(n_narratives)
    return float(np.sum(shares ** 2))


def compute_chi(agents: dict[int, 'HumanAgent']) -> float:
    """认知同质化指数（Cognitive Homogenization Index, CHI）。

    Agent偏好向量的平均两两余弦相似度。CHI ∈ [0, 1]。
    """
    agent_list = list(agents.values())
    n = len(agent_list)
    if n < 2:
        return 0.0

    # 大群体时等间距采样（确定性，可复现）
    if n > 200:
        step = max(1, n // 200)
        agent_list = agent_list[::step]
        n = len(agent_list)

    prefs = np.array([a.preference for a in agent_list])
    norms = np.linalg.norm(prefs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    normed = prefs / norms
    sim_matrix = normed @ normed.T
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    return float(sim_matrix[mask].mean())


def compute_desr(agents: dict[int, 'HumanAgent'],
                 config: 'SimulationConfig') -> float:
    """直接体验存活率（Direct Experience Survival Rate, DESR）。

    DEC > θ_DEC 的Agent占比。DESR急剧下降标志相变发生。
    """
    if not agents:
        return 0.0
    n_surviving = sum(
        1 for a in agents.values()
        if a.dec > config.dec_survival_threshold
    )
    return n_surviving / len(agents)


def compute_mean_theta(agents: dict[int, 'HumanAgent']) -> float:
    """群体批判性阈值均值。"""
    if not agents:
        return 0.0
    return float(np.mean([a.theta for a in agents.values()]))


# ══════════════════════════════════════════════════════
# Agent状态分布统计
# ══════════════════════════════════════════════════════

def compute_agent_distribution_stats(agents: dict[int, 'HumanAgent']) -> dict:
    """Agent群体的完整分布统计。

    返回SDI、DEC、θ的均值/标准差/四分位数。
    用于绘制带置信区间的时间序列图。
    """
    sdis = np.array([a.sdi for a in agents.values()])
    decs = np.array([a.dec for a in agents.values()])
    thetas = np.array([a.theta for a in agents.values()])

    def _stats(arr: NDArray, prefix: str) -> dict:
        return {
            f'{prefix}_mean': float(arr.mean()),
            f'{prefix}_std': float(arr.std()),
            f'{prefix}_median': float(np.median(arr)),
            f'{prefix}_q25': float(np.percentile(arr, 25)),
            f'{prefix}_q75': float(np.percentile(arr, 75)),
            f'{prefix}_min': float(arr.min()),
            f'{prefix}_max': float(arr.max()),
        }

    result = {}
    result.update(_stats(sdis, 'sdi'))
    result.update(_stats(decs, 'dec'))
    result.update(_stats(thetas, 'theta'))
    return result


# ══════════════════════════════════════════════════════
# 叙事多样性指标
# ══════════════════════════════════════════════════════

def compute_narrative_entropy(content_pool: 'ContentPool',
                              n_narratives: int) -> float:
    """叙事多样性的Shannon熵。

    H = -Σ(s_i × log(s_i))

    最大值 = log(n)（完全均匀），最小值 = 0（完全垄断）。
    归一化为 [0, 1]: H_norm = H / log(n)。

    与SMI互补：SMI基于HHI（对垄断敏感），Shannon熵对多样性更敏感。
    """
    shares = content_pool.get_narrative_shares(n_narratives)
    # 过滤零值避免log(0)
    shares = shares[shares > 1e-10]
    if len(shares) <= 1:
        return 0.0
    entropy = -np.sum(shares * np.log(shares))
    max_entropy = np.log(n_narratives)
    if max_entropy <= 0:
        return 0.0
    return float(np.clip(entropy / max_entropy, 0.0, 1.0))


def compute_narrative_shares(content_pool: 'ContentPool',
                             n_narratives: int) -> NDArray:
    """返回各叙事维度的注意力份额向量（用于热力图可视化）。"""
    return content_pool.get_narrative_shares(n_narratives)


# ══════════════════════════════════════════════════════
# 内容池运行统计
# ══════════════════════════════════════════════════════

def compute_content_pool_stats(content_pool: 'ContentPool') -> dict:
    """内容池的运行状态统计。"""
    contents = content_pool.get_all_active()
    if not contents:
        return {'pool_size': 0, 'mean_popularity': 0.0, 'max_popularity': 0}
    pops = [c.popularity for c in contents]
    return {
        'pool_size': len(contents),
        'mean_popularity': float(np.mean(pops)),
        'max_popularity': int(max(pops)),
    }


# ══════════════════════════════════════════════════════
# 聚合计算入口
# ══════════════════════════════════════════════════════

def compute_all_metrics(
    agents: dict[int, 'HumanAgent'],
    content_pool: 'ContentPool',
    config: 'SimulationConfig',
    step: int,
) -> dict:
    """一次性计算所有涌现指标（时间序列记录用）。"""
    n = config.n_narratives
    result = {
        'step': step,
        # 四个核心涌现指标
        'smi': compute_smi(content_pool, n),
        'hhi_raw': compute_hhi_raw(content_pool, n),
        'chi': compute_chi(agents),
        'desr': compute_desr(agents, config),
        'mean_theta': compute_mean_theta(agents),
        # 叙事多样性
        'narrative_entropy': compute_narrative_entropy(content_pool, n),
    }
    # Agent分布统计
    result.update(compute_agent_distribution_stats(agents))
    # 内容池统计
    result.update(compute_content_pool_stats(content_pool))
    return result


# ══════════════════════════════════════════════════════
# 相变检测工具
# ══════════════════════════════════════════════════════

def detect_phase_transition(time_series: NDArray,
                            window: int = 20,
                            threshold_percentile: float = 95.0) -> dict:
    """检测时间序列中的相变点（突变点）。

    使用滑动窗口一阶差分的变化率检测：
    当局部斜率突然大幅增加（上升型相变）或大幅减少（下降型相变）时
    标记为相变候选。

    Args:
        time_series: 1-D 时间序列数据
        window: 滑动窗口大小
        threshold_percentile: 判定异常变化率的百分位阈值

    Returns:
        dict with:
            'detected': bool — 是否检测到相变
            'transition_step': int — 相变发生的大致时间步
            'max_rate': float — 最大变化率
            'rates': NDArray — 逐步变化率序列
    """
    ts = np.asarray(time_series, dtype=float)
    if len(ts) < window + 2:
        return {'detected': False, 'transition_step': -1,
                'max_rate': 0.0, 'rates': np.array([])}

    # 滑动窗口平滑后求导
    kernel = np.ones(window) / window
    smoothed = np.convolve(ts, kernel, mode='valid')
    rates = np.diff(smoothed)

    abs_rates = np.abs(rates)
    threshold = np.percentile(abs_rates, threshold_percentile)
    max_idx = int(np.argmax(abs_rates))
    max_rate = float(abs_rates[max_idx])

    detected = max_rate > threshold and max_rate > 0.001  # 最小变化率门槛
    # 校正回原始时间步的索引
    transition_step = max_idx + window // 2

    return {
        'detected': detected,
        'transition_step': transition_step,
        'max_rate': max_rate,
        'rates': rates,
    }


def detect_smi_monopoly_onset(smi_series: NDArray,
                              monopoly_threshold: float = 0.25) -> int:
    """检测SMI首次超越垄断阈值的时间步。

    Returns:
        首次超越的时间步索引，未超越则返回 -1。
    """
    indices = np.where(smi_series >= monopoly_threshold)[0]
    return int(indices[0]) if len(indices) > 0 else -1

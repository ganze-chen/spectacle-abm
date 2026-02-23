"""
SimulationConfig: 全局参数配置系统
=========================================
集中管理ABM模型的所有参数，支持JSON序列化与反序列化，
内置随机种子管理器确保实验可复现。

理论锚定：每个参数都可回溯至模型设计文档中的理论依据。
"""

import json
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class SimulationConfig:
    """景观概念计算化重构 ABM 的全局参数配置。"""

    # ── 随机种子 ──
    seed: int = 42

    # ── 网络拓扑参数（Watts-Strogatz小世界网络）──
    # 理论依据：Watts & Strogatz (1998); Dittrich et al. (2003)
    N: int = 200              # 节点数（人类Agent数量）
    K: int = 6                # 平均度（每个节点的初始邻居数，必须为偶数）
    p_rewire: float = 0.1     # 重连概率（控制网络从规则→小世界→随机的过渡）

    # ── 叙事空间参数 ──
    n_narratives: int = 5     # 叙事空间维度数（内容类别/意识形态取向的数量）

    # ── 人类Agent参数 ──
    # SDI初始化: Beta(2, 5) → 右偏分布，多数Agent初始低依赖
    sdi_alpha: float = 2.0
    sdi_beta: float = 5.0

    # DEC初始化: Beta(5, 2) → 左偏分布，多数Agent初始高直接体验能力
    dec_alpha: float = 5.0
    dec_beta: float = 2.0

    # 注意力预算
    A_max: int = 10           # 每个时间步可分配的注意力单位总量

    # SDI动力学参数
    # SDI(t+1) = SDI(t) + β × (1 − SDI(t)) × C(t)
    beta_consumption: float = 0.05   # β: 消费敏感度（控制SDI上升速率）

    # DEC动力学参数
    # DEC(t+1) = DEC(t) − γ × SDI(t) × (1 − O(t)) + δ × O(t) × (1 − DEC(t))
    gamma_erosion: float = 0.03      # γ: DEC侵蚀系数（景观消费对直接体验的侵蚀速率）
    delta_recovery: float = 0.005    # δ: DEC恢复系数（非景观行为对DEC的恢复速率）
    # 核心约束: γ ≫ δ（不对称动力学）
    # 经验基础: Radtke et al. (2022); Ophir et al. (2009)

    # 批判性阈值参数
    theta_base: float = 0.5          # θ基础值（SDI=0时的批判性阈值）
    theta_decay_rate: float = 0.8    # θ随SDI衰减的速率: θ = θ_base × (1 - theta_decay_rate × SDI)

    # 偏好漂移学习率
    eta_preference: float = 0.02     # η: 消费内容后偏好向量的漂移速率

    # ── 内容生产参数 ──
    p_produce: float = 0.3           # 每个时间步Agent生产内容的基础概率
    noise_scale: float = 0.1         # 低SDI Agent生产内容时的随机探索噪声幅度

    # ── 平台/算法Agent参数 ──
    alpha_bias: float = 0.0          # α: 算法偏向系数 [0,1]，0=中间人，1=强中介者
    # 理论依据: Latour (2005) 中间人/中介者区分; Bucher (2012)

    # ── 涌现指标阈值 ──
    smi_monopoly_threshold: float = 0.25  # SMI超过此值标记为"景观垄断涌现"
    dec_survival_threshold: float = 0.2   # θ_DEC: DEC低于此值视为功能性丧失直接体验

    # ── 模拟运行参数 ──
    T: int = 1000             # 总时间步数
    n_runs: int = 30          # 每组场景的重复运行次数

    # ── 实验场景参数 ──
    # 场景三: AIGC冲击
    aigc_shock_step: int = 500         # AIGC冲击发生的时间步
    aigc_production_multiplier: float = 4.0  # 生产概率提升倍数

    # 场景四: 直接体验干预
    dec_intervention_interval: int = 100     # 每隔多少时间步进行一次DEC干预
    dec_intervention_fraction: float = 0.1   # 每次干预影响的Agent比例
    dec_intervention_boost: float = 0.2      # 每次干预的DEC提升量

    def to_json(self, path: str) -> None:
        """将配置序列化为JSON文件。"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str) -> 'SimulationConfig':
        """从JSON文件反序列化配置。"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)

    def derive(self, **overrides) -> 'SimulationConfig':
        """基于当前配置创建变体（用于场景对比实验）。"""
        params = asdict(self)
        params.update(overrides)
        return SimulationConfig(**params)

    def validate(self) -> None:
        """参数合法性校验。"""
        assert 0 <= self.alpha_bias <= 1, "α must be in [0, 1]"
        assert self.K % 2 == 0 and self.K < self.N, "K must be even and < N"
        assert self.gamma_erosion > self.delta_recovery, (
            f"不对称动力学约束 γ({self.gamma_erosion}) ≫ δ({self.delta_recovery}) 不满足"
        )
        assert self.n_narratives >= 2, "叙事空间至少需要2个维度"
        assert self.T > 0 and self.N > 0


class SeedManager:
    """随机种子管理器，确保实验可复现。

    为每次运行（run）生成独立的种子，使得：
    1. 同一seed + 同一run_id → 完全相同的结果
    2. 不同run_id → 独立的随机序列
    """

    def __init__(self, base_seed: int = 42):
        self.base_seed = base_seed

    def get_rng(self, run_id: int = 0) -> np.random.Generator:
        """获取指定运行ID的独立随机数生成器。"""
        # 使用SeedSequence确保不同run_id产生高质量的独立种子
        ss = np.random.SeedSequence(self.base_seed).spawn(max(run_id + 1, 1))
        return np.random.default_rng(ss[run_id])


# ── 便捷工厂函数：预定义实验场景配置 ──

def baseline_config(**overrides) -> SimulationConfig:
    """场景一：基线（α=0，无算法干预）。"""
    cfg = SimulationConfig(alpha_bias=0.0)
    if overrides:
        cfg = cfg.derive(**overrides)
    cfg.validate()
    return cfg


def algorithmic_amplification_config(alpha: float, **overrides) -> SimulationConfig:
    """场景二：算法放大（α取不同水平）。"""
    cfg = SimulationConfig(alpha_bias=alpha)
    if overrides:
        cfg = cfg.derive(**overrides)
    cfg.validate()
    return cfg


def aigc_shock_config(**overrides) -> SimulationConfig:
    """场景三：AIGC冲击。"""
    cfg = SimulationConfig(
        alpha_bias=0.5,  # 中等算法偏向下观察AIGC效应
        aigc_shock_step=500,
        aigc_production_multiplier=4.0,
    )
    if overrides:
        cfg = cfg.derive(**overrides)
    cfg.validate()
    return cfg


def dec_intervention_config(**overrides) -> SimulationConfig:
    """场景四：直接体验干预。"""
    cfg = SimulationConfig(
        alpha_bias=0.5,  # 中等算法偏向下观察干预效果
        dec_intervention_interval=100,
        dec_intervention_fraction=0.1,
        dec_intervention_boost=0.2,
    )
    if overrides:
        cfg = cfg.derive(**overrides)
    cfg.validate()
    return cfg

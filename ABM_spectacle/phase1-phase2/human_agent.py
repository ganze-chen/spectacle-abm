"""
HumanAgent: 人类Agent类
========================
每个人类Agent代表网络中的一个用户节点，具有五个核心状态变量。

理论锚定：
- SDI ← 德波命题二（景观依赖的正反馈）
- DEC ← 德波"直接经历的生活"+ Radtke et al. (2022) 不对称动力学
- 注意力预算 ← Weng et al. (2012) + Crary (1999)
- 叙事偏好向量 ← 认知同质化的测量维度
- 批判性阈值 ← 卢曼系统的选择性过滤
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.simulation_config import SimulationConfig


@dataclass
class HumanAgent:
    """人类Agent：景观网络中的用户节点。

    Attributes:
        agent_id: 唯一标识符
        sdi: 景观依赖度 (Spectacle Dependency Index), ∈ [0, 1]
        dec: 直接体验容量 (Direct Experience Capacity), ∈ [0, 1]
        attention_budget: 每时间步的注意力单位总量
        preference: 叙事偏好向量 (n维, 和为1)
        theta_base: 批判性阈值的基础值
        theta: 当前批判性阈值 (随SDI动态调整)
    """
    agent_id: int
    sdi: float
    dec: float
    attention_budget: int
    preference: NDArray
    theta_base: float
    theta: float

    # ── 运行时状态（每时间步更新）──
    attention_remaining: int = 0          # 当前时间步剩余注意力
    consumed_content_vectors: list = field(default_factory=list)  # 本步消费的内容向量
    produced_content_vector: NDArray | None = None  # 本步生产的内容向量
    off_spectacle_ratio: float = 0.0      # O(t): 非景观行为占比

    @classmethod
    def create(cls, agent_id: int, config: 'SimulationConfig',
               rng: np.random.Generator) -> 'HumanAgent':
        """工厂方法：根据配置初始化Agent。

        初始化分布选择的理论依据：
        - SDI ~ Beta(2, 5): 右偏分布，多数Agent初始低依赖，少数高依赖
        - DEC ~ Beta(5, 2): 左偏分布，多数Agent初始拥有较高直接体验能力
        - 偏好向量 ~ Dirichlet(1, ..., 1): 均匀先验，体现群体多样性
        """
        sdi = float(rng.beta(config.sdi_alpha, config.sdi_beta))
        dec = float(rng.beta(config.dec_alpha, config.dec_beta))
        preference = rng.dirichlet(np.ones(config.n_narratives))
        theta_base = config.theta_base

        # θ = θ_base × (1 - decay_rate × SDI)
        theta = theta_base * (1 - config.theta_decay_rate * sdi)

        return cls(
            agent_id=agent_id,
            sdi=sdi,
            dec=dec,
            attention_budget=config.A_max,
            preference=preference,
            theta_base=theta_base,
            theta=theta,
        )

    # ────────────────────────────────────────────
    # 时间步开始：重置临时状态
    # ────────────────────────────────────────────

    def step_begin(self, config: 'SimulationConfig') -> None:
        """每个时间步开始时重置临时状态，并决定注意力分配。"""
        self.consumed_content_vectors = []
        self.produced_content_vector = None
        self.attention_remaining = self.attention_budget

        # 注意力分配决策：DEC越高，越倾向于分配注意力给非景观行为
        # O(t) 由DEC值决定，加入少量随机性
        self.off_spectacle_ratio = self.dec  # 简洁映射：O(t) ≈ DEC

    # ────────────────────────────────────────────
    # 核心状态更新方法
    # ────────────────────────────────────────────

    def update_sdi(self, consumption_amount: float, config: 'SimulationConfig') -> None:
        """更新景观依赖度 SDI。

        公式: SDI(t+1) = SDI(t) + β × (1 − SDI(t)) × C(t)

        其中 C(t) 为归一化消费量 ∈ [0, 1]。
        函数形式保证 SDI 单调递增趋向1但永远不到达（渐近饱和），
        刻画依赖的累积性和自我增强特征——对应德波命题二的正反馈逻辑。

        Args:
            consumption_amount: C(t), 归一化后的景观内容消费量 ∈ [0, 1]
            config: 模拟配置
        """
        c = np.clip(consumption_amount, 0.0, 1.0)
        self.sdi = self.sdi + config.beta_consumption * (1 - self.sdi) * c
        self.sdi = np.clip(self.sdi, 0.0, 1.0)

    def update_dec(self, config: 'SimulationConfig') -> None:
        """更新直接体验容量 DEC。

        公式: DEC(t+1) = DEC(t) − γ × SDI(t) × (1 − O(t)) + δ × O(t) × (1 − DEC(t))

        第一项: 景观消费对直接体验的侵蚀（SDI越高、非景观行为越少，侵蚀越严重）
        第二项: 非景观行为对DEC的恢复（渐近形式，恢复速率远低于侵蚀速率）

        核心约束: γ ≫ δ（不对称动力学）
        经验基础: Radtke et al. (2022), Ophir et al. (2009)
        """
        o = self.off_spectacle_ratio
        erosion = config.gamma_erosion * self.sdi * (1 - o)
        recovery = config.delta_recovery * o * (1 - self.dec)
        self.dec = self.dec - erosion + recovery
        self.dec = np.clip(self.dec, 0.0, 1.0)

    def update_critical_threshold(self, config: 'SimulationConfig') -> None:
        """更新批判性阈值 θ。

        公式: θ = θ_base × (1 − decay_rate × SDI)

        θ 随 SDI 升高而降低——形式化了景观侵蚀批判性思维的命题：
        依赖越深，Agent越不加辨别地接受异质内容。
        理论来源：卢曼关于系统选择性过滤机制。
        """
        self.theta = self.theta_base * (1 - config.theta_decay_rate * self.sdi)
        self.theta = max(self.theta, 0.01)  # 保持最低批判性

    def update_preference(self, content_vector: NDArray,
                          config: 'SimulationConfig') -> None:
        """消费内容后更新叙事偏好向量（偏好漂移 / Preference Drift）。

        偏好向量以学习率 η 向消费内容方向偏移。
        每次成功传播不仅增加景观依赖，还微调认知偏好——自创生循环在微观层面闭合。

        Args:
            content_vector: 所消费内容的叙事向量
            config: 模拟配置
        """
        eta = config.eta_preference
        self.preference = (1 - eta) * self.preference + eta * content_vector
        # 重新归一化为概率分布
        self.preference = np.maximum(self.preference, 0.0)
        psum = self.preference.sum()
        if psum > 0:
            self.preference = self.preference / psum
        else:
            self.preference = np.ones_like(self.preference) / len(self.preference)

    # ────────────────────────────────────────────
    # 行为决策方法
    # ────────────────────────────────────────────

    def compute_consumption_probability(self, content_vector: NDArray,
                                        popularity: float,
                                        algo_boost: float,
                                        config: 'SimulationConfig') -> float:
        """计算Agent消费某条内容的概率。

        综合三个因素（对应卢曼三重选择的"理解"环节）：
        1. 偏好匹配度：内容与Agent偏好向量的余弦相似度
        2. SDI调节：高SDI → 更倾向消费高流行度/高刺激内容
        3. 算法放大：平台推荐的排序权重

        Args:
            content_vector: 内容的叙事向量
            popularity: 内容的流行度（归一化）
            algo_boost: 算法提供的额外权重
            config: 模拟配置

        Returns:
            消费概率 ∈ [0, 1]
        """
        from model.utils import cosine_similarity

        # 偏好匹配度
        similarity = cosine_similarity(self.preference, content_vector)

        # 批判性过滤：相似度低于θ时，降低消费概率
        if similarity < self.theta:
            similarity *= 0.3  # 异质内容的接受度大幅降低

        # SDI调节：高SDI偏好高流行度内容
        sdi_weight = self.sdi * popularity + (1 - self.sdi) * similarity

        # 综合概率（含算法放大）
        prob = 0.5 * sdi_weight + 0.3 * similarity + 0.2 * algo_boost
        return float(np.clip(prob, 0.0, 1.0))

    def decide_production(self, config: 'SimulationConfig',
                          rng: np.random.Generator) -> bool:
        """决定本时间步是否生产内容。

        生产概率 = p_produce × (剩余注意力占比)
        需要至少1个注意力单位用于生产。
        """
        if self.attention_remaining < 1:
            return False
        effective_prob = config.p_produce * (self.attention_remaining / self.attention_budget)
        return bool(rng.random() < effective_prob)

    def produce_content(self, popular_narrative: NDArray,
                        config: 'SimulationConfig',
                        rng: np.random.Generator) -> NDArray:
        """生产一条内容，返回其叙事向量。

        生产函数受SDI调节：
        - 高SDI → 模仿流行叙事（余弦相似度高）
        - 低SDI → 保持原创性（接近自身偏好 + 随机探索）

        公式: content = SDI × popular + (1-SDI) × (preference + noise)

        理论依据: 德波"景观的自我增殖"—— 被景观俘获的个体自愿复制流行叙事。
        """
        noise = rng.normal(0, config.noise_scale, size=config.n_narratives)
        original = self.preference + noise

        content = self.sdi * popular_narrative + (1 - self.sdi) * original

        # 归一化为非负概率分布
        content = np.maximum(content, 0.0)
        csum = content.sum()
        if csum > 0:
            content = content / csum
        else:
            content = np.ones(config.n_narratives) / config.n_narratives

        self.produced_content_vector = content
        self.attention_remaining -= 1  # 生产消耗1个注意力单位
        return content

    def consume_content(self, content_vector: NDArray,
                        config: 'SimulationConfig') -> None:
        """消费一条内容并更新内部状态。"""
        self.consumed_content_vectors.append(content_vector)
        self.attention_remaining -= 1

    # ────────────────────────────────────────────
    # 时间步结束：执行所有状态更新
    # ────────────────────────────────────────────

    def step_end(self, config: 'SimulationConfig') -> None:
        """每个时间步结束时，根据本步行为更新所有状态变量。"""
        # 1. 计算归一化消费量 C(t)
        n_consumed = len(self.consumed_content_vectors)
        consumption_amount = n_consumed / self.attention_budget if self.attention_budget > 0 else 0.0

        # 2. 更新SDI
        self.update_sdi(consumption_amount, config)

        # 3. 更新DEC
        self.update_dec(config)

        # 4. 更新批判性阈值
        self.update_critical_threshold(config)

        # 5. 偏好漂移：基于所有消费内容的平均方向
        if self.consumed_content_vectors:
            avg_consumed = np.mean(self.consumed_content_vectors, axis=0)
            self.update_preference(avg_consumed, config)

    # ────────────────────────────────────────────
    # 状态查询
    # ────────────────────────────────────────────

    def is_dec_functional(self, config: 'SimulationConfig') -> bool:
        """DEC是否仍高于功能性阈值。"""
        return self.dec > config.dec_survival_threshold

    def get_state_dict(self) -> dict:
        """返回当前状态的字典表示（用于数据记录）。"""
        return {
            'agent_id': self.agent_id,
            'sdi': self.sdi,
            'dec': self.dec,
            'theta': self.theta,
            'off_spectacle_ratio': self.off_spectacle_ratio,
            'preference': self.preference.copy(),
        }

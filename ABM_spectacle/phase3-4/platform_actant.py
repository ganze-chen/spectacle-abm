"""
PlatformActant: 平台/算法Agent类
==================================
基于拉图尔广义对称性原则，平台推荐算法作为具有独立行动能力的
非人行动者（Non-Human Actant）。

性能关键设计：
- prepare_step() 每时间步执行一次，预计算全局统计量
- generate_recommendations() 使用向量化评分，避免逐条Python循环
- compute_boost_array() 返回全部内容的boost向量

理论锚定：
- Latour (2005): 中间人 vs 中介者
- Bucher (2012): 算法权力的全局视角特权
- Chaney et al. (2018): 算法混淆与消费同质化
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from model.content import Content


@dataclass
class ContentPoolSnapshot:
    """内容池预计算快照，每时间步生成一次，所有Agent共享。"""
    content_list: list
    narrative_matrix: NDArray  # (M, n_narratives)
    popularity_array: NDArray  # (M,)
    max_popularity: float
    norm_popularity: NDArray   # (M,) 归一化流行度
    content_norms: NDArray     # (M,) 叙事向量L2范数
    boost_array: NDArray       # (M,) 预计算的算法放大系数


class PlatformActant:
    """平台/算法Agent：覆盖网络层的非人行动者。

    Attributes:
        alpha: 算法偏向系数 ∈ [0, 1]
    """

    def __init__(self, alpha: float = 0.0):
        self.alpha = np.clip(alpha, 0.0, 1.0)
        self._snapshot: ContentPoolSnapshot | None = None

    def prepare_step(self, content_pool_contents: list['Content']) -> None:
        """每时间步开始时预计算全局统计量（核心优化点）。"""
        if not content_pool_contents:
            self._snapshot = None
            return

        contents = content_pool_contents
        M = len(contents)

        narrative_matrix = np.array([c.narrative_vector for c in contents])
        popularity_array = np.array([c.popularity for c in contents], dtype=float)
        max_pop = max(popularity_array.max(), 1.0)
        norm_pop = popularity_array / max_pop

        content_norms = np.linalg.norm(narrative_matrix, axis=1)
        content_norms = np.maximum(content_norms, 1e-10)

        boost_array = self.alpha * norm_pop

        self._snapshot = ContentPoolSnapshot(
            content_list=contents,
            narrative_matrix=narrative_matrix,
            popularity_array=popularity_array,
            max_popularity=max_pop,
            norm_popularity=norm_pop,
            content_norms=content_norms,
            boost_array=boost_array,
        )

    @property
    def snapshot(self) -> ContentPoolSnapshot | None:
        return self._snapshot

    def generate_recommendations(
        self,
        agent_preference: NDArray,
        n_recommend: int,
        rng: np.random.Generator,
    ) -> list[int]:
        """为单个Agent生成推荐内容索引（向量化评分）。

        Returns:
            推荐内容在 snapshot.content_list 中的索引列表
        """
        snap = self._snapshot
        if snap is None or n_recommend <= 0:
            return []

        M = len(snap.content_list)
        n_select = min(n_recommend, M)

        # 向量化余弦相似度
        pref_norm = np.linalg.norm(agent_preference)
        if pref_norm < 1e-10:
            similarities = np.zeros(M)
        else:
            similarities = (snap.narrative_matrix @ agent_preference) / (
                snap.content_norms * pref_norm
            )

        # 综合评分
        scores = (1 - self.alpha) * similarities + self.alpha * snap.norm_popularity

        # Softmax采样
        temperature = max(0.1, 1.0 - 0.8 * self.alpha)
        exp_scores = np.exp((scores - scores.max()) / temperature)
        probs = exp_scores / exp_scores.sum()

        selected = rng.choice(M, size=n_select, replace=False, p=probs)
        return selected.tolist()

    def set_alpha(self, alpha: float) -> None:
        self.alpha = np.clip(alpha, 0.0, 1.0)

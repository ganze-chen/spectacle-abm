"""
Content & ContentPool: 内容与内容池管理
=========================================
定义内容数据结构和内容池的生命周期管理。

在模型中，"内容"是景观传播的基本单元——
每条内容携带一个叙事向量（n维），标识其在叙事空间中的位置。
内容池管理机制模拟了社交平台中内容的产生、流通和衰减过程。
"""

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.simulation_config import SimulationConfig


@dataclass
class Content:
    """一条内容：景观传播的基本单元。

    Attributes:
        content_id: 唯一标识符
        narrative_vector: 叙事向量（n维，和为1），标识内容在叙事空间中的位置
        producer_id: 生产者Agent的ID
        created_step: 生产时的时间步
        popularity: 流行度计数器（被消费/互动的次数）
        is_algorithmically_boosted: 是否被算法标记为推荐内容
    """
    content_id: int
    narrative_vector: NDArray
    producer_id: int
    created_step: int
    popularity: int = 0
    is_algorithmically_boosted: bool = False

    def record_consumption(self) -> None:
        """记录一次消费事件，增加流行度。"""
        self.popularity += 1

    @property
    def dominant_narrative(self) -> int:
        """返回该内容的主导叙事维度索引。"""
        return int(np.argmax(self.narrative_vector))


class ContentPool:
    """内容池：管理当前活跃内容的生命周期。

    职责：
    1. 维护当前时间窗口内的活跃内容
    2. 支持按流行度排序和叙事类型检索
    3. 提供叙事份额统计（用于计算SMI/HHI）
    4. 管理内容的自然衰减和淘汰

    内容池大小通过滑动窗口控制：超过最大容量时，
    移除最旧且流行度最低的内容。
    """

    def __init__(self, max_size: int = 2000, decay_window: int = 50):
        """
        Args:
            max_size: 内容池最大容量
            decay_window: 内容存活的时间窗口（超过此时间步的内容被移除）
        """
        self.contents: list[Content] = []
        self.max_size = max_size
        self.decay_window = decay_window
        self._next_id = 0

    def add_content(self, narrative_vector: NDArray, producer_id: int,
                    current_step: int) -> Content:
        """向内容池添加一条新内容。"""
        content = Content(
            content_id=self._next_id,
            narrative_vector=narrative_vector.copy(),
            producer_id=producer_id,
            created_step=current_step,
        )
        self._next_id += 1
        self.contents.append(content)
        return content

    def cleanup(self, current_step: int) -> None:
        """清理过期和溢出的内容。

        1. 移除超过衰减窗口的内容
        2. 如果仍然超过最大容量，移除流行度最低的旧内容
        """
        # 移除过期内容
        self.contents = [
            c for c in self.contents
            if current_step - c.created_step <= self.decay_window
        ]

        # 容量溢出时，按流行度排序保留Top内容
        if len(self.contents) > self.max_size:
            self.contents.sort(key=lambda c: c.popularity, reverse=True)
            self.contents = self.contents[:self.max_size]

    def get_popular_narrative(self, n_narratives: int) -> NDArray:
        """计算当前内容池中的流行叙事向量。

        加权平均所有活跃内容的叙事向量，权重为流行度。
        用于Agent的生产函数（高SDI Agent模仿此向量）。

        Args:
            n_narratives: 叙事空间维度数

        Returns:
            流行叙事向量（n维，归一化）
        """
        if not self.contents:
            return np.ones(n_narratives) / n_narratives

        vectors = np.array([c.narrative_vector for c in self.contents])
        weights = np.array([c.popularity + 1 for c in self.contents], dtype=float)
        # +1 避免全零权重

        weighted = (vectors.T * weights).T
        result = weighted.sum(axis=0)
        rsum = result.sum()
        if rsum > 0:
            return result / rsum
        return np.ones(n_narratives) / n_narratives

    def get_narrative_shares(self, n_narratives: int) -> NDArray:
        """计算各叙事维度在总注意力中的份额分布。

        用于计算景观垄断度（SMI/HHI）。

        每条内容的"注意力份额"由其流行度决定，
        每条内容的注意力归属于其主导叙事维度。

        Returns:
            各叙事维度的注意力份额向量（和为1）
        """
        shares = np.zeros(n_narratives)
        total_popularity = 0

        for content in self.contents:
            pop = content.popularity + 1  # +1 平滑
            dominant = content.dominant_narrative
            shares[dominant] += pop
            total_popularity += pop

        if total_popularity > 0:
            shares /= total_popularity
        else:
            shares = np.ones(n_narratives) / n_narratives

        return shares

    def get_neighbor_content(self, neighbor_ids: set[int],
                             current_step: int,
                             recent_window: int = 3) -> list[Content]:
        """获取网络邻居近期生产的内容（沿网络边传播）。

        Args:
            neighbor_ids: 邻居Agent的ID集合
            current_step: 当前时间步
            recent_window: 内容的"新鲜"窗口（仅传播最近几步生产的内容）
        """
        return [
            c for c in self.contents
            if c.producer_id in neighbor_ids
            and current_step - c.created_step <= recent_window
        ]

    @property
    def size(self) -> int:
        return len(self.contents)

    def get_all_active(self) -> list[Content]:
        """返回所有活跃内容。"""
        return list(self.contents)

"""
SpectacleNetwork: 网络拓扑管理
================================
封装 Watts-Strogatz 小世界网络的生成与查询。

理论依据：
- Watts & Strogatz (1998): 高聚集系数 + 短平均路径长度 ≈ 真实社交网络
- Dittrich et al. (2003): 小世界网络在大规模种群中产生最高社会秩序
- 重连概率 p 作为结构性控制变量：
    p低 → 高度本地化社区（弥散景观）
    p高 → 远程连接增多（集中景观涌现条件）

设计说明：
- 平台/算法Agent不在拓扑中占据节点位置，
  而是作为覆盖网络（Overlay Network）的特殊层，
  拥有全局视角特权（Bucher, 2012）。
"""

import networkx as nx
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.simulation_config import SimulationConfig


class SpectacleNetwork:
    """小世界社交网络。

    Attributes:
        graph: NetworkX无向图
        N: 节点数
        K: 平均度
        p_rewire: 重连概率
    """

    def __init__(self, config: 'SimulationConfig', rng: np.random.Generator):
        """生成 Watts-Strogatz 小世界网络。

        Args:
            config: 模拟配置（N, K, p_rewire）
            rng: 随机数生成器（确保可复现）
        """
        self.N = config.N
        self.K = config.K
        self.p_rewire = config.p_rewire

        # NetworkX 使用自己的随机种子，从rng获取一个整数种子
        nx_seed = int(rng.integers(0, 2**31))
        self.graph = nx.watts_strogatz_graph(
            n=self.N, k=self.K, p=self.p_rewire, seed=nx_seed
        )

    def get_neighbors(self, node_id: int) -> set[int]:
        """获取指定节点的所有邻居ID。"""
        return set(self.graph.neighbors(node_id))

    def get_degree(self, node_id: int) -> int:
        """获取指定节点的度。"""
        return self.graph.degree(node_id)

    def get_all_nodes(self) -> list[int]:
        """获取所有节点ID。"""
        return list(self.graph.nodes())

    # ── 拓扑统计量（用于分析和可视化）──

    def compute_clustering_coefficient(self) -> float:
        """计算全局聚集系数。"""
        return nx.average_clustering(self.graph)

    def compute_average_path_length(self) -> float:
        """计算平均路径长度。

        注意：对于非连通图，仅计算最大连通分量。
        """
        if nx.is_connected(self.graph):
            return nx.average_shortest_path_length(self.graph)
        # 取最大连通分量
        largest_cc = max(nx.connected_components(self.graph), key=len)
        subgraph = self.graph.subgraph(largest_cc)
        return nx.average_shortest_path_length(subgraph)

    def compute_degree_distribution(self) -> dict[int, int]:
        """计算度分布。"""
        degrees = [d for _, d in self.graph.degree()]
        unique, counts = np.unique(degrees, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))

    def get_topology_summary(self) -> dict:
        """返回网络拓扑的摘要统计。"""
        degrees = [d for _, d in self.graph.degree()]
        return {
            'N': self.N,
            'K': self.K,
            'p_rewire': self.p_rewire,
            'n_edges': self.graph.number_of_edges(),
            'avg_degree': np.mean(degrees),
            'clustering_coefficient': self.compute_clustering_coefficient(),
            'is_connected': nx.is_connected(self.graph),
        }

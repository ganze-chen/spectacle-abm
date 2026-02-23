"""
data_recorder.py: 结构化数据记录器
=====================================
负责在模拟运行过程中捕获两个层级的数据：

1. **时间序列层**（每步记录）：
   系统级涌现指标 + Agent分布统计 → 单个DataFrame

2. **快照层**（按间隔记录）：
   全体Agent的完整状态向量 + 叙事份额分布
   → 用于绘制分布随时间的演化图、网络可视化等

设计决策：
- 快照间隔可配置（snapshot_interval），默认每50步拍摄一次
- 快照数据以压缩格式存储（仅存NumPy数组，不存对象引用）
- 提供 to_dataframes() 方法，将所有数据转为分析友好的格式
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.simulation_config import SimulationConfig
    from model.human_agent import HumanAgent
    from model.content import ContentPool


@dataclass
class AgentSnapshot:
    """某一时间步全体Agent的状态快照。"""
    step: int
    agent_ids: np.ndarray       # (N,) int
    sdi_values: np.ndarray      # (N,) float
    dec_values: np.ndarray      # (N,) float
    theta_values: np.ndarray    # (N,) float
    preference_matrix: np.ndarray  # (N, n_narratives) float
    narrative_shares: np.ndarray   # (n_narratives,) float


class DataRecorder:
    """结构化数据记录器。

    Usage:
        recorder = DataRecorder(config, snapshot_interval=50)
        for step in range(T):
            ...
            recorder.record_step(step, agents, content_pool, config, step_stats)
        results = recorder.to_results()
    """

    def __init__(self, config: 'SimulationConfig', snapshot_interval: int = 50):
        self.config = config
        self.snapshot_interval = snapshot_interval

        # 时间序列存储
        self._metrics_rows: list[dict] = []
        self._step_stats_rows: list[dict] = []

        # 快照存储
        self._snapshots: list[AgentSnapshot] = []

    def record_step(
        self,
        step: int,
        agents: dict[int, 'HumanAgent'],
        content_pool: 'ContentPool',
        config: 'SimulationConfig',
        step_stats: dict | None = None,
    ) -> dict:
        """记录一个时间步的完整数据。

        返回本步的指标字典（可用于进度打印）。
        """
        from model.metrics import compute_all_metrics

        # 1. 计算并记录涌现指标
        metrics = compute_all_metrics(agents, content_pool, config, step)
        self._metrics_rows.append(metrics)

        # 2. 记录运行统计
        if step_stats is not None:
            self._step_stats_rows.append(step_stats)

        # 3. 按间隔拍摄Agent快照
        if step % self.snapshot_interval == 0:
            self._take_snapshot(step, agents, content_pool, config)

        return metrics

    def _take_snapshot(
        self,
        step: int,
        agents: dict[int, 'HumanAgent'],
        content_pool: 'ContentPool',
        config: 'SimulationConfig',
    ) -> None:
        """拍摄全体Agent的状态快照。"""
        agent_list = sorted(agents.values(), key=lambda a: a.agent_id)
        n = len(agent_list)

        snapshot = AgentSnapshot(
            step=step,
            agent_ids=np.array([a.agent_id for a in agent_list]),
            sdi_values=np.array([a.sdi for a in agent_list]),
            dec_values=np.array([a.dec for a in agent_list]),
            theta_values=np.array([a.theta for a in agent_list]),
            preference_matrix=np.array([a.preference for a in agent_list]),
            narrative_shares=content_pool.get_narrative_shares(config.n_narratives),
        )
        self._snapshots.append(snapshot)

    # ──────────────────────────────────────────
    # 数据导出
    # ──────────────────────────────────────────

    def get_metrics_df(self) -> pd.DataFrame:
        """返回时间序列指标DataFrame。"""
        return pd.DataFrame(self._metrics_rows)

    def get_step_stats_df(self) -> pd.DataFrame:
        """返回运行统计DataFrame。"""
        return pd.DataFrame(self._step_stats_rows)

    def get_snapshots(self) -> list[AgentSnapshot]:
        """返回所有Agent快照。"""
        return self._snapshots

    def get_snapshot_at(self, step: int) -> AgentSnapshot | None:
        """返回指定时间步的快照（最近匹配）。"""
        for snap in reversed(self._snapshots):
            if snap.step <= step:
                return snap
        return self._snapshots[0] if self._snapshots else None

    def get_sdi_evolution_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """返回SDI随时间的演化矩阵（用于热力图/分布演化图）。

        Returns:
            (steps, sdi_matrix): steps为快照时间步数组，
            sdi_matrix为(n_snapshots, N)矩阵
        """
        if not self._snapshots:
            return np.array([]), np.array([[]])
        steps = np.array([s.step for s in self._snapshots])
        matrix = np.array([s.sdi_values for s in self._snapshots])
        return steps, matrix

    def get_dec_evolution_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """返回DEC随时间的演化矩阵。"""
        if not self._snapshots:
            return np.array([]), np.array([[]])
        steps = np.array([s.step for s in self._snapshots])
        matrix = np.array([s.dec_values for s in self._snapshots])
        return steps, matrix

    def get_narrative_shares_evolution(self) -> tuple[np.ndarray, np.ndarray]:
        """返回叙事份额的时间演化矩阵。

        Returns:
            (steps, shares_matrix): shares_matrix为(n_snapshots, n_narratives)
        """
        if not self._snapshots:
            return np.array([]), np.array([[]])
        steps = np.array([s.step for s in self._snapshots])
        matrix = np.array([s.narrative_shares for s in self._snapshots])
        return steps, matrix

    def to_results(self, run_id: int = 0, elapsed: float = 0.0,
                   config: 'SimulationConfig' = None) -> dict:
        """将所有数据打包为标准化的结果字典。

        与SimulationEngine.run()的返回格式兼容。
        """
        return {
            'metrics': self.get_metrics_df(),
            'step_stats': self.get_step_stats_df(),
            'snapshots': self._snapshots,
            'config': config or self.config,
            'run_id': run_id,
            'elapsed_seconds': elapsed,
        }

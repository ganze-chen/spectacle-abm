"""
engine.py: 模拟引擎（增强版）
================================
ABM的主循环控制器。

增强特性（阶段四）：
- 集成DataRecorder：结构化数据捕获（时间序列 + Agent快照）
- 指标采样优化：可配置记录间隔，默认每步记录但支持稀疏模式
- 快照间隔：周期性捕获全体Agent状态分布
- 钩子系统：支持在特定时间步注入外部干预
- 完善的结果打包：兼容下游批量分析和可视化
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from typing import Callable, TYPE_CHECKING

from model.human_agent import HumanAgent
from model.platform_actant import PlatformActant
from model.network import SpectacleNetwork
from model.content import ContentPool
from model.interactions import InteractionManager
from model.data_recorder import DataRecorder

if TYPE_CHECKING:
    from config.simulation_config import SimulationConfig


# 钩子函数类型
HookFn = Callable[['SimulationEngine', int, np.random.Generator], None]


class SimulationEngine:
    """ABM模拟引擎：景观概念的计算化重构。

    一个"可运行的理论"（Runnable Theory）的计算载体。

    Usage:
        config = SimulationConfig(alpha_bias=0.5)
        engine = SimulationEngine(config, run_id=0)
        results = engine.run()
        df = results['metrics']
        snapshots = results['snapshots']
    """

    def __init__(self, config: 'SimulationConfig', run_id: int = 0,
                 snapshot_interval: int = 50):
        """
        Args:
            config: 模拟配置
            run_id: 运行ID（种子管理）
            snapshot_interval: Agent快照间隔（每N步拍摄一次）
        """
        self.config = config
        self.run_id = run_id
        self.snapshot_interval = snapshot_interval

        # 种子管理
        from config.simulation_config import SeedManager
        self.rng = SeedManager(config.seed).get_rng(run_id)

        # 模型组件
        self.agents: dict[int, HumanAgent] = {}
        self.platform: PlatformActant | None = None
        self.network: SpectacleNetwork | None = None
        self.content_pool: ContentPool | None = None
        self.interaction_manager: InteractionManager | None = None

        self._initialize_components()

        # 数据记录器
        self.recorder = DataRecorder(config, snapshot_interval=snapshot_interval)

        # 钩子系统
        self._hooks: list[tuple[int | Callable, HookFn]] = []

    def _initialize_components(self) -> None:
        """创建Agent群体、网络、内容池和平台Agent。"""
        cfg = self.config

        # 1. 人类Agent群体
        for i in range(cfg.N):
            self.agents[i] = HumanAgent.create(i, cfg, self.rng)

        # 2. 平台Agent
        self.platform = PlatformActant(alpha=cfg.alpha_bias)

        # 3. 社交网络
        self.network = SpectacleNetwork(cfg, self.rng)

        # 4. 内容池
        self.content_pool = ContentPool(
            max_size=cfg.N * 10,
            decay_window=max(20, cfg.T // 50),
        )

        # 5. 种子内容
        self._seed_initial_content()

        # 6. 交互管理器
        self.interaction_manager = InteractionManager(
            config=cfg,
            agents=self.agents,
            platform=self.platform,
            network=self.network,
            content_pool=self.content_pool,
        )

    def _seed_initial_content(self) -> None:
        """初始化多样性种子内容，避免冷启动。"""
        n_dim = self.config.n_narratives
        for dim in range(n_dim):
            for _ in range(5):
                vec = self.rng.dirichlet(np.ones(n_dim) * 0.5)
                vec[dim] += 1.0
                vec = vec / vec.sum()
                content = self.content_pool.add_content(
                    narrative_vector=vec,
                    producer_id=self.rng.integers(0, self.config.N),
                    current_step=0,
                )
                content.popularity = self.rng.integers(1, 5)

    # ──────────────────────────────────────────
    # 钩子系统
    # ──────────────────────────────────────────

    def add_hook(self, trigger: int | Callable, hook_fn: HookFn) -> None:
        """注册干预钩子。

        Args:
            trigger: int（特定时间步一次性）或 callable（返回bool的周期性判断）
            hook_fn: 签名 (engine, step, rng) -> None
        """
        self._hooks.append((trigger, hook_fn))

    def _execute_hooks(self, step: int) -> None:
        for trigger, hook_fn in self._hooks:
            should_fire = (step == trigger) if isinstance(trigger, int) else trigger(step)
            if should_fire:
                hook_fn(self, step, self.rng)

    # ──────────────────────────────────────────
    # 主循环
    # ──────────────────────────────────────────

    def run(self, verbose: bool = False, progress_interval: int = 100) -> dict:
        """运行完整模拟。

        Returns:
            dict with keys:
                'metrics': DataFrame — 逐步涌现指标 + 分布统计
                'step_stats': DataFrame — 逐步运行统计
                'snapshots': list[AgentSnapshot] — 周期性Agent状态快照
                'config': SimulationConfig
                'run_id': int
                'elapsed_seconds': float
        """
        t_start = time.time()

        # 记录初始状态（step=0）
        m0 = self.recorder.record_step(
            0, self.agents, self.content_pool, self.config
        )
        if verbose:
            self._print_progress(0, m0)

        # ── 主循环 ──
        for step in range(1, self.config.T + 1):
            # 钩子（干预注入）
            self._execute_hooks(step)

            # 执行一个完整时间步
            step_stats = self.interaction_manager.execute_step(step, self.rng)

            # 记录数据（指标 + 可选快照）
            metrics = self.recorder.record_step(
                step, self.agents, self.content_pool, self.config, step_stats
            )

            # 进度报告
            if verbose and step % progress_interval == 0:
                self._print_progress(step, metrics, step_stats)

        elapsed = time.time() - t_start
        if verbose:
            print(f"  [Run {self.run_id}] Done ({elapsed:.1f}s)")

        return self.recorder.to_results(
            run_id=self.run_id,
            elapsed=elapsed,
            config=self.config,
        )

    def _print_progress(self, step: int, metrics: dict,
                        step_stats: dict | None = None) -> None:
        parts = [
            f"  [Run {self.run_id}] T={step}/{self.config.T}",
            f"SMI={metrics['smi']:.3f}",
            f"CHI={metrics['chi']:.3f}",
            f"DESR={metrics['desr']:.3f}",
            f"SDI={metrics['sdi_mean']:.3f}±{metrics['sdi_std']:.3f}",
        ]
        if step_stats:
            parts.append(f"prod={step_stats['n_produced']}")
            parts.append(f"cons={step_stats['n_consumed']}")
        print(" | ".join(parts))

    # ──────────────────────────────────────────
    # 便捷接口
    # ──────────────────────────────────────────

    def get_agent(self, agent_id: int) -> HumanAgent:
        return self.agents[agent_id]

    def get_current_metrics(self) -> dict:
        df = self.recorder.get_metrics_df()
        if len(df) > 0:
            return df.iloc[-1].to_dict()
        return {}


# ══════════════════════════════════════════════════════
# 预定义钩子函数（实验场景用）
# ══════════════════════════════════════════════════════

def aigc_shock_hook(engine: SimulationEngine, step: int,
                    rng: np.random.Generator) -> None:
    """AIGC冲击：大幅降低内容生产成本。

    模拟AI生成内容涌入——将生产概率提升 multiplier 倍。
    核心关切："生产民主化悖论"。
    """
    cfg = engine.config
    new_p = min(1.0, cfg.p_produce * cfg.aigc_production_multiplier)
    engine.config = cfg.derive(p_produce=new_p)
    engine.interaction_manager.config = engine.config


def dec_intervention_hook(engine: SimulationEngine, step: int,
                          rng: np.random.Generator) -> None:
    """直接体验干预：外生性提升部分Agent的DEC。

    模拟"数字排毒"或媒介素养教育。
    核心问题：能否形成"叙事多样性避难所"？
    """
    cfg = engine.config
    n_intervene = max(1, int(cfg.N * cfg.dec_intervention_fraction))
    agent_ids = list(engine.agents.keys())
    selected = rng.choice(agent_ids, size=n_intervene, replace=False)
    for aid in selected:
        agent = engine.agents[aid]
        agent.dec = min(1.0, agent.dec + cfg.dec_intervention_boost)

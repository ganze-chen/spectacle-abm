"""
scenarios.py: 实验场景定义
============================
每个场景封装为 ScenarioSpec，包含：
- 配置（SimulationConfig）
- 钩子列表（干预注入）
- 元数据（名称、描述、理论关切）

四个核心场景：
1. Baseline        — 纯网络拓扑传播，α=0
2. Algorithmic     — α ∈ {0.2, 0.5, 0.8}，测试算法放大效应
3. AIGC Shock      — T=500时生产成本骤降，测试"生产民主化悖论"
4. DEC Intervention— 每100步提升10% Agent的DEC，测试干预可逆性

场景设计原则：
- 场景之间通过参数继承（derive）保持可比性
- 每个场景只改变一个核心自变量，其余参数与基线一致
- 场景二拆分为三个子水平，形成α的剂量-反应曲线
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from config.simulation_config import (
    SimulationConfig,
    baseline_config,
    algorithmic_amplification_config,
    aigc_shock_config,
    dec_intervention_config,
)
from model.engine import SimulationEngine, aigc_shock_hook, dec_intervention_hook


# 钩子注册函数类型: 接收engine实例，注册所需钩子
HookRegistrar = Callable[[SimulationEngine], None]


@dataclass
class ScenarioSpec:
    """实验场景规格。

    Attributes:
        name: 场景标识符（用于文件命名和图表标签）
        label: 可读标签（用于图表图例）
        description: 理论关切的简要描述
        config: 模拟配置
        hook_registrar: 钩子注册函数（在engine初始化后调用）
        color: 可视化颜色
    """
    name: str
    label: str
    description: str
    config: SimulationConfig
    hook_registrar: HookRegistrar | None = None
    color: str = '#333333'

    def create_engine(self, run_id: int = 0,
                      snapshot_interval: int = 50) -> SimulationEngine:
        """创建并配置好钩子的模拟引擎。"""
        engine = SimulationEngine(
            self.config, run_id=run_id,
            snapshot_interval=snapshot_interval,
        )
        if self.hook_registrar is not None:
            self.hook_registrar(engine)
        return engine


# ══════════════════════════════════════════════════════
# 钩子注册函数
# ══════════════════════════════════════════════════════

def _register_aigc_hooks(engine: SimulationEngine) -> None:
    """在AIGC冲击时间步注册一次性钩子。"""
    engine.add_hook(engine.config.aigc_shock_step, aigc_shock_hook)


def _register_dec_hooks(engine: SimulationEngine) -> None:
    """注册周期性DEC干预钩子。"""
    interval = engine.config.dec_intervention_interval
    engine.add_hook(
        lambda step, _iv=interval: step > 0 and step % _iv == 0,
        dec_intervention_hook,
    )


# ══════════════════════════════════════════════════════
# 场景工厂
# ══════════════════════════════════════════════════════

def build_all_scenarios(T: int = 1000, N: int = 200,
                        seed: int = 42, n_runs: int = 30
                        ) -> list[ScenarioSpec]:
    """构建全部实验场景列表。

    Args:
        T: 时间步数
        N: Agent数量
        seed: 基础随机种子
        n_runs: 每场景重复次数（写入config供batch_runner读取）

    Returns:
        7个ScenarioSpec的列表
    """
    common = dict(T=T, N=N, seed=seed, n_runs=n_runs)

    scenarios = []

    # ── 场景一：基线 ──
    scenarios.append(ScenarioSpec(
        name='baseline',
        label='Baseline (α=0)',
        description='纯网络拓扑传播，无算法干预。验证景观垄断是否仅凭认知-注意力机制自发涌现。',
        config=baseline_config(**common),
        color='#3498DB',
    ))

    # ── 场景二：算法放大（三个α水平）──
    for alpha, color in [(0.2, '#F39C12'), (0.5, '#E67E22'), (0.8, '#E74C3C')]:
        scenarios.append(ScenarioSpec(
            name=f'algo_alpha_{alpha:.1f}',
            label=f'Algorithmic (α={alpha})',
            description=f'算法偏向系数α={alpha}，测试中介者强度对景观垄断的加速效应。',
            config=algorithmic_amplification_config(alpha, **common),
            color=color,
        ))

    # ── 场景三：AIGC冲击 ──
    scenarios.append(ScenarioSpec(
        name='aigc_shock',
        label='AIGC Shock (T=500)',
        description='T=500时AI生成内容涌入(生产概率×4)。'
                    '核心关切："生产民主化悖论"——内容泛滥是否加速而非缓解垄断？',
        config=aigc_shock_config(**common),
        hook_registrar=_register_aigc_hooks,
        color='#9B59B6',
    ))

    # ── 场景四：直接体验干预 ──
    scenarios.append(ScenarioSpec(
        name='dec_intervention',
        label='DEC Intervention',
        description='每100步随机提升10% Agent的DEC。'
                    '测试外生性干预（数字排毒/媒介素养）能否逆转景观垄断。',
        config=dec_intervention_config(**common),
        hook_registrar=_register_dec_hooks,
        color='#2ECC71',
    ))

    return scenarios


def build_scenario_by_name(name: str, **kwargs) -> ScenarioSpec:
    """按名称检索单个场景。"""
    for s in build_all_scenarios(**kwargs):
        if s.name == name:
            return s
    raise ValueError(f"Unknown scenario: {name}. "
                     f"Available: {[s.name for s in build_all_scenarios()]}")


def get_scenario_names() -> list[str]:
    """返回所有场景名称。"""
    return [s.name for s in build_all_scenarios()]

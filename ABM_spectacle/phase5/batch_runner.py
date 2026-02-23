"""
batch_runner.py: 批量实验运行器
=================================
负责并行执行多次模拟运行，聚合结果，并序列化输出。

核心能力：
- joblib 并行执行（多进程）
- 每场景 ≥30 次独立运行（不同random seed）
- 跨运行聚合：每个时间步的 mean / std / 95% CI
- 结果序列化：pickle（完整对象）+ CSV（汇总表）
- 进度追踪与估时

数据输出结构（每个场景）：
  output_dir/
    {scenario_name}/
      aggregated_metrics.csv     — 跨运行聚合指标（mean/std/ci）
      run_{i}_metrics.csv        — 单次运行的完整指标
      summary.json               — 场景摘要（配置 + 终态统计）
"""

from __future__ import annotations

import os
import json
import time
import pickle
import numpy as np
import pandas as pd
from dataclasses import asdict
from typing import Optional

from experiments.scenarios import ScenarioSpec


# ══════════════════════════════════════════════════════
# 单次运行工作函数（必须为顶层函数以支持joblib序列化）
# ══════════════════════════════════════════════════════

def _run_single(scenario: ScenarioSpec, run_id: int,
                snapshot_interval: int = 100) -> dict:
    """执行单次模拟运行。

    Args:
        scenario: 场景规格
        run_id: 运行ID（决定随机种子）
        snapshot_interval: Agent快照间隔

    Returns:
        结果字典（与 SimulationEngine.run() 兼容）
    """
    engine = scenario.create_engine(
        run_id=run_id,
        snapshot_interval=snapshot_interval,
    )
    result = engine.run(verbose=False)
    # 清除快照中的大型numpy数组以减少内存，仅保留metrics
    # （快照仅在需要单次深度分析时保留）
    result.pop('snapshots', None)
    return result


# ══════════════════════════════════════════════════════
# 跨运行聚合
# ══════════════════════════════════════════════════════

def aggregate_metrics(run_results: list[dict],
                      ci_level: float = 0.95) -> pd.DataFrame:
    """将多次运行的指标聚合为 mean / std / CI。

    Args:
        run_results: 单次运行结果列表（每个含 'metrics' DataFrame）
        ci_level: 置信区间水平（默认95%）

    Returns:
        DataFrame，每行对应一个时间步，列包含：
        - step
        - {metric}_mean, {metric}_std, {metric}_lo, {metric}_hi
          对所有数值指标
    """
    dfs = [r['metrics'] for r in run_results]
    n_runs = len(dfs)

    # 确保所有运行的步数一致
    ref_steps = dfs[0]['step'].values
    for df in dfs[1:]:
        assert np.array_equal(df['step'].values, ref_steps), \
            "所有运行必须有相同的时间步数"

    # 识别数值列（排除step）
    numeric_cols = [c for c in dfs[0].columns
                    if c != 'step' and np.issubdtype(dfs[0][c].dtype, np.number)]

    # Z值
    from scipy import stats as sp_stats
    z = sp_stats.norm.ppf((1 + ci_level) / 2)

    rows = []
    for i in range(len(ref_steps)):
        row = {'step': int(ref_steps[i])}
        for col in numeric_cols:
            values = np.array([df[col].iloc[i] for df in dfs])
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if n_runs > 1 else 0.0
            se = std / np.sqrt(n_runs)
            row[f'{col}_mean'] = mean
            row[f'{col}_std'] = std
            row[f'{col}_lo'] = mean - z * se
            row[f'{col}_hi'] = mean + z * se
        rows.append(row)

    return pd.DataFrame(rows)


def compute_scenario_summary(scenario: ScenarioSpec,
                             agg_df: pd.DataFrame,
                             run_results: list[dict]) -> dict:
    """计算场景的汇总统计。"""
    last = agg_df.iloc[-1]
    first = agg_df.iloc[0]

    # SMI onset：每次运行的onset步，取中位数
    from model.metrics import detect_smi_monopoly_onset
    onsets = []
    for r in run_results:
        onset = detect_smi_monopoly_onset(r['metrics']['smi'].values, 0.25)
        if onset >= 0:
            onsets.append(onset)

    summary = {
        'scenario_name': scenario.name,
        'scenario_label': scenario.label,
        'n_runs': len(run_results),
        'T': int(scenario.config.T),
        'N': int(scenario.config.N),
        'alpha': float(scenario.config.alpha_bias),
        # 终态核心指标
        'smi_final_mean': float(last.get('smi_mean', 0)),
        'smi_final_std': float(last.get('smi_std', 0)),
        'chi_final_mean': float(last.get('chi_mean', 0)),
        'desr_final_mean': float(last.get('desr_mean', 0)),
        'sdi_final_mean': float(last.get('sdi_mean_mean', 0)),
        'dec_final_mean': float(last.get('dec_mean_mean', 0)),
        'entropy_final_mean': float(last.get('narrative_entropy_mean', 0)),
        # SMI onset
        'smi_onset_median': int(np.median(onsets)) if onsets else -1,
        'smi_onset_mean': float(np.mean(onsets)) if onsets else -1,
        'smi_onset_std': float(np.std(onsets)) if len(onsets) > 1 else 0,
        'smi_onset_count': len(onsets),
        # 运行时间
        'mean_elapsed_s': float(np.mean([r['elapsed_seconds'] for r in run_results])),
        'total_elapsed_s': float(sum(r['elapsed_seconds'] for r in run_results)),
    }
    return summary


# ══════════════════════════════════════════════════════
# 批量运行器
# ══════════════════════════════════════════════════════

class BatchRunner:
    """批量实验运行器。

    Usage:
        runner = BatchRunner(output_dir='output/experiments')
        scenarios = build_all_scenarios(T=1000, N=200, n_runs=30)
        results = runner.run_all(scenarios, n_jobs=4)
    """

    def __init__(self, output_dir: str = 'output/experiments',
                 snapshot_interval: int = 100):
        self.output_dir = output_dir
        self.snapshot_interval = snapshot_interval

    def run_scenario(self, scenario: ScenarioSpec,
                     n_runs: int | None = None,
                     n_jobs: int = 1,
                     verbose: bool = True) -> dict:
        """运行单个场景的全部重复实验。

        Args:
            scenario: 场景规格
            n_runs: 运行次数（默认从config读取）
            n_jobs: 并行工作进程数（1=串行）
            verbose: 是否打印进度

        Returns:
            dict with 'run_results', 'aggregated', 'summary'
        """
        if n_runs is None:
            n_runs = scenario.config.n_runs

        if verbose:
            print(f"\n{'─'*50}")
            print(f"  场景: {scenario.label}")
            print(f"  运行: {n_runs} runs × T={scenario.config.T} "
                  f"(N={scenario.config.N}, α={scenario.config.alpha_bias})")
            print(f"  并行: {n_jobs} jobs")
            print(f"{'─'*50}")

        t0 = time.time()

        if n_jobs == 1:
            # 串行执行（调试友好）
            run_results = []
            for i in range(n_runs):
                r = _run_single(scenario, run_id=i,
                                snapshot_interval=self.snapshot_interval)
                run_results.append(r)
                if verbose and (i + 1) % max(1, n_runs // 5) == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / (i + 1) * (n_runs - i - 1)
                    print(f"    [{i+1}/{n_runs}] "
                          f"elapsed={elapsed:.0f}s, ETA={eta:.0f}s")
        else:
            # 并行执行
            from joblib import Parallel, delayed
            # 在当前仓库结构下优先使用线程并行，避免多进程反序列化导入路径问题
            run_results = Parallel(n_jobs=n_jobs, verbose=0, prefer='threads')(
                delayed(_run_single)(scenario, run_id=i,
                                     snapshot_interval=self.snapshot_interval)
                for i in range(n_runs)
            )

        total_time = time.time() - t0

        # 聚合
        agg_df = aggregate_metrics(run_results)
        summary = compute_scenario_summary(scenario, agg_df, run_results)
        summary['wall_clock_s'] = total_time

        if verbose:
            print(f"  完成: {total_time:.1f}s "
                  f"({total_time/n_runs:.1f}s/run)")
            print(f"  SMI终态: {summary['smi_final_mean']:.3f}"
                  f"±{summary['smi_final_std']:.3f}")
            print(f"  SMI onset中位数: T={summary['smi_onset_median']}")

        return {
            'scenario': scenario,
            'run_results': run_results,
            'aggregated': agg_df,
            'summary': summary,
        }

    def run_all(self, scenarios: list[ScenarioSpec],
                n_jobs: int = 1,
                verbose: bool = True) -> dict[str, dict]:
        """运行所有场景。

        Returns:
            {scenario_name: result_dict} 字典
        """
        all_results = {}
        total_t0 = time.time()

        for si, scenario in enumerate(scenarios):
            if verbose:
                print(f"\n{'═'*60}")
                print(f"  [{si+1}/{len(scenarios)}] {scenario.label}")
                print(f"{'═'*60}")

            result = self.run_scenario(scenario, n_jobs=n_jobs, verbose=verbose)
            all_results[scenario.name] = result

        total_time = time.time() - total_t0
        if verbose:
            print(f"\n{'█'*60}")
            print(f"  全部场景完成: {total_time:.0f}s")
            print(f"{'█'*60}")

        return all_results

    # ──────────────────────────────────────────
    # 序列化输出
    # ──────────────────────────────────────────

    def save_results(self, all_results: dict[str, dict]) -> str:
        """将全部实验结果保存到磁盘。

        输出结构:
          output_dir/
            cross_scenario_summary.csv
            {scenario_name}/
              aggregated_metrics.csv
              summary.json
              run_{i}_metrics.csv  (每次运行)

        Returns:
            输出目录路径
        """
        os.makedirs(self.output_dir, exist_ok=True)

        summaries = []

        for name, result in all_results.items():
            scenario_dir = os.path.join(self.output_dir, name)
            os.makedirs(scenario_dir, exist_ok=True)

            # 聚合指标
            result['aggregated'].to_csv(
                os.path.join(scenario_dir, 'aggregated_metrics.csv'),
                index=False,
            )

            # 摘要
            summary = result['summary']
            summaries.append(summary)
            with open(os.path.join(scenario_dir, 'summary.json'), 'w') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

            # 各运行的指标（可选，仅保存前5次以节省空间）
            for i, r in enumerate(result['run_results'][:5]):
                r['metrics'].to_csv(
                    os.path.join(scenario_dir, f'run_{i}_metrics.csv'),
                    index=False,
                )

        # 跨场景汇总表
        summary_df = pd.DataFrame(summaries)
        summary_df.to_csv(
            os.path.join(self.output_dir, 'cross_scenario_summary.csv'),
            index=False,
        )

        return self.output_dir

    def save_pickle(self, all_results: dict[str, dict],
                    filename: str = 'all_results.pkl') -> str:
        """保存完整结果为pickle（含DataFrame和summary，不含大型快照）。"""
        path = os.path.join(self.output_dir, filename)
        os.makedirs(self.output_dir, exist_ok=True)

        # 构建可序列化版本（排除config对象，用dict替代）
        serializable = {}
        for name, result in all_results.items():
            serializable[name] = {
                'aggregated': result['aggregated'],
                'summary': result['summary'],
                'run_metrics': [r['metrics'] for r in result['run_results']],
            }

        with open(path, 'wb') as f:
            pickle.dump(serializable, f)

        return path

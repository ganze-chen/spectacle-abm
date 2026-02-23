"""
阶段五 验证脚本
====================
运行全部7个实验场景（缩减规模），验证：
1. 场景定义与钩子注册
2. 批量运行器（串行模式 + 跨运行聚合）
3. 结果序列化（CSV + JSON + pickle）
4. 跨场景对比可视化
5. 统计汇总表
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from experiments.scenarios import build_all_scenarios, ScenarioSpec
from experiments.batch_runner import BatchRunner


# ── 缩减参数（验证用）──
TEST_T = 300
TEST_N = 150
TEST_RUNS = 5
TEST_SEED = 42


def run_all_scenarios():
    """运行全部场景。"""
    print("=" * 60)
    print(f"构建场景: T={TEST_T}, N={TEST_N}, n_runs={TEST_RUNS}")
    print("=" * 60)

    scenarios = build_all_scenarios(
        T=TEST_T, N=TEST_N, seed=TEST_SEED, n_runs=TEST_RUNS,
    )

    print(f"  共 {len(scenarios)} 个场景:")
    for s in scenarios:
        hook_label = "有钩子" if s.hook_registrar else "无钩子"
        print(f"    [{s.name}] α={s.config.alpha_bias} ({hook_label})")

    runner = BatchRunner(
        output_dir='/home/claude/spectacle_abm/output/phase5_experiments',
        snapshot_interval=100,
    )

    all_results = runner.run_all(scenarios, n_jobs=1, verbose=True)

    # 验证结果结构
    for name, result in all_results.items():
        agg = result['aggregated']
        assert 'step' in agg.columns
        assert 'smi_mean' in agg.columns
        assert 'smi_lo' in agg.columns
        assert len(result['run_results']) == TEST_RUNS
        assert 'summary' in result

    print("\n  结果结构验证 ✓")
    return scenarios, all_results, runner


def save_and_verify(runner, all_results):
    """序列化与验证。"""
    print("\n" + "=" * 60)
    print("序列化验证")
    print("=" * 60)

    # CSV + JSON
    out_dir = runner.save_results(all_results)
    print(f"  CSV/JSON输出: {out_dir}")

    # 验证文件存在
    assert os.path.exists(os.path.join(out_dir, 'cross_scenario_summary.csv'))
    for name in all_results:
        sdir = os.path.join(out_dir, name)
        assert os.path.exists(os.path.join(sdir, 'aggregated_metrics.csv'))
        assert os.path.exists(os.path.join(sdir, 'summary.json'))
    print("  文件完整性 ✓")

    # Pickle
    pkl_path = runner.save_pickle(all_results)
    print(f"  Pickle: {pkl_path}")

    # 加载并验证
    import pickle
    with open(pkl_path, 'rb') as f:
        loaded = pickle.load(f)
    assert set(loaded.keys()) == set(all_results.keys())
    print("  Pickle可恢复 ✓")

    # 打印汇总表
    summary_df = pd.read_csv(os.path.join(out_dir, 'cross_scenario_summary.csv'))
    print(f"\n  跨场景汇总表 ({len(summary_df)} scenarios):")
    cols = ['scenario_name', 'alpha', 'smi_final_mean', 'smi_final_std',
            'chi_final_mean', 'desr_final_mean', 'smi_onset_median',
            'entropy_final_mean', 'mean_elapsed_s']
    display_cols = [c for c in cols if c in summary_df.columns]
    print(summary_df[display_cols].to_string(index=False))
    print()

    return summary_df


def create_phase5_figure(scenarios, all_results):
    """生成阶段五跨场景对比图表。"""
    fig = plt.figure(figsize=(20, 20))
    fig.suptitle(f'Phase 5: Cross-Scenario Comparison '
                 f'({TEST_RUNS} runs × T={TEST_T}, N={TEST_N})',
                 fontsize=14, fontweight='bold', y=0.995)
    gs = GridSpec(4, 3, figure=fig, hspace=0.38, wspace=0.3)

    # 收集场景数据
    scenario_map = {s.name: s for s in scenarios}

    def _plot_metric_comparison(ax, metric_key, title, ylabel,
                                threshold=None, ylim=None):
        """在指定subplot上绘制所有场景的某个指标对比（mean ± CI）。"""
        for name, result in all_results.items():
            s = scenario_map[name]
            agg = result['aggregated']
            steps = agg['step']
            mean_col = f'{metric_key}_mean'
            lo_col = f'{metric_key}_lo'
            hi_col = f'{metric_key}_hi'

            if mean_col not in agg.columns:
                continue

            ax.plot(steps, agg[mean_col], color=s.color, lw=1.3,
                    label=s.label, alpha=0.9)
            ax.fill_between(steps, agg[lo_col], agg[hi_col],
                            color=s.color, alpha=0.08)

        if threshold is not None:
            ax.axhline(threshold, color='gray', ls=':', alpha=0.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Time Step')
        if ylim is not None:
            ax.set_ylim(ylim)

    # ── Row 1: Core metrics ──
    ax = fig.add_subplot(gs[0, 0])
    _plot_metric_comparison(ax, 'smi', 'SMI (Spectacle Monopoly Index)',
                            'SMI', threshold=0.25, ylim=(-0.02, 1.05))
    ax.legend(fontsize=6, loc='lower right', ncol=2)

    ax = fig.add_subplot(gs[0, 1])
    _plot_metric_comparison(ax, 'chi', 'CHI (Cognitive Homogenization)',
                            'CHI')

    ax = fig.add_subplot(gs[0, 2])
    _plot_metric_comparison(ax, 'desr', 'DESR (Direct Exp. Survival)',
                            'DESR', ylim=(-0.02, 1.05))

    # ── Row 2: Agent states ──
    ax = fig.add_subplot(gs[1, 0])
    _plot_metric_comparison(ax, 'sdi_mean', 'Mean SDI',
                            'SDI', ylim=(0, 1))

    ax = fig.add_subplot(gs[1, 1])
    _plot_metric_comparison(ax, 'dec_mean', 'Mean DEC',
                            'DEC', ylim=(0, 1))

    ax = fig.add_subplot(gs[1, 2])
    _plot_metric_comparison(ax, 'narrative_entropy',
                            'Narrative Entropy (Shannon)',
                            'H / H_max', ylim=(-0.02, 1.05))

    # ── Row 3: Critical decay + HHI + pool ──
    ax = fig.add_subplot(gs[2, 0])
    _plot_metric_comparison(ax, 'mean_theta', 'Critical Decay Curve',
                            'Mean θ')

    ax = fig.add_subplot(gs[2, 1])
    _plot_metric_comparison(ax, 'hhi_raw', 'Raw HHI',
                            'HHI', threshold=0.25)

    # SMI onset bar chart
    ax = fig.add_subplot(gs[2, 2])
    names = []
    onsets = []
    colors = []
    for name, result in all_results.items():
        s = scenario_map[name]
        onset = result['summary']['smi_onset_median']
        if onset >= 0:
            names.append(s.label)
            onsets.append(onset)
            colors.append(s.color)
    if names:
        bars = ax.barh(range(len(names)), onsets, color=colors, alpha=0.8,
                       edgecolor='white')
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel('Time Step')
        ax.set_title('SMI Monopoly Onset (median)', fontsize=11)
        # 标注数值
        for bar, val in zip(bars, onsets):
            ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                    f'T={val}', va='center', fontsize=8)

    # ── Row 4: Focused comparisons ──

    # AIGC冲击前后对比
    ax = fig.add_subplot(gs[3, 0])
    aigc_key = 'aigc_shock'
    algo_key = 'algo_alpha_0.5'
    if aigc_key in all_results and algo_key in all_results:
        for key, ls in [(algo_key, '-'), (aigc_key, '--')]:
            s = scenario_map[key]
            agg = all_results[key]['aggregated']
            ax.plot(agg['step'], agg['smi_mean'], color=s.color,
                    lw=1.5, ls=ls, label=s.label)
            ax.fill_between(agg['step'], agg['smi_lo'], agg['smi_hi'],
                            color=s.color, alpha=0.08)
        shock_step = scenarios[0].config.aigc_shock_step
        if shock_step <= TEST_T:
            ax.axvline(shock_step, color='purple', ls=':', alpha=0.5,
                       label=f'AIGC Shock T={shock_step}')
        ax.set_title('AIGC Shock vs Algo α=0.5', fontsize=11)
        ax.set_ylabel('SMI')
        ax.set_xlabel('Time Step')
        ax.legend(fontsize=8)

    # DEC干预效果
    ax = fig.add_subplot(gs[3, 1])
    dec_key = 'dec_intervention'
    if dec_key in all_results and algo_key in all_results:
        for key, ls in [(algo_key, '-'), (dec_key, '--')]:
            s = scenario_map[key]
            agg = all_results[key]['aggregated']
            ax.plot(agg['step'], agg['desr_mean'], color=s.color,
                    lw=1.5, ls=ls, label=s.label)
            ax.fill_between(agg['step'], agg['desr_lo'], agg['desr_hi'],
                            color=s.color, alpha=0.08)
        ax.set_title('DEC Intervention Effect on DESR', fontsize=11)
        ax.set_ylabel('DESR')
        ax.set_xlabel('Time Step')
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=8)

    # α dose-response: final SMI vs α
    ax = fig.add_subplot(gs[3, 2])
    alphas_plot = []
    smi_means = []
    smi_stds = []
    clrs = []
    for name, result in all_results.items():
        s = scenario_map[name]
        # Only pure algorithmic scenarios + baseline
        if name.startswith('algo_alpha_') or name == 'baseline':
            alphas_plot.append(s.config.alpha_bias)
            smi_means.append(result['summary']['smi_final_mean'])
            smi_stds.append(result['summary']['smi_final_std'])
            clrs.append(s.color)
    if alphas_plot:
        order = np.argsort(alphas_plot)
        alphas_sorted = [alphas_plot[i] for i in order]
        means_sorted = [smi_means[i] for i in order]
        stds_sorted = [smi_stds[i] for i in order]
        clrs_sorted = [clrs[i] for i in order]
        ax.errorbar(alphas_sorted, means_sorted, yerr=stds_sorted,
                    fmt='o-', color='#E74C3C', markersize=8, capsize=5,
                    linewidth=2, elinewidth=1.5)
        for a, m, c in zip(alphas_sorted, means_sorted, clrs_sorted):
            ax.scatter([a], [m], color=c, s=80, zorder=5)
        ax.set_title('α Dose-Response: Final SMI', fontsize=11)
        ax.set_xlabel('α (Algorithmic Bias)')
        ax.set_ylabel('SMI (final, mean ± std)')
        ax.set_xlim(-0.05, 0.95)

    output_path = '/home/claude/spectacle_abm/output/phase5_verification.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ 验证图表: {output_path}")
    return output_path


def main():
    print("\n" + "█" * 60)
    print("  景观概念的计算化重构 ABM — 阶段五 验证")
    print("  四组实验场景 × 批量运行 × 跨场景对比")
    print("█" * 60)

    # 1. 运行全部场景
    scenarios, all_results, runner = run_all_scenarios()

    # 2. 序列化与验证
    summary_df = save_and_verify(runner, all_results)

    # 3. 可视化
    fig_path = create_phase5_figure(scenarios, all_results)

    # ── 最终摘要 ──
    print("\n" + "=" * 60)
    print("✅ 阶段五 全部验证通过")
    print("=" * 60)

    print("\n已验证组件:")
    print("  ✓ ScenarioSpec（场景定义 + 钩子注册）")
    print("  ✓ 7个场景全部成功运行:")
    for name, result in all_results.items():
        s = result['summary']
        print(f"      {name}: SMI={s['smi_final_mean']:.3f}±{s['smi_final_std']:.3f}"
              f" | onset={s['smi_onset_median']}")
    print(f"  ✓ BatchRunner（串行 + 跨运行聚合 + 95% CI）")
    print(f"  ✓ 序列化（CSV + JSON + pickle）")
    print(f"  ✓ 跨场景对比可视化")
    print(f"\n验证图表: {fig_path}")
    print(f"实验数据: {runner.output_dir}/")


if __name__ == '__main__':
    main()

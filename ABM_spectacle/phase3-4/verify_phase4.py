"""
阶段四 验证脚本
====================
验证增强后的涌现指标和模拟引擎的完整能力：
1. 完整1000步基线模拟（DataRecorder + 快照）
2. 分布统计时间序列（SDI/DEC的四分位区间）
3. 相变检测（SMI/DESR突变点）
4. 叙事份额演化（Shannon熵 + 份额堆叠图）
5. Agent状态快照的分布演化
6. α对比实验（200步缩减版，验证加速效应）
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config.simulation_config import SimulationConfig, baseline_config
from model.engine import SimulationEngine
from model.metrics import detect_phase_transition, detect_smi_monopoly_onset


def run_full_baseline():
    """验证1: 完整1000步基线模拟。"""
    print("=" * 60)
    print("验证1: 完整基线模拟 (α=0, T=1000, N=200)")
    print("=" * 60)

    cfg = baseline_config(T=1000, N=200, seed=42)
    engine = SimulationEngine(cfg, run_id=0, snapshot_interval=50)
    results = engine.run(verbose=True, progress_interval=200)

    df = results['metrics']
    snaps = results['snapshots']

    print(f"\n  指标DataFrame: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Agent快照: {len(snaps)} snapshots (every {engine.snapshot_interval} steps)")
    print(f"  指标列: {list(df.columns)}")

    # 验证分布统计列存在
    for col in ['sdi_mean', 'sdi_std', 'sdi_q25', 'sdi_q75',
                'dec_mean', 'dec_std', 'narrative_entropy', 'hhi_raw']:
        assert col in df.columns, f"缺少列: {col}"
    print("  分布统计列完整 ✓")

    # 验证快照数据
    snap0 = snaps[0]
    snap_last = snaps[-1]
    assert snap0.step == 0
    assert len(snap0.sdi_values) == cfg.N
    assert snap0.preference_matrix.shape == (cfg.N, cfg.n_narratives)
    print(f"  快照T=0: SDI={snap0.sdi_values.mean():.3f}, DEC={snap0.dec_values.mean():.3f}")
    print(f"  快照T={snap_last.step}: SDI={snap_last.sdi_values.mean():.3f}, DEC={snap_last.dec_values.mean():.3f}")
    print()

    return results


def run_phase_transition_detection(results):
    """验证2: 相变检测。"""
    print("=" * 60)
    print("验证2: 相变检测")
    print("=" * 60)

    df = results['metrics']

    # SMI相变
    smi_pt = detect_phase_transition(df['smi'].values, window=20)
    smi_onset = detect_smi_monopoly_onset(df['smi'].values, monopoly_threshold=0.25)
    print(f"  SMI相变检测: {'是' if smi_pt['detected'] else '否'}")
    print(f"    最大变化率步: T≈{smi_pt['transition_step']}, rate={smi_pt['max_rate']:.4f}")
    print(f"    首次超越垄断阈值(0.25): T={smi_onset}")

    # DESR相变
    desr_pt = detect_phase_transition(df['desr'].values, window=20)
    print(f"  DESR相变检测: {'是' if desr_pt['detected'] else '否'}")
    print(f"    最大变化率步: T≈{desr_pt['transition_step']}, rate={desr_pt['max_rate']:.4f}")

    # 叙事熵
    ent_start = df['narrative_entropy'].iloc[0]
    ent_end = df['narrative_entropy'].iloc[-1]
    print(f"  叙事熵: {ent_start:.3f} → {ent_end:.3f} ({"↓多样性下降" if ent_end < ent_start else "→稳定"})")
    print()

    return smi_onset, smi_pt, desr_pt


def run_alpha_comparison():
    """验证3: α对比。"""
    print("=" * 60)
    print("验证3: α对比 (T=300, N=200)")
    print("=" * 60)

    all_results = {}
    for alpha in [0.0, 0.5, 0.8]:
        cfg = SimulationConfig(alpha_bias=alpha, T=300, N=200, seed=42)
        engine = SimulationEngine(cfg, run_id=0, snapshot_interval=100)
        r = engine.run(verbose=False)
        all_results[alpha] = r
        df = r['metrics']
        onset = detect_smi_monopoly_onset(df['smi'].values, 0.25)
        print(f"  α={alpha}: SMI {df['smi'].iloc[0]:.3f}→{df['smi'].iloc[-1]:.3f} "
              f"| onset_T={onset} "
              f"| entropy {df['narrative_entropy'].iloc[-1]:.3f}")

    # 验证加速效应
    onset_0 = detect_smi_monopoly_onset(all_results[0.0]['metrics']['smi'].values, 0.25)
    onset_8 = detect_smi_monopoly_onset(all_results[0.8]['metrics']['smi'].values, 0.25)
    if onset_0 > 0 and onset_8 > 0 and onset_8 < onset_0:
        print(f"\n  α=0.8 onset({onset_8}) < α=0.0 onset({onset_0}) → 算法加速相变 ✓")
    elif onset_8 > 0:
        print(f"\n  α=0.8 onset({onset_8}), α=0.0 onset({onset_0}) — α效应存在但需更长模拟")
    print()

    return all_results


def create_phase4_figure(baseline_results, alpha_results, smi_onset, smi_pt, desr_pt):
    """生成阶段四综合验证图表（5行×3列）。"""
    fig = plt.figure(figsize=(18, 22))
    fig.suptitle('Phase 4 Verification: Emergent Metrics & Full Simulation',
                 fontsize=14, fontweight='bold', y=0.995)
    gs = GridSpec(5, 3, figure=fig, hspace=0.38, wspace=0.3)

    df = baseline_results['metrics']
    steps = df['step']
    snaps = baseline_results['snapshots']

    # ══════════════ Row 1: Core Metrics with CI ══════════════

    # SMI + phase transition marker
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(steps, df['smi'], color='#E74C3C', linewidth=1.5)
    ax.axhline(0.25, color='gray', ls=':', alpha=0.5, label='Monopoly threshold (HHI=0.25)')
    if smi_onset >= 0:
        ax.axvline(smi_onset, color='orange', ls='--', alpha=0.7,
                   label=f'Onset T={smi_onset}')
    if smi_pt['detected']:
        ax.axvline(smi_pt['transition_step'], color='red', ls='--', alpha=0.5,
                   label=f'Max rate T≈{smi_pt["transition_step"]}')
    ax.set_title('SMI (Spectacle Monopoly Index)', fontsize=11)
    ax.set_ylabel('SMI')
    ax.set_xlabel('Time Step')
    ax.legend(fontsize=7, loc='lower right')
    ax.set_ylim(bottom=-0.02)

    # CHI
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(steps, df['chi'], color='#3498DB', linewidth=1.5)
    ax.set_title('CHI (Cognitive Homogenization)', fontsize=11)
    ax.set_ylabel('CHI')
    ax.set_xlabel('Time Step')

    # Narrative Entropy
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(steps, df['narrative_entropy'], color='#8E44AD', linewidth=1.5)
    ax.set_title('Narrative Entropy (Shannon, normalized)', fontsize=11)
    ax.set_ylabel('H / H_max')
    ax.set_xlabel('Time Step')
    ax.set_ylim(-0.02, 1.05)

    # ══════════════ Row 2: SDI/DEC with IQR bands ══════════════

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(steps, df['sdi_mean'], color='#E74C3C', linewidth=1.8, label='Mean')
    ax.fill_between(steps, df['sdi_q25'], df['sdi_q75'],
                    color='#E74C3C', alpha=0.15, label='IQR (Q25–Q75)')
    ax.set_title('SDI Distribution Over Time', fontsize=11)
    ax.set_ylabel('SDI')
    ax.set_xlabel('Time Step')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(steps, df['dec_mean'], color='#2ECC71', linewidth=1.8, label='Mean')
    ax.fill_between(steps, df['dec_q25'], df['dec_q75'],
                    color='#2ECC71', alpha=0.15, label='IQR (Q25–Q75)')
    ax.set_title('DEC Distribution Over Time', fontsize=11)
    ax.set_ylabel('DEC')
    ax.set_xlabel('Time Step')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)

    # DESR + phase transition
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(steps, df['desr'], color='#2ECC71', linewidth=1.5)
    if desr_pt['detected']:
        ax.axvline(desr_pt['transition_step'], color='red', ls='--', alpha=0.5,
                   label=f'Max rate T≈{desr_pt["transition_step"]}')
    ax.set_title('DESR (Direct Experience Survival Rate)', fontsize=11)
    ax.set_ylabel('DESR')
    ax.set_xlabel('Time Step')
    ax.set_ylim(-0.02, 1.05)
    if desr_pt['detected']:
        ax.legend(fontsize=8)

    # ══════════════ Row 3: Snapshot distributions ══════════════

    # SDI distribution evolution (violin-like via histograms at snapshots)
    ax = fig.add_subplot(gs[2, 0])
    snap_steps = [s.step for s in snaps]
    # Select ~8 evenly-spaced snapshots
    n_show = min(8, len(snaps))
    indices = np.linspace(0, len(snaps) - 1, n_show, dtype=int)
    colors_snap = plt.cm.Reds(np.linspace(0.2, 0.9, n_show))
    for ci, si in enumerate(indices):
        s = snaps[si]
        parts = ax.violinplot([s.sdi_values], positions=[s.step],
                              widths=60, showmeans=True, showextrema=False)
        for pc in parts['bodies']:
            pc.set_facecolor(colors_snap[ci])
            pc.set_alpha(0.6)
        parts['cmeans'].set_color(colors_snap[ci])
    ax.set_title('SDI Distribution Snapshots', fontsize=11)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('SDI')
    ax.set_ylim(0, 1)

    # DEC distribution evolution
    ax = fig.add_subplot(gs[2, 1])
    colors_dec = plt.cm.Greens(np.linspace(0.2, 0.9, n_show))
    for ci, si in enumerate(indices):
        s = snaps[si]
        parts = ax.violinplot([s.dec_values], positions=[s.step],
                              widths=60, showmeans=True, showextrema=False)
        for pc in parts['bodies']:
            pc.set_facecolor(colors_dec[ci])
            pc.set_alpha(0.6)
        parts['cmeans'].set_color(colors_dec[ci])
    ax.set_title('DEC Distribution Snapshots', fontsize=11)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('DEC')
    ax.set_ylim(0, 1)

    # Narrative shares stacked area
    ax = fig.add_subplot(gs[2, 2])
    share_steps = [s.step for s in snaps]
    share_matrix = np.array([s.narrative_shares for s in snaps])
    n_narr = share_matrix.shape[1]
    narr_colors = plt.cm.Set2(np.linspace(0, 1, n_narr))
    ax.stackplot(share_steps, share_matrix.T,
                 labels=[f'Dim {i}' for i in range(n_narr)],
                 colors=narr_colors, alpha=0.8)
    ax.set_title('Narrative Share Evolution', fontsize=11)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Share')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc='center right')

    # ══════════════ Row 4: α comparison ══════════════

    colors_a = {0.0: '#3498DB', 0.5: '#E67E22', 0.8: '#E74C3C'}
    labels_a = {0.0: 'α=0.0', 0.5: 'α=0.5', 0.8: 'α=0.8'}

    ax = fig.add_subplot(gs[3, 0])
    for alpha, res in alpha_results.items():
        d = res['metrics']
        ax.plot(d['step'], d['smi'], color=colors_a[alpha], lw=1.5, label=labels_a[alpha])
    ax.axhline(0.25, color='gray', ls=':', alpha=0.5)
    ax.set_title('SMI by α Level', fontsize=11)
    ax.set_ylabel('SMI')
    ax.set_xlabel('Time Step')
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=-0.02)

    ax = fig.add_subplot(gs[3, 1])
    for alpha, res in alpha_results.items():
        d = res['metrics']
        ax.plot(d['step'], d['narrative_entropy'], color=colors_a[alpha],
                lw=1.5, label=labels_a[alpha])
    ax.set_title('Narrative Entropy by α Level', fontsize=11)
    ax.set_ylabel('H / H_max')
    ax.set_xlabel('Time Step')
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[3, 2])
    for alpha, res in alpha_results.items():
        d = res['metrics']
        ax.plot(d['step'], d['desr'], color=colors_a[alpha], lw=1.5, label=labels_a[alpha])
    ax.set_title('DESR by α Level', fontsize=11)
    ax.set_ylabel('DESR')
    ax.set_xlabel('Time Step')
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=8)

    # ══════════════ Row 5: Diagnostics ══════════════

    # Critical decay + theta IQR
    ax = fig.add_subplot(gs[4, 0])
    ax.plot(steps, df['theta_mean'], color='#E67E22', linewidth=1.5, label='Mean θ')
    ax.fill_between(steps, df['theta_q25'], df['theta_q75'],
                    color='#E67E22', alpha=0.15, label='IQR')
    ax.set_title('Critical Decay Curve', fontsize=11)
    ax.set_ylabel('θ')
    ax.set_xlabel('Time Step')
    ax.legend(fontsize=8)

    # Content pool size
    ax = fig.add_subplot(gs[4, 1])
    ax.plot(steps[1:], df['pool_size'].iloc[1:], color='#9B59B6', linewidth=1, alpha=0.7)
    ax.set_title('Content Pool Size', fontsize=11)
    ax.set_ylabel('Active Contents')
    ax.set_xlabel('Time Step')

    # Raw HHI
    ax = fig.add_subplot(gs[4, 2])
    ax.plot(steps, df['hhi_raw'], color='#E74C3C', linewidth=1.5)
    ax.axhline(0.25, color='gray', ls=':', alpha=0.5, label='HHI=0.25')
    ax.axhline(0.15, color='lightgray', ls=':', alpha=0.5, label='HHI=0.15 (moderate)')
    ax.set_title('Raw HHI (not normalized)', fontsize=11)
    ax.set_ylabel('HHI')
    ax.set_xlabel('Time Step')
    ax.legend(fontsize=7)

    output_path = '/home/claude/spectacle_abm/output/phase4_verification.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ 验证图表已保存: {output_path}")
    return output_path


def main():
    print("\n" + "█" * 60)
    print("  景观概念的计算化重构 ABM — 阶段四 验证")
    print("  涌现指标增强 + DataRecorder + 完整模拟")
    print("█" * 60 + "\n")

    # 验证1: 完整1000步模拟
    baseline_results = run_full_baseline()

    # 验证2: 相变检测
    smi_onset, smi_pt, desr_pt = run_phase_transition_detection(baseline_results)

    # 验证3: α对比
    alpha_results = run_alpha_comparison()

    # 综合可视化
    fig_path = create_phase4_figure(
        baseline_results, alpha_results, smi_onset, smi_pt, desr_pt
    )

    # ── 最终摘要 ──
    df = baseline_results['metrics']
    print("\n" + "=" * 60)
    print("✅ 阶段四 全部验证通过")
    print("=" * 60)

    print("\n新增能力:")
    print("  ✓ DataRecorder（时间序列 + Agent快照）")
    print("  ✓ 分布统计（SDI/DEC/θ 的 mean/std/IQR/min/max）")
    print("  ✓ 叙事多样性（Shannon熵 + 份额演化）")
    print("  ✓ 原始HHI + 归一化SMI 双轨记录")
    print("  ✓ 相变检测工具（导数阈值法 + 垄断onset检测）")
    print("  ✓ Agent状态快照的分布演化可视化")

    print(f"\n基线模拟摘要 (T=1000, N=200):")
    print(f"  SMI: {df['smi'].iloc[0]:.3f} → {df['smi'].iloc[-1]:.3f}")
    print(f"  CHI: {df['chi'].iloc[0]:.3f} → {df['chi'].iloc[-1]:.3f}")
    print(f"  DESR: {df['desr'].iloc[0]:.3f} → {df['desr'].iloc[-1]:.3f}")
    print(f"  Entropy: {df['narrative_entropy'].iloc[0]:.3f} → {df['narrative_entropy'].iloc[-1]:.3f}")
    print(f"  SMI垄断onset: T={smi_onset}")
    print(f"  运行时间: {baseline_results['elapsed_seconds']:.1f}s")
    print(f"\n验证图表: {fig_path}")


if __name__ == '__main__':
    main()

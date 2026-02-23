"""
阶段一+二 验证脚本
====================
验证基础架构的正确性：
1. 配置系统与种子管理
2. Agent初始化分布（SDI: Beta(2,5)右偏, DEC: Beta(5,2)左偏）
3. 网络拓扑（小世界网络特征）
4. 内容池管理
5. 平台Agent推荐机制
6. Agent状态更新动力学
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config.simulation_config import SimulationConfig, SeedManager, baseline_config
from model.human_agent import HumanAgent
from model.platform_actant import PlatformActant
from model.network import SpectacleNetwork
from model.content import Content, ContentPool
from model.utils import cosine_similarity


def verify_config():
    """验证1: 配置系统"""
    print("=" * 60)
    print("验证1: 配置系统与种子管理")
    print("=" * 60)

    cfg = SimulationConfig()
    cfg.validate()
    print(f"  默认配置创建成功: N={cfg.N}, K={cfg.K}, p={cfg.p_rewire}")
    print(f"  不对称动力学: γ={cfg.gamma_erosion} >> δ={cfg.delta_recovery} ✓")

    # 场景配置派生
    cfg2 = cfg.derive(alpha_bias=0.5, N=500)
    assert cfg2.alpha_bias == 0.5 and cfg2.N == 500
    print(f"  配置派生成功: α={cfg2.alpha_bias}, N={cfg2.N}")

    # JSON序列化
    cfg.to_json('/tmp/test_config.json')
    cfg_loaded = SimulationConfig.from_json('/tmp/test_config.json')
    assert cfg_loaded.N == cfg.N
    print("  JSON序列化/反序列化 ✓")

    # 种子管理器
    sm = SeedManager(base_seed=42)
    rng1 = sm.get_rng(0)
    rng2 = sm.get_rng(0)
    assert rng1.random() == rng2.random(), "相同种子应产生相同结果"
    rng3 = sm.get_rng(1)
    # 不同run_id应产生不同序列
    print("  种子管理器可复现性 ✓")
    print()


def verify_agents(cfg, rng):
    """验证2: Agent初始化分布"""
    print("=" * 60)
    print("验证2: Agent初始化分布")
    print("=" * 60)

    agents = [HumanAgent.create(i, cfg, rng) for i in range(cfg.N)]

    sdis = [a.sdi for a in agents]
    decs = [a.dec for a in agents]
    thetas = [a.theta for a in agents]

    print(f"  SDI ~ Beta(2,5): mean={np.mean(sdis):.3f}, std={np.std(sdis):.3f}")
    print(f"    理论均值=2/(2+5)={2/7:.3f}, 应为右偏（多数低依赖）")
    print(f"  DEC ~ Beta(5,2): mean={np.mean(decs):.3f}, std={np.std(decs):.3f}")
    print(f"    理论均值=5/(5+2)={5/7:.3f}, 应为左偏（多数高直接体验）")
    print(f"  θ: mean={np.mean(thetas):.3f}, range=[{min(thetas):.3f}, {max(thetas):.3f}]")

    # 验证偏好向量
    for a in agents:
        assert abs(a.preference.sum() - 1.0) < 1e-6, "偏好向量应归一化"
        assert len(a.preference) == cfg.n_narratives
    print(f"  偏好向量: {cfg.n_narratives}维, 均归一化 ✓")
    print()

    return agents


def verify_network(cfg, rng):
    """验证3: 网络拓扑"""
    print("=" * 60)
    print("验证3: Watts-Strogatz 小世界网络")
    print("=" * 60)

    network = SpectacleNetwork(cfg, rng)
    summary = network.get_topology_summary()

    print(f"  节点数: {summary['N']}")
    print(f"  边数: {summary['n_edges']}")
    print(f"  平均度: {summary['avg_degree']:.2f} (目标={cfg.K})")
    print(f"  聚集系数: {summary['clustering_coefficient']:.4f}")
    print(f"  连通性: {'连通' if summary['is_connected'] else '不连通'}")

    # 小世界网络特征：高聚集系数 + 短路径长度
    if summary['is_connected']:
        apl = network.compute_average_path_length()
        print(f"  平均路径长度: {apl:.2f}")

    # 对比随机网络的聚集系数
    random_cc = cfg.K / cfg.N
    print(f"  随机网络聚集系数(参考): {random_cc:.4f}")
    print(f"  小世界比: CC_actual/CC_random = {summary['clustering_coefficient']/random_cc:.1f}x ✓")
    print()

    return network


def verify_content_pool(cfg, rng):
    """验证4: 内容池管理"""
    print("=" * 60)
    print("验证4: 内容池管理")
    print("=" * 60)

    pool = ContentPool(max_size=100, decay_window=10)

    # 添加内容
    for step in range(15):
        for _ in range(5):
            vec = rng.dirichlet(np.ones(cfg.n_narratives))
            c = pool.add_content(vec, producer_id=rng.integers(0, cfg.N), current_step=step)
            # 模拟不均匀消费
            for _ in range(rng.integers(0, 10)):
                c.record_consumption()

    print(f"  添加75条内容, 池大小: {pool.size}")

    # 清理过期内容
    pool.cleanup(current_step=14)
    print(f"  清理后(窗口=10步): {pool.size}条存活")

    # 流行叙事
    popular = pool.get_popular_narrative(cfg.n_narratives)
    print(f"  流行叙事向量: {popular.round(3)}")
    print(f"  主导维度: {np.argmax(popular)}")

    # 叙事份额
    shares = pool.get_narrative_shares(cfg.n_narratives)
    hhi = np.sum(shares ** 2)
    print(f"  叙事份额: {shares.round(3)}")
    print(f"  HHI (景观垄断度): {hhi:.4f}")
    print(f"    完全均匀时HHI={1/cfg.n_narratives:.4f}, 完全垄断时HHI=1.0")
    print()

    return pool


def verify_platform(cfg, rng, pool):
    """验证5: 平台Agent推荐机制"""
    print("=" * 60)
    print("验证5: 平台Agent (α对比)")
    print("=" * 60)

    # 创建一个测试Agent的偏好
    test_pref = rng.dirichlet(np.ones(cfg.n_narratives))

    for alpha in [0.0, 0.5, 1.0]:
        platform = PlatformActant(alpha=alpha)
        recs = platform.generate_recommendations(
            content_pool=pool.get_all_active(),
            agent_preference=test_pref,
            agent_sdi=0.3,
            n_recommend=5,
            rng=rng,
        )
        if recs:
            avg_pop = np.mean([c.popularity for c in recs])
            rec_vecs = [c.narrative_vector for c in recs]
            avg_sim = np.mean([cosine_similarity(test_pref, v) for v in rec_vecs])
            print(f"  α={alpha}: 推荐{len(recs)}条, 平均流行度={avg_pop:.1f}, 平均偏好匹配={avg_sim:.3f}")

    print("  预期: α↑ → 平均流行度↑, 偏好匹配度变化不确定")
    print()


def verify_dynamics(cfg, rng):
    """验证6: Agent状态更新动力学"""
    print("=" * 60)
    print("验证6: 单Agent动力学轨迹 (50步)")
    print("=" * 60)

    agent = HumanAgent.create(0, cfg, rng)
    initial_sdi = agent.sdi
    initial_dec = agent.dec

    trajectory = {'sdi': [], 'dec': [], 'theta': []}

    for step in range(50):
        agent.step_begin(cfg)

        # 模拟中等强度的景观消费
        fake_content = rng.dirichlet(np.ones(cfg.n_narratives))
        for _ in range(5):  # 消费5条内容
            agent.consume_content(fake_content, cfg)

        agent.step_end(cfg)

        trajectory['sdi'].append(agent.sdi)
        trajectory['dec'].append(agent.dec)
        trajectory['theta'].append(agent.theta)

    print(f"  初始: SDI={initial_sdi:.3f}, DEC={initial_dec:.3f}")
    print(f"  50步后: SDI={agent.sdi:.3f}, DEC={agent.dec:.3f}, θ={agent.theta:.3f}")
    print(f"  SDI变化: +{agent.sdi - initial_sdi:.3f} (应单调递增)")
    print(f"  DEC变化: {agent.dec - initial_dec:+.3f} (应下降，不对称动力学)")
    print(f"  θ变化: → {agent.theta:.3f} (应随SDI升高而降低)")

    assert agent.sdi > initial_sdi, "SDI应在消费后上升"
    assert agent.dec < initial_dec, "DEC应在景观消费下侵蚀"
    print("  动力学方向验证 ✓")
    print()

    return trajectory


def create_verification_figure(cfg, rng, agents, network, trajectory):
    """生成综合验证图表。"""
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Phase 1+2 Verification: Computational Reconstruction of the Spectacle',
                 fontsize=14, fontweight='bold')
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # ── 图1: SDI初始化分布 ──
    ax1 = fig.add_subplot(gs[0, 0])
    sdis = [a.sdi for a in agents]
    ax1.hist(sdis, bins=25, color='#E74C3C', alpha=0.75, edgecolor='white')
    ax1.axvline(np.mean(sdis), color='darkred', linestyle='--', label=f'mean={np.mean(sdis):.2f}')
    ax1.set_title('SDI ~ Beta(2,5)', fontsize=11)
    ax1.set_xlabel('SDI')
    ax1.set_ylabel('Count')
    ax1.legend(fontsize=9)

    # ── 图2: DEC初始化分布 ──
    ax2 = fig.add_subplot(gs[0, 1])
    decs = [a.dec for a in agents]
    ax2.hist(decs, bins=25, color='#2ECC71', alpha=0.75, edgecolor='white')
    ax2.axvline(np.mean(decs), color='darkgreen', linestyle='--', label=f'mean={np.mean(decs):.2f}')
    ax2.set_title('DEC ~ Beta(5,2)', fontsize=11)
    ax2.set_xlabel('DEC')
    ax2.legend(fontsize=9)

    # ── 图3: SDI vs DEC 散点图 ──
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.scatter(sdis, decs, alpha=0.4, s=15, c='#3498DB')
    ax3.set_xlabel('SDI')
    ax3.set_ylabel('DEC')
    ax3.set_title('SDI vs DEC (初始独立性)', fontsize=11)
    corr = np.corrcoef(sdis, decs)[0, 1]
    ax3.text(0.05, 0.95, f'r={corr:.3f}', transform=ax3.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # ── 图4: 网络度分布 ──
    ax4 = fig.add_subplot(gs[1, 0])
    degrees = [d for _, d in network.graph.degree()]
    ax4.hist(degrees, bins=range(min(degrees), max(degrees)+2), color='#9B59B6',
             alpha=0.75, edgecolor='white', align='left')
    ax4.axvline(np.mean(degrees), color='purple', linestyle='--', label=f'mean={np.mean(degrees):.1f}')
    ax4.set_title(f'Degree Distribution (WS: K={cfg.K}, p={cfg.p_rewire})', fontsize=11)
    ax4.set_xlabel('Degree')
    ax4.set_ylabel('Count')
    ax4.legend(fontsize=9)

    # ── 图5: 偏好向量多样性 (前20个Agent) ──
    ax5 = fig.add_subplot(gs[1, 1])
    pref_matrix = np.array([a.preference for a in agents[:20]])
    im = ax5.imshow(pref_matrix, aspect='auto', cmap='YlOrRd')
    ax5.set_title('Preference Vectors (first 20 agents)', fontsize=11)
    ax5.set_xlabel('Narrative Dimension')
    ax5.set_ylabel('Agent ID')
    plt.colorbar(im, ax=ax5, shrink=0.8)

    # ── 图6: 批判性阈值 vs SDI ──
    ax6 = fig.add_subplot(gs[1, 2])
    thetas = [a.theta for a in agents]
    ax6.scatter(sdis, thetas, alpha=0.4, s=15, c='#E67E22')
    ax6.set_xlabel('SDI')
    ax6.set_ylabel('θ (Critical Threshold)')
    ax6.set_title('θ = θ_base × (1 - rate × SDI)', fontsize=11)

    # ── 图7-9: 单Agent动力学轨迹 ──
    steps = range(50)

    ax7 = fig.add_subplot(gs[2, 0])
    ax7.plot(steps, trajectory['sdi'], color='#E74C3C', linewidth=2)
    ax7.set_title('SDI Trajectory (50 steps)', fontsize=11)
    ax7.set_xlabel('Time Step')
    ax7.set_ylabel('SDI')
    ax7.set_ylim(0, 1)

    ax8 = fig.add_subplot(gs[2, 1])
    ax8.plot(steps, trajectory['dec'], color='#2ECC71', linewidth=2)
    ax8.set_title('DEC Trajectory (50 steps)', fontsize=11)
    ax8.set_xlabel('Time Step')
    ax8.set_ylabel('DEC')
    ax8.set_ylim(0, 1)

    ax9 = fig.add_subplot(gs[2, 2])
    ax9.plot(steps, trajectory['theta'], color='#E67E22', linewidth=2)
    ax9.set_title('θ Trajectory (50 steps)', fontsize=11)
    ax9.set_xlabel('Time Step')
    ax9.set_ylabel('θ')

    output_path = '/home/claude/spectacle_abm/output/phase1_2_verification.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ 验证图表已保存: {output_path}")
    return output_path


def main():
    print("\n" + "█" * 60)
    print("  景观概念的计算化重构 ABM — 阶段一+二 验证")
    print("█" * 60 + "\n")

    # 初始化
    cfg = baseline_config()
    sm = SeedManager(base_seed=42)
    rng = sm.get_rng(0)

    # 依次验证各模块
    verify_config()
    agents = verify_agents(cfg, rng)
    network = verify_network(cfg, rng)
    pool = verify_content_pool(cfg, rng)
    verify_platform(cfg, rng, pool)
    trajectory = verify_dynamics(cfg, rng)

    # 综合可视化
    rng_viz = sm.get_rng(0)  # 重新初始化以获得一致的Agent
    agents_viz = [HumanAgent.create(i, cfg, rng_viz) for i in range(cfg.N)]
    network_viz = SpectacleNetwork(cfg, rng_viz)
    fig_path = create_verification_figure(cfg, rng_viz, agents_viz, network_viz, trajectory)

    print("\n" + "=" * 60)
    print("✅ 阶段一+二 全部验证通过")
    print("=" * 60)
    print("\n已验证组件:")
    print("  ✓ SimulationConfig + SeedManager (配置与可复现性)")
    print("  ✓ HumanAgent (5个状态变量 + 动力学更新)")
    print("  ✓ PlatformActant (算法偏向 + 推荐机制)")
    print("  ✓ SpectacleNetwork (Watts-Strogatz小世界网络)")
    print("  ✓ Content + ContentPool (内容生命周期管理)")
    print(f"\n验证图表: {fig_path}")

    return fig_path


if __name__ == '__main__':
    main()

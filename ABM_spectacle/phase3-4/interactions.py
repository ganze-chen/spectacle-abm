"""
interactions.py: 核心交互机制（性能优化版）
=============================================
实现消费、生产、传播三大机制。

每个时间步的完整交互循环：
  1. step_begin:  重置临时状态，决定注意力分配
  2. platform准备: 预计算内容池全局统计量（一次性）
  3. production:  Agent生产内容
  4. diffusion+consumption: 内容传播 → Agent选择消费
  5. step_end:    触发所有状态变量更新
  6. cleanup:     内容池清理过期内容

理论架构：
- 卢曼三重选择模型（信息选择→表达选择→理解选择）
- 德波正反馈（消费→SDI↑→DEC↓→更多消费）
- 拉图尔算法中介（平台Agent放大流行叙事）

性能优化要点：
- 平台Agent每步仅预计算一次全局快照（O(M)），
  Agent循环中使用向量化评分（O(n_narratives)每Agent）
- 邻居内容检索使用预构建的producer索引
- 消费评分使用预计算的boost数组
"""

import numpy as np
from numpy.typing import NDArray
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.simulation_config import SimulationConfig
    from model.human_agent import HumanAgent
    from model.platform_actant import PlatformActant
    from model.network import SpectacleNetwork
    from model.content import Content, ContentPool


class InteractionManager:
    """管理Agent之间每个时间步的完整交互循环。

    Attributes:
        config: 模拟配置
        agents: 人类Agent字典 {id: agent}
        platform: 平台/算法Agent
        network: 社交网络
        content_pool: 内容池
    """

    def __init__(
        self,
        config: 'SimulationConfig',
        agents: dict[int, 'HumanAgent'],
        platform: 'PlatformActant',
        network: 'SpectacleNetwork',
        content_pool: 'ContentPool',
    ):
        self.config = config
        self.agents = agents
        self.platform = platform
        self.network = network
        self.content_pool = content_pool

        # 预计算邻居表（网络拓扑不变，只需计算一次）
        self._neighbor_cache: dict[int, set[int]] = {
            aid: network.get_neighbors(aid)
            for aid in agents.keys()
        }

    def execute_step(self, step: int, rng: np.random.Generator) -> dict:
        """执行一个完整的时间步。"""
        stats = {'step': step, 'n_produced': 0, 'n_consumed': 0, 'n_diffused': 0}

        # ── Phase 1: 初始化本步状态 ──
        for agent in self.agents.values():
            agent.step_begin(self.config)

        # ── Phase 2: 生产 ──
        stats['n_produced'] = self._production_phase(step, rng)

        # ── Phase 3: 平台预计算（关键优化：全局统计只算一次）──
        self.platform.prepare_step(self.content_pool.get_all_active())

        # ── Phase 4: 传播 + 消费 ──
        n_diff, n_cons = self._diffusion_and_consumption_phase(step, rng)
        stats['n_diffused'] = n_diff
        stats['n_consumed'] = n_cons

        # ── Phase 5: 状态更新 ──
        for agent in self.agents.values():
            agent.step_end(self.config)

        # ── Phase 6: 内容池清理 ──
        self.content_pool.cleanup(step)

        return stats

    # ──────────────────────────────────────────
    # 生产机制 (Step 7)
    # ──────────────────────────────────────────

    def _production_phase(self, step: int, rng: np.random.Generator) -> int:
        """生产阶段：Agent以概率生产内容。

        生产函数受SDI调节（德波"景观的自我增殖"）：
        - 高SDI → 模仿流行叙事
        - 低SDI → 保持原创性
        """
        popular_narrative = self.content_pool.get_popular_narrative(
            self.config.n_narratives
        )

        n_produced = 0
        agent_ids = list(self.agents.keys())
        rng.shuffle(agent_ids)

        for aid in agent_ids:
            agent = self.agents[aid]
            if agent.decide_production(self.config, rng):
                content_vec = agent.produce_content(popular_narrative, self.config, rng)
                self.content_pool.add_content(
                    narrative_vector=content_vec,
                    producer_id=aid,
                    current_step=step,
                )
                n_produced += 1

        return n_produced

    # ──────────────────────────────────────────
    # 传播 + 消费机制 (Step 6 & 8)
    # ──────────────────────────────────────────

    def _diffusion_and_consumption_phase(
        self, step: int, rng: np.random.Generator
    ) -> tuple[int, int]:
        """传播与消费阶段。

        卢曼三重选择的完整逻辑：
        1. 信息+表达选择：Agent生产/分享 → 进入邻居候选池
        2. 理解选择：接收者是否消费，取决于：
           - 注意力预算（有限注意力约束）
           - 偏好匹配度（选择性过滤）
           - 批判性阈值θ（对异质内容的抵抗）
           - 算法放大（平台中介效应）

        性能优化：
        - 构建 producer_id → [content_indices] 索引
        - 使用预计算的 boost_array
        - 向量化相似度计算
        """
        snap = self.platform.snapshot
        if snap is None:
            return 0, 0

        total_diffused = 0
        total_consumed = 0

        # 构建 producer → 快照索引的映射（每步构建一次）
        producer_index: dict[int, list[int]] = {}
        for idx, content in enumerate(snap.content_list):
            pid = content.producer_id
            if pid not in producer_index:
                producer_index[pid] = []
            producer_index[pid].append(idx)

        # 近期内容过滤的时间阈值
        recent_cutoff = step - 3

        # 预计算boost数组
        boost_array = snap.boost_array

        # 随机化处理顺序
        agent_ids = list(self.agents.keys())
        rng.shuffle(agent_ids)

        for aid in agent_ids:
            agent = self.agents[aid]

            # 扣除非景观行为占用的注意力
            spectacle_slots = int(
                agent.attention_remaining * (1 - agent.off_spectacle_ratio)
            )
            if spectacle_slots <= 0:
                continue

            # ── 构建候选内容索引集 ──
            candidate_indices = set()

            # 来源1：网络邻居近期内容
            for nid in self._neighbor_cache[aid]:
                if nid in producer_index:
                    for idx in producer_index[nid]:
                        if snap.content_list[idx].created_step >= recent_cutoff:
                            candidate_indices.add(idx)

            n_from_neighbors = len(candidate_indices)
            total_diffused += n_from_neighbors

            # 来源2：算法推荐
            n_recommend = max(1, spectacle_slots // 2)
            rec_indices = self.platform.generate_recommendations(
                agent_preference=agent.preference,
                n_recommend=n_recommend,
                rng=rng,
            )
            candidate_indices.update(rec_indices)

            if not candidate_indices:
                continue

            # ── 向量化评分 ──
            cand_list = list(candidate_indices)
            cand_arr = np.array(cand_list)

            # 批量取出候选内容的叙事向量
            cand_narratives = snap.narrative_matrix[cand_arr]  # (K, n)
            cand_norms = snap.content_norms[cand_arr]          # (K,)
            cand_boosts = boost_array[cand_arr]                # (K,)

            # 局部归一化流行度
            cand_pops = snap.popularity_array[cand_arr]
            max_local_pop = max(cand_pops.max(), 1.0)
            cand_norm_pops = cand_pops / max_local_pop

            # 向量化余弦相似度
            pref_norm = np.linalg.norm(agent.preference)
            if pref_norm < 1e-10:
                similarities = np.zeros(len(cand_list))
            else:
                similarities = (cand_narratives @ agent.preference) / (
                    cand_norms * pref_norm
                )

            # 批判性过滤：相似度低于θ时降低
            below_theta = similarities < agent.theta
            filtered_sim = np.where(below_theta, similarities * 0.3, similarities)

            # SDI调节 + 偏好匹配 + 算法放大
            sdi_weight = agent.sdi * cand_norm_pops + (1 - agent.sdi) * filtered_sim
            probs = 0.5 * sdi_weight + 0.3 * filtered_sim + 0.2 * cand_boosts
            probs = np.clip(probs, 0.0, 1.0)

            # 按概率降序选择消费（高概率优先获得注意力）
            order = np.argsort(-probs)

            n_consumed_this = 0
            for rank in order:
                if n_consumed_this >= spectacle_slots:
                    break
                if agent.attention_remaining <= 0:
                    break

                if rng.random() < probs[rank]:
                    content_idx = cand_list[rank]
                    content_obj = snap.content_list[content_idx]
                    agent.consume_content(content_obj.narrative_vector, self.config)
                    content_obj.record_consumption()
                    n_consumed_this += 1
                    total_consumed += 1

        return total_diffused, total_consumed

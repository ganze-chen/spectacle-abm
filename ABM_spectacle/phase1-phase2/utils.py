"""
工具函数模块
=============
提供模型中共享的数学计算函数。
"""

import numpy as np
from numpy.typing import NDArray


def cosine_similarity(a: NDArray, b: NDArray) -> float:
    """计算两个向量的余弦相似度。

    用于：Agent偏好向量与内容叙事向量的匹配度计算。
    返回值 ∈ [-1, 1]，但因偏好/叙事向量均为非负，实际 ∈ [0, 1]。
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def normalize_vector(v: NDArray) -> NDArray:
    """将向量归一化为概率分布（各元素之和为1，非负）。

    用于：偏好向量和叙事向量的归一化处理。
    """
    v = np.maximum(v, 0.0)  # 确保非负
    s = v.sum()
    if s == 0:
        return np.ones_like(v) / len(v)  # 全零时返回均匀分布
    return v / s


def weighted_average_vector(vectors: list[NDArray], weights: NDArray) -> NDArray:
    """加权平均多个向量。

    用于：计算网络中的流行叙事向量。
    """
    weights = np.asarray(weights, dtype=float)
    w_sum = weights.sum()
    if w_sum == 0:
        return np.mean(vectors, axis=0)
    return sum(w * v for w, v in zip(weights, vectors)) / w_sum

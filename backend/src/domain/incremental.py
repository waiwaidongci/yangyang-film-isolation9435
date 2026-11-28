"""分段评分与未算树分数上下界。

森林沿用 `forest.py` 的同一冻结拟合结果（同种子、同 256 棵隔离树）。当班每个分段最多
计算 `MAX_TREES_PER_SEGMENT` 棵树，未算树不参与点估计，只按每棵树叶子节点的结构路径
极值给出严格的分数上下界：当班控制条的五维读数固定，对任意未算隔离树它必然落到该树的
某个叶子，因此其单树路径长度必落在该树全部叶子路径长度的最小值与最大值之间。该区间
不依赖未算树的实际路由，是可证明的上下界，且随分段推进单调收窄，全算后收敛到真实分数。
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest

from .forest import FOREST_SEED, SAMPLE_LIMIT, TREE_COUNT, feature_matrix

MAX_TREES_PER_SEGMENT = 32


@dataclass(frozen=True)
class FrozenForest:
    model: IsolationForest
    tree_count: int
    average_path_length: float
    tree_path_min: tuple[float, ...]
    tree_path_max: tuple[float, ...]

    @classmethod
    def fit(cls, fit_rows):
        matrix = feature_matrix(fit_rows)
        model = IsolationForest(
            n_estimators=TREE_COUNT,
            max_samples=min(SAMPLE_LIMIT, len(matrix)),
            max_features=1.0,
            contamination='auto',
            random_state=FOREST_SEED,
            n_jobs=1,
        )
        model.fit(matrix)
        tree_min, tree_max = [], []
        for index in range(len(model.estimators_)):
            tree = model.estimators_[index].tree_
            leaf_mask = tree.children_left == tree.children_right  # 叶子节点左右子节点均为 -1
            leaf_paths = (
                model._decision_path_lengths[index]
                + model._average_path_length_per_tree[index]
                - 1.0
            )[leaf_mask]
            tree_min.append(float(leaf_paths.min()))
            tree_max.append(float(leaf_paths.max()))
        return cls(
            model=model,
            tree_count=len(model.estimators_),
            average_path_length=float(model._average_path_length_per_tree[0][0]),
            tree_path_min=tuple(tree_min),
            tree_path_max=tuple(tree_max),
        )

    def segment_count(self):
        return (self.tree_count + MAX_TREES_PER_SEGMENT - 1) // MAX_TREES_PER_SEGMENT

    def tree_paths(self, rows):
        """返回每条记录在每棵树上的隔离路径长度，形状 (记录数, 树数)。"""
        matrix = feature_matrix(rows)
        paths = np.zeros((matrix.shape[0], self.tree_count))
        for index, tree in enumerate(self.model.estimators_):
            leaves = tree.apply(matrix, check_input=False)
            paths[:, index] = (
                self.model._decision_path_lengths[index][leaves]
                + self.model._average_path_length_per_tree[index][leaves]
                - 1.0
            )
        return paths

    def anomaly_scores(self, paths):
        """全树路径均值对应的异常分数，与 `-score_samples` 同口径（浮点误差内一致）。"""
        mean_path = paths.mean(axis=1)
        return 2.0 ** (-mean_path / self.average_path_length)

    def score_bounds(self, computed_paths):
        """按已算树路径给出每条记录的异常分数上下界。

        `computed_paths` 形状 (记录数, 已算树数)，已算树恒为森林前缀 0..k-1。
        """
        record_count, computed = computed_paths.shape
        known_sum = computed_paths.sum(axis=1)
        remaining_min = sum(self.tree_path_min[computed:])
        remaining_max = sum(self.tree_path_max[computed:])
        mean_low = (known_sum + remaining_min) / self.tree_count
        mean_high = (known_sum + remaining_max) / self.tree_count
        # 异常分数随平均路径长度单调递减：路径上界对应分数下界。
        score_low = 2.0 ** (-mean_high / self.average_path_length)
        score_high = 2.0 ** (-mean_low / self.average_path_length)
        return np.broadcast_to(score_low, (record_count,)).copy(), np.broadcast_to(
            score_high, (record_count,)
        ).copy()

"""分段评分引擎：逐段推进、严格上下界、可送签回查单前缀与签核冻结。

设计要点：
- 森林与校准线在运行开始时一次冻结，所有分段沿用同一森林指纹与三档阈值。
- 每个分段最多补算 32 棵树；未算树只用每棵树叶子路径的结构极值给出可证明的
  分数上下界，区间随分段单调收窄，全算后上下界重合为真实分数。
- 仅当批次的主单、档位和相对后续批次的顺序都被上下界锁定时，才进入可送签前缀；
  送签后批次负载冻结（含签核时刻分数范围），后续分段只追加，不重签、不重复送签。
"""

import hashlib
import json
from collections import OrderedDict

import numpy as np

from .incremental import MAX_TREES_PER_SEGMENT, FrozenForest
from .inputs import FEATURES, normalize_rows, split_rows
from .revisit import build_reference_context, build_revisit_row
from .thresholds import sensitivity, tail_percentage, triage
EPSILON = 1e-12


def triage_within(score, thresholds, current_tail):
    strict, current, loose = thresholds['严格档'], thresholds['当前档'], thresholds['宽松档']
    if score > strict['cutoff']:
        return '优先回查' if strict['tail_pct'] < current_tail else '当班复查'
    if score > current['cutoff']:
        return '当班复查'
    if score > loose['cutoff']:
        return '交班观察'
    return '未触发'


def triage_bounds(score_low, score_high, thresholds, current_tail):
    """分数区间内档位唯一时返回该档位，否则返回 None。"""
    candidates = {
        triage_within(score_low, thresholds, current_tail),
        triage_within(score_high, thresholds, current_tail),
    }
    for band in thresholds.values():
        cutoff = band['cutoff']
        if score_low - EPSILON <= cutoff <= score_high + EPSILON:
            candidates.update({
                triage_within(cutoff - EPSILON, thresholds, current_tail),
                triage_within(cutoff + EPSILON, thresholds, current_tail),
            })
    return next(iter(candidates)) if len(candidates) == 1 else None


class ProgressiveRun:
    """持有冻结森林、全部路径矩阵和逐段进度，可由持久化状态重建。"""

    def __init__(self, rows, settings):
        self.tail_pct = tail_percentage(settings)
        self.groups = split_rows(normalize_rows(rows))
        self.forest = FrozenForest.fit(self.groups['reference_fit'])
        self.reference_context = build_reference_context(self.groups['reference_fit'])

        calibration_paths = self.forest.tree_paths(self.groups['reference_cal'])
        self.calibration_scores = self.forest.anomaly_scores(calibration_paths)
        self.shift_paths = self.forest.tree_paths(self.groups['shift'])
        self.full_scores = self.forest.anomaly_scores(self.shift_paths)

        self.shift_rows = self.groups['shift']
        self.ids = [row['id'] for row in self.shift_rows]
        self.strip_index = {record_id: index for index, record_id in enumerate(self.ids)}
        self.thresholds = self._fixed_thresholds()
        self.full_bands = sensitivity(
            self.calibration_scores,
            {record_id: float(score) for record_id, score in zip(self.ids, self.full_scores)},
            self.tail_pct,
        )
        # 全算后的控制条名次与批次顺序，作为前缀判定的对照基准。
        self.ranked = sorted(
            self.shift_rows, key=lambda row: (-self.full_scores[self.strip_index[row['id']]], row['id'])
        )
        self.grouped = OrderedDict()
        for row in self.ranked:
            self.grouped.setdefault(row['change_id'], []).append(row)
        self.change_order = list(self.grouped)
        self.segment_total = self.forest.segment_count()
        self.forest_fingerprint = self._fingerprint()

    def _fixed_thresholds(self):
        provisional = {record_id: 0.0 for record_id in self.ids}
        bands = sensitivity(self.calibration_scores, provisional, self.tail_pct)
        return {
            band.label: {'tail_pct': band.tail_pct, 'cutoff': band.cutoff}
            for band in bands
        }

    def _fingerprint(self):
        payload = {
            'seed': self.forest.model.random_state,
            'tree_count': self.forest.tree_count,
            'max_samples': int(self.forest.model.max_samples_),
            'tail_pct': self.tail_pct,
            'path_min': self.forest.tree_path_min,
            'path_max': self.forest.tree_path_max,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')
        ).hexdigest()[:16]

    # ---- 分段推进 ----------------------------------------------------------

    def trees_for_segment(self, segment):
        return min(segment * MAX_TREES_PER_SEGMENT, self.forest.tree_count)

    def evaluate(self, segment, signed_batches):
        trees = self.trees_for_segment(segment)
        completed = trees >= self.forest.tree_count
        if completed:
            score_low = score_high = np.asarray(self.full_scores, dtype=float)
        else:
            score_low, score_high = self.forest.score_bounds(self.shift_paths[:, :trees])
        strips = self._strip_view(trees, score_low, score_high, completed)
        batches = self._batch_view(score_low, score_high, completed, signed_batches, segment, trees)
        return {
            'segment': segment,
            'segment_total': self.segment_total,
            'trees_computed': trees,
            'trees_total': self.forest.tree_count,
            'max_trees_per_segment': MAX_TREES_PER_SEGMENT,
            'completed': completed,
            'forest_fingerprint': self.forest_fingerprint,
            'thresholds': self.thresholds,
            'strips': strips,
            'batches': batches,
            'signed_batches': signed_batches,
            'signed_batch_count': len(signed_batches),
            'ready_batch_count': sum(1 for item in batches if item['state'] == 'ready_to_sign'),
            'pending_batch_count': sum(1 for item in batches if item['state'] == 'pending'),
        }

    # ---- 控制条视图 --------------------------------------------------------

    def _strip_view(self, trees, score_low, score_high, completed):
        current_cutoff = self.thresholds['当前档']['cutoff']
        view = []
        for index, row in enumerate(self.shift_rows):
            low, high = float(score_low[index]), float(score_high[index])
            certain = triage_bounds(low, high, self.thresholds, self.tail_pct)
            view.append({
                'id': row['id'],
                'change_id': row['change_id'],
                'tank_id': row['tank_id'],
                'sampled_at': row['sampled_at'],
                **{key: row[key] for key in FEATURES},
                'trees_computed': trees,
                'score': float(self.full_scores[index]) if completed else None,
                'score_low': low,
                'score_high': high,
                'score_certain': completed,
                'current_cutoff': current_cutoff,
                'triage': triage(row['id'], self.full_bands) if completed else certain,
                'triage_certain': completed or certain is not None,
            })
        return view

    # ---- 批次视图与可送签前缀 ----------------------------------------------

    def _batch_view(self, score_low, score_high, completed, signed_batches, segment, trees):
        signed_map = {item['change_id']: item for item in signed_batches}
        current_cutoff = self.thresholds['当前档']['cutoff']
        prefix_open = True
        ready_rank = 0
        view = []

        for order_index, change_id in enumerate(self.change_order):
            members = self.grouped[change_id]
            primary_index = self.strip_index[members[0]['id']]
            member_indices = [self.strip_index[row['id']] for row in members]
            low, high = float(score_low[primary_index]), float(score_high[primary_index])

            top_certain = all(
                low >= float(score_high[other]) - EPSILON
                for other in member_indices if other != primary_index
            )
            primary_triage = triage_bounds(low, high, self.thresholds, self.tail_pct)
            later_indices = [
                self.strip_index[row['id']]
                for later_change in self.change_order[order_index + 1:]
                for row in self.grouped[later_change]
            ]
            order_certain = all(
                low >= float(score_high[other]) - EPSILON for other in later_indices
            )
            member_triages = [
                triage_bounds(
                    float(score_low[member_index]),
                    float(score_high[member_index]),
                    self.thresholds,
                    self.tail_pct,
                )
                for member_index in member_indices
            ]
            all_untouched = all(item == '未触发' for item in member_triages)
            is_active = primary_triage is not None and primary_triage != '未触发'
            locked = is_active and top_certain and order_certain

            if not locked and not all_untouched:
                prefix_open = False

            if change_id in signed_map:
                view.append(self._signed_view(signed_map[change_id]))
                continue

            if completed:
                if triage(members[0]['id'], self.full_bands) == '未触发':
                    continue  # 全算后确定不进回查单的批次，不占队列位次
                ready_rank += 1
                view.append(self._final_view(members, ready_rank))
                continue

            if prefix_open and locked:
                ready_rank += 1
                view.append(self._ready_view(
                    members, member_indices, ready_rank, low, high,
                    primary_triage, current_cutoff, score_low, score_high, segment, trees,
                ))
            else:
                view.append(self._pending_view(members, low, high))
        return view

    def _signed_view(self, signed):
        return {'change_id': signed['change_id'], 'state': 'signed', **signed['payload']}

    def _ready_view(self, members, member_indices, rank, low, high, priority,
                    current_cutoff, score_low, score_high, segment, trees):
        primary = members[0]

        def member_triage(row):
            index = self.strip_index[row['id']]
            return triage_bounds(
                float(score_low[index]), float(score_high[index]),
                self.thresholds, self.tail_pct,
            )

        # 主单档位已锁定，批内成员的 current_hit 只在越阈被下界定死时记为 True，
        # 避免把仍可能回落的控制条计入正式复测证据。
        scored_members = [
            {
                **row,
                'current_hit': float(score_high[self.strip_index[row['id']]]) > current_cutoff,
                'triage': member_triage(row),
            }
            for row in members
        ]
        revisit_row = build_revisit_row(
            scored_members, self.reference_context, rank, priority, (low + high) / 2
        )
        # 越阈条数在未算完时随最终分数变化，给出与上下界一致的严格区间：
        # 下界：分数上界仍越阈的条数（已可确定）；上界：分数下界已越阈的条数（其余待定）。
        hits_lower = sum(float(score_high[index]) > current_cutoff for index in member_indices)
        hits_upper = sum(float(score_low[index]) > current_cutoff for index in member_indices)
        # build_revisit_row 内的 current_hits 与下界口径保持一致，只统计已确定越阈。
        assert revisit_row['current_hits'] == hits_lower
        return {
            'state': 'ready_to_sign',
            'queue_rank': rank,
            'score_low': low,
            'score_high': high,
            'score_range_signed': None,
            'current_hits_lower': hits_lower,
            'current_hits_upper': hits_upper,
            'signed_at_segment': None,
            'signed_at_trees': None,
            'signed_by': None,
            'sign_note': None,
            'signature': None,
            **{key: value for key, value in revisit_row.items() if key != 'current_hits'},
        }

    def _final_view(self, members, rank):
        scored_members = [
            {
                **row,
                'current_hit': float(self.full_scores[self.strip_index[row['id']]])
                > self.thresholds['当前档']['cutoff'],
                'triage': triage(row['id'], self.full_bands),
            }
            for row in members
        ]
        priority = triage(members[0]['id'], self.full_bands)
        primary_score = float(self.full_scores[self.strip_index[members[0]['id']]])
        revisit_row = build_revisit_row(scored_members, self.reference_context, rank, priority, primary_score)
        score = primary_score
        return {
            'state': 'ready_to_sign',
            'score_low': score,
            'score_high': score,
            'score_range_signed': None,
            'current_hits_lower': revisit_row['current_hits'],
            'current_hits_upper': revisit_row['current_hits'],
            'signed_at_segment': None,
            'signed_at_trees': None,
            'signed_by': None,
            'sign_note': None,
            'signature': None,
            **revisit_row,
        }

    def _pending_view(self, members, low, high):
        primary = members[0]
        return {
            'state': 'pending',
            'queue_rank': None,
            'priority': None,
            'change_id': primary['change_id'],
            'tank_id': primary['tank_id'],
            'strip_id': primary['id'],
            'sampled_at': primary['sampled_at'],
            'score_low': low,
            'score_high': high,
            'score_range_signed': None,
            'current_hits_lower': None,
            'current_hits_upper': None,
            'strip_count': len(members),
            'route': None,
            'owner': None,
            'respond_by': None,
            'next_step': None,
            'reference_strip': None,
            'signed_at_segment': None,
            'signed_by': None,
            'sign_note': None,
            'signature': None,
            'signed_at_trees': None,
        }

    # ---- 签核冻结 ----------------------------------------------------------

    def sign(self, snapshot, change_id, note, actor_email):
        if any(item['change_id'] == change_id for item in snapshot.get('signed_batches', ())):
            raise ValueError('该批次已送签，签核只追加不重复')
        batch = next((item for item in snapshot['batches'] if item['change_id'] == change_id), None)
        if batch is None:
            raise LookupError('找不到该换槽批次')
        if batch['state'] != 'ready_to_sign':
            raise ValueError('该批次不在当前可送签前缀内，无法签核')
        payload = {key: value for key, value in batch.items() if key != 'state'}
        payload['score_range_signed'] = [batch['score_low'], batch['score_high']]
        payload['signed_at_segment'] = snapshot['segment']
        payload['signed_at_trees'] = snapshot['trees_computed']
        payload['sign_note'] = note
        payload['signed_by'] = actor_email
        payload['signature'] = hashlib.sha256(
            json.dumps({'change_id': change_id, **payload}, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()[:16]
        return {'change_id': change_id, 'payload': payload}

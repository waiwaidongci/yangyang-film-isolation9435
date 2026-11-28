"""分段评分领域验收：森林/校准线冻结、32 树分段、上下界与可送签前缀、签核冻结与续跑。

从批次根目录运行：
  PYTHONPATH=projects/yangyang-film-isolation/backend \
    python test-artifacts/yangyang-film-isolation/tests/domain_checks.py
"""

import os
import sys

# `python -I` 会忽略 PYTHONPATH，按文件位置回溯到批次根目录后自行挂载 backend。
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
for candidate in (os.path.join(_ROOT, 'backend'),
                  os.path.join(_ROOT, 'projects', 'yangyang-film-isolation', 'backend')):
    if os.path.isdir(os.path.join(candidate, 'src')):
        sys.path.insert(0, candidate)
        break

import numpy as np

from src.domain.engine import EPSILON, ProgressiveRun
from src.domain.fixtures import demo_rows
from src.domain.incremental import MAX_TREES_PER_SEGMENT
from src.domain.project import analyze
from src.domain.thresholds import sensitivity


def main():
    rows = demo_rows()
    sync = analyze(rows, {})
    sync_revisit = next(table for table in sync['tables'] if table['key'] == 'revisit_queue')
    sync_scores = next(table for table in sync['tables'] if table['key'] == 'shift_scores')

    engine = ProgressiveRun(rows, {})
    assert engine.segment_total == 8, '256 棵树按每段最多 32 棵应分为 8 段'
    assert MAX_TREES_PER_SEGMENT == 32

    # 校准线在分段开始前一次冻结，三档阈值与同步口径一致。
    sync_sensitivity = next(table for table in sync['tables'] if table['key'] == 'threshold_sensitivity')
    for row in sync_sensitivity['rows']:
        assert abs(engine.thresholds[row['scenario']]['cutoff'] - row['cutoff']) < 1e-12

    signed_batches = []
    segment_states = []
    for segment in range(0, engine.segment_total + 1):
        snapshot = engine.evaluate(segment, signed_batches)
        segment_states.append(snapshot)

        # 每段新增树数不超过 32。
        if segment:
            added = snapshot['trees_computed'] - segment_states[segment - 1]['trees_computed']
            assert 0 < added <= MAX_TREES_PER_SEGMENT

        # 上下界单调收窄且始终包含全算真实分数。
        for strip in snapshot['strips']:
            true_score = float(engine.full_scores[engine.strip_index[strip['id']]])
            assert strip['score_low'] - EPSILON <= true_score <= strip['score_high'] + EPSILON
            if segment:
                previous = segment_states[segment - 1]['strips']
                earlier = next(item for item in previous if item['id'] == strip['id'])
                assert strip['score_low'] >= earlier['score_low'] - EPSILON
                assert strip['score_high'] <= earlier['score_high'] + EPSILON

    final = segment_states[-1]
    assert final['completed']
    assert all(strip['score_certain'] for strip in final['strips'])

    # 全算后的主条、档位、顺序与同步回查单完全一致。
    assert len(final['batches']) == len(sync_revisit['rows'])
    for batch, expected in zip(final['batches'], sync_revisit['rows']):
        assert batch['change_id'] == expected['change_id']
        assert batch['strip_id'] == expected['strip_id']
        assert batch['priority'] == expected['priority']
        assert batch['queue_rank'] == expected['queue_rank']
        assert abs(batch['score'] - expected['score']) < 1e-12
        assert batch['owner'] == expected['owner']
        assert batch['route'] == expected['route']

    for strip, expected in zip(
        sorted(final['strips'], key=lambda item: item['id']),
        sorted(sync_scores['rows'], key=lambda item: item['id']),
    ):
        assert strip['id'] == expected['id']
        assert abs(strip['score'] - expected['score']) < 1e-12
        assert strip['triage'] == expected['triage']

    # 全算后逐批送签，签核负载冻结且重复送签被拒绝。
    for batch in final['batches']:
        signed = engine.sign(final, batch['change_id'], '验收签核说明', 'admin@demo.local')
        signed_batches.append(signed)
    frozen = engine.evaluate(engine.segment_total, signed_batches)
    for signed in signed_batches:
        batch = next(item for item in frozen['batches'] if item['change_id'] == signed['change_id'])
        assert batch['state'] == 'signed'
        assert batch['signature'] == signed['payload']['signature']
        assert batch['score_range_signed'] == signed['payload']['score_range_signed']
    try:
        engine.sign(final, signed_batches[0]['change_id'], '重复送签', 'admin@demo.local')
    except ValueError:
        pass
    else:
        raise AssertionError('重复送签必须被拒绝')

    # 未算完时不在可送签前缀内的批次不能提前签核。
    early = engine.evaluate(0, [])
    try:
        engine.sign(early, final['batches'][0]['change_id'], '提前送签', 'admin@demo.local')
    except ValueError:
        pass
    else:
        raise AssertionError('未锁定批次不能提前送签')

    # 同一森林重建后续跑：指纹一致、进度恢复、已签批次不重复。
    resumed = ProgressiveRun(rows, {})
    assert resumed.forest_fingerprint == engine.forest_fingerprint
    resumed_snapshot = resumed.evaluate(3, signed_batches)
    assert resumed_snapshot['trees_computed'] == 3 * MAX_TREES_PER_SEGMENT
    assert resumed_snapshot['signed_batch_count'] == len(signed_batches)

    print('domain_checks OK:')
    print(f'  分段数={engine.segment_total}，每段上限={MAX_TREES_PER_SEGMENT} 棵树')
    print(f'  全算回查批次={len(final["batches"])}，与同步管线主条/档位/顺序一致')
    print(f'  已签批次={len(signed_batches)}，待算批次=0')
    print(f'  森林指纹={engine.forest_fingerprint}，中断续跑与重复送签防护通过')


if __name__ == '__main__':
    sys.exit(main())

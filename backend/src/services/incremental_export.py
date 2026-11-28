"""分段回查单导出：已送签与待算批次分行标注，签核时刻分数范围随单保留。"""

from fastapi import HTTPException

from src.utils.csv_files import write_rows

EXPORT_COLUMNS = [
    'handoff_state', 'queue_rank', 'priority', 'change_id', 'tank_id', 'strip_id',
    'sampled_at', 'score_low', 'score_high', 'score_range_signed',
    'current_hits_lower', 'current_hits_upper', 'strip_count',
    'route', 'owner', 'respond_by', 'next_step', 'reference_strip',
    'signed_at_segment', 'signed_by', 'sign_note', 'signature',
]

STATE_LABELS = {
    'signed': '已签核',
    'ready_to_sign': '待签核',
    'pending': '待算',
}


def export_handoff_csv(run):
    state = run.result
    if not state or state.get('mode') != 'incremental':
        raise LookupError('找不到分段评分运行')
    snapshot = state['latest']
    if snapshot is None:
        raise HTTPException(409, '尚未计算任何分段，暂无可导出的回查单')
    rows = []
    for batch in snapshot['batches']:
        row = {key: batch.get(key) for key in EXPORT_COLUMNS if key != 'handoff_state'}
        row['handoff_state'] = STATE_LABELS.get(batch['state'], batch['state'])
        if isinstance(row.get('score_range_signed'), (list, tuple)):
            row['score_range_signed'] = ' / '.join(f'{value:.6f}' for value in row['score_range_signed'])
        for key in ('score_low', 'score_high'):
            if row.get(key) is not None:
                row[key] = f'{row[key]:.6f}'
        rows.append(row)
    return write_rows(EXPORT_COLUMNS, rows)

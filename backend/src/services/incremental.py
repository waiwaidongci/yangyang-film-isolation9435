"""分段评分运行的持久化与续跑。

运行状态保存在 `analysis_runs.result` 的增量负载中，进度（已算分段、已送签批次）
随时落库；中断后用同一台账行和设置重建冻结森林，按已落库分段继续推进，重试不会
重复送签。
"""

from fastapi import HTTPException
from sqlalchemy.orm.attributes import flag_modified

from src.constants.workflow import RunStatus
from src.domain.engine import ProgressiveRun
from src.models.run import Run
from src.services.catalog import get_dataset
from src.services.runs import validate_settings
from src.utils.time import utc_stamp


def _load_engine(session, run):
    settings = validate_settings(run.settings)
    rows = get_dataset(session, run.dataset_id).rows
    return ProgressiveRun(rows, settings)


def create_incremental_run(session, payload, actor):
    rows = get_dataset(session, payload.dataset_id).rows
    settings = validate_settings(payload.settings)
    session.rollback()
    try:
        engine = ProgressiveRun(rows, settings)
    except ValueError as error:
        run = Run(label=payload.label, dataset_id=payload.dataset_id, created_by=actor.id,
                  created_at=utc_stamp(), settings=settings, result=None, error=str(error),
                  status=RunStatus.FAILED)
        session.add(run)
        session.commit()
        raise
    state = {
        'mode': 'incremental',
        'segment': 0,
        'segment_total': engine.segment_total,
        'forest_fingerprint': engine.forest_fingerprint,
        'signed_batches': [],
        'history': [],
        'latest': None,
    }
    run = Run(label=payload.label, dataset_id=payload.dataset_id, created_by=actor.id,
              created_at=utc_stamp(), settings=settings, result=state, error=None,
              status=RunStatus.SCORING)
    session.add(run)
    session.commit()
    return run


def get_incremental_run(session, run_id, actor):
    run = session.get(Run, run_id)
    if run is None or not (run.result or {}).get('mode') == 'incremental':
        raise LookupError('找不到分段评分运行')
    return run


def advance(session, run_id, actor, max_segments=1):
    run = get_incremental_run(session, run_id, actor)
    if run.status == RunStatus.FAILED:
        raise HTTPException(409, '运行已失败，无法继续评分')
    state = run.result
    engine = _load_engine(session, run)
    if engine.forest_fingerprint != state['forest_fingerprint']:
        raise HTTPException(409, '冻结森林指纹与进度不一致，拒绝在不同森林上续跑')

    target_segment = min(state['segment'] + max(1, max_segments), state['segment_total'])
    for segment in range(state['segment'] + 1, target_segment + 1):
        snapshot = engine.evaluate(segment, state['signed_batches'])
        state['segment'] = segment
        state['latest'] = snapshot
        state['history'].append({
            'segment': segment,
            'trees_computed': snapshot['trees_computed'],
            'ready_batch_count': snapshot['ready_batch_count'],
            'signed_batch_count': snapshot['signed_batch_count'],
            'pending_batch_count': snapshot['pending_batch_count'],
            'recorded_at': utc_stamp(),
        })
    state['segment_total'] = engine.segment_total
    run.status = (
        RunStatus.COMPLETED
        if state['segment'] >= state['segment_total']
        else (RunStatus.SIGNED if state['signed_batches'] else RunStatus.SCORING)
    )
    flag_modified(run, 'result')
    session.commit()
    return run, state['latest']


def sign_batch(session, run_id, change_id, note, actor):
    run = get_incremental_run(session, run_id, actor)
    state = run.result
    if any(item['change_id'] == change_id for item in state['signed_batches']):
        raise HTTPException(409, '该批次已送签，签核只追加不重复')
    engine = _load_engine(session, run)
    if engine.forest_fingerprint != state['forest_fingerprint']:
        raise HTTPException(409, '冻结森林指纹与进度不一致，拒绝签核')
    snapshot = engine.evaluate(state['segment'], state['signed_batches'])
    signed = engine.sign(snapshot, change_id, note, actor.email)
    state['signed_batches'].append(signed)
    state['latest'] = engine.evaluate(state['segment'], state['signed_batches'])
    run.status = RunStatus.SIGNED if state['segment'] < state['segment_total'] else RunStatus.COMPLETED
    flag_modified(run, 'result')
    session.commit()
    return run, signed


def detail_view(run):
    state = run.result
    latest = state['latest']
    return {
        'id': run.id,
        'label': run.label,
        'dataset_id': run.dataset_id,
        'created_at': run.created_at,
        'status': run.status,
        'settings': run.settings,
        'mode': 'incremental',
        'segment': state['segment'],
        'segment_total': state['segment_total'],
        'forest_fingerprint': state['forest_fingerprint'],
        'signed_batches': state['signed_batches'],
        'progress_history': state['history'],
        'snapshot': latest,
    }

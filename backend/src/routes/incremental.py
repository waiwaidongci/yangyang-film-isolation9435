from fastapi import APIRouter
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.schemas.incremental import AdvanceRequest, IncrementalRunCreate, SignBatchRequest
from src.schemas.runs import RunInfo
from src.services import incremental
from src.services.incremental_export import export_handoff_csv
from src.services.runs import run_info
from src.models.review import Review

router = APIRouter(prefix='/incremental-runs')


@router.post('', response_model=RunInfo, status_code=201)
def create(payload: IncrementalRunCreate, session: Db, actor: Writer):
    run = incremental.create_incremental_run(session, payload, actor)
    return run_info(run, None)


@router.post('/{run_id}/advance')
def advance(run_id: int, payload: AdvanceRequest, session: Db, actor: Writer):
    run, snapshot = incremental.advance(session, run_id, actor, payload.max_segments)
    return incremental.detail_view(run)


@router.post('/{run_id}/sign-batch', status_code=201)
def sign_batch(run_id: int, payload: SignBatchRequest, session: Db, actor: Admin):
    run, signed = incremental.sign_batch(session, run_id, payload.change_id, payload.note, actor)
    return {'signed': signed, 'run': incremental.detail_view(run)}


@router.get('/{run_id}')
def detail(run_id: int, session: Db, actor: Actor):
    run = incremental.get_incremental_run(session, run_id, actor)
    review = session.get(Review, run.id)
    return {**incremental.detail_view(run),
            'decision': review.decision if review else None}


@router.get('/{run_id}/export/handoff')
def export_handoff(run_id: int, session: Db, actor: Actor):
    run = incremental.get_incremental_run(session, run_id, actor)
    csv_text = export_handoff_csv(run)
    return Response(
        csv_text, media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="incremental-run-{run_id}-handoff.csv"'},
    )

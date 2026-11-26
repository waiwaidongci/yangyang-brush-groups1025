from fastapi import APIRouter

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.schemas.governance import (
    EvaluationCreate,
    EvaluationInfo,
    GroupingModelInfo,
    ModelFitCreate,
)
from src.services import model_gov

router = APIRouter(prefix='/model-governance')


@router.get('/models', response_model=list[GroupingModelInfo])
def models(session: Db, actor: Actor):
    return model_gov.list_models(session, actor)


@router.post('/models', response_model=GroupingModelInfo, status_code=201)
def fit_model(payload: ModelFitCreate, session: Db, actor: Writer):
    return model_gov.fit_model(session, payload, actor)


@router.get('/evaluations', response_model=list[EvaluationInfo])
def evaluations(session: Db, actor: Actor):
    return model_gov.list_evaluations(session)


@router.post('/evaluations', response_model=EvaluationInfo, status_code=201)
def evaluate(payload: EvaluationCreate, session: Db, actor: Writer):
    return model_gov.create_evaluation(session, payload, actor)


@router.get('/evaluations/{evaluation_id}')
def evaluation_detail(evaluation_id: int, session: Db, actor: Actor):
    return model_gov.evaluation_info(model_gov.get_evaluation(session, evaluation_id))


@router.post('/evaluations/{evaluation_id}/recompute')
def recompute(evaluation_id: int, session: Db, actor: Admin):
    return model_gov.recompute_evaluation(session, evaluation_id)

"""分组模型版本治理服务：冻结拟合、留样评估、换版与历史重算。"""
import hashlib
import json
import logging
import time

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, OperationalError

from src.domain.governance import (
    FrozenGroupingModel,
    evaluate_switch,
    fit_grouping_model,
    replay_evaluation,
    validate_holdout_rows,
)
from src.models.governance import GroupingModel, ModelEvaluation
from src.services.catalog import get_dataset
from src.utils.time import utc_stamp


# SQLite 写事务互相等待的应用层重试上限。
_MAX_LOCK_RETRIES = 5


def _checksum(rows) -> str:
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def model_info(model: GroupingModel) -> dict:
    return {
        'id': model.id, 'version': model.version, 'name': model.name,
        'training_dataset_id': model.training_dataset_id,
        'training_checksum': model.training_checksum,
        'created_at': model.created_at, 'is_active': model.is_active,
        'settings': model.settings, 'note': model.note,
        'groups': model.artifact['groups'], 'weight': model.artifact['weight'],
        'selected_start': model.artifact['selected_start'],
        'converged': model.artifact['converged'],
    }


def list_models(session, actor=None):
    statement = select(GroupingModel).order_by(GroupingModel.version.desc()).limit(100)
    return [model_info(model) for model in session.scalars(statement)]


def get_active_model(session) -> GroupingModel | None:
    return session.scalar(select(GroupingModel).where(GroupingModel.is_active.is_(True)))


def get_model_or_404(session, model_id) -> GroupingModel:
    model = session.get(GroupingModel, model_id)
    if model is None:
        raise LookupError('找不到分组模型版本')
    return model


def fit_model(session, payload, actor) -> dict:
    dataset = get_dataset(session, payload.dataset_id)
    if dataset.is_holdout:
        raise ValueError('留样台账不得参与模型拟合，请选择非留样训练台账')
    created_at = utc_stamp()
    # 版本号在事务内取最大值加一；并发重号由 version 唯一约束兜底并报错。
    current_max = session.scalar(select(func.max(GroupingModel.version))) or 0
    version = current_max + 1
    try:
        frozen = fit_grouping_model(
            dataset.rows, payload.settings, dataset.id, dataset.checksum,
            payload.name, version, created_at,
        )
    except ValueError:
        raise
    model = GroupingModel(
        version=version, name=payload.name, training_dataset_id=dataset.id,
        training_checksum=dataset.checksum, created_by=actor.id, created_at=created_at,
        is_active=False, settings=payload.settings, artifact=frozen.to_artifact(),
        note=payload.note,
    )
    # 首个模型自动成为现用版本，后续版本必须通过留样评估换版。
    if get_active_model(session) is None:
        model.is_active = True
    session.add(model)
    try:
        session.commit()
    except IntegrityError as error:
        session.rollback()
        raise HTTPException(409, '模型版本冲突或已存在同名模型，请重试') from error
    return model_info(model)


def evaluation_info(evaluation: ModelEvaluation) -> dict:
    return {
        'id': evaluation.id, 'idempotency_key': evaluation.idempotency_key,
        'holdout_dataset_id': evaluation.holdout_dataset_id,
        'holdout_checksum': evaluation.holdout_checksum,
        'incumbent_version': evaluation.incumbent_version,
        'candidate_version': evaluation.candidate_version,
        'created_at': evaluation.created_at, 'status': evaluation.status,
        'should_switch': evaluation.should_switch, 'reason': evaluation.reason,
        'promoted_model_id': evaluation.promoted_model_id,
        'result': evaluation.result, 'error': evaluation.error,
    }


def list_evaluations(session):
    statement = select(ModelEvaluation).order_by(ModelEvaluation.id.desc()).limit(100)
    return [evaluation_info(item) for item in session.scalars(statement)]


def _find_by_idempotency_key(session, key):
    return session.scalar(select(ModelEvaluation)
                          .where(ModelEvaluation.idempotency_key == key))


def create_evaluation(session, payload, actor) -> dict:
    # 重试不重复换版：同一幂等键直接返回首次评估结果。
    existing = _find_by_idempotency_key(session, payload.idempotency_key)
    if existing is not None:
        return evaluation_info(existing)

    holdout = get_dataset(session, payload.holdout_dataset_id)
    if not holdout.is_holdout:
        raise ValueError('模型选型评估必须使用留样台账')
    candidate = get_model_or_404(session, payload.candidate_model_id)

    last_lock_error = None
    for attempt in range(_MAX_LOCK_RETRIES):
        try:
            # 整个判定与换版在一个写事务内；SQLite 写锁 + active 部分唯一索引
            # 保证并发评估不会双重换版。
            incumbent = get_active_model(session)
            if incumbent is None:
                session.rollback()
                raise LookupError('还没有现用模型，无法做留样对比评估')
            if candidate.id == incumbent.id:
                session.rollback()
                raise ValueError('候选模型与现用模型相同，无需评估')

            holdout_checksum = _checksum(validate_holdout_rows(holdout.rows))
            if holdout_checksum != holdout.checksum:
                session.rollback()
                raise ValueError('留样台账校验和异常，请重新导入留样')

            incumbent_artifact = incumbent.artifact
            candidate_artifact = candidate.artifact
            try:
                result = evaluate_switch(
                    holdout.rows,
                    FrozenGroupingModel.from_artifact(incumbent_artifact),
                    FrozenGroupingModel.from_artifact(candidate_artifact),
                )
            except ValueError:
                session.rollback()
                raise
            except Exception:
                logging.getLogger(__name__).exception('留样评估失败')
                session.rollback()
                raise HTTPException(500, '留样评估遇到内部错误')

            should_switch = result['should_switch']
            evaluation = ModelEvaluation(
                idempotency_key=payload.idempotency_key,
                holdout_dataset_id=holdout.id, holdout_checksum=holdout.checksum,
                incumbent_version=incumbent.version, candidate_version=candidate.version,
                created_by=actor.id, created_at=utc_stamp(),
                status='promoted' if should_switch else 'retained',
                should_switch=should_switch, result=result, error=None,
                incumbent_artifact=incumbent_artifact, candidate_artifact=candidate_artifact,
                promoted_model_id=candidate.id if should_switch else None,
                reason=result['reason'],
            )
            session.add(evaluation)

            if should_switch:
                # 换版：旧模型退出 active，候选模型成为现用（部分唯一索引兜底）。
                incumbent.is_active = False
                candidate.is_active = True
                # 先 flush 取得新评估主键，再把以旧模型为基准的其它历史评估作废。
                # 注意不能用 id != evaluation.id：commit 前主键为 None，该比较对所有
                # 行（含当前评估自身）都为真，会把本次评估也错误作废。
                session.flush()
                stale = session.scalars(select(ModelEvaluation).where(
                    ModelEvaluation.incumbent_version == incumbent.version,
                    ModelEvaluation.id != evaluation.id,
                    ModelEvaluation.status.in_(['promoted', 'retained']),
                )).all()
                for item in stale:
                    item.status = 'superseded_baseline'
                    item.reason = (
                        f'现用模型已由 V{incumbent.version} 换为 V{candidate.version}，'
                        '旧基准下的评估结果作废，分数仍可按当时工件重算。'
                    )

            session.commit()
            return evaluation_info(evaluation)
        except IntegrityError:
            session.rollback()
            # 并发下幂等键冲突时回到首次结果，保证重试不重复换版。
            first = _find_by_idempotency_key(session, payload.idempotency_key)
            if first is not None:
                return evaluation_info(first)
            raise HTTPException(409, '评估请求冲突，请更换幂等键后重试')
        except OperationalError as error:
            session.rollback()
            if 'locked' not in str(error).lower() or attempt == _MAX_LOCK_RETRIES - 1:
                raise
            last_lock_error = error
            time.sleep(0.05 * (attempt + 1))
    raise HTTPException(409, '模型评估并发冲突，请稍后重试') from last_lock_error


def get_evaluation(session, evaluation_id) -> ModelEvaluation:
    evaluation = session.get(ModelEvaluation, evaluation_id)
    if evaluation is None:
        raise LookupError('找不到模型评估记录')
    return evaluation


def recompute_evaluation(session, evaluation_id) -> dict:
    """按评估当时冻结的模型工件与留样重算分数，与存档结果逐项核对。"""
    evaluation = get_evaluation(session, evaluation_id)
    holdout = get_dataset(session, evaluation.holdout_dataset_id)
    if holdout.checksum != evaluation.holdout_checksum:
        raise HTTPException(409, '留样台账在评估后发生变化，无法按当时留样重算')
    replayed = replay_evaluation(holdout.rows,
                                 evaluation.incumbent_artifact,
                                 evaluation.candidate_artifact)
    return {
        'evaluation_id': evaluation.id,
        'archived_status': evaluation.status,
        'archived_should_switch': evaluation.should_switch,
        'replayed': replayed,
        'matches_archived': _same_scores(replayed, evaluation.result),
    }


def _same_scores(replayed, archived) -> bool:
    for side in ('incumbent', 'candidate'):
        new_bundles = replayed[side]['bundles']
        old_bundles = archived[side]['bundles']
        if len(new_bundles) != len(old_bundles):
            return False
        for new_item, old_item in zip(sorted(new_bundles, key=lambda item: item['id']),
                                      sorted(old_bundles, key=lambda item: item['id'])):
            if new_item['id'] != old_item['id']:
                return False
            if abs(new_item['distance'] - old_item['distance']) > 1e-9:
                return False
            if new_item['group'] != old_item['group']:
                return False
    return replayed['should_switch'] == archived['should_switch']

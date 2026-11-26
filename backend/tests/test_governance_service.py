"""留样模型治理的服务层、并发与重算测试。

运行：PYTHONPATH=. python -m unittest tests.test_governance_service -v
"""
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace

# 默认值，实际引擎在 setUpClass 由 _db_helper 重绑定到类专属临时库。
_TMP = tempfile.TemporaryDirectory()
os.environ.setdefault('DATABASE_URL',
                      f'sqlite:///{os.path.join(_TMP.name, "gov-default.db")}')
os.environ.setdefault('JWT_SECRET', 'test-secret')

from sqlalchemy import select  # noqa: E402

from src.models.account import Account  # noqa: E402
from src.models.governance import GroupingModel, ModelEvaluation  # noqa: E402
from src.schemas.datasets import DatasetImport  # noqa: E402
from src.services import model_gov  # noqa: E402
from src.services.catalog import import_dataset  # noqa: E402
from src.utils.security import hash_password  # noqa: E402
from tests._db_helper import rebind_database  # noqa: E402


TRAIN_CSV = """id,bristle_length_mm,bundle_diameter_mm,bristle_count,material,process_use
T-01,18.1,2.41,81,棕榈纤维,细槽清扫
T-02,18.2,2.42,82,棕榈纤维,细槽清扫
T-03,18.3,2.43,83,棕榈纤维,细槽清扫
T-04,26.1,3.31,137,尼龙610,板面扫灰
T-05,26.2,3.32,138,尼龙610,板面扫灰
T-06,26.3,3.33,139,尼龙610,板面扫灰
T-07,34.1,4.31,201,棕榈纤维,粗面刷洗
T-08,34.2,4.32,202,棕榈纤维,粗面刷洗
T-09,34.3,4.33,203,棕榈纤维,粗面刷洗
T-10,43.1,5.61,281,剑麻纤维,粗面刷洗
T-11,43.2,5.62,282,剑麻纤维,粗面刷洗
T-12,43.3,5.63,283,剑麻纤维,粗面刷洗
"""

HOLDOUT_CSV = """id,bristle_length_mm,bundle_diameter_mm,bristle_count,material,process_use
H-01,18.15,2.41,81,棕榈纤维,细槽清扫
H-02,18.25,2.42,82,棕榈纤维,细槽清扫
H-03,26.15,3.31,137,尼龙610,板面扫灰
H-04,26.25,3.32,138,尼龙610,板面扫灰
H-05,43.15,5.61,281,剑麻纤维,粗面刷洗
H-06,43.25,5.62,282,剑麻纤维,粗面刷洗
"""

# 改进训练台账：剑麻组中心更贴近留样，使剑麻纤维平均成本下降、其余毛料持平。
IMPROVED_TRAIN_CSV = """id,bristle_length_mm,bundle_diameter_mm,bristle_count,material,process_use
T-01,18.1,2.41,81,棕榈纤维,细槽清扫
T-02,18.2,2.42,82,棕榈纤维,细槽清扫
T-03,18.3,2.43,83,棕榈纤维,细槽清扫
T-04,26.1,3.31,137,尼龙610,板面扫灰
T-05,26.2,3.32,138,尼龙610,板面扫灰
T-06,26.3,3.33,139,尼龙610,板面扫灰
T-07,34.1,4.31,201,棕榈纤维,粗面刷洗
T-08,34.2,4.32,202,棕榈纤维,粗面刷洗
T-09,34.3,4.33,203,棕榈纤维,粗面刷洗
C-10,43.15,5.61,281,剑麻纤维,粗面刷洗
C-11,43.25,5.62,282,剑麻纤维,粗面刷洗
C-12,43.20,5.62,282,剑麻纤维,粗面刷洗
"""


class GovernanceServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Session = rebind_database('gov-service')
        with cls.Session.begin() as session:
            cls.actor = Account(email='analyst@test.local', role='analyst',
                                password_hash=hash_password('pw'))
            session.add(cls.actor)
            session.flush()
            cls.actor_id = cls.actor.id

    @classmethod
    def tearDownClass(cls):
        pass

    def setUp(self):
        self.tag = f'{self._testMethodName}-{id(self)}'
        suffix = self.tag
        with self.Session() as session:
            self.training = import_dataset(
                session,
                DatasetImport(name=f'train-{suffix}.csv', csv=TRAIN_CSV, is_holdout=False),
                self.actor_id,
            )
            self.improved_training = import_dataset(
                session,
                DatasetImport(name=f'improved-{suffix}.csv', csv=IMPROVED_TRAIN_CSV,
                              is_holdout=False),
                self.actor_id,
            )
            self.holdout = import_dataset(
                session,
                DatasetImport(name=f'holdout-{suffix}.csv', csv=HOLDOUT_CSV, is_holdout=True),
                self.actor_id,
            )

    def _actor(self):
        return SimpleNamespace(id=self.actor_id, role='analyst')

    def _fit(self, name, weight=1.5, starts=4, dataset_id=None, make_active=False):
        payload = SimpleNamespace(
            name=name, dataset_id=dataset_id or self.training['id'],
            settings={'groups': 4, 'category_weight': weight, 'starts': starts}, note=None,
        )
        with self.Session() as session:
            info = model_gov.fit_model(session, payload, self._actor())
            if make_active:
                active = model_gov.get_active_model(session)
                if active is not None:
                    active.is_active = False
                session.get(GroupingModel, info['id']).is_active = True
                session.commit()
                info = model_gov.model_info(session.get(GroupingModel, info['id']))
            return info

    def test_holdout_cannot_be_used_for_fitting(self):
        payload = SimpleNamespace(name='bad', dataset_id=self.holdout['id'],
                                  settings={'groups': 4, 'starts': 3}, note=None)
        with self.Session() as session:
            with self.assertRaises(ValueError):
                model_gov.fit_model(session, payload, self._actor())

    def test_first_model_becomes_active_and_evaluation_flows(self):
        v1 = self._fit('V1', weight=1.5, make_active=True)
        self.assertTrue(v1['is_active'])
        v2 = self._fit('V2', weight=2.0)
        self.assertFalse(v2['is_active'])

        payload = SimpleNamespace(idempotency_key=f'eval-0001-{self.tag}',
                                  holdout_dataset_id=self.holdout['id'],
                                  candidate_model_id=v2['id'])
        with self.Session() as session:
            result = model_gov.create_evaluation(session, payload, self._actor())

        # 同工件结论应可重算且一致。
        with self.Session() as session:
            replay = model_gov.recompute_evaluation(session, result['id'])
        self.assertTrue(replay['matches_archived'])

        with self.Session() as session:
            active = model_gov.get_active_model(session)
            if result['should_switch']:
                self.assertEqual(active.version, v2['version'])
                self.assertEqual(result['status'], 'promoted')
            else:
                self.assertEqual(active.version, v1['version'])
                self.assertEqual(result['status'], 'retained')

    def test_idempotent_retry_does_not_switch_twice(self):
        self._fit('V1b', weight=1.5, make_active=True)
        # 用更贴近留样的改进台账构造候选，确保满足换版门槛。
        v2 = self._fit('V2b', weight=1.5, dataset_id=self.improved_training['id'])
        key = f'eval-idem-0002-{self.tag}'
        payload = SimpleNamespace(idempotency_key=key,
                                  holdout_dataset_id=self.holdout['id'],
                                  candidate_model_id=v2['id'])
        with self.Session() as session:
            first = model_gov.create_evaluation(session, payload, self._actor())
        self.assertTrue(first['should_switch'])
        # 回归：换版评估自身必须是 promoted，不能被作废逻辑误伤为 superseded_baseline。
        self.assertEqual(first['status'], 'promoted')
        with self.Session() as session:
            second = model_gov.create_evaluation(session, payload, self._actor())
        self.assertEqual(first['id'], second['id'])
        self.assertEqual(second['status'], 'promoted')
        with self.Session() as session:
            evaluations = session.scalars(select(ModelEvaluation)
                                          .where(ModelEvaluation.idempotency_key == key)).all()
        self.assertEqual(len(evaluations), 1)

    def test_switch_invalidates_older_baseline_evaluations(self):
        self._fit('V1c', weight=1.5, make_active=True)
        # 第一条评估：会被拒绝（保留现用）的高权重候选。
        v2 = self._fit('V2c', weight=2.0)
        # 第二条评估：满足换版门槛的改进台账候选。
        v3 = self._fit('V3c', weight=1.5, dataset_id=self.improved_training['id'])

        with self.Session() as session:
            first = model_gov.create_evaluation(
                session,
                SimpleNamespace(idempotency_key=f'eval-chain-1-{self.tag}',
                                holdout_dataset_id=self.holdout['id'],
                                candidate_model_id=v2['id']),
                self._actor(),
            )
        self.assertFalse(first['should_switch'])
        self.assertEqual(first['status'], 'retained')

        with self.Session() as session:
            second = model_gov.create_evaluation(
                session,
                SimpleNamespace(idempotency_key=f'eval-chain-2-{self.tag}',
                                holdout_dataset_id=self.holdout['id'],
                                candidate_model_id=v3['id']),
                self._actor(),
            )
        self.assertTrue(second['should_switch'])

        # 换版后，以旧现用模型为基准的首条评估必须作废。
        with self.Session() as session:
            old = session.get(ModelEvaluation, first['id'])
            active = model_gov.get_active_model(session)
        self.assertEqual(old.status, 'superseded_baseline')
        self.assertEqual(active.version, v3['version'])
        # 作废记录的工件仍可按当时模型与留样重算。
        with self.Session() as session:
            replay = model_gov.recompute_evaluation(session, first['id'])
        self.assertTrue(replay['matches_archived'])

    def test_non_holdout_dataset_rejected_for_evaluation(self):
        v1 = self._fit('V1d')
        payload = SimpleNamespace(idempotency_key=f'eval-bad-ds-{self.tag}',
                                  holdout_dataset_id=self.training['id'],
                                  candidate_model_id=v1['id'] + 1)
        with self.Session() as session:
            with self.assertRaises(ValueError):
                model_gov.create_evaluation(session, payload, self._actor())

    def test_concurrent_evaluations_serialize_without_double_switch(self):
        v1 = self._fit('V1e', weight=1.5, make_active=True)
        candidates = []
        for index, weight in enumerate((0.1, 0.2, 0.3), start=1):
            candidates.append(self._fit(f'V1e-c{index}', weight=weight))

        errors = []
        results = []
        keys = [f'conc-{self.tag}-{i}' for i in range(len(candidates))]
        barrier = threading.Barrier(len(candidates))

        def worker(candidate, key):
            try:
                with self.Session() as session:
                    barrier.wait()
                    outcome = model_gov.create_evaluation(
                        session,
                        SimpleNamespace(idempotency_key=key,
                                        holdout_dataset_id=self.holdout['id'],
                                        candidate_model_id=candidate['id']),
                        self._actor(),
                    )
                    results.append(outcome)
            except Exception as error:  # noqa: BLE001
                errors.append((type(error).__name__, str(error)))

        threads = [threading.Thread(target=worker, args=(candidate, key))
                   for candidate, key in zip(candidates, keys)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # 无论如何，数据库里至多一个现用模型。
        with self.Session() as session:
            active = session.scalars(select(GroupingModel)
                                     .where(GroupingModel.is_active.is_(True))).all()
        self.assertEqual(len(active), 1)
        # 本用例的每个幂等键各产生一条评估，且没有重复换版。
        with self.Session() as session:
            mine = session.scalars(select(ModelEvaluation)
                                   .where(ModelEvaluation.idempotency_key.in_(keys))).all()
        self.assertEqual(len(mine), len(candidates))
        # 不允许出现未被捕获的锁错误。
        self.assertFalse(any(name == 'OperationalError' for name, _ in errors), errors)


if __name__ == '__main__':
    unittest.main()

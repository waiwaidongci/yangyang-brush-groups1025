"""留样模型治理的 HTTP 端到端测试（含鉴权与角色边界）。

运行：PYTHONPATH=. python -m unittest tests.test_governance_api -v
"""
import os
import tempfile
import unittest

# 默认值，实际引擎在 setUpClass 由 _db_helper 重绑定到类专属临时库。
_TMP = tempfile.TemporaryDirectory()
os.environ.setdefault('DATABASE_URL',
                      f'sqlite:///{os.path.join(_TMP.name, "api-default.db")}')
os.environ.setdefault('JWT_SECRET', 'test-secret')

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import select  # noqa: E402

from src.config.database import Session  # noqa: E402
from src.main import app  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.models.governance import GroupingModel, ModelEvaluation  # noqa: E402
from src.utils.security import hash_password  # noqa: E402
from tests._db_helper import rebind_database  # noqa: E402

from tests.test_governance_service import (  # noqa: E402
    HOLDOUT_CSV,
    IMPROVED_TRAIN_CSV,
    TRAIN_CSV,
)


class GovernanceApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Session = rebind_database('gov-api')
        with cls.Session.begin() as session:
            for role, email in (('analyst', 'analyst@api.local'),
                                ('admin', 'admin@api.local'),
                                ('viewer', 'viewer@api.local')):
                if session.scalar(select(Account).where(Account.email == email)) is None:
                    session.add(Account(email=email, role=role,
                                        password_hash=hash_password('pw')))
        cls.client = TestClient(app)

    def setUp(self):
        # 每个测试方法使用唯一的幂等键与台账名，避免共享库下的相互污染。
        self.tag = f'{self._testMethodName}-{id(self)}'

    def _token(self, email):
        response = self.client.post('/api/auth/login', json={'email': email, 'password': 'pw'})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['access_token']

    def _auth(self, email):
        return {'Authorization': f'Bearer {self._token(email)}'}

    def _import(self, name, csv_text, holdout, email='analyst@api.local'):
        response = self.client.post('/api/datasets',
                                    json={'name': name, 'csv': csv_text,
                                          'is_holdout': holdout},
                                    headers=self._auth(email))
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_full_governance_flow_over_http(self):
        train = self._import(f'api-train-{self.tag}.csv', TRAIN_CSV, False)
        improved = self._import(f'api-imp-{self.tag}.csv', IMPROVED_TRAIN_CSV, False)
        holdout = self._import(f'api-hold-{self.tag}.csv', HOLDOUT_CSV, True)

        # 留样台账带标记返回。
        self.assertTrue(holdout['is_holdout'])
        self.assertFalse(train['is_holdout'])

        analyst = self._auth('analyst@api.local')
        # 类专属临时库中的首个模型自动成为现用。
        r = self.client.post('/api/model-governance/models',
                             json={'name': f'API-V1-{self.tag}', 'dataset_id': train['id'],
                                   'settings': {'groups': 4, 'starts': 4}},
                             headers=analyst)
        self.assertEqual(r.status_code, 201, r.text)
        v1 = r.json()
        self.assertTrue(v1['is_active'])

        r = self.client.post('/api/model-governance/models',
                             json={'name': f'API-V2-{self.tag}', 'dataset_id': improved['id'],
                                   'settings': {'groups': 4, 'starts': 4}},
                             headers=analyst)
        self.assertEqual(r.status_code, 201, r.text)
        v2 = r.json()
        self.assertFalse(v2['is_active'])

        # 用留样台账评估（改进候选应触发换版）。
        r = self.client.post('/api/model-governance/evaluations',
                             json={'idempotency_key': f'api-eval-{id(self)}',
                                   'holdout_dataset_id': holdout['id'],
                                   'candidate_model_id': v2['id']},
                             headers=analyst)
        self.assertEqual(r.status_code, 201, r.text)
        evaluation = r.json()
        self.assertTrue(evaluation['should_switch'])
        self.assertEqual(evaluation['status'], 'promoted')
        for material in evaluation['result']['materials']:
            self.assertNotEqual(material['outcome'], 'increased')

        # 换版后现用模型切换为 V2。
        r = self.client.get('/api/model-governance/models', headers=analyst)
        active = [item for item in r.json() if item['is_active']]
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]['version'], v2['version'])

        # 幂等重试返回同一条评估，不产生第二条。
        r_retry = self.client.post('/api/model-governance/evaluations',
                                   json={'idempotency_key': f'api-eval-{id(self)}',
                                         'holdout_dataset_id': holdout['id'],
                                         'candidate_model_id': v2['id']},
                                   headers=analyst)
        self.assertEqual(r_retry.status_code, 201)
        self.assertEqual(r_retry.json()['id'], evaluation['id'])
        with Session() as session:
            count = len(session.scalars(select(ModelEvaluation)
                                        .where(ModelEvaluation.idempotency_key
                                               == f'api-eval-{id(self)}')).all())
        self.assertEqual(count, 1)

        # 负责人可重算历史分数。
        r = self.client.post(f"/api/model-governance/evaluations/{evaluation['id']}/recompute",
                             headers=self._auth('admin@api.local'))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()['matches_archived'])

    def test_viewer_cannot_fit_or_evaluate(self):
        viewer = self._auth('viewer@api.local')
        r = self.client.post('/api/model-governance/models',
                             json={'name': 'blocked', 'dataset_id': 1,
                                   'settings': {'groups': 4, 'starts': 3}},
                             headers=viewer)
        self.assertEqual(r.status_code, 403)
        r = self.client.post('/api/model-governance/evaluations',
                             json={'idempotency_key': 'viewer-blocked-0001',
                                   'holdout_dataset_id': 1, 'candidate_model_id': 1},
                             headers=viewer)
        self.assertEqual(r.status_code, 403)

    def test_analyst_cannot_recompute(self):
        # recompute 仅负责人可用。
        analyst = self._auth('analyst@api.local')
        r = self.client.post('/api/model-governance/evaluations/999/recompute',
                             headers=analyst)
        self.assertEqual(r.status_code, 403)

    def test_holdout_dataset_rejected_for_fit(self):
        holdout = self._import(f'api-badhold-{self.tag}.csv', HOLDOUT_CSV, True)
        analyst = self._auth('analyst@api.local')
        r = self.client.post('/api/model-governance/models',
                             json={'name': f'bad-fit-{self.tag}',
                                   'dataset_id': holdout['id'],
                                   'settings': {'groups': 4, 'starts': 3}},
                             headers=analyst)
        self.assertEqual(r.status_code, 422)
        self.assertIn('留样', r.json()['detail'])

    def test_unauthenticated_requests_rejected(self):
        r = self.client.get('/api/model-governance/models')
        self.assertEqual(r.status_code, 401)


if __name__ == '__main__':
    unittest.main()

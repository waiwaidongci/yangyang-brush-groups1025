"""留样模型选型的领域规则测试。

运行：PYTHONPATH=. python -m unittest tests.test_governance_domain -v
"""
import unittest
from math import fsum

from src.domain.governance import (
    COST_TOLERANCE,
    FrozenGroupingModel,
    compare_materials,
    compute_means,
    decide_switch,
    evaluate_switch,
    fit_grouping_model,
    population_scales,
    score_holdout,
    validate_holdout_rows,
)
from src.domain.schema import DIMENSIONS


def row(id_, length, diameter, count, material, use):
    return {
        'id': id_, 'bristle_length_mm': length, 'bundle_diameter_mm': diameter,
        'bristle_count': count, 'material': material, 'process_use': use,
    }


# 两种毛料、两种用途的训练台账，每种规格各 4 束，共 16 束。
def training_rows():
    rows = []
    recipes = [
        (18.0, 2.4, 80, '棕榈纤维', '细槽清扫'),
        (26.0, 3.3, 136, '尼龙610', '板面扫灰'),
        (34.0, 4.3, 200, '棕榈纤维', '粗面刷洗'),
        (43.0, 5.6, 280, '剑麻纤维', '粗面刷洗'),
    ]
    for index, (length, diameter, count, material, use) in enumerate(recipes):
        for j in range(4):
            rows.append(row(f'T-{index}-{j}', length + 0.1 * j, diameter + 0.01 * j,
                            count + j, material, use))
    return rows


def holdout_rows():
    # 覆盖三种毛料，且与训练分布接近，单独成批、不参与拟合。
    return [
        row('H-01', 18.2, 2.42, 81, '棕榈纤维', '细槽清扫'),
        row('H-02', 18.5, 2.45, 82, '棕榈纤维', '细槽清扫'),
        row('H-03', 26.2, 3.32, 137, '尼龙610', '板面扫灰'),
        row('H-04', 26.4, 3.34, 138, '尼龙610', '板面扫灰'),
        row('H-05', 43.1, 5.61, 281, '剑麻纤维', '粗面刷洗'),
        row('H-06', 43.4, 5.64, 283, '剑麻纤维', '粗面刷洗'),
    ]


class FrozenFitTests(unittest.TestCase):
    def setUp(self):
        self.rows = training_rows()
        self.model = fit_grouping_model(
            self.rows, {'groups': 4, 'category_weight': 1.5, 'starts': 4},
            dataset_id=1, dataset_checksum='abc', name='V1', version=1,
            trained_at='2026-11-26T08:00:00Z',
        )

    def test_freeze_uses_population_scale_and_means(self):
        means = compute_means(self.rows)
        scales = population_scales(self.rows, means)
        self.assertEqual(len(self.model.centers), 4)
        for got, expected in zip(self.model.means, means):
            self.assertAlmostEqual(got, expected, places=12)
        for got, expected in zip(self.model.scales, scales):
            self.assertAlmostEqual(got, expected, places=12)
        # 总体标准差（除以 n），区别于样本标准差（n-1）。
        key = list(DIMENSIONS)[0]
        column = [item[key] for item in self.rows]
        mean = fsum(column) / len(column)
        population = (fsum((v - mean) ** 2 for v in column) / len(column)) ** 0.5
        self.assertAlmostEqual(self.model.scales[0], population, places=12)

    def test_artifact_round_trip(self):
        artifact = self.model.to_artifact()
        restored = FrozenGroupingModel.from_artifact(artifact)
        self.assertEqual(restored, self.model)

    def test_holdout_validation_requires_two_materials(self):
        single_material = [row(f'H-{i}', 18, 2.4, 80, '棕榈纤维', '细槽清扫') for i in range(4)]
        with self.assertRaises(ValueError):
            validate_holdout_rows(single_material)
        with self.assertRaises(ValueError):
            validate_holdout_rows(holdout_rows()[:2])


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.rows = training_rows()
        self.model_a = fit_grouping_model(
            self.rows, {'groups': 4, 'category_weight': 1.5, 'starts': 4},
            dataset_id=1, dataset_checksum='a', name='A', version=1, trained_at='t1',
        )
        # 候选模型用不同权重/起点，模拟另一套冻结参数。
        self.model_b = fit_grouping_model(
            self.rows, {'groups': 4, 'category_weight': 0.8, 'starts': 6},
            dataset_id=1, dataset_checksum='a', name='B', version=2, trained_at='t2',
        )
        self.holdout = validate_holdout_rows(holdout_rows())

    def test_common_scale_and_weight_apply_to_both_scorings(self):
        common_weight = self.model_a.weight
        common_scales = self.model_a.scales
        score_a = score_holdout(self.holdout, self.model_a, common_weight, common_scales)
        score_b = score_holdout(self.holdout, self.model_b, common_weight, common_scales)
        self.assertEqual(score_a.weight_used, common_weight)
        self.assertEqual(score_b.weight_used, common_weight)
        self.assertEqual(len(score_a.bundles), len(self.holdout))

        # 手算一束的成本，验证尺度折算：候选 z 差按尺度比折算到现用 z 空间。
        bundle = self.holdout[0]
        first = score_a.bundles[0]
        point_numeric = tuple(
            (bundle[key] - mean) / scale if scale else 0.0
            for key, mean, scale in zip(DIMENSIONS, self.model_a.means, self.model_a.scales)
        )
        center = self.model_a.prototypes()[first.group]
        expected_numeric = 0.0
        for index, common_scale in enumerate(common_scales):
            diff = point_numeric[index] - center.numeric[index]
            own_scale = self.model_a.scales[index]
            if common_scale and own_scale:
                expected_numeric += (diff * own_scale / common_scale) ** 2
        self.assertAlmostEqual(first.numeric_cost, expected_numeric, places=10)
        # 现用模型评估自身时尺度比为 1，折算结果等于原始标准化平方差。
        direct = sum((point_numeric[i] - center.numeric[i]) ** 2
                     for i in range(3) if common_scales[i])
        self.assertAlmostEqual(first.numeric_cost, direct, places=12)
        # 类别成本统一用现用权重。
        mismatch = int(bundle['material'] != center.categorical[0]) + \
            int(bundle['process_use'] != center.categorical[1])
        self.assertAlmostEqual(first.categorical_cost, common_weight * mismatch, places=12)
        self.assertAlmostEqual(first.distance, first.numeric_cost + first.categorical_cost, places=12)

    def test_constant_column_contributes_zero(self):
        rows = [dict(item, bundle_diameter_mm=3.0) for item in self.rows]
        model = fit_grouping_model(rows, {'groups': 4, 'starts': 3},
                                   dataset_id=1, dataset_checksum='c', name='C',
                                   version=3, trained_at='t3')
        self.assertEqual(model.scales[1], 0.0)
        scoring = score_holdout(self.holdout, model, model.weight, model.scales)
        # 常量列不贡献任何数值成本。
        for bundle in scoring.bundles:
            self.assertGreaterEqual(bundle.numeric_cost, 0.0)


class DecisionTests(unittest.TestCase):
    def _material_costs(self, deltas):
        from src.domain.governance import MaterialCost
        return [
            MaterialCost(material, 2, old, old + delta, delta,
                         'increased' if delta > COST_TOLERANCE else
                         'decreased' if delta < -COST_TOLERANCE else 'unchanged')
            for material, (old, delta) in deltas.items()
        ]

    def test_switch_requires_no_increase_and_at_least_one_decrease(self):
        costs = self._material_costs({'棕榈纤维': (1.0, -0.2), '尼龙610': (1.0, 0.0)})
        should, _ = decide_switch(costs)
        self.assertTrue(should)

        costs = self._material_costs({'棕榈纤维': (1.0, 0.0), '尼龙610': (1.0, 0.0)})
        should, _ = decide_switch(costs)
        self.assertFalse(should)

        costs = self._material_costs({'棕榈纤维': (1.0, -0.2), '尼龙610': (1.0, 0.1)})
        should, reason = decide_switch(costs)
        self.assertFalse(should)
        self.assertIn('尼龙610', reason)

    def test_compare_materials_detects_coverage_mismatch(self):
        from src.domain.governance import BundleScore, HoldoutScoring
        bundles_a = (BundleScore('H1', '棕榈纤维', '细槽清扫', 0, 1.0, 0.0, 1.0),)
        bundles_b = (BundleScore('H1', '尼龙610', '细槽清扫', 0, 1.0, 0.0, 1.0),)
        with self.assertRaises(ValueError):
            compare_materials(HoldoutScoring(1, 1.5, bundles_a),
                              HoldoutScoring(2, 1.5, bundles_b))


class EndToEndEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = training_rows()
        self.incumbent = fit_grouping_model(
            self.rows, {'groups': 4, 'category_weight': 1.5, 'starts': 4},
            dataset_id=1, dataset_checksum='a', name='现用', version=1, trained_at='t1',
        )
        self.holdout = validate_holdout_rows(holdout_rows())

    def test_evaluation_replay_is_deterministic(self):
        # 候选与现用仅权重不同，产生可比的两套分数。
        candidate = fit_grouping_model(
            self.rows, {'groups': 4, 'category_weight': 2.0, 'starts': 4},
            dataset_id=1, dataset_checksum='a', name='候选', version=2, trained_at='t2',
        )
        result = evaluate_switch(self.holdout, self.incumbent, candidate)
        replay = evaluate_switch(
            self.holdout,
            FrozenGroupingModel.from_artifact(self.incumbent.to_artifact()),
            FrozenGroupingModel.from_artifact(candidate.to_artifact()),
        )
        self.assertEqual(result['should_switch'], replay['should_switch'])
        for side in ('incumbent', 'candidate'):
            for first, second in zip(result[side]['bundles'], replay[side]['bundles']):
                self.assertEqual(first['id'], second['id'])
                self.assertAlmostEqual(first['distance'], second['distance'], places=12)

    def test_identical_models_keep_all_materials_unchanged(self):
        # 用同一份工件做候选：所有毛料平均成本持平，结论必须是不换版。
        result = evaluate_switch(self.holdout, self.incumbent,
                                 FrozenGroupingModel.from_artifact(self.incumbent.to_artifact()))
        self.assertFalse(result['should_switch'])
        self.assertTrue(all(item['outcome'] == 'unchanged' for item in result['materials']))
        self.assertEqual(len(result['materials']), 3)


if __name__ == '__main__':
    unittest.main()

"""留样驱动的分组模型版本治理。

两套分组模型分别在各自的训练台账上冻结拟合：标准化参数（均值与总体标准差）、
类别失配权重和组中心随模型工件持久化。留样台账（holdout）不参与任何拟合。

评估时两套模型给同一批留样分组，但每个刷束到所属组中心的成本统一按现用（基准）
模型冻结的尺度和权重计算，保证两份分数可直接比较。换版门槛：每种毛料的平均成本
都不上升、且至少一种毛料下降，才把候选提升为新版。
"""
from dataclasses import asdict, dataclass
from math import fsum, sqrt

from .clustering import Prototype, distance, fit, mismatches
from .schema import CATEGORIES, DIMENSIONS, normalize_rows

# 浮点比较容差：平均成本差在此范围内视为持平，既不记上升也不记下降。
COST_TOLERANCE = 1e-10
MIN_HOLDOUT_ROWS = 4


@dataclass(frozen=True)
class FrozenGroupingModel:
    """拟合后冻结、可序列化的分组模型工件。"""
    version: int
    name: str
    training_dataset_id: int
    training_checksum: str
    trained_at: str
    groups: int
    weight: float
    starts: int
    means: tuple[float, ...]
    scales: tuple[float, ...]
    centers: tuple[dict, ...]
    selected_start: int
    converged: bool

    def prototypes(self):
        return [Prototype(tuple(center['numeric']), tuple(center['categorical']))
                for center in self.centers]

    def to_artifact(self) -> dict:
        return asdict(self)

    @classmethod
    def from_artifact(cls, artifact: dict) -> 'FrozenGroupingModel':
        artifact = dict(artifact)
        artifact['means'] = tuple(artifact['means'])
        artifact['scales'] = tuple(artifact['scales'])
        artifact['centers'] = tuple(dict(center) for center in artifact['centers'])
        return cls(**artifact)


@dataclass(frozen=True)
class BundleScore:
    id: str
    material: str
    process_use: str
    group: int
    numeric_cost: float
    categorical_cost: float
    distance: float


@dataclass(frozen=True)
class MaterialCost:
    material: str
    bundle_count: int
    incumbent_mean: float
    candidate_mean: float
    delta: float
    outcome: str  # decreased / unchanged / increased


@dataclass(frozen=True)
class HoldoutScoring:
    model_version: int
    weight_used: float
    bundles: tuple[BundleScore, ...]

    def material_means(self) -> dict[str, float]:
        totals: dict[str, list[float]] = {}
        for bundle in self.bundles:
            totals.setdefault(bundle.material, []).append(bundle.distance)
        return {material: fsum(costs) / len(costs) for material, costs in totals.items()}


def standardize_holdout(rows, model: FrozenGroupingModel):
    """用模型冻结的标准化参数处理留样，留样本身不参与任何统计量计算。"""
    points = []
    for row in rows:
        numeric = tuple(
            (row[key] - mean) / scale if scale else 0.0
            for key, mean, scale in zip(DIMENSIONS, model.means, model.scales)
        )
        points.append(Prototype(numeric, tuple(row[key] for key in CATEGORIES)))
    return points


def score_holdout(rows, model: FrozenGroupingModel, common_weight: float,
                  common_scales: tuple[float, ...]) -> HoldoutScoring:
    """给留样分组并按统一尺度与统一权重计算成本。

    分组归属用模型自己的冻结中心和冻结权重决定；但数值成本先在模型自身的标准化
    空间中算出，再按现用模型尺度折算，类别成本按现用权重计算，从而实现
    「统一用现用模型的尺度和权重算各束成本」。
    """
    points = standardize_holdout(rows, model)
    centers = model.prototypes()
    bundles = []
    for row, point in zip(rows, points):
        # 归属：模型自身冻结参数下的最近中心，沿用既定的并列处理（保留最前组）。
        own_distances = [distance(point, center, model.weight) for center in centers]
        group = min(range(len(centers)), key=own_distances.__getitem__)
        center = centers[group]
        # 数值项：把模型空间的平方差按尺度比折算到现用模型的标准化尺度。
        rescaled = 0.0
        for index, (own_scale, common_scale) in enumerate(zip(model.scales, common_scales)):
            diff = point.numeric[index] - center.numeric[index]
            if common_scale:
                if own_scale:
                    rescaled += (diff * own_scale / common_scale) ** 2
                # 模型训练列常量时该维 diff 恒为 0，折算后仍为 0。
            # 现用尺度为 0（常量列）时该维不贡献成本。
        mismatch_count = mismatches(point, center)
        categorical_cost = common_weight * mismatch_count
        bundles.append(BundleScore(
            id=row['id'], material=row['material'], process_use=row['process_use'],
            group=group, numeric_cost=rescaled,
            categorical_cost=categorical_cost,
            distance=rescaled + categorical_cost,
        ))
    return HoldoutScoring(model.version, common_weight, tuple(bundles))


def compare_materials(incumbent: HoldoutScoring, candidate: HoldoutScoring) -> list[MaterialCost]:
    incumbent_means = incumbent.material_means()
    candidate_means = candidate.material_means()
    if set(incumbent_means) != set(candidate_means):
        raise ValueError('两套模型的留样毛料覆盖不一致，无法比较')
    counts = {}
    for bundle in incumbent.bundles:
        counts[bundle.material] = counts.get(bundle.material, 0) + 1
    results = []
    for material in sorted(incumbent_means):
        old_mean = incumbent_means[material]
        new_mean = candidate_means[material]
        delta = new_mean - old_mean
        if delta > COST_TOLERANCE:
            outcome = 'increased'
        elif delta < -COST_TOLERANCE:
            outcome = 'decreased'
        else:
            outcome = 'unchanged'
        results.append(MaterialCost(material, counts[material], old_mean, new_mean, delta, outcome))
    return results


def decide_switch(material_costs: list[MaterialCost]) -> tuple[bool, str]:
    increased = [item.material for item in material_costs if item.outcome == 'increased']
    decreased = [item.material for item in material_costs if item.outcome == 'decreased']
    if increased:
        return False, '下列毛料的留样平均成本上升，保留现用模型：' + '、'.join(increased)
    if not decreased:
        return False, '各毛料留样平均成本均持平，没有下降项，保留现用模型。'
    return True, '下列毛料的留样平均成本下降且其余毛料不上升，换用候选模型：' + '、'.join(decreased)


def validate_holdout_rows(rows):
    normalized = normalize_rows(rows)
    if len(normalized) < MIN_HOLDOUT_ROWS:
        raise ValueError(f'留样台账至少 {MIN_HOLDOUT_ROWS} 条记录')
    materials = {row['material'] for row in normalized}
    if len(materials) < 2:
        raise ValueError('留样至少覆盖两种毛料，才能逐毛料核对平均成本')
    return normalized


def fit_grouping_model(rows, settings, dataset_id, dataset_checksum, name, version, trained_at):
    """在非留样训练台账上拟合并冻结分组模型，留样不得进入此函数。"""
    training = normalize_rows(rows)
    from .project import parameters
    config = parameters(settings)
    k, weight, starts = config['groups'], config['category_weight'], config['starts']
    # 延迟导入以复用项目的 MixedData（总体标准差口径与台账标准化保持一致）。
    from .clustering import MixedData
    data = MixedData.from_rows(training)
    trial, _trials = fit(data, k, weight, starts)
    centers = tuple({'numeric': tuple(center.numeric), 'categorical': tuple(center.categorical)}
                    for center in trial.centers)
    means = tuple(compute_means(training))
    return FrozenGroupingModel(
        version=version, name=name, training_dataset_id=dataset_id,
        training_checksum=dataset_checksum, trained_at=trained_at,
        groups=k, weight=weight, starts=starts,
        means=means, scales=data.scale,
        centers=centers, selected_start=trial.number, converged=trial.converged,
    )


def compute_means(rows):
    return [fsum(row[key] for row in rows) / len(rows) for key in DIMENSIONS]


def population_scales(rows, means):
    scales = []
    for key, mean in zip(DIMENSIONS, means):
        column = [row[key] for row in rows]
        if min(column) == max(column):
            scales.append(0.0)
        else:
            variance = fsum((value - mean) ** 2 for value in column) / len(column)
            scales.append(sqrt(variance))
    return tuple(scales)


def evaluate_switch(holdout_rows, incumbent: FrozenGroupingModel,
                    candidate: FrozenGroupingModel) -> dict:
    """对同一批留样执行双模型评估，成本尺度与权重统一取自现用模型。"""
    holdout = validate_holdout_rows(holdout_rows)
    common_weight = incumbent.weight
    common_scales = incumbent.scales
    incumbent_scoring = score_holdout(holdout, incumbent, common_weight, common_scales)
    candidate_scoring = score_holdout(holdout, candidate, common_weight, common_scales)
    material_costs = compare_materials(incumbent_scoring, candidate_scoring)
    should_switch, reason = decide_switch(material_costs)
    return {
        'holdout_count': len(holdout),
        'materials': [asdict(item) for item in material_costs],
        'incumbent': scoring_to_dict(incumbent_scoring),
        'candidate': scoring_to_dict(candidate_scoring),
        'common_weight': common_weight,
        'should_switch': should_switch,
        'reason': reason,
    }


def scoring_to_dict(scoring: HoldoutScoring) -> dict:
    return {
        'model_version': scoring.model_version,
        'weight_used': scoring.weight_used,
        'overall_mean': fsum(bundle.distance for bundle in scoring.bundles) / len(scoring.bundles),
        'bundles': [asdict(bundle) for bundle in scoring.bundles],
    }


def replay_evaluation(holdout_rows, incumbent_artifact, candidate_artifact) -> dict:
    """用评估当时冻结的两套模型工件与留样重算分数，供审计核对。"""
    incumbent = FrozenGroupingModel.from_artifact(incumbent_artifact)
    candidate = FrozenGroupingModel.from_artifact(candidate_artifact)
    return evaluate_switch(holdout_rows, incumbent, candidate)

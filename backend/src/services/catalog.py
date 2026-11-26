import hashlib
import json

from sqlalchemy import select

from src.domain.project import normalize_rows, SPEC
from src.models.dataset import Dataset
from src.utils.csv_files import read_rows


def overview(dataset):
    return {'id': dataset.id, 'name': dataset.name, 'checksum': dataset.checksum,
            'count': len(dataset.rows), 'is_holdout': bool(dataset.is_holdout)}


def list_datasets(session):
    return [overview(dataset) for dataset in session.scalars(select(Dataset).order_by(Dataset.id.desc()))]


def get_dataset(session, dataset_id):
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise LookupError('找不到来源台账')
    return dataset


def add_dataset(session, name, rows, owner, is_holdout=False):
    normalized = normalize_rows(rows)
    encoded = json.dumps(normalized, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    dataset = Dataset(name=name, rows=normalized, checksum=hashlib.sha256(encoded).hexdigest(),
                      created_by=owner, is_holdout=is_holdout)
    session.add(dataset)
    session.flush()
    return dataset


def import_dataset(session, payload, owner):
    dataset = add_dataset(session, payload.name,
                          read_rows(payload.csv, SPEC['columns']), owner,
                          is_holdout=payload.is_holdout)
    session.commit()
    return overview(dataset)

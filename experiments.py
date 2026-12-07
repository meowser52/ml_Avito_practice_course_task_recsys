"""Запуск одной модели с замером времени: метрики, параметры и статистика токенизатора в JSON.

python experiments.py --model tiger --split val --epochs 20 --set max_history=20 --out results/val.json
Метрики считает run.evaluate, поэтому они совпадают с run.py при тех же параметрах.
"""
import argparse
import json
import logging
import platform
import time
from dataclasses import asdict, fields
from pathlib import Path

import torch

from run import Popularity, Recommender, evaluate, load_data
from seq_baselines import load_baseline
from submission import TIGER, TigerConfig

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


def parse_overrides(pairs: list[str]) -> dict[str, object]:
    """['max_history=50', ...] -> поля TigerConfig с нужными типами."""
    types = {field.name: type(field.default) for field in fields(TigerConfig)}
    overrides: dict[str, object] = {}
    for pair in pairs:
        key, separator, value = pair.partition('=')
        if not separator or key not in types:
            raise ValueError(f'expected field=value for one of {sorted(types)}, got {pair!r}')
        overrides[key] = types[key](value)
    return overrides


def environment(device: str) -> dict[str, object]:
    return {'python': platform.python_version(), 'torch': str(torch.__version__), 'device': device,
            'threads': torch.get_num_threads(), 'machine': platform.machine()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('baseline', 'tiger', 'bert4rec'), default='tiger')
    parser.add_argument('--split', choices=('val', 'test', 'both'), default='val')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--set', action='append', default=[], metavar='FIELD=VALUE',
                        help='переопределить поле TigerConfig')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--out', type=Path, help='куда записать JSON с результатом')
    parser.add_argument('--save-model', type=Path, help='сохранить обученный TIGER для разбора запроса')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    splits = ('val', 'test') if args.split == 'both' else (args.split,)
    catalog, histories, queries = load_data(args.data_dir, splits)
    record: dict[str, object] = {'model': args.model, 'splits': list(splits)}
    model: Recommender
    started = time.perf_counter()
    if args.model == 'tiger':
        config = TigerConfig(**parse_overrides(args.set))
        model = TIGER(seed=args.seed, config=config).fit(catalog, histories, epochs=args.epochs)
        record |= {'seed': args.seed, 'epochs': args.epochs, 'config': asdict(config),
                   'train_minutes': (time.perf_counter() - started) / 60,
                   'tokenizer': {'codebook_usage': model.codebook_usage,
                                 'collision_share': model.collision_share,
                                 'max_suffix': max(c[-1] for c in model.semantic_ids.values())},
                   'loss_history': model.loss_history}
        if args.save_model:
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model, args.save_model)
    elif args.model == 'bert4rec':
        model = load_baseline('bert4rec', ROOT / 'checkpoints', catalog)
    else:
        model = Popularity().fit(catalog, histories)
        record['train_minutes'] = (time.perf_counter() - started) / 60

    record['metrics'], record['eval_seconds'] = {}, {}
    for name, examples in queries.items():
        started = time.perf_counter()
        record['metrics'][name] = evaluate(model, examples, catalog)
        record['eval_seconds'][name] = time.perf_counter() - started
        logger.info('%s %s %s', args.model, name, record['metrics'][name])
    device = record['config']['device'] if args.model == 'tiger' else 'cpu'
    record['environment'] = environment(device)

    text = json.dumps(record, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()

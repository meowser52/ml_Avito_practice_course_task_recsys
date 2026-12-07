"""Разбор запроса: места цели у TIGER и BERT4Rec и путь её кода в луче TIGER.

python analyze_query.py --model-file artifacts/tiger_h10.pt --split test --query 0
python analyze_query.py --model-file artifacts/tiger_h10.pt --split test --all [--exact]
Обученный TIGER сохраняет experiments.py --save-model.
"""
import argparse
import functools
import json
from collections import Counter
from pathlib import Path

import torch

from run import Recommender, evaluate, load_data
from seq_baselines import load_baseline
from submission import TIGER, beam_search

ROOT = Path(__file__).resolve().parent


def trace_beam(model: TIGER, history: list[int], target: int, beam_size: int) -> list[int | None]:
    """Место префикса цели в луче после каждого шага (None — префикс отброшен)."""
    step = functools.cache(model.step_function(history))  # префиксы повторяются между длинами
    codes = list(model.item_by_id)
    target_code = model.semantic_ids[target]
    places: list[int | None] = []
    for length in range(1, len(target_code) + 1):
        # Луч после length шагов — это поиск по префиксам каталога длины length.
        prefixes = sorted({code[:length] for code in codes})
        beam = beam_search(step, prefixes, beam_size, beam_size)
        prefix = target_code[:length]
        places.append(beam.index(prefix) + 1 if prefix in beam else None)
    return places


def rank_of(ranked: list[int], target: int) -> int | None:
    return ranked.index(target) + 1 if target in ranked else None


class WithoutRated:
    """Диагностика: та же модель, но уже оценённые фильмы убраны из выдачи."""

    def __init__(self, model: Recommender) -> None:
        self.model = model

    def recommend(self, history: list[int], k: int) -> list[int]:
        seen = set(history)
        ranked = self.model.recommend(history, k + len(seen))
        return [item for item in ranked if item not in seen][:k]


def compare_with_exact(model: TIGER, examples: list[tuple[list[int], int]]) -> dict[str, int]:
    """Сколько запросов луч меняет по сравнению с перебором всех кодов каталога (долго)."""
    codes = list(model.item_by_id)
    changed: Counter[str] = Counter()
    for history, target in examples:
        # Луч на весь каталог ничего не отсекает: это точное ранжирование тем же step_function.
        found = beam_search(model.step_function(history), codes, len(codes), 10)
        exact, beam = [model.item_by_id[code] for code in found], model.recommend(history, 10)
        changed['top10_list'] += exact != beam
        changed['target_rank'] += rank_of(exact, target) != rank_of(beam, target)
    return {'queries': len(examples), 'top10_list_differs': changed['top10_list'],
            'target_rank_differs': changed['target_rank']}


def summarize(model: TIGER, bert: Recommender, examples: list[tuple[list[int], int]],
              beam_size: int) -> dict[str, object]:
    """По всей выборке: где луч теряет цель, пересечение попаданий и роль уже оценённых."""
    lost_at: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    rated = Counter()
    for history, target in examples:
        tiger_top, bert_top = model.recommend(history, 10), bert.recommend(history, 10)
        places = trace_beam(model, history, target, beam_size)
        lost_at[next((f'step {i}' for i, place in enumerate(places, 1) if place is None), 'kept')] += 1
        found = (target in tiger_top, target in bert_top)
        hits[{(True, True): 'both', (True, False): 'tiger_only', (False, True): 'bert4rec_only',
              (False, False): 'neither'}[found]] += 1
        recent = set(history[-model.config.max_history:])
        seen = set(history)
        rated['tiger_recent'] += sum(item in recent for item in tiger_top)
        rated['tiger_older'] += sum(item in seen - recent for item in tiger_top)
        rated['bert4rec_all'] += sum(item in seen for item in bert_top)
    return {'queries': len(examples),
            'targets_already_rated': sum(target in history for history, target in examples),
            'target_code_leaves_beam_at': dict(sorted(lost_at.items())),
            'top10_hits': dict(hits),
            'already_rated_in_top10_per_query': {k: v / len(examples) for k, v in rated.items()},
            'metrics_without_rated': {'tiger': evaluate(WithoutRated(model), examples),
                                      'bert4rec': evaluate(WithoutRated(bert), examples)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-file', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--query', type=int, default=0, help='номер запроса в выборке, с нуля')
    parser.add_argument('--all', action='store_true', help='сводка по всем запросам выборки')
    parser.add_argument('--exact', action='store_true',
                        help='вместе с --all: сравнить луч с перебором всех кодов (десятки минут)')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()

    catalog, _, queries = load_data(args.data_dir, (args.split,))
    # Файл создан experiments.py на этой же машине, поэтому полная распаковка допустима.
    model: TIGER = torch.load(args.model_file, weights_only=False)
    bert = load_baseline('bert4rec', ROOT / 'checkpoints', catalog)
    beam_size = max(model.config.beam_size, 10)
    if args.all:
        summary = summarize(model, bert, queries[args.split], beam_size)
        if args.exact:
            summary['beam_vs_exact'] = compare_with_exact(model, queries[args.split])
        print(json.dumps(summary, indent=2))
        return

    history, target = queries[args.split][args.query]
    tiger_top = model.recommend(history, 10)
    bert_top = bert.recommend(history, 10)
    exact = beam_search(model.step_function(history), list(model.item_by_id),
                        len(model.item_by_id), len(model.item_by_id))
    print(json.dumps({
        'split': args.split,
        'query': args.query,
        'history_length': len(history),
        'last_history_items': history[-10:],
        'target': target,
        'target_code': model.semantic_ids[target],
        'tiger_rank_top10': rank_of(tiger_top, target),
        'bert4rec_rank_top10': rank_of(bert_top, target),
        'tiger_rank_without_beam': exact.index(model.semantic_ids[target]) + 1,
        'bert4rec_full_rank': rank_of(bert.recommend(history, len(catalog)), target),
        'beam_size': beam_size,
        'target_prefix_place_after_each_step': trace_beam(model, history, target, beam_size),
        'tiger_top10': tiger_top,
        'tiger_top10_codes': [model.semantic_ids[item] for item in tiger_top],
        'tiger_top10_without_beam': [model.item_by_id[code] for code in exact[:10]],
        'bert4rec_top10': bert_top,
    }))


if __name__ == '__main__':
    main()

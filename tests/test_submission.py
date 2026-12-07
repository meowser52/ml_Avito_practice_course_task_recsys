"""Проверки submission.py: примеры из API.md и крайние случаи. Модели здесь крошечные."""
import dataclasses
import itertools
import math
from collections import Counter

import pytest
import torch

import submission
from submission import (RQVAE, TIGER, TigerConfig, beam_search, make_semantic_ids,
                        residual_quantize)

SMALL = TigerConfig(codebook_size=8, latent_dim=8, tokenizer_hidden=16, tokenizer_steps=100,
                    dim=32, heads=2, ff_dim=64, encoder_layers=1, decoder_layers=1,
                    max_history=4, batch_size=8, min_batches=1, lr=1e-2, dropout=0.0)


def test_residual_quantize_ties_pick_lower_index() -> None:
    x = torch.tensor([[1.0], [3.0]])
    books = torch.tensor([[[0.0], [2.0]], [[0.0], [1.0]]])
    codes, quantized = residual_quantize(x, books)
    assert codes.tolist() == [[0, 1], [1, 1]]
    assert codes.dtype == torch.long
    assert quantized.tolist() == [[1.0], [3.0]]


def test_residual_quantize_matches_naive_loop() -> None:
    torch.manual_seed(0)
    x, books = torch.randn(40, 6), torch.randn(3, 50, 6)
    codes, quantized = residual_quantize(x, books)
    for row in range(len(x)):
        residual, total = x[row], torch.zeros(6)
        for level in range(3):
            distances = [((residual - vector) ** 2).sum().item() for vector in books[level]]
            index = distances.index(min(distances))
            assert codes[row, level].item() == index
            residual = residual - books[level, index]
            total = total + books[level, index]
        assert torch.allclose(quantized[row], total)


def test_make_semantic_ids_orders_by_numeric_id() -> None:
    assert make_semantic_ids({9: (4,), 2: (4,), 5: (1,)}) == {2: (4, 0), 9: (4, 1), 5: (1, 0)}
    assert make_semantic_ids({10: (1, 1), 2: (1, 1), 30: (1, 1)}) == {
        2: (1, 1, 0), 10: (1, 1, 1), 30: (1, 1, 2)}


def test_make_semantic_ids_accepts_tensor_rows() -> None:
    rows = torch.tensor([[1, 2], [1, 2], [0, 1]])
    found = make_semantic_ids({10: rows[0], 3: rows[1], 4: rows[2]})
    assert found == {3: (1, 2, 0), 4: (0, 1, 0), 10: (1, 2, 1)}
    assert all(type(token) is int for code in found.values() for token in code)


def test_beam_search_normalizes_over_full_vocabulary() -> None:
    logits = {(): [0.0, 0.0], (0,): [0.0, 8.0], (1,): [0.0, 0.0]}
    found = beam_search(lambda p: torch.tensor(logits[p]), [(0, 0), (1, 0)], 2, 2)
    assert found == [(1, 0), (0, 0)]


def test_beam_search_accepts_any_collection_of_codes() -> None:
    logits = {(): [0.0, 0.0], (0,): [0.0, 8.0], (1,): [0.0, 0.0]}
    step = lambda p: torch.tensor(logits[p])
    for codes in ({(0, 0), (1, 0)}, {(0, 0): 2, (1, 0): 9}.keys(), [[0, 0], [1, 0]],
                  iter([(0, 0), (1, 0)])):
        assert beam_search(step, codes, 2, 2) == [(1, 0), (0, 0)]


def test_beam_search_breaks_ties_lexicographically() -> None:
    codes = list(itertools.product(range(3), range(3), range(3)))
    found = beam_search(lambda p: torch.zeros(3), codes[::-1], 5, 5)
    assert found == codes[:5]


def test_beam_search_tie_between_parents_ignores_their_order() -> None:
    # (1,) сильнее (0,), но полные оценки (0, 0) и (1, 0) равны: первым идёт меньший код.
    logits = {(): [0.0, math.log(2)], (0,): [math.log(2), 0.0], (1,): [0.0, math.log(2)]}
    found = beam_search(lambda p: torch.tensor(logits[p]), [(1, 0), (0, 0)], 2, 2)
    assert found == [(0, 0), (1, 0)]


def test_beam_search_prunes_after_every_step() -> None:
    # Лучший полный код (1, 1) стоит за слабым первым токеном: луч шириной 1 его теряет.
    logits = {(): [1.0, 0.0], (0,): [0.0, 5.0], (1,): [0.0, 5.0]}
    step = lambda p: torch.tensor(logits[p])
    assert beam_search(step, [(0, 0), (1, 1)], 1, 2) == [(0, 0)]
    assert beam_search(step, [(0, 0), (1, 1)], 2, 2) == [(1, 1), (0, 0)]


def test_beam_search_wide_beam_equals_exhaustive_ranking() -> None:
    torch.manual_seed(1)
    table: dict[tuple[int, ...], torch.Tensor] = {}

    def step(prefix: tuple[int, ...]) -> torch.Tensor:
        if prefix not in table:
            table[prefix] = torch.randn(5)
        return table[prefix]

    codes = [c for c in itertools.product(range(5), repeat=3) if sum(c) % 3 == 0]

    def score(code: tuple[int, ...]) -> float:
        return sum(torch.log_softmax(step(code[:i]), 0)[code[i]].item() for i in range(len(code)))

    expected = sorted(codes, key=lambda c: (-score(c), c))
    assert beam_search(step, codes, len(codes), len(codes)) == expected
    assert beam_search(step, codes, len(codes), 4) == expected[:4]


@pytest.mark.parametrize(('beam_size', 'k', 'expected'), [(2, 5, 2), (5, 2, 2), (50, 50, 4),
                                                          (3, 0, 0)])
def test_beam_search_output_size(beam_size: int, k: int, expected: int) -> None:
    codes = [(0, 0), (0, 1), (1, 0), (2, 0)]
    assert len(beam_search(lambda p: torch.zeros(3), codes, beam_size, k)) == expected


def test_beam_search_keeps_only_catalog_codes_after_pruning() -> None:
    codes = [(0, 0, 0), (1, 1, 1), (1, 1, 2), (2, 0, 0)]
    for beam_size in range(1, 6):
        found = beam_search(lambda p: torch.arange(3.0), codes, beam_size, 10)
        assert len(found) == min(beam_size, len(codes))
        assert set(found) <= set(codes)


def test_api_example_with_two_items() -> None:
    model = TIGER().fit({2: [0.0], 9: [1.0]}, [[2, 9], [9, 2]])
    assert sorted(model.recommend([], 10)) == [2, 9]
    assert model.recommend([2], 0) == []


def test_recommend_returns_distinct_catalog_ids() -> None:
    catalog = {item: [float(item % 3 == 0), 1.0] for item in range(5, 80, 5)}  # много одинаковых
    histories = [[5, 10, 15, 20, 25], [30, 35], [40], []]
    model = TIGER(seed=1, config=SMALL).fit(catalog, histories, epochs=1)
    assert len(set(model.semantic_ids.values())) == len(catalog)
    assert {model.item_by_id[code] for code in model.semantic_ids.values()} == set(catalog)
    for history in ([], [5], list(catalog), [5] * 40):
        for k in (1, 3, 10, len(catalog), 100):
            found = model.recommend(history, k)
            assert len(found) == min(k, len(catalog))
            assert len(set(found)) == len(found) and set(found) <= set(catalog)
            assert all(type(item) is int for item in found)


def test_recommend_widens_the_beam_when_search_returns_too_few(
        monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = {i: [float(i % 2), float(i % 3), float(i % 5)] for i in range(1, 21)}
    config = dataclasses.replace(SMALL, beam_size=2)
    model = TIGER(config=config).fit(catalog, [[1, 2, 3, 4]], epochs=1)
    real, widths = submission.beam_search, []

    def short(step, valid_ids, beam_size, k):  # пока луч уже каталога, теряет один код
        widths.append(beam_size)
        codes = real(step, valid_ids, beam_size, k)
        return codes[:-1] if beam_size < len(valid_ids) else codes

    monkeypatch.setattr(submission, 'beam_search', short)
    found = model.recommend([1, 2], 5)
    assert widths == [5, 10, 20]
    exact = real(model.step_function([1, 2]), list(model.item_by_id), len(catalog), 5)
    assert found == [model.item_by_id[code] for code in exact]


def test_tokenizer_separates_films_and_reports_its_statistics() -> None:
    generator = torch.Generator().manual_seed(0)
    rows = torch.randint(0, 2, (40, 12), generator=generator).float().tolist()
    catalog = {item: rows[item % 40] for item in range(80)}  # каждый вектор признаков дважды
    model = TIGER(config=SMALL).fit(catalog, [], epochs=1)
    base = {item: code[:-1] for item, code in model.semantic_ids.items()}
    assert len(set(base.values())) >= 20  # токенизатор не схлопнулся
    assert all(base[item] == base[item + 40] for item in range(40))
    assert model.codebook_usage == [len({code[i] for code in base.values()}) for i in range(3)]
    shared = Counter(base.values())
    assert model.collision_share == sum(n for n in shared.values() if n > 1) / len(base)
    assert model.collision_share == 1.0  # у каждого фильма есть двойник


def test_recommend_orders_items_by_code_log_probability() -> None:
    catalog = {i: [float(i % 2), float(i % 3), float(i % 5)] for i in range(1, 21)}
    model = TIGER(config=SMALL).fit(catalog, [[1, 2, 3, 4, 5, 6, 7, 8]] * 3, epochs=2)
    step = model.step_function([3, 4, 5])

    def score(item: int) -> float:
        code = model.semantic_ids[item]
        return sum(torch.log_softmax(step(code[:i]), 0)[code[i]].item() for i in range(len(code)))

    expected = sorted(catalog, key=lambda item: (-score(item), model.semantic_ids[item]))
    assert model.recommend([3, 4, 5], 20) == expected  # луч 30 шире каталога: поиск точный


def test_inference_logits_match_training_forward() -> None:
    catalog = {i: [float(i % 2), float(i % 3)] for i in range(1, 13)}
    model = TIGER(config=SMALL).fit(catalog, [[1, 2, 3, 4, 5, 6]], epochs=1)
    network = model._model.eval()
    history, target = [4, 9, 2], 7
    code = model.semantic_ids[target]
    source = model._source(torch.tensor([model._context(history)]))
    tokens = [network.offsets[i] + token for i, token in enumerate(code)]
    with torch.no_grad():
        full = network(source, torch.tensor([[1] + tokens[:-1]]))[0]
    step = model.step_function(history)
    for position in range(len(code)):
        start = network.offsets[position]
        expected = full[position, start:start + network.sizes[position]]
        assert torch.allclose(step(code[:position]), expected, atol=1e-5)


def test_history_order_changes_the_prediction() -> None:
    catalog = {i: [float(j == i) for j in range(8)] for i in range(8)}
    model = TIGER(config=SMALL).fit(catalog, [[0, 1, 2, 3, 4, 5, 6, 7]], epochs=1)
    assert not torch.allclose(model.step_function([1, 2, 3])(()),
                              model.step_function([3, 2, 1])(()))


def test_training_uses_every_nonempty_prefix() -> None:
    model = TIGER(config=SMALL).fit({i: [float(i)] for i in range(1, 8)}, [], epochs=1)
    contexts, targets = model._training_examples([[1, 2, 3, 4, 5, 6, 7], [3, 1], [2], []])
    assert len(targets) == 6 + 1
    assert contexts[0].tolist() == [7, 7, 7, 0]  # 7 — строка PAD
    assert contexts[5].tolist() == [2, 3, 4, 5]  # только max_history последних фильмов


def test_fit_is_deterministic_and_seed_matters() -> None:
    catalog = {i: [float(i % 2), float(i % 3), float(i % 5)] for i in range(1, 25)}
    histories = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10], [11, 12, 13, 14, 15]]
    first = TIGER(seed=3, config=SMALL).fit(catalog, histories, epochs=2)
    second = TIGER(seed=3, config=SMALL).fit(catalog, histories, epochs=2)
    assert first.semantic_ids == second.semantic_ids
    assert first.loss_history == second.loss_history
    assert first.recommend([1, 2], 10) == second.recommend([1, 2], 10)
    other = TIGER(seed=4, config=SMALL).fit(catalog, histories, epochs=2)
    assert other.loss_history != first.loss_history


def test_rqvae_gradients_are_reproducible_with_threads() -> None:
    """Одинаковые входы дают бит-в-бит одинаковый градиент словарей при нескольких потоках."""
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        torch.manual_seed(0)
        model = RQVAE(35, 32, 3, 64)
        features = torch.rand(4096, 35)
        gradients = []
        for _ in range(8):
            model.zero_grad()
            restored, _, loss = model(features)
            ((restored - features).square().sum() + loss).backward()
            gradients.append(model.codebooks.grad.clone())
    finally:
        torch.set_num_threads(threads)
    assert all(torch.equal(gradients[0], gradient) for gradient in gradients)


def test_model_learns_a_cycle() -> None:
    catalog = {i: [float(j == i) for j in range(6)] for i in range(6)}
    histories = [[(start + t) % 6 for t in range(12)] for start in range(6)]
    model = TIGER(config=SMALL).fit(catalog, histories, epochs=30)
    assert model.loss_history[-1] < model.loss_history[0]
    for item in range(6):
        assert model.recommend([(item - 1) % 6, item], 1) == [(item + 1) % 6]


def test_default_config_learns_a_cycle() -> None:
    # Батч по умолчанию 256, но на 66 примерах он меньше: за эпоху не один шаг, а 66.
    catalog = {i: [float(j == i) for j in range(6)] for i in range(6)}
    histories = [[(start + t) % 6 for t in range(12)] for start in range(6)]
    model = TIGER().fit(catalog, histories, epochs=10)
    for item in range(6):
        assert model.recommend([(item - 1) % 6, item], 1) == [(item + 1) % 6]

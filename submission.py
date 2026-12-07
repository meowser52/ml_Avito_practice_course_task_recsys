"""TIGER на MovieLens 100K: семантические ID из RQ-VAE и генеративный поиск следующего фильма.

RQ-VAE квантует признаки фильма в код из нескольких токенов, к коду дописывается номер
фильма внутри группы с тем же кодом. Encoder-decoder Transformer по кодам фильмов из истории
предсказывает код следующего фильма по одному токену, а beam search перебирает только
префиксы кодов, которые есть в каталоге.
"""
import heapq
import logging
import math
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ['RQVAE', 'Seq2Seq', 'TIGER', 'TigerConfig', 'beam_search', 'make_semantic_ids',
           'next_item_examples', 'residual_quantize']

Code = tuple[int, ...]
PAD, BOS = 0, 1
SPECIAL_TOKENS = 2
_CHUNK = 128  # строк за раз при поиске ближайшего вектора

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TigerConfig:
    """Параметры токенизатора, Transformer и поиска."""

    # Токенизатор: словари RQ-VAE и обучение на признаках каталога.
    levels: int = 3
    codebook_size: int = 256
    latent_dim: int = 32
    tokenizer_hidden: int = 128
    tokenizer_steps: int = 3000
    tokenizer_batch: int = 1024
    tokenizer_lr: float = 1e-3
    commitment: float = 0.25
    reset_every: int = 100
    # Transformer.
    max_history: int = 10
    dim: int = 128
    heads: int = 4
    ff_dim: int = 512
    encoder_layers: int = 2
    decoder_layers: int = 2
    dropout: float = 0.1
    inner_dropout: float = 0.0  # веса внимания и FFN: самые большие маски, а на CPU они дороги
    batch_size: int = 256
    min_batches: int = 64  # на маленьких данных батч меньше: порядка min_batches шагов за эпоху,
    max_steps: int = 1000  # но за всё обучение не больше примерно max_steps шагов
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_fraction: float = 0.05
    min_lr_ratio: float = 0.05
    # Поиск и устройство.
    beam_size: int = 30
    device: str = 'cpu'


def residual_quantize(x: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    """Остаточное квантование x[N,D] словарями [L,K,D]: коды [N,L] и суммы векторов [N,D].

    На каждом уровне берётся ближайший по квадрату L2 вектор к текущему остатку (при равенстве
    меньший индекс), после чего он вычитается из остатка.
    """
    residual = x
    quantized = torch.zeros_like(x)
    codes = []
    for book in codebooks:
        with torch.no_grad():
            # Прямые разности, а не cdist: погрешность матричной формулы ломает равенство
            # расстояний. Порции по _CHUNK строк помещаются в кэш и считаются на порядок быстрее.
            index = torch.cat([
                (part[:, None, :] - book[None, :, :]).square().sum(dim=-1).argmin(dim=1)
                for part in residual.split(_CHUNK)])
        chosen = book[index]
        codes.append(index)
        quantized = quantized + chosen
        residual = residual - chosen
    return torch.stack(codes, dim=1), quantized


def make_semantic_ids(item_codes: dict[int, Code]) -> dict[int, Code]:
    """Дописывает к коду номер фильма среди фильмов с таким же кодом (по возрастанию ID)."""
    taken: Counter[Code] = Counter()
    semantic_ids: dict[int, Code] = {}
    for item in sorted(item_codes):
        code = tuple(int(token) for token in item_codes[item])
        semantic_ids[item] = code + (taken[code],)
        taken[code] += 1
    return semantic_ids


def beam_search(step: Callable[[Code], Tensor], valid_ids: list[Code],
                beam_size: int, k: int) -> list[Code]:
    """Лучшие полные коды из valid_ids по сумме логарифмов вероятностей токенов.

    Вероятности считаются по всему словарю позиции, без перенормировки на допустимые токены.
    Равные оценки упорядочиваются лексикографически.
    """
    valid_ids = [tuple(code) for code in valid_ids]  # set, dict.keys() и генератор тоже подходят
    if not valid_ids or beam_size <= 0 or k <= 0:
        return []
    length = len(valid_ids[0])
    children: dict[Code, set[int]] = {}
    for code in valid_ids:
        for depth in range(length):
            children.setdefault(code[:depth], set()).add(code[depth])

    beam: list[tuple[float, Code]] = [(0.0, ())]
    for _ in range(length):
        candidates: list[tuple[float, Code]] = []
        for score, prefix in beam:
            log_probs = torch.log_softmax(step(prefix), dim=-1)
            tokens = sorted(children[prefix])
            for token, log_prob in zip(tokens, log_probs[tokens].tolist()):
                candidates.append((score + log_prob, prefix + (token,)))
        beam = heapq.nsmallest(beam_size, candidates, key=lambda c: (-c[0], c[1]))
    return [code for _, code in beam[:k]]


def _kmeans(points: Tensor, count: int, generator: torch.Generator, iterations: int = 10) -> Tensor:
    """Центры k-means для инициализации словаря; при points < count центры повторяются."""
    n = points.size(0)
    if n >= count:
        start = torch.randperm(n, generator=generator)[:count]
    else:
        start = torch.randint(n, (count,), generator=generator)
    centers = points[start].clone()
    for _ in range(iterations):
        assigned = torch.cdist(points, centers).argmin(dim=1)
        total = torch.zeros_like(centers).index_add_(0, assigned, points)
        size = torch.bincount(assigned, minlength=count).unsqueeze(1)
        centers = torch.where(size > 0, total / size.clamp(min=1), centers)
    return centers


class RQVAE(nn.Module):
    """Автокодировщик признаков фильма с остаточным квантованием латентного вектора."""

    def __init__(self, feature_dim: int, latent_dim: int, levels: int, entries: int,
                 hidden_dim: int = 128, commitment: float = 0.25) -> None:
        super().__init__()
        self.commitment = commitment
        self.encoder = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, latent_dim))
        self.codebooks = nn.Parameter(torch.empty(levels, entries, latent_dim))
        nn.init.normal_(self.codebooks, std=0.02)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, feature_dim))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Восстановленные признаки, коды и сумма codebook + commitment потерь."""
        latent = self.encoder(features)
        codes, _ = residual_quantize(latent.detach(), self.codebooks.detach())
        residual = latent
        quantized = torch.zeros_like(latent)
        loss = latent.new_zeros(())
        for level, book in enumerate(self.codebooks):
            # F.embedding, а не book[...]: градиент индексации на CPU суммируется в случайном
            # порядке, и одинаковый seed давал бы разные коды.
            chosen = F.embedding(codes[:, level], book)
            # Codebook loss двигает векторы словаря, commitment — выход энкодера.
            codebook_loss = (residual.detach() - chosen).square().sum(dim=-1).mean()
            commitment_loss = (residual - chosen.detach()).square().sum(dim=-1).mean()
            loss = loss + codebook_loss + self.commitment * commitment_loss
            quantized = quantized + chosen
            residual = residual - chosen.detach()
        passed = latent + (quantized - latent).detach()  # straight-through
        return self.decoder(passed), codes, loss

    @torch.no_grad()
    def init_codebooks(self, features: Tensor, generator: torch.Generator) -> None:
        """k-means по остаткам каждого уровня на выходах ещё не обученного энкодера."""
        residual = self.encoder(features)
        for level in range(self.codebooks.size(0)):
            self.codebooks[level] = _kmeans(residual, self.codebooks.size(1), generator)
            _, chosen = residual_quantize(residual, self.codebooks[level:level + 1])
            residual = residual - chosen

    @torch.no_grad()
    def reset_unused(self, features: Tensor, generator: torch.Generator) -> None:
        """Переносит векторы, не выбранные ни одним фильмом, в случайные остатки уровня."""
        residual = self.encoder(features)
        codes, _ = residual_quantize(residual, self.codebooks)
        for level in range(self.codebooks.size(0)):
            usage = torch.bincount(codes[:, level], minlength=self.codebooks.size(1))
            unused = (usage == 0).nonzero().squeeze(1)
            chosen = self.codebooks[level][codes[:, level]]
            if unused.numel():
                pick = torch.randint(len(residual), (unused.numel(),), generator=generator)
                self.codebooks[level, unused] = residual[pick.to(residual.device)]
            residual = residual - chosen


class Seq2Seq(nn.Module):
    """Encoder-decoder по токенам кодов.

    Словарь общий: PAD, BOS, затем отдельный диапазон для каждой позиции кода. Вход энкодера —
    BOS и коды фильмов истории (дополнение PAD идёт перед историей), вход декодера — BOS и
    сдвинутый код следующего фильма. Выходные веса разделены с эмбеддингами.
    """

    def __init__(self, cfg: TigerConfig, level_sizes: Sequence[int]) -> None:
        super().__init__()
        self.max_history = cfg.max_history
        self.sizes = list(level_sizes)
        self.offsets = [SPECIAL_TOKENS + sum(self.sizes[:i]) for i in range(len(self.sizes))]
        vocab = SPECIAL_TOKENS + sum(self.sizes)
        self.embedding = nn.Embedding(vocab, cfg.dim, padding_idx=PAD)
        self.recency = nn.Embedding(cfg.max_history + 1, cfg.dim)  # последняя строка — BOS
        self.level = nn.Embedding(len(self.sizes) + 1, cfg.dim)  # позиция токена в коде
        self.input_norm = nn.LayerNorm(cfg.dim)
        self.dropout = nn.Dropout(cfg.dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            cfg.dim, cfg.heads, cfg.ff_dim, cfg.dropout, 'gelu', batch_first=True, norm_first=True)
        decoder_layer = nn.TransformerDecoderLayer(
            cfg.dim, cfg.heads, cfg.ff_dim, cfg.dropout, 'gelu', batch_first=True, norm_first=True)
        # dropout в остаточных связях остаётся cfg.dropout, внутри блоков — cfg.inner_dropout.
        for layer in (encoder_layer, decoder_layer):
            layer.dropout.p = layer.self_attn.dropout = cfg.inner_dropout
        decoder_layer.multihead_attn.dropout = cfg.inner_dropout
        self.encoder = nn.TransformerEncoder(
            encoder_layer, cfg.encoder_layers, nn.LayerNorm(cfg.dim), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(decoder_layer, cfg.decoder_layers, nn.LayerNorm(cfg.dim))
        self.bias = nn.Parameter(torch.zeros(vocab))
        self._init_weights()

    def _init_weights(self) -> None:
        # TransformerEncoder копирует один слой, поэтому веса слоёв задаются заново.
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
        for table in (self.embedding, self.recency, self.level):
            nn.init.normal_(table.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()

    def encode(self, source: Tensor) -> tuple[Tensor, Tensor]:
        """source[B,S] -> память энкодера [B,S,d] и маска PAD [B,S]."""
        length, width = source.size(1), len(self.sizes)
        # Позиции считаются с конца: самый свежий фильм всегда имеет recency 0.
        back = torch.arange(length - 1, -1, -1, device=source.device)
        recency = (back // width).clamp(max=self.max_history - 1)
        level = width - 1 - back % width
        recency[0], level[0] = self.max_history, width  # BOS
        x = self.embedding(source) + self.recency(recency) + self.level(level)
        padding = source.eq(PAD)
        memory = self.encoder(self.dropout(self.input_norm(x)), src_key_padding_mask=padding)
        return memory, padding

    def decode(self, decoder_input: Tensor, memory: Tensor, padding: Tensor) -> Tensor:
        """Скрытые состояния декодера [B,T,d] по входу [B,T]."""
        length = decoder_input.size(1)
        positions = torch.arange(length, device=decoder_input.device)
        x = self.embedding(decoder_input) + self.level(positions)
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(diagonal=1)
        return self.decoder(self.dropout(self.input_norm(x)), memory, tgt_mask=future,
                            memory_key_padding_mask=padding)

    def level_logits(self, hidden: Tensor, position: int) -> Tensor:
        """Логиты по словарю одной позиции кода."""
        start = self.offsets[position]
        end = start + self.sizes[position]
        return F.linear(hidden, self.embedding.weight[start:end], self.bias[start:end])

    def forward(self, source: Tensor, decoder_input: Tensor) -> Tensor:
        """По батчам токенов [B,S] и [B,T] — логиты [B,T,V] по всему словарю."""
        memory, padding = self.encode(source)
        return F.linear(self.decode(decoder_input, memory, padding), self.embedding.weight,
                        self.bias)


def next_item_examples(histories: list[list[int]]) -> Iterator[tuple[list[int], int]]:
    """Пары (префикс, следующий фильм) для каждой позиции истории, включая пустой префикс."""
    for items in histories:
        for t, target in enumerate(items):
            yield items[:t], target


class TIGER:
    """Генеративный поиск следующего фильма по его семантическому коду."""

    def __init__(self, seed: int = 42, config: TigerConfig | None = None) -> None:
        self.seed = seed
        self.config = config or TigerConfig()
        self.semantic_ids: dict[int, Code] = {}
        self.item_by_id: dict[Code, int] = {}
        self.codebook_usage: list[int] = []  # использованных векторов на каждом уровне
        self.collision_share = 0.0  # доля фильмов с общим базовым кодом
        self.loss_history: list[float] = []
        self._model: Seq2Seq | None = None
        self._rows: dict[int, int] = {}  # item_id -> строка таблицы кодов
        self._code_table = torch.empty(0, 0, dtype=torch.long)

    def fit(self, catalog: dict[int, list[float]], histories: list[list[int]],
            epochs: int = 1) -> Self:
        """Обучает токенизатор на признаках каталога и Transformer на историях."""
        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        self.semantic_ids, self.item_by_id, self._rows = {}, {}, {}
        self.codebook_usage, self.collision_share, self.loss_history = [], 0.0, []
        self._model = None
        if not catalog:
            return self

        items = sorted(catalog)
        self._rows = {item: row for row, item in enumerate(items)}
        features = torch.tensor([catalog[item] for item in items], dtype=torch.float32,
                                device=self.config.device)
        base_codes = self._tokenize(features, generator)
        self.semantic_ids = make_semantic_ids(dict(zip(items, base_codes)))
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        self._describe_codes(base_codes)

        suffixes = max(code[-1] for code in self.semantic_ids.values()) + 1
        sizes = [self.config.codebook_size] * self.config.levels + [suffixes]
        self._model = Seq2Seq(self.config, sizes).to(self.config.device)
        self._code_table = self._build_code_table(items)
        contexts, targets = self._training_examples(histories)
        self._train(contexts, targets, epochs, generator)
        return self

    def recommend(self, history: list[int], k: int) -> list[int]:
        """min(k, len(catalog)) разных фильмов по убыванию вероятности кода."""
        count = min(k, len(self.item_by_id))
        if count <= 0:
            return []
        step, valid = self.step_function(history), list(self.item_by_id)
        # При ширине луча не меньше count поиск по дереву каталога находит count кодов;
        # если поиск всё же вернул меньше, расширяем луч вплоть до размера каталога.
        beam_size = max(self.config.beam_size, count)
        codes = beam_search(step, valid, beam_size, count)
        while len(codes) < count and beam_size < len(valid):
            beam_size = min(2 * beam_size, len(valid))
            codes = beam_search(step, valid, beam_size, count)
        return [self.item_by_id[code] for code in codes]

    def step_function(self, history: list[int]) -> Callable[[Code], Tensor]:
        """step(prefix) для beam_search: логиты следующей позиции кода при данной истории."""
        if self._model is None:
            raise RuntimeError('call fit before recommend')
        model, device = self._model, self.config.device
        model.eval()
        context = torch.tensor([self._context(history)], dtype=torch.long, device=device)
        with torch.inference_mode():
            memory, padding = model.encode(self._source(context))  # история кодируется один раз

        def step(prefix: Code) -> Tensor:
            tokens = [BOS] + [model.offsets[i] + token for i, token in enumerate(prefix)]
            with torch.inference_mode():
                decoder_input = torch.tensor([tokens], dtype=torch.long, device=device)
                hidden = model.decode(decoder_input, memory, padding)[0, -1]
                return model.level_logits(hidden, len(prefix))

        return step

    def _tokenize(self, features: Tensor, generator: torch.Generator) -> list[Code]:
        """Обучает RQ-VAE и возвращает базовый код каждой строки features."""
        cfg = self.config
        model = RQVAE(features.size(1), cfg.latent_dim, cfg.levels, cfg.codebook_size,
                      cfg.tokenizer_hidden, cfg.commitment).to(cfg.device)
        model.init_codebooks(features, generator)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.tokenizer_lr)
        batch = min(cfg.tokenizer_batch, len(features))
        for step in range(cfg.tokenizer_steps):
            x = features[torch.randperm(len(features), generator=generator)[:batch]]
            restored, _, quantization_loss = model(x)
            loss = (restored - x).square().sum(dim=-1).mean() + quantization_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            # В последней пятой части обучения словари не переставляются, чтобы коды устоялись.
            if (cfg.reset_every > 0 and (step + 1) % cfg.reset_every == 0
                    and step < 0.8 * cfg.tokenizer_steps):
                model.reset_unused(features, generator)
        model.eval()
        with torch.no_grad():
            codes, _ = residual_quantize(model.encoder(features), model.codebooks)
        return [tuple(row) for row in codes.tolist()]

    def _describe_codes(self, base_codes: list[Code]) -> None:
        """Сколько векторов каждого словаря занято и доля фильмов с общим базовым кодом."""
        self.codebook_usage = [len({code[i] for code in base_codes})
                               for i in range(self.config.levels)]
        sizes = Counter(base_codes)
        self.collision_share = sum(n for n in sizes.values() if n > 1) / len(base_codes)
        logger.info('codebook usage %s of %d, colliding items %.2f%%', self.codebook_usage,
                    self.config.codebook_size, 100 * self.collision_share)

    def _build_code_table(self, items: list[int]) -> Tensor:
        """Токены полного кода для каждого фильма; последняя строка — PAD."""
        offsets = self._model.offsets
        table = [[offsets[i] + token for i, token in enumerate(self.semantic_ids[item])]
                 for item in items]
        table.append([PAD] * len(offsets))
        return torch.tensor(table, dtype=torch.long, device=self.config.device)

    def _context(self, history: list[int]) -> list[int]:
        """Строки последних max_history фильмов, слева дополненные строкой PAD."""
        rows = [self._rows[item] for item in history if item in self._rows]
        rows = rows[-self.config.max_history:]
        return [len(self._rows)] * (self.config.max_history - len(rows)) + rows

    def _source(self, contexts: Tensor) -> Tensor:
        """BOS и коды фильмов истории: [B, 1 + max_history * длина кода]."""
        tokens = self._code_table[contexts].flatten(start_dim=1)
        return F.pad(tokens, (1, 0), value=BOS)

    def _training_examples(self, histories: list[list[int]]) -> tuple[Tensor, Tensor]:
        """Все непустые префиксы историй, за которыми есть следующий фильм."""
        contexts, targets = [], []
        for prefix, target in next_item_examples(histories):
            if target not in self._rows or not any(item in self._rows for item in prefix):
                continue
            contexts.append(self._context(prefix))
            targets.append(self._rows[target])
        device = self.config.device
        shape = (len(targets), self.config.max_history)
        return (torch.tensor(contexts, dtype=torch.long, device=device).reshape(shape),
                torch.tensor(targets, dtype=torch.long, device=device))

    def _train(self, contexts: Tensor, targets: Tensor, epochs: int,
               generator: torch.Generator) -> None:
        """Cross-entropy по каждой позиции кода, warmup и косинусное затухание lr."""
        cfg, model = self.config, self._model
        if not len(targets) or epochs <= 0:
            model.eval()
            return
        # На маленьких данных батч меньше: порядка min_batches шагов за эпоху, но за всё обучение
        # не больше примерно max_steps. На MovieLens 97 171 // 64 = 1518 > 256, и батч равен 256.
        n_examples = len(targets)
        batch = min(cfg.batch_size, max(1, n_examples // cfg.min_batches,
                                        math.ceil(n_examples * epochs / cfg.max_steps)))
        total = math.ceil(n_examples / batch) * epochs
        warmup = max(1, int(total * cfg.warmup_fraction))

        def lr_scale(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        offsets = torch.tensor(model.offsets, device=cfg.device)
        for epoch in range(1, epochs + 1):
            model.train()
            running = 0.0
            for rows in torch.randperm(len(targets), generator=generator).split(batch):
                source = self._source(contexts[rows])
                tokens = self._code_table[targets[rows]]
                # Декодер видит BOS и все токены цели, кроме последнего.
                logits = model(source, F.pad(tokens[:, :-1], (1, 0), value=BOS))
                labels = tokens - offsets
                loss = sum(
                    F.cross_entropy(logits[:, i, start:start + size], labels[:, i])
                    for i, (start, size) in enumerate(zip(model.offsets, model.sizes)))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running += loss.item() * len(rows)
            self.loss_history.append(running / len(targets))
            self._on_epoch_end(epoch)
        model.eval()

    def _on_epoch_end(self, epoch: int) -> None:
        logger.info('epoch %d: loss %.4f', epoch, self.loss_history[-1])

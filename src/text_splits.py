"""Подготовка IMDb, разбиения и сборка данных для экспериментов TextCNN."""

import csv
import hashlib
import html
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

# Подготовка исходных данных

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "original_datasets/imdb.csv"
TASKS = DATA / "text/reviews_120_label_studio.json"
OUTPUT = RAW.with_name("IMDb_49926.csv")
EXPECTED = "dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2"


def tokens(text):
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.findall("[a-z0-9]+", text.lower())


def build_index(tasks):
    index = defaultdict(list)
    for task in tasks:
        item = task["data"]
        words = tokens(item["review"])
        if not words:
            raise ValueError(f"Пустой текст задания {item['id']}")
        index[words[0]].append((item["id"], " " + " ".join(words) + " "))
    return index


def matching_ids(review, index):
    words = tokens(review)
    padded = " " + " ".join(words) + " "
    return sorted(
        {
            task_id
            for word in set(words)
            if word in index
            for task_id, phrase in index[word]
            if phrase in padded
        }
    )


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_input():
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Исходный файл отличается от использованной версии IMDb.")
    tasks = json.loads(TASKS.read_text(encoding="utf-8-sig"))
    ids = {x["data"]["id"] for x in tasks}
    if len(tasks) != 120 or len(ids) != 120:
        raise ValueError("Ожидалось 120 уникальных заданий для разметки.")
    index = build_index(tasks)
    rows, overlaps = [], []
    with RAW.open(encoding="utf-8-sig", newline="") as stream:
        for record, row in enumerate(csv.DictReader(stream), 1):
            hits = matching_ids(row["review"], index)
            if hits:
                overlaps.extend({"manual_id": k, "imdb_row": record} for k in hits)
            else:
                rows.append(row)
    if len(rows) != 49926 or {x["manual_id"] for x in overlaps} != ids:
        raise ValueError("Состав заданий или отзывов изменился. Проверьте источники.")
    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
            if list(csv.DictReader(stream)) != rows:
                raise FileExistsError(
                    "Существующая рабочая выборка отличается от расчёта."
                )
    else:
        write_csv(OUTPUT, ["review", "sentiment"], rows)
    write_csv(ROOT / "work/eda/overlaps.csv", ["manual_id", "imdb_row"], overlaps)
    print(f"Проверено 50 000 строк. В рабочей выборке {len(rows)} отзывов.")


# Фолды и варианты эксперимента

SEED = 42
METHODS = ("wordnet", "back_translation", "wordnet_then_bt", "bt_then_wordnet", "qwen")
ADDITION = ROOT / "data/synthetic_data/text/IMDb_synthetic_10000.csv"
LABELS = ("negative", "positive")
VARIANTS = {
    "baseline": (0, 0),
    "manual": (120, 0),
    "small_synthetic": (0, 120),
    "small_combined": (120, 120),
    "synthetic": (0, 10000),
    "combined": (120, 10000),
}


def digest(text):
    return hashlib.sha256(
        " ".join(re.findall("[a-z0-9]+", text.lower())).encode()
    ).hexdigest()


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def originals(test=False):
    role = "test" if test else "train"
    rows = read(ROOT / f"work/eda/{role}_10000.csv")
    folds = [-1] if test else range(1, 6)
    expected = {(f, y): 1000 if test else 800 for f in folds for y in LABELS}
    check(
        Counter((int(r["val_fold"]), r["sentiment"]) for r in rows) == expected,
        "Неверный состав исходной выборки",
    )
    check(
        len({r["record"] for r in rows})
        == len(rows)
        == len({r["normalized_sha256"] for r in rows}),
        "Повтор исходника",
    )
    for r in rows:
        check(
            r["split"] == role and digest(r["review"]) == r["normalized_sha256"],
            "Повреждён исходный отзыв",
        )
        r.update(
            id="O-" + r["record"],
            source_id=r["record"],
            origin="original",
            val_fold=int(r["val_fold"]),
        )
    return rows


def manual_rows():
    rows = read(ROOT / "annotations/agreed/text/imdb_agreed.csv")
    check(
        Counter(r["sentiment"] for r in rows) == {"negative": 62, "positive": 58},
        "Неверный состав ручной добавки",
    )
    for r in rows:
        r.update(
            origin="manual",
            source_id=None,
            val_fold=None,
            normalized_sha256=digest(r["review"]),
        )
    return rows


def synthetic_rows(original, path=ADDITION):
    if not path.is_file():
        raise FileNotFoundError(
            "Нужен проверенный итоговый IMDb_synthetic_10000.csv. Партии генерации не используются для обучения."
        )
    rows = read(path)
    sources = {r["record"]: r for r in original}
    seen = {r["normalized_sha256"] for r in original}
    for r in rows:
        src = sources.get(r["source_id"])
        r.update(origin="synthetic", val_fold=int(r["val_fold"]))
        check(
            src
            and r["split"] == "train"
            and r["val_fold"] == src["val_fold"]
            and r["sentiment"] == src["sentiment"],
            "Неверная связь с исходником",
        )
        key = digest(r["review"])
        check(
            key == r["normalized_sha256"] and key not in seen,
            "Повтор или повреждение синтетики",
        )
        seen.add(key)
    target = {(m, f, y): 200 for m in METHODS for f in range(1, 6) for y in LABELS}
    check(
        Counter((r["method"], r["val_fold"], r["sentiment"]) for r in rows) == target
        and len({r["id"] for r in rows}) == 10000,
        "Неверные квоты синтетики",
    )
    return rows


def small_sample(rows, fold):
    selected = []
    for i, method in enumerate(METHODS):
        # 13 + 13 + 12 + 12 + 12 negatives. Identical sample for both small variants.
        neg = 13 if i < 2 else 12
        for label, n in zip(LABELS, (neg, 24 - neg)):
            pool = sorted(
                (r for r in rows if r["method"] == method and r["sentiment"] == label),
                key=lambda r: r["id"],
            )
            selected.extend(
                random.Random(f"{SEED}-{fold}-{method}-{label}").sample(pool, n)
            )
    return selected


def split(original, variant, fold, manual=None, synthetic=None):
    check(fold in range(6), "Фолд вне диапазона")
    n_manual, n_syn = VARIANTS[variant]
    train = [r for r in original if r["val_fold"] != fold]
    val = [r for r in original if r["val_fold"] == fold]
    sources = {r["record"] for r in train}
    if n_manual:
        check(manual is not None and len(manual) == 120, "Нужна ручная разметка")
        train.extend(manual)
    if n_syn:
        check(synthetic is not None, "Нужен готовый синтетический набор")
        eligible = [r for r in synthetic if r["val_fold"] != fold]
        check(
            len(eligible) == (8000 if fold else 10000)
            and all(r["source_id"] in sources for r in eligible),
            "В выборку попали производные отложенных отзывов или нарушены квоты",
        )
        train.extend(small_sample(eligible, fold) if n_syn == 120 else eligible)
    both = train + val
    check(
        len({r["id"] for r in both})
        == len(both)
        == len({r["normalized_sha256"] for r in both}),
        "Пересечение или повтор",
    )
    return train, val


def audit_pairs():
    """Only for length diagnostics. Never pass partial batches to training."""
    if ADDITION.exists():
        for r in read(ADDITION):
            yield r["method"], r["source_id"], r["review"]
    else:
        for path in sorted(
            (ROOT / "work/text_preparation/augmentation_10000").glob("batch_*.json")
        ):
            for r in json.loads(path.read_text(encoding="utf8"))["rows"]:
                if r["accepted"]:
                    yield r["method"], r["record"], r["review"]


# Стратифицированная выборка

KEY = "normalized_sha256"
QUOTAS = {-1: 1000, 1: 800, 2: 800, 3: 800, 4: 800, 5: 800}


def source_folds(data, reference=None):
    """Восстанавливаем те же группы без зависимости от внешней таблицы."""
    y = data.sentiment.to_numpy()
    train, _ = train_test_split(
        np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED
    )
    folds = np.full(len(y), -1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, val) in enumerate(cv.split(train, y[train]), 1):
        folds[train[val]] = k
    if reference is not None:
        if not reference[KEY].is_unique:
            raise ValueError("Повторяющийся ключ в splits.csv.")
        old = reference.set_index(KEY).loc[data[KEY]]
        if (
            len(reference) != len(data)
            or not np.array_equal(old.sentiment, y)
            or not np.array_equal(old.val_fold, folds)
            or not np.array_equal(old.split, np.where(folds == -1, "test", "train"))
        ):
            raise ValueError("Разбиение расходится с исходной таблицей splits.csv.")
    return folds


def sample_imdb(data, reference=None):
    """Случайный отбор без возвращения внутри каждого класса и фолда."""
    cols = ["record", "review", "sentiment", KEY]
    ordered = data[cols].sort_values("record").reset_index(drop=True)
    if (
        len(ordered) != 49502
        or ordered.isna().any().any()
        or not ordered.record.is_unique
        or not ordered[KEY].is_unique
        or set(ordered.sentiment) != set(LABELS)
    ):
        raise ValueError("Ожидается 49 502 уникальных очищенных отзыва IMDb.")
    folds = source_folds(ordered, reference)
    rng = np.random.default_rng(SEED)
    groups = []
    for fold, size in QUOTAS.items():
        for label in LABELS:
            candidates = np.flatnonzero(
                (folds == fold) & (ordered.sentiment.to_numpy() == label)
            )
            groups.append(rng.choice(candidates, size=size, replace=False))
    selected = rng.permutation(np.concatenate(groups))
    result = ordered.iloc[selected].reset_index(drop=True)
    result["val_fold"] = folds[selected]
    result["split"] = np.where(result.val_fold == -1, "test", "train")
    return result


def compare_lengths(full, sample):
    rows = []
    for label, frame in [("Очищенный набор", full), ("Выборка 10 000", sample)]:
        lengths = frame.review.map(lambda text: len(text.split()))
        for category in ["all", *LABELS]:
            current = frame if category == "all" else frame[frame.sentiment == category]
            sizes = lengths.loc[current.index]
            rows.append(
                dict(
                    dataset=label,
                    sentiment=category,
                    reviews=len(current),
                    percent=100 * len(current) / len(frame),
                    mean_words=sizes.mean(),
                    median_words=sizes.median(),
                    p90_words=sizes.quantile(0.9),
                    long_percent=100 * (sizes > 500).mean(),
                )
            )
    return pd.DataFrame(rows).round(2)


def build(root):
    root = Path(root)
    work = root / "work/eda"
    out = root / "work/eda/summary"
    path = root / "data/original_datasets/IMDb_10000.csv"
    full = pd.read_csv(work / "IMDb_49502.csv", encoding="utf-8-sig")
    previous = work / "splits.csv"
    sample = sample_imdb(full, pd.read_csv(previous) if previous.is_file() else None)
    comparison = compare_lengths(full, sample)
    counts = pd.crosstab([sample.split, sample.val_fold], sample.sentiment)
    counts["total"] = counts.sum(axis=1)
    out.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False, encoding="utf-8-sig")
    for role, part in sample.groupby("split"):
        part.to_csv(work / f"{role}_10000.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(out / "sample_comparison.csv", index=False, encoding="utf-8-sig")
    counts.to_csv(out / "sample_folds.csv", encoding="utf-8-sig")
    return sample, comparison, counts


# Параметры и токенизация


@dataclass(frozen=True)
class Config:
    length: int = 1024
    vocab: int = 30000
    min_freq: int = 2
    embedding: int = 128
    kernels: tuple = (3, 4, 5)
    filters: int = 128
    dropout: float = 0.5
    batch: int = 64
    epochs: int = 10
    lr: float = 0.001
    weight_decay: float = 0.0
    seed: int = SEED


CFG = Config()


def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", text.lower())


def crop(tokens, width=CFG.length):
    if len(tokens) <= width:
        return tokens
    half = width // 2
    return tokens[:half] + tokens[-(width - half) :]


NOISE_PCT = (0, 10, 20)


# Комплект для GPU

FILES = (
    "src/text_splits.py",
    "work/eda/train_10000.csv",
    "annotations/agreed/text/imdb_agreed.csv",
    "data/synthetic_data/text/IMDb_synthetic_10000.csv",
    "work/eda/test_10000.csv",
)


def training_source(root=ROOT):
    """На сервере используем тот же код, который извлекли из ноутбука при сборке."""
    book = root / "notebooks/text/text_training.ipynb"
    if not book.exists():
        return (root / "imdb_training.py").read_bytes()
    cells = json.loads(book.read_text(encoding="utf-8"))["cells"]
    blocks = [
        "".join(cell["source"])
        for cell in cells
        if cell["cell_type"] == "code" and "textcnn" in cell["metadata"].get("tags", [])
    ]
    if not blocks:
        raise ValueError("В ноутбуке нет ячеек TextCNN")
    code = "\n\n".join(blocks) + "\n"
    compile(code, str(book), "exec")
    return code.encode("utf-8")


def package(root=ROOT):
    """Сохранить только нужные модули и таблицы. Готовый архив не заменять."""
    target = root / "work/text_experiments.zip"
    missing = [name for name in FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("Не хватает файлов " + ", ".join(missing))
    training = training_source(root)
    if target.exists():
        with ZipFile(target) as archive:
            if (
                sorted(archive.namelist())
                != sorted((*FILES, "src/__init__.py", "imdb_training.py"))
                or archive.read("imdb_training.py") != training
                or archive.read("src/__init__.py") != b""
                or any(archive.read(n) != (root / n).read_bytes() for n in FILES)
            ):
                raise FileExistsError(
                    f"Состав {target} отличается. Сохраните старый архив отдельно."
                )
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
            for name in FILES:
                archive.write(root / name, name)
            archive.writestr("src/__init__.py", b"")
            archive.writestr("imdb_training.py", training)
        target.hardlink_to(pending)
    finally:
        pending.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "sample", "package"))
    step = parser.parse_args().step
    if step == "prepare":
        prepare_input()
    elif step == "sample":
        _, comparison, counts = build(ROOT)
        print(comparison.to_string(index=False))
        print(counts)
    else:
        print(package().relative_to(ROOT))

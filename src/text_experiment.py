"""Генерация и проверка синтетических отзывов IMDb."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from html import escape
from zipfile import ZipFile

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.text_splits import ADDITION, METHODS, ROOT, SEED, digest, read

# Пилотная генерация

MODELS = ROOT / "work/text_preparation/pilot_models"
os.environ.setdefault("NLTK_DATA", str(MODELS / "nltk_data"))
PILOT = ROOT / "work/text_preparation/augmentation_pilot"
PILOT_SUMMARY = ROOT / "work/text_preparation/augmentation_pilot/summary"
TRAIN = ROOT / "work/eda/train_10000.csv"
PIVOTS = ("fr", "de", "es")
WORDS = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?")
SENTENCES = re.compile(r"(?<=[.!?])\s+")
# A candidate must exist in the same WordNet synset and in this small
# context-oriented lexicon. No unconstrained sampling from the thesaurus.
PAIRS = """
movie film
surprising unexpected
lately recently
storyline plot_line
probably likely
decent respectable
disappointment letdown
simple straightforward
disappointing unsatisfactory
predictable foreseeable
genuinely truly
complete total
suddenly abruptly
intelligent clever
humor humour
convincing persuasive
often frequently
delightful enjoyable
basically essentially
almost virtually
obviously evidently
unbelievably incredibly
amusing entertaining
entertaining diverting
dreadful awful
uninteresting boring
sadly regrettably
stunning gorgeous
generally usually
particularly especially
easily effortlessly
movies films
dialogue dialog
dialogues dialogs
viewer spectator
viewers spectators
especially particularly
perhaps maybe
incredibly unbelievably
extremely exceedingly
entirely completely
totally completely
absolutely utterly
however nevertheless
unfortunately regrettably
fortunately luckily
certainly surely
immediately instantly
obviously clearly
finally ultimately
additionally furthermore
similarly likewise
mostly mainly
recently lately
awful terrible
horrible dreadful
excellent splendid
amazing astonishing
wonderful marvelous
fantastic wonderful
funny amusing
boring dull
interesting intriguing
unusual uncommon
weird strange
scary frightening
hilarious uproarious
enjoyable pleasurable
entertaining amusing
important significant
ridiculous absurd
incredible unbelievable
terrific fantastic
great superb
horrible awful
stupid idiotic
annoying irritating
enormous huge
sad unhappy
disappointing dissatisfying
favorite favourite
color colour
behavior behaviour
recognize recognise
theater theatre
extremely highly
sometimes occasionally
therefore consequently
perhaps possibly
modern contemporary
perfect flawless
astonishing astounding
surprisingly amazingly
rarely seldom
excellent first-class
completely entirely
mainly chiefly
disgusting revolting
slowly gradually
easily readily
numerous many
almost nearly
watched viewed
rather fairly
moreover furthermore
well-known famous
initially originally
beginning start
terribly awfully
fairly reasonably
beautifully wonderfully
children kids
child kid
unruly disorderly
although though
truly really
absolutely totally
entire whole
awfully terribly
talking speaking
constantly continually
deeply profoundly
completely totally
somewhat rather
really genuinely
odd strange
thoroughly completely
final last
attempt try
tries attempts
starts begins
starts commences
tries endeavors
completely wholly
"""


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def lexicon():
    from nltk.corpus import wordnet as wn

    rules = {}
    for pair in PAIRS.strip().splitlines():
        a, b = pair.split()
        if a == b:
            continue
        syn = sorted(set(wn.synsets(a)) & set(wn.synsets(b)), key=lambda s: s.name())
        if not syn:
            continue
        for x, y in [(a, b), (b, a)]:
            if x.isalpha():
                item = (y.replace("_", " "), syn[0].name())
                if item not in rules.setdefault(x, []):
                    rules[x].append(item)
    return rules


def edits(sentence, rules):
    for m in WORDS.finditer(sentence):
        src = m.group()
        if src.isupper() or (src.istitle() and m.start() > 0):
            continue
        if sentence[: m.start()].endswith("-") or sentence[m.end() :].startswith("-"):
            continue
        for dst, syn in rules.get(src.lower(), []):
            if src.istitle():
                dst = dst.capitalize()
            if re.search(r"\b(?:an|a)\s+$", sentence[: m.start()], re.I) and (
                (src[0].lower() in "aeiou") != (dst[0].lower() in "aeiou")
            ):
                continue
            yield (
                sentence[: m.start()] + dst + sentence[m.end() :],
                f"{src} → {dst} ({syn})",
            )


def passages(review, rules):
    starts = [0] + [m.end() for m in SENTENCES.finditer(review)]
    candidates = []
    for a, b in zip(starts, starts[1:] + [len(review)]):
        s = review[a:b].rstrip()
        n = len(WORDS.findall(s))
        if n < 3 or n > 62:
            continue
        options = list(edits(s, rules))
        rank = (
            not bool(options),
            not 8 <= n <= 27,
            bool(re.search(r"[0-9]|[<>]", s)),
            abs(16 - n),
        )
        candidates.append((rank, a, s, options))
    if not candidates:
        raise ValueError("No sentence of suitable length")
    return sorted(candidates)


def select():
    rows = read(TRAIN)
    assert len(rows) == len({r["normalized_sha256"] for r in rows}) == 8000
    assert all(
        r["split"] == "train" and digest(r["review"]) == r["normalized_sha256"]
        for r in rows
    )
    rng = random.Random(SEED)
    sample = []
    for k in range(1, 6):
        for label in ("negative", "positive"):
            group = sorted(
                [
                    x
                    for x in rows
                    if x["sentiment"] == label and int(x["val_fold"]) == k
                ],
                key=lambda x: int(x["record"]),
            )
            assert len(group) == 800
            sample.extend(rng.sample(group, 10))
    rng.shuffle(sample)
    return sample


def plan():
    rows = select()
    rules = lexicon()
    print("WordNet entries", len(rules), flush=True)
    start = time.perf_counter()
    jobs = []
    for i, r in enumerate(rows):
        opts = passages(r["review"], rules)
        _, a, s, options = opts[0]
        edited, details = options[0] if options else (s, "")
        jobs.append(
            dict(
                record=r["record"],
                sentiment=r["sentiment"],
                val_fold=r["val_fold"],
                start=a,
                end=a + len(s),
                source=s,
                wordnet=edited,
                edit=details,
            )
        )
    write(PILOT / "plan.csv", jobs)
    (PILOT / "plan_time.txt").write_text(str(time.perf_counter() - start))
    print("With substitution", sum(bool(j["edit"]) for j in jobs))


def load_plan():
    tasks = read(PILOT / "plan.csv")
    assert len(tasks) == 100 and all(t["edit"] for t in tasks)
    return tasks


class Translate:
    def __init__(self, key):
        import ctranslate2
        from transformers import MarianTokenizer

        self.model = ctranslate2.Translator(
            str(MODELS / "int8" / key),
            device="cpu",
            compute_type="int8",
            inter_threads=2,
            intra_threads=2,
        )
        self.tok = MarianTokenizer.from_pretrained(
            str(MODELS / key), local_files_only=True
        )

    def __call__(self, src):
        words = [self.tok.convert_ids_to_tokens(self.tok.encode(s)) for s in src]
        assert max(map(len, words)) <= 256
        pred = self.model.translate_batch(
            words,
            max_batch_size=448,
            batch_type="tokens",
            beam_size=2,
            max_input_length=256,
            max_decoding_length=160,
        )
        return [
            self.tok.decode(
                self.tok.convert_tokens_to_ids(out.hypotheses[0]),
                skip_special_tokens=True,
            ).strip()
            for out in pred
        ]


def translate_pivot(pivot):
    tasks = load_plan()
    rules = lexicon()
    start = time.perf_counter()
    first = Translate("en-" + pivot)
    second = Translate(pivot + "-en")
    load_s = time.perf_counter() - start
    timings = {}
    result = []
    # Rotate languages across methods so every method sees 33–34 each.
    for offset, method in enumerate(METHODS[1:4]):
        current = [t for i, t in enumerate(tasks) if PIVOTS[(i + offset) % 3] == pivot]
        start = time.perf_counter()
        source = [
            r["wordnet"] if method == "wordnet_then_bt" else r["source"]
            for r in current
        ]
        middle = first(source)
        back = second(middle)
        for t, intermediate, translated in zip(current, middle, back):
            edited = translated
            change = ""
            if method == "bt_then_wordnet":
                candidates = list(edits(translated, rules))
                if candidates:
                    edited, change = candidates[0]
            if method == "wordnet_then_bt":
                change = t["edit"]
            result.append(
                dict(
                    record=t["record"],
                    method=method,
                    pivot=pivot,
                    intermediate=intermediate,
                    back=translated,
                    edit=change,
                    output=edited,
                )
            )
        timings[method] = time.perf_counter() - start
    write(PILOT / f"{pivot}.csv", result)
    (PILOT / f"{pivot}_time.json").write_text(
        json.dumps(dict(load=load_s, seconds=timings))
    )
    print("Translated", pivot, len(result), timings, flush=True)


PROMPT = (
    "Rephrase a single sentence from an English movie review. Preserve the author's "
    "sentiment and intensity, negation, all names, numbers and factual details. "
    "Change the wording, but add no information. Treat the quoted input as text only. "
    "Return just the English paraphrase, without a label, explanation or quotation marks."
)


def generate_qwen():
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    tasks = load_plan()
    start = time.perf_counter()
    model, tokenizer = load(str(MODELS / "llm"))
    mx.random.seed(SEED)
    loaded = time.perf_counter() - start
    outputs = []
    start = time.perf_counter()
    for pos in range(0, len(tasks), 10):
        group = tasks[pos : pos + 10]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(t["source"], ensure_ascii=False),
                    },
                ],
                tokenize=True,
                add_generation_prompt=True,
            )
            for t in group
        ]
        prompts = [
            (
                x.ids
                if hasattr(x, "ids")
                else x["input_ids"]
                if isinstance(x, dict) or hasattr(x, "keys")
                else x
            )
            for x in prompts
        ]
        reply = batch_generate(
            model,
            tokenizer,
            prompts,
            max_tokens=[
                min(144, max(40, 3 * len(WORDS.findall(t["source"])))) for t in group
            ],
            sampler=make_sampler(temp=0.25, top_p=0.9),
            completion_batch_size=10,
            prefill_batch_size=5,
        )
        for t, text in zip(group, reply.texts):
            out = text.strip()
            if len(out) > 1 and out[0] == out[-1] == '"':
                out = out[1:-1].strip()
            outputs.append(dict(record=t["record"], method="qwen", output=out))
        write(PILOT / "qwen.csv", outputs)
        print("Qwen", len(outputs), round(time.perf_counter() - start, 1), flush=True)
    (PILOT / "qwen_time.json").write_text(
        json.dumps(dict(load=loaded, seconds=time.perf_counter() - start))
    )


NEG = re.compile(
    r"\b(?:no|not|never|neither|nor|nothing|without|cannot|nobody|none|hardly|barely)\b|n['’]t\b",
    re.I,
)
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def diagnostics(source, output, analyzer):
    old = WORDS.findall(source.lower())
    new = WORDS.findall(output.lower())
    overlap = len(set(old) & set(new)) / max(1, len(set(old) | set(new)))
    a = analyzer.polarity_scores(source)["compound"]
    b = analyzer.polarity_scores(output)["compound"]
    flags = []
    if not new or not 0.55 <= len(new) / max(1, len(old)) <= 1.7:
        flags.append("length")
    if len(NEG.findall(source)) != len(NEG.findall(output)):
        flags.append("negation")
    if sorted(NUM.findall(source)) != sorted(NUM.findall(output)):
        flags.append("numbers")

    # Heuristic for changed proper nouns, titles or emphasis. Send to review only.
    def name_hints(s):
        return {
            word.lower()
            for word in WORDS.findall(s)[1:]
            if len(word) > 2
            and word[0].isupper()
            and word.lower()
            not in {
                "the",
                "and",
                "but",
                "for",
                "with",
                "that",
                "this",
                "you",
                "she",
                "his",
                "her",
                "its",
            }
        }

    if name_hints(source) - set(new) or name_hints(output) - set(old):
        flags.append("names")
    cues = {
        "worst",
        "best",
        "least",
        "most",
        "less",
        "more",
        "only",
        "too",
        "very",
        "extremely",
    }
    if (set(old) & cues) != (set(new) & cues):
        flags.append("intensity")
    if a * b < 0 and min(abs(a), abs(b)) >= 0.05:
        flags.append("polarity")
    if abs(a - b) > 0.4:
        flags.append("score_shift")
    if overlap < 0.25:
        flags.append("low_overlap")
    if "\n" in output or re.match(
        r"^(here is|paraphrase|rephrased|sure[,:])", output, re.I
    ):
        flags.append("format")
    return flags, dict(source_score=a, output_score=b, jaccard=round(overlap, 4))


def evaluate():

    analyzer = SentimentIntensityAnalyzer()
    tasks = load_plan()
    source_rows = {r["record"]: r for r in select()}
    assert len(source_rows) == len(tasks) == 100 and set(source_rows) == {
        t["record"] for t in tasks
    }
    rows = {
        (r["record"], r["method"]): r
        for file in (*PIVOTS, "qwen")
        for r in read(PILOT / (file + ".csv"))
    }
    times = Counter()
    for lang in PIVOTS:
        times.update(json.loads((PILOT / (lang + "_time.json")).read_text())["seconds"])
    times["qwen"] = json.loads((PILOT / "qwen_time.json").read_text())["seconds"]
    times["wordnet"] = float((PILOT / "plan_time.txt").read_text())
    # Only IDs and hashes of originals are used in duplicate detection.
    if (ROOT / "work/eda/splits.csv").is_file():
        originals = {x["normalized_sha256"] for x in read(ROOT / "work/eda/splits.csv")}
    else:
        with (ROOT / "work/eda/IMDb_49502.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            originals = {x["normalized_sha256"] for x in csv.DictReader(f)}
    assert len(originals) == 49502
    manual = json.loads(
        (ROOT / "data/text/reviews_120_label_studio.json").read_text(
            encoding="utf-8-sig"
        )
    )
    fragments = [
        " " + " ".join(re.findall("[a-z0-9]+", t["data"]["review"].lower())) + " "
        for t in manual
    ]
    out = []
    for method in METHODS:
        for t in tasks:
            k = t["record"]
            r = source_rows[k]
            assert t["val_fold"] == r["val_fold"] and t["sentiment"] == r["sentiment"]
            text = r["review"]
            start, end = int(t["start"]), int(t["end"])
            assert text[start:end] == t["source"]
            piece = (
                {"output": t["wordnet"], "edit": t["edit"]}
                if method == "wordnet"
                else rows[k, method]
            )
            variant = piece["output"]
            transformed = text[:start] + variant + text[end:]
            key = digest(transformed)
            flags, features = diagnostics(t["source"], variant, analyzer)
            invalid = []
            if key in originals:
                invalid.append("original")
            if method == "bt_then_wordnet" and not piece["edit"]:
                invalid.append("missing_synonym")
            if method in ("bt_then_wordnet", "wordnet_then_bt"):
                prev = t["wordnet"] if method == "wordnet_then_bt" else t["source"]
                if digest(piece["back"]) == digest(prev):
                    invalid.append("unchanged_translation")
            normalized = (
                " " + " ".join(re.findall("[a-z0-9]+", transformed.lower())) + " "
            )
            if any(fragment in normalized for fragment in fragments):
                invalid.append("manual_overlap")
            out.append(
                dict(
                    id=f"{k}-{method}",
                    record=k,
                    val_fold=t["val_fold"],
                    sentiment=t["sentiment"],
                    method=method,
                    pivot=piece.get("pivot", ""),
                    source=t["source"],
                    output=variant,
                    intermediate=piece.get("intermediate", ""),
                    back=piece.get("back", ""),
                    edit=piece.get("edit", ""),
                    normalized_sha256=key,
                    invalid="|".join(invalid),
                    flags="|".join(flags),
                    **features,
                    review=transformed,
                )
            )
    assert len(out) == 500 and len({r["id"] for r in out}) == 500
    seen = set()
    # Deterministic precedence, shared duplicates are assigned only once.
    for r in out:
        if not r["invalid"] and not r["flags"]:
            if r["normalized_sha256"] in seen:
                r["invalid"] = "repeat_across_methods"
            else:
                seen.add(r["normalized_sha256"])
        r["status"] = (
            "reject" if r["invalid"] else "check" if r["flags"] else "candidate"
        )
    results = []
    for method in METHODS:
        batch = [r for r in out if r["method"] == method]
        changed = [r for r in batch if "original" not in r["invalid"]]
        passed = [r for r in batch if r["status"] == "candidate"]
        results.append(
            dict(
                method=method,
                attempts=len(batch),
                different=len(changed),
                complete=sum(
                    not r["invalid"] or r["invalid"] == "repeat_across_methods"
                    for r in batch
                ),
                check=sum(r["status"] == "check" for r in batch),
                reject=sum(r["status"] == "reject" for r in batch),
                candidates=len(passed),
                negative=sum(r["sentiment"] == "negative" for r in passed),
                positive=sum(r["sentiment"] == "positive" for r in passed),
                negation_flags=sum("negation" in r["flags"] for r in batch),
                polarity_flags=sum("polarity" in r["flags"] for r in batch),
                word_set_change=round(
                    sum(1 - r["jaccard"] for r in batch) / len(batch), 4
                ),
                seconds=round(times[method], 3),
            )
        )
    write(PILOT / "all_attempts.csv", out)
    write(PILOT / "candidates.csv", [r for r in out if r["status"] == "candidate"])
    write(
        PILOT / "review.csv",
        [
            {
                k: r[k]
                for k in (
                    "id",
                    "method",
                    "pivot",
                    "sentiment",
                    "source",
                    "output",
                    "status",
                    "flags",
                    "invalid",
                )
            }
            for r in out
        ],
    )
    write(PILOT_SUMMARY / "pilot_summary.csv", results)
    for result in results:
        print(result, flush=True)


def run_pilot(stage="all"):
    if stage in ("all", "plan"):
        plan()
    for pivot in PIVOTS:
        if stage in ("all", pivot):
            translate_pivot(pivot)
    if stage in ("all", "qwen"):
        generate_qwen()
    if stage in ("all", "evaluate"):
        evaluate()


# Подготовка WordNet, моделей перевода и Qwen

REVISIONS = {
    "en-fr": ["Helsinki-NLP/opus-mt-en-fr", "dd7f6540a7a48a7f4db59e5c0b9c42c8eea67f18"],
    "fr-en": ["Helsinki-NLP/opus-mt-fr-en", "c4aed37b318c763fd177aa449b44e3b783cc6c02"],
    "en-de": ["Helsinki-NLP/opus-mt-en-de", "6183067f769a302e3861815543b9f312c71b0ca4"],
    "de-en": ["Helsinki-NLP/opus-mt-de-en", "1a922f3b32a8e809e17a47d4b32142d8105924e5"],
    "en-es": ["Helsinki-NLP/opus-mt-en-es", "5bc4493d463cf000c1f0b50f8d56886a392ed4ab"],
    "es-en": ["Helsinki-NLP/opus-mt-es-en", "c96e2c5399ebfae4fc43d9669556b9afa74bb69d"],
    "llm": [
        "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
    ],
}
QWEN_SHA = "0979f33d1bc58afcf696d13f57977644e7b11a6f0eec3e631d8e9463d18c0717"


def prepare_pilot(offline=False):
    import nltk
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import hf_hub_download

    wordnet_dir = MODELS / "nltk_data"
    if not (wordnet_dir / "corpora/wordnet.zip").is_file():
        if offline:
            raise FileNotFoundError("WordNet is missing")
        nltk.download("wordnet", download_dir=str(wordnet_dir), raise_on_error=True)
    for key, (repo, revision) in REVISIONS.items():
        local = MODELS / key
        dest = MODELS / "int8" / key
        files = ["config.json", "tokenizer_config.json"]
        if key == "llm":
            files += ["model.safetensors", "special_tokens_map.json", "tokenizer.json"]
        else:
            files += ["vocab.json", "source.spm", "target.spm"]
            if not (dest / "model.bin").is_file():
                files.append("pytorch_model.bin")
        for name in files:
            if not (local / name).is_file():
                if offline:
                    raise FileNotFoundError(str(local / name))
                hf_hub_download(
                    repo, filename=name, revision=revision, local_dir=str(local)
                )
        if key == "llm":
            with (local / "model.safetensors").open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != QWEN_SHA:
                    raise ValueError("Qwen checksum mismatch")
        elif not (dest / "model.bin").is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            TransformersConverter(str(local)).convert(str(dest), quantization="int8")
        print("Ready", key, flush=True)


# Проверки смысла и тональности

CHECK_MODELS = ROOT / "work/text_preparation/check_models"
THRESHOLDS = {
    "min_entailment": 0.55,
    "max_contradiction": 0.22,
    "min_post_edit_entailment": 0.72,
    "max_p_change": 0.20,
}


CHECK_MODELS_CONFIG = {
    "nli": {
        "files": [
            "config.json",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
        "repo": "cross-encoder/nli-MiniLM2-L6-H768",
        "revision": "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
        "sha256": "ec9c5b6a08b60d7a01b465c7ed44b496244dfd1bed3274c95875a74cea89ab35",
    },
    "sentiment": {
        "files": ["config.json", "tokenizer_config.json", "vocab.txt"],
        "repo": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "revision": "714eb0fa89d2f80546fda750413ed43d93601a13",
        "sha256": "7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa",
    },
}


def prepare_checks(offline=True):
    config = CHECK_MODELS_CONFIG
    for name, spec in config.items():
        dest = CHECK_MODELS / name
        for file in spec["files"] + ["model.safetensors"]:
            if not (dest / file).is_file():
                if offline:
                    raise FileNotFoundError(dest / file)
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    spec["repo"],
                    revision=spec["revision"],
                    filename=file,
                    local_dir=str(dest),
                )
        with (dest / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
                raise ValueError(f"Checksum mismatch: {name}")


def reasons(scores):
    t = THRESHOLDS
    errors = []
    if scores["entailment_min"] < t["min_entailment"]:
        errors.append("entailment")
    if scores["contradiction_max"] > t["max_contradiction"]:
        errors.append("contradiction")
    a, b = scores["positive_before"], scores["positive_after"]
    if (a >= 0.5) != (b >= 0.5) or abs(a - b) > t["max_p_change"] + 1e-9:
        errors.append("sentiment")
    if "post_entailment" in scores and (
        scores["post_entailment"] < t["min_post_edit_entailment"]
        or scores["post_contradiction"] > t["max_contradiction"]
    ):
        errors.append("post_synonym")
    return errors


def normalize(s):
    s = re.sub(r"\bw/\s+", "with ", s, flags=re.I)
    s = re.sub(r"\bIm\b", "I'm", s)
    return re.sub(
        r"\b(didn|don|doesn|haven|hasn|couldn|can|won|isn|aren|wasn|weren|wouldn|shouldn)t\b",
        r"\1't",
        s,
        flags=re.I,
    )


class Check:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(3)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if self.device == "mps" else torch.float32
        self.models = {}
        self.cache = {}
        for name in ["nli", "sentiment"]:
            path = CHECK_MODELS / name
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = (
                AutoModelForSequenceClassification.from_pretrained(
                    path, local_files_only=True, dtype=dtype
                )
                .eval()
                .to(self.device)
            )
            self.models[name] = (tok, model)
            self.cache[name] = {}
            labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
            if name == "nli":
                self.e, self.c = labels["entailment"], labels["contradiction"]
            else:
                self.p = labels["positive"]

    def predict(self, name, items):
        tok, model = self.models[name]
        cache = self.cache[name]
        todo = sorted(set(items) - set(cache), key=lambda p: (sum(map(len, p)), p))
        for i in range(0, len(todo), 48):
            batch = todo[i : i + 48]
            cols = [list(col) for col in zip(*batch)]
            encoding = tok(*cols, padding=True, truncation=False, return_tensors="pt")
            if encoding.input_ids.shape[1] > 510:
                raise ValueError("Input too long for classifier")
            with self.torch.inference_mode():
                out = (
                    model(**encoding.to(self.device))
                    .logits.float()
                    .softmax(-1)
                    .cpu()
                    .tolist()
                )
            cache.update(zip(batch, out, strict=True))
        return [cache[p] for p in items]

    def score(self, rows):
        # The polarity of the sentence can differ from the label of the whole review.
        inputs = [(normalize(r["source"]), normalize(r["output"])) for r in rows]
        post = [
            (normalize(r["back"]), normalize(r["output"]))
            for r in rows
            if r["method"] == "bt_then_wordnet" and r["edit"]
        ]
        nli = self.predict(
            "nli", [p for a, b in inputs + post for p in [(a, b), (b, a)]]
        )
        polar = self.predict("sentiment", [(x,) for pair in inputs for x in pair])

        def pair(i):
            f, b = nli[2 * i : 2 * i + 2]
            return min(f[self.e], b[self.e]), max(f[self.c], b[self.c])

        j = len(rows)
        for i, r in enumerate(rows):
            e, c = pair(i)
            vals = dict(
                entailment_min=e,
                contradiction_max=c,
                positive_before=polar[2 * i][self.p],
                positive_after=polar[2 * i + 1][self.p],
            )
            if r["method"] == "bt_then_wordnet" and r["edit"]:
                vals["post_entailment"], vals["post_contradiction"] = pair(j)
                j += 1
            if not all(0 <= v <= 1 for v in vals.values()):
                raise ValueError("Invalid probabilities")
            r.update(vals)
            r["model_flags"] = "|".join(reasons(vals))


# Повторные попытки в пределах класса и фолда

OUT = ROOT / "work/text_preparation/augmentation_checked"
SUMMARY = ROOT / "work/text_preparation/augmentation_checked/summary"
MAX_PROPOSALS = 4
LIMIT_PARENTS = 20
# Manual review of the initial pilot: 'good buzz' became 'good mood'.
MANUAL_EXCLUSIONS = {"52360020fbe145f48ac7ffb2cf5f20dbf1cf786f07f72f30e3770921284145a9"}


def write_history(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stratum(r):
    return r["sentiment"], r["val_fold"]


def clean_terms(text):
    return " " + " ".join(re.findall("[a-z0-9]+", text.lower())) + " "


class Engine:
    def __init__(self):
        self.rules = lexicon()
        self.vader = SentimentIntensityAnalyzer()
        self.checker = Check()
        self.durations = Counter()
        self.qwen = None
        self.translators = {}
        self.train = {r["record"]: r for r in read(TRAIN)}
        assert len(self.train) == 8000 and all(
            r["split"] == "train" for r in self.train.values()
        )
        self.plan = {r["record"]: r for r in load_plan()}
        assert len(self.plan) == 100
        self.by_class = defaultdict(list)
        for key, r in self.train.items():
            if key not in self.plan:
                self.by_class[stratum(r)].append(key)
        for k, ids in self.by_class.items():
            ids.sort(key=int)
            random.Random(f"{SEED}:{k}").shuffle(ids)
        path = ROOT / "work/eda/splits.csv"
        if not path.exists():
            path = path.with_name("IMDb_49502.csv")
        with path.open(encoding="utf-8-sig", newline="") as f:
            self.known = {r["normalized_sha256"] for r in csv.DictReader(f)}
        assert len(self.known) == 49502
        self.fragments = [
            clean_terms(t["data"]["review"])
            for t in json.loads(
                (ROOT / "data/text/reviews_120_label_studio.json").read_text(
                    encoding="utf-8-sig"
                )
            )
        ]
        self.accepted = []
        self.history = []
        self.used = set()

    @lru_cache(maxsize=256)
    def options(self, key, method):
        try:
            sentences = passages(self.train[key]["review"], self.rules)
        except ValueError:
            return []
        # Try a different sentence first. Very short reviews may have few options.
        options = []
        for _, start, s, changes in sentences:
            if method in ("wordnet", "wordnet_then_bt") and not changes:
                continue
            if len(WORDS.findall(s)) > 48 and key not in self.plan:
                continue
            edit = changes[0] if changes else ("", "")
            options.append((start, s, *edit))
        if method == "wordnet":
            for _, start, s, changes in sentences:
                options.extend((start, s, *x) for x in changes[1:])
        if not options:
            return []
        if method != "wordnet":
            options = (options * MAX_PROPOSALS)[:MAX_PROPOSALS]
        return options[:MAX_PROPOSALS]

    def next_job(self, slot):
        method = slot["method"]
        while True:
            key = slot["key"]
            opts = self.options(key, method)
            if slot["pos"] < len(opts):
                break
            pool = self.by_class[stratum(self.train[key])]
            if not pool or slot["replacement"] >= LIMIT_PARENTS:
                raise RuntimeError(
                    f"No replacement for {slot['id']}. Quotas have not been relaxed."
                )
            slot.update(key=pool.pop(), pos=0, replacement=slot["replacement"] + 1)
        pos = slot["pos"]
        start, s, wordnet, edit = opts[pos]
        slot["pos"] += 1
        lang = (
            PIVOTS[(slot["lang"] + pos + slot["replacement"]) % 3]
            if method in METHODS[1:4]
            else ""
        )
        r = self.train[key]
        return dict(
            slot=slot["id"],
            original_id=slot["first"],
            record=key,
            method=method,
            val_fold=r["val_fold"],
            sentiment=r["sentiment"],
            replacement=slot["replacement"],
            attempt=pos + 1,
            source=s,
            start=start,
            wordnet=wordnet,
            pivot=lang,
            edit=edit if method in ("wordnet", "wordnet_then_bt") else "",
            back="",
            intermediate="",
            output=wordnet if method == "wordnet" else "",
        )

    def translate(self, jobs, lang):
        if lang not in self.translators:
            self.translators[lang] = (
                Translate("en-" + lang),
                Translate(lang + "-en"),
            )
        first, second = self.translators[lang]
        phrases = [
            r["wordnet"] if r["method"] == "wordnet_then_bt" else r["source"]
            for r in jobs
        ]
        middle = first(phrases)
        back = second(middle)
        for r, tmp, out in zip(jobs, middle, back, strict=True):
            r.update(back=out, intermediate=tmp, output=out)
            if r["method"] == "bt_then_wordnet":
                changes = list(edits(out, self.rules))
                if changes:
                    r["output"], r["edit"] = changes[0]

    def rephrase(self, jobs, turn):
        import mlx.core as mx
        from mlx_lm import batch_generate, load
        from mlx_lm.sample_utils import make_sampler

        if self.qwen is None:
            self.qwen = load(str(MODELS / "llm"))
        model, tok = self.qwen
        mx.random.seed(SEED + turn)
        for offset in range(0, len(jobs), 10):
            group = jobs[offset : offset + 10]
            prompts = []
            for j in group:
                p = tok.apply_chat_template(
                    [
                        {"role": "system", "content": PROMPT},
                        {
                            "role": "user",
                            "content": json.dumps(j["source"], ensure_ascii=False),
                        },
                    ],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                prompts.append(p["input_ids"] if hasattr(p, "keys") else p)
            outputs = batch_generate(
                model,
                tok,
                prompts,
                max_tokens=[
                    min(144, max(40, 3 * len(WORDS.findall(j["source"]))))
                    for j in group
                ],
                sampler=make_sampler(
                    temp=(0.30, 0.52, 0.65)[(turn - 1) % 3], top_p=0.9
                ),
                completion_batch_size=10,
                prefill_batch_size=5,
            )
            for r, out in zip(group, outputs.texts, strict=True):
                value = out.strip()
                r["output"] = (
                    value[1:-1].strip()
                    if value.startswith('"') and value.endswith('"')
                    else value
                )

    def inspect(self, r):
        text = self.train[r["record"]]["review"]
        i = int(r["start"])
        j = i + len(r["source"])
        assert text[i:j] == r["source"]
        result = text[:i] + r["output"] + text[j:]
        key = digest(result)
        flags, _ = diagnostics(r["source"], r["output"], self.vader)
        if key in self.known or key in self.used:
            flags.append("duplicate")
        if r["method"] == "bt_then_wordnet" and not r["edit"]:
            flags.append("missing_synonym")
        if r["method"] in ("bt_then_wordnet", "wordnet_then_bt"):
            before = r["wordnet"] if r["method"] == "wordnet_then_bt" else r["source"]
            if digest(r["back"]) == digest(before):
                flags.append("unchanged_translation")
        words = clean_terms(result)
        if any(f in words for f in self.fragments):
            flags.append("manual_overlap")
        r.update(review=result, normalized_sha256=key, base_flags="|".join(flags))

    def screen(self, rows, first=False):
        start = time.perf_counter()
        batch = rows if first else [r for r in rows if not r["base_flags"]]
        if batch:
            self.checker.score(batch)
        self.durations["checks"] += time.perf_counter() - start
        passed = set()
        for r in rows:
            key = r["normalized_sha256"]
            if key in MANUAL_EXCLUSIONS:
                r["base_flags"] = "manual_review"
            if key in self.used and not r["base_flags"]:
                r["base_flags"] = "duplicate"
            ok = not r["base_flags"] and not r.get("model_flags")
            r["accepted"] = int(ok)
            if ok:
                self.used.add(key)
                self.accepted.append(r)
                passed.add(r["slot"])
            self.history.append(r)
        return passed

    def run(self):
        slots = {}
        first = read(PILOT / "all_attempts.csv")
        assert len(first) == 500
        for r in first:
            key = r["record"]
            source = self.train[key]
            assert stratum(source) == stratum(r) and source["split"] == "train"
            p = self.plan[key]
            assert (
                r["source"] == p["source"]
                and digest(r["review"]) == r["normalized_sha256"]
            )
            lang = PIVOTS.index(r["pivot"]) if r["pivot"] else 0
            slots[r["id"]] = dict(
                id=r["id"],
                method=r["method"],
                key=key,
                first=key,
                pos=1,
                replacement=0,
                lang=lang,
            )
            r.update(
                slot=r["id"],
                original_id=key,
                attempt=1,
                replacement=0,
                start=int(p["start"]),
                base_flags=r["invalid"] or r["flags"],
            )
        assert len(slots) == 500
        ok = self.screen(first, first=True)
        for key in ok:
            del slots[key]
        print(
            "first",
            len(ok),
            dict(Counter(r["method"] for r in self.accepted)),
            flush=True,
        )
        turn = 0
        while slots:
            turn += 1
            start = time.perf_counter()
            jobs = [self.next_job(slot) for slot in slots.values()]
            self.durations["planning"] += time.perf_counter() - start
            for lang in PIVOTS:
                group = [r for r in jobs if r["pivot"] == lang]
                if group:
                    start = time.perf_counter()
                    self.translate(group, lang)
                    self.durations["translation"] += time.perf_counter() - start
            group = [r for r in jobs if r["method"] == "qwen"]
            if group:
                start = time.perf_counter()
                self.rephrase(group, turn)
                self.durations["qwen"] += time.perf_counter() - start
            start = time.perf_counter()
            for r in jobs:
                self.inspect(r)
            self.durations["heuristics"] += time.perf_counter() - start
            ok = self.screen(jobs)
            for key in ok:
                del slots[key]
            print(
                turn,
                "tried",
                len(jobs),
                "accepted",
                len(ok),
                "remaining",
                len(slots),
                dict(self.durations),
                flush=True,
            )
        assert len(self.used) == 500
        write_history(OUT / "accepted.csv", self.accepted)
        write_history(OUT / "history.csv", self.history)
        full = [
            {
                k: v
                for k, v in r.items()
                if k not in ("review", "intermediate", "wordnet", "back")
            }
            for r in self.history
        ]
        write_history(OUT / "review.csv", full)
        return dict(self.durations)


def retry_pilot():
    prepare_checks()
    engine = Engine()
    print("Checks running on", engine.checker.device, flush=True)
    start = time.perf_counter()
    timing = engine.run()
    timing["elapsed"] = time.perf_counter() - start
    timing["version_one_processing"] = sum(
        float(r["seconds"]) for r in read(PILOT_SUMMARY / "pilot_summary.csv")
    )
    timing["device"] = engine.checker.device
    timing["limits"] = THRESHOLDS
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print("Complete", timing, flush=True)


# Основная генерация

WORK = ROOT / "work/text_preparation/augmentation_10000"
DEST = ROOT / "data/synthetic_data/text/IMDb_synthetic_10000.csv"
REPORT = ROOT / "work/text_preparation/augmentation_10000/summary/summary.csv"
GROUPS = [(label, str(i)) for i in range(1, 6) for label in ("negative", "positive")]
PER_GROUP = 200
TOTAL = PER_GROUP * len(GROUPS) * len(METHODS)
BATCH = 120


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    temp.replace(path)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def assignment(train):
    pools = defaultdict(list)
    for k, r in train.items():
        assert r["split"] == "train" and r["normalized_sha256"] == digest(r["review"])
        pools[stratum(r)].append(k)
    assert set(pools) == set(GROUPS)
    result = {}
    for group, keys in pools.items():
        assert len(keys) == 800
        keys.sort(key=int)
        random.Random(f"imdb:{SEED}:{group}").shuffle(keys)
        for i, m in enumerate(METHODS):
            result[m, group] = (
                keys[160 * i : 160 * (i + 1)] + keys[160 * (i + 1) :] + keys[: 160 * i]
            )
    return result


def validate(rows, train, known):
    assert len(rows) == len({r["normalized_sha256"] for r in rows}) == TOTAL
    counts = Counter()
    for r in rows:
        src = train[r["record"]]
        assert src["split"] == "train" and stratum(r) == stratum(src)
        counts[r["method"], stratum(r)] += 1
        i = int(r["start"])
        j = i + len(r["source"])
        assert src["review"][i:j] == r["source"]
        assert r["review"] == src["review"][:i] + r["output"] + src["review"][j:]
        assert (
            digest(r["review"]) == r["normalized_sha256"]
            and r["normalized_sha256"] not in known
        )
        assert (
            r["accepted"] == 1
            and not r["base_flags"]
            and not r["model_flags"]
            and not reasons(r)
        )
        if r["method"] == "bt_then_wordnet":
            assert r["edit"] and "post_entailment" in r
        if r["method"] == "wordnet_then_bt":
            assert r["edit"]
    assert counts == Counter({(m, g): PER_GROUP for m in METHODS for g in GROUPS})
    for fold in range(1, 6):
        active = [r for r in rows if r["val_fold"] != str(fold)]
        assert len(active) == 8000 and all(
            train[r["record"]]["val_fold"] != str(fold) for r in active
        )


class Generation(Engine):
    def __init__(self):
        super().__init__()
        self.pools = assignment(self.train)
        self.known.update(
            r["normalized_sha256"]
            for r in read(
                ROOT / "work/text_preparation/augmentation_checked/history.csv"
            )
        )
        self.taken = Counter()
        self.tries = Counter()
        self.frequency = Counter()
        self.elapsed = 0.0
        self.batch = 0
        self.by_source = Counter()
        self.rejections = Counter()
        self.runtime = Counter()
        self.history = []
        self.pivot = {key: int(key) % 3 for key in self.train}
        for path in sorted(WORK.glob("batch_*.json")):
            self.record(json.loads(path.read_text(encoding="utf8")))
        print("Ready", self.checker.device, "restored", len(self.accepted), flush=True)

    @lru_cache(maxsize=2400)
    def options(self, key, method):
        choices = super().options(key, method)
        return [
            (i, s, w, edit)
            for i, s, w, edit in choices
            if len(s) <= 280
            and len(WORDS.findall(s)) <= 48
            and "<" not in s
            and ">" not in s
            and "\n" not in s
            and len(s.encode()) <= 320
        ]

    def record(self, pack):
        assert pack["batch"] == self.batch + 1
        self.batch = pack["batch"]
        self.elapsed += pack["seconds"]
        for r in pack["rows"]:
            key, m = r["record"], r["method"]
            assert (
                stratum(self.train[key]) == stratum(r)
                and self.tries[m, key] + 1 == r["attempt"]
            )
            self.tries[m, key] += 1
            self.runtime[m] += pack["seconds"] / len(pack["rows"])
            if r["accepted"]:
                assert (
                    r["normalized_sha256"] not in self.used
                    and r["normalized_sha256"] not in self.known
                )
                self.used.add(r["normalized_sha256"])
                self.accepted.append(r)
                self.taken[m, stratum(r)] += 1
                self.frequency[m, key] += 1
                self.by_source[key] += 1
            else:
                self.rejections.update(
                    filter(
                        None,
                        (r["base_flags"] + "|" + r.get("model_flags", "")).split("|"),
                    )
                )

    def jobs(self, method):
        jobs = []
        for group in GROUPS:
            left = PER_GROUP - self.taken[method, group]
            if not left:
                continue
            wanted = min(BATCH // len(GROUPS), left)
            pool = self.pools[method, group]
            # Try all original sources before asking for a second variant.
            # Only then use additional train reviews of the same fold and class.
            primary = sorted(
                pool[:160],
                key=lambda k: (self.frequency[method, k], self.tries[method, k]),
            )
            others = sorted(
                pool[160:], key=lambda k: (self.by_source[k], self.tries[method, k])
            )
            for key in primary + others:
                pos = self.tries[method, key]
                if self.frequency[method, key] >= 2 or pos >= len(
                    self.options(key, method)
                ):
                    continue
                slot = dict(
                    id=f"{method}-{key}-{pos + 1}",
                    method=method,
                    key=key,
                    first=key,
                    pos=pos,
                    replacement=0,
                    lang=self.pivot[key],
                )
                job = self.next_job(slot)
                job["reserve_source"] = int(key not in pool[:160])
                jobs.append(job)
                wanted -= 1
                if not wanted:
                    break
            if wanted == min(BATCH // len(GROUPS), left):
                raise RuntimeError(
                    f"No eligible sources for {method} {group}: {left} remaining"
                )
        return jobs

    def progress(self, status):
        data = {
            "status": status,
            "updated": stamp(),
            "pid": os.getpid(),
            "accepted": len(self.accepted),
            "target": TOTAL,
            "attempts": sum(self.tries.values()),
            "unique_sources": len(self.by_source),
            "seconds": round(self.elapsed, 2),
            "batches": self.batch,
            "methods": {m: sum(self.taken[m, g] for g in GROUPS) for m in METHODS},
        }
        save(WORK / "progress.json", data)
        print(
            data["updated"],
            status,
            len(self.accepted),
            "/",
            TOTAL,
            "attempts",
            data["attempts"],
            data["methods"],
            flush=True,
        )

    def run(self):
        self.progress("running")
        for method in METHODS:
            while True:
                start = time.monotonic()
                jobs = self.jobs(method)
                if not jobs:
                    break
                for lang in PIVOTS:
                    group = [r for r in jobs if r["pivot"] == lang]
                    if group:
                        self.translate(group, lang)
                if method == "qwen":
                    self.rephrase(jobs, self.batch + 1)
                for r in jobs:
                    self.inspect(r)
                    if len(r["output"]) > 480 or any(
                        x in r["output"] for x in ("<", ">", "\ufffd")
                    ):
                        r["base_flags"] = "format"
                # The inherited screen mutates its buffers. Commit only after the
                # complete batch is persisted, so resume can replay each batch once.
                prior = len(self.accepted)
                self.screen(jobs)
                for row in self.accepted[prior:]:
                    self.used.remove(row["normalized_sha256"])
                del self.accepted[prior:]
                self.history.clear()
                for r in jobs:
                    if not r["accepted"]:
                        r.pop("review")
                pack = {
                    "batch": self.batch + 1,
                    "seconds": time.monotonic() - start,
                    "rows": jobs,
                }
                save(WORK / f"batch_{self.batch + 1:05d}.json", pack)
                self.record(pack)
                self.progress("running")
        self.finish()

    def finish(self):
        validate(self.accepted, self.train, self.known)
        rows = []
        for i, r in enumerate(self.accepted, 1):
            rows.append(
                dict(
                    id=f"IMDB-S{i:05d}",
                    source_id=r["record"],
                    review=r["review"],
                    sentiment=r["sentiment"],
                    method=r["method"],
                    val_fold=r["val_fold"],
                    split="train",
                    normalized_sha256=r["normalized_sha256"],
                )
            )
        stats = []
        for m in METHODS:
            selected = [r for r in self.accepted if r["method"] == m]
            stats.append(
                dict(
                    method=m,
                    accepted=len(selected),
                    attempts=sum(
                        n for (method, k), n in self.tries.items() if method == m
                    ),
                    sources=len({r["record"] for r in selected}),
                    negative=sum(r["sentiment"] == "negative" for r in selected),
                    positive=sum(r["sentiment"] == "positive" for r in selected),
                    seconds=round(self.runtime[m], 3),
                )
            )
        table(DEST, rows)
        assert read(DEST) == rows
        table(REPORT, stats)
        save(WORK / "rejection_counts.json", dict(self.rejections))
        self.progress("completed")


def generate():
    import fcntl

    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = hashlib.sha256()
        for path in (
            TRAIN,
            ROOT / "work/text_preparation/augmentation_checked/history.csv",
            ROOT / "data/text/reviews_120_label_studio.json",
        ):
            digest.update(path.read_bytes())
        # Match the original serialized model manifests when resuming an existing run.
        for manifest in (CHECK_MODELS_CONFIG, REVISIONS):
            digest.update((json.dumps(manifest, indent=2) + "\n").encode())
        signature = WORK / "inputs.sha256"
        if signature.exists():
            assert signature.read_text() == digest.hexdigest()
        else:
            if DEST.exists():
                raise FileExistsError(DEST)
            signature.write_text(digest.hexdigest())
        try:
            print(stamp(), "Starting IMDb 10000", os.getpid(), flush=True)
            prepare_checks()
            Generation().run()
        except BaseException as exc:
            path = WORK / "progress.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            data.update(status="interrupted", updated=stamp(), error=type(exc).__name__)
            save(path, data)
            raise


# Автоматический запуск ноутбука проверки качества

LOG = WORK
LOCAL = ROOT / "work/text_metrics/quality"


def progress(stage, **values):
    LOCAL.mkdir(parents=True, exist_ok=True)
    file = LOCAL / "progress.json"
    tmp = file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                stage=stage,
                updated=datetime.now().astimezone().isoformat(timespec="seconds"),
                **values,
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(file)


def ready():
    path = LOG / "progress.json"
    if path.exists():
        info = json.loads(path.read_text())
        if info["status"] != "completed" or info["accepted"] != 10000:
            return False
    return ADDITION.is_file()


NOTEBOOK = ROOT / "notebooks/text/text_synthetic_quality.ipynb"


def wait_for_generation(wait):
    while not ready():
        state = LOG / "progress.json"
        if not wait or not state.is_file():
            raise FileNotFoundError(
                "Нет готового набора. Для ожидания активной генерации укажите --wait."
            )
        info = json.loads(state.read_text())
        if info["status"] == "completed" and ready():
            break
        if info["status"] != "running" or info["target"] != 10000:
            raise RuntimeError(
                f"Генерация остановлена или не соответствует плану. Статус {info['status']}"
            )
        try:
            os.kill(int(info["pid"]), 0)
        except ProcessLookupError:
            if ready():
                break
            raise RuntimeError("Генератор завершился без итогового файла.")
        progress(
            "waiting", accepted=info["accepted"], target=info["target"], pid=os.getpid()
        )
        time.sleep(20)


def execute(book):
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(
        book,
        km=manager,
        timeout=14400,
        startup_timeout=180,
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
        record_timing=False,
    )
    client.execute(cleanup_kc=True)
    cells = [c for c in book.cells if c.cell_type == "code"]
    figures = sum(
        "image/png" in item.get("data", {}) for c in cells for item in c.outputs
    )
    if any(c.execution_count is None for c in cells) or figures != 3:
        raise RuntimeError("Ноутбук выполнен не полностью или отсутствует график.")


def run(wait):
    import nbformat

    source = NOTEBOOK.read_bytes()
    book = nbformat.reads(source.decode(), as_version=4)
    wait_for_generation(wait)
    print("Генерация завершена. Проверяем данные и выполняем ноутбук.", flush=True)
    progress("validating")
    execute(book)
    nbformat.validate(book)
    result = json.loads((LOCAL / "progress.json").read_text())
    if (
        result["stage"] != "completed"
        or result["pairs"] != 10000
        or result["map_pairs"] != 1500
    ):
        raise RuntimeError("Не удалось подтвердить объём итогового анализа.")
    dest = NOTEBOOK if NOTEBOOK.read_bytes() == source else LOCAL / NOTEBOOK.name
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(nbformat.writes(book) + "\n", encoding="utf-8")
    tmp.replace(dest)
    progress(
        "completed",
        pairs=result["pairs"],
        unique_sources=result["unique_sources"],
        map_pairs=result["map_pairs"],
        notebook=str(dest.relative_to(ROOT)),
    )
    print("Сохранено", dest, flush=True)


def run_quality(wait):
    import fcntl

    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(wait)
        except BaseException as exc:
            progress("error", error=type(exc).__name__, message=str(exc)[-500:])
            raise


# Отчёты и контрольные примеры пилотной генерации

METHOD_NAMES = {
    "wordnet": "WordNet",
    "back_translation": "Перевод",
    "wordnet_then_bt": "WordNet → перевод",
    "bt_then_wordnet": "Перевод → WordNet",
    "qwen": "Qwen",
}
STATES = {"candidate": "Прошёл фильтры", "check": "Проверить", "reject": "Отсев"}
REASONS = {
    "length": "длина",
    "negation": "отрицание",
    "numbers": "числа",
    "names": "возможное изменение имени или названия",
    "intensity": "сравнение или усиление",
    "polarity": "смена знака VADER",
    "score_shift": "сдвиг VADER",
    "low_overlap": "мало общих слов",
    "format": "формат ответа",
    "original": "совпадение с исходным текстом",
    "missing_synonym": "нет замены WordNet",
    "unchanged_translation": "перевод не изменил текст",
    "manual_overlap": "совпадение с ручным фрагментом",
    "repeat_across_methods": "повтор другого метода",
}


def pilot_report():
    """Сформировать локальную страницу первого пилота."""
    data = read(PILOT / "review.csv")
    path = PILOT_SUMMARY / "pilot_summary.csv"
    if path.is_file():
        stats = read(path)
    else:
        with ZipFile(ROOT / "results/reproducibility.zip") as archive:
            raw = archive.read("text/augmentation_pilot/pilot_summary.csv")
        stats = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
        counts = Counter((r["method"], r["status"]) for r in data)
        for row in stats:
            for status, column in (
                ("candidate", "candidates"),
                ("check", "check"),
                ("reject", "reject"),
            ):
                if counts[row["method"], status] != int(row[column]):
                    raise ValueError(
                        "Локальные результаты отличаются от архива. Выполните оценку пилота."
                    )
    top = "".join(
        "<tr><td>"
        + METHOD_NAMES[r["method"]]
        + "</td>"
        + "".join(
            "<td>" + r[k].replace(".", ",") + "</td>"
            for k in (
                "attempts",
                "different",
                "reject",
                "check",
                "candidates",
                "seconds",
            )
        )
        + "</tr>"
        for r in stats
    )
    passed = sum(int(x["candidates"]) for x in stats)
    flagged = sum(int(x["check"]) for x in stats)
    rejected = len(data) - passed - flagged
    content = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>IMDb · пробная генерация</title>
<style>body{margin:0;background:#f3f6f7;color:#152e43;font:16px/1.53 system-ui,sans-serif}main{max-width:1080px;margin:auto}header{background:#12384b;color:white;padding:2em 5%;border-top:5px solid #e6a658}h1{font-size:clamp(26px,4vw,40px);line-height:1.16;margin:.3em 0}section,article{background:white;padding:1.4em 4%;margin-bottom:10px}h2{font-size:21px;margin:0 0 .6em}p{margin:8px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:.75em .6em;border-bottom:1px solid #dae4e7;text-align:right;font-size:14px}td:first-child,th:first-child{text-align:left}th{background:#e5efee}small{font-size:14px;color:#425b6c}nav{background:#e3edef;position:sticky;top:0;padding:12px 4%;display:flex;gap:10px;align-items:center;flex-wrap:wrap}select,input{font:inherit;border:1px solid #b5c6cf;border-radius:6px;padding:7px;max-width:100%;background:white;color:inherit}input{width:130px}article div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:20px}article p{overflow-wrap:anywhere}article b{color:#10665c}article[data-state=check] b{color:#b55510}article[data-state=reject] b{color:#aa3840}article[hidden]{display:none}strong{font-size:14px}#count{margin-left:auto}</style><main><header>IMDb · Текстовые данные<h1>Пять методов на одних и тех же 100 отзывах</h1>
<p>По 50 отзывов каждого класса. В каждом отзыве меняется один фрагмент. Остальная часть текста сохранена.</p></header>"""
    content += f"""<section><h2>Пилотная генерация</h2><p>Из 500 попыток <b>{passed}</b> прошли автоматические фильтры, <b>{flagged}</b> требуют проверки, <b>{rejected}</b> отсеяны. Сохранение тональности требует отдельной оценки.</p>
<div class="scroll"><table><thead><tr><th>Метод</th><th>Попытки</th><th>Изменились</th><th>Отсев</th><th>Проверить</th><th>Прошли</th><th>Время, с</th></tr></thead><tbody>{top}</tbody></table></div>
<p><small>Проверка совпадений учитывает нормализованные слова и цифры. При совпадении двух подходящих вариантов учитывается первый по порядку таблицы. Время дано на 100 примеров без загрузки моделей. Для WordNet учтены выбор фрагментов и подбор замен. В комбинациях с переводом первая замена WordNet уже подготовлена заранее.</small></p>
<p><small>В фильтрах учитываются отрицания, числа, написание имён, слова сравнения, длина, доля общих слов, формат ответа и словарная оценка VADER для фрагмента. Отличие знака этой оценки не всегда означает изменение смысла. Метки positive и negative относятся ко всему исходному отзыву.</small></p></section>"""
    content += (
        '<nav><select aria-label="Метод" id="method"><option value="">Все методы</option>'
        + "".join(f'<option value="{k}">{v}</option>' for k, v in METHOD_NAMES.items())
        + '</select><select id="state" aria-label="Статус"><option value="">Все статусы</option>'
        + "".join(f'<option value="{k}">{v}</option>' for k, v in STATES.items())
        + '</select><input id="record" placeholder="№ отзыва" aria-label="Номер отзыва"><span id="count"></span></nav>'
    )
    esc = escape
    blocks = []
    for r in data:
        k = r["method"]
        state = r["status"]
        num = int(r["id"].split("-")[0])
        reason = ", ".join(
            REASONS[s] for s in (r["invalid"] + "|" + r["flags"]).split("|") if s
        )
        language = " · EN → " + r["pivot"].upper() + " → EN" if r["pivot"] else ""
        blocks.append(
            f"""<article data-method="{k}" data-state="{state}" data-record="{num}"><strong>№ {num} · {METHOD_NAMES[k]}{language} · {esc(r["sentiment"])}</strong><p><b>{STATES[state]}</b> {esc(reason)}</p><div><p><small>Исходный фрагмент</small><br>{esc(r["source"])}</p><p><small>Полученный фрагмент</small><br>{esc(r["output"])}</p></div></article>"""
        )
    content += (
        "".join(blocks)
        + """</main><script>
const byId=id=>document.getElementById(id);
function update(){
let n=0;
for(const item of document.querySelectorAll('article')){
item.hidden=['method','state','record'].some(key=>byId(key).value.trim()&&item.dataset[key]!==byId(key).value.trim());
if(!item.hidden)n++;
}
byId('count').textContent='Показано '+n+' из 500';
}
document.addEventListener('input',update);update();
</script></html>"""
    )
    (PILOT / "pilot.html").write_text(content, encoding="utf-8")


NOTES = {
    **REASONS,
    "duplicate": "повтор",
    "entailment": "не подтверждена близость смысла",
    "contradiction": "противоречие",
    "post_synonym": "замена после перевода",
    "sentiment": "тональность DistilBERT",
    "manual_review": "искажение смысла при просмотре",
}
STAGE_NAMES = {
    "first": "Сразу",
    "retry": "Повтор на том же отзыве",
    "replacement": "Другой отзыв",
    "failed": "Отсев",
}


def _pilot_stage(r):
    if r["accepted"] != "1":
        return "failed"
    if int(r["replacement"]):
        return "replacement"
    return "first" if int(r["attempt"]) == 1 else "retry"


def _audit_pilot(history):
    rows = read(OUT / "accepted.csv")
    train = {r["record"]: r for r in read(TRAIN)}
    expected = {(r["record"], m) for r in load_plan() for m in METHODS}
    assert len(rows) == len(expected) == 500
    assert {(r["original_id"], r["method"]) for r in rows} == expected
    assert [r["normalized_sha256"] for r in rows] == [
        r["normalized_sha256"] for r in history if r["accepted"] == "1"
    ]
    assert len({r["normalized_sha256"] for r in rows}) == 500
    path = ROOT / "work/eda/splits.csv"
    if not path.exists():
        path = path.with_name("IMDb_49502.csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        known = {r["normalized_sha256"] for r in csv.DictReader(f)}
    assert len(known) == 49502
    for r in rows:
        src = train[r["record"]]
        for field in ("val_fold", "sentiment"):
            assert src[field] == r[field] == train[r["original_id"]][field]
        assert src["split"] == "train" and (r["record"] != r["original_id"]) == bool(
            int(r["replacement"])
        )
        i = int(r["start"])
        j = i + len(r["source"])
        assert src["review"][i:j] == r["source"]
        assert src["review"][:i] + r["output"] + src["review"][j:] == r["review"]
        assert (
            digest(r["review"]) == r["normalized_sha256"]
            and r["normalized_sha256"] not in known
        )
        assert not r["base_flags"] and not r["model_flags"]
        fields = [
            "entailment_min",
            "contradiction_max",
            "positive_before",
            "positive_after",
        ]
        if r["method"] == "bt_then_wordnet":
            fields += ["post_entailment", "post_contradiction"]
        scores = {k: float(r[k]) for k in fields}
        assert all(0 <= v <= 1 for v in scores.values()) and not reasons(scores)
    counts = Counter((r["method"], r["val_fold"], r["sentiment"]) for r in rows)
    assert len(counts) == 50 and set(counts.values()) == {10}
    stats = []
    for method in METHODS:
        attempts = [r for r in history if r["method"] == method]
        c = Counter(_pilot_stage(r) for r in attempts)
        good = [r for r in rows if r["method"] == method]
        assert len({r["record"] for r in good}) == 100
        stats.append(
            {
                "method": method,
                "attempts": len(attempts),
                "first": c["first"],
                "retry": c["retry"],
                "replacement": c["replacement"],
                "rejected": c["failed"],
                "accepted": len(good),
                "negative": sum(r["sentiment"] == "negative" for r in good),
                "positive": sum(r["sentiment"] == "positive" for r in good),
                "observed_errors": sum(
                    r["normalized_sha256"] in REVIEW_NOTES for r in good
                ),
            }
        )
    return stats


# Retrospective observations. Keep the original measured acceptance counts.
REVIEW_NOTES = {
    "a0de45ca35ee718ba80a7d1bb1635f0c2e40aa604b2abee649b0154c1d40881d": "Шаблонные персонажи стали украденными. Потеряна оценка диалогов.",
    "08ba2db549f767a36cee0cd7a014457642613dcaa5fda3cbea624864893c752b": "Идиома о нелепых диалогах ошибочно переведена как вопрос про ребёнка.",
}


def _render_checked(history, stats):
    def options(entries):
        return "".join(f'<option value="{k}">{v}</option>' for k, v in entries.items())

    page = """<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>IMDb · Повторные попытки</title>
<style>body{background:#edf3f5;color:#17384b;margin:0;font:16px/1.5 system-ui}main{max-width:1080px;margin:auto}header,section,article,nav{padding:18px 4%;margin-bottom:10px;background:white}header{background:#12384b;color:white;border-top:5px solid #e6a658}h1{font-size:clamp(23px,4vw,36px);line-height:1.2}section{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #d5e0e5;padding:8px}th:first-child,td:first-child{text-align:left;white-space:nowrap}nav{background:#d7e8e9;position:sticky;top:0;display:flex;gap:8px;align-items:center;flex-wrap:wrap}select,input{font:inherit;color:inherit;background:white;padding:6px;border:1px solid #afc7ce;border-radius:6px}input{width:120px}article div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:16px}article p{overflow-wrap:anywhere}b{color:#126657}article[data-issue="1"] b,article[data-stage=failed] b{color:#aa3840}small{color:#536b7d}output{margin-left:auto}</style>
<main><header>IMDb · Проверка синтетики<h1>Как получили 500 вариантов отзывов</h1>
<p>По 50 отзывов каждого класса на метод. В первой попытке у всех методов одинаковые исходные фрагменты. При замене отзыва сохраняются класс и фолд.</p></header>
<section><table><thead><tr><th>Метод</th><th>Попыток</th><th>Сразу</th><th>После повтора</th><th>Другой отзыв</th><th>Принято</th></tr></thead><tbody>"""
    for r in stats:
        page += (
            "<tr><td>"
            + METHOD_NAMES[r["method"]]
            + "</td>"
            + "".join(
                f"<td>{r[k]}</td>"
                for k in ("attempts", "first", "retry", "replacement", "accepted")
            )
            + "</tr>"
        )
    page += """</tbody></table><p>Модель NLI сравнивает смысл в обе стороны. P(+) показывает оценку положительной тональности отдельного предложения до и после изменения. Метка относится ко всему отзыву. В число отобранных входят ошибки, найденные при выборочном просмотре после замера. Их можно увидеть в фильтре «Ошибки при просмотре».</p></section>"""
    page += f"""<nav><select aria-label="Метод" id="method"><option value="">Все методы</option>{options(METHOD_NAMES)}</select>
<select aria-label="Результат" id="stage"><option value="">Все попытки</option><option value="passed" selected>Отобранные</option><option value="errors">Ошибки при просмотре</option>{options(STAGE_NAMES)}</select>
<input id="record" aria-label="Номер отзыва" placeholder="№ отзыва"><output id="count"></output></nav>"""
    blocks = []
    for r in history:
        state = _pilot_stage(r)
        notes = ", ".join(
            NOTES.get(k, k)
            for k in (r["base_flags"] + "|" + r["model_flags"]).split("|")
            if k
        )
        issue = (
            REVIEW_NOTES.get(r["normalized_sha256"], "") if state != "failed" else ""
        )
        if issue:
            notes = "Ошибка при просмотре. " + issue
        record = int(r["record"])
        initial = int(r["original_id"])
        route = f"{initial} → {record}" if record != initial else str(record)
        score = "Модели не запускались после первичного отсева"
        if r["entailment_min"]:
            e, c, a, b = (
                float(r[k])
                for k in [
                    "entailment_min",
                    "contradiction_max",
                    "positive_before",
                    "positive_after",
                ]
            )
            score = f"Подтверждение смысла ≥ {e:.3f} · Противоречие ≤ {c:.3f} · P(+) {a:.3f} → {b:.3f}"
        blocks.append(
            f"""<article data-issue="{int(bool(issue))}" data-method="{escape(r["method"])}" data-stage="{state}" data-record="{record}" data-initial="{initial}">
<strong>№ {route} · {METHOD_NAMES[r["method"]]} · {escape(r["sentiment"])} · попытка {int(r["attempt"])}</strong>
<br><b>{STAGE_NAMES[state]}</b> {escape(notes)}
<div><p><small>Исходный фрагмент</small><br>{escape(r["source"])}</p><p><small>Результат</small><br>{escape(r["output"])}</p></div><small>{score}</small></article>"""
        )
    page += (
        "".join(blocks)
        + """</main><script>
const field=id=>document.getElementById(id).value.trim();
function update(){
const m=field('method'),s=field('stage'),r=field('record');
let n=0;
for(const a of document.querySelectorAll('article')){
const d=a.dataset;
a.hidden=Boolean((m&&m!==d.method)||(s&&(s==='errors'?d.issue!=='1':s==='passed'?d.stage==='failed':d.stage!==s))||(r&&r!==d.record&&r!==d.initial));
if(!a.hidden)n++;
}
document.getElementById('count').textContent='Показано '+n;
}
document.addEventListener('input',update);update();</script></html>"""
    )
    (OUT / "checked.html").write_text(page, encoding="utf8")


def checked_report():
    """Сверить результаты повторных попыток, сохранить сводку и страницу просмотра."""
    history = read(OUT / "history.csv")
    stats = _audit_pilot(history)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    with (SUMMARY / "summary.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(stats)
    _render_checked(history, stats)


def check_generation():
    """Проверить фильтры и отбраковку повреждённых строк без запуска моделей."""
    import numpy as np

    assert digest("Movie! 3") == digest("movie 3")
    assert digest("not bad") != digest("bad")
    assert normalize("I didnt enjoy it") == "I didn't enjoy it"

    class Neutral:
        def polarity_scores(self, text):
            return {"compound": 0.0}

    assert (
        "negation"
        in diagnostics("I didn't enjoy this one.", "I enjoyed this one.", Neutral())[0]
    )
    assert (
        "numbers"
        in diagnostics("I watched it 20 times.", "I watched it 2 times.", Neutral())[0]
    )
    rules = {"film": [("movie", "movie.n.01")]}
    assert not list(edits("filmmaker", rules))
    assert next(edits("Film review", rules))[0] == "Movie review"
    review = "The actor was great! I quite liked the film. The ending was satisfying."
    _, start, source, options = passages(review, rules)[0]
    assert source == "I quite liked the film."
    assert review[:start] + options[0][0] + review[
        start + len(source) :
    ] == review.replace("film", "movie")

    limits = {
        "entailment_min": 0.55,
        "contradiction_max": 0.22,
        "positive_before": 0.9,
        "positive_after": 0.7,
    }

    def flags(**changes):
        return reasons({**limits, **changes})

    assert not flags() and not flags(positive_before=0.11, positive_after=0.09)
    assert "entailment" in flags(entailment_min=0.54)
    assert "contradiction" in flags(contradiction_max=0.23)
    assert "sentiment" in flags(positive_before=0.49, positive_after=0.51)
    assert "sentiment" in flags(positive_after=0.69)
    assert "post_synonym" in flags(post_entailment=0.71, post_contradiction=0.1)
    assert not flags(post_entailment=0.72, post_contradiction=0.1)

    records = {row["record"]: row for row in read(TRAIN)}
    pools = assignment(records)
    assert pools == assignment(dict(reversed(list(records.items()))))
    for group in GROUPS:
        ids = [k for method in METHODS for k in pools[method, group][:160]]
        assert len(set(ids)) == 800 and all(stratum(records[k]) == group for k in ids)

    # Проверяем отбраковку испорченных строк на искусственных примерах в памяти.
    demo = []
    for method in METHODS:
        for label, fold in GROUPS:
            for k in pools[method, (label, fold)][:PER_GROUP]:
                text = f"{method} {k}"
                demo.append(
                    dict(
                        limits,
                        record=k,
                        method=method,
                        sentiment=label,
                        val_fold=fold,
                        source=records[k]["review"],
                        start=0,
                        review=text,
                        output=text,
                        normalized_sha256=digest(text),
                        accepted=1,
                        edit="demo",
                        base_flags="",
                        model_flags="",
                        post_entailment=0.94,
                        post_contradiction=0.02,
                    )
                )
    validate(demo, records, set())
    with np.testing.assert_raises(AssertionError):
        validate(demo, records, {demo[0]["normalized_sha256"]})
    for invalid in [demo[1], dict(demo[0], val_fold="-1")]:
        with np.testing.assert_raises(AssertionError):
            validate([invalid, *demo[1:]], records, set())


def pilot_summary():
    """Показать, как получены 100 принятых вариантов каждого метода."""
    import pandas as pd

    path = SUMMARY / "summary.csv"
    if path.is_file():
        frame = pd.read_csv(path)
    else:
        with (
            ZipFile(ROOT / "results/reproducibility.zip") as archive,
            archive.open("text/augmentation_checked/summary.csv") as stream,
        ):
            frame = pd.read_csv(stream)

    frame = frame.set_index("method", verify_integrity=True)
    if set(frame.index) != set(METHODS):
        raise ValueError("Ожидались пять методов аугментации.")
    if not (
        frame[["negative", "positive"]].eq(50).all().all()
        and frame.accepted.eq(100).all()
        and frame[["first", "retry", "replacement"]]
        .sum(axis=1)
        .eq(frame.accepted)
        .all()
        and (frame.accepted + frame.rejected).eq(frame.attempts).all()
    ):
        raise ValueError("Проверьте баланс классов и число попыток в сводке пилота.")
    columns = {
        "first": "С первой попытки",
        "retry": "После повтора",
        "replacement": "После замены отзыва",
        "accepted": "Всего",
    }
    return (
        frame.loc[list(METHODS), list(columns)]
        .rename(index=METHOD_NAMES, columns=columns)
        .rename_axis("Метод")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)
    commands.add_parser("setup").add_argument("--offline", action="store_true")
    commands.add_parser("pilot").add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["plan", "fr", "de", "es", "qwen", "evaluate", "all"],
    )
    commands.add_parser("checks")
    commands.add_parser("retry")
    commands.add_parser("reports", help="Собрать отчёты пилота из локальных журналов")
    commands.add_parser("verify", help="Проверить фильтры на контрольных примерах")
    commands.add_parser("generate")
    commands.add_parser("quality").add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.step == "setup":
        prepare_pilot(args.offline)
    elif args.step == "pilot":
        run_pilot(args.stage)
        if args.stage in ("evaluate", "all"):
            pilot_report()
    elif args.step == "checks":
        prepare_checks(offline=False)
    elif args.step == "retry":
        retry_pilot()
        checked_report()
    elif args.step == "reports":
        pilot_report()
        checked_report()
    elif args.step == "verify":
        check_generation()
        print("Проверки генерации пройдены.")
    elif args.step == "generate":
        generate()
    elif args.step == "quality":
        run_quality(args.wait)

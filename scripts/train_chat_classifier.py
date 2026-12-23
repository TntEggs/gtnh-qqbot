"""Train and evaluate the GTNH-vs-daily chat classifier."""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.chat_classifier import (  # noqa: E402
    DAILY_CHAT,
    GTNH_OPEN_AT,
    GTNH_SERVER_ISSUE,
    LABELS,
    build_model_text,
    curate_record,
    normalize_text,
    rule_override,
)

DATASET_DIR = ROOT / "datasets" / "gtnh_qq_REDACTED_QQ_GROUP_binary"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "gtnh_chat_classifier.joblib"
REPORT_PATH = MODEL_DIR / "gtnh_chat_classifier.metrics.json"


def load_split(
    split: str,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    records: list[dict[str, Any]] = []
    audit: Counter[str] = Counter()

    path = DATASET_DIR / f"{split}.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            curated, reason = curate_record(record)
            audit[reason] += 1
            if curated is None:
                continue
            records.append(curated)

    labels = {str(record["label"]) for record in records}
    if labels != set(LABELS):
        raise RuntimeError(f"{split} split does not contain both labels")
    return records, audit


def prepare_inputs(
    records: list[dict[str, Any]], *, include_context: bool
) -> tuple[list[str], list[str], list[float]]:
    texts: list[str] = []
    labels: list[str] = []
    weights: list[float] = []
    confidence_weights = {"high": 1.6, "medium": 1.0, "low": 0.25}
    for record in records:
        current_text = str(record.get("text", ""))
        if include_context:
            text = build_model_text(current_text, record.get("context_before", []))
        else:
            text = build_model_text(current_text)
        texts.append(text)
        labels.append(str(record["label"]))
        weights.append(confidence_weights.get(str(record.get("confidence")), 1.0))
    return texts, labels, weights


def positive_probabilities(pipeline: Pipeline, texts: list[str]) -> np.ndarray:
    class_index = {label: i for i, label in enumerate(pipeline.classes_)}
    return pipeline.predict_proba(texts)[:, class_index[GTNH_SERVER_ISSUE]]


def metrics_at_threshold(
    labels: list[str],
    probabilities: np.ndarray,
    threshold: float,
    current_texts: list[str] | None = None,
) -> dict[str, Any]:
    predictions: list[str] = []
    for index, probability in enumerate(probabilities):
        override = (
            rule_override(current_texts[index]) if current_texts is not None else None
        )
        if override:
            predictions.append(override[0])
        else:
            predictions.append(
                GTNH_SERVER_ISSUE
                if probability >= threshold
                else DAILY_CHAT
            )
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(LABELS),
        zero_division=0,
    )
    return {
        "threshold": round(threshold, 4),
        "accuracy": round(float(accuracy_score(labels, predictions)), 6),
        "macro_f1": round(float(f1_score(labels, predictions, average="macro")), 6),
        "server_issue_precision": round(float(precision[1]), 6),
        "server_issue_recall": round(float(recall[1]), 6),
        "server_issue_f1": round(float(f1[1]), 6),
        "daily_chat_precision": round(float(precision[0]), 6),
        "daily_chat_recall": round(float(recall[0]), 6),
        "daily_chat_f1": round(float(f1[0]), 6),
        "support": {
            DAILY_CHAT: int(support[0]),
            GTNH_SERVER_ISSUE: int(support[1]),
        },
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=list(LABELS)
        ).tolist(),
        "classification_report": classification_report(
            labels,
            predictions,
            labels=list(LABELS),
            zero_division=0,
            output_dict=True,
        ),
    }


def tune_threshold(
    labels: list[str],
    probabilities: np.ndarray,
    current_texts: list[str] | None = None,
) -> tuple[float, dict[str, Any]]:
    best_threshold = 0.5
    best_metrics: dict[str, Any] | None = None
    best_key = (-1.0, -1.0, -1.0)
    for threshold in np.round(np.arange(0.20, 0.801, 0.01), 2):
        metrics = metrics_at_threshold(
            labels,
            probabilities,
            float(threshold),
            current_texts,
        )
        key = (
            metrics["macro_f1"],
            metrics["server_issue_f1"],
            metrics["server_issue_recall"],
        )
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics
    assert best_metrics is not None
    return best_threshold, best_metrics


def make_pipeline(
    *,
    max_features: int,
    min_df: int,
    c_value: float,
    ngram_range: tuple[int, int],
) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    train_records, train_audit = load_split("train")
    validation_records, validation_audit = load_split("validation")
    test_records, test_audit = load_split("test")

    candidates = [
        {
            "name": "text_char_1_4_c1",
            "include_context": False,
            "ngram_range": (1, 4),
            "max_features": 120_000,
            "min_df": 2,
            "c_value": 1.0,
        },
        {
            "name": "text_char_2_4_c1",
            "include_context": False,
            "ngram_range": (2, 4),
            "max_features": 120_000,
            "min_df": 2,
            "c_value": 1.0,
        },
        {
            "name": "context_char_2_4_c1",
            "include_context": True,
            "ngram_range": (2, 4),
            "max_features": 120_000,
            "min_df": 2,
            "c_value": 1.0,
        },
        {
            "name": "context_char_2_4_c2",
            "include_context": True,
            "ngram_range": (2, 4),
            "max_features": 160_000,
            "min_df": 2,
            "c_value": 2.0,
        },
    ]

    candidate_results: list[dict[str, Any]] = []
    best: tuple[
        dict[str, Any], Pipeline, float, dict[str, Any]
    ] | None = None

    for config in candidates:
        print(f"Training candidate: {config['name']}", flush=True)
        train_texts, train_labels, train_weights = prepare_inputs(
            train_records, include_context=config["include_context"]
        )
        validation_texts, validation_labels, _ = prepare_inputs(
            validation_records, include_context=config["include_context"]
        )
        pipeline = make_pipeline(
            max_features=config["max_features"],
            min_df=config["min_df"],
            c_value=config["c_value"],
            ngram_range=config["ngram_range"],
        )
        pipeline.fit(
            train_texts,
            train_labels,
            classifier__sample_weight=train_weights,
        )
        probabilities = positive_probabilities(pipeline, validation_texts)
        threshold, validation_metrics = tune_threshold(
            validation_labels,
            probabilities,
            [str(record.get("text", "")) for record in validation_records],
        )
        result = {
            **config,
            "validation": validation_metrics,
        }
        candidate_results.append(result)
        key = (
            validation_metrics["macro_f1"],
            validation_metrics["server_issue_f1"],
            validation_metrics["server_issue_recall"],
        )
        if best is None or key > (
            best[3]["macro_f1"],
            best[3]["server_issue_f1"],
            best[3]["server_issue_recall"],
        ):
            best = (config, pipeline, threshold, validation_metrics)

    assert best is not None
    best_config, _, best_threshold, best_validation_metrics = best
    print(f"Selected candidate: {best_config['name']}", flush=True)

    # Refit the selected configuration on train+validation after hyperparameter
    # and threshold selection. The test split remains untouched until this point.
    train_texts, train_labels, train_weights = prepare_inputs(
        train_records, include_context=best_config["include_context"]
    )
    validation_texts, validation_labels, validation_weights = prepare_inputs(
        validation_records, include_context=best_config["include_context"]
    )
    test_texts, test_labels, _ = prepare_inputs(
        test_records, include_context=best_config["include_context"]
    )
    test_current_texts = [str(record.get("text", "")) for record in test_records]
    final_pipeline = make_pipeline(
        max_features=best_config["max_features"],
        min_df=best_config["min_df"],
        c_value=best_config["c_value"],
        ngram_range=best_config["ngram_range"],
    )
    final_pipeline.fit(
        train_texts + validation_texts,
        train_labels + validation_labels,
        classifier__sample_weight=train_weights + validation_weights,
    )
    test_probabilities = positive_probabilities(final_pipeline, test_texts)
    test_metrics = metrics_at_threshold(
        test_labels,
        test_probabilities,
        best_threshold,
        test_current_texts,
    )
    test_metrics["roc_auc"] = round(
        float(
            roc_auc_score(
                [label == GTNH_SERVER_ISSUE for label in test_labels],
                test_probabilities,
            )
        ),
        6,
    )
    test_metrics["average_precision"] = round(
        float(
            average_precision_score(
                [label == GTNH_SERVER_ISSUE for label in test_labels],
                test_probabilities,
            )
        ),
        6,
    )
    model_only_test_metrics = metrics_at_threshold(
        test_labels,
        test_probabilities,
        best_threshold,
    )
    model_only_test_metrics["roc_auc"] = test_metrics["roc_auc"]
    model_only_test_metrics["average_precision"] = test_metrics["average_precision"]

    normalized_train_texts = {
        normalize_text(str(record.get("text", ""))) for record in train_records
    }
    normalized_test_texts = [
        normalize_text(str(record.get("text", ""))) for record in test_records
    ]
    subset_indices = {
        "high_confidence": [
            index
            for index, record in enumerate(test_records)
            if record.get("confidence") == "high"
        ],
        "low_confidence": [
            index
            for index, record in enumerate(test_records)
            if record.get("confidence") == "low"
        ],
        "ctnh_explicit": [
            index
            for index, text in enumerate(normalized_test_texts)
            if "ctnh" in text.lower()
        ],
        "novel_text": [
            index
            for index, text in enumerate(normalized_test_texts)
            if text and text not in normalized_train_texts
        ],
    }
    diagnostic_metrics: dict[str, Any] = {}
    for name, indices in subset_indices.items():
        subset_labels = [test_labels[index] for index in indices]
        if not indices or len(set(subset_labels)) < 2:
            diagnostic_metrics[name] = {
                "size": len(indices),
                "label_counts": dict(Counter(subset_labels)),
            }
            continue
        diagnostic_metrics[name] = {
            "size": len(indices),
            **metrics_at_threshold(
                subset_labels,
                test_probabilities[indices],
                best_threshold,
                [test_current_texts[index] for index in indices],
            ),
        }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": final_pipeline,
        "threshold": best_threshold,
        "labels": list(LABELS),
        "config": best_config,
        "gtnh_open_at": GTNH_OPEN_AT,
        "curation_rules": (
            "Exclude messages before GTNH open; relabel CTNH-only current "
            "messages from gtnh_server_issue to daily_chat."
        ),
    }
    joblib.dump(payload, MODEL_PATH, compress=3)

    report = {
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": str(DATASET_DIR.relative_to(ROOT)),
        "input_schema": (
            "Current message plus up to two preceding context messages."
            if best_config["include_context"]
            else "Current message only; context_after is never used."
        ),
        "gtnh_open_at": GTNH_OPEN_AT,
        "curation": {
            "train": dict(train_audit),
            "validation": dict(validation_audit),
            "test": dict(test_audit),
        },
        "split_sizes_after_curation": {
            "train": len(train_texts),
            "validation": len(validation_texts),
            "test": len(test_texts),
        },
        "label_counts_after_curation": {
            "train": dict(Counter(train_labels)),
            "validation": dict(Counter(validation_labels)),
            "test": dict(Counter(test_labels)),
        },
        "selected_config": best_config,
        "selected_threshold": best_threshold,
        "validation_metrics": best_validation_metrics,
        "test_metrics": test_metrics,
        "model_only_test_metrics": model_only_test_metrics,
        "test_overlap_with_train": {
            "normalized_text_exact_overlap": sum(
                text in normalized_train_texts for text in normalized_test_texts
            ),
            "empty_text": sum(not text for text in normalized_test_texts),
            "test_size": len(normalized_test_texts),
        },
        "diagnostic_subsets": diagnostic_metrics,
        "candidates": candidate_results,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "model": str(MODEL_PATH),
                "report": str(REPORT_PATH),
                "threshold": best_threshold,
                "test": {
                    key: test_metrics[key]
                    for key in [
                        "accuracy",
                        "macro_f1",
                        "server_issue_precision",
                        "server_issue_recall",
                        "server_issue_f1",
                        "roc_auc",
                        "average_precision",
                    ]
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Train a sentiment checkpoint offline or score timestamped headlines for the app."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABELS = ["negative", "neutral", "positive"]
SPLITS = ["train", "validation", "test"]


def labeled_data(path):
    data = pd.read_csv(path)
    required = {"headline", "label", "language", "split", "story_id"}
    if not required.issubset(data) or data[list(required)].isna().any().any():
        raise ValueError("Supply headline, label, language, split and story_id on every row.")
    for column in required:
        data[column] = data[column].astype(str).str.strip()
    data["label"] = data["label"].str.lower()
    data["split"] = data["split"].str.lower()
    if data[list(required)].eq("").any().any() or not data["label"].isin(LABELS).all():
        raise ValueError("Use non-empty records and negative, neutral or positive labels.")
    if set(data["split"]) != set(SPLITS):
        raise ValueError("Provide each of train, validation and test.")
    if set(data.loc[data["split"].eq("train"), "label"]) != set(LABELS):
        raise ValueError("The training split needs all three sentiment classes.")
    normalized = data["headline"].str.casefold().str.replace(r"\s+", " ", regex=True)
    for key in (data["story_id"], normalized):
        if data.groupby(key)["split"].nunique().gt(1).any():
            raise ValueError("Keep repeated headlines and every story_id within a single split.")
    return data


def train(args):
    data = labeled_data(args.input)
    import torch
    from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(284)
    config = AutoConfig.from_pretrained(args.model)
    previous = [str(label).lower() for _, label in sorted(config.id2label.items())]
    labels = previous if sorted(previous) == LABELS else LABELS
    to_id = {label: i for i, label in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), label2id=to_id,
        id2label=dict(enumerate(labels)), ignore_mismatched_sizes=True,
    )
    if sorted(previous) != LABELS:
        # Reinitialize a task head whose previous label semantics are unknown.
        model.classifier.apply(model._init_weights)

    partitions = {split: data.loc[data["split"].eq(split)] for split in SPLITS}

    def metrics(output):
        logits, truth = output
        predicted = logits.argmax(axis=-1)
        return {"accuracy": accuracy_score(truth, predicted),
                "macro_f1": f1_score(truth, predicted, labels=range(len(labels)),
                                     average="macro", zero_division=0)}

    encoded = {}
    for split, rows in partitions.items():
        batch = tokenizer(rows["headline"].tolist(), truncation=True, max_length=128)
        encoded[split] = [
            {**{key: values[i] for key, values in batch.items()}, "labels": to_id[label]}
            for i, label in enumerate(rows["label"])
        ]
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(Path(args.output) / "checkpoints"), num_train_epochs=args.epochs,
            learning_rate=2e-5, per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch, eval_strategy="epoch", save_strategy="epoch",
            metric_for_best_model="macro_f1", load_best_model_at_end=True, save_total_limit=2,
            report_to="none", seed=284, dataloader_pin_memory=torch.cuda.is_available(),
        ),
        train_dataset=encoded["train"], eval_dataset=encoded["validation"],
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics,
    )
    trainer.train()
    out = Path(args.output)
    trainer.save_model(str(out / "model"))
    result = trainer.predict(encoded["test"])
    evaluation = partitions["test"].copy()
    evaluation["predicted_label"] = [labels[i] for i in result.predictions.argmax(axis=-1)]
    evaluation.to_csv(out / "heldout_predictions.csv", index=False)

    def breakdown(rows):
        truth, predicted = rows["label"], rows["predicted_label"]
        return {
            "samples": len(rows),
            "accuracy": accuracy_score(truth, predicted),
            "macro_f1": f1_score(truth, predicted, labels=labels, average="macro", zero_division=0),
            "metrics": classification_report(truth, predicted, labels=labels,
                                              output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
        }

    report = {
        "label_order": labels, "test": breakdown(evaluation),
        "by_language": {name: breakdown(group) for name, group in evaluation.groupby("language")},
    }
    (out / "sentiment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def timestamp(value):
    parsed = pd.Timestamp(value)
    if pd.isna(parsed) or parsed.tzinfo is None:
        raise ValueError("Use ISO 8601 timestamps with a UTC offset.")
    return parsed.tz_convert("UTC")


def score(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    data = pd.read_csv(args.input)
    if not {"published_at", "headline"}.issubset(data) or data["headline"].isna().any():
        raise ValueError("Supply published_at and headline for every row.")
    if "sentiment" in data:
        raise ValueError("Use a raw CSV without existing sentiment scores.")
    published = data["published_at"].map(timestamp)
    eligible = published.ge(timestamp(args.eligible_from))
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    labels = {label.lower(): index for index, label in model.config.id2label.items()}
    if set(labels) != set(LABELS):
        raise ValueError("The checkpoint must expose negative, neutral and positive labels.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    data["sentiment"] = np.nan
    headlines = data.loc[eligible, "headline"].astype(str)
    with torch.inference_mode():
        for start in range(0, len(headlines), args.batch):
            batch = headlines.iloc[start:start + args.batch]
            inputs = tokenizer(batch.tolist(), truncation=True, max_length=128, padding=True,
                               return_tensors="pt").to(device)
            probability = model(**inputs).logits.softmax(dim=1)
            values = probability[:, labels["positive"]] - probability[:, labels["negative"]]
            data.loc[batch.index, "sentiment"] = values.cpu().numpy()
    data.to_csv(args.output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    training = sub.add_parser("train")
    training.add_argument("--input", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    training.add_argument("--epochs", type=int, default=3)
    training.add_argument("--batch", type=int, default=8)
    training.set_defaults(action=train)
    scoring = sub.add_parser("score")
    scoring.add_argument("--input", required=True)
    scoring.add_argument("--output", required=True)
    scoring.add_argument("--model", required=True)
    scoring.add_argument("--eligible-from", required=True)
    scoring.add_argument("--batch", type=int, default=32)
    scoring.set_defaults(action=score)
    args = parser.parse_args()
    if args.batch < 1 or getattr(args, "epochs", 1) < 1:
        parser.error("batch and epochs must be positive")
    args.action(args)


if __name__ == "__main__":
    main()

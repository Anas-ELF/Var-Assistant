"""Fine-tune DistilBERT on data/train_set_v2.csv (same settings as in the report)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from var_assistant.classifier import MAX_TOKENS
from var_assistant.config import LABELS

BASE_MODEL = "distilbert-base-uncased"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train_set_v2.csv"))
    parser.add_argument("--out", type=Path, default=Path("models/classifier_v2"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    label_to_id = {label: i for i, label in enumerate(LABELS)}
    data = pd.read_csv(args.train)
    unknown = set(data.category) - set(LABELS)
    if unknown:
        raise SystemExit(f"Unknown categories in {args.train}: {unknown}")
    data["label"] = data.category.map(label_to_id)
    train, val = train_test_split(data, test_size=0.2, stratify=data.label, random_state=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def encode(frame: pd.DataFrame) -> Dataset:
        ds = Dataset.from_pandas(frame[["incident", "label"]].reset_index(drop=True))
        return ds.map(
            lambda b: tokenizer(b["incident"], truncation=True, padding="max_length", max_length=MAX_TOKENS),
            batched=True,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=label_to_id
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=16,
            learning_rate=5e-5,
            eval_strategy="epoch",
            save_strategy="no",
            logging_strategy="epoch",
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=encode(train),
        eval_dataset=encode(val),
        compute_metrics=lambda p: {"accuracy": float((np.argmax(p.predictions, -1) == p.label_ids).mean())},
    )
    trainer.train()
    print("Validation:", trainer.evaluate())
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

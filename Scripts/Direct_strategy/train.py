"""Fine-tune an Arabic model for spatial entity extraction."""
import argparse
import os

import torch
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)

import config
from data_loader import NERDataset, build_label_list, read_conll
from metrics import align_predictions, build_compute_metrics
from predict import export_entities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder with the train and test files")
    parser.add_argument("--model_name", default=config.MODEL_NAME)
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()

    set_seed(config.SEED)
    train_data = read_conll(os.path.join(args.data_dir, config.TRAIN_FILE))
    test_data = read_conll(os.path.join(args.data_dir, config.TEST_FILE))

    label_list = build_label_list(train_data, test_data)
    label_map = {label: i for i, label in enumerate(label_list)}
    inv_label_map = dict(enumerate(label_list))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_dataset = NERDataset(train_data, label_map, tokenizer, config.MAX_LENGTH)
    test_dataset = NERDataset(test_data, label_map, tokenizer, config.MAX_LENGTH)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name, num_labels=len(label_list),
        id2label=inv_label_map, label2id=label_map)

    steps_per_epoch = len(train_data) // (config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS)
    warmup_steps = int(steps_per_epoch * config.NUM_EPOCHS * config.WARMUP_RATIO)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        num_train_epochs=config.NUM_EPOCHS,
        weight_decay=config.WEIGHT_DECAY,
        adam_epsilon=config.ADAM_EPSILON,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=config.LOGGING_STEPS,
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        seed=config.SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        compute_metrics=build_compute_metrics(inv_label_map),
    )
    trainer.train()

    result = trainer.predict(test_dataset)
    print(result.metrics)

    preds, _ = align_predictions(result.predictions, result.label_ids, inv_label_map)
    os.makedirs(args.output_dir, exist_ok=True)
    export_entities(test_data, preds, tokenizer,
                    os.path.join(args.output_dir, "predicted_entities.xlsx"))

    trainer.save_model(os.path.join(args.output_dir, "model"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "model"))


if __name__ == "__main__":
    main()

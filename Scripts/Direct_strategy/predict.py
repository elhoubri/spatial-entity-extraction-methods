"""Rebuild the predicted entities and export them to Excel."""
import pandas as pd


def extract_entities(words, labels):
    """Group B-/I- labelled words into (entity, type) pairs."""
    entities, current, current_type = [], [], None
    for word, label in zip(words, labels):
        if label.startswith("I-") and current_type == label[2:]:
            current.append(word)
            continue
        if current:
            entities.append((" ".join(current), current_type))
            current, current_type = [], None
        if label.startswith("B-"):
            current, current_type = [word], label[2:]
    if current:
        entities.append((" ".join(current), current_type))
    return entities


def export_entities(data, predicted_labels, tokenizer, output_file):
    rows = []
    for index, ((words, _), labels) in enumerate(zip(data, predicted_labels)):
        # One predicted label per word that produced at least one sub-token
        words = [w for w in words if tokenizer.tokenize(w)]
        for entity, label in extract_entities(words, labels):
            rows.append({"Sentence_Index": index, "Entity": entity, "Label": label})
    pd.DataFrame(rows).to_excel(output_file, index=False)

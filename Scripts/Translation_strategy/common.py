"""Shared functions for spaCy and GLiNER extraction."""
import os
from difflib import SequenceMatcher

import pandas as pd

# Translation service -> (subfolder, file prefix)
SERVICES = {
    "deepl": ("DeepL", "DeepL"),
    "azure": ("Microsoft Azure", "Microsoft_Azure"),
    "reverso": ("Reverso", "Reverso"),
}
HEADERS = ["ID", "Entités extraites", "Entités de référence", "Vrai", "Texte"]


def is_similar(str1, str2, threshold=0.8):
    return SequenceMatcher(None, str1.lower(), str2.lower()).ratio() >= threshold


def pre_annotate(extracted, references):
    """Helper column for the manual evaluation: 'Oui', 'Non' or empty."""
    for entity in extracted:
        if entity in references:
            return "Oui"
        if any(is_similar(entity, ref) for ref in references):
            return "Non"
    return ""


def process_service(data_dir, service, extract, suffix):
    """Apply `extract(text)` to one translated file and save the results."""
    folder, prefix = SERVICES[service]
    df = pd.read_excel(os.path.join(data_dir, folder, f"{prefix}_spacy.xlsx"))

    results = []
    for _, row in df.iterrows():
        text = "" if pd.isna(row["Text"]) else str(row["Text"])
        refs = row["Reference Entities"]
        refs = [] if pd.isna(refs) else [r.strip() for r in str(refs).split(",")]
        extracted = extract(text)
        results.append([row["ID"], ", ".join(extracted), ", ".join(refs),
                        pre_annotate(extracted, refs), text])

    output = os.path.join(data_dir, folder, f"{prefix}_{suffix}.xlsx")
    pd.DataFrame(results, columns=HEADERS).to_excel(output, index=False)
    print(f"Saved: {output}")

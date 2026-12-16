"""Extract GPE/LOC entities from translated texts with spaCy (sm, md, lg)."""
import argparse

import spacy

from common import SERVICES, process_service


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder with the translated files")
    args = parser.parse_args()

    for size in ("sm", "md", "lg"):
        nlp = spacy.load(f"en_core_web_{size}")

        def extract(text):
            return [e.text for e in nlp(text).ents if e.label_ in ("GPE", "LOC")]

        for service in SERVICES:
            process_service(args.data_dir, service, extract, f"spacy_results_{size}")


if __name__ == "__main__":
    main()

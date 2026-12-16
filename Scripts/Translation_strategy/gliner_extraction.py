"""Extract locations from translated texts with GLiNER."""
import argparse

from gliner import GLiNER

from common import SERVICES, process_service

MODEL_NAME = "urchade/gliner_medium-v2.1"
LABELS = ["Location"]
THRESHOLD = 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder with the translated files")
    args = parser.parse_args()

    model = GLiNER.from_pretrained(MODEL_NAME)

    def extract(text):
        entities = model.predict_entities(text, LABELS, threshold=THRESHOLD)
        return [e["text"] for e in entities if e["label"] == "Location"]

    for service in SERVICES:
        process_service(args.data_dir, service, extract, "GLiNER_results")


if __name__ == "__main__":
    main()

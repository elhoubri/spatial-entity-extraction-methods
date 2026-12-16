"""Reading and tokenization of CoNLL-style NER files."""
import torch

IGNORE_INDEX = torch.nn.CrossEntropyLoss().ignore_index


def read_conll(path):
    """Return a list of (words, labels) pairs, one per sentence."""
    data, sentence, labels = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line == "\n":
                if sentence:
                    data.append((sentence, labels))
                    sentence, labels = [], []
                continue
            splits = line.split()
            if len(splits) < 2:
                continue
            sentence.append(splits[0])
            labels.append(splits[1])
    if sentence:
        data.append((sentence, labels))
    return data


def build_label_list(train_data, test_data):
    """Test labels first (original order), then labels found only in train."""
    labels = [l for data in (test_data, train_data) for _, tags in data for l in tags]
    return list(dict.fromkeys(labels))


class NERDataset(torch.utils.data.Dataset):
    def __init__(self, data, label_map, tokenizer, max_length):
        self.data = data
        self.label_map = label_map
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        words, tags = self.data[item]
        tokens, label_ids = [], []
        for word, label in zip(words, tags):
            word_tokens = self.tokenizer.tokenize(word)
            if word_tokens:
                tokens.extend(word_tokens)
                # Real label on the first sub-token only
                label_ids.extend([self.label_map[label]] + [IGNORE_INDEX] * (len(word_tokens) - 1))

        limit = self.max_length - self.tokenizer.num_special_tokens_to_add()
        tokens, label_ids = tokens[:limit], label_ids[:limit]

        tokens = [self.tokenizer.cls_token] + tokens + [self.tokenizer.sep_token]
        label_ids = [IGNORE_INDEX] + label_ids + [IGNORE_INDEX]

        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        attention_mask = [1] * len(input_ids)
        padding = self.max_length - len(input_ids)

        input_ids += [self.tokenizer.pad_token_id] * padding
        attention_mask += [0] * padding
        label_ids += [IGNORE_INDEX] * padding

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "token_type_ids": torch.zeros(self.max_length, dtype=torch.long),
            "labels": torch.tensor(label_ids, dtype=torch.long),
        }

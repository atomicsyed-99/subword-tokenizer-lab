"""Small deterministic byte-level BPE, written for educational experiments."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path


def merge(sequence, pair, replacement):
    """Replace non-overlapping matches left-to-right."""
    result = []
    i = 0
    while i < len(sequence):
        if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == pair:
            result.append(replacement)
            i += 2
        else:
            result.append(sequence[i])
            i += 1
    return result


@dataclass(frozen=True)
class Tokenizer:
    merges: tuple[tuple[int, int], ...]

    def __post_init__(self):
        seen = set()
        for i, pair in enumerate(self.merges, 256):
            if (len(pair) != 2 or any(type(t) is not int or not 0 <= t < i
                                      for t in pair) or pair in seen):
                raise ValueError("invalid merge table")
            seen.add(pair)

    @classmethod
    def train(cls, texts, max_merges=80, min_count=2):
        if type(max_merges) is not int or max_merges < 0 or min_count < 2:
            raise ValueError("invalid training configuration")
        documents = [list(text.encode("utf-8")) for text in texts]
        table = []
        for _ in range(max_merges):
            counts = Counter(pair for doc in documents for pair in zip(doc, doc[1:]))
            if not counts:
                break
            pair = min(counts, key=lambda p: (-counts[p], p))
            if counts[pair] < min_count:
                break
            documents = [merge(d, pair, 256 + len(table)) for d in documents]
            table.append(pair)
        return cls(tuple(table))

    @property
    def vocabulary(self):
        vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            vocab.append(vocab[a] + vocab[b])
        return vocab

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for i, pair in enumerate(self.merges, 256):
            ids = merge(ids, pair, i)
        return ids

    def decode(self, ids):
        vocab = self.vocabulary
        chunks = []
        for t in ids:
            if type(t) is not int or not 0 <= t < len(vocab):
                raise ValueError("unknown token ID")
            chunks.append(vocab[t])
        return b"".join(chunks).decode("utf-8", errors="strict")

    def save(self, path):
        Path(path).write_text(json.dumps({"format": "byte-bpe-v1", "merges": self.merges},
                                         indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != "byte-bpe-v1" or not isinstance(data.get("merges"), list):
            raise ValueError("unsupported tokenizer format")
        if any(not isinstance(p, list) for p in data["merges"]):
            raise ValueError("invalid merge table")
        return cls(tuple(tuple(p) for p in data["merges"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("input", help="UTF-8 text file, one training document per line")
    train.add_argument("output")
    train.add_argument("--merges", type=int, default=80)
    encode = sub.add_parser("encode")
    encode.add_argument("model")
    encode.add_argument("text")
    decode = sub.add_parser("decode")
    decode.add_argument("model")
    decode.add_argument("ids", help="JSON list of token IDs")
    args = parser.parse_args()
    if args.command == "train":
        tok = Tokenizer.train(Path(args.input).read_text(encoding="utf-8").splitlines(), args.merges)
        tok.save(args.output)
        print(f"Vocabulary: {256 + len(tok.merges)} tokens")
    elif args.command == "encode":
        print(json.dumps(Tokenizer.load(args.model).encode(args.text)))
    else:
        print(Tokenizer.load(args.model).decode(json.loads(args.ids)))


if __name__ == "__main__":
    main()

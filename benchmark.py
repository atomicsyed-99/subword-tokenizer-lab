"""Reproducible catalog-text comparison; all inputs are fictional."""
import json
from pathlib import Path
from tokenizer import Tokenizer

PRODUCTS = ("cotton shirt", "linen shirt", "running shoe", "leather wallet",
            "canvas tote", "steel bottle", "cotton bedsheet", "travel backpack")
COLORS = ("red", "navy", "black", "ivory", "green", "blue")


def dataset():
    train = [f"{color} {product} | SKU TR-{i:04d}-{j:02d}"
             for i, product in enumerate(PRODUCTS) for j, color in enumerate(COLORS)]
    familiar = [f"{color} {product} | SKU TE-{j:04d}-{i:02d}"
                for i, product in enumerate(PRODUCTS) for j, color in enumerate(COLORS[:3])]
    stress = [
        "துணிப்பை | SKU X-0007", "हरा सूती कुर्ता | SKU X-0012",
        "كوب فولاذي | SKU X-0240", "蓝色背包 | SKU X-0061",
        "café mug | SKU X-0092", "cafe\u0301 mug | SKU X-0093",
        "🎒🎒 water-resistant | SKU X-0019", "靴下 黒 | SKU X-0034",
        "réutilisable — bouteille | SKU X-0088", "size 00 / 000123\t[UNK]",
        "새 운동화 | SKU X-0104", "حقيبة حمراء | SKU X-0052",
    ]
    return train, familiar, stress


def evaluate(tok, docs):
    byte_count = sum(len(d.encode("utf-8")) for d in docs)
    encoded = [tok.encode(d) for d in docs]
    n = sum(map(len, encoded))
    return dict(documents=len(docs), unicode_codepoints=sum(map(len, docs)),
                byte_tokens=byte_count, bpe_tokens=n,
                reduction_pct=round(100 * (1 - n / byte_count), 2),
                exact_roundtrips=sum(tok.decode(ids) == d for ids, d in zip(encoded, docs)))


def benchmark(out):
    train, familiar, stress = dataset()
    assert not set(train) & (set(familiar) | set(stress))
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for count in (0, 20, 80, 160):
        tok = Tokenizer.train(train, count)
        results[str(count)] = {"vocab_size": 256 + len(tok.merges),
                               "train": evaluate(tok, train),
                               "held_out_familiar": evaluate(tok, familiar),
                               "held_out_stress": evaluate(tok, stress)}
        if count == 80:
            tok.save(out / "model.json")
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    print(json.dumps(benchmark(Path("results")), indent=2))

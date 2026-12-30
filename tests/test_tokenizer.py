import tempfile
import unittest
from pathlib import Path
from tokenizer import Tokenizer, merge
from benchmark import dataset, evaluate


class TokenizerTests(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(merge([97, 97, 97], (97, 97), 256), [256, 97])

    def test_tie_deterministic(self):
        a = Tokenizer.train(["ab", "bc", "ab", "bc"], 1)
        b = Tokenizer.train(["bc", "ab", "bc", "ab"], 1)
        self.assertEqual(a.merges, ((97, 98),))
        self.assertEqual(a, b)

    def test_document_boundaries(self):
        self.assertEqual(Tokenizer.train(["a", "b"] * 5).merges, ())

    def test_repeated_merge(self):
        t = Tokenizer.train(["abab"] * 4)
        self.assertEqual(t.encode("abab"), [257])
        self.assertEqual(t.decode([257]), "abab")

    def test_unseen_and_unicode(self):
        t = Tokenizer.train(["cotton shirt"] * 5)
        for s in ["", "  \t\n", "தமிழ்", "你好", "👩‍💻", "café", "cafe\u0301", "[UNK]", "00012"]:
            self.assertEqual(t.decode(t.encode(s)), s)

    def test_corrupt_ids(self):
        t = Tokenizer(())
        for bad in [-1, 256, True, 1.2]:
            with self.assertRaises(ValueError):
                t.decode([bad])
        with self.assertRaises(UnicodeDecodeError):
            t.decode([255])

    def test_invalid_merge_table(self):
        for merges in [((256, 1),), ((1, -1),), ((1, 2), (1, 2))]:
            with self.assertRaises(ValueError):
                Tokenizer(merges)

    def test_serialization(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.json"
            t = Tokenizer.train(["shoe shoe"] * 5)
            t.save(path)
            self.assertEqual(Tokenizer.load(path), t)
            path.write_text('{"format":"other","merges":[]}')
            with self.assertRaises(ValueError):
                Tokenizer.load(path)

    def test_held_out(self):
        train, familiar, stress = dataset()
        self.assertFalse(set(train) & (set(familiar) | set(stress)))
        t = Tokenizer.train(train, 80)
        for docs in (familiar, stress):
            m = evaluate(t, docs)
            self.assertEqual(m["exact_roundtrips"], len(docs))
            self.assertLessEqual(m["bpe_tokens"], m["byte_tokens"])
        self.assertLess(evaluate(t, familiar)["bpe_tokens"], evaluate(t, familiar)["byte_tokens"])


if __name__ == "__main__":
    unittest.main()

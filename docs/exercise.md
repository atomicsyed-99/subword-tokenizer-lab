# 20-minute independent revision

1. Train on ["abab", "abab"] and calculate the first two merges by hand. Verify using the Python REPL.
2. Run the benchmark and compare the 20/80/160 budgets. Explain why the stress result stops improving after 80.
3. Add Tamil, Arabic and Chinese fictional training titles (keep the existing test examples untouched). Retrain with 80 merges. Record both held-out token counts and round trips. Did compression improve at the cost of English?
4. Write an extra test that decodes an invalid UTF-8 byte sequence and verifies a clear failure instead of silently replacing it.

Pass criteria: demonstrate exact round trips, a deterministic vocabulary independent of document order, no cross-document merge, and report both held-out counts without claiming a production cost reduction.

Interview prompts: Why use bytes rather than characters? Why choose deterministic tie-breaking? How does a larger vocabulary affect model parameters? Why is a vocabulary trained on one language potentially less efficient on another?

Answers: full byte coverage; reproducibility; bigger embedding/output matrices; learned frequencies reflect training data. 

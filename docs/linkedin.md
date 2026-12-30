Exploring how language models actually represent text.

Today's AI-assisted learning lab is a byte-level BPE tokenizer from scratch, with a deterministic merge algorithm, reusable CLI and tests. On fictional held-out catalog titles, 80 learned merges cut raw-byte token count by 62.8%; on multilingual/unfamiliar titles, the reduction was only 23.2%. Every title decoded exactly.

The takeaway: tokenization is a modeling choice with a real distribution-shift tradeoff, not just string splitting.

Code, experiments and revision notes: https://github.com/atomicsyed-99/subword-tokenizer-lab

#AIEngineering #NLP #LLM #BuildInPublic

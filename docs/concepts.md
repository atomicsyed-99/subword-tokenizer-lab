# Concepts and intuition

## Bytes, code points, and tokens
A Unicode code point is a number identifying a character; UTF-8 encodes it in one to four bytes. A tokenizer's vocabulary maps integer IDs to pieces of the byte stream. For example, "é" is one code point, two UTF-8 bytes (195, 169), and could be one learned token or two base tokens. An emoji sequence can contain several code points. Decode by concatenating bytes before decoding, not by decoding each token independently.

## The merge objective
For each pair (a,b), define C(a,b) as the sum of adjacent occurrences inside all training documents. Choose the pair maximizing C, break equal counts by smaller integer pair, and replace all non-overlapping hits. If training contains ["abab", "abab"], the pair (97,98) occurs four times, becomes ID 256; then (256,256) occurs twice and becomes 257. The learned vocabulary now has 258 entries. Encode "abab" as [257]. This counts overlapping candidates but performs non-overlapping replacement: "aaa" merges to [256,97], not two overlapping tokens.

No pair count crosses document boundaries. This lab preserves spaces and punctuation and can merge across word boundaries within a title. Production systems may pre-segment to constrain merges and to support special tokens; this simplified experiment has neither.

## Vocabulary versus sequence length
With vocabulary V and hidden dimension d, a token embedding matrix stores V × d parameters. Dense self-attention has an L × L score matrix per head for sequence length L. Shrinking L helps attention, but increasing V grows embeddings and output projection cost. Token count alone cannot predict inference throughput or cost. Here 80 merges give 336 vocabulary rows; 160 requested merges stop at 121 useful merges, 377 rows.

## Alternatives
- Word-level vocabulary: easy to inspect but unseen words need a fallback. 
- Character/code-point tokenizer: easy to reverse, but a finite vocabulary does not cover future unseen characters unless handled explicitly.
- WordPiece: uses a learned subword vocabulary, commonly encodes with greedy longest valid pieces and continuation markers; its training is not necessarily frequency-only BPE.
- Unigram: learns a probabilistic vocabulary and prunes candidate pieces; tokenization selects a likely segmentation. SentencePiece is a framework supporting multiple algorithms, not itself one merge objective.

Only byte BPE is implemented here.

## Evaluation
Token reduction = 100 × (1 − BPE token count / raw byte count). Counts aggregate all titles in a split. Round-trip accuracy must be 100%, even when the input is unfamiliar. Identical-looking composed and decomposed strings remain different; silently normalizing would break exact SKU/text fidelity. Training titles have English words and repeated SKU templates, so learned merges favor familiar forms. More data and diverse scripts may improve compression, but need controlled evaluation.

## Complexity
Naive training rescans the current corpus for each merge, O(MN) upper bound for M merges and N starting byte positions. Encoding replays M passes over a shrinking sequence. The vocabulary expansion is also naive. Production implementations use efficient pair indexes, priority queues and bounded resources; this lab is for teaching and small trusted data, not an untrusted service.

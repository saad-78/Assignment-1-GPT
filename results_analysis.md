# Evaluation Results and Analysis

## Overall performance

Summarize hit_rate@5, mrr@5, avg_rougeL, avg_bleu, avg_cosine_similarity, relevance, and faithfulness for all three chunking strategies using the values from `test_results.json`.

## Chunking strategy comparison

Explain which of `small`, `medium`, or `large` chunks performed best and why, based on the metrics.

## Common failure modes

Describe typical errors you see when inspecting per-question results:
- Unanswerable questions being wrongly answered.
- Comparative / conceptual questions with partial answers.
- Cases where retrieval missed the correct document.

## Recommended configuration

State clearly which chunking strategy you recommend (and why), along with k value, overlap, etc.

## Suggested improvements

List specific technical improvements: better prompt, more overlap, different retriever settings, etc.

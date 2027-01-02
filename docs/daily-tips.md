# embed-playground tips of the day

> Maintained by `scripts/daily_update.py` (Daily Green automation) — one
> dated, non-empty retrieval/embeddings tip per day, rotated from the
> pool in `scripts/tips_pool.json`. Pause by creating a `.daily-pause`
> file in the repo root, or unload the scheduler job (see README,
> Daily Green).


## 2026-08-24 — Retrieval tip of the day: The corpus is the interface

Users never see your index, they see your docs. Clean, concrete, one-topic-per-doc writing improves every retrieval metric more than any model change.


## 2026-08-25 — Retrieval tip of the day: Determinism is a debugging tool

Random ordering or hash-order iteration makes ranking bugs nondeterministic. Sort by score, then id, and golden-test the top of the list.

> `embed-playground search flash loan mechanics --top-k 3`


## 2026-08-26 — Retrieval tip of the day: MRR gaming is real

Short queries with exactly one obvious doc inflate MRR. Mix multi-relevant queries (like this repo's cross-context items) or the metric flatters your demo.


## 2026-08-27 — Retrieval tip of the day: Fallbacks keep CI honest

A dense tier that needs a 90MB download cannot run in every CI. Keep the lexical tier as the offline golden path and treat dense as an optional accelerator.


## 2026-08-28 — Retrieval tip of the day: Watch the long tail of the corpus

Embedding quality concentrates on frequent concepts. Measure recall per category; the category with the worst recall is your data problem, not your model problem.

> `embed-playground eval --tier lexical --detail`


## 2026-08-29 — Retrieval tip of the day: Rerankers change the game

Cross-encoder rerankers on the top-50 retire most hybrid tuning fights. First retrieval breadth (recall@50), then rerank precision — never the reverse.


## 2026-08-30 — Retrieval tip of the day: Snippet quality is a ranking signal

A perfect hit with an unreadable snippet loses the user. Keep extraction clean: title, category, and a 1-2 sentence window, like this playground's table.


## 2026-08-31 — Retrieval tip of the day: Evaluation belongs in the repo

A benchmark script next to the code means every PR can regress retrieval. Golden numbers in tests turn silent ranking drift into a failed build.

> `pytest tests/ -q`


## 2026-09-01 — Retrieval tip of the day: Document your negative results

'Dense missed q03, lexical missed q02' is the most valuable paragraph in your README. It teaches users where each tier fails — that is how tools get trusted.


## 2026-09-02 — Retrieval tip of the day: Query rewriting is preprocessing

Users type fragments ('flash loan how'), models expect sentences. Cheap normalization — case, stopwords, expansion of common abbreviations — buys consistent gains.


## 2026-09-03 — Retrieval tip of the day: Latency is a benchmark metric

Dense search on 36 docs is instant; on 36 million it is an index problem. Record time-per-query in every eval run before scaling claims get made.


## 2026-09-04 — Retrieval tip of the day: TF-IDF is the baseline that never blinks

Before reaching for embeddings, score your problem with TF-IDF cosine. It is free, deterministic, and often embarrassingly competitive on keyword-shaped queries.

> `embed-playground eval --tier lexical`


## 2026-09-05 — Retrieval tip of the day: Recall@k is the question, MRR is the ranking

Recall@5 asks 'did the answer appear?', MRR asks 'how high?'. RAG needs both: a 100% recall with rank-50 retrieval is still a failed pipeline.

> `embed-playground eval --tier dense --detail`


## 2026-09-06 — Retrieval tip of the day: Paraphrase queries separate lexical from semantic

If every query shares words with its answer doc, lexical wins and you learn nothing. Write paraphrase queries ('bots steal my trades') to see what dense retrieval actually buys.

> `embed-playground compare how do bots steal money from my trades`


## 2026-09-07 — Retrieval tip of the day: Embeddings are not magic, they are priors

A sentence-transformer maps text to a learned prior space. The prior reflects its training data; domain jargon ('flash loan', 'MEV') is where generic models guess wrong.


## 2026-09-08 — Retrieval tip of the day: Hybrid is a fusion, not a feature

RRF fusion combines rankings, and it is only as good as its weakest tier. Benchmark each tier alone before fusing — a broken lexical tier quietly drags the hybrid down.

> `embed-playground eval --tier hybrid`


## 2026-09-09 — Retrieval tip of the day: Pin your embedding model version

A newer MiniLM checkpoint can silently re-rank your entire corpus. Record the model id and hash with the benchmark results or your leaderboard is untrustworthy.


## 2026-09-10 — Retrieval tip of the day: Normalize inputs before encoding

HTML tags, markdown, and full-width punctuation corrupt embeddings. Clean both corpus and queries through the same pipeline or you measure your parser, not the model.


## 2026-09-11 — Retrieval tip of the day: Chunking is a retrieval decision

A paragraph is not a document. Chunk size changes recall more than any model swap; benchmark 128/256/512-token chunks before blaming the encoder.


## 2026-09-12 — Retrieval tip of the day: Scores are not probabilities

Cosine similarity and RRF scores are ordinal, not calibrated. Thresholds tuned on one corpus fail on the next; evaluate per corpus, per domain.

> `embed-playground eval --tier lexical --format json`


## 2026-09-13 — Retrieval tip of the day: Metadata filters beat bigger models

If users always search within a category, filter by category first and rank within it. RAG pipelines that skip structural filters are leaving recall on the table.


## 2026-09-14 — Retrieval tip of the day: Test with queries nobody wrote

The queries in your README demo are the ones your system passes. Keep a held-out set of natural, noisy, multi-intent queries for honest evaluation.


## 2026-09-15 — Retrieval tip of the day: Zero-shot embeddings need domain probes

Before fine-tuning, run a small benchmark (this repo's 16 queries) with the generic model. 75-90% recall is often enough; fine-tuning is for the last 10%.

> `embed-playground eval --tier dense`


## 2026-09-16 — Retrieval tip of the day: The corpus is the interface

Users never see your index, they see your docs. Clean, concrete, one-topic-per-doc writing improves every retrieval metric more than any model change.


## 2026-09-17 — Retrieval tip of the day: Determinism is a debugging tool

Random ordering or hash-order iteration makes ranking bugs nondeterministic. Sort by score, then id, and golden-test the top of the list.

> `embed-playground search flash loan mechanics --top-k 3`


## 2026-09-18 — Retrieval tip of the day: MRR gaming is real

Short queries with exactly one obvious doc inflate MRR. Mix multi-relevant queries (like this repo's cross-context items) or the metric flatters your demo.


## 2026-09-19 — Retrieval tip of the day: Fallbacks keep CI honest

A dense tier that needs a 90MB download cannot run in every CI. Keep the lexical tier as the offline golden path and treat dense as an optional accelerator.


## 2026-09-20 — Retrieval tip of the day: Watch the long tail of the corpus

Embedding quality concentrates on frequent concepts. Measure recall per category; the category with the worst recall is your data problem, not your model problem.

> `embed-playground eval --tier lexical --detail`


## 2026-09-21 — Retrieval tip of the day: Rerankers change the game

Cross-encoder rerankers on the top-50 retire most hybrid tuning fights. First retrieval breadth (recall@50), then rerank precision — never the reverse.


## 2026-09-22 — Retrieval tip of the day: Snippet quality is a ranking signal

A perfect hit with an unreadable snippet loses the user. Keep extraction clean: title, category, and a 1-2 sentence window, like this playground's table.


## 2026-09-23 — Retrieval tip of the day: Evaluation belongs in the repo

A benchmark script next to the code means every PR can regress retrieval. Golden numbers in tests turn silent ranking drift into a failed build.

> `pytest tests/ -q`


## 2026-09-24 — Retrieval tip of the day: Document your negative results

'Dense missed q03, lexical missed q02' is the most valuable paragraph in your README. It teaches users where each tier fails — that is how tools get trusted.


## 2026-09-25 — Retrieval tip of the day: Query rewriting is preprocessing

Users type fragments ('flash loan how'), models expect sentences. Cheap normalization — case, stopwords, expansion of common abbreviations — buys consistent gains.


## 2026-09-26 — Retrieval tip of the day: Latency is a benchmark metric

Dense search on 36 docs is instant; on 36 million it is an index problem. Record time-per-query in every eval run before scaling claims get made.


## 2026-09-27 — Retrieval tip of the day: TF-IDF is the baseline that never blinks

Before reaching for embeddings, score your problem with TF-IDF cosine. It is free, deterministic, and often embarrassingly competitive on keyword-shaped queries.

> `embed-playground eval --tier lexical`


## 2026-09-28 — Retrieval tip of the day: Recall@k is the question, MRR is the ranking

Recall@5 asks 'did the answer appear?', MRR asks 'how high?'. RAG needs both: a 100% recall with rank-50 retrieval is still a failed pipeline.

> `embed-playground eval --tier dense --detail`


## 2026-09-29 — Retrieval tip of the day: Paraphrase queries separate lexical from semantic

If every query shares words with its answer doc, lexical wins and you learn nothing. Write paraphrase queries ('bots steal my trades') to see what dense retrieval actually buys.

> `embed-playground compare how do bots steal money from my trades`


## 2026-09-30 — Retrieval tip of the day: Embeddings are not magic, they are priors

A sentence-transformer maps text to a learned prior space. The prior reflects its training data; domain jargon ('flash loan', 'MEV') is where generic models guess wrong.


## 2026-10-01 — Retrieval tip of the day: Hybrid is a fusion, not a feature

RRF fusion combines rankings, and it is only as good as its weakest tier. Benchmark each tier alone before fusing — a broken lexical tier quietly drags the hybrid down.

> `embed-playground eval --tier hybrid`


## 2026-10-02 — Retrieval tip of the day: Pin your embedding model version

A newer MiniLM checkpoint can silently re-rank your entire corpus. Record the model id and hash with the benchmark results or your leaderboard is untrustworthy.


## 2026-10-03 — Retrieval tip of the day: Normalize inputs before encoding

HTML tags, markdown, and full-width punctuation corrupt embeddings. Clean both corpus and queries through the same pipeline or you measure your parser, not the model.


## 2026-10-04 — Retrieval tip of the day: Chunking is a retrieval decision

A paragraph is not a document. Chunk size changes recall more than any model swap; benchmark 128/256/512-token chunks before blaming the encoder.


## 2026-10-06 — Retrieval tip of the day: Metadata filters beat bigger models

If users always search within a category, filter by category first and rank within it. RAG pipelines that skip structural filters are leaving recall on the table.


## 2026-10-07 — Retrieval tip of the day: Test with queries nobody wrote

The queries in your README demo are the ones your system passes. Keep a held-out set of natural, noisy, multi-intent queries for honest evaluation.


## 2026-10-08 — Retrieval tip of the day: Zero-shot embeddings need domain probes

Before fine-tuning, run a small benchmark (this repo's 16 queries) with the generic model. 75-90% recall is often enough; fine-tuning is for the last 10%.

> `embed-playground eval --tier dense`


## 2026-10-09 — Retrieval tip of the day: The corpus is the interface

Users never see your index, they see your docs. Clean, concrete, one-topic-per-doc writing improves every retrieval metric more than any model change.


## 2026-10-10 — Retrieval tip of the day: Determinism is a debugging tool

Random ordering or hash-order iteration makes ranking bugs nondeterministic. Sort by score, then id, and golden-test the top of the list.

> `embed-playground search flash loan mechanics --top-k 3`


## 2026-10-11 — Retrieval tip of the day: MRR gaming is real

Short queries with exactly one obvious doc inflate MRR. Mix multi-relevant queries (like this repo's cross-context items) or the metric flatters your demo.


## 2026-10-12 — Retrieval tip of the day: Fallbacks keep CI honest

A dense tier that needs a 90MB download cannot run in every CI. Keep the lexical tier as the offline golden path and treat dense as an optional accelerator.


## 2026-10-13 — Retrieval tip of the day: Watch the long tail of the corpus

Embedding quality concentrates on frequent concepts. Measure recall per category; the category with the worst recall is your data problem, not your model problem.

> `embed-playground eval --tier lexical --detail`


## 2026-10-14 — Retrieval tip of the day: Rerankers change the game

Cross-encoder rerankers on the top-50 retire most hybrid tuning fights. First retrieval breadth (recall@50), then rerank precision — never the reverse.


## 2026-10-15 — Retrieval tip of the day: Snippet quality is a ranking signal

A perfect hit with an unreadable snippet loses the user. Keep extraction clean: title, category, and a 1-2 sentence window, like this playground's table.


## 2026-10-16 — Retrieval tip of the day: Evaluation belongs in the repo

A benchmark script next to the code means every PR can regress retrieval. Golden numbers in tests turn silent ranking drift into a failed build.

> `pytest tests/ -q`


## 2026-10-17 — Retrieval tip of the day: Document your negative results

'Dense missed q03, lexical missed q02' is the most valuable paragraph in your README. It teaches users where each tier fails — that is how tools get trusted.


## 2026-10-18 — Retrieval tip of the day: Query rewriting is preprocessing

Users type fragments ('flash loan how'), models expect sentences. Cheap normalization — case, stopwords, expansion of common abbreviations — buys consistent gains.


## 2026-10-19 — Retrieval tip of the day: Latency is a benchmark metric

Dense search on 36 docs is instant; on 36 million it is an index problem. Record time-per-query in every eval run before scaling claims get made.


## 2026-10-20 — Retrieval tip of the day: TF-IDF is the baseline that never blinks

Before reaching for embeddings, score your problem with TF-IDF cosine. It is free, deterministic, and often embarrassingly competitive on keyword-shaped queries.

> `embed-playground eval --tier lexical`


## 2026-10-21 — Retrieval tip of the day: Recall@k is the question, MRR is the ranking

Recall@5 asks 'did the answer appear?', MRR asks 'how high?'. RAG needs both: a 100% recall with rank-50 retrieval is still a failed pipeline.

> `embed-playground eval --tier dense --detail`


## 2026-10-22 — Retrieval tip of the day: Paraphrase queries separate lexical from semantic

If every query shares words with its answer doc, lexical wins and you learn nothing. Write paraphrase queries ('bots steal my trades') to see what dense retrieval actually buys.

> `embed-playground compare how do bots steal money from my trades`


## 2026-10-23 — Retrieval tip of the day: Embeddings are not magic, they are priors

A sentence-transformer maps text to a learned prior space. The prior reflects its training data; domain jargon ('flash loan', 'MEV') is where generic models guess wrong.


## 2026-10-24 — Retrieval tip of the day: Hybrid is a fusion, not a feature

RRF fusion combines rankings, and it is only as good as its weakest tier. Benchmark each tier alone before fusing — a broken lexical tier quietly drags the hybrid down.

> `embed-playground eval --tier hybrid`


## 2026-10-25 — Retrieval tip of the day: Pin your embedding model version

A newer MiniLM checkpoint can silently re-rank your entire corpus. Record the model id and hash with the benchmark results or your leaderboard is untrustworthy.


## 2026-10-26 — Retrieval tip of the day: Normalize inputs before encoding

HTML tags, markdown, and full-width punctuation corrupt embeddings. Clean both corpus and queries through the same pipeline or you measure your parser, not the model.


## 2026-10-27 — Retrieval tip of the day: Chunking is a retrieval decision

A paragraph is not a document. Chunk size changes recall more than any model swap; benchmark 128/256/512-token chunks before blaming the encoder.


## 2026-10-28 — Retrieval tip of the day: Scores are not probabilities

Cosine similarity and RRF scores are ordinal, not calibrated. Thresholds tuned on one corpus fail on the next; evaluate per corpus, per domain.

> `embed-playground eval --tier lexical --format json`


## 2026-10-29 — Retrieval tip of the day: Metadata filters beat bigger models

If users always search within a category, filter by category first and rank within it. RAG pipelines that skip structural filters are leaving recall on the table.


## 2026-10-30 — Retrieval tip of the day: Test with queries nobody wrote

The queries in your README demo are the ones your system passes. Keep a held-out set of natural, noisy, multi-intent queries for honest evaluation.


## 2026-10-31 — Retrieval tip of the day: Zero-shot embeddings need domain probes

Before fine-tuning, run a small benchmark (this repo's 16 queries) with the generic model. 75-90% recall is often enough; fine-tuning is for the last 10%.

> `embed-playground eval --tier dense`


## 2026-11-01 — Retrieval tip of the day: The corpus is the interface

Users never see your index, they see your docs. Clean, concrete, one-topic-per-doc writing improves every retrieval metric more than any model change.


## 2026-11-02 — Retrieval tip of the day: Determinism is a debugging tool

Random ordering or hash-order iteration makes ranking bugs nondeterministic. Sort by score, then id, and golden-test the top of the list.

> `embed-playground search flash loan mechanics --top-k 3`


## 2026-11-03 — Retrieval tip of the day: MRR gaming is real

Short queries with exactly one obvious doc inflate MRR. Mix multi-relevant queries (like this repo's cross-context items) or the metric flatters your demo.


## 2026-11-04 — Retrieval tip of the day: Fallbacks keep CI honest

A dense tier that needs a 90MB download cannot run in every CI. Keep the lexical tier as the offline golden path and treat dense as an optional accelerator.


## 2026-11-05 — Retrieval tip of the day: Watch the long tail of the corpus

Embedding quality concentrates on frequent concepts. Measure recall per category; the category with the worst recall is your data problem, not your model problem.

> `embed-playground eval --tier lexical --detail`


## 2026-11-06 — Retrieval tip of the day: Rerankers change the game

Cross-encoder rerankers on the top-50 retire most hybrid tuning fights. First retrieval breadth (recall@50), then rerank precision — never the reverse.


## 2026-11-07 — Retrieval tip of the day: Snippet quality is a ranking signal

A perfect hit with an unreadable snippet loses the user. Keep extraction clean: title, category, and a 1-2 sentence window, like this playground's table.


## 2026-11-08 — Retrieval tip of the day: Evaluation belongs in the repo

A benchmark script next to the code means every PR can regress retrieval. Golden numbers in tests turn silent ranking drift into a failed build.

> `pytest tests/ -q`


## 2026-11-09 — Retrieval tip of the day: Document your negative results

'Dense missed q03, lexical missed q02' is the most valuable paragraph in your README. It teaches users where each tier fails — that is how tools get trusted.


## 2026-11-10 — Retrieval tip of the day: Query rewriting is preprocessing

Users type fragments ('flash loan how'), models expect sentences. Cheap normalization — case, stopwords, expansion of common abbreviations — buys consistent gains.


## 2026-11-11 — Retrieval tip of the day: Latency is a benchmark metric

Dense search on 36 docs is instant; on 36 million it is an index problem. Record time-per-query in every eval run before scaling claims get made.


## 2026-11-12 — Retrieval tip of the day: TF-IDF is the baseline that never blinks

Before reaching for embeddings, score your problem with TF-IDF cosine. It is free, deterministic, and often embarrassingly competitive on keyword-shaped queries.

> `embed-playground eval --tier lexical`


## 2026-11-13 — Retrieval tip of the day: Recall@k is the question, MRR is the ranking

Recall@5 asks 'did the answer appear?', MRR asks 'how high?'. RAG needs both: a 100% recall with rank-50 retrieval is still a failed pipeline.

> `embed-playground eval --tier dense --detail`


## 2026-11-14 — Retrieval tip of the day: Paraphrase queries separate lexical from semantic

If every query shares words with its answer doc, lexical wins and you learn nothing. Write paraphrase queries ('bots steal my trades') to see what dense retrieval actually buys.

> `embed-playground compare how do bots steal money from my trades`


## 2026-11-15 — Retrieval tip of the day: Embeddings are not magic, they are priors

A sentence-transformer maps text to a learned prior space. The prior reflects its training data; domain jargon ('flash loan', 'MEV') is where generic models guess wrong.


## 2026-11-16 — Retrieval tip of the day: Hybrid is a fusion, not a feature

RRF fusion combines rankings, and it is only as good as its weakest tier. Benchmark each tier alone before fusing — a broken lexical tier quietly drags the hybrid down.

> `embed-playground eval --tier hybrid`


## 2026-11-17 — Retrieval tip of the day: Pin your embedding model version

A newer MiniLM checkpoint can silently re-rank your entire corpus. Record the model id and hash with the benchmark results or your leaderboard is untrustworthy.


## 2026-11-18 — Retrieval tip of the day: Normalize inputs before encoding

HTML tags, markdown, and full-width punctuation corrupt embeddings. Clean both corpus and queries through the same pipeline or you measure your parser, not the model.


## 2026-11-19 — Retrieval tip of the day: Chunking is a retrieval decision

A paragraph is not a document. Chunk size changes recall more than any model swap; benchmark 128/256/512-token chunks before blaming the encoder.


## 2026-11-20 — Retrieval tip of the day: Scores are not probabilities

Cosine similarity and RRF scores are ordinal, not calibrated. Thresholds tuned on one corpus fail on the next; evaluate per corpus, per domain.

> `embed-playground eval --tier lexical --format json`


## 2026-11-21 — Retrieval tip of the day: Metadata filters beat bigger models

If users always search within a category, filter by category first and rank within it. RAG pipelines that skip structural filters are leaving recall on the table.


## 2026-11-22 — Retrieval tip of the day: Test with queries nobody wrote

The queries in your README demo are the ones your system passes. Keep a held-out set of natural, noisy, multi-intent queries for honest evaluation.


## 2026-11-23 — Retrieval tip of the day: Zero-shot embeddings need domain probes

Before fine-tuning, run a small benchmark (this repo's 16 queries) with the generic model. 75-90% recall is often enough; fine-tuning is for the last 10%.

> `embed-playground eval --tier dense`


## 2026-11-24 — Retrieval tip of the day: The corpus is the interface

Users never see your index, they see your docs. Clean, concrete, one-topic-per-doc writing improves every retrieval metric more than any model change.


## 2026-11-25 — Retrieval tip of the day: Determinism is a debugging tool

Random ordering or hash-order iteration makes ranking bugs nondeterministic. Sort by score, then id, and golden-test the top of the list.

> `embed-playground search flash loan mechanics --top-k 3`


## 2026-11-26 — Retrieval tip of the day: MRR gaming is real

Short queries with exactly one obvious doc inflate MRR. Mix multi-relevant queries (like this repo's cross-context items) or the metric flatters your demo.


## 2026-11-27 — Retrieval tip of the day: Fallbacks keep CI honest

A dense tier that needs a 90MB download cannot run in every CI. Keep the lexical tier as the offline golden path and treat dense as an optional accelerator.


## 2026-11-28 — Retrieval tip of the day: Watch the long tail of the corpus

Embedding quality concentrates on frequent concepts. Measure recall per category; the category with the worst recall is your data problem, not your model problem.

> `embed-playground eval --tier lexical --detail`


## 2026-11-29 — Retrieval tip of the day: Rerankers change the game

Cross-encoder rerankers on the top-50 retire most hybrid tuning fights. First retrieval breadth (recall@50), then rerank precision — never the reverse.


## 2026-11-30 — Retrieval tip of the day: Snippet quality is a ranking signal

A perfect hit with an unreadable snippet loses the user. Keep extraction clean: title, category, and a 1-2 sentence window, like this playground's table.


## 2026-12-01 — Retrieval tip of the day: Evaluation belongs in the repo

A benchmark script next to the code means every PR can regress retrieval. Golden numbers in tests turn silent ranking drift into a failed build.

> `pytest tests/ -q`


## 2026-12-02 — Retrieval tip of the day: Document your negative results

'Dense missed q03, lexical missed q02' is the most valuable paragraph in your README. It teaches users where each tier fails — that is how tools get trusted.


## 2026-12-03 — Retrieval tip of the day: Query rewriting is preprocessing

Users type fragments ('flash loan how'), models expect sentences. Cheap normalization — case, stopwords, expansion of common abbreviations — buys consistent gains.


## 2026-12-04 — Retrieval tip of the day: Latency is a benchmark metric

Dense search on 36 docs is instant; on 36 million it is an index problem. Record time-per-query in every eval run before scaling claims get made.


## 2026-12-05 — Retrieval tip of the day: TF-IDF is the baseline that never blinks

Before reaching for embeddings, score your problem with TF-IDF cosine. It is free, deterministic, and often embarrassingly competitive on keyword-shaped queries.

> `embed-playground eval --tier lexical`


## 2026-12-06 — Retrieval tip of the day: Recall@k is the question, MRR is the ranking

Recall@5 asks 'did the answer appear?', MRR asks 'how high?'. RAG needs both: a 100% recall with rank-50 retrieval is still a failed pipeline.

> `embed-playground eval --tier dense --detail`


## 2026-12-07 — Retrieval tip of the day: Paraphrase queries separate lexical from semantic

If every query shares words with its answer doc, lexical wins and you learn nothing. Write paraphrase queries ('bots steal my trades') to see what dense retrieval actually buys.

> `embed-playground compare how do bots steal money from my trades`


## 2026-12-08 — Retrieval tip of the day: Embeddings are not magic, they are priors

A sentence-transformer maps text to a learned prior space. The prior reflects its training data; domain jargon ('flash loan', 'MEV') is where generic models guess wrong.


## 2026-12-09 — Retrieval tip of the day: Hybrid is a fusion, not a feature

RRF fusion combines rankings, and it is only as good as its weakest tier. Benchmark each tier alone before fusing — a broken lexical tier quietly drags the hybrid down.

> `embed-playground eval --tier hybrid`


## 2026-12-10 — Retrieval tip of the day: Pin your embedding model version

A newer MiniLM checkpoint can silently re-rank your entire corpus. Record the model id and hash with the benchmark results or your leaderboard is untrustworthy.


## 2026-12-11 — Retrieval tip of the day: Normalize inputs before encoding

HTML tags, markdown, and full-width punctuation corrupt embeddings. Clean both corpus and queries through the same pipeline or you measure your parser, not the model.


## 2026-12-12 — Retrieval tip of the day: Chunking is a retrieval decision

A paragraph is not a document. Chunk size changes recall more than any model swap; benchmark 128/256/512-token chunks before blaming the encoder.


## 2026-12-13 — Retrieval tip of the day: Scores are not probabilities

Cosine similarity and RRF scores are ordinal, not calibrated. Thresholds tuned on one corpus fail on the next; evaluate per corpus, per domain.

> `embed-playground eval --tier lexical --format json`


## 2026-12-14 — Retrieval tip of the day: Metadata filters beat bigger models

If users always search within a category, filter by category first and rank within it. RAG pipelines that skip structural filters are leaving recall on the table.


## 2026-12-15 — Retrieval tip of the day: Test with queries nobody wrote

The queries in your README demo are the ones your system passes. Keep a held-out set of natural, noisy, multi-intent queries for honest evaluation.


## 2026-12-16 — Retrieval tip of the day: Zero-shot embeddings need domain probes

Before fine-tuning, run a small benchmark (this repo's 16 queries) with the generic model. 75-90% recall is often enough; fine-tuning is for the last 10%.

> `embed-playground eval --tier dense`


## 2026-12-17 — Retrieval tip of the day: The corpus is the interface

Users never see your index, they see your docs. Clean, concrete, one-topic-per-doc writing improves every retrieval metric more than any model change.


## 2026-12-18 — Retrieval tip of the day: Determinism is a debugging tool

Random ordering or hash-order iteration makes ranking bugs nondeterministic. Sort by score, then id, and golden-test the top of the list.

> `embed-playground search flash loan mechanics --top-k 3`


## 2026-12-19 — Retrieval tip of the day: MRR gaming is real

Short queries with exactly one obvious doc inflate MRR. Mix multi-relevant queries (like this repo's cross-context items) or the metric flatters your demo.


## 2026-12-20 — Retrieval tip of the day: Fallbacks keep CI honest

A dense tier that needs a 90MB download cannot run in every CI. Keep the lexical tier as the offline golden path and treat dense as an optional accelerator.


## 2026-12-21 — Retrieval tip of the day: Watch the long tail of the corpus

Embedding quality concentrates on frequent concepts. Measure recall per category; the category with the worst recall is your data problem, not your model problem.

> `embed-playground eval --tier lexical --detail`


## 2026-12-22 — Retrieval tip of the day: Rerankers change the game

Cross-encoder rerankers on the top-50 retire most hybrid tuning fights. First retrieval breadth (recall@50), then rerank precision — never the reverse.


## 2026-12-23 — Retrieval tip of the day: Snippet quality is a ranking signal

A perfect hit with an unreadable snippet loses the user. Keep extraction clean: title, category, and a 1-2 sentence window, like this playground's table.


## 2026-12-24 — Retrieval tip of the day: Evaluation belongs in the repo

A benchmark script next to the code means every PR can regress retrieval. Golden numbers in tests turn silent ranking drift into a failed build.

> `pytest tests/ -q`


## 2026-12-25 — Retrieval tip of the day: Document your negative results

'Dense missed q03, lexical missed q02' is the most valuable paragraph in your README. It teaches users where each tier fails — that is how tools get trusted.


## 2026-12-26 — Retrieval tip of the day: Query rewriting is preprocessing

Users type fragments ('flash loan how'), models expect sentences. Cheap normalization — case, stopwords, expansion of common abbreviations — buys consistent gains.


## 2026-12-27 — Retrieval tip of the day: Latency is a benchmark metric

Dense search on 36 docs is instant; on 36 million it is an index problem. Record time-per-query in every eval run before scaling claims get made.


## 2026-12-28 — Retrieval tip of the day: TF-IDF is the baseline that never blinks

Before reaching for embeddings, score your problem with TF-IDF cosine. It is free, deterministic, and often embarrassingly competitive on keyword-shaped queries.

> `embed-playground eval --tier lexical`


## 2026-12-29 — Retrieval tip of the day: Recall@k is the question, MRR is the ranking

Recall@5 asks 'did the answer appear?', MRR asks 'how high?'. RAG needs both: a 100% recall with rank-50 retrieval is still a failed pipeline.

> `embed-playground eval --tier dense --detail`


## 2026-12-30 — Retrieval tip of the day: Paraphrase queries separate lexical from semantic

If every query shares words with its answer doc, lexical wins and you learn nothing. Write paraphrase queries ('bots steal my trades') to see what dense retrieval actually buys.

> `embed-playground compare how do bots steal money from my trades`


## 2026-12-31 — Retrieval tip of the day: Embeddings are not magic, they are priors

A sentence-transformer maps text to a learned prior space. The prior reflects its training data; domain jargon ('flash loan', 'MEV') is where generic models guess wrong.


## 2027-01-01 — Retrieval tip of the day: Hybrid is a fusion, not a feature

RRF fusion combines rankings, and it is only as good as its weakest tier. Benchmark each tier alone before fusing — a broken lexical tier quietly drags the hybrid down.

> `embed-playground eval --tier hybrid`


## 2027-01-02 — Retrieval tip of the day: Pin your embedding model version

A newer MiniLM checkpoint can silently re-rank your entire corpus. Record the model id and hash with the benchmark results or your leaderboard is untrustworthy.


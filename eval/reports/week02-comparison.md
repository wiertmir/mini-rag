# Plain Python vs. Haystack

This report compares saved evaluation runs, not new measurements.

## Run configurations

| Setting | Plain Python | Haystack |
| --- | --- | --- |
| Answer model | gpt-5.4-mini | gpt-5.4-mini |
| Embedding model | text-embedding-3-small | text-embedding-3-small |
| Top K | 5 | 5 |
| Concurrency | 1 | 1 |
| Chunks SHA-256 | ae21249ded7290c2c064b6bd6da68358a34681603ae7d06aeb663db3cb04f051 | ae21249ded7290c2c064b6bd6da68358a34681603ae7d06aeb663db3cb04f051 |
| Dataset SHA-256 | 268f7b1440c1ac549a0c77d663cb0758452208ecfbe3259b584d058c2e679427 | 268f7b1440c1ac549a0c77d663cb0758452208ecfbe3259b584d058c2e679427 |
| Prompt SHA-256 | 905c77411aa7334bd74922a19d0cc708772e69d24ca5a421bd092e626cb41558 | 905c77411aa7334bd74922a19d0cc708772e69d24ca5a421bd092e626cb41558 |
| Run timestamp | 2026-12-08T23:16:10.449468+09:00 | 2026-12-08T23:16:23.280090+09:00 |
| Tokenizer | text-embedding-3-small | text-embedding-3-small |
| Chunking strategy | sections | sections |
| Chunk size | 600 | 600 |
| Chunk overlap | 90 | 90 |
| Min chunk tokens | 150 | 150 |
| Skip patterns | &#91;'^(Cross-Chapter Box &#91;&#92;&#92;w.&#93;+, )?(Box &#91;&#92;&#92;w.&#93;+, )?(Figure\|Table) &#91;&#92;&#92;w.&#93;+ &#92;&#92;\|', '^(Cross-Chapter )?Box &#91;&#92;&#92;w.&#93;+ &#92;&#92;(continued&#92;&#92;)$'&#93; | &#91;'^(Cross-Chapter Box &#91;&#92;&#92;w.&#93;+, )?(Box &#91;&#92;&#92;w.&#93;+, )?(Figure\|Table) &#91;&#92;&#92;w.&#93;+ &#92;&#92;\|', '^(Cross-Chapter )?Box &#91;&#92;&#92;w.&#93;+ &#92;&#92;(continued&#92;&#92;)$'&#93; |
| Box pattern | ^(Cross-Chapter )?Box &#91;&#92;w.&#93;+ &#92;\| | ^(Cross-Chapter )?Box &#91;&#92;w.&#93;+ &#92;\| |

## Haystack details

| Setting | Plain Python | Haystack |
| --- | --- | --- |
| Backend | not recorded | haystack |
| Haystack version | not recorded | 3.5.0 |
| Embeddings SHA-256 | not recorded | 4f6160fb72b2350d9c34b9ee8b024aa355105fea3383b36f2319d500cbd8f3bf |
| Store SHA-256 | not recorded | 2e679949d32e9727bb4d0d1cd1dd65408ab1545959cc8f3e2fc9ac65294b4cc7 |
| Minimum best score | not recorded | not recorded |

## Comparison notes

| Setting | Kind | Plain Python | Haystack | Reason |
| --- | --- | --- | --- | --- |
| backend | allowed | plain-python | haystack 3.5.0 | The comparison measures the plain Python and Haystack backends. |
| embeddings_sha256 | unverified | not recorded | 4f6160fb72b2350d9c34b9ee8b024aa355105fea3383b36f2319d500cbd8f3bf | The reference summary does not record a vector hash, so the guard cannot prove that both runs used the same embeddings. |

Warm/cold state and runtime conditions: not recorded.
Stored latency measures the observed answer attempt, not isolated model throughput.
A citation hit is not a measure of factual correctness.

## Metrics

Percentile method: linear.

| Metric | Plain Python | Haystack | Absolute difference |
| --- | --- | --- | --- |
| retrieval_coverage | 100.00% (answerable; 28/28) | 100.00% (answerable; 28/28) | 0.00 percentage points |
| expected_document_hit_at_5 | 96.43% (observed_retrieval; 27/28) | 96.43% (observed_retrieval; 27/28) | 0.00 percentage points |
| citation_hit | 89.29% (answerable; 25/28) | 85.71% (answerable; 24/28) | 3.57 percentage points |
| execution_error | 0.00% (all; 0/30) | 0.00% (all; 0/30) | 0.00 percentage points |
| invalid_citation | 0.00% (all; 0/30) | 0.00% (all; 0/30) | 0.00 percentage points |
| false_refusal | 0.00% (answerable; 0/28) | 3.57% (answerable; 1/28) | 3.57 percentage points |
| unanswerable_refusal | 100.00% (unanswerable; 2/2) | 100.00% (unanswerable; 2/2) | 0.00 percentage points |
| latency_p50_s | 2.18 s (successful; n=30) | 2.22 s (successful; n=30) | 0.05 s |
| latency_p95_s | 2.80 s (successful; n=30) | 3.05 s (successful; n=30) | 0.24 s |

### Error latencies

- Plain Python: none
- Haystack: none

## Per-question evidence

### citation_hit

| Question | Field | Plain Python | Haystack |
| --- | --- | --- | --- |
| Q21 | Retrieved chunks | 1: WGIII_CH03_p073_c003, 2: WGIII_CH01_p038_c003, 3: WGIII_CH06_p051_c001, 4: WGIII_CH12_p078_c002, 5: WGIII_CH03_p007_c001 | 1: WGIII_CH03_p073_c003, 2: WGIII_CH01_p038_c003, 3: WGIII_CH06_p051_c001, 4: WGIII_CH12_p078_c002, 5: WGIII_CH03_p007_c001 |
| Q21 | Citations | WGIII_CH12 (pp. 78–78) | &#91;&#93; |
| Q21 | insufficient_evidence | False | True |
| Q21 | error | none | none |

### false_refusal

| Question | Field | Plain Python | Haystack |
| --- | --- | --- | --- |
| Q21 | Retrieved chunks | 1: WGIII_CH03_p073_c003, 2: WGIII_CH01_p038_c003, 3: WGIII_CH06_p051_c001, 4: WGIII_CH12_p078_c002, 5: WGIII_CH03_p007_c001 | 1: WGIII_CH03_p073_c003, 2: WGIII_CH01_p038_c003, 3: WGIII_CH06_p051_c001, 4: WGIII_CH12_p078_c002, 5: WGIII_CH03_p007_c001 |
| Q21 | Citations | WGIII_CH12 (pp. 78–78) | &#91;&#93; |
| Q21 | insufficient_evidence | False | True |
| Q21 | error | none | none |

## Source scope

Counts include nonblank physical lines, including comments, in the selected Python source files. The CLI, Git history, dependencies, tests and generated files are excluded. These counts describe current scoped source sizes, not implementation hours.

| Source group | Nonblank lines |
| --- | ---: |
| plain-python | 551 |
| haystack | 953 |
| shared | 954 |

## Reproduction

```sh
python eval/compare_week02.py --baseline ./eval/results/plain-python/text-embedding-3-small/gpt-5.4-mini --candidate ./eval/results/haystack/text-embedding-3-small/gpt-5.4-mini --questions ./data/questions.jsonl --chunks ./index/chunks_600_90.jsonl --output ./eval/reports/week02-comparison.md --force-overwrite
```

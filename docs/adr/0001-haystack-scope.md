# ADR 0001: Where to use Haystack

**Status: Accepted by Mirek for #99.** The API boundary is a design decision, not
an implemented service.

## Context

The [comparison report](../../eval/reports/week02-comparison.md) uses two saved
runs over the same questions and cached corpus. Retrieval coverage was 28/28 in
both runs; citation hits were 25/28 for plain Python and 24/28 for Haystack. Q21
shows a citation-outcome difference. A citation hit measures expected source
membership, not factual answer quality. Observed p95 answer-attempt latency was
2.80 s and 3.05 s respectively; warm/cold state and runtime conditions were not
recorded. Neither the small score difference nor those timings establish a
framework advantage or measure isolated model speed. Scoped source counts are
not development effort.

## Decision

- **Indexing — hybrid.** Keep PDF parsing, chunking and document embeddings in
  our code. Haystack imports the validated cached chunks and vectors through
  `IndexLoader` and `DocumentWriter` into `InMemoryDocumentStore`. The persisted
  store and its source manifest are derived artifacts, not a replacement for
  the original NumPy cache.
- **Query — hybrid.** Use Haystack for orchestration, query embeddings and
  retrieval. Keep result conversion, the optional score gate, context and
  prompt construction, structured answer generation, citation resolution and
  insufficient-evidence behavior in application code. The shared schemas and
  citation rules remain authoritative.
- **Evaluation — application code.** Keep common question and artifact schemas,
  metric definitions, validation and report generation in our code. Each runner
  adapts its backend to those artifacts; neither backend defines its own scoring
  rules.
- **Future API — application-owned contract.** Expose application question,
  answer, citation and insufficient-evidence semantics; keep Haystack documents
  and graph sockets internal. No HTTP service is introduced by this decision.

## Alternatives

- **All Haystack.** Native cleaning, splitting, embedding and generation could
  reduce adapter code, but would change the tested inputs or structured output
  contract. The current loader is not duplicating a live document embedder:
  it preserves cached vectors. The answer wrapper delegates to the existing
  structured generator rather than implementing a second model client.
- **No Haystack.** Keep the plain-Python path and avoid the second store format
  and framework dependency. This also means maintaining retrieval and pipeline
  composition ourselves instead of using the existing embedder, retriever and
  writer components.

## Consequences

The two backends can be compared without changing source chunks, document
vectors, or evaluation rules. We maintain conversions and two store formats;
a serialized graph does not hold a corpus, and a stored corpus needs source
identity checks. Changes to the pinned framework must still pass adapter and
round-trip tests. The experiment did not measure upgrade effort.

## Revisit when

Reopen indexing if the store no longer fits the target process memory budget or
incremental updates become required. Reopen query scope when a keyword-plus-vector
candidate is available for a side-by-side evaluation. Add the same answer-quality
measure to both variants when citation membership is insufficient for a decision.
Revisit the API boundary when a real client needs a capability the shared contract
cannot express.

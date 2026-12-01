# Planned Haystack pipelines — Week 2

These diagrams record the #85 design accepted by Mirek on 2026-11-28.
**The RAG graphs below are not implemented yet.** The working Day 1 demo only
normalizes text, counts it and round-trips its graph through YAML.
The [component map](haystack-component-map.md) names existing code, typed
boundaries and the native alternatives we are not selecting for the first port.

### Implemented import component (#86)

`IndexLoader` in `src/mini_rag/haystack_pipeline/components.py` now combines
the planned loader and adapter roles. Since #90 it has no constructor
parameters: await `run_async(index_dir, chunks_path=None)` to receive
`{"documents": list[Document], "source_identity": SourceIdentity}`. It also runs inside `Pipeline.run_async()`;
its synchronous `run()` deliberately raises `NotImplementedError`.

The component delegates validation to `storage.load_index_async`, preserves
source order, IDs, exact text, vector rows and all Chunk metadata, and serializes
`source_path` as a string. It performs no network calls or source-file writes.
The writer, store persistence and CLI remain future steps. Offline coverage in
`tests/test_haystack_indexing.py` uses tiny files, including repeated text with
distinct IDs, multi-page chunks and invalid cached artifacts.

**Legend:** dashed boxes are planned custom application adapters; solid component
boxes are Haystack core; cylinders are files on local disk or an explicitly
labelled RAM store. No document-embedding API participates in indexing.

## 1. Indexing: import existing chunks and vectors (#86–#90)

```mermaid
flowchart LR
    subgraph Disk["Existing local disk — read only"]
        EM[("embedding_manifest.json")]
        Chunks[("Manifest-selected chunk JSONL")]
        Matrix[("embeddings.npy — float32 N by D")]
        IM[("Adjacent ingest manifest")]
    end
    Loader["Custom cached loader<br/>reuse storage.load_index_async"]
    Adapter["Custom Chunk-to-Document adapter<br/>pair chunk i with row i"]
    Writer["Core DocumentWriter"]
    Store[("RAM InMemoryDocumentStore")]
    Persist["Custom persistence lifecycle<br/>validate complete store, stage, publish"]
    Target[("Local Haystack store artifact<br/>separate from graph YAML")]
    Identity[("index/haystack_manifest.json<br/>source identity and import results")]
    EM -->|"Model, D, N, chunks path and hash"| Loader
    Chunks -->|"Ordered Chunk records"| Loader
    Matrix -->|"Matrix rows"| Loader
    IM -->|"Ingest provenance"| Loader
    Loader -->|"LoadedIndex"| Adapter
    Adapter -->|"list of Document with original IDs and vectors"| Writer
    Writer -->|"Write Documents under explicit duplicate policy"| Store
    Writer -->|"documents_written: int"| Persist
    Store -->|"Complete corpus: IDs, text, metadata and vectors"| Persist
    Persist -->|"Validated corpus data"| Target
    Persist -->|"Hashes, model, dimension, counts and parameters"| Identity
    Target -.->|"Existing store loaded before unchanged re-import"| Persist
    Persist -.->|"Restore validated Documents before writer runs"| Store
    classDef custom stroke-dasharray: 6 4;
    class Loader,Adapter,Persist custom;
```

The source directory is normally `index/text-embedding-3-small/`; its manifest
selects the chunks file, normally `index/chunks_600_90.jsonl`. The adjacent ingest
manifest is normally `index/ingest_manifest_600_90.json`. Paths are inputs, not
hardcoded assumptions. A bad hash/shape/dtype fails: it never triggers PDF ingest
or document embedding.

On re-import, load and validate the persisted corpus **before** writing into the
store. Verify its identity against the source cache. A changed source follows
the explicit reject/rebuild policy chosen in #88; rebuilding means importing
cached vectors, not generating new embeddings. Write a new corpus artifact only
after complete validation, keeping the previous valid artifact on failure.
The store path/format remains a #88 decision. The success manifest is specified
in #89, not a file already produced by this design task.

## 2. Query: retrieve, decide, generate and validate (#91–#95)

The query graph and indexing graph must use the same loaded corpus and embedding
space. A new `InMemoryDocumentStore` created by loading graph YAML may be empty.
Load the persisted data and validate the manifest before accepting questions.

```mermaid
flowchart TB
    Corpus[("Local persisted Haystack corpus + import manifest")]
    Load["Custom store loader and identity check"]
    Store[("RAM InMemoryDocumentStore<br/>cosine similarity")]
    Question["Question: str, top_k: int, optional min_score"]
    Embed["Core OpenAITextEmbedder<br/>manifest-selected model"]
    EmbAPI["External API: query embedding model"]
    Retriever["Core InMemoryEmbeddingRetriever<br/>scale_score=False"]
    Adapt["Custom result adapter<br/>stable ordering, Chunk metadata and min_score gate"]
    Trace["Retrieval trace<br/>raw scores, ranks, IDs and page ranges"]
    Gate{"Any results remain?"}
    Refuse["Local Answer<br/>insufficient_evidence=True, no citations"]
    Context["Custom context wrapper<br/>reuse prompts.build_context"]
    Generate["Custom generator wrapper<br/>reuse OpenAIAnswerGenerator"]
    AnswerAPI["External API: structured answer model"]
    Validate["Custom finalization<br/>reuse resolve_citations and Answer validation"]
    Output["Answer to caller"]
    Corpus -->|"Corpus data and source identity"| Load
    Load -->|"Validated Documents"| Store
    Load -->|"Model and dimension"| Embed
    Question -->|"Question text"| Embed
    Embed -->|"Question and model ID"| EmbAPI
    EmbAPI -->|"list of float, dimension D"| Embed
    Embed -->|"embedding: list of float"| Retriever
    Question -->|"top_k"| Retriever
    Store -->|"Stored Documents with embeddings"| Retriever
    Retriever -->|"Scored list of Document"| Adapt
    Question -->|"optional min_score"| Adapt
    Adapt -->|"Pre-filter retrieval trace"| Trace
    Adapt -->|"Retained list of SearchResult"| Gate
    Gate -->|"No"| Refuse
    Refuse -->|"Answer"| Output
    Gate -->|"Yes: retained SearchResult list"| Context
    Context -->|"Numbered context str and local ref map"| Generate
    Question -->|"Question text"| Generate
    Generate -->|"Unchanged system prompt, question and context"| AnswerAPI
    AnswerAPI -->|"Structured response parsed as LlmAnswer"| Generate
    Generate -->|"LlmAnswer"| Validate
    Context -->|"dict of int to Chunk"| Validate
    Gate -->|"Retained chunk IDs in rank order"| Validate
    Validate -->|"Validated Answer or explicit error"| Output
    classDef custom stroke-dasharray: 6 4;
    class Load,Adapt,Context,Generate,Validate custom;
```

The store and retriever must expose raw cosine scores, not a rescaled 0–1 value.
Preserve score-descending/chunk-ID-ascending tie ordering at the application
boundary and verify it on tied fixtures; the framework's name alone does not
prove equivalence. The trace exposes retrieval before filtering so discarded
sources are still diagnosable.

An empty retained result list avoids the **answer-model** call, not the query
embedding call. With evidence, the shared generator returns `LlmAnswer`; local
code resolves citations from the reference map and validates the final `Answer`.
It preserves existing diagnostics for mismatched references, rejects unknown
references, and does not accept invented page metadata from the model.

## 3. Refusal and error paths

This sequence expands the decision that must stay visible in the query flow.
The participants are responsibilities, not extra required component classes.

```mermaid
sequenceDiagram
    actor Caller
    participant Query as Planned query wrapper
    participant Search as Core embedder and retriever
    participant App as Shared application rules
    participant Model as Answer-model API
    Caller->>Query: Question, top_k and optional min_score
    Query->>Search: Query embedding and loaded-store retrieval
    Search-->>Query: Ranked Documents and raw scores
    Query->>App: Adapt, order and filter evidence
    alt No retained evidence
        App-->>Caller: Local refusal Answer, no answer-model request
    else Evidence retained
        App->>App: build_context creates text and local ref map
        App->>Model: Existing prompt, question and context
        Model-->>App: Structured response
        alt Missing or invalid structured output
            App-->>Caller: Explicit error, no successful Answer
        else Parsed LlmAnswer
            App->>App: resolve_citations and validate Answer
            alt Unknown ref or invalid final Answer
                App-->>Caller: Explicit validation error
            else Valid answer or model-declared insufficient evidence
                App-->>Caller: Answer with existing citation and refusal rules
            end
        end
    end
```

## What #85 proves

This document and the nine-role map record the chosen design. Parsing these
diagrams and checking the source/API links verifies documentation consistency,
not that the RAG graphs run. Later task PRs provide implementation tests and
saved comparison evidence. Do not regenerate the frozen Week 1 baseline or
claim measured parity from this documentation-only PR.

## Cached-index writer pipeline

`build_indexing_pipeline(doc_store, duplicate_policy)` in
`haystack_pipeline/indexing.py` receives a caller-owned document store and an
explicit `DuplicatePolicy`, and creates the `IndexLoader` itself. It returns an
unexecuted Pipeline connecting `vector_loader.documents` to
`doc_writer.documents`. The caller passes the source paths as run data,
`await pipeline.run_async({"vector_loader": {"index_dir": ..., "chunks_path": ...}})`,
and reads `result["doc_writer"]["documents_written"]`. Keep the same store object
to inspect saved Documents or repeat an import.

For this comparison, create the in-memory store with
`embedding_similarity_function="cosine"`. The factory does not configure or
replace the supplied store. IndexLoader is async-only and reuses cached vectors;
there are no cleaning, splitting or embedding components in this graph.

For N distinct IDs, SKIP writes N then 0 on two unchanged imports; OVERWRITE
writes N on both runs. Both leave N Documents in the same store. Neither policy
removes old IDs absent from changed input. Persistence and changed-source
handling remain a later step, not a feature of this factory.

## Saved indexing graph (#90)

`config/haystack-indexing.yaml` is the committed definition of the indexing
graph: its two components, their settings and the connection. It holds no
Documents, vectors or file paths; those stay in `index/haystack_store.json`
and are passed as run data.

- `save_indexing_graph(path)` builds the graph with a template store
  (`InMemoryDocumentStore` with cosine similarity, `index="mini-rag-indexing"`,
  `shared=False`) and `DuplicatePolicy.OVERWRITE`, and writes it with
  `Pipeline.dump`. The fixed `index` keeps the file the same on every save; the
  default would be a random UUID. `shared=False` gives every loaded graph its
  own store; with the default `shared=True`, all stores with the same `index`
  in one process share their Documents.
- `load_indexing_graph(path)` reads it with `Pipeline.load`, allowing only
  `mini_rag.haystack_pipeline.components` besides Haystack's own modules.
  Any other module raises `DeserializationError`.
- A loaded graph always starts with an empty store. The import command
  therefore keeps building the graph in code, so that it can reuse the store
  loaded from disk when `--rebuild` is not given.

Regenerate the file after changing the graph:

```bash
python -c "from pathlib import Path; from mini_rag.haystack_pipeline.indexing import save_indexing_graph; save_indexing_graph(Path('config/haystack-indexing.yaml'))"
```

`tests/test_haystack_indexing_graph.py` fails if the committed file differs from
what the code writes, and checks that a graph loaded in a new process imports the
same Documents as the graph built in code.

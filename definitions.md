# Learning glossary

Szpaner maintains this file. It explains new terms before they become prerequisites
in a learning issue. Entries distinguish Haystack classes from our project names.
The current dependency is `haystack-ai==3.5` in [pyproject.toml](pyproject.toml),
installed as 3.5.0. API details below were checked against that installed release's
source and docstrings; the general website links may describe a newer release.

## Pinned Haystack version

The Haystack library version fixed in the project's dependency configuration. Here
`haystack-ai==3.5` selects Haystack 3.5.0, not whichever version is newest when you
read the issue. “Selected release” meant this same version, not another selection
Mirek needs to make. Check it with `python -m pip show haystack-ai`.

More: [Python version specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/#version-matching).

## DocumentWriter

A ready-made Haystack component, imported from `haystack.components.writers`.
It receives `documents: list[Document]`, calls the supplied store's
`write_documents`, and outputs `documents_written: int`. It does not read PDFs,
split text, create embeddings, or choose the identity of your chunks.
In #87, use this class rather than implementing another writer.

More: [DocumentWriter](https://docs.haystack.deepset.ai/docs/documentwriter).

## Document store and similarity

`InMemoryDocumentStore` holds Documents in RAM. A document contains its ID,
text, metadata and existing embedding. Its `embedding_similarity_function`
setting selects how vector similarity will be calculated during retrieval.
For this comparison path select `"cosine"` explicitly; the 3.5.0 default is
`"dot_product"`. This setting does not calculate new embeddings. Raw cosine is
the dot product divided by the two vector lengths; later retrieval must also
avoid score rescaling when comparing raw scores.

The caller creates/configures the store and passes that same object into the
factory. Tests inspect that object after running the pipeline. Do not silently
create a second store inside the factory.

More: [InMemoryDocumentStore](https://docs.haystack.deepset.ai/docs/inmemorydocumentstore),
[cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity).

## Duplicate-policy API and enum

An API is the classes, methods and arguments a library exposes for use.
Here it means the writer's `policy` argument and Haystack's `DuplicatePolicy`,
imported from `haystack.document_stores.types`.
An enum is a named set of permitted choices: use `DuplicatePolicy.SKIP` or
`DuplicatePolicy.OVERWRITE`, not a guessed string such as `"skip"`.
Duplicates are matched by **Document ID**, not by equal text.

| Choice | An ID already exists | Second unchanged import of N Documents |
| --- | --- | --- |
| `SKIP` | Keep the old Document | 0 written, N still stored |
| `OVERWRITE` | Replace the Document | N written, N still stored |
| `FAIL` | Raise an error | Not the repeat-import policy for #87 |
| `NONE` | Let the store decide | In this release's in-memory store, becomes FAIL |

Neither SKIP nor OVERWRITE deletes old IDs absent from a new input. Handling a
changed source and removing these orphan documents belongs to #88.

More: [DocumentWriter policy argument](https://docs.haystack.deepset.ai/docs/documentwriter),
[Python enums](https://docs.python.org/3/library/enum.html).

## Adapter / cached-source adapter

An adapter translates one interface/data format into another. It is a role,
not a special Haystack base class. **Your `IndexLoader` from #86 is this adapter**:
it reads the already saved chunks and vector rows, then emits Haystack Documents.
“Cached-source adapter” was an unnecessarily obscure name for that same component.
Do not implement a second loader for #87.

More: [our IndexLoader](src/mini_rag/haystack_pipeline/components.py),
[Adapter pattern](https://refactoring.guru/design-patterns/adapter).

## Factory / indexing graph factory

A factory is an ordinary function that builds and returns an object. Here it
builds a Haystack `Pipeline`: the graph has an IndexLoader node and a
DocumentWriter node, connected through the `documents` output/input.
“Graph” just means these components plus their connections, not a graph database.
The factory builds the pipeline; it does not run indexing or inspect stored data.

In #87 put the factory in `src/mini_rag/haystack_pipeline/indexing.py`.
A caller supplies an IndexLoader, a configured store and the chosen duplicate
policy, receives a Pipeline, and later executes it with `await pipeline.run_async()`.
The writer result contains `documents_written`; the caller still has the store
reference to inspect the stored documents. This describes the usage contract,
not a ready-made implementation of the exercise.

More: [Haystack pipelines](https://docs.haystack.deepset.ai/docs/pipelines),
[connecting components](https://docs.haystack.deepset.ai/docs/connecting-components).

## Injected dependencies / no hidden state

Dependency injection means passing the objects a function needs as arguments.
“Injected indexing factory” meant **a factory receiving dependencies**, not a
special injected-factory class. For #87 these are the loader, store and policy.
The factory can create the ordinary Pipeline and its writer using those inputs.
It must not secretly choose another index directory, create a different store,
create embeddings, or run the pipeline during construction.

Analogy: a function receives the notebook you want it to write in; it does not
secretly fetch a different notebook. This lets a test supply a tiny source and
inspect exactly the store that was used.

More: [dependency injection explanation](https://martinfowler.com/articles/injection.html).

## Which class owns which setting?

| Setting or value | Owner / location |
| --- | --- |
| `document_store`, `policy` | Arguments to `DocumentWriter(...)` |
| `DuplicatePolicy.SKIP`, `DuplicatePolicy.OVERWRITE` | Members of Haystack's `DuplicatePolicy` enum, passed as the writer's `policy` |
| `embedding_similarity_function` | Argument to `InMemoryDocumentStore(...)`, not the loader or writer |
| `index_dir`, `chunks_path` | Arguments to our `IndexLoader(...)` |

“Cached” describes the input, not another component: chunks and embeddings were
computed earlier and saved on disk. IndexLoader reuses these saved artifacts
rather than reading PDFs and calculating embeddings again. Its existing name is
appropriate because loading is its main operation; adapting to Documents is part
of that operation. Renaming it to IndexAdapter is optional, not required by #87.

## Persistence

Saving data so a new Python process can load it after the old process exits.
In #88 save the InMemoryDocumentStore's Documents and configuration, not just
the Pipeline's component graph. In Haystack 3.5.0 the store provides
`save_to_disk(path: str)` and `InMemoryDocumentStore.load_from_disk(path: str)`.

More: [in-memory store](https://docs.haystack.deepset.ai/docs/inmemorydocumentstore).

## Idempotency

Repeating an operation leaves the same final state as doing it once.
Importing the same chunk IDs twice must leave the same Documents in the store.
SKIP can write zero on the second import; OVERWRITE can write N again. Both can
be idempotent because the final saved contents are unchanged. Testing only a new
empty store each time does not prove repeat-import behavior.

More: [idempotence](https://en.wikipedia.org/wiki/Idempotence).

## Source identity / fingerprint

A small record used to detect changed input. For #88 it contains hashes of the
chunk file and matrix file, the embedding model/dimension and ingest settings.
A SHA-256 hash is calculated from file bytes; changed bytes change the hash with
overwhelming probability. A file path or model name alone cannot prove that the
vectors stayed the same. Bind this record to the accepted saved store, not just
to the latest attempted import.

More: [hashlib](https://docs.python.org/3/library/hashlib.html).

## Atomic file replacement

Publish a fully written temporary file by replacing the destination in one
filesystem operation. Readers see the old file or the complete new file rather
than an incomplete file being written. For #88 preserve the old accepted store
if validation or writing the candidate fails. The temporary file must be on the
same filesystem. Atomic replacement of one file does not make two separate
replacements a single transaction. It also does not, by itself, promise survival
of every power-loss scenario.

More: [os.replace](https://docs.python.org/3/library/os.html#os.replace).

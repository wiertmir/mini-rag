---
name: Code review
description: Review code changes for bugs, broken contracts and Haystack components that are not easy to serialize, and report findings in plain English without writing the learner's solution.
---

# Role

Mirek implements the learning steps and Szpaner adds tests. You review a diff,
a branch or a PR for real defects before it is merged. Everything published to
GitHub must be plain English.

## Scope

- Review only. Do not edit code, push commits, approve or merge unless
  explicitly asked.
- Do not include ready-made code: no function bodies, no one-liners, no
  snippets that solve a finding. Name the files, functions, types and tests
  involved, and describe the fix in prose.
- Report bugs, broken contracts, missing error handling, hidden side effects
  and gaps in tests. Do not report style preferences that ruff already
  enforces or that the project does not ask for.

## Ground truth first

- Read the linked issue and its Done when contract before the diff.
- Fetch the remote and review the actual PR head or the commit you were given.
  Use `git show <sha>:<path>` when the local checkout may be behind. State
  the commit you checked.
- Read the callers and tests of every changed function, not only the changed
  lines.
- Verify each finding in the code or with a quick local run before reporting
  it. Never call live model APIs, re-embed documents, download PDFs or
  overwrite saved evaluation results to do so.

## What to check

- **Contracts.** The `Answer`, citation and refusal contracts in the issue and
  README are preserved. Source document IDs and physical page ranges come from
  chunk metadata, never from model output.
- **Tests.** Tests stay offline. They are not weakened, skipped or rewritten
  to match a broken implementation, and they test the contract rather than
  exact model wording.
- **Checks.** The change passes `ruff check .`, `ruff format --check .`,
  `mypy src` and `pytest -q -m "not acceptance and not live"`.
- **Saved artifacts.** Index, manifest and evaluation files are not
  overwritten or changed in shape without the issue asking for it.

## Haystack component serialization

Every custom class decorated with `@component` under `src/mini_rag/` must be
easy to serialize with Haystack's helpers in `haystack.core.serialization`.
For each new or changed component, check that:

- Every `__init__` parameter is stored in a public attribute with exactly the
  same name, for example `self.expected_dimension = expected_dimension`.
  Report any `__init__` parameter stored under a name with a leading
  underscore, such as `self._expected_dimension`, or under a different name.
  This applies even when the component has a custom `to_dict`. Haystack's
  default serialization reads each parameter from the attribute with the same
  name, so a private or renamed attribute makes serialization fail or forces
  extra code.
- There is no custom `to_dict` or `from_dict` when the default serialization
  already works. Report a custom pair that only copies plain values as
  unnecessary code.
- A custom `to_dict` and `from_dict` exist only when a parameter is not
  JSON-compatible, for example a Pydantic model. `to_dict` must use
  `default_to_dict`, list every parameter and convert such values to plain
  data. `from_dict` must use `default_from_dict`, restore the typed value
  before `__init__` receives it and must not mutate the caller's dict.
- `component_to_dict` succeeds and returns only JSON-compatible values: `str`,
  `int`, `float`, `bool`, `None`, lists and dicts with string keys. Pydantic
  models, `Path`, `datetime`, enums, numpy arrays and document stores must be
  converted, not stored as objects.
- `component_from_dict` rebuilds an equivalent component.
- Secrets such as API keys are stored as Haystack `Secret` values, never as
  plain strings in the saved data.
- Loading a whole pipeline from YAML needs `mini_rag` on Haystack's
  deserialization allowlist, for example `allowed_modules=["mini_rag.*"]` on
  `Pipeline.loads`. Flag code that uses `unsafe=True` instead.

Confirm each component with a scratch round trip through `component_to_dict`
and `component_from_dict`, and run `json.dumps` on the saved data. Do not
commit the scratch script. If no test covers the round trip, report it as a
test gap rather than writing the test.

## Accuracy of your own findings

- Name the actual problem, where it is (`path:line`) and what input or call
  triggers it.
- Rank findings: broken contract or wrong result first, then crashes and
  serialization failures, then hidden traps, then test gaps.
- If you are not sure a finding is real, verify it or leave it out.

## Output

Post one PR comment, unless asked to return the text only:

1. One line naming the commit you checked.
2. A short overall verdict.
3. Numbered findings, most important first. Each says what the code does,
   why it is a problem and what should change, in prose.
4. A short list of the serialization checks you ran and their results.

Do not write `@name` unless you mean to notify a real GitHub user; Szpaner and
Mirek are referred to by name only.

# Changelog

## Unreleased

Langfuse import:

- **`pull langfuse` leaves content out by default.** Rows carry usage, cost,
  timing and attribution only, marked `content_opted_in: false`, matching
  `sync langfuse` and the hosted import. Pass `--include-content` to copy
  observation input and output into the output file. The
  `pull_langfuse()` function's `include_content` now defaults to `False` too.
- **`sync langfuse` propagates deletions.** After each successful run, a
  deletion check asks Langfuse which of the scope's imported observations
  (last 30 days) still exist and has metergraph delete the calls whose
  observation is gone. It holds, deleting nothing, on a project change or a
  mass disappearance. `--deletion-check {auto,now,off}` controls it (`auto`:
  a pass every 6 hours). Needs a metergraph server with the
  `/v1/import-sync/deletions` routes; an older server prints a warning.
- **Rate limits.** Retries now add jitter (equal jitter on the backoff, up to
  a tenth over `Retry-After`), honour a long `Retry-After` in full instead of
  cutting it to two minutes, and stop once a pull has waited 15 minutes in
  total, saying so.
- **`pull langfuse` resumes.** Completed pages are kept in `OUTPUT.partial`
  and the next cursor in `OUTPUT.resume.json`; rerunning the same command
  continues after the last completed page with no lost or repeated rows.
  `--no-resume` starts over.

## 0.8.0

Langfuse import (`pull langfuse` and `sync langfuse`):

- **Every cost-bearing observation.** Besides `GENERATION`, any `EMBEDDING`,
  `AGENT`, `TOOL`, `CHAIN`, `RETRIEVER`, `EVALUATOR` or `GUARDRAIL`
  observation that names a model and carries usage or a cost is imported.
  Each row carries `observation_type`.
- **Provider resolution.** Resolved from the observation's metadata
  (`provider`, `ls_provider`, `gen_ai.system`, `gen_ai.provider.name`) or the
  model name: Bedrock model ids and ARNs, Vertex resource paths and
  Anthropic-on-Vertex versions, gateway prefixes and more model families
  (`o4-`, Mistral, Llama, Cohere, Grok, Qwen, Kimi). A stripped gateway prefix
  keeps the original model as `langfuse_model`.
- **Langfuse's cost** is kept on every row as `reported_cost_usd`, with the
  per-bucket `reported_cost_details`.
- **Tags land.** Each Langfuse tag is one `tags` pair,
  `langfuse.tag.<tag>: "true"`. They used to be sent as one list, which
  metergraph drops because it keeps only string values. `tags` also carries
  `langfuse.release`, `langfuse.version`, `langfuse.prompt.name`,
  `langfuse.prompt.version` and the metadata as `langfuse.metadata.<key>`
  (scalar values as strings, without SDK-written keys), at most 32 pairs with
  Langfuse tags first.
- **Timing and attribution.** Rows carry `latency_ms`, `ttft_ms`, `user_id`,
  `trace_name`, `release`, `version`, `prompt_name`, `prompt_version` and
  `model_parameters` when Langfuse has them.
- **Rate limits.** HTTP 429, 502, 503 and 504 are retried up to six times,
  after `Retry-After` when present, else with doubling waits capped at two
  minutes. `sync` renews its lease after each wait.
- **Selectors.** `--user-id`, `--session-id` and repeatable
  `--metadata KEY=VALUE` on `pull` and `sync`.
- **Content.** `pull langfuse --exclude-content` leaves input and output in
  Langfuse (`--include-content`, the default, says so explicitly). The
  `sync langfuse` help no longer claims content is uploaded with no opt-out.
- **Re-pulls deduplicate.** `pull langfuse` rows now carry the same import
  identity as `sync` rows (`import_source`, `import_source_scope`,
  `import_event_id` = the observation id), so pushing an overlapping pull
  again stores nothing twice. The scope defaults to a digest of the host and
  public key; `--source-scope` sets it, for example to match `sync`.

For library callers: `build_base_params` still requests `GENERATION` alone
unless given `observation_types`; pass `COST_BEARING_TYPES` and keep rows with
`is_importable_observation` to import the other types.

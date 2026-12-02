# metergraphrelay

Try [metergraph](https://www.metergraph.dev/) without installing its SDK:
export the chat completions OpenAI already stores for you, and push them
into metergraph.

1. Your app calls OpenAI with `store=True` — a one-line addition if it
   doesn't already (see below). OpenAI keeps the completion server-side.
2. `metergraphrelay pull openai` lists those stored completions via
   OpenAI's own API and writes them as JSONL, already shaped to
   metergraph's native trace schema.
3. `metergraphrelay push` uploads that file to metergraph.

No SDK, no instrumentation beyond the `store=True` flag — which is also
what OpenAI's own dashboard and evals features use.

This only reads what's associated with the API key you provide; it can't
see or export anyone else's data. Built on OpenAI's
[List Chat Completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/list) —
see the [API reference](https://developers.openai.com/api/reference/chat-completions/overview)
for the underlying data model.

## Setup

    pip install metergraphrelay

Create a `.env` file in your working directory:

    OPENAI_API_KEY=sk-...
    METERGRAPH_APP_TOKEN=...

## Quickstart

    metergraphrelay pull openai -n 25 --output traces.jsonl
    metergraphrelay push traces.jsonl

Or do both in one step:

    metergraphrelay sync openai -n 25 --output traces.jsonl

No stored completions yet? Generate a couple first:

    metergraphrelay demo openai

## Enabling storage on your own calls

`pull openai` only finds completions created with `store=True`. Add it to
calls you're already making:

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "..."}],
        store=True,
        metadata={"source": "my-app"},  # optional, filterable later
    )

Before enabling this in production:
- Stored completions include full request/response content by default.
- There's no automatic expiry from OpenAI's side — delete via their
  [Delete chat completion](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/delete)
  API; `metergraphrelay` doesn't do this for you.

## Commands

    metergraphrelay pull openai -n 25 --output my-traces.jsonl --stdout --include-content --route my-app/support-bot
    metergraphrelay demo openai --model gpt-4o-mini
    metergraphrelay push traces.jsonl
    metergraphrelay sync openai -n 25 --output my-traces.jsonl --route my-app/support-bot
    metergraphrelay pull braintrust --project my-project -n 25 --output my-traces.jsonl
    metergraphrelay pull phoenix --project my-project -n 25 --output my-traces.jsonl
    metergraphrelay pull langsmith --project my-project -n 25 --output my-traces.jsonl
    metergraphrelay sync portkey export.jsonl --output converted.jsonl
    metergraphrelay sync langfuse --source-scope support-bot-prod --initial-since 2026-08-01T00:00:00+00:00 --tag prod
    metergraphrelay sync braintrust --source-scope my-project --initial-since 2026-08-01T00:00:00+00:00 --project my-project
    metergraphrelay sync phoenix --source-scope my-project --initial-since 2026-08-01T00:00:00+00:00 --project my-project
    metergraphrelay sync langsmith --source-scope my-project --initial-since 2026-08-01T00:00:00+00:00 --project my-project

`sync openai` accepts the same flags as `pull openai`. It pulls to
`--output` and immediately pushes that same file, checking both
`OPENAI_API_KEY` and `METERGRAPH_APP_TOKEN` upfront so it fails fast
instead of pulling data it can't push.

`pull anthropic` accepts the same shape but isn't implemented yet — it
checks for `ANTHROPIC_API_KEY` and reports accordingly. `pull langfuse`
is implemented — see [Pull from Langfuse](#pull-from-langfuse) below —
as is `pull braintrust`, see
[Pull from Braintrust](#pull-from-braintrust), `pull phoenix`, see
[Pull from Arize Phoenix](#pull-from-arize-phoenix), and `pull langsmith`,
see [Pull from LangSmith](#pull-from-langsmith).
`sync portkey` runs in two modes: give it a local `EXPORT_FILE` to
convert a Portkey export you downloaded yourself
([Sync from Portkey](#sync-from-portkey)), or omit the file to pull a
window directly from the Portkey Logs Export API on a cron
([Sync from Portkey (API cron mode)](#sync-from-portkey-api-cron-mode)).

All subcommands accept `--env-file PATH`.

## Trace record shape

Each line of `pull openai`'s output is a JSON object already shaped for
metergraph's ingest API:

    {
      "ts": "2026-07-30T12:00:00+00:00",
      "provider": "openai",
      "model": "gpt-4o-mini",
      "status": "success",
      "endpoint": "chat.completions",
      "input_tokens": 12,
      "output_tokens": 34,
      "error": false,
      "error_type": null,
      "request_id": "chatcmpl-...",
      "tags": {},
      "route": "openai/backfill",
      "content_opted_in": false,
      "request_json": null,
      "response_text": null,
      "sdk": "metergraphrelay",
      "sdk_version": "0.1.3"
    }

`request_json`/`response_text` are populated only when `--include-content`
is passed.

Every completion returned by the stored-completions list already succeeded,
so `status` is always `"success"`. `error`/`error_type` flag a *partial*
record: `--include-content` was requested but the follow-up message fetch
failed, so token counts are still real while the content is missing.

### Token counts follow the publisher

A record carries token counts the way the model's publisher bills them, and
the metergraph catalog applies that publisher's arithmetic. Providers do not
agree on what `input_tokens` contains:

| Publisher | `input_tokens` contains cached tokens? | Cache buckets |
| --- | --- | --- |
| OpenAI, Google, DeepSeek, xAI | Yes, as a total | `cache_read_tokens` is a subset of input |
| Anthropic, Bedrock | No | `cache_read_tokens` and `cache_write_tokens` are separate buckets, added to input |

Gateways and tracing tools reshape these. Portkey's `req_units` is a total
for every provider; Vercel's gateway reports totals; Langfuse subtracts the
buckets for every provider. A relay adapter converts whatever shape it
receives back into the publisher's shape, using the provider's own usage
block where the source passes it through. Keeping a gateway's total for an
Anthropic call bills every cached token twice, once in input and once at the
cache rate; folding Langfuse's buckets into an OpenAI total does the same.
The gateway's own amount, where it reports one, is kept separately as
`reported_cost_usd`, so nothing the gateway said is lost.

`providers/cache_shape.py` names the publishers that count without the cache
buckets; add a provider there, not in an adapter.

## Pull from Langfuse

Import the Langfuse observations that record an LLM call into the same
metergraph-native JSONL shape as `pull openai`: every `GENERATION`, and
any `EMBEDDING`, `AGENT`, `TOOL`, `CHAIN`, `RETRIEVER`, `EVALUATOR` or
`GUARDRAIL` observation that names a model and carries usage or a cost
(each row keeps its `observation_type`). Structural spans with no model,
`SPAN`/`EVENT` observations and scores are not imported. Requires
Langfuse Cloud or **self-hosted v4+** (the version serving the v2
Observations API); older self-hosted deployments are not supported.

**Setup:** add your Langfuse keys to `.env`:

    LANGFUSE_PUBLIC_KEY=pk-lf-...
    LANGFUSE_SECRET_KEY=sk-lf-...

By default this talks to Langfuse Cloud. For a self-hosted instance,
set `LANGFUSE_BASE_URL` in `.env` (or pass `--base-url` per-command):

    LANGFUSE_BASE_URL=https://your-langfuse-instance.example.com

**Quickstart:**

    metergraphrelay pull langfuse -n 25 --output traces.jsonl
    metergraphrelay push traces.jsonl

With no other flags, this imports the latest 100 observations overall
(not 100 distinct traces).

**Narrowing what gets pulled**, beyond `-n`/`--count`:

    metergraphrelay pull langfuse --since 2026-08-01T00:00:00Z --until 2026-08-07T00:00:00Z
    metergraphrelay pull langfuse --trace-name support-bot-reply --trace-name billing-bot-reply --tag prod --tag tier-1
    metergraphrelay pull langfuse --user-id user-42 --session-id chat-7 --metadata feature=support-triage

- `--trace-name` matches Langfuse's trace name, the closest Langfuse
  concept to a workflow or use case (e.g. `"support-bot-reply"`). It's
  repeatable; multiple `--trace-name` values are **OR'd** together (any
  match).
- `--tag` matches Langfuse trace tags, commonly used as customer-defined
  categories (a tenant, an experiment cohort, a priority tier); this is
  a convention, not something Langfuse enforces. It's repeatable;
  multiple `--tag` values require **all** of them to be present (AND).
  `--tag` only matches tags that already exist on your historical
  data: it can't require a tag that was never set, and if you don't
  pass `--tag` at all, there's no tag-based narrowing (not "untagged
  only").
- `--user-id` and `--session-id` match Langfuse's user and session ids
  exactly; `--metadata KEY=VALUE` matches one metadata key exactly and is
  repeatable (AND).
- Every selector, `--environment` and `--since`/`--until` combine with
  each other using AND.
- `--count` is always a cap on the number of **observations** imported,
  never a count of distinct traces.

**What each row carries.** The provider is resolved from the
observation's metadata (`provider`, LangChain's `ls_provider`, OTel
`gen_ai.system`) or from the model name: Bedrock ids and ARNs
(`us.anthropic.claude-...`), Vertex resource paths, gateway prefixes
(`openai/gpt-4o` becomes provider `openai`, model `gpt-4o`, with the
original kept as `langfuse_model`) and model families (`gpt-`, `o4-`,
`claude-`, `gemini-`, `mistral-`, `llama-`...). Langfuse's own cost is
always kept as `reported_cost_usd` (with `reported_cost_details`), so a
model metergraph's catalog cannot price still has Langfuse's figure.
Each Langfuse tag lands in `tags` as its own pair,
`langfuse.tag.<tag>: "true"`, followed by `langfuse.release`,
`langfuse.version`, `langfuse.prompt.name`, `langfuse.prompt.version` and
the observation's metadata as `langfuse.metadata.<key>` (scalar values as
strings; SDK-written keys such as `resourceAttributes.*` are left out), at
most 32 pairs with Langfuse tags kept first. These are the key names
metergraph's SDK uses for Langfuse spans, so a call lands the same way on
either path. Rows also carry `latency_ms`, `ttft_ms`, `user_id`,
`session_id`, `trace_name`, `release`, `version`, `prompt_name`,
`prompt_version` and `model_parameters` when Langfuse has them.

**Rate limits.** Langfuse Cloud allows about 30 public API requests a
minute, so a large pull will be rate limited. HTTP 429 and gateway errors
(502, 503, 504) are retried up to six times per request: after Langfuse's
`Retry-After` when it sends one (never sooner, and up to a tenth later, so
several relays do not all return at once), else after a jittered 1-2, 2-4,
4-8... seconds, at most two minutes at a time. A pull spends at most 15
minutes waiting in total; past that it stops with an error that says so.

**Resuming.** A `pull langfuse` that stops part way (a rate limit that
outlasts the retries, a network error) keeps what it has: each completed
page is in `OUTPUT.partial` and the next page's cursor in
`OUTPUT.resume.json`. Run the same command again and it continues after the
last completed page, with the `--until` it started with, so no row is lost
or written twice; the two files are removed once the pull completes. A
checkpoint made with different selectors, window, count, content choice,
route or scope is ignored and the pull starts over, as does
`--no-resume`. `sync langfuse` needs no checkpoint file: a failed window
stays pending on the server and the next run pulls it again, and the server
deduplicates the rows that had already landed.

**Content.** By default `pull langfuse` leaves every observation's input
and output in Langfuse: the rows carry usage, cost, timing and attribution
only, marked `content_opted_in: false`, and no prompt or response text
reaches your JSONL file or metergraph. Pass `--include-content` to copy
input and output into the file (and from there into metergraph via
`push`). `--exclude-content` states the default explicitly. `sync langfuse`
works the same way: content is uploaded only with `--include-content`.

**Re-pulling is safe.** Every row carries an import identity: the
Langfuse observation id plus a scope for the project. metergraph stores
each identity once, so pushing an overlapping pull again does not double
count. By default the scope is derived from the host and public key (a
digest, never the key itself), the same on every pull of a project. If
you also run `sync langfuse` for the project, give `pull` the same
`--source-scope` so the two never store an observation twice. A later
edit of an observation in Langfuse is not re-imported by a re-pull.

Full flag reference: `metergraphrelay pull langfuse --help`.

## Pull from Braintrust

Import Braintrust **LLM spans** — the spans Braintrust marks with
`span_attributes.type = 'llm'`, i.e. the model calls — into the same
metergraph-native JSONL shape as `pull openai`. Only LLM spans are
imported: `task`/`tool`/`function`/`eval`/`score`/`review` spans are
application and eval structure, not model calls, and Braintrust
scores/evals are never imported.

This reads Braintrust's **`POST /btql`** query endpoint, the same
endpoint the SQL sandbox and `bt sql` use, with a
`FROM project_logs(..., shape => 'spans')` query per project.

**Setup:** add your Braintrust API key to `.env`:

    BRAINTRUST_API_KEY=...

By default this talks to Braintrust's **US** data plane. For the EU data
plane or a self-hosted deployment, set `BRAINTRUST_BASE_URL` in `.env`
(or pass `--base-url` per-command):

    BRAINTRUST_BASE_URL=https://api-eu.braintrust.dev

**Quickstart:**

    metergraphrelay pull braintrust --project my-project -n 25 --output traces.jsonl
    metergraphrelay push traces.jsonl

`--project` is **required** and repeatable. Each value may be a project
**name or a project id** — Braintrust's `project_logs()` accepts either —
and multiple projects are queried together in one pass.

**Narrowing what gets pulled**, beyond `-n`/`--count`:

    metergraphrelay pull braintrust --project my-project --since 2026-08-01T00:00:00Z --until 2026-08-07T00:00:00Z

- `--since`/`--until` bound the span's `created` timestamp (`--since` is
  inclusive, `--until` exclusive). `--until` defaults to the moment the
  command started, captured once for the whole pull.
- **Pass `--since` on anything but a small project.** Braintrust warns
  that a `project_logs()` query with no lower time bound scans the
  project's entire history, and `/btql` fails a query server-side at 30
  seconds.
- `--count` is always a cap on the number of **LLM spans** imported,
  never a count of distinct traces. Results are paged through
  Braintrust's cursor (`x-bt-cursor`), newest first.

**Field mapping notes.**

- `route` defaults to the LLM span's own name (e.g.
  `"OpenAI Chat Completion"`), falling back to `braintrust/backfill`.
  A Braintrust trace has no name of its own, and the root span that
  would carry a workflow name is a different row this query doesn't
  return. `--route` overrides it for every imported row, and the span
  name is then preserved under `tags.name`.
- Token counts come from Braintrust's normalized span metrics
  (`prompt_tokens`, `completion_tokens`, `prompt_cached_tokens`,
  `prompt_cache_creation_tokens`, `completion_reasoning_tokens`).
  Braintrust's convention already matches metergraph's — `prompt_tokens`
  is the **total**, with cache reads and writes as subsets of it — so
  the counts are carried across unchanged.
- `cost_usd` comes from Braintrust's `estimated_cost()`, which returns a
  logged `metrics.estimated_cost` when there is one and otherwise
  derives cost from token metrics and model-registry pricing.
- `latency_ms` is derived from the span's `metrics.start`/`metrics.end`.
- Braintrust span `tags` land under `tags.braintrust_tags`, and the
  source project under `tags.braintrust_project_id`.

**Before running this against your own data:** `pull braintrust`
transfers every matched span's input/output content from Braintrust into
your local JSONL file, and from there into metergraph via `push`, with
no separate opt-in step — unlike `pull openai`'s `--include-content`
flag, there is no way to pull Braintrust spans without their content.
The query explicitly disables Braintrust's preview truncation so the
content that arrives is the full logged content, not a clipped preview.

There is no `sync braintrust` cron mode yet. Adding one would reuse the
same server-owned lease machinery
[`sync portkey`](#sync-from-portkey-api-cron-mode) already uses, plus
one change on the metergraph server: adding `"braintrust"` to the
import-sync source allowlist.

Full flag reference: `metergraphrelay pull braintrust --help`.

## Pull from Arize Phoenix

Import Phoenix **LLM spans** — the OpenInference spans with
`span_kind = LLM`, i.e. the model calls — into the same metergraph-native
JSONL shape as `pull openai`. Only LLM spans are imported:
`CHAIN`/`TOOL`/`RETRIEVER`/`AGENT` spans are application structure, not
model calls, and Phoenix annotations and evals are never imported.

This reads Phoenix's **`GET /v1/projects/{project}/spans`** endpoint with
cursor pagination and its `span_kind` / `name` filters, which Phoenix added
in **13.15**. An older server ignores unknown query parameters and returns
every span kind; the relay filters those out locally and warns, so nothing
but LLM spans is ever imported, but `--name` has no effect there.

**Setup:** nothing, for a local Phoenix. The default base URL is
`http://localhost:6006`. For a remote or authenticated Phoenix, set these
in `.env` (and pass `--base-url` only when selecting a different endpoint):

    PHOENIX_BASE_URL=https://phoenix.example.com
    PHOENIX_API_KEY=...

**Quickstart:**

    metergraphrelay pull phoenix --project my-project -n 25 --output traces.jsonl
    metergraphrelay push traces.jsonl

`--project` is **required** and repeatable. Each value may be a project
**name or id**; projects are read in the order given and share one
`--count` cap.

**Narrowing what gets pulled**, beyond `-n`/`--count`:

    metergraphrelay pull phoenix --project my-project --since 2026-08-01T00:00:00Z --until 2026-08-07T00:00:00Z
    metergraphrelay pull phoenix --project my-project --name support-desk/triage --name support-desk/draft-reply

- `--since`/`--until` bound the span's start time (`--since` inclusive,
  `--until` exclusive). `--until` defaults to the moment the command
  started, captured once for the whole pull.
- `--name` matches the span name. Repeatable; multiple values are **OR'd**.
- `--count` is always a cap on the number of **LLM spans** imported, never
  a count of distinct traces. Results come back most recently ingested
  first, which for live traffic is newest first.

**Field mapping notes.**

- `route` is resolved from the most specific source on the span: the
  `metergraph.route` attribute, then `gen_ai.operation.name`, then the
  span's **own name**, then `phoenix/backfill`. A stock OpenInference
  instrumentor sets neither attribute and names the span after the SDK
  method (`ChatCompletion`), so live auto-instrumented traffic lands on
  that name; pass `--route` to override every imported row, and the span
  name is then preserved under `tags.name`.
- Token counts come from the `llm.token_count.*` attributes (`prompt`,
  `completion`, `prompt_details.cache_read`, `prompt_details.cache_write`,
  `completion_details.reasoning`). OpenInference's `prompt` is already the
  **total** with cache reads as a subset, matching metergraph's convention,
  so the counts are carried across unchanged.
- `latency_ms` is derived from the span's start and end time.
- `cost_usd` is left empty: the spans endpoint does not return Phoenix's
  computed cost, and metergraph prices the row from its own catalog.
- Prompt and response come from the flattened `llm.input_messages.*` /
  `llm.output_messages.*` attributes, including content-block text,
  falling back to `input.value` / `output.value`. Tool call names from
  every output message land under `tool_names`.
- The source project lands under `tags.phoenix_project`.

**Before running this against your own data:** `pull phoenix` transfers
every matched span's input/output content from Phoenix into your local
JSONL file, and from there into metergraph via `push`, with no separate
opt-in step — unlike `pull openai`'s `--include-content` flag, there is no
way to pull Phoenix spans without their content.

There is no `sync phoenix` cron mode yet.

Full flag reference: `metergraphrelay pull phoenix --help`.

## Pull from LangSmith

Import LangSmith **LLM runs** — the runs with `run_type = "llm"`, i.e. the
model calls — into the same metergraph-native JSONL shape as the other
pulls. Only LLM runs are imported: chain, tool, retriever and prompt runs
are application structure, not model calls, and feedback is never imported.

This reads LangSmith's **`POST /runs/query`** endpoint, resolving project
names to ids through `GET /sessions` first.

**Setup:** add your API key to `.env`. The US host is the default; set the
endpoint for the EU region or a self-hosted deployment (`LANGSMITH_ENDPOINT`
is the SDK's own variable name; `LANGSMITH_BASE_URL` works too):

    LANGSMITH_API_KEY=lsv2_...
    # LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com

**Quickstart:**

    metergraphrelay pull langsmith --project my-project -n 25 --output traces.jsonl
    metergraphrelay push traces.jsonl

`--project` is **required** and repeatable, by name or id.

**Narrowing what gets pulled**, beyond `-n`/`--count`:

    metergraphrelay pull langsmith --project my-project --since 2026-08-01T00:00:00Z --until 2026-08-07T00:00:00Z
    metergraphrelay pull langsmith --project my-project --name ChatOpenAI --tag prod

- `--since`/`--until` bound the run's start time (`--since` inclusive,
  `--until` exclusive). `--until` defaults to the moment the command
  started, captured once for the whole pull.
- `--name` matches the run name. Repeatable; multiple values are **OR'd**.
- `--tag` matches run tags. Repeatable; all values must be present (AND).
- `--count` is always a cap on the number of **LLM runs** imported, never a
  count of distinct traces.

**Field mapping notes.**

- `route` is the LLM run's own **name**, falling back to `langsmith/backfill`.
  LangChain names the run after the model class (`ChatOpenAI`), and the
  trace's root run, which would carry a workflow name, is a different row
  this query never returns. `--route` overrides it for every imported row,
  and the run name is then preserved under `tags.name`.
- Token counts come from LangSmith's rolled-up `prompt_tokens` /
  `completion_tokens` and the `prompt_token_details` /
  `completion_token_details` buckets (`cache_read`, `cache_creation`,
  `reasoning`), with the raw `usage_metadata` on the run as the fallback.
  LangChain's `input_tokens` is the **total** with cache reads as a subset,
  matching metergraph's convention, so the counts are carried across
  unchanged.
- `cost_usd` is LangSmith's `total_cost`. `latency_ms` comes from the run's
  start and end. Model and provider come from `ls_model_name` /
  `ls_provider` in the run metadata.
- Run tags land under `tags.langsmith_tags`, and the source project under
  `tags.langsmith_project_id`. LangSmith's naive UTC timestamps are given an
  explicit offset.

**Before running this against your own data:** `pull langsmith` transfers
every matched run's inputs and outputs from LangSmith into your local JSONL
file, and from there into metergraph via `push`, with no separate opt-in
step.

`sync langsmith` runs the server-coordinated cron mode described under
[Sync from Langfuse, Braintrust and Phoenix](#sync-from-langfuse-braintrust-and-phoenix-cron-mode).

Full flag reference: `metergraphrelay pull langsmith --help`.

## Sync from Portkey

Convert a Portkey JSONL log export you've already downloaded into
metergraph-native JSONL and upload it in one step. In this manual mode
the command never contacts Portkey — it only reads a local file. To
pull from the Portkey API instead, omit the file — see
[Sync from Portkey (API cron mode)](#sync-from-portkey-api-cron-mode).

Requires a Portkey subscription with log export enabled. Download the
export from Portkey yourself first; `metergraphrelay` doesn't fetch it
for you and never sees your Portkey account.

**Quickstart:**

    metergraphrelay sync portkey export.jsonl

Only `METERGRAPH_APP_TOKEN` is needed — there's no Portkey credential to
configure.

To keep the converted metergraph-native file instead of a private
temporary one that's deleted after upload:

    metergraphrelay sync portkey export.jsonl --output converted.jsonl

`--output` is retained even if the upload fails, so you can retry with
`metergraphrelay push converted.jsonl`.

The relay converts Portkey's `created_at` value to RFC 3339 UTC before
uploading it. A missing, invalid, or timezone-ambiguous timestamp fails the
conversion instead of silently assigning the trace to the import date.

**Before running this against your own export:** request and response
content from the export is uploaded to MeterGraph, with no opt-out.

Full flag reference: `metergraphrelay sync portkey --help`.

## Sync from Portkey (API cron mode)

Run `sync portkey` with **no `EXPORT_FILE`** and it pulls a window of
logs directly from the Portkey **Logs Export API** (unlike manual mode,
this contacts Portkey) and pushes them to metergraph in one step. It is
designed to run unattended from cron.

**Setup:** in addition to `METERGRAPH_APP_TOKEN`, this mode requires
`PORTKEY_API_KEY` (a secret) in `.env`. The key must have the
**`logs.export`** scope. Note that Portkey **Logs Export is currently an
Enterprise-plan-only feature** — a key without that entitlement reaches
the API but is rejected at authorization:

    METERGRAPH_APP_TOKEN=your-metergraph-token-here
    PORTKEY_API_KEY=pk-your-portkey-key-here

You also name one Portkey workspace with `--source-scope` (or
`$PORTKEY_WORKSPACE`). This is the stable Portkey **workspace id, not a
secret** — it's safe in logs, `--help`, and error text. One Portkey
workspace per metergraph app for this MVP.

    # PORTKEY_WORKSPACE=ws-your-workspace-id

Two optional env vars override endpoints. `PORTKEY_BASE_URL` points at a
self-hosted Portkey — include the `/v1` API-version prefix, matching the
default public base `https://api.portkey.ai/v1`; `METERGRAPH_INGEST_URL`
points at a non-default metergraph ingest host (the same host `push` uses):

    # PORTKEY_BASE_URL=https://api.portkey.ai/v1
    # METERGRAPH_INGEST_URL=https://ingest.metergraph.dev

**How windows and resume work.** Each run pulls a fixed logical window
of at most **one hour** (`--max-window-seconds` caps it, 1–3600, default
3600). The metergraph import-sync **server owns all resume state**: it
tracks the checkpoint, applies a **5-minute overlap** between windows,
and hands out a **15-minute renewable lease** per run. The relay keeps
**no local checkpoint files** — nothing to back up, and it's safe to run
the same command from many machines. Overlap re-pulled rows are
deduplicated server-side by source event id, so overlap never
double-counts.

**`--initial-since`** seeds only the *first* run for a workspace (the
server needs a starting point when it has no state yet). Once state
exists the server **ignores** it, so cron can safely pass it on every
run:

    metergraphrelay sync portkey --source-scope ws-acme --initial-since 2026-08-01T00:00:00+00:00

**Cron example** — hourly, customer-managed, no local state, safe for
overlapping runs (passes `--initial-since` every run by design):

    # Hourly customer-managed cron (no local state, safe to overlap runs):
    0 * * * * metergraphrelay sync portkey --source-scope ws-acme --initial-since 2026-08-01T00:00:00+00:00

**Exit behavior (cron-friendly).** Both a **`busy`** lease (another run
already holds it) and a **`caught_up`** server response are clean no-op
**exit 0** — a cron overlap or an idle hour is not an error. A handled
failure **releases the lease and exits nonzero** so cron surfaces it and
the next run resumes cleanly. If the process crashes outright, no cleanup
runs and the server's lease simply expires, freeing the next run.

**A window advances only on a fully successful upload.** By design the
run marks the window complete **only when every row uploads with zero
failures** — there is no poison-row skipping, dead-letter queue, or
partial checkpoint, so nothing is ever silently dropped. If some rows are
**persistently rejected** (for example, a row the ingest API keeps
refusing), the run releases the lease and exits nonzero, and **the same
window stays pending** and is retried on the next cron run. It will keep
failing on that window until you correct the underlying cause, so cron
cannot advance past bad data on its own — investigate the reported error
rather than expecting the next run to skip it.

**High-volume windows.** If a one-hour window holds **more than 50,000
records**, the run splits it **once** into **10 sub-windows with
1-second overlaps** and pulls all ten together (source-event dedup
absorbs the boundary overlaps). This split is one-shot, never recursive:
if any single sub-window *still* exceeds 50,000 records, the run fails
with a clear error rather than splitting further.
Before splitting, the run cancels the never-started hourly draft on a best effort
basis. If Portkey refuses the cancel, the run warns and continues because an
unstarted draft only counts rows and exports nothing.

**Before running this against your own data:** as in manual mode,
request and response content is uploaded to metergraph, with no opt-out.

Full flag reference: `metergraphrelay sync portkey --help`.

## Sync from Langfuse, Braintrust and Phoenix (cron mode)

`sync langfuse`, `sync braintrust`, `sync phoenix` and `sync langsmith` run the same
server-coordinated loop as [Portkey's API cron mode](#sync-from-portkey-api-cron-mode),
over each provider's own time-bounded, cursor-paged query. A run acquires a
lease, pulls exactly the window the metergraph import-sync server hands it,
pushes every row, and completes the lease. **All resume state lives on the
server**: it tracks the checkpoint, applies the 5-minute overlap, and holds a
15-minute renewable lease per run. The relay keeps no local files, so the
same cron line is safe from several machines.

    metergraphrelay sync langfuse   --source-scope support-bot-prod --initial-since 2026-08-01T00:00:00+00:00 --tag prod
    metergraphrelay sync braintrust --source-scope my-project --initial-since 2026-08-01T00:00:00+00:00 --project my-project
    metergraphrelay sync phoenix    --source-scope my-project --initial-since 2026-08-01T00:00:00+00:00 --project my-project

Each takes the selectors of its `pull` counterpart (`--trace-name`/`--tag`/
`--environment`/`--user-id`/`--session-id`/`--metadata`, `--project`, `--name`) plus `--route`, but **no
`--since`/`--until`/`--count`**: the server chooses the window and every
row in it must land before the checkpoint advances.

**Credentials** are the same as for `pull`: Langfuse needs
`LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`, Braintrust needs
`BRAINTRUST_API_KEY`, LangSmith needs `LANGSMITH_API_KEY`, a local Phoenix
needs nothing; all of them need `METERGRAPH_APP_TOKEN`. `METERGRAPH_INGEST_URL` points every call at a
self-hosted server.

**`--source-scope`** is required. It names the checkpoint on the server,
one per `(source, scope)`, and the server deduplicates on it too, so it
has to stay stable for the life of the stream: use a label such as the
project name, never a credential or a flag list that might rotate or be
reordered. Two crons over the same project with different selectors (say
`--tag prod` and `--tag staging`) must use two scopes; on one scope they
would share a checkpoint and each would drop the other's rows.

**Dedup.** Every synced row carries `import_source`, `import_source_scope`
and `import_event_id` (the Langfuse observation id, the Braintrust row id,
the Phoenix span id, or the LangSmith run id), so a row re-pulled inside the overlap is
deduplicated server-side and never double-counts. `pull` writes no such
identity, so a `pull` followed by a `sync` over the same range does count
twice.

**Exit behavior, windows, and failures** follow Portkey's: `busy` and
`caught_up` exit 0 and print to stdout; every failure exits nonzero and
prints its reason to stderr with an `Error:` prefix, so a cron line that
silences stdout still mails the reason. A failed row releases the lease
with the same window pending; a lost lease exits immediately and later
runs see `busy` until the server expires it. Two checks are stricter than
`pull`: a row the provider cannot normalize leaves the window pending (pass
`--allow-skipped` to advance past it, since in sync mode there is no export
file to recover it from), and a row whose provider id cannot serve as an
import identity fails the window before anything uploads. There is no
volume split: a large window simply pages further, and a progress hook fired
per page fetch and per row (imported or skipped) renews the lease as it
goes. A failure names the phase it happened in (pull, push or complete)
and, when rows had already reached the server, says they will be re-sent
and deduplicated.

**Deletions (Langfuse).** A trace deleted in Langfuse, often for a privacy
request, should not live on in metergraph. After each successful run,
`sync langfuse` runs a deletion check. Langfuse has no deletion feed, so
the check asks whether the calls it imported still exist:

1. metergraph hands out the next slice (up to 400) of this scope's
   imported calls from the last 30 days, oldest first, keeping the cursor
   on the server.
2. The relay asks Langfuse's v2 Observations API which of those
   observation ids it still has, 50 per request.
3. metergraph deletes the calls whose observation is gone.

A full pass is a cycle; a new one starts six hours after the last finished,
and a run checks at most three slices, so a large scope's cycle continues
over later runs. Calls older than 30 days are left alone: Langfuse's own
retention removes them on purpose. Nothing is deleted (the check is "held"
and says why on stderr) when the key now reads a different Langfuse
project than the scope's first check, when more than half of a slice of 20
or more calls is missing at once, when more than half of the cycle so far
is missing, or when deleting would remove over half of the scope's calls
within a day. Those look like a wrong key or an outage rather than deleted
traces.

`--deletion-check now` starts a cycle on this run, for example right after
a privacy deletion (at most once an hour; Langfuse itself takes a few
minutes to remove a deleted trace). `--deletion-check off` skips it. A
deletion-check failure exits nonzero; the failed slice deletes nothing, and
the message says what earlier slices of the run checked and deleted. Before
calling an observation missing, the relay follows Langfuse's continuation
cursor to the end, since a page can hold fewer rows than asked. A metergraph
server without the deletion routes (the OSS server, or a hosted one from
before them) prints a warning and exits 0, or exits nonzero with
`--deletion-check now`. Calls from `pull` + `push` are not covered: they
have no sync scope to walk.

**Cron example** — hourly, one line per source:

    0 * * * * metergraphrelay sync langfuse   --source-scope support-bot-prod --initial-since 2026-08-01T00:00:00+00:00 --tag prod
    5 * * * * metergraphrelay sync braintrust --source-scope my-project --initial-since 2026-08-01T00:00:00+00:00 --project my-project
    10 * * * * metergraphrelay sync phoenix   --source-scope my-project --initial-since 2026-08-01T00:00:00+00:00 --project my-project

The server must allowlist the source: metergraph servers at or after
migration `0072_import_sync_sources` accept `langfuse`, `braintrust`,
`phoenix` and `langsmith`; an older server answers acquire with 422 and the run exits
nonzero without touching anything.

Full flag reference: `metergraphrelay sync <provider> --help`.

## Development

    git clone https://github.com/VasiliyRad/metergraphrelay
    cd metergraphrelay
    pip install -e ".[dev]"
    pytest

### End-to-end checks against a real server

`tests/e2e/` holds contract checks that `pytest` does not run: they need a
live metergraph server, and they assert on what survives ingest rather than
on what the relay writes to disk. CI runs both against the OSS server (see
the `latest-relay-latest-server` job).

To run them locally, start the OSS server — Postgres plus one process,
migrations run on startup:

    docker compose up            # in a metergraph OSS checkout
    pip install -e . -e ../metergraph/server

    MG_URL=http://127.0.0.1:8787 MG_TOKEN=dev-token python tests/e2e/oss_server_timestamp.py
    MG_URL=http://127.0.0.1:8787 MG_TOKEN=dev-token python tests/e2e/oss_server_braintrust.py

`oss_server_braintrust.py` drives the real `pull braintrust` loop against a
stubbed `/btql` page, so it needs no Braintrust credential. To *also* run one
real query against a live Braintrust workspace — the only way to confirm the
query itself is accepted — add:

    BRAINTRUST_API_KEY=... BRAINTRUST_E2E_PROJECT=my-project \
      BRAINTRUST_E2E_SINCE=2026-08-01T00:00:00Z \
      MG_URL=http://127.0.0.1:8787 MG_TOKEN=dev-token \
      python tests/e2e/oss_server_braintrust.py

That live section is skipped whenever `BRAINTRUST_E2E_PROJECT` is unset, and
never runs in CI.

## Model reliability evidence

Relay extracts provider status, error codes, finish reasons and explicit refusal
signals before content conversion. Metergraph receivers use Core to classify
availability and refusals; Relay does not depend on Core or classify outcomes.

## TypeScript / Node.js

A small forwarding library is available in [`typescript/`](typescript/README.md). It sends normalized records from application-owned export jobs; the Python CLI remains the provider import/sync tool.

## Import exclusions

Filter normalized JSONL using rules supplied by your CLI or application. A record
is excluded when it matches every condition in any rule. Each rule requires an
exact provider, workload (`route`) and inclusive `timestamp_gte`; optional
`timestamp_lt` is exclusive, and `tags` matches exact string pairs.

```json
{"version":1,"rules":[{"id":"audit","conditions":{
  "provider":"anthropic","route":"audit","timestamp_gte":"2026-01-01T00:00:00Z"
}}]}
```

```sh
metergraphrelay filter traces.jsonl --rules rules.json --output preview.jsonl --preview
metergraphrelay filter traces.jsonl --rules rules.json --output filtered.jsonl
```

Preview retains all records and reports matches. Normal mode excludes matching
records. Results include kept/excluded counts, matches per rule and a policy
fingerprint. Output is replaced only after the complete file succeeds.

```python
from metergraphrelay.filtering import ExclusionPolicy

policy = ExclusionPolicy.from_dict(rules)
matched_rule = policy.evaluate(normalized_record)  # rule ID or None
```

Policies support up to 100 rules and 10 tag conditions per rule. JSONL processing
streams records with a 16 MiB limit per record. Invalid policies or records raise
an error.

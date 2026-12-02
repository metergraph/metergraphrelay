from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
import tempfile
from datetime import datetime, timezone

from dotenv import load_dotenv
from openai import OpenAI

from .config import ConfigError, require_credentials
from .demo import run_demo
from .langfuse_deletions import DeletionCheckError, run_deletion_check
from .metergraph_sync import DeletionCheckUnsupported, MeterGraphSyncClient, MeterGraphSyncError
from .portkey_sync import _make_content_blind, run_portkey_sync
from .provider_sync import UNBOUNDED_COUNT, run_pull_sync
from .providers.braintrust import (
    DEFAULT_BRAINTRUST_URL,
    BraintrustAPIError,
    pull_braintrust,
)
from .providers.langfuse import (
    DEFAULT_LANGFUSE_HOST,
    LangfuseAPIError,
    clear_resume_checkpoint,
    pull_langfuse,
)
from .providers.langsmith import DEFAULT_LANGSMITH_URL, LangSmithAPIError, pull_langsmith
from .providers.phoenix import DEFAULT_PHOENIX_URL, PhoenixAPIError, pull_phoenix
from .providers.openai import pull_openai
from .providers.portkey import convert_portkey_export
from .providers.portkey_export import PortkeyExportClient, PortkeyExportError
from .push import DEFAULT_INGEST_URL, push_file
from .window import normalize_utc_designator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metergraphrelay",
        description=(
            "Move LLM trace data between systems: pull stored traces from a "
            "provider into a local JSONL file, then push them to metergraph. "
            "Learn more: https://www.metergraph.dev/"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    pull_parser = subparsers.add_parser(
        "pull", help="Pull trace data from a provider into a local JSONL file"
    )
    pull_subparsers = pull_parser.add_subparsers(dest="provider", required=True)

    pull_openai_parser = pull_subparsers.add_parser("openai")
    pull_openai_parser.add_argument("-n", "--count", type=int, default=10)
    pull_openai_parser.add_argument("--output", default="./traces.jsonl")
    pull_openai_parser.add_argument("--stdout", action="store_true")
    pull_openai_parser.add_argument("--route", default="openai/backfill")
    pull_openai_parser.add_argument("--include-content", action="store_true")
    pull_openai_parser.add_argument("--env-file", default=".env")

    pull_anthropic_parser = pull_subparsers.add_parser("anthropic")
    pull_anthropic_parser.add_argument("-n", "--count", type=int, default=10)
    pull_anthropic_parser.add_argument("--output", default="./traces.jsonl")
    pull_anthropic_parser.add_argument("--env-file", default=".env")

    pull_langfuse_parser = pull_subparsers.add_parser(
        "langfuse",
        description=(
            "Pull Langfuse observations that record an LLM call into a local "
            "JSONL file shaped for metergraph's ingest API: every GENERATION, "
            "and any EMBEDDING, AGENT, TOOL, CHAIN, RETRIEVER, EVALUATOR or "
            "GUARDRAIL observation that names a model and carries usage or a "
            "cost. Structural spans, events and scores are not imported. "
            "Requires Langfuse Cloud or self-hosted v4+ (the v2 Observations "
            "API). With no selector, --since or --until, imports the latest "
            "--count observations overall. Rate limits (HTTP 429) and gateway "
            "errors are retried after Langfuse's Retry-After, or with jittered "
            "backoff, for up to 15 minutes of waiting per pull; a failed pull "
            "resumes from its last completed page when run again. Input and output "
            "content stays in Langfuse by default; pass --include-content to "
            "copy it into the output file."
        ),
        help=(
            "Pull LLM call records (generations, embeddings and other "
            "cost-bearing observations) from Langfuse (v2 Observations API, "
            "Cloud/self-hosted v4+)"
        ),
    )
    pull_langfuse_parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=100,
        help=(
            "Maximum number of observations to import (never a count of "
            "distinct traces). (default: 100)"
        ),
    )
    pull_langfuse_parser.add_argument(
        "--since",
        default=None,
        help=(
            "Only import observations at or after this ISO 8601 timestamp "
            "(Langfuse fromStartTime, inclusive). (default: no lower bound)"
        ),
    )
    pull_langfuse_parser.add_argument(
        "--until",
        default=None,
        help=(
            "Only import observations before this ISO 8601 timestamp "
            "(Langfuse toStartTime, exclusive). (default: the time this "
            "command started running, captured once for the whole pull)"
        ),
    )
    pull_langfuse_parser.add_argument(
        "--trace-name",
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "Only import observations whose trace name is NAME. Repeatable: "
            "multiple --trace-name values are OR'd together (any match). "
            "Combines with --tag/--environment/--since/--until using AND. "
            "(default: no filter, all trace names)"
        ),
    )
    pull_langfuse_parser.add_argument(
        "--tag",
        action="append",
        default=None,
        metavar="TAG",
        help=(
            "Only import observations whose trace has tag TAG. Repeatable: "
            "multiple --tag values require ALL given tags to be present "
            "(AND). Combines with --trace-name/--environment/--since/--until "
            "using AND. Only matches tags that already exist on the data; "
            'omitting --tag means no tag filter, not "untagged only". '
            "(default: no filter, all tags)"
        ),
    )
    pull_langfuse_parser.add_argument(
        "--environment",
        default=None,
        help="Filter to a single Langfuse environment value. (default: no filter, all environments)",
    )
    _add_langfuse_attribution_selectors(pull_langfuse_parser)
    pull_langfuse_parser.add_argument(
        "--source-scope",
        default=None,
        help=(
            "Import scope the rows carry, which the server deduplicates on "
            "together with the observation id. Pass the --source-scope you give "
            "sync langfuse so a pull and a sync of the same project never store "
            "an observation twice. (default: derived from the host and public "
            "key, the same on every pull of a project)"
        ),
    )
    pull_langfuse_parser.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "Start over and keep no checkpoint. By default each completed page is "
            "kept in OUTPUT.partial and the next page's cursor in OUTPUT.resume.json, "
            "so after a failure (a rate limit that outlasts the retries, a network "
            "error) the same command resumes where it stopped. Both files are removed "
            "once the pull completes."
        ),
    )
    pull_content = pull_langfuse_parser.add_mutually_exclusive_group()
    pull_content.add_argument(
        "--include-content",
        dest="include_content",
        action="store_true",
        default=False,
        help="Copy observation input and output into the output file.",
    )
    pull_content.add_argument(
        "--exclude-content",
        dest="include_content",
        action="store_false",
        help=(
            "Leave observation input and output in Langfuse: the rows carry "
            "usage, cost, timing and attribution only, marked content_opted_in "
            "false. (default)"
        ),
    )
    pull_langfuse_parser.add_argument(
        "--route",
        default=None,
        help=(
            "Override the metergraph route field for every imported row. "
            "(default: the Langfuse trace name, or the generation's own "
            "name if the trace has none). Not a selector: see --trace-name "
            "for filtering which observations are pulled."
        ),
    )
    pull_langfuse_parser.add_argument(
        "--base-url",
        default=None,
        help="Langfuse API base URL. (default: $LANGFUSE_BASE_URL if set, else Langfuse Cloud)",
    )
    pull_langfuse_parser.add_argument(
        "--output",
        default="./traces.jsonl",
        help="Path to write the resulting JSONL file. (default: ./traces.jsonl)",
    )
    pull_langfuse_parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to a .env file to load credentials from. (default: .env)",
    )

    pull_braintrust_parser = pull_subparsers.add_parser(
        "braintrust",
        description=(
            "Pull Braintrust LLM spans (span_attributes.type = 'llm') from one "
            "or more projects into a local JSONL file shaped for metergraph's "
            "ingest API. Reads Braintrust's POST /btql query endpoint. Only LLM "
            "spans are imported: task/tool/function/eval spans, and scores/"
            "evals, are never imported. WARNING: span input/output content is "
            "transferred from Braintrust into the local output file, and from "
            "there into metergraph via `push`, with no opt-in gate."
        ),
        help=(
            "Pull LLM spans from Braintrust project logs (POST /btql); no "
            "scores/evals, no non-LLM spans"
        ),
    )
    pull_braintrust_parser.add_argument(
        "--project",
        action="append",
        required=True,
        metavar="PROJECT",
        help=(
            "Braintrust project to read logs from, by name or by project id "
            "(both are accepted). Repeatable: multiple --project values are "
            "queried together. Required."
        ),
    )
    pull_braintrust_parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=100,
        help=(
            "Maximum number of LLM spans to import (never a count of distinct "
            "traces). (default: 100)"
        ),
    )
    pull_braintrust_parser.add_argument(
        "--since",
        default=None,
        help=(
            "Only import spans created at or after this ISO 8601 timestamp "
            "(inclusive). Recommended: Braintrust warns that a project_logs "
            "query without a lower time bound scans the whole project history. "
            "(default: no lower bound)"
        ),
    )
    pull_braintrust_parser.add_argument(
        "--until",
        default=None,
        help=(
            "Only import spans created before this ISO 8601 timestamp "
            "(exclusive). (default: the time this command started running, "
            "captured once for the whole pull)"
        ),
    )
    pull_braintrust_parser.add_argument(
        "--route",
        default=None,
        help=(
            "Override the metergraph route field for every imported row. "
            "(default: the LLM span's own name, else braintrust/backfill) Not "
            "a selector — see --project for choosing what is pulled."
        ),
    )
    pull_braintrust_parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "Braintrust API base URL. (default: $BRAINTRUST_BASE_URL if set, "
            "else the US data plane; the EU data plane is "
            "https://api-eu.braintrust.dev)"
        ),
    )
    pull_braintrust_parser.add_argument(
        "--output",
        default="./traces.jsonl",
        help="Path to write the resulting JSONL file. (default: ./traces.jsonl)",
    )
    pull_braintrust_parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to a .env file to load credentials from. (default: .env)",
    )

    pull_langsmith_parser = pull_subparsers.add_parser(
        "langsmith",
        description=(
            "Pull LangSmith LLM runs (run_type = 'llm') from one or more "
            "projects into a local JSONL file shaped for metergraph's ingest "
            "API. Reads LangSmith's POST /runs/query endpoint. Only LLM runs "
            "are imported: chain/tool/retriever/prompt runs and feedback are "
            "never imported. WARNING: run inputs/outputs are transferred from "
            "LangSmith into the local output file, and from there into "
            "metergraph via `push`, with no opt-in gate."
        ),
        help=(
            "Pull LLM runs from LangSmith projects (POST /runs/query); no "
            "feedback, no non-LLM runs"
        ),
    )
    pull_langsmith_parser.add_argument(
        "--project", action="append", required=True, metavar="PROJECT",
        help=(
            "LangSmith project to read runs from, by name or by project id "
            "(both are accepted). Repeatable: projects are queried together. "
            "Required."
        ),
    )
    pull_langsmith_parser.add_argument(
        "-n", "--count", type=int, default=100,
        help=(
            "Maximum number of LLM runs to import (never a count of distinct "
            "traces). (default: 100)"
        ),
    )
    pull_langsmith_parser.add_argument(
        "--since", default=None,
        help=(
            "Only import runs that started at or after this ISO 8601 "
            "timestamp (inclusive). (default: no lower bound)"
        ),
    )
    pull_langsmith_parser.add_argument(
        "--until", default=None,
        help=(
            "Only import runs that started before this ISO 8601 timestamp "
            "(exclusive). (default: the time this command started running, "
            "captured once for the whole pull)"
        ),
    )
    pull_langsmith_parser.add_argument(
        "--name", action="append", default=None, metavar="RUN_NAME",
        help="Only import runs with this name. Repeatable; multiple values are OR'd.",
    )
    pull_langsmith_parser.add_argument(
        "--tag", action="append", default=None, metavar="TAG",
        help="Only import runs carrying this tag. Repeatable; all tags must be present (AND).",
    )
    pull_langsmith_parser.add_argument(
        "--route", default=None,
        help=(
            "Override the metergraph route field for every imported row. "
            "(default: the run's own name, else langsmith/backfill) Not a "
            "selector — see --name, --tag and --project for choosing what is pulled."
        ),
    )
    pull_langsmith_parser.add_argument(
        "--base-url", default=None,
        help=(
            "LangSmith API base URL. (default: $LANGSMITH_ENDPOINT or "
            f"$LANGSMITH_BASE_URL if set, else {DEFAULT_LANGSMITH_URL}; the EU "
            "host is https://eu.api.smith.langchain.com)"
        ),
    )
    pull_langsmith_parser.add_argument(
        "--output", default="./traces.jsonl",
        help="Path to write the resulting JSONL file. (default: ./traces.jsonl)",
    )
    pull_langsmith_parser.add_argument(
        "--env-file", default=".env",
        help="Path to a .env file to load credentials from. (default: .env)",
    )

    pull_phoenix_parser = pull_subparsers.add_parser(
        "phoenix",
        description=(
            "Pull Arize Phoenix LLM spans (OpenInference span_kind = LLM) from "
            "one or more projects into a local JSONL file shaped for "
            "metergraph's ingest API. Reads Phoenix's "
            "GET /v1/projects/{project}/spans endpoint. Only LLM spans are "
            "imported: CHAIN/TOOL/RETRIEVER/AGENT spans, annotations and evals "
            "are never imported. WARNING: span input/output content is "
            "transferred from Phoenix into the local output file, and from "
            "there into metergraph via `push`, with no opt-in gate."
        ),
        help=(
            "Pull LLM spans from Arize Phoenix projects "
            "(GET /v1/projects/{project}/spans); no annotations, no non-LLM spans"
        ),
    )
    pull_phoenix_parser.add_argument(
        "--project",
        action="append",
        required=True,
        metavar="PROJECT",
        help=(
            "Phoenix project to read spans from, by name or by project id "
            "(both are accepted). Repeatable: projects are read in order and "
            "share one --count cap. Required."
        ),
    )
    pull_phoenix_parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=100,
        help=(
            "Maximum number of LLM spans to import (never a count of distinct "
            "traces). (default: 100)"
        ),
    )
    pull_phoenix_parser.add_argument(
        "--since",
        default=None,
        help=(
            "Only import spans that started at or after this ISO 8601 "
            "timestamp (inclusive). (default: no lower bound)"
        ),
    )
    pull_phoenix_parser.add_argument(
        "--until",
        default=None,
        help=(
            "Only import spans that started before this ISO 8601 timestamp "
            "(exclusive). (default: the time this command started running, "
            "captured once for the whole pull)"
        ),
    )
    pull_phoenix_parser.add_argument(
        "--name",
        action="append",
        default=None,
        metavar="SPAN_NAME",
        help=(
            "Only import spans with this name. Repeatable; multiple values are "
            "OR'd. (default: every LLM span)"
        ),
    )
    pull_phoenix_parser.add_argument(
        "--route",
        default=None,
        help=(
            "Override the metergraph route field for every imported row. "
            "(default: the span's metergraph.route or gen_ai.operation.name "
            "attribute, else its own name, else phoenix/backfill) Not a "
            "selector — see --name and --project for choosing what is pulled."
        ),
    )
    pull_phoenix_parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "Phoenix server base URL. (default: $PHOENIX_BASE_URL if set, else "
            f"{DEFAULT_PHOENIX_URL})"
        ),
    )
    pull_phoenix_parser.add_argument(
        "--output",
        default="./traces.jsonl",
        help="Path to write the resulting JSONL file. (default: ./traces.jsonl)",
    )
    pull_phoenix_parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to a .env file to load settings from. (default: .env)",
    )

    sync_parser = subparsers.add_parser(
        "sync",
        help="Pull trace data from a provider and push it to metergraph in one step",
    )
    sync_subparsers = sync_parser.add_subparsers(dest="provider", required=True)
    sync_openai_parser = sync_subparsers.add_parser("openai")
    sync_openai_parser.add_argument("-n", "--count", type=int, default=10)
    sync_openai_parser.add_argument("--output", default="./traces.jsonl")
    sync_openai_parser.add_argument("--stdout", action="store_true")
    sync_openai_parser.add_argument("--route", default="openai/backfill")
    sync_openai_parser.add_argument("--include-content", action="store_true")
    sync_openai_parser.add_argument("--env-file", default=".env")

    sync_portkey_parser = sync_subparsers.add_parser(
        "portkey",
        description=(
            "Sync Portkey LLM traces to metergraph in one of two modes.\n"
            "\n"
            "MANUAL MODE (an EXPORT_FILE is given): convert a local Portkey "
            "JSONL log export into metergraph-native JSONL and upload it. "
            "Requires a Portkey subscription with log export enabled -- "
            "download the export from Portkey yourself first; manual mode "
            "never contacts Portkey. With no --output, a private temporary "
            "converted file is used and removed after upload; with --output, "
            "the converted file is kept, including if the upload fails.\n"
            "\n"
            "API CRON MODE (no EXPORT_FILE): pull a fixed logical time window "
            "from the Portkey Logs Export API and push it to metergraph, with "
            "acquire/resume/complete coordinated entirely by the metergraph "
            "import-sync server -- safe to run from cron and idempotent, with "
            "no local checkpoint files. Requires PORTKEY_API_KEY (secret) -- a "
            "Portkey key with the logs.export scope; Logs Export is currently an "
            "Enterprise-plan-only feature -- and METERGRAPH_APP_TOKEN (secret) in "
            "the env / --env-file, plus a "
            "workspace via --source-scope or $PORTKEY_WORKSPACE. Optional env: "
            "$PORTKEY_BASE_URL (default the Portkey public API), "
            "$METERGRAPH_INGEST_URL (default the metergraph ingest host). "
            "--initial-since seeds only the first run; --max-window-seconds "
            "caps the window at 3600. One Portkey workspace per metergraph app "
            "(MVP). A 'busy' lease or a 'caught up' server exit 0 as clean "
            "no-ops. Scheduled imports omit request and response content unless "
            "--include-content is explicitly passed."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help=(
            "Sync Portkey traces to metergraph: manual (local EXPORT_FILE) "
            "or API cron mode (no EXPORT_FILE, pulls from Portkey)"
        ),
    )
    sync_portkey_parser.add_argument(
        "export_file",
        metavar="EXPORT_FILE",
        nargs="?",
        default=None,
        help=(
            "Path to a Portkey JSONL log export already downloaded from "
            "Portkey (manual mode). Omit to use Portkey API cron mode."
        ),
    )
    sync_portkey_parser.add_argument(
        "--source-scope",
        default=None,
        help=(
            "Portkey workspace identifier for API cron mode (falls back to "
            "$PORTKEY_WORKSPACE). This is the stable workspace id, not a "
            "secret. One workspace per metergraph app (MVP)."
        ),
    )
    sync_portkey_parser.add_argument(
        "--initial-since",
        default=None,
        help=(
            "Aware ISO 8601 timestamp seeding the first sync window (API "
            "mode). Required only on the very first run; the server ignores "
            "it once state exists, so cron may pass it every run."
        ),
    )
    sync_portkey_parser.add_argument(
        "--max-window-seconds",
        type=int,
        default=None,
        help=(
            "Maximum logical window length in seconds (API mode, 1-3600). "
            "(default: 3600)"
        ),
    )
    sync_portkey_parser.add_argument(
        "--output",
        default=None,
        help=(
            "Path to write the converted metergraph-native JSONL (manual "
            "mode only). (default: a private temporary file, removed after "
            "upload)"
        ),
    )
    sync_portkey_parser.add_argument(
        "--env-file",
        default=".env",
        help=(
            "Path to a .env file to load credentials from: METERGRAPH_APP_TOKEN "
            "(both modes) and PORTKEY_API_KEY (API mode). (default: .env)"
        ),
    )
    sync_portkey_parser.add_argument(
        "--include-content",
        action="store_true",
        help="Include request and response content in the upload.",
    )

    # --- sync langfuse / braintrust / phoenix: server-coordinated cron mode ---
    # One shape for the three cursor-paged providers. The server picks the
    # window and holds the lease, so these take no --since/--until/--count: a
    # run imports exactly one server-issued window and advances the checkpoint
    # only when every row of it uploads.
    sync_langfuse_parser = sync_subparsers.add_parser(
        "langfuse",
        description=(
            "Sync Langfuse LLM call records (every GENERATION, and any other "
            "observation that names a model and carries usage or a cost) to "
            "metergraph in server-"
            "coordinated cron mode: pull one logical time window (at most one "
            "hour) from the Langfuse Observations API and push it, with "
            "acquire/resume/complete owned by the metergraph import-sync "
            "server. Safe to run from cron, idempotent, no local checkpoint "
            "files. Requires LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and "
            "METERGRAPH_APP_TOKEN. --source-scope names this sync stream on the "
            "metergraph side and is required: the checkpoint is keyed on it. "
            "--initial-since seeds only the "
            "first run. Observation input and output are uploaded only with "
            "--include-content; without it the rows carry usage, cost, timing "
            "and attribution only. After each successful run, a deletion check "
            "removes the calls whose Langfuse observation was deleted (see "
            "--deletion-check)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="Sync Langfuse LLM call records to metergraph (server-coordinated cron mode)",
    )
    _add_sync_common(sync_langfuse_parser, scope_help=(
        "Name of this sync stream on the metergraph side, e.g. the Langfuse "
        "project name. Required. The checkpoint is keyed on it, so keep it "
        "stable across key rotation, and give each selector set (a different "
        "--tag or --trace-name) its own scope."
    ))
    sync_langfuse_parser.add_argument(
        "--trace-name", action="append", default=None, metavar="TRACE_NAME",
        help="Only sync observations whose trace has this name. Repeatable (OR).",
    )
    sync_langfuse_parser.add_argument(
        "--tag", action="append", default=None, metavar="TAG",
        help="Only sync observations whose trace carries this tag. Repeatable (AND).",
    )
    sync_langfuse_parser.add_argument(
        "--environment", default=None,
        help="Only sync observations from this Langfuse environment.",
    )
    _add_langfuse_attribution_selectors(sync_langfuse_parser)
    sync_langfuse_parser.add_argument(
        "--deletion-check", choices=("auto", "now", "off"), default="auto",
        help=(
            "Remove calls whose Langfuse observation was deleted. metergraph "
            "hands out this scope's imported calls from the last 30 days a "
            "slice at a time; the relay asks Langfuse which still exist, and "
            "metergraph deletes the rest. Nothing is deleted when the key now "
            "reads another Langfuse project, or when more than half of a slice "
            "of 20 or more is missing at once. auto: a pass every 6 hours, "
            "continued over later runs. now: start a pass on this run, e.g. "
            "after a privacy deletion. off: skip it. (default: auto)"
        ),
    )
    sync_langfuse_parser.add_argument(
        "--base-url", default=None,
        help=(
            "Langfuse API base URL. (default: $LANGFUSE_BASE_URL if set, else "
            f"{DEFAULT_LANGFUSE_HOST})"
        ),
    )

    sync_braintrust_parser = sync_subparsers.add_parser(
        "braintrust",
        description=(
            "Sync Braintrust LLM spans (span_attributes.type = 'llm') to "
            "metergraph in server-coordinated cron mode: pull one logical time "
            "window (at most one hour) from POST /btql and push it, with "
            "acquire/resume/complete owned by the metergraph import-sync "
            "server. Safe to run from cron, idempotent, no local checkpoint "
            "files. Requires BRAINTRUST_API_KEY and METERGRAPH_APP_TOKEN. "
            "--source-scope is required and keys the checkpoint. --initial-since "
            "seeds only the first run. Span content is uploaded with no opt-out."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="Sync Braintrust LLM spans to metergraph (server-coordinated cron mode)",
    )
    _add_sync_common(sync_braintrust_parser, scope_help=(
        "Name of this sync stream on the metergraph side, e.g. the Braintrust "
        "project name. Required. The checkpoint is keyed on it, so keep it "
        "stable when projects are added or renamed."
    ))
    sync_braintrust_parser.add_argument(
        "--project", action="append", required=True, metavar="PROJECT",
        help="Braintrust project, by name or id. Repeatable. Required.",
    )
    sync_braintrust_parser.add_argument(
        "--base-url", default=None,
        help=(
            "Braintrust API base URL. (default: $BRAINTRUST_BASE_URL if set, "
            "else the US data plane)"
        ),
    )

    sync_phoenix_parser = sync_subparsers.add_parser(
        "phoenix",
        description=(
            "Sync Arize Phoenix LLM spans (span_kind = LLM) to metergraph in "
            "server-coordinated cron mode: pull one logical time window (at "
            "most one hour) from GET /v1/projects/{project}/spans and push it, "
            "with acquire/resume/complete owned by the metergraph import-sync "
            "server. Safe to run from cron, idempotent, no local checkpoint "
            "files. Requires METERGRAPH_APP_TOKEN; a local Phoenix needs no "
            "credential. --source-scope is required and keys the checkpoint. "
            "--initial-since seeds only the first run. Span content is "
            "uploaded with no opt-out."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="Sync Phoenix LLM spans to metergraph (server-coordinated cron mode)",
    )
    _add_sync_common(sync_phoenix_parser, scope_help=(
        "Name of this sync stream on the metergraph side, e.g. the Phoenix "
        "project name. Required. The checkpoint is keyed on it, so keep it "
        "stable, and give each --name selector set its own scope."
    ))
    sync_phoenix_parser.add_argument(
        "--project", action="append", required=True, metavar="PROJECT",
        help="Phoenix project, by name or id. Repeatable. Required.",
    )
    sync_phoenix_parser.add_argument(
        "--name", action="append", default=None, metavar="SPAN_NAME",
        help="Only sync spans with this name. Repeatable (OR).",
    )
    sync_phoenix_parser.add_argument(
        "--base-url", default=None,
        help=(
            "Phoenix server base URL. (default: $PHOENIX_BASE_URL if set, else "
            f"{DEFAULT_PHOENIX_URL})"
        ),
    )

    sync_langsmith_parser = sync_subparsers.add_parser(
        "langsmith",
        description=(
            "Sync LangSmith LLM runs (run_type = 'llm') to metergraph in "
            "server-coordinated cron mode: pull one logical time window (at "
            "most one hour) from POST /runs/query and push it, with "
            "acquire/resume/complete owned by the metergraph import-sync "
            "server. Safe to run from cron, idempotent, no local checkpoint "
            "files. Requires LANGSMITH_API_KEY and METERGRAPH_APP_TOKEN. "
            "--source-scope is required and keys the checkpoint. "
            "--initial-since seeds only the first run. Run content is "
            "uploaded with no opt-out."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="Sync LangSmith LLM runs to metergraph (server-coordinated cron mode)",
    )
    _add_sync_common(sync_langsmith_parser, scope_help=(
        "Name of this sync stream on the metergraph side, e.g. the LangSmith "
        "project name. Required. The checkpoint is keyed on it, so keep it "
        "stable, and give each --name or --tag selector set its own scope."
    ))
    sync_langsmith_parser.add_argument(
        "--project", action="append", required=True, metavar="PROJECT",
        help="LangSmith project, by name or id. Repeatable. Required.",
    )
    sync_langsmith_parser.add_argument(
        "--name", action="append", default=None, metavar="RUN_NAME",
        help="Only sync runs with this name. Repeatable (OR).",
    )
    sync_langsmith_parser.add_argument(
        "--tag", action="append", default=None, metavar="TAG",
        help="Only sync runs carrying this tag. Repeatable (AND).",
    )
    sync_langsmith_parser.add_argument(
        "--base-url", default=None,
        help=(
            "LangSmith API base URL. (default: $LANGSMITH_ENDPOINT or "
            f"$LANGSMITH_BASE_URL if set, else {DEFAULT_LANGSMITH_URL})"
        ),
    )

    demo_parser = subparsers.add_parser(
        "demo", help="Run 1-2 demo conversations with store=True"
    )
    demo_subparsers = demo_parser.add_subparsers(dest="provider", required=True)
    demo_openai_parser = demo_subparsers.add_parser("openai")
    demo_openai_parser.add_argument("--model", default="gpt-4o-mini")
    demo_openai_parser.add_argument("--env-file", default=".env")

    push_parser = subparsers.add_parser(
        "push", help="Push a local JSONL file of traces to metergraph"
    )
    push_parser.add_argument("file")
    push_parser.add_argument("--env-file", default=".env")

    filter_parser = subparsers.add_parser('filter', help='Filter normalized JSONL using caller-supplied exclusion rules; no network')
    filter_parser.add_argument('file')
    filter_parser.add_argument('--rules', required=True, help='Version 1 exclusion policy JSON file')
    filter_parser.add_argument('--output', required=True)
    filter_parser.add_argument('--preview', action='store_true', help='Report matches but retain every record in output')

    return parser


def _add_langfuse_attribution_selectors(parser: argparse.ArgumentParser) -> None:
    """--user-id, --session-id and --metadata, shared by pull and sync langfuse."""
    parser.add_argument(
        "--user-id", default=None, metavar="USER_ID",
        help="Only import observations whose trace has this Langfuse user id.",
    )
    parser.add_argument(
        "--session-id", default=None, metavar="SESSION_ID",
        help="Only import observations in this Langfuse session.",
    )
    parser.add_argument(
        "--metadata", action="append", default=None, metavar="KEY=VALUE",
        help=(
            "Only import observations whose metadata has KEY equal to VALUE. "
            "Repeatable: every pair must match (AND)."
        ),
    )


def _langfuse_metadata_selectors(values: list[str] | None) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for value in values or ():
        key, separator, text = value.partition("=")
        if not separator or not key.strip():
            raise ConfigError(
                f"--metadata expects KEY=VALUE, got {value!r}."
            )
        pairs.append((key.strip(), text))
    return pairs


def _add_sync_common(parser: argparse.ArgumentParser, *, scope_help: str) -> None:
    """Flags shared by the server-coordinated sync commands."""
    parser.add_argument("--source-scope", default=None, help=scope_help)
    parser.add_argument(
        "--initial-since",
        default=None,
        help=(
            "Aware ISO 8601 timestamp seeding the first sync window. Required "
            "only on the very first run; the server ignores it once state "
            "exists, so cron may pass it every run."
        ),
    )
    parser.add_argument(
        "--max-window-seconds",
        type=int,
        default=None,
        help="Maximum logical window length in seconds (1-3600). (default: 3600)",
    )
    parser.add_argument(
        "--route",
        default=None,
        help="Override the metergraph route field for every synced row.",
    )
    parser.add_argument(
        "--allow-skipped",
        action="store_true",
        help=(
            "Complete a window even if the provider skipped rows it could not "
            "normalize. By default such a window is left pending, because a "
            "skipped row cannot be recovered once the checkpoint advances."
        ),
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to a .env file to load credentials from. (default: .env)",
    )
    parser.add_argument(
        "--include-content",
        action="store_true",
        help="Explicitly opt this scheduled import into prompt and completion content.",
    )


def _config_error(exc: ConfigError) -> int:
    print(f"Error: {exc}", file=sys.stderr)
    return 1


def _os_error(exc: OSError | UnicodeDecodeError) -> int:
    print(f"Error: {exc}", file=sys.stderr)
    return 1


def _not_implemented(provider: str) -> int:
    print(
        f"Error: pulling from {provider} is not implemented in this version.",
        file=sys.stderr,
    )
    return 1


def _resolve_langfuse_credentials(args: argparse.Namespace) -> tuple[str, str]:
    # Load the selected --env-file unconditionally, even when CLI credential
    # flags are given below and its own credentials go unused — other
    # settings (e.g. LANGFUSE_BASE_URL) may still live only in that file, not
    # the real process environment, and must still resolve.
    load_dotenv(args.env_file, override=True)
    creds = require_credentials("langfuse", args.env_file)
    return creds["LANGFUSE_PUBLIC_KEY"], creds["LANGFUSE_SECRET_KEY"]


def _resolve_braintrust_credential(args: argparse.Namespace) -> str:
    # Load the selected --env-file unconditionally, even when --braintrust-api-key
    # is given and the file's own credential goes unused — other settings (e.g.
    # BRAINTRUST_BASE_URL) may live only in that file, not the real process
    # environment, and must still resolve.
    load_dotenv(args.env_file, override=True)
    return require_credentials("braintrust", args.env_file)["BRAINTRUST_API_KEY"]


def _cleanup_temp_file(tmp_path: str) -> None:
    try:
        os.remove(tmp_path)
    except OSError:
        pass


def _resolve_langsmith_credential(args: argparse.Namespace) -> str:
    # Load the selected --env-file unconditionally, even when the flag is
    # given, so optional settings such as LANGSMITH_ENDPOINT are read too.
    load_dotenv(args.env_file, override=True)
    return require_credentials("langsmith", args.env_file)["LANGSMITH_API_KEY"]


def _langsmith_base_url(args: argparse.Namespace) -> str:
    # The LangSmith SDK's own variable is LANGSMITH_ENDPOINT; LANGSMITH_BASE_URL
    # matches the relay's naming for the other providers.
    return (
        args.base_url
        or os.environ.get("LANGSMITH_ENDPOINT")
        or os.environ.get("LANGSMITH_BASE_URL")
        or DEFAULT_LANGSMITH_URL
    )


def _run_sync_portkey(args: argparse.Namespace) -> int:
    # A local EXPORT_FILE selects manual mode, which never contacts Portkey, so the
    # API-cron-only flags have no effect here. Reject them up front (before touching
    # credentials) instead of silently ignoring config the caller clearly intended.
    api_only = [
        flag
        for flag, given in (
            ("--source-scope", args.source_scope is not None),
            ("--initial-since", args.initial_since is not None),
            ("--max-window-seconds", args.max_window_seconds is not None),
        )
        if given
    ]
    if api_only:
        print(
            f"Error: {', '.join(api_only)} "
            f"{'is' if len(api_only) == 1 else 'are'} only valid in Portkey API cron "
            "mode (omit EXPORT_FILE); they have no effect in manual mode.",
            file=sys.stderr,
        )
        return 1
    try:
        push_creds = require_credentials("push", args.env_file)
    except ConfigError as exc:
        return _config_error(exc)

    try:
        if args.output:
            tmp_dir = os.path.dirname(args.output) or "."
            fd, tmp_path = tempfile.mkstemp(
                dir=tmp_dir, prefix=".portkey-sync-", suffix=".tmp"
            )
        else:
            fd, tmp_path = tempfile.mkstemp(prefix="portkey-sync-", suffix=".jsonl")
        os.close(fd)
    except OSError as exc:
        return _os_error(exc)

    try:
        converted, skipped = convert_portkey_export(args.export_file, tmp_path)
        if not args.include_content:
            _make_content_blind(tmp_path)
    except (OSError, UnicodeDecodeError) as exc:
        _cleanup_temp_file(tmp_path)
        return _os_error(exc)

    if args.output:
        try:
            os.replace(tmp_path, args.output)
        except OSError as exc:
            _cleanup_temp_file(tmp_path)
            return _os_error(exc)
        working_path = args.output
    else:
        working_path = tmp_path

    if converted == 0:
        print(f"Converted 0 row(s), skipped {skipped}, pushed 0 row(s), 0 failed.")
        if not args.output:
            _cleanup_temp_file(working_path)
        return 0

    base_url = os.environ.get("METERGRAPH_INGEST_URL")
    try:
        succeeded, failed = push_file(
            working_path, push_creds["METERGRAPH_APP_TOKEN"], base_url=base_url
        )
    except OSError as exc:
        return _os_error(exc)
    finally:
        if not args.output:
            _cleanup_temp_file(working_path)

    print(
        f"Converted {converted} row(s), skipped {skipped}, "
        f"pushed {succeeded} row(s), {failed} failed."
    )
    return 1 if failed else 0


def _validate_initial_since(value: str) -> None:
    # Local, best-effort guard: the window contract requires an aware ISO 8601
    # timestamp. The server is the authority on whether initial_since is needed
    # at all (only on first-run state), so we validate the format when given but
    # never require it here. Not a secret, so echoing the bad value is safe.
    try:
        parsed = datetime.fromisoformat(normalize_utc_designator(value))
    except ValueError as exc:
        raise ConfigError(
            f"--initial-since must be an ISO 8601 timestamp, got {value!r}: {exc}"
        ) from exc
    if parsed.tzinfo is None:
        raise ConfigError(
            f"--initial-since must be timezone-aware (include an offset such as "
            f"+00:00), got naive value {value!r}."
        )


def _run_sync_portkey_api(args: argparse.Namespace) -> int:
    if args.output is not None:
        print(
            "Error: --output is only valid with a local EXPORT_FILE (manual mode).",
            file=sys.stderr,
        )
        return 1
    try:
        portkey_creds = require_credentials("portkey", args.env_file)
        push_creds = require_credentials("push", args.env_file)
    except ConfigError as exc:
        return _config_error(exc)
    # require_credentials() has now loaded the env file; non-secret config can be read.
    source_scope = args.source_scope or os.environ.get("PORTKEY_WORKSPACE")
    if not source_scope:
        return _config_error(
            ConfigError(
                "source scope not set. Pass --source-scope or set PORTKEY_WORKSPACE "
                "(the Portkey workspace id; not a secret)."
            )
        )
    if args.initial_since is not None:
        try:
            _validate_initial_since(args.initial_since)
        except ConfigError as exc:
            return _config_error(exc)
    max_window = args.max_window_seconds if args.max_window_seconds is not None else 3600
    if max_window <= 0 or max_window > 3600:
        return _config_error(
            ConfigError("--max-window-seconds must be between 1 and 3600.")
        )
    ingest_base = os.environ.get("METERGRAPH_INGEST_URL")
    portkey_base = os.environ.get("PORTKEY_BASE_URL")
    mg_client = MeterGraphSyncClient(
        ingest_base or DEFAULT_INGEST_URL, push_creds["METERGRAPH_APP_TOKEN"]
    )
    pk_kwargs = {"workspace": source_scope}
    if portkey_base:
        pk_kwargs["base_url"] = portkey_base
    pk_client = PortkeyExportClient(portkey_creds["PORTKEY_API_KEY"], **pk_kwargs)
    try:
        outcome = run_portkey_sync(
            mg_client=mg_client,
            pk_client=pk_client,
            source_scope=source_scope,
            initial_since=args.initial_since,
            max_window_seconds=max_window,
            push_token=push_creds["METERGRAPH_APP_TOKEN"],
            ingest_base_url=ingest_base,
            content_opted_in=args.include_content,
        )
    except (MeterGraphSyncError, PortkeyExportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    _print_outcome(outcome)
    return outcome.exit_code


def _run_pull_langfuse(args: argparse.Namespace) -> int:
    try:
        public_key, secret_key = _resolve_langfuse_credentials(args)
    except ConfigError as exc:
        return _config_error(exc)
    base_url = (
        args.base_url or os.environ.get("LANGFUSE_BASE_URL") or DEFAULT_LANGFUSE_HOST
    )
    resume = not args.no_resume
    if not resume:
        # Starting over: an abandoned checkpoint must not be resumed later.
        clear_resume_checkpoint(args.output)
    # None: now, or the end a matching checkpoint started with.
    until = args.until
    try:
        metadata = _langfuse_metadata_selectors(args.metadata)
    except ConfigError as exc:
        return _config_error(exc)
    try:
        imported, skipped = pull_langfuse(
            base_url=base_url,
            public_key=public_key,
            secret_key=secret_key,
            count=args.count,
            since=args.since,
            until=until,
            trace_names=args.trace_name or [],
            tags=args.tag or [],
            environment=args.environment,
            route=args.route,
            output_path=args.output,
            user_id=args.user_id,
            session_id=args.session_id,
            metadata=metadata,
            include_content=args.include_content,
            source_scope=(args.source_scope or "").strip() or None,
            resume=resume,
        )
    except (LangfuseAPIError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if resume and os.path.exists(f"{args.output}.resume.json"):
            print(
                "The pages pulled so far are kept: run the same command again to "
                "resume after the last completed page, or pass --no-resume to start over.",
                file=sys.stderr,
            )
        return 1
    print(f"Imported {imported} observation(s), skipped {skipped}, to {args.output}")
    return 0


def _run_pull_braintrust(args: argparse.Namespace) -> int:
    try:
        api_key = _resolve_braintrust_credential(args)
    except ConfigError as exc:
        return _config_error(exc)
    base_url = (
        args.base_url
        or os.environ.get("BRAINTRUST_BASE_URL")
        or DEFAULT_BRAINTRUST_URL
    )
    until = args.until or datetime.now(timezone.utc).isoformat()
    try:
        imported, skipped = pull_braintrust(
            base_url=base_url,
            api_key=api_key,
            projects=args.project,
            count=args.count,
            since=args.since,
            until=until,
            route=args.route,
            output_path=args.output,
        )
    except (BraintrustAPIError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Imported {imported} span(s), skipped {skipped}, to {args.output}")
    return 0


def _sync_window_settings(args: argparse.Namespace) -> tuple[int, str | None]:
    """Validate the shared sync flags; returns (max_window_seconds, initial_since)."""
    if args.initial_since is not None:
        _validate_initial_since(args.initial_since)
    max_window = args.max_window_seconds if args.max_window_seconds is not None else 3600
    if max_window <= 0 or max_window > 3600:
        raise ConfigError("--max-window-seconds must be between 1 and 3600.")
    return max_window, args.initial_since


def _run_sync_pull(args: argparse.Namespace, *, source: str, source_scope: str,
                   pull_window, provider_errors: tuple[type[Exception], ...],
                   push_token: str) -> int:
    """Drive one server-coordinated window for a cursor-paged provider."""
    ingest_base = os.environ.get("METERGRAPH_INGEST_URL")
    mg_client = MeterGraphSyncClient(ingest_base or DEFAULT_INGEST_URL, push_token)
    try:
        max_window, initial_since = _sync_window_settings(args)
    except ConfigError as exc:
        return _config_error(exc)
    try:
        outcome = run_pull_sync(
            mg_client=mg_client,
            source=source,
            source_scope=source_scope,
            pull_window=pull_window,
            initial_since=initial_since,
            max_window_seconds=max_window,
            push_token=push_token,
            ingest_base_url=ingest_base,
            provider_errors=provider_errors,
            allow_skipped=args.allow_skipped,
            content_opted_in=args.include_content,
        )
    except (MeterGraphSyncError, OSError, *provider_errors) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    _print_outcome(outcome)
    return outcome.exit_code


def _print_outcome(outcome) -> None:
    """Failures go to stderr with the usual prefix so cron mail and log
    shippers see the reason; the quiet no-op and success lines stay on stdout."""
    if outcome.status == "failed":
        print(f"Error: {outcome.detail}", file=sys.stderr)
    else:
        print(outcome.detail)


def _require_source_scope(args: argparse.Namespace) -> str:
    # No derived default: a public key rotates, a project list gets reordered
    # or renamed, and either would silently start a fresh checkpoint that
    # re-imports history under a scope that deduplicates against nothing.
    if not args.source_scope or not args.source_scope.strip():
        raise ConfigError(
            "--source-scope is required: it names this sync stream's checkpoint "
            "on the metergraph server. Use a stable label such as the project "
            "name, and a distinct one per selector set."
        )
    return args.source_scope.strip()


def _run_sync_langfuse(args: argparse.Namespace) -> int:
    try:
        public_key, secret_key = _resolve_langfuse_credentials(args)
        push_creds = require_credentials("push", args.env_file)
    except ConfigError as exc:
        return _config_error(exc)
    base_url = (
        args.base_url or os.environ.get("LANGFUSE_BASE_URL") or DEFAULT_LANGFUSE_HOST
    )
    try:
        source_scope = _require_source_scope(args)
        metadata = _langfuse_metadata_selectors(args.metadata)
    except ConfigError as exc:
        return _config_error(exc)

    def pull_window(*, window_start, window_end, output_path, import_context, on_progress):
        return pull_langfuse(
            base_url=base_url,
            public_key=public_key,
            secret_key=secret_key,
            count=UNBOUNDED_COUNT,
            since=window_start,
            until=window_end,
            trace_names=args.trace_name or [],
            tags=args.tag or [],
            environment=args.environment,
            route=args.route,
            output_path=output_path,
            import_context=import_context,
            on_progress=on_progress,
            user_id=args.user_id,
            session_id=args.session_id,
            metadata=metadata,
            # The sync's own choice: pull_langfuse leaves content out by default.
            include_content=args.include_content,
        )

    exit_code = _run_sync_pull(
        args, source="langfuse", source_scope=source_scope, pull_window=pull_window,
        provider_errors=(LangfuseAPIError,), push_token=push_creds["METERGRAPH_APP_TOKEN"],
    )
    if exit_code != 0 or args.deletion_check == "off":
        return exit_code
    ingest_base = os.environ.get("METERGRAPH_INGEST_URL")
    mg_client = MeterGraphSyncClient(
        ingest_base or DEFAULT_INGEST_URL, push_creds["METERGRAPH_APP_TOKEN"]
    )
    try:
        outcome = run_deletion_check(
            mg_client=mg_client, base_url=base_url, public_key=public_key,
            secret_key=secret_key, source_scope=source_scope,
            force=args.deletion_check == "now",
        )
    except DeletionCheckUnsupported as exc:
        if args.deletion_check == "now":
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Warning: {exc}; deletions in Langfuse are not propagated.", file=sys.stderr)
        return 0
    except DeletionCheckError as exc:
        if exc.deleted or exc.checked:
            print(
                f"Error: deletion check failed part way: {exc}. Earlier slices of this run "
                f"checked {exc.checked} call(s) and deleted {exc.deleted}; the failed slice "
                "deleted nothing.",
                file=sys.stderr,
            )
        else:
            print(f"Error: deletion check failed, nothing was deleted: {exc}", file=sys.stderr)
        return 1
    print(outcome.summary(), file=sys.stderr if outcome.status == "held" else sys.stdout)
    return 0


def _run_sync_braintrust(args: argparse.Namespace) -> int:
    try:
        api_key = _resolve_braintrust_credential(args)
        push_creds = require_credentials("push", args.env_file)
    except ConfigError as exc:
        return _config_error(exc)
    base_url = (
        args.base_url
        or os.environ.get("BRAINTRUST_BASE_URL")
        or DEFAULT_BRAINTRUST_URL
    )
    try:
        source_scope = _require_source_scope(args)
    except ConfigError as exc:
        return _config_error(exc)

    def pull_window(*, window_start, window_end, output_path, import_context, on_progress):
        return pull_braintrust(
            base_url=base_url,
            api_key=api_key,
            projects=args.project,
            count=UNBOUNDED_COUNT,
            since=window_start,
            until=window_end,
            route=args.route,
            output_path=output_path,
            import_context=import_context,
            on_progress=on_progress,
        )

    return _run_sync_pull(
        args, source="braintrust", source_scope=source_scope, pull_window=pull_window,
        provider_errors=(BraintrustAPIError,), push_token=push_creds["METERGRAPH_APP_TOKEN"],
    )


def _run_sync_phoenix(args: argparse.Namespace) -> int:
    try:
        push_creds = require_credentials("push", args.env_file)
    except ConfigError as exc:
        return _config_error(exc)
    # require_credentials() has loaded the env file; optional settings follow.
    api_key = os.environ.get("PHOENIX_API_KEY") or None
    base_url = (
        args.base_url or os.environ.get("PHOENIX_BASE_URL") or DEFAULT_PHOENIX_URL
    )
    try:
        source_scope = _require_source_scope(args)
    except ConfigError as exc:
        return _config_error(exc)

    def pull_window(*, window_start, window_end, output_path, import_context, on_progress):
        return pull_phoenix(
            base_url=base_url,
            api_key=api_key,
            projects=args.project,
            count=UNBOUNDED_COUNT,
            since=window_start,
            until=window_end,
            names=args.name or [],
            route=args.route,
            output_path=output_path,
            import_context=import_context,
            on_progress=on_progress,
        )

    return _run_sync_pull(
        args, source="phoenix", source_scope=source_scope, pull_window=pull_window,
        provider_errors=(PhoenixAPIError,), push_token=push_creds["METERGRAPH_APP_TOKEN"],
    )


def _run_pull_langsmith(args: argparse.Namespace) -> int:
    try:
        api_key = _resolve_langsmith_credential(args)
    except ConfigError as exc:
        return _config_error(exc)
    until = args.until or datetime.now(timezone.utc).isoformat()
    try:
        imported, skipped = pull_langsmith(
            base_url=_langsmith_base_url(args),
            api_key=api_key,
            projects=args.project,
            count=args.count,
            since=args.since,
            until=until,
            names=args.name or [],
            tags=args.tag or [],
            route=args.route,
            output_path=args.output,
        )
    except (LangSmithAPIError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Imported {imported} run(s), skipped {skipped}, to {args.output}")
    return 0


def _run_sync_langsmith(args: argparse.Namespace) -> int:
    try:
        api_key = _resolve_langsmith_credential(args)
        push_creds = require_credentials("push", args.env_file)
        source_scope = _require_source_scope(args)
    except ConfigError as exc:
        return _config_error(exc)
    base_url = _langsmith_base_url(args)

    def pull_window(*, window_start, window_end, output_path, import_context, on_progress):
        return pull_langsmith(
            base_url=base_url,
            api_key=api_key,
            projects=args.project,
            count=UNBOUNDED_COUNT,
            since=window_start,
            until=window_end,
            names=args.name or [],
            tags=args.tag or [],
            route=args.route,
            output_path=output_path,
            import_context=import_context,
            on_progress=on_progress,
        )

    return _run_sync_pull(
        args, source="langsmith", source_scope=source_scope, pull_window=pull_window,
        provider_errors=(LangSmithAPIError,), push_token=push_creds["METERGRAPH_APP_TOKEN"],
    )


def _run_pull_phoenix(args: argparse.Namespace) -> int:
    # Phoenix needs no credential by default (a local server has auth off), so
    # the .env file is loaded for its optional settings rather than through
    # require_credentials, which would fail on a missing key.
    load_dotenv(args.env_file, override=True)
    api_key = os.environ.get("PHOENIX_API_KEY") or None
    base_url = (
        args.base_url or os.environ.get("PHOENIX_BASE_URL") or DEFAULT_PHOENIX_URL
    )
    until = args.until or datetime.now(timezone.utc).isoformat()
    try:
        imported, skipped = pull_phoenix(
            base_url=base_url,
            api_key=api_key,
            projects=args.project,
            count=args.count,
            since=args.since,
            until=until,
            names=args.name or [],
            route=args.route,
            output_path=args.output,
        )
    except (PhoenixAPIError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Imported {imported} span(s), skipped {skipped}, to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == 'filter':
        from pathlib import Path
        from .filtering import ExclusionPolicy, filter_jsonl
        try:
            policy = ExclusionPolicy.from_dict(json.loads(Path(args.rules).read_text()))
            result = filter_jsonl(args.file, args.output, policy, preview=args.preview)
        except (ValueError, OSError) as exc:
            print(f'Filter failed: {exc}', file=sys.stderr)
            return 1
        print(json.dumps(asdict(result)))
        return 0

    if args.command == "pull" and args.provider == "anthropic":
        try:
            require_credentials(args.provider, args.env_file)
        except ConfigError as exc:
            return _config_error(exc)
        return _not_implemented(args.provider)

    if args.command == "pull" and args.provider == "langfuse":
        return _run_pull_langfuse(args)

    if args.command == "pull" and args.provider == "braintrust":
        return _run_pull_braintrust(args)

    if args.command == "pull" and args.provider == "phoenix":
        return _run_pull_phoenix(args)

    if args.command == "pull" and args.provider == "langsmith":
        return _run_pull_langsmith(args)

    if args.command == "sync" and args.provider == "langsmith":
        return _run_sync_langsmith(args)

    if args.command == "sync" and args.provider == "langfuse":
        return _run_sync_langfuse(args)

    if args.command == "sync" and args.provider == "braintrust":
        return _run_sync_braintrust(args)

    if args.command == "sync" and args.provider == "phoenix":
        return _run_sync_phoenix(args)

    if args.command == "pull" and args.provider == "openai":
        try:
            creds = require_credentials("openai", args.env_file)
        except ConfigError as exc:
            return _config_error(exc)
        client = OpenAI(api_key=creds["OPENAI_API_KEY"])
        try:
            written = pull_openai(
                client,
                args.count,
                args.output,
                route=args.route,
                include_content=args.include_content,
                echo_stdout=args.stdout,
            )
        except OSError as exc:
            return _os_error(exc)
        if written == 0:
            print("No stored completions found. Try `metergraphrelay demo openai` first.")
        else:
            print(f"Wrote {written} trace(s) to {args.output}")
        return 0

    if args.command == "sync" and args.provider == "openai":
        try:
            openai_creds = require_credentials("openai", args.env_file)
            push_creds = require_credentials("push", args.env_file)
        except ConfigError as exc:
            return _config_error(exc)
        client = OpenAI(api_key=openai_creds["OPENAI_API_KEY"])
        try:
            written = pull_openai(
                client,
                args.count,
                args.output,
                route=args.route,
                include_content=args.include_content,
                echo_stdout=args.stdout,
            )
        except OSError as exc:
            return _os_error(exc)
        if written == 0:
            print("No stored completions found. Try `metergraphrelay demo openai` first.")
            return 0
        print(f"Wrote {written} trace(s) to {args.output}")
        base_url = os.environ.get("METERGRAPH_INGEST_URL")
        try:
            succeeded, failed = push_file(
                args.output, push_creds["METERGRAPH_APP_TOKEN"], base_url=base_url
            )
        except OSError as exc:
            return _os_error(exc)
        if failed:
            print(f"Pushed {succeeded} row(s), {failed} failed.", file=sys.stderr)
            return 1
        print(f"Pushed {succeeded} row(s) to metergraph.")
        return 0

    if args.command == "sync" and args.provider == "portkey":
        if args.export_file is not None:
            return _run_sync_portkey(args)
        return _run_sync_portkey_api(args)

    if args.command == "demo" and args.provider == "openai":
        try:
            creds = require_credentials("openai", args.env_file)
        except ConfigError as exc:
            return _config_error(exc)
        client = OpenAI(api_key=creds["OPENAI_API_KEY"])
        run_demo(client, model=args.model)
        return 0

    if args.command == "push":
        try:
            creds = require_credentials("push", args.env_file)
        except ConfigError as exc:
            return _config_error(exc)
        base_url = os.environ.get("METERGRAPH_INGEST_URL")
        try:
            succeeded, failed = push_file(
                args.file, creds["METERGRAPH_APP_TOKEN"], base_url=base_url
            )
        except OSError as exc:
            return _os_error(exc)
        if failed:
            print(f"Pushed {succeeded} row(s), {failed} failed.", file=sys.stderr)
            return 1
        print(f"Pushed {succeeded} row(s) to metergraph.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

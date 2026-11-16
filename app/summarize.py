"""Turn transcript.md into summary.md with a template and Amazon Bedrock (Converse).

    uv run python -m app.summarize TRANSCRIPT.md --template "General Meeting" [--out DIR]
    uv run python -m app.summarize TRANSCRIPT.md --template "General Meeting" --dry-run
    uv run python -m app.summarize --list-templates

Settings come from BEDROCK_ENV_FILE (re-read on every call, applied over the
process environment): BEDROCK_MODEL_ID (an inference profile ID or ARN) and
AWS_REGION are required; credentials come from AWS_ACCESS_KEY_ID /
AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN or AWS_PROFILE. Nothing here
hardcodes a model, region or credential. The transcript is only ever read.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    NoRegionError,
    PartialCredentialsError,
    ProfileNotFound,
    ReadTimeoutError,
)

from app import config, envfile
from app.templates import Template, find_template, load_template, scan_templates

log = logging.getLogger(__name__)

# --- paths and constants ----------------------------------------------------------

BEDROCK_ENV_FILE = config.BEDROCK_ENV_FILE
COMPETITORS_FILE = config.COMPETITORS_FILE
SUMMARY_FILE = "summary.md"
SUMMARY_PREFIX = "summary-"  # summary-<template-slug>.md for a second template

MODEL_ID_VAR = "BEDROCK_MODEL_ID"
REGION_VAR = "AWS_REGION"
CREDENTIAL_VARS = ("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")

MAX_TOKENS = 16000
EFFORT_FIELDS = {"output_config": {"effort": "medium"}}
CLIENT_CONFIG = dict(
    connect_timeout=10,
    read_timeout=900,
    retries={"total_max_attempts": 3, "mode": "standard"},
)

SYSTEM_PROMPT = (
    'You turn meeting transcripts into accurate Markdown notes. Speakers are labeled "Me" '
    '(the user you are writing for) and "Them" (everyone else; distinguish people by name only '
    "if the transcript makes it clear). Use only information in the transcript; never invent "
    "names, numbers, dates, commitments or product facts. If something is unclear or missing, "
    'write "Not discussed" or mark it "(unclear)". Transcription errors are likely; interpret '
    "charitably but don't guess. Cite timestamps like [00:14:32] for key decisions and action "
    "items. Output only the Markdown document: no preamble, no closing remarks, no code fences "
    "around it. Follow the section headings in the instructions exactly."
)

COMPETITOR_RETRY_NOTE = (
    "IMPORTANT: a previous draft of these notes named a competitor, another vendor or a "
    "competing product. Rewrite the notes so that no company, product or tool other than "
    "Me's own company and products (as named in the instructions) is named anywhere, "
    "including tables, quotes and paraphrases. "
    'Refer to them only as "their current solution", "an incumbent tool" or "an alternative '
    'they are evaluating". Keep every pain point, quote and timestamp otherwise intact.'
)

NO_SPEECH_MARKER = "_No speech detected._"
_HEADER_RE = re.compile(
    r"^#\s+(?P<title>Meeting\s+(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}))"
    r"\s+\((?P<duration>[\d:]+)\)\s*$"
)
_TEMPLATE_LINE_RE = re.compile(r"^>\s*Template:.*?\(`?(?P<file>[^`()]+\.md)`?\)")


# --- errors -----------------------------------------------------------------------


class SummaryError(Exception):
    """A failure with a short line for the menu (`menu_text`) and log detail."""

    def __init__(self, menu_text: str, detail: str = ""):
        super().__init__(menu_text if not detail else f"{menu_text} ({detail})")
        self.menu_text = menu_text
        self.detail = detail


_EXPIRED_CODES = {
    "ExpiredTokenException",
    "ExpiredToken",
    "UnrecognizedClientException",
    "InvalidSignatureException",
    "InvalidClientTokenId",
    "SignatureDoesNotMatch",
    "IncompleteSignature",
}
_BUSY_CODES = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "ServiceUnavailable",
    "ModelNotReadyException",
    "InternalServerException",
    "ModelTimeoutException",
    "TooManyRequestsException",
}


def map_error(exc: BaseException) -> SummaryError:
    """Translate a boto/botocore exception into a SummaryError for the menu."""
    if isinstance(exc, SummaryError):
        return exc
    name = exc.__class__.__name__
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        code = err.get("Code", "")
        msg = err.get("Message", "") or ""
        detail = f"{code}: {msg}"
        low = msg.lower()
        if code in _EXPIRED_CODES or "security token" in low and "expired" in low:
            return SummaryError("AWS credentials expired or invalid: refresh bedrock.env", detail)
        if code == "AccessDeniedException":
            return SummaryError("No Bedrock access to this model: check IAM and model access", detail)
        if code == "ValidationException" and "on-demand throughput" in low:
            return SummaryError(
                f"{MODEL_ID_VAR} must be an inference profile ID (us./eu./global.), not a base model ID",
                detail,
            )
        if code == "ResourceNotFoundException":
            return SummaryError(f"{MODEL_ID_VAR} not found in {REGION_VAR}: check both", detail)
        if code in _BUSY_CODES:
            return SummaryError("Bedrock busy or unavailable: retry later", detail)
        if code == "ValidationException":
            return SummaryError("Bedrock rejected the request: see the log", detail)
        return SummaryError(f"Bedrock error {code or 'unknown'}: see the log", detail)
    if isinstance(exc, (NoCredentialsError, PartialCredentialsError)):
        return SummaryError("No AWS credentials: set keys or AWS_PROFILE in bedrock.env", name)
    if isinstance(exc, ProfileNotFound):
        return SummaryError("AWS_PROFILE not found in ~/.aws/config", name)
    if name in {"SSOTokenLoadError", "UnauthorizedSSOTokenError", "TokenRetrievalError",
                "SSOError", "CredentialRetrievalError"}:
        return SummaryError("AWS SSO session expired: run aws sso login", name)
    if isinstance(exc, (ReadTimeoutError, ConnectTimeoutError)):
        return SummaryError("Bedrock timed out: retry summary", name)
    if isinstance(exc, EndpointConnectionError):
        return SummaryError("Cannot reach Bedrock: check network and AWS_REGION", name)
    if isinstance(exc, NoRegionError):
        return SummaryError(f"{REGION_VAR} missing in bedrock.env", name)
    if isinstance(exc, BotoCoreError):
        return SummaryError("Bedrock call failed: see the log", f"{name}: {exc}")
    return SummaryError("Summary failed: see the log", f"{name}: {exc}")


# --- settings ---------------------------------------------------------------------


@dataclass(frozen=True)
class BedrockSettings:
    model_id: str
    region: str
    profile: str | None


def load_settings(env_path: Path | None = None, *, require: bool = True) -> BedrockSettings:
    """Re-read the env file, apply it over os.environ, check required variables."""
    envfile.apply_env(envfile.load_env_file(Path(env_path or BEDROCK_ENV_FILE)))
    model_id = os.environ.get(MODEL_ID_VAR, "").strip()
    region = os.environ.get(REGION_VAR, "").strip()
    missing = [v for v, val in ((MODEL_ID_VAR, model_id), (REGION_VAR, region)) if not val]
    if missing and require:
        raise SummaryError(f"Missing {' and '.join(missing)} in bedrock.env")
    return BedrockSettings(model_id, region, os.environ.get("AWS_PROFILE", "").strip() or None)


def credential_status() -> dict[str, str]:
    """'set' / 'unset' per credential variable. Never the values."""
    return {v: "set" if os.environ.get(v) else "unset" for v in CREDENTIAL_VARS}


# --- transcript and prompt --------------------------------------------------------


@dataclass(frozen=True)
class MeetingMeta:
    title: str
    date: str
    start_time: str
    duration: str
    folder: str


def parse_meeting_meta(text: str, transcript_path: Path) -> MeetingMeta:
    """Read `# Meeting YYYY-MM-DD HH:MM (M:SS)` from the transcript's first line."""
    first = next((line for line in text.splitlines() if line.strip()), "")
    folder = transcript_path.resolve().parent.name
    m = _HEADER_RE.match(first.strip())
    if m:
        return MeetingMeta(m["title"], m["date"], m["time"], m["duration"], folder)
    title = first.lstrip("#").strip() if first.startswith("#") else transcript_path.stem
    return MeetingMeta(title or transcript_path.stem, "unknown", "unknown", "unknown", folder)


def build_user_message(meta: MeetingMeta, transcript: str, instructions: str,
                       extra_instruction: str = "") -> str:
    body = instructions.strip()
    if extra_instruction:
        body = f"{body}\n\n{extra_instruction.strip()}"
    return (
        "<meeting_metadata>\n"
        f"Title: {meta.title}\n"
        f"Date: {meta.date}\n"
        f"Start time: {meta.start_time}\n"
        f"Duration: {meta.duration}\n"
        f"Folder: {meta.folder}\n"
        "</meeting_metadata>\n\n"
        f"<transcript>\n{transcript.strip()}\n</transcript>\n\n"
        f"<instructions>\n{body}\n</instructions>"
    )


def estimate_tokens(*texts: str) -> int:
    return sum(len(t) for t in texts) // 4


# --- competitors ------------------------------------------------------------------


def load_competitors(path: Path | None = None) -> list[str]:
    """One name per line, '#' comments. Missing file -> [] (no scan)."""
    try:
        text = Path(path or COMPETITORS_FILE).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    names = []
    for line in text.splitlines():
        name = line.split("#", 1)[0].strip() if not line.lstrip().startswith("#") else ""
        if name and name.casefold() not in {n.casefold() for n in names}:
            names.append(name)
    return names


def scan_competitors(text: str, names: Sequence[str]) -> list[str]:
    """Names found in `text` (case-insensitive, whole words), in list order."""
    hits = []
    for name in names:
        pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)"
        if re.search(pattern, text, flags=re.IGNORECASE):
            hits.append(name)
    return hits


# --- Bedrock ----------------------------------------------------------------------

ClientFactory = Callable[[str, Config], Any]


def default_client_factory(region: str, cfg: Config) -> Any:
    """A fresh bedrock-runtime client per job. AWS_PROFILE, if set, wins over env keys."""
    import boto3

    profile = os.environ.get("AWS_PROFILE", "").strip() or None
    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client("bedrock-runtime", region_name=region, config=cfg)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0

    def add(self, raw: dict | None) -> None:
        raw = raw or {}
        self.input_tokens += int(raw.get("inputTokens", 0) or 0)
        self.output_tokens += int(raw.get("outputTokens", 0) or 0)
        self.total_tokens += int(raw.get("totalTokens", 0) or 0)
        self.calls += 1


class BedrockSession:
    """One job's client plus the 'effort field rejected' memory."""

    def __init__(self, client: Any, model_id: str):
        self.client = client
        self.model_id = model_id
        self.send_effort = True
        self.usage = Usage()

    def request(self, user_text: str) -> dict:
        req: dict[str, Any] = {
            "modelId": self.model_id,
            "system": [{"text": SYSTEM_PROMPT}],
            "messages": [{"role": "user", "content": [{"text": user_text}]}],
            "inferenceConfig": {"maxTokens": MAX_TOKENS},
        }
        if self.send_effort:
            req["additionalModelRequestFields"] = EFFORT_FIELDS
        return req

    def converse(self, user_text: str) -> tuple[str, str]:
        """Return (text, stopReason). Raises SummaryError."""
        try:
            try:
                resp = self.client.converse(**self.request(user_text))
            except ClientError as exc:
                err = exc.response.get("Error", {})
                if (self.send_effort and err.get("Code") == "ValidationException"
                        and "output_config" in (err.get("Message") or "")):
                    log.warning("model rejected output_config; retrying without it")
                    self.send_effort = False
                    resp = self.client.converse(**self.request(user_text))
                else:
                    raise
        except Exception as exc:  # noqa: BLE001 - everything becomes a menu line
            mapped = map_error(exc)
            log.error("Bedrock converse failed: %s", mapped)
            raise mapped from exc
        self.usage.add(resp.get("usage"))
        stop = str(resp.get("stopReason", "") or "unknown")
        blocks = ((resp.get("output") or {}).get("message") or {}).get("content") or []
        text = "\n".join(b["text"] for b in blocks if isinstance(b, dict) and "text" in b).strip()
        log.info("Bedrock stopReason=%s usage=%s", stop, resp.get("usage"))
        if not text:
            raise SummaryError("Bedrock returned no text: see the log", f"stopReason={stop}")
        return text, stop


# --- output -----------------------------------------------------------------------


def header_template_file(summary_path: Path) -> str | None:
    """Template file named in an existing summary's header, or None."""
    try:
        with summary_path.open(encoding="utf-8") as f:
            for _ in range(12):
                m = _TEMPLATE_LINE_RE.match(f.readline())
                if m:
                    return m["file"].strip()
    except (OSError, UnicodeDecodeError):
        return None
    return None


def output_path_for(out_dir: Path, template: Template) -> Path:
    """summary.md unless it already holds a different template's output."""
    main = out_dir / SUMMARY_FILE
    if not main.exists() or header_template_file(main) == template.path.name:
        return main
    return out_dir / f"{SUMMARY_PREFIX}{template.slug}.md"


def render_summary(body: str, *, meta: MeetingMeta, template: Template, model_id: str,
                   generated: datetime, usage: Usage, stop_reason: str,
                   competitor_hits: Sequence[str] = ()) -> str:
    lines: list[str] = []
    if competitor_hits:
        lines += [
            f"> **WARNING: competitor names found in this output: {', '.join(competitor_hits)}. "
            "Edit them out before sharing.**",
            "",
        ]
    lines += [
        f"# {meta.title}",
        "",
        f"> Template: {template.name} (`{template.path.name}`) · Model: `{model_id}` · "
        f"Generated: {generated:%Y-%m-%d %H:%M} · Meeting: {meta.date} {meta.start_time}, "
        f"duration {meta.duration}",
        f"<!-- tokens: input={usage.input_tokens} output={usage.output_tokens} "
        f"total={usage.total_tokens} calls={usage.calls}; stopReason={stop_reason} -->",
        "",
    ]
    if stop_reason != "end_turn":
        lines += [
            f"> **Warning:** the model stopped with `{stop_reason}`, not `end_turn`; "
            "this summary may be incomplete.",
            "",
        ]
    return "\n".join(lines) + body.strip() + "\n"


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# --- main entry point -------------------------------------------------------------


@dataclass
class SummaryResult:
    path: Path
    template_name: str
    model_id: str
    stop_reason: str
    usage: Usage
    warnings: list[str] = field(default_factory=list)
    competitor_hits: list[str] = field(default_factory=list)


def _resolve_template(template: str | Path | Template) -> Template:
    if isinstance(template, Template):
        t = template
    else:
        p = Path(template).expanduser()
        t = load_template(p) if p.is_file() else find_template(str(template), config.TEMPLATES_DIR)
        if t is None:
            raise SummaryError(f"Template not found: {template}")
    if not t.valid:
        raise SummaryError(f"Template {t.name} is invalid", t.error)
    if not t.body:
        raise SummaryError(f"Template {t.name} has no instructions")
    return t


def summarize_meeting(
    transcript_path: str | Path,
    template_path: str | Path | Template,
    out_dir: str | Path | None = None,
    client_factory: ClientFactory | None = None,
    *,
    env_path: str | Path | None = None,
    competitors_path: str | Path | None = None,
    now: Callable[[], datetime] = datetime.now,
) -> SummaryResult:
    """Summarize one transcript with one template. Raises SummaryError (.menu_text).

    The transcript is only read. The output is written atomically to
    out_dir (default: the transcript's folder).
    """
    transcript_path = Path(transcript_path)
    template = _resolve_template(template_path)
    try:
        transcript = transcript_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SummaryError("Cannot read transcript.md", str(exc)) from exc
    if not transcript.strip() or NO_SPEECH_MARKER in transcript and "**[" not in transcript:
        raise SummaryError("Transcript has no speech: nothing to summarize")

    settings = load_settings(Path(env_path) if env_path else None)
    meta = parse_meeting_meta(transcript, transcript_path)
    out = Path(out_dir) if out_dir else transcript_path.parent
    log.info("summarizing %s with %r (model from %s, region %s)",
             transcript_path, template.name, MODEL_ID_VAR, settings.region)

    factory = client_factory or default_client_factory
    try:
        client = factory(settings.region, Config(**CLIENT_CONFIG))
    except Exception as exc:  # noqa: BLE001
        raise map_error(exc) from exc
    session = BedrockSession(client, settings.model_id)

    text, stop = session.converse(build_user_message(meta, transcript, template.body))
    warnings: list[str] = []
    hits: list[str] = []
    if template.competitor_scan:
        names = load_competitors(Path(competitors_path) if competitors_path else None)
        hits = scan_competitors(text, names)
        if hits:
            log.warning("competitor names in output (%d); retrying with a stronger instruction",
                        len(hits))
            try:
                text2, stop2 = session.converse(build_user_message(
                    meta, transcript, template.body, COMPETITOR_RETRY_NOTE))
                text, stop = text2, stop2
                hits = scan_competitors(text, names)
            except SummaryError as exc:
                warnings.append(f"Competitor retry failed: {exc.menu_text}")
            if hits:
                warnings.append(f"Competitor names still present: {', '.join(hits)}")
        elif not names:
            log.info("competitor list empty; scan skipped")

    if stop != "end_turn":
        warnings.append(f"Summary may be incomplete (stopReason {stop})")
    path = output_path_for(out, template)
    write_atomic(path, render_summary(
        text, meta=meta, template=template, model_id=settings.model_id, generated=now(),
        usage=session.usage, stop_reason=stop, competitor_hits=hits))
    log.info("wrote %s (stopReason=%s, %d output tokens)", path, stop, session.usage.output_tokens)
    return SummaryResult(path, template.name, settings.model_id, stop, session.usage,
                         warnings, hits)


# --- CLI --------------------------------------------------------------------------


def _dry_run(transcript_path: Path, template: Template, env_path: Path | None) -> str:
    settings = load_settings(env_path, require=False)
    try:
        transcript = transcript_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SummaryError("Cannot read transcript.md", str(exc)) from exc
    meta = parse_meeting_meta(transcript, transcript_path)
    user = build_user_message(meta, transcript, template.body)
    creds = credential_status()
    out = [
        "=== system prompt ===", SYSTEM_PROMPT, "",
        "=== user message ===", user, "",
        "=== request ===",
        f"template: {template.name} ({template.path.name}), competitor_scan={template.competitor_scan}",
        f"estimated input tokens (chars/4): {estimate_tokens(SYSTEM_PROMPT, user)}",
        f"maxTokens: {MAX_TOKENS}",
        f"{MODEL_ID_VAR}: {settings.model_id or '(unset)'}",
        f"{REGION_VAR}: {settings.region or '(unset)'}",
        *(f"{k}: {v}" for k, v in creds.items()),
        f"output would go to: {output_path_for(transcript_path.parent, template)}",
    ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.summarize",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("transcript", nargs="?", help="path to transcript.md")
    p.add_argument("--template", help="template name, file stem or path")
    p.add_argument("--out", help="output directory (default: the transcript's folder)")
    p.add_argument("--env-file", help=f"settings file (default {BEDROCK_ENV_FILE})")
    p.add_argument("--dry-run", action="store_true",
                   help="print the prompt and settings status; no client, no network")
    p.add_argument("--list-templates", action="store_true")
    args = p.parse_args(argv)
    env_path = Path(args.env_file).expanduser() if args.env_file else None

    if args.list_templates:
        for t in scan_templates(config.TEMPLATES_DIR):
            flag = f"  (invalid: {t.error})" if not t.valid else ""
            print(f"{t.name}  [{t.path.name}]{flag}")
        return 0
    if not args.transcript or not args.template:
        p.error("TRANSCRIPT and --template are required (or use --list-templates)")
    try:
        if args.dry_run:
            print(_dry_run(Path(args.transcript), _resolve_template(args.template), env_path))
            return 0
        result = summarize_meeting(args.transcript, args.template, args.out, env_path=env_path)
    except SummaryError as exc:
        print(f"error: {exc.menu_text}", file=sys.stderr)
        if exc.detail:
            print(f"detail: {exc.detail}", file=sys.stderr)
        return 1
    print(result.path)
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())

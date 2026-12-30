"""System 2's diagnosis of one episode: the part of the decision system it blames for the loss.

The diagnoser (#172) reads a whole episode and gives one cause for it:
``harness``, ``weights`` or ``controller``, or ``uncertain`` when it abstains.
It may also point at the decisions where the failure shows, and name the
option System 2 would have chosen there. :class:`Diagnosis` is that record,
with the episode it is about and the release and harness the episode ran
under. Code that acts on a diagnosis, such as the corrected-decision samples
in :mod:`honing.backends.tank.corrected`, reads it.

:class:`DiagnosisRun` asks a fixed :class:`~honing.core.ChatModel` for each
episode's diagnosis. An episode is an id, a text such as a
:func:`~honing.harness.traces.render_traces` rendering, and in the probe modes
a text of probe results, so nothing here depends on a game. The caller passes
the prompt and the JSON Schema of the answer as text. A request is a system
message holding the schema, then in the few-shot modes a user turn and an
assistant turn per example, then the episode's user turn. A user turn is the
prompt, a blank line, and the payload ``{"episode_id", "trace"}`` as one line
of JSON, with ``"probe_results"`` added in the probe modes: the text the
shared Exp 0 runner (``integrations/_shared/exp0/diagnose.py``) sends the
Codex CLI. Probe results never reach a request in the read modes.

A reply that is not a valid answer is retried once, with the reason it was
refused. A second malformed reply saves the episode as ``invalid`` with that
reply, and a scorer counts it as incorrect. A run writes ``diagnoses.jsonl``,
one :class:`DiagnosisRecord` per line as each episode finishes, in the row
shape the shared runner writes, so ``integrations/_shared/exp0/score.py``
scores it. It writes ``summary.json`` when it stops. A run in a directory
that already has records skips their episodes, and refuses records made with
another mode, model, prompt, schema or example set, or from an episode whose
text has changed. The token and dollar caps count every reply the runs in a
directory received: those in ``diagnoses.jsonl``, and those of an episode whose
later call failed, which ``summary.json`` keeps as ``unrecorded``. So a rerun
does not start a fresh budget. The caps are checked before each episode, so the
last episode's replies can pass them.

Before any call, every request is built and searched for the forbidden terms,
ignoring case, and one hit refuses the run, so a label cannot leak into a
request. An example taken from an episode under diagnosis, by id or by text,
is refused the same way.

It imports only the standard library and :mod:`honing.core`, so the diagnoser
runs without a game backend.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, get_args, runtime_checkable

from honing.core import ChatMessage, ChatModel, ContractError, HoningError, require, require_choice

Cause = Literal["harness", "weights", "controller", "uncertain"]


@dataclass(frozen=True)
class DiagnosedDecision:
    """A decision a diagnosis points at, and the option System 2 would have chosen, when it names one.

    ``step`` counts the episode's decisions from 0, as a
    :class:`~honing.core.DecisionTrace`'s does, and ``question`` is the key of
    one question asked there.
    """

    step: int
    question: str
    option: str | None = None

    def __post_init__(self) -> None:
        require(self.step >= 0, f"a diagnosed decision's step must be >= 0, got {self.step}")
        require(bool(self.question), "a diagnosed decision names its question")
        require(self.option is None or bool(self.option), "a diagnosed decision's option must not be empty")


@dataclass(frozen=True)
class Diagnosis:
    """One episode's diagnosis: its cause, how sure the diagnoser is, and why.

    ``release_id`` and ``harness_id`` name the release and the harness the
    episode ran under, when the caller knows them. A weights diagnosis is
    about those weights only, so the samples built from it carry both
    (design principle P4).
    """

    episode_id: str
    cause: Cause
    confidence: float
    explanation: str
    release_id: str | None = None
    harness_id: str | None = None
    decisions: tuple[DiagnosedDecision, ...] = ()

    def __post_init__(self) -> None:
        require(bool(self.episode_id), "Diagnosis.episode_id must be set")
        require_choice(self.cause, get_args(Cause), "Diagnosis.cause")
        require(
            math.isfinite(self.confidence) and 0.0 <= self.confidence <= 1.0,
            f"a diagnosis's confidence is between 0 and 1, got {self.confidence}",
        )
        require(self.release_id is None or bool(self.release_id), "a diagnosis's release id must not be empty")
        require(self.harness_id is None or bool(self.harness_id), "a diagnosis's harness id must not be empty")


Mode = Literal["read", "probe", "read+fewshot", "probe+fewshot", "agent"]
MODES: tuple[str, ...] = get_args(Mode)
INVALID = "invalid"
AGENT_MODE = "agent"
# The episode's text in an agent session's working directory.
TRACE_FILE = "trace.txt"
AGENT_INSTRUCTIONS = (
    f"The episode to diagnose is in {TRACE_FILE} in your working directory. Read it, search it and analyze it with "
    "the shell as you need; the working directory is yours to write in. When the probe tool is offered, use it to "
    "ask the decision model again on this episode's logged decisions, unchanged, with its text changed or with other "
    "weights, and read the rows it writes to test what you suspect. Answer through the submit_answer tool, not in "
    "your reply. A refused answer comes back with the reason, so fix it and submit again. Only the last accepted "
    "answer counts, and a session that ends without one counts as invalid."
)
# A session's tool server writes this beside the answer when it withholds an answer from the agent.
WITHHELD_FILE = "withheld"
# An id names a directory, so it may not start with a dot, which also rules out "." and "..".
_SAFE_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")


class EpisodeRefusedError(ContractError):
    """An episode that cannot be diagnosed without leaking a label, which stops the run before it is scored."""


DIAGNOSES_FILE = "diagnoses.jsonl"
SUMMARY_FILE = "summary.json"
# The fields an answer may have. A schema naming any other is refused.
ANSWER_FIELDS = ("cause", "confidence", "explanation", "decisions")
_REQUIRED_FIELDS = ("cause", "confidence", "explanation")
_SCHEMA_KEYWORDS = frozenset(
    {
        "$schema",
        "title",
        "description",
        "type",
        "enum",
        "required",
        "properties",
        "additionalProperties",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "items",
        "minItems",
        "maxItems",
    }
)
_FENCE = re.compile(r"\A```(?:json)?\s*\n(?P<body>.*)\n```\Z", re.DOTALL)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value: object) -> str:
    """One line of JSON, keys in insertion order, UTF-8 kept: the shared Exp 0 runner's form of a payload."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def is_probe_mode(mode: str) -> bool:
    return mode.startswith("probe")


def is_fewshot_mode(mode: str) -> bool:
    return mode.endswith("+fewshot")


@dataclass(frozen=True)
class Episode:
    """One episode to diagnose. ``probes`` is its probe results, needed in the probe modes."""

    episode_id: str
    text: str
    probes: str | None = None

    def __post_init__(self) -> None:
        require(bool(self.episode_id.strip()), "an episode needs an id")
        require(bool(self.text.strip()), f"episode {self.episode_id} has no text")


@dataclass(frozen=True)
class Example:
    """A diagnosed episode shown in the few-shot modes, with the answer the model should give, as JSON."""

    episode_id: str
    text: str
    answer: Mapping[str, object]
    probes: str | None = None

    def to_json(self) -> dict[str, object]:
        row: dict[str, object] = {"episode_id": self.episode_id, "text": self.text, "answer": dict(self.answer)}
        if self.probes is not None:
            row["probes"] = self.probes
        return row


@dataclass(frozen=True)
class DiagnosisRecord:
    """One line of ``diagnoses.jsonl``: an episode's diagnosis and how the run made it.

    ``diagnosis`` is ``None`` when both replies were malformed, and then
    ``raw_reply`` keeps the last one. ``model`` is the chat model's settings
    with the temperature and the reply's token limit. ``probes_sha256`` is set
    in the probe modes, as the probe results' checksum, and in the agent mode,
    as that of the episode's tool settings. ``examples_sha256`` is set in the
    few-shot modes. The
    tokens and cost add up every reply of the episode, and the cost is ``None``
    when any reply's price is unknown.
    """

    episode_id: str
    mode: str
    model: Mapping[str, object]
    prompt_sha256: str
    schema_sha256: str
    input_sha256: str
    input_tokens: int
    output_tokens: int
    attempts: int
    diagnosis: Diagnosis | None = None
    raw_reply: str | None = None
    cost_usd: float | None = None
    probes_sha256: str | None = None
    examples_sha256: str | None = None

    def __post_init__(self) -> None:
        require_choice(self.mode, MODES, "DiagnosisRecord.mode")
        require(
            (self.diagnosis is None) == isinstance(self.raw_reply, str),
            "a record holds a diagnosis, or the raw reply that could not be read",
        )
        require(
            self.diagnosis is None or self.diagnosis.episode_id == self.episode_id,
            "a record's diagnosis is of its episode",
        )
        require(
            (self.probes_sha256 is not None) == (is_probe_mode(self.mode) or self.mode == AGENT_MODE),
            "probes_sha256 is set in the probe modes and the agent mode",
        )
        require(
            (self.examples_sha256 is not None) == is_fewshot_mode(self.mode),
            "examples_sha256 is set in the few-shot modes",
        )
        require(self.attempts in (1, 2), f"a diagnosis takes one or two attempts, got {self.attempts}")
        require(self.input_tokens >= 0 and self.output_tokens >= 0, "token counts must be >= 0")
        require(
            self.cost_usd is None or (math.isfinite(self.cost_usd) and self.cost_usd >= 0.0),
            f"cost_usd must be a finite amount >= 0, got {self.cost_usd}",
        )

    @property
    def cause(self) -> str:
        """The diagnosis's cause, or :data:`INVALID`."""
        return INVALID if self.diagnosis is None else self.diagnosis.cause

    def to_json(self) -> dict[str, object]:
        """The row the shared Exp 0 runner writes, plus the checksums: an answer's fields, or ``status: invalid``."""
        row: dict[str, object] = {
            "episode_id": self.episode_id,
            "mode": self.mode,
            "model": dict(self.model),
            "attempts": self.attempts,
            "usage": {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens},
            "cost_usd": self.cost_usd,
            "prompt_sha256": self.prompt_sha256,
            "schema_sha256": self.schema_sha256,
            "input_sha256": self.input_sha256,
            "probes_sha256": self.probes_sha256,
            "examples_sha256": self.examples_sha256,
        }
        if self.diagnosis is None:
            return {**row, "status": INVALID, "raw_reply": self.raw_reply}
        return {**row, **_answer(self.diagnosis)}

    @classmethod
    def from_json(cls, row: Mapping[str, object]) -> DiagnosisRecord:
        known = {
            "episode_id",
            "mode",
            "model",
            "attempts",
            "usage",
            "cost_usd",
            "prompt_sha256",
            "schema_sha256",
            "input_sha256",
            "probes_sha256",
            "examples_sha256",
        }
        answer = {name: value for name, value in row.items() if name not in known}
        usage = row.get("usage")
        require(isinstance(usage, Mapping) and set(usage) == {"input_tokens", "output_tokens"}, "a record's usage")
        assert isinstance(usage, Mapping)
        fields = {name: row[name] for name in known - {"usage"} if name in row}
        if answer.get("status") == INVALID:
            require(set(answer) == {"status", "raw_reply"}, "an invalid record has only its status and raw reply")
            diagnosis, raw_reply = None, answer["raw_reply"]
        else:
            diagnosis, problem = _diagnosis(answer, str(row.get("episode_id")))
            require(diagnosis is not None, f"a record's answer is not a diagnosis: {problem}")
            raw_reply = None
        try:
            return cls(
                **fields,  # type: ignore[arg-type]
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                diagnosis=diagnosis,
                raw_reply=raw_reply,  # type: ignore[arg-type]
            )
        except TypeError as error:
            raise ContractError(f"a record does not have the record's fields: {error}") from None


def _answer(diagnosis: Diagnosis) -> dict[str, object]:
    answer: dict[str, object] = {
        "cause": diagnosis.cause,
        "confidence": diagnosis.confidence,
        "explanation": diagnosis.explanation,
    }
    if diagnosis.decisions:
        answer["decisions"] = [
            {"step": ref.step, "question": ref.question, **({} if ref.option is None else {"option": ref.option})}
            for ref in diagnosis.decisions
        ]
    return answer


def _diagnosis(answer: Mapping[str, object], episode_id: str) -> tuple[Diagnosis | None, str | None]:
    """The answer as a :class:`Diagnosis` and ``None``, or ``None`` and what keeps it from being one."""
    if set(answer) - set(ANSWER_FIELDS):
        return None, f"the answer has fields a diagnosis does not: {sorted(set(answer) - set(ANSWER_FIELDS))}"
    confidence, explanation, decisions = (
        answer.get("confidence"),
        answer.get("explanation"),
        answer.get("decisions", []),
    )
    if not _is_type(confidence, "number"):
        return None, "the confidence must be a number"
    if not isinstance(explanation, str):
        return None, "the explanation must be a string"
    if not isinstance(decisions, list) or not all(
        isinstance(ref, dict)
        and set(ref) <= {"step", "question", "option"}
        and _is_type(ref.get("step"), "integer")
        and isinstance(ref.get("question"), str)
        and isinstance(ref.get("option", ""), str)
        for ref in decisions
    ):
        return None, "each decision must be an object with an integer step, a question and optionally an option"
    try:
        refs = tuple(DiagnosedDecision(ref["step"], ref["question"], ref.get("option")) for ref in decisions)
        return Diagnosis(episode_id, answer.get("cause"), float(confidence), explanation, decisions=refs), None  # type: ignore[arg-type]
    except ContractError as error:
        return None, str(error)


class AnswerSchema:
    """The JSON Schema of the model's answer, and the subset of JSON Schema needed to check a reply against it.

    The schema must describe an object whose properties are among
    :data:`ANSWER_FIELDS`, require the cause, confidence and explanation, allow
    no other property, and list exactly the four causes as the cause's values.
    It may use only the keywords this class checks; any other is refused,
    since a reply could then pass a rule that was never checked.
    """

    def __init__(self, text: str) -> None:
        try:
            schema = json.loads(text)
        except json.JSONDecodeError as error:
            raise ContractError(f"the answer schema is not JSON: {error}") from None
        _check_keywords(schema, "the answer schema")
        properties = schema.get("properties", {})
        require(
            schema.get("type") == "object" and schema.get("additionalProperties") is False,
            "the answer schema must be an object with additionalProperties false",
        )
        require(
            set(properties) <= set(ANSWER_FIELDS),
            f"the answer schema may have only the properties {list(ANSWER_FIELDS)}, got {sorted(properties)}",
        )
        require(
            set(_REQUIRED_FIELDS) <= set(schema.get("required", ())),
            f"the answer schema must require {list(_REQUIRED_FIELDS)}",
        )
        require(
            sorted(properties.get("cause", {}).get("enum", ())) == sorted(get_args(Cause)),
            f"the answer schema's cause must be one of exactly {list(get_args(Cause))}",
        )
        self.text = text
        self.schema: Mapping[str, object] = schema

    def parse(self, reply: str, episode_id: str) -> tuple[Diagnosis | None, str | None]:
        """The diagnosis in ``reply`` and ``None``, or ``None`` and why the reply is not one.

        The reply must be one JSON object, alone or in one fenced code block.
        """
        text = reply.strip()
        fenced = _FENCE.match(text)
        try:
            value = json.loads(fenced["body"] if fenced else text)
        except json.JSONDecodeError as error:
            return None, f"the reply is not one JSON object ({error.msg})"
        problem = _violation(value, self.schema, "the answer")
        if problem is not None:
            return None, problem
        return _diagnosis(value, episode_id)


def _check_keywords(schema: object, where: str) -> None:
    require(isinstance(schema, dict), f"{where} must be a JSON object")
    assert isinstance(schema, dict)
    unknown = set(schema) - _SCHEMA_KEYWORDS
    require(not unknown, f"{where} uses keywords this runner does not check: {sorted(unknown)}")
    require(
        not isinstance(schema.get("additionalProperties"), dict),
        f"{where}: additionalProperties must be true or false",
    )
    for name, child in schema.get("properties", {}).items():
        _check_keywords(child, f"{where}'s property {name!r}")
    if "items" in schema:
        _check_keywords(schema["items"], f"{where}'s items")


_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "null": (type(None),),
}


def _is_type(value: object, name: str) -> bool:
    if name in ("number", "integer") and (
        isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value))
    ):
        return False
    return isinstance(value, _TYPES[name])


# Each bound keyword: the type of value it limits, whether it is a lower bound, and how breaking it reads.
_BOUNDS: dict[str, tuple[str, bool, str]] = {
    "minimum": ("number", True, "must be >= {}"),
    "maximum": ("number", False, "must be <= {}"),
    "minLength": ("string", True, "must have at least {} characters"),
    "maxLength": ("string", False, "must have at most {} characters"),
    "minItems": ("array", True, "must have at least {} items"),
    "maxItems": ("array", False, "must have at most {} items"),
}


def schema_violation(value: object, schema: Mapping[str, object]) -> str | None:
    """The first rule of ``schema`` that ``value`` breaks, or ``None``, with the keywords :class:`AnswerSchema` checks.

    For a schema written in code, such as a tool's input schema, whose other keywords are only descriptions.
    """
    return _violation(value, schema, "the value")


def _violation(value: object, schema: Mapping[str, object], where: str) -> str | None:
    """The first rule of ``schema`` that ``value`` breaks, or ``None``."""
    kind = schema.get("type")
    kinds = [] if kind is None else [kind] if isinstance(kind, str) else list(kind)  # type: ignore[call-overload]
    if kinds and not any(_is_type(value, name) for name in kinds):
        return f"{where} must be of type {kind}"
    if "enum" in schema and value not in schema["enum"]:  # type: ignore[operator]
        return f"{where} must be one of {schema['enum']}"
    for keyword, (applies_to, lower, message) in _BOUNDS.items():
        if keyword in schema and _is_type(value, applies_to):
            size = value if applies_to == "number" else len(value)  # type: ignore[arg-type]
            limit = schema[keyword]
            if size < limit if lower else size > limit:  # type: ignore[operator]
                return f"{where} {message.format(limit)}"
    if isinstance(value, dict):
        properties: Mapping[str, object] = schema.get("properties", {})  # type: ignore[assignment]
        missing = [name for name in schema.get("required", ()) if name not in value]  # type: ignore[attr-defined]
        if missing:
            return f"{where} is missing {missing}"
        extra = sorted(set(value) - set(properties))
        if schema.get("additionalProperties") is False and extra:
            return f"{where} has fields the schema does not allow: {extra}"
        children = [(value[name], properties[name], f"{where}'s {name}") for name in properties if name in value]
    elif isinstance(value, list) and isinstance(schema.get("items"), Mapping):
        children = [(item, schema["items"], f"{where}[{index}]") for index, item in enumerate(value)]
    else:
        children = []
    for child, child_schema, child_where in children:
        problem = _violation(child, child_schema, child_where)  # type: ignore[arg-type]
        if problem is not None:
            return problem
    return None


@dataclass
class _Spend:
    """The tokens, dollars and calls of some replies. The dollars are ``None`` once a reply has no price."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    attempts: int = 0

    def add(self, input_tokens: int, output_tokens: int, cost_usd: float | None, attempts: int = 1) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.attempts += attempts
        self.cost_usd = None if self.cost_usd is None or cost_usd is None else self.cost_usd + cost_usd

    def merge(self, other: _Spend) -> None:
        self.add(other.input_tokens, other.output_tokens, other.cost_usd, other.attempts)

    def to_json(self) -> dict[str, object]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "attempts": self.attempts,
        }


@dataclass(frozen=True)
class DiagnosisRun:
    """Diagnoses episodes with one chat model, prompt, schema and mode.

    ``model_settings`` is what a record keeps of the chat model, such as
    :meth:`LiteLLMChatModel.settings`, and must hold no key. ``examples`` are
    given exactly in the few-shot modes, and in ``probe+fewshot`` each needs
    probe results. ``max_total_tokens`` caps input and
    output tokens together; either cap is ``None`` for no cap. A dollar cap
    needs a chat model whose ``prices_replies()`` is true, as a campaign's
    dollar budget does, and stops the run if a reply comes back unpriced.
    """

    chat: ChatModel
    model_settings: Mapping[str, object]
    prompt: str
    schema: AnswerSchema
    mode: str
    temperature: float = 0.0
    max_tokens: int = 2048
    examples: tuple[Example, ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    max_total_tokens: int | None = None
    max_usd: float | None = None

    def __post_init__(self) -> None:
        require_choice(self.mode, MODES, "DiagnosisRun.mode")
        require(self.mode != AGENT_MODE, "the agent mode is run by AgentDiagnosisRun")
        require(bool(self.prompt.strip()), "the prompt is empty")
        require(math.isfinite(self.temperature) and self.temperature >= 0.0, "temperature must be >= 0")
        require(self.max_tokens > 0, f"max_tokens must be > 0, got {self.max_tokens}")
        require(
            bool(self.examples) == is_fewshot_mode(self.mode),
            "examples are given in the few-shot modes and only there",
        )
        require(all(term.strip() for term in self.forbidden_terms), "a forbidden term must not be blank")
        require(self.max_total_tokens is None or self.max_total_tokens > 0, "max_total_tokens must be > 0")
        require(self.max_usd is None or self.max_usd > 0.0, "max_usd must be > 0")
        if self.max_usd is not None:
            prices = getattr(self.chat, "prices_replies", None)
            require(callable(prices) and prices(), "a dollar cap needs a chat model whose replies carry a price")
        for example in self.examples:
            _, problem = self.schema.parse(canonical(dict(example.answer)), example.episode_id)
            require(problem is None, f"example {example.episode_id}'s answer: {problem}")
        if is_probe_mode(self.mode):
            # An example without probe results would show the model a turn unlike the episode's.
            missing = [example.episode_id for example in self.examples if example.probes is None]
            require(not missing, f"the {self.mode} mode needs probe results for every example, missing: {missing}")

    @property
    def model(self) -> dict[str, object]:
        return {**self.model_settings, "temperature": self.temperature, "max_tokens": self.max_tokens}

    @property
    def examples_sha256(self) -> str | None:
        if not self.examples:
            return None
        return sha256(canonical([example.to_json() for example in self.examples]))

    def messages(self, episode: Episode) -> list[ChatMessage]:
        """The request for ``episode``."""
        messages = [
            ChatMessage("system", f"Reply with only a JSON object matching this JSON Schema:\n{self.schema.text}")
        ]
        for example in self.examples:
            messages.append(ChatMessage("user", self._turn(example.episode_id, example.text, example.probes)))
            messages.append(ChatMessage("assistant", canonical(dict(example.answer))))
        messages.append(ChatMessage("user", self._turn(episode.episode_id, episode.text, episode.probes)))
        return messages

    def _turn(self, episode_id: str, text: str, probes: str | None) -> str:
        payload = {"episode_id": episode_id, "trace": text}
        if is_probe_mode(self.mode) and probes is not None:
            payload["probe_results"] = probes
        return self.prompt.strip() + "\n\n" + canonical(payload)

    def run(self, episodes: Sequence[Episode], out_dir: Path) -> dict[str, object]:
        """Diagnose every episode not yet in ``out_dir``, then write and return the summary."""
        plan = _Plan(
            mode=self.mode,
            model=self.model,
            prompt_sha256=sha256(self.prompt),
            schema_sha256=sha256(self.schema.text),
            examples=self.examples,
            examples_sha256=self.examples_sha256,
            forbidden_terms=self.forbidden_terms,
            max_total_tokens=self.max_total_tokens,
            max_usd=self.max_usd,
            given=lambda episode: [message.content for message in self.messages(episode)],
            diagnose=self._diagnose,
            probes_sha256=lambda episode: _probes_sha256(self.mode, episode),
        )
        return _run(plan, episodes, out_dir)

    def _diagnose(self, episode: Episode, spend: _Spend, out_dir: Path) -> tuple[Diagnosis | None, str | None]:
        """The diagnosis of ``episode``, or the reply that held none; each reply is charged to ``spend``."""
        messages = self.messages(episode)
        for attempt in (1, 2):
            reply = self.chat.complete(messages, max_tokens=self.max_tokens, temperature=self.temperature)
            spend.add(reply.input_tokens, reply.output_tokens, reply.cost_usd)
            diagnosis, problem = self.schema.parse(reply.text, episode.episode_id)
            if diagnosis is not None or attempt == 2:
                break
            messages = [
                *messages,
                ChatMessage("assistant", reply.text),
                ChatMessage("user", f"That reply was refused: {problem}. Reply again with only the JSON object."),
            ]
        return diagnosis, None if diagnosis is not None else reply.text


@dataclass(frozen=True)
class AgentSession:
    """What one agent session cost, and the last text it wrote, which is kept when it submits no valid answer.

    ``cost_usd`` is ``None`` when the session's price is unknown.
    """

    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None
    final_text: str = ""

    def __post_init__(self) -> None:
        require(self.input_tokens >= 0 and self.output_tokens >= 0, "token counts must be >= 0")


@runtime_checkable
class DiagnosisAgent(Protocol):
    """A coding agent that diagnoses one episode in one session.

    The session runs in ``workdir`` with ``prompt`` as its task and
    ``instructions`` as its standing instructions. ``tools`` is the command of
    an MCP server on stdin and stdout, which the session gets as the
    ``diagnosis`` server; the agent answers through its ``submit_answer``
    tool. Logs go to ``log_dir``. Raises :class:`~honing.core.HoningError` when
    the session could not run, so the episode is tried again on a rerun.
    """

    def diagnose(
        self, prompt: str, workdir: Path, *, instructions: str, tools: Sequence[str], log_dir: Path
    ) -> AgentSession: ...


@dataclass(frozen=True)
class AgentDiagnosisRun:
    """Diagnoses each episode in one agent session, in the ``agent`` mode, with the run loop of :class:`DiagnosisRun`.

    A session's working directory is a fresh temporary directory holding only
    :data:`TRACE_FILE`, the episode's text. ``tools(episode, workdir, answer)``
    is the command of the session's MCP server, which writes the last accepted
    answer to ``answer``: ``scripts/system2/diagnosis_tools.py`` for a tank run.
    The agent gets ``prompt`` as its task and :data:`AGENT_INSTRUCTIONS` as its
    instructions, and a record's prompt checksum covers both. After the session,
    the working directory is copied to ``sessions/<episode>/workdir`` under the
    run's directory, beside the agent's logs and ``answer.json``. A session that
    leaves no valid answer saves the episode as invalid, with its answer or its
    last text as the raw reply.

    When a tool withholds an answer, because it held a forbidden term, the
    server writes :data:`WITHHELD_FILE` beside the answer and ends the session
    for the agent. Which probes trip the check can depend on the label, so the
    session's answer is discarded and the episode refused: the run stops with
    the status ``refused`` and no record, as a chat run is refused before its
    first call, and the session's cost stays counted.

    ``tool_settings(episode)`` is what the episode's tools give the agent, as
    JSON-native values: for a tank run, whether it has a probe tool, the
    recording's identity and the checksums of the weights a probe can ask. A
    record keeps its checksum as ``probes_sha256``, so a rerun refuses records
    made with other tools, as it refuses those made from another text.

    The forbidden terms are searched for in what the agent is given before its
    session, the prompt, the instructions and the episode's text. What the agent
    finds during its session is the tools' to check. ``agent_settings`` is what
    a record keeps of the agent and must hold no key. A dollar cap needs an agent
    whose ``prices_replies()`` is true.
    """

    agent: DiagnosisAgent
    agent_settings: Mapping[str, object]
    prompt: str
    schema: AnswerSchema
    tools: Callable[[Episode, Path, Path], Sequence[str]]
    tool_settings: Callable[[Episode], Mapping[str, object]] = lambda episode: {}
    forbidden_terms: tuple[str, ...] = ()
    max_total_tokens: int | None = None
    max_usd: float | None = None

    def __post_init__(self) -> None:
        require(bool(self.prompt.strip()), "the prompt is empty")
        require(all(term.strip() for term in self.forbidden_terms), "a forbidden term must not be blank")
        require(self.max_total_tokens is None or self.max_total_tokens > 0, "max_total_tokens must be > 0")
        require(self.max_usd is None or self.max_usd > 0.0, "max_usd must be > 0")
        if self.max_usd is not None:
            prices = getattr(self.agent, "prices_replies", None)
            require(callable(prices) and prices(), "a dollar cap needs an agent whose sessions carry a price")

    def run(self, episodes: Sequence[Episode], out_dir: Path) -> dict[str, object]:
        """Diagnose every episode not yet in ``out_dir``, then write and return the summary."""
        unsafe = [episode.episode_id for episode in episodes if not _SAFE_ID.fullmatch(episode.episode_id)]
        require(not unsafe, f"an agent run names a directory after each episode, so ids must be safe: {unsafe}")
        plan = _Plan(
            mode=AGENT_MODE,
            model=dict(self.agent_settings),
            prompt_sha256=sha256(self.prompt + "\n\n" + AGENT_INSTRUCTIONS),
            schema_sha256=sha256(self.schema.text),
            examples=(),
            examples_sha256=None,
            forbidden_terms=self.forbidden_terms,
            max_total_tokens=self.max_total_tokens,
            max_usd=self.max_usd,
            given=lambda episode: [self.prompt, AGENT_INSTRUCTIONS, episode.text],
            diagnose=self._diagnose,
            probes_sha256=lambda episode: sha256(canonical(dict(self.tool_settings(episode)))),
        )
        return _run(plan, episodes, out_dir)

    def _diagnose(self, episode: Episode, spend: _Spend, out_dir: Path) -> tuple[Diagnosis | None, str | None]:
        sessions = (out_dir / "sessions").resolve()
        session_dir = sessions / episode.episode_id
        # The id check keeps this a child of sessions/, and so does this check, before anything is deleted.
        require(session_dir.resolve().parent == sessions, f"episode {episode.episode_id!r} names no session directory")
        # A session that failed to run left no record, so a rerun starts its directory again.
        shutil.rmtree(session_dir, ignore_errors=True)
        session_dir.mkdir(parents=True)
        answer = session_dir / "answer.json"
        workdir = Path(tempfile.mkdtemp(prefix="diagnosis-"))
        try:
            (workdir / TRACE_FILE).write_text(episode.text, encoding="utf-8")
            try:
                session = self.agent.diagnose(
                    self.prompt,
                    workdir,
                    instructions=AGENT_INSTRUCTIONS,
                    tools=self.tools(episode, workdir, answer),
                    log_dir=session_dir,
                )
            except HoningError:
                _refuse_if_withheld(episode, session_dir)
                raise
            spend.add(session.input_tokens, session.output_tokens, session.cost_usd)
            shutil.copytree(workdir, session_dir / "workdir")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        _refuse_if_withheld(episode, session_dir)
        if not answer.exists():
            return None, session.final_text or "the session submitted no answer"
        text = answer.read_text(encoding="utf-8")
        diagnosis, _ = self.schema.parse(text, episode.episode_id)
        return diagnosis, None if diagnosis is not None else text


def _refuse_if_withheld(episode: Episode, session_dir: Path) -> None:
    if (session_dir / WITHHELD_FILE).exists():
        raise EpisodeRefusedError(
            f"episode {episode.episode_id}: a tool withheld an answer holding a forbidden term, so the session was "
            f"ended and the episode refused; see {session_dir}"
        )


@dataclass(frozen=True)
class _Plan:
    """What the run loop needs from a run: its settings, what it gives the model, and how it diagnoses one episode.

    ``given(episode)`` is every text the model is given for ``episode``, which
    is searched for the forbidden terms before any call. ``probes_sha256(episode)``
    is what a record keeps of the episode's probes, and a rerun refuses a record
    whose value differs. ``diagnose(episode,
    spend, out_dir)`` returns the diagnosis, or ``None`` and the raw reply, and
    adds each reply's cost to ``spend`` as it arrives.
    """

    mode: str
    model: Mapping[str, object]
    prompt_sha256: str
    schema_sha256: str
    examples: tuple[Example, ...]
    examples_sha256: str | None
    forbidden_terms: tuple[str, ...]
    max_total_tokens: int | None
    max_usd: float | None
    given: Callable[[Episode], Sequence[str]]
    diagnose: Callable[[Episode, _Spend, Path], tuple[Diagnosis | None, str | None]]
    probes_sha256: Callable[[Episode], str | None]

    def settings(self) -> tuple[object, ...]:
        """What a record or a summary must share with this run: mode, model, and prompt, schema and examples."""
        # The model is compared as JSON, since a setting given as a tuple reads back as a list.
        model = json.loads(json.dumps(dict(self.model)))
        return (self.mode, model, self.prompt_sha256, self.schema_sha256, self.examples_sha256)


def _probes_sha256(mode: str, episode: Episode) -> str | None:
    return sha256(episode.probes) if is_probe_mode(mode) and episode.probes is not None else None


def _run(plan: _Plan, episodes: Sequence[Episode], out_dir: Path) -> dict[str, object]:
    """Diagnose every episode not yet in ``out_dir``, then write and return the summary."""
    _check(plan, episodes)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = _load(plan, out_dir / DIAGNOSES_FILE, {episode.episode_id: episode for episode in episodes})
    unrecorded = _unrecorded(plan, out_dir / SUMMARY_FILE)
    totals, causes = _Spend(), Counter(record.cause for record in done.values())
    totals.merge(unrecorded)
    for record in done.values():
        totals.add(record.input_tokens, record.output_tokens, record.cost_usd, record.attempts)
    status, error = "complete", None
    with (out_dir / DIAGNOSES_FILE).open("a", encoding="utf-8") as rows:
        for episode in episodes:
            if episode.episode_id in done:
                continue
            status = _stop_reason(plan, totals)
            if status != "complete":
                break
            spend = _Spend()
            try:
                diagnosis, raw_reply = plan.diagnose(episode, spend, out_dir)
            except HoningError as failure:
                # A failed call leaves the episode undiagnosed, so a rerun tries it again. The replies before
                # it were paid for, so they count toward the caps, in this run and every rerun.
                unrecorded.merge(spend)
                totals.merge(spend)
                status, error = "refused" if isinstance(failure, EpisodeRefusedError) else "chat_error", str(failure)
                break
            record = DiagnosisRecord(
                episode_id=episode.episode_id,
                mode=plan.mode,
                model=plan.model,
                prompt_sha256=plan.prompt_sha256,
                schema_sha256=plan.schema_sha256,
                input_sha256=sha256(episode.text),
                probes_sha256=plan.probes_sha256(episode),
                examples_sha256=plan.examples_sha256,
                input_tokens=spend.input_tokens,
                output_tokens=spend.output_tokens,
                cost_usd=spend.cost_usd,
                attempts=spend.attempts,
                diagnosis=diagnosis,
                raw_reply=raw_reply,
            )
            rows.write(canonical(record.to_json()) + "\n")
            rows.flush()
            totals.merge(spend)
            causes[record.cause] += 1
    summary: dict[str, object] = {
        "status": status,
        "mode": plan.mode,
        "episodes": len(episodes),
        "diagnosed": sum(causes.values()),
        "causes": {cause: causes[cause] for cause in (*get_args(Cause), INVALID)},
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
        "cost_usd": totals.cost_usd,
        "attempts": totals.attempts,
        "unrecorded": unrecorded.to_json(),
        "max_total_tokens": plan.max_total_tokens,
        "max_usd": plan.max_usd,
        "model": dict(plan.model),
        "prompt_sha256": plan.prompt_sha256,
        "schema_sha256": plan.schema_sha256,
        "examples_sha256": plan.examples_sha256,
    }
    if error is not None:
        summary["error"] = error
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _check(plan: _Plan, episodes: Sequence[Episode]) -> None:
    """Refuse, before any call, episodes the run cannot diagnose or whose requests would leak a term."""
    ids = [episode.episode_id for episode in episodes]
    repeated = sorted(name for name, count in Counter(ids).items() if count > 1)
    require(not repeated, f"episode ids must be unique, repeated: {repeated}")
    if is_probe_mode(plan.mode):
        missing = [episode.episode_id for episode in episodes if episode.probes is None]
        require(not missing, f"the {plan.mode} mode needs probe results for every episode, missing: {missing}")
    texts = {sha256(episode.text) for episode in episodes}
    leaked = [
        example.episode_id for example in plan.examples if example.episode_id in ids or sha256(example.text) in texts
    ]
    require(not leaked, f"examples taken from episodes under diagnosis: {leaked}")
    hits = []
    for episode in episodes:
        request = "\n".join(plan.given(episode)).lower()
        terms = [term for term in plan.forbidden_terms if term.lower() in request]
        if terms:
            hits.append(f"{episode.episode_id} ({', '.join(terms)})")
    require(not hits, f"requests contain forbidden terms, so no call was made: {'; '.join(hits)}")


def _load(plan: _Plan, path: Path, episodes: Mapping[str, Episode]) -> dict[str, DiagnosisRecord]:
    """The records already in ``path``; refuses any this run would not have made the same way."""
    if not path.exists():
        return {}
    done: dict[str, DiagnosisRecord] = {}
    settings = plan.settings()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            record = DiagnosisRecord.from_json(json.loads(line))
        except (json.JSONDecodeError, ContractError) as error:
            raise ContractError(f"{path}:{number} is not a diagnosis record: {error}") from None
        where = f"{path}:{number} ({record.episode_id})"
        require(record.episode_id not in done, f"{where} repeats an episode")
        require(record.episode_id in episodes, f"{where} is not one of this run's episodes")
        episode = episodes[record.episode_id]
        require(
            (record.mode, dict(record.model), record.prompt_sha256, record.schema_sha256, record.examples_sha256)
            == settings,
            f"{where} was made with another mode, model, prompt, schema or examples",
        )
        require(
            (record.input_sha256, record.probes_sha256) == (sha256(episode.text), plan.probes_sha256(episode)),
            f"{where} was made from another text, other probe results or other tools",
        )
        done[record.episode_id] = record
    return done


def _unrecorded(plan: _Plan, path: Path) -> _Spend:
    """The spend on replies with no record, from the summary a run here wrote last."""
    if not path.exists():
        return _Spend()
    names = ("mode", "model", "prompt_sha256", "schema_sha256", "examples_sha256")
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        settings = tuple(summary[name] for name in names)
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ContractError(f"{path} is not a diagnosis summary: {error}") from None
    require(
        settings == plan.settings(),
        f"{path} was written by a run with another mode, model, prompt, schema or examples",
    )
    spent = summary.get("unrecorded", {})
    try:
        unrecorded = _Spend(**spent)
    except TypeError as error:
        raise ContractError(f"{path}'s unrecorded spend does not have the expected fields: {error}") from None
    require(
        all(isinstance(count, int) and count >= 0 for count in (unrecorded.input_tokens, unrecorded.output_tokens))
        and isinstance(unrecorded.attempts, int)
        and unrecorded.attempts >= 0,
        f"{path}'s unrecorded token and attempt counts must be integers >= 0",
    )
    return unrecorded


def _stop_reason(plan: _Plan, totals: _Spend) -> str:
    if plan.max_total_tokens is not None and totals.input_tokens + totals.output_tokens >= plan.max_total_tokens:
        return "token_cap"
    if plan.max_usd is not None:
        if totals.cost_usd is None:
            return "unpriced"
        if totals.cost_usd >= plan.max_usd:
            return "dollar_cap"
    return "complete"


__all__ = [
    "AGENT_INSTRUCTIONS",
    "AGENT_MODE",
    "MODES",
    "TRACE_FILE",
    "WITHHELD_FILE",
    "AgentDiagnosisRun",
    "AgentSession",
    "AnswerSchema",
    "Cause",
    "DiagnosedDecision",
    "Diagnosis",
    "DiagnosisAgent",
    "DiagnosisRecord",
    "DiagnosisRun",
    "Episode",
    "EpisodeRefusedError",
    "Example",
    "schema_violation",
]

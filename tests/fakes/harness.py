"""Harness fakes: an agent whose score is its weights' quality plus a bonus for checking its work."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from honing.core import (
    ChatMessage,
    ChatReply,
    ContractError,
    DecisionQuestion,
    DecisionSample,
    DecisionTrace,
    EpisodeOutcome,
    EpisodeRecord,
    EvaluationResult,
    EvolveContext,
    Grade,
    HarnessFile,
    HarnessFileKind,
    HarnessProposal,
    HarnessSpec,
    MethodRequirements,
    PolicyEndpoint,
    PolicyRef,
    ProposeResult,
    RunnerSupport,
    SelectionDecision,
    Task,
    TraceEvent,
)
from honing.harness.diagnosis import AgentSession
from honing.release import WinLossSelector
from tests.fakes.model import FakeWorld

INSTRUCTIONS_PATH = "CLAUDE.md"

SEED_HARNESS = HarnessSpec(
    agent="claude_code", files=((INSTRUCTIONS_PATH, HarnessFile(kind="instructions", content="Solve the task.\n")),)
)


class FakeEpisodeRunner:
    """Runs no agent. The final output reports the answer's quality and whether the agent verified it."""

    def __init__(
        self,
        world: FakeWorld,
        instruction_bonus: float = 0.05,
        file_kinds: frozenset[HarnessFileKind] = frozenset({"instructions", "skill"}),
    ) -> None:
        self.world = world
        self.bonus = instruction_bonus
        self.support = RunnerSupport(agents=frozenset({"claude_code"}), file_kinds=file_kinds, programmable_loop=False)
        self.runs = 0

    async def run(self, spec: HarnessSpec, task: Task, policy: PolicyRef) -> EpisodeOutcome:
        self.runs += 1
        quality = self.world.quality[policy.checkpoint.checksum]
        verifies = any(file.kind == "instructions" and "verify" in file.content.lower() for _, file in spec.files)
        quality = round(min(1.0, quality + (self.bonus if verifies else 0.0)), 6)
        return EpisodeOutcome(
            task_id=task.task_id,
            spec_id=spec.spec_id,
            policy_checksum=policy.checkpoint.checksum,
            exit_code=0,
            final_output=f"quality={quality} verified={int(verifies)}",
            transcript_location=f"fake://transcripts/{spec.spec_id}/{task.task_id}",
        )


class FakeTaskGrader:
    """Reads the score the fake runner reported, and gives feedback when the agent did not verify."""

    def __init__(self) -> None:
        self.grades = 0

    async def grade(self, task: Task, outcome: EpisodeOutcome) -> Grade:
        self.grades += 1
        fields = dict(part.split("=", 1) for part in outcome.final_output.split() if "=" in part)
        if "quality" not in fields or "verified" not in fields:
            # An agent that failed or was refused reports no score; that is a failed episode, not a crash.
            return Grade(score=0.0, feedback=f"no score in the agent's output: {outcome.final_output[:200]!r}")
        verified = fields["verified"] == "1"
        return Grade(
            score=float(fields["quality"]),
            feedback=None if verified else "answered without checking the result",
        )


class AppendInstructionMethod:
    """Adds a verification instruction once, then has nothing more to propose."""

    name = "append_instruction"
    state_schema_version = 1

    def __init__(self) -> None:
        self.requires = MethodRequirements(file_kinds=frozenset({"instructions"}))
        self.selector = WinLossSelector()

    def initial_state(self, seed: HarnessSpec) -> Mapping[str, object]:
        return {"schema_version": self.state_schema_version, "proposals": 0, "accepted": 0, "attempts": 0}

    def propose(self, context: EvolveContext) -> ProposeResult:
        state = {**context.state, "attempts": int(str(context.state["attempts"])) + 1}
        current = context.current.get(INSTRUCTIONS_PATH)
        text = "" if current is None else current.content
        if "verify" in text.lower():
            return ProposeResult(proposal=None, state=state)
        spec = context.current.with_file(
            INSTRUCTIONS_PATH, HarnessFile(kind="instructions", content=text + "Verify the result before answering.\n")
        )
        return ProposeResult(
            proposal=HarnessProposal(spec=spec, note="ask the agent to verify its result"), state=state
        )

    def record(
        self,
        state: Mapping[str, object],
        proposal: HarnessProposal,
        evaluation: EvaluationResult,
        decision: SelectionDecision,
    ) -> Mapping[str, object]:
        return {
            **state,
            "proposals": int(str(state["proposals"])) + 1,
            "accepted": int(str(state["accepted"])) + int(decision.selected),
        }


class FakeChatModel:
    """Returns scripted replies in order and records every conversation it was sent."""

    def __init__(self, replies: Sequence[str], cost_per_call: float | None = None) -> None:
        self._replies = list(replies)
        self._cost = cost_per_call
        self.conversations: list[tuple[ChatMessage, ...]] = []

    def prices_replies(self) -> bool:
        """Whether every reply carries a price, which a dollar budget needs."""
        return self._cost is not None

    def complete(self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float) -> ChatReply:
        if not self._replies:
            raise ContractError("the fake chat model has no scripted replies left")
        self.conversations.append(tuple(messages))
        text = self._replies.pop(0)
        return ChatReply(
            text=text,
            input_tokens=sum(len(message.content.split()) for message in messages),
            output_tokens=len(text.split()),
            cost_usd=self._cost,
        )


class DiagnosisChatModel:
    """Answers every diagnosis request with one valid answer, and checks where probe results appear.

    With ``expect_probes`` it refuses a request whose episode turn holds no
    probe results, and without it one that holds any, so a run in the wrong
    mode fails instead of passing quietly.
    """

    def __init__(self, expect_probes: bool, cause: str = "uncertain") -> None:
        self._expect_probes = expect_probes
        self._answer = json.dumps({"cause": cause, "confidence": 0.5, "explanation": "scripted"})

    def complete(self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float) -> ChatReply:
        if ('"probe_results":' in messages[-1].content) != self._expect_probes:
            raise ContractError(f"the request {'lacks' if self._expect_probes else 'holds'} probe results")
        return ChatReply(self._answer, input_tokens=sum(len(m.content.split()) for m in messages), output_tokens=8)


def diagnosis_chat(context: object, expect_probes: bool, cause: str = "uncertain") -> DiagnosisChatModel:
    """The diagnoser's scripted model for ``scripts/system2/diagnose.py --chat-factory``."""
    return DiagnosisChatModel(expect_probes, cause)


class ScriptedDiagnosisAgent:
    """Speaks MCP to the episode's tool server as a Claude Code session would, runs scripted probes, and answers.

    It starts the server from ``tools``, lists its tools, calls ``probe`` once
    per entry of ``probes`` and refuses an answer that holds a 64-hex digest or
    names no rows file it can read in the working directory, then submits an
    answer with ``cause``. ``probes`` needs the server to offer ``probe``.
    Each session reports ``tokens_per_session`` input tokens and no cost.
    """

    def __init__(self, probes: Sequence[Mapping[str, object]] = (), cause: str = "uncertain") -> None:
        self._probes = list(probes)
        self._cause = cause
        self.sessions: list[dict[str, object]] = []

    tokens_per_session = 100

    def diagnose(
        self, prompt: str, workdir: Path, *, instructions: str, tools: Sequence[str], log_dir: Path
    ) -> AgentSession:
        server = subprocess.Popen(list(tools), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert server.stdin is not None and server.stdout is not None
        calls = iter(range(1, 1_000))

        def request(method: str, params: Mapping[str, object]) -> dict:
            message = {"jsonrpc": "2.0", "id": next(calls), "method": method, "params": dict(params)}
            server.stdin.write(json.dumps(message) + "\n")  # type: ignore[union-attr]
            server.stdin.flush()  # type: ignore[union-attr]
            return json.loads(server.stdout.readline())["result"]  # type: ignore[union-attr]

        try:
            request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}})
            listed = [tool["name"] for tool in request("tools/list", {})["tools"]]
            answers = []
            for arguments in self._probes:
                if "probe" not in listed:
                    raise ContractError(f"the tool server offers no probe tool, only {listed}")
                result = request("tools/call", {"name": "probe", "arguments": dict(arguments)})
                text = result["content"][0]["text"]
                if result["isError"] or re.search(r"\b[0-9a-f]{64}\b", text):
                    raise ContractError(f"the probe failed or showed a digest: {text[:300]}")
                rows = workdir / json.loads(text)["rows_file"]
                if not rows.read_text(encoding="utf-8").strip():
                    raise ContractError(f"the probe wrote no rows to {rows}")
                answers.append(json.loads(text))
            answer = {"cause": self._cause, "confidence": 0.5, "explanation": f"scripted after {len(answers)} probes"}
            submitted = request("tools/call", {"name": "submit_answer", "arguments": answer})
            if submitted["isError"]:
                raise ContractError(f"the answer was refused: {submitted['content'][0]['text']}")
        finally:
            server.stdin.close()
            server.wait(timeout=30)
        self.sessions.append({"prompt": prompt, "tools": listed, "probes": answers})
        return AgentSession(input_tokens=self.tokens_per_session, output_tokens=10, final_text="done")


def diagnosis_agent(
    context: object, probes: Sequence[Mapping[str, object]] = (), cause: str = "uncertain"
) -> ScriptedDiagnosisAgent:
    """The diagnoser's scripted agent for ``scripts/system2/diagnose.py --agent-factory``."""
    return ScriptedDiagnosisAgent(probes, cause)


class FakeTraceSource:
    """Reads one decision per episode: whether to check the answer, given the grade's score as its probability."""

    def __init__(self) -> None:
        self.reads = 0

    def traces(self, record: EpisodeRecord, *, release_id: str | None = None) -> tuple[DecisionTrace, ...]:
        self.reads += 1
        if record.outcome.failure is not None:
            return ()
        check = 0.5 if record.grade is None else record.grade.score
        question = DecisionQuestion("choice", "Check the answer?", (("check", "Check it."), ("finish", "Finish.")))
        decision = DecisionSample(
            parts=(("task", (f"Task {record.task_id}.",)),),
            questions=(("verify", question),),
            chosen=(("verify", "check" if check >= 0.5 else "finish"),),
            behavior_probs=(("verify", (("check", check), ("finish", 1.0 - check))),),
            source_release=release_id,
            source_harness=record.spec_id,
        )
        event = TraceEvent(1.0, f"the episode ended: {record.outcome.final_output}")
        return (
            DecisionTrace(
                episode_id=record.task_id,
                step=0,
                time_seconds=0.0,
                decision=decision,
                events=(event,),
                outcome=record.outcome.final_output,
                grade=record.grade,
                policy_checksum=record.policy_checksum,
            ),
        )


class FakeProposerAgent:
    """Runs ``script`` on the working directory, as a coding agent would edit it, and returns its exit code."""

    def __init__(self, script: Callable[[Path], int] | None = None) -> None:
        self._script = script
        self.calls: list[tuple[str, Path, str]] = []

    def run(self, prompt: str, workdir: Path, *, instructions: str) -> int:
        self.calls.append((prompt, workdir, instructions))
        return 0 if self._script is None else self._script(workdir)


class StaticPolicyEndpoints:
    """Maps checkpoint checksums to endpoints fixed at construction."""

    def __init__(self, endpoints: Mapping[str, PolicyEndpoint]) -> None:
        self._endpoints = dict(endpoints)

    def resolve(self, policy: PolicyRef) -> PolicyEndpoint:
        try:
            return self._endpoints[policy.checkpoint.checksum]
        except KeyError:
            raise ContractError(f"no engine serves checkpoint {policy.checkpoint.checksum!r}") from None


class RuleRunner(FakeEpisodeRunner):
    """Scores each task from which instruction lines the harness holds, so candidates win different tasks.

    A task's score is the weights' quality plus the weight each present line
    carries for the task's family, clamped to [0, 1]. A line can help one family
    and hurt another, which is what gives GEPA non-trivial Pareto fronts. A
    training task ``train-<family>-<n>`` scores as its family does. Every weight
    is a multiple of 1/8, so sums of scores are exact on every Python version
    and a tie is a tie everywhere.
    """

    def __init__(self, world: FakeWorld, weights: Mapping[str, Mapping[str, float]]) -> None:
        super().__init__(world)
        self.weights = {line: dict(by_family) for line, by_family in weights.items()}

    async def run(self, spec: HarnessSpec, task: Task, policy: PolicyRef) -> EpisodeOutcome:
        self.runs += 1
        family = task.task_id.removeprefix("train-").split("-")[0]
        lines = {
            line.strip() for _, file in spec.files if file.kind == "instructions" for line in file.content.splitlines()
        }
        bonus = sum(by_family.get(family, 0.0) for line, by_family in self.weights.items() if line in lines)
        quality = min(1.0, max(0.0, self.world.quality[policy.checkpoint.checksum] + bonus))
        # "verified" is whether any present line helps this family; the grader's feedback reads it.
        helped = any(by_family.get(family, 0.0) > 0 for line, by_family in self.weights.items() if line in lines)
        return EpisodeOutcome(
            task_id=task.task_id,
            spec_id=spec.spec_id,
            policy_checksum=policy.checkpoint.checksum,
            exit_code=0,
            final_output=f"quality={quality} verified={int(helped)}",
        )


class LineEditChatModel:
    """A reflection model that applies scripted line edits, in a cycle, to the instruction it is shown.

    The current instruction is read from the first fenced block of the prompt,
    where upstream's default template puts it. An edit is ``("add", line)``,
    ``("drop", line)``, or ``("keep", "")``; adding a line already present, or
    keeping, returns the current text unchanged.
    """

    def __init__(self, edits: Sequence[tuple[str, str]]) -> None:
        if not edits:
            raise ContractError("the line-edit chat model needs at least one edit")
        self._edits = tuple(edits)
        self.conversations: list[tuple[ChatMessage, ...]] = []

    def complete(self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float) -> ChatReply:
        prompt = messages[-1].content
        current = prompt.split("```\n", 1)[1].split("\n```", 1)[0]
        action, line = self._edits[len(self.conversations) % len(self._edits)]
        self.conversations.append(tuple(messages))
        lines = [text for text in current.splitlines() if text.strip()]
        if action == "add" and line not in lines:
            lines.append(line)
        elif action == "drop":
            lines = [text for text in lines if text != line]
        elif action not in ("add", "keep"):
            raise ContractError(f"unknown edit {action!r}")
        text = "```\n" + "\n".join(lines) + "\n```"
        return ChatReply(text=text, input_tokens=len(prompt.split()), output_tokens=len(text.split()), cost_usd=None)

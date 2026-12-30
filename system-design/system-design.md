# Honing — System Design

The subsystem contracts, how they couple, the rules every move passes, and what runs when.

Read [`README.md`](README.md) first for what Honing is, why Slime is its one training
dependency, and how it compares to the surrounding stack. This document is the design
others build against. Where a contract is already code, the section links to it.

**Contents**

1. [Design principles](#1-design-principles)
2. [The subsystems](#2-the-subsystems)
3. [How they couple](#3-how-they-couple)
4. [Lifecycles](#4-lifecycles)
5. [HTTP surface](#5-http-surface)
6. [Configuration](#6-configuration)
7. [Implementation steps](#7-implementation-steps)
8. [Open questions](#8-open-questions)
9. [The walking skeleton](#9-the-walking-skeleton)

---

## 1. Design principles

Five rules decide most of the structure below. The first four are established practice
for continual-learning infrastructure; the fifth is what Honing adds.

**P1 — One spine, planes meet only through contracts.** Every plane is assembled onto
one campaign and its release chain. No plane calls another directly; each depends only
on the types and protocols in `honing/core`. This is why a plane can be developed,
faked, tested, and replaced on its own.

**P2 — Candidates are uniform.** Anything that wants to change what is served becomes an
`UpdateCandidate`, is judged by one gate, and settles through one release chain. Training
steps, prunes, quantizations, and harness changes all take this path. *This is the single
decision that keeps Honing's scope tractable* — compression inherits evaluation,
publication, and rollback instead of reimplementing them.

**P3 — Durable before destructive.** The commit record of a change reaches disk before
the head moves, before any record is compacted, and before any checkpoint is deleted. A
crash mid-commit is recoverable by construction.

**P4 — Version-frozen attribution.** A sample names the release and the harness that
produced it. A batch that spans releases or harnesses is refused whole, because rewards
earned under different weights or different harnesses are not comparable.

**P5 — Capacity and precision are reversible dimensions.** Model size and numeric
precision are not fixed at boot. They are proposed, measured, published, and — when a
change turns out wrong — rolled back like weights. Every reduction records its plan on
the release that applied it.

### 1.1 The dependency boundary

- `honing/core` imports only the standard library, so every plane can depend on it
  without pulling in a framework.
- Planes depend on `honing.core` and never on each other.
- Only `honing/backends/` may import a training framework. Slime is the one such
  dependency.

[`tests/contracts/test_boundaries.py`](../tests/contracts/test_boundaries.py) enforces
all three.

The Craftax, Griddly and REA-Issac game runtimes live in `integrations/`.
Their Honing adapters in `honing/backends/` own tasks, harnesses, model requests,
runners and graders. The runtime modules import no Honing code.
[`integrations/README.md`](../integrations/README.md) lists the locations,
Python package contents and source checks used by replay.

---

## 2. The subsystems

### 2.1 Core — the contracts

[`honing/core`](../honing/core/__init__.py) holds value types and protocols only. Value
types are frozen dataclasses that validate themselves on construction and raise
`ContractError`, so an impossible value never exists long enough to reach a trainer.

| Module | Holds |
|---|---|
| `structure` | `StructureAddress` (layer, expert, attention head, FFN channels, hidden channels, parameter mask) and `ArchitectureSpec` |
| `numerics` | `QuantScheme`, `NumericsPolicy` |
| `weights` | `CheckpointRef`, `ModelSnapshot`, `ServingWeights`, the master weight format |
| `data` | `DataContract`, `PolicySample`, `PreferencePair`, `DecisionQuestion`, `DecisionSample`, `TrainingBatch` |
| `training` | `TrainJobSpec`, `UpdatePolicy`, `TeacherRef`, `RecoverySpec`, `DirectionEditSpec`, `ALGORITHM_REQUIREMENTS` |
| `compression` | `ImportanceMap`, `CompressionBudget`, `PrunePlan`, `QuantizePlan`, `CompressionStep` |
| `harness` | `HarnessSpec`, `Task`, `EpisodeOutcome`, `Grade`, `EpisodeRecord`, `ProposeResult`, `HarnessMoveConfig`, `RunnerSupport`, `MethodRequirements` |
| `traces` | `DecisionTrace`, `TraceEvent`: one decision of an episode and what followed it |
| `chat`, `endpoints`, `state` | `ChatMessage`, `ChatReply`; `PolicyEndpoint`; the rules for method and scheduler state (`validate_method_state`, `keyed_method_state`, `validate_scheduler_state`) |
| `candidate` | `UpdateCandidate`, `PolicyRef`, `EvaluationResult`, `SelectionDecision` |
| `release` | `HoneRelease` |
| `backend` | `BackendSupport` |
| `schedule` | `Move`, `StepRecord`, `CampaignState` |
| `protocols` | every plane protocol (listed per plane below) |

### 2.2 Model Source — where the initial model comes from

```python
class ModelSource(Protocol):
    def materialize(self, work_dir: Path) -> ModelSnapshot: ...
```

A campaign starts from either an open checkpoint used as-is, or a large model the
Compression plane thins first (`CompressedInit`, planned). Either way the result is
release 0, and its master weights are **Hugging Face safetensors** — the one master
format every editor, quantizer, and trainer in Honing reads. A `CompressedInit` records
its plans on release 0, so a model that arrived thinned is as traceable as one thinned
later.

### 2.3 Data Plane — two sources, one batch type

```python
class DataProvider(Protocol):
    def next_batch(self, contract: DataContract) -> TrainingBatch | None: ...

class RolloutProvider(Protocol):
    def collect(self, tasks, policy: PolicyRef, harness: HarnessSpec | None,
                release_id: str | None, samples_per_task: int) -> TrainingBatch: ...
```

Offline datasets (SFT corpora, preference pairs, distillation sets) and online feedback
both produce a `TrainingBatch`, and **the trainer cannot tell which one fed it**. Each
algorithm declares the `DataContract` it consumes — token sequences, on-policy samples,
grouped on-policy samples, or preference pairs — and the campaign checks the batch against
it before training starts.

A decision model (a Jev-style System 1 model) trains on `typed_decisions`. Each
`DecisionSample` holds the state, the typed questions asked about it with their options, and the
option chosen. A rollout's samples also hold the behavior probabilities, the reward, and a group. `sft` and `grpo` accept this
contract when a job names it (`TrainJobSpec.contract`), and run on a local trainer. A backend
lists the contracts it can train on (`BackendSupport.contracts`), so a decision job never
reaches a language-model trainer. Decision samples carry the same release and harness
attribution, so changing the questions a model is asked invalidates older samples.

Rollout samples carry `source_release` and `source_harness`; offline samples carry
neither. That attribution is what the `batch_from_one_release` rule reads (P4).
A decision whose option was chosen by someone other than the acting policy names
them in `label_source`: a teacher, or System 2 correcting a decision it blamed on
the weights. Those corrected decisions carry the release and harness they were
diagnosed under, and their provider refuses to mix releases in one batch.

### 2.4 Train Plane — five independent choices

```python
@dataclass(frozen=True)
class TrainJobSpec:
    algorithm: AlgorithmName          # sft | distill | opd | gkd | ppo | grpo | dpo | direction_edit | weight_edit
    update_policy: UpdatePolicy       # full | lora | param_subset | sparse_mask
    numerics: NumericsPolicy          # bf16 | fp8 | fake_quant_qat (with its QuantScheme)
    rollout: RolloutKind              # none | direct | harness
    teacher: TeacherRef | None        # lineage | release | external, served by an engine or in process
```

[`ALGORITHM_REQUIREMENTS`](../honing/core/training.py) states what each algorithm needs
and which executor runs it. The campaign checks a job against it before calling any
trainer.

Every algorithm below is declared, but only the ones a trainer lists in its
`BackendSupport` can run. The last column says which trainer that is today. A job naming
an algorithm no trainer lists, such as `ppo` or `dpo`, is refused before its step starts
(`<trainer> cannot run <algorithm>`).

| `algorithm` | Consumes | Rollout | Teacher | Executor | How Slime runs it | In code today |
|---|---|:---:|:---:|---|---|---|
| `sft` | token sequences | ✗ | ✗ | slime | native `--loss-type sft_loss` | `SlimeTrainer`; on typed decisions, `LocalJevTrainer`, `NanoJevTrainer` and `KevTrainer` |
| `distill` | token sequences | ✗ | ✓ | slime | custom-loss hook | not yet: no trainer runs it |
| `opd` | on-policy samples | ✓ | ✓ | slime | native `--use-opd`: an `in_process` teacher loads beside the student (`--opd-type megatron`); an `engine` teacher's scores arrive with the samples (`teacher_logprobs`, `--opd-type sglang`). Self-distillation is the student itself scored under privileged context: `TeacherRef(kind="lineage", ref="self", placement="engine")` | `SlimeTrainer` |
| `gkd` | on-policy samples | ✓ | ✓ | slime | custom-loss hook | not yet: no trainer runs it |
| `ppo` | on-policy samples with rewards | ✓ | ✗ | slime | native estimator | not yet: Slime has the estimator, `SlimeTrainer` does not pass it |
| `grpo` | grouped samples with rewards | ✓ | ✗ | slime | native estimator | `SlimeTrainer`; on typed decisions, `LocalJevTrainer`, `NanoJevTrainer` and `KevTrainer` |
| `dpo` | preference pairs | ✗ | ✗ | local | — Slime's data flow has no preference-pair path | not yet: `backends/local_dpo` is planned (§7, step 9) |
| `direction_edit` | typed decisions | ✗ | ✗ | local | — feature-derived parameter operations | `NanoJevDirectionEditTrainer`, NanoJev only |
| `weight_edit` | no batch; configured parameter operations | ✗ | ✗ | local | — general checkpoint editor | `WeightEditTrainer` |

[`WeightEditTrainer`](weight-edit.md) supports named tensor addition, scaling and replacement.
It uses the normal train move and release gate. `requires_batch=False` prevents data
collection for static `weight_edit` jobs; existing training algorithms still require data.

**Update policy.** `full` trains everything. `lora` passes Megatron's LoRA arguments
through Slime. `param_subset` selects parameters by name pattern, which Slime supports
natively. `sparse_mask` selects elements with the same `ParamMask` a pruning plan uses,
which makes masked training a reversible rehearsal for a structural cut; Slime has no
built-in path for it, so it runs through a train-step hook.

**Numerics.** `bf16` is the default. `fp8` trains in FP8 (experimental in Slime).
`fake_quant_qat` keeps BF16 master weights but quantizes them in the forward pass under
one `QuantScheme` (INT4 is beta in Slime), so the result tolerates exactly that scheme
when served.

**Teachers.** A teacher served by its own `engine` needs only a compatible tokenizer. One
loaded `in_process` shares the student's model definition and must have the same
architecture — a constraint Slime's in-process teacher mode imposes.

**Master format.** Slime trains from Megatron's `torch_dist` checkpoints. A `WeightConverter`
converts the master to `torch_dist` before each Slime job and back to safetensors after
it (Slime ships `tools/convert_hf_to_torch_dist.py`); the conversion never reaches a
release. For a large MoE this conversion is a real per-job cost (see §8).

**Backends declare what they support.**

```python
@dataclass(frozen=True)
class BackendSupport:
    name: str
    architectures: Literal["uniform", "heterogeneous"]
    train_numerics: frozenset[NumericsMode]
    weight_formats: frozenset[WeightFormat]
    algorithms: tuple[tuple[AlgorithmName, Literal["native", "hook", "unsupported"]], ...]

class Trainer(Protocol):
    support: BackendSupport
    def train(self, job: TrainJobSpec, base: ModelSnapshot, batch: TrainingBatch | None) -> TrainResult: ...
```

Two backends are planned for language models: `backends/slime` for everything but DPO
(today it runs `sft`, `opd` and `grpo`), and `backends/local_dpo` for DPO, not yet written.
v1 backends declare `uniform` architectures only.

Decision models have their own trainers, one per family: `backends/jev/trainer.py`
(`LocalJevTrainer`, Laya), `backends/jev/nanojev_trainer.py` (`NanoJevTrainer`) and
`backends/jev/kev_trainer.py` (`KevTrainer`). Each runs `sft` and `grpo` on
`typed_decisions` and declares `contracts={"typed_decisions"}`, so a campaign can use
one, and later replace it, through configuration alone. What they share lives in
`backends/jev/decision_training.py`: one example per question, deduplication and the
held-out validation split, cross-entropy with the best validation checkpoint kept for
`sft`, and for `grpo` a group-baseline advantage per decision, a clipped probability ratio
against probabilities the model recomputes before the first step, and the final weights
kept. A trainer file holds only its family's loading, encoding, optimizer and checkpoint
layout. `LocalJevTrainer` reproduces the RA2 experiment's training procedure, and with
deterministic kernels its weights are byte-identical to that code's
(`integrations/ra2/parity/`).

Code that names a Hugging Face checkpoint (its shards, checksum, parameter count and
snapshot) lives in `backends/hf_checkpoint.py`, which imports only the standard library
and `honing.core`, so the serving engine, the weight editor and the decision-model
loaders share one checkpoint identity without importing each other.

### 2.5 Compression Plane — pruning and quantization

The Compression plane has no dependency on training, serving, or a running campaign; the
campaign depends on *it*. It is usable as a standalone command (`hone compress`, planned),
as the `CompressedInit` pipeline, or in the loop.

**Pruning is three stages, each with its own registry**, so methods combine instead of
multiplying:

```python
class ImportanceScorer(Protocol):
    signal: SignalKind                 # telemetry | calibration | weights | gradients
    def score(self, model: ModelSnapshot, telemetry: UtilizationTelemetry | None) -> ImportanceMap: ...

class PruneSelector(Protocol):
    def select(self, importance: ImportanceMap, model: ModelSnapshot, budget: CompressionBudget) -> PrunePlan: ...

class ModelEditor(Protocol):
    def apply(self, model: ModelSnapshot, plan: PrunePlan) -> ModelSnapshot: ...
```

What a plan can remove is a `StructureAddress`: a `Layer`, an `Expert`, an
`AttentionHead`, `FFNChannels` (of a dense FFN or one expert), `HiddenChannels` (the
residual width, which reshapes every layer at once), or a `ParamMask` that keeps the
shape. Layer drop, expert drop, head and channel pruning, and unstructured masks are
therefore scorer and selector pairs, not new plane types.

```python
@dataclass(frozen=True)
class PrunePlan:
    removals: tuple[StructureAddress, ...]
    before: ArchitectureSpec
    after: ArchitectureSpec
    importance: ImportanceMap          # the scores the selection was made from
    estimated: CostDelta
```

The plan is stored on the release it produces, so every cut a model has taken can be read
back from its release chain.

**v1 accepts uniform architectures only**: every layer keeps the same shape, although
*which* experts or heads each layer keeps may differ. Slime builds its model from one
configuration; a plan that leaves layers of different shapes is refused by
`architecture_supported` before the editor runs. `ArchitectureSpec` keeps a shape per
layer regardless, so heterogeneous support is a backend change, not a type change.

**Recovery is training.** A compression step names a `RecoverySpec`; the Train plane runs
it.

```python
@dataclass(frozen=True)
class CompressionStep:
    transform: PrunePlan | QuantizePlan
    recovery: RecoverySpec | None = None
    settle: Literal["after_recovery", "per_stage"] = "after_recovery"
```

`after_recovery` is the default because a freshly pruned model almost always regresses;
judging it before recovery would reject good cuts. `per_stage` publishes the raw cut and
leaves recovery to a later train move, for measuring what a cut costs on its own. After a
shape change the recovery teacher — typically the pre-cut ancestor — must be served by an
engine (`recovery_teacher_fits_new_shape`).

**Quantization builds serving weights; it never modifies the master.**

```python
class Quantizer(Protocol):
    def quantize(self, model: ModelSnapshot, plan: QuantizePlan) -> ServingWeights: ...

@dataclass(frozen=True)
class ServingWeights:
    checkpoint: CheckpointRef
    scheme: QuantScheme
    source: CheckpointRef              # the master these were quantized from
```

**One `QuantScheme` is shared by three consumers**: quantization-aware training
(`NumericsPolicy`), post-training quantization (`QuantizePlan`), and the engine that loads
the serving weights. Sharing one object is what lets `qat_scheme_matches_export` refuse an
export under a scheme other than the one the weights were trained for — a mismatch that
otherwise fails silently.

Quantization is a subsystem of the Compression plane rather than a plane of its own. A
separate plane would duplicate the gate and the release path, and the ordering
constraints between pruning and quantization — quantize after the last cut; a cut
invalidates serving weights — need one owner.

### 2.6 Harness Evolve — three phases, one contract

```python
@dataclass(frozen=True)
class HarnessSpec:
    agent: str                                       # claude_code | codex | a programmable agent
    files: tuple[tuple[str, HarnessFile], ...]       # path → instructions | skill | command | settings | hook | program

class EpisodeRunner(Protocol):
    support: RunnerSupport
    async def run(self, spec: HarnessSpec, task: Task, policy: PolicyRef) -> EpisodeOutcome: ...

class TaskGrader(Protocol):
    async def grade(self, task: Task, outcome: EpisodeOutcome) -> Grade: ...   # score in [0, 1], plus feedback
```

A runner only runs the agent; a grader judges the outcome, because grading depends on the
task and the same grader serves the gate, a method's own minibatches, and training
rollouts. An `EpisodeRecord` is an outcome plus its grade, and `run_graded` is the one
place that pairs them. A task suite is a JSON Lines manifest (`honing/harness/tasks.py`)
whose lines name a workspace, a grader command, and a split; `CommandGrader` runs that
command over a copy of the episode's workspace and reads its score and feedback. The copy
is a temporary directory on the host by default; with `DockerGrading`
(`honing/backends/docker/grading.py`) it is a fresh container with no network, and the
grader starts the agent's code behind `HONING_AGENT_EXEC`, as a user who can reach neither
the grader's files nor its processes. An
outcome's `failure` says there is nothing a grader can judge, for a reason that is the
agent's or its harness's; `run_graded` records it with score 0 and that reason as feedback,
without calling the grader.

A harness is a set of files for one agent.

The planned runner is built on Slime's agent layer: `BaseHarness.run` launches the agent
in a sandbox after Honing writes the spec's files into its workspace; the `Sandbox`
protocol lets a local container stand in for Slime's E2B sandbox
(`LocalContainerSandbox`, a Docker container, in `honing/backends/docker/sandbox.py`); the agent's own
transcript (`{workdir}/.harness/trajectory.jsonl`) is what reflection methods read; and
Slime's Anthropic and OpenAI adapters capture token-level samples when the episode is a
training rollout. **Gate evaluations and training rollouts use the same runner**, so the
harness that wins the gate is exactly the harness trained under. Slime's adapter and harness
import torch, so `SlimeEpisodeRunner` (`honing/backends/slime/agent_runner.py`) runs each Claude
Code episode as a worker in Slime's environment, and only files cross: the task, the placed
harness files and the policy's SGLang URL go in; `result.json`, the transcript and the workspace
come back. The agent runs with its permission checks off, so the sandbox is what isolates it: its
network reaches only the model adapter, through an egress proxy on an internal Docker network
(`honing/backends/docker/egress.py`), and its root filesystem is read-only, with size-capped tmpfs
mounts for what it writes. The Claude Code CLI is therefore part of the image
(`integrations/claude-code/Dockerfile`), not installed per episode.

```python
class EvolveMethod(Protocol):
    name: str
    requires: MethodRequirements
    selector: CandidateSelector
    state_schema_version: int
    def initial_state(self, seed: HarnessSpec) -> Mapping[str, object]: ...
    def propose(self, context: EvolveContext) -> ProposeResult: ...          # proposal or None, new state, episodes spent
    def record(self, state, proposal, evaluation, decision) -> Mapping[str, object]: ...
```

Methods that reflect or propose call a model through `ChatModel`, and runners find the
engine behind a policy through `PolicyEndpoints`; both are protocols in `honing/core`, and
their implementations live outside it. The `ChatModel` client is `LiteLLMChatModel`
(`honing/harness/models.py`, the `litellm` extra), which reaches hosted APIs and local
servers alike. For an SGLang server Honing did not start, `StaticPolicyEndpoints`
(`honing/harness/endpoints.py`) maps checkpoint checksums to servers declared up front; a
hosted API goes through `GatewayEndpoints` (`honing/backends/llm_gateway`). A declared server
with a health route is probed on resolve at most once every 300 s, and a hung one takes up to
about 60 s to detect (two 30 s probes). A failed check fails every resolve against that
server until the 300 s have passed, without probing again. Runners resolve through
`resolve_endpoint`, on a thread, so a probe or a server start never holds their event loop;
the episodes that ask while a probe runs wait for it, at least 1 s for a healthy SGLang
server and about 60 s for a hung one. A map whose server
needs a key names the key's variable through an optional `api_key_env(policy)` method, which
runners find with `hasattr`; it is not part of `PolicyEndpoints`.
A method whose proposer is a coding agent rather than one model call, as
Meta-Harness's is, runs it through `ProposerAgent`: `run(prompt, workdir, *, instructions)`
starts the agent in a working directory the method has written, with the method's skill
as its instructions, and returns its exit code; the method then reads back the files the
agent wrote. `ClaudeCodeProposer` (`honing/harness/proposers/`) runs the `claude` CLI
headless, with a minimal environment and in its own process group. Meta-Harness scores
each candidate on the move's tasks, whose trajectories its proposer reads, so its gate
must run on held-out tasks; its selector refuses a gate on any task the proposer reads.

A decision model's episode is read through its decisions. `TraceSource`, a protocol in
`honing/core`, reads an episode back as `DecisionTrace`s:
`traces(record, *, release_id=None)`. Each trace holds one decision: the state the model
read, every option's probability, the choice, what the controller allowed and applied,
and the events up to the next decision, with the episode's outcome, its grade and the
checksum of the policy that played it. A `TraceEvent` that a reader should look around
first is a key event: the source gives it a free-text `label` and an integer `priority`,
where a lower number is kept longer under a length limit. The source chooses both, so
each game names its own events without a change to `honing.core`.

`TankTraceSource` (`honing/backends/tank/traces.py`) reads a tank run directory. It
refuses a run whose `decisions.jsonl`, `events.jsonl` or `result.json` does not match the
SHA-256 its `manifest.json` records under `outputs`. Its key events are the agent's tank
destroyed ("agent destroyed", "agent self-hit") at priority 0, and at priority 1 the
opponent's tank destroyed ("opponent destroyed", "opponent self-hit") and each missed
shot. A shot missed when its shell hit no tank, which the round's result settles: the
engine names the shell on each shot and kill, and one hit ends the round.

`render_traces` (`honing/harness/traces.py`) writes one episode as compact text within a
token cap, counting each word, number and punctuation mark as one token. Its header
names the release, or, when the caller knows none, the policy by the first 12 characters
of its checksum: GEPA and Meta-Harness pass no release id, since `EvolveContext` carries
none. It shows windows of decisions around the key events, measured in episode time:
every decision asked from 2 s before an event to 0.5 s after it, so a tank death's window
reaches past the 1.1 to 1.7 s a shell flies. The first decision of each window lists the
whole state with the controller's constraints and applied action, and each later one
the state fields that changed or are gone since the decision shown before it with the
same questions. Over the cap, decisions around events with a higher priority number
leave first, and within a window the earliest and latest leave before those nearest in
time to the decision the event followed. The same traces and cap always render to the
same text. In a tank round, a motion decision's whole state is about 1,300 estimated
tokens and a weapon decision's 360, and a death's 2 s window runs to 12,000 to 17,000. The
default cap of 12,000 keeps its last 1.3 to 1.8 s, longer than the shortest flight of a
shell, where 6,000 kept only 0.45 to 0.8 s. GEPA and Meta-Harness take the cap and both
window spans from their config (`trace_max_tokens`, `trace_before_seconds`,
`trace_after_seconds`), so a reflection model with a small context lowers the cap and a
game with another clock sets its own spans. Given a trace source,
GEPA's reflective dataset shows each minibatch episode's rendering as its generated
output, and Meta-Harness writes it to a file under its work directory, keeps the file's
path in its archive state, and copies it as `decisions.txt` beside each search trace.
Importing the loader or the renderer loads only the standard library, `honing.core` and
the tank decision-log parser: `honing.backends.tank` imports its runner, grader, rollouts
and demonstrations only when one is first used, so System 2's scheduler (#138) can read
the same traces without the rest of the backend.

A counterfactual probe (`honing/harness/probe.py`, #170) tests a diagnosis on the same
traces. It rebuilds the `/v1/decide` request each logged decision sent, its rendered parts
and questions exactly as logged, changes one thing and asks again: the text
(`TextVariant`, such as a field removed), the rendering from the raw state under other
settings (`SettingsVariant`, through a source's `ContextRenderer`), or the weights that
answer (`WeightsVariant`). It reports, per decision and question, the probability of a
target option before and under the variant, and whether the most probable option
changed. "Before" is the identity probe's answer, so the server's drift inside the
tolerance is not counted as a move; the logged probability stays on the row. Before it measures, it checks two things and refuses the probe when either fails.
The server answering for the traces' weights must report their checksum (`weightsSha256` in
its health metadata, against `DecisionTrace.policy_checksum` or one the caller names). And
the identity probe, the logged requests asked again unchanged, must reproduce the logged
probabilities within 0.01, with no change of the most probable option unless the logged top
two were within 0.01. Requests go in batches, one request and up to the server's
`maxBranches` more per call. The probe imports only the standard library and `honing.core`;
`scripts/system2/probe.py` runs it on tank run directories.

The diagnoser (`honing/harness/diagnosis.py`, #172) asks a fixed chat model for one
`Diagnosis` per episode: `harness`, `weights`, `controller` or `uncertain`, a confidence,
an explanation, and optionally the decisions it points at. `DiagnosisRun` takes an episode
as an id and a text, such as a `render_traces` rendering, with probe results in the probe
modes and examples in the few-shot modes (`read`, `probe`, `read+fewshot`,
`probe+fewshot`). The caller passes the prompt and the answer's JSON Schema. The episode's
turn is the text the shared Exp 0 runner (`integrations/_shared/exp0/diagnose.py`) gives the
Codex CLI, so the two runners' answers compare. A malformed reply is retried once, and a
second one is recorded as `invalid`. Every request is searched for forbidden terms before the
first call, and a hit refuses the run. A token cap and a dollar cap stop a run, and a rerun
skips the episodes already diagnosed. Each `DiagnosisRecord` keeps the model's settings, the
checksums of the prompt, schema and inputs, and the tokens and dollars spent, in the row shape
`integrations/_shared/exp0/score.py` scores. The diagnoser imports only the standard library
and `honing.core`; `scripts/system2/diagnose.py` runs it on JSONL inputs.

`AgentDiagnosisRun` diagnoses each episode in one coding-agent session instead of one call,
in the `agent` mode, with the same run loop, caps, reruns and records. A session works in a
fresh directory holding only the episode's text, and answers through an MCP tool server
(`scripts/system2/diagnosis_tools.py`): `submit_answer` checks an answer against the schema,
and for a tank run `probe` asks the decision model again on the episode's logged decisions
through `scripts/system2/probe.py`, unchanged, with its text changed or with reference
weights. The server checks probe arguments against the tool's schema, stages raw rows where
the agent cannot read, renames the run to the episode's id, and replaces checksums and paths
with placeholders. An answer holding a forbidden term ends the session, and the run stops with
the episode refused. `ClaudeCodeDiagnoser` (`honing/harness/proposers/claude_code.py`) runs
the session as `ClaudeCodeProposer` runs a proposer. Its settings keep Bash in Claude Code's
sandbox, off the network, and deny it every read except the working directory, its own
temporary directory and the system's; the file tools refuse reads outside the working
directory. Claude Code starts the tool server outside that sandbox. A session's tokens and dollars come from its log and are capped
per session (`--max-budget-usd`, a timeout) and per run.

Six properties let a future method — GEPA, SkillClaw, Meta-Harness, a failure-driven
self-proposer — plug in without infrastructure changes:

1. **A proposal is a complete spec.** Methods that edit and methods that write whole
   compositions both produce one.
2. **A method may run and grade its own episodes.** `EvolveContext` carries the runner,
   the grader, and an episode budget, and `EvolveContext.episode` runs and grades in one
   call, for minibatches against candidates that are not the head.
3. **Method state is released, and never lost.** `propose` returns the new state even
   when it proposes nothing, and a skip is written to the commit record with the episodes
   it spent. The state must be JSON-native and carry the `schema_version` its method
   declares; state under another version is refused before the method reads it.
4. **Evaluations are per task.** `EvaluationResult` keeps score vectors and episode
   records, which Pareto-style selection needs.
5. **Selection belongs to the method.** Its `selector` replaces the gate's default, unless
   the campaign sets `HarnessComponents.method_evaluator`. Then the method's selector decides
   on that evaluator's run, which can keep the method's own validation tasks, and a candidate
   it selects must also pass the gate's own selector, so both must select.
6. **`record` sees every verdict**, accepted or rejected, because archive-based methods
   learn from rejections.

| Phase | When | Why it belongs there |
|---|---|---|
| `pre_training` | before the first weight step | prompt and skill search is far cheaper than gradient steps, and a better harness gives better data |
| `during_training` | interleaved, on a schedule or plateau | weights and harness co-adapt, each retuned against the other |
| `post_training` | after the final compression | a last pass against the weights that ship — the serving weights when they exist |

**The co-adaptation invariant.** A training window samples under exactly one harness
release. A batch spanning harness releases is refused whole (`batch_from_one_release`),
the same rule P4 applies to weight releases.

**v1 limits.** Claude Code and Codex have fixed agent loops, so methods that rewrite the
loop itself need a programmable agent (Slime's `BaseHarness` allows one that drives its
own loop). Evolution from real user traffic waits for the Serve plane. Slime's adapters
forward to a local SGLang engine, so a runner built on them evaluates only locally served
policies.

### 2.7 Campaign — the next move and the rules it must pass

[`honing/campaign`](../honing/campaign/__init__.py) owns the loop:

```python
class CoAdaptScheduler(Protocol):
    name: str
    state_schema_version: int
    def next_move(self, state: CampaignState) -> Move: ...   # train | prune | quantize | harness | stop
    def export_state(self) -> Mapping[str, object]: ...
    def restore_state(self, state: Mapping[str, object]) -> None: ...

campaign.start(source, work_dir, harness_seed)   # release 0
campaign.run(scheduler)                           # one candidate per move, settled by the gate
campaign.step(scheduler)                          # one move, or None when the scheduler stops
campaign.rollback(release_id)                     # restore a whole release
restore_scheduler(scheduler, record_path)         # resume a scheduler from the commit record
campaign.restore_spend(record_path)               # resume the spend from the commit record
```

For each move the campaign builds one candidate, checks the rules, runs the gate, and
publishes or records the rejection. **Rules are checked before any weight is trained,
edited, or quantized**, so a refused step costs no compute and leaves nothing behind.

| Rule | Refuses | Checked |
|---|---|---|
| `architecture_supported` | a shape the backend cannot build (v1: any non-uniform one) | at start; before editing; after training |
| `master_is_hf_safetensors` | a candidate whose master is not in the master format | before the gate |
| `serving_built_from_master` | serving weights quantized from a different master than they ship with | before the gate |
| `qat_scheme_matches_export` | exporting under a scheme other than the one the weights were trained for | before quantizing |
| `recovery_teacher_fits_new_shape` | an in-process teacher after a shape-changing cut | before editing |
| `algorithm_requirements_met` | a job whose rollout, teacher, or precision its algorithm or backend cannot serve | before drawing data or editing |
| `batch_meets_contract` | a batch of a kind the algorithm does not consume, or no batch | before training |
| `batch_from_one_release` | samples from a release or harness other than the head's | before training |
| `method_supported_by_runner`, `spec_runnable` | an evolution method or harness the runner cannot run | at start; per proposal |
| `method_state_schema_matches` | method state written under a schema the method does not read, for example after a rollback | at start; before each proposal |
| `scheduler_state_schema_matches` | scheduler state written by another scheduler or under another schema | after each choice; on restore |

A harness method's state is carried across rejected and skipped steps in memory and
published with the next accepted release, whatever its kind.

**A scheduler sees every move, and keeps its own state.** `CampaignState.history` holds a
`StepRecord` for every move the campaign advanced, published, rejected, or skipped: the
move, its label, the head it was built on, the release it published, the reason, and the
`gate_*` metrics (none for a skip). A skip also carries its kind, as the method's
`ProposeResult.skip` gave it and the record's skip line holds it: `nothing_found` (it searched
and found no better harness), `infrastructure` (a chat call or the proposer process failed),
or `exhausted` (it cannot run again under its settings, such as a spent `max_metric_calls`);
`None` when the method did not say, which a reader takes as `nothing_found`. `metrics_from` says whose run those metrics come from:
`"gate"`, or `"method"` when a harness method's own selector rejected the candidate on
`method_evaluator` and the gate never ran. A scheduler learns from a rejection there, which the
releases alone never show. Its own state follows the method-state rules: it is JSON-native
and carries a `schema_version`. The scheduler holds that state, and `CampaignState` does not
carry it. After each choice the chain takes a deep copy of the exported state, which no
caller can reach, and writes it into every commit record line under `scheduler_state` and
the scheduler's `name`. A rejection or a rollback leaves it as it is, because it belongs to
the scheduler and no release holds it. A restart restores it from the record's last line
(`restore_scheduler`), and `scheduler_state_schema_matches` refuses state another
scheduler or schema version wrote.

**The recorded scheduler state does not include the last move's result.** The state on a
line is taken after the scheduler picks the move and before the result is known. The
scheduler sees the result in the history at its next choice. The history is only in
memory, and until a chain can be rebuilt from its record a restarted campaign starts a new
one, so a restart loses the last result. For example, `HistoryScheduler([TRAIN])` (a test
fake in `tests/fakes/scheduler.py`) with a trainer that makes the model worse ends with
`rejected == (0,)` in memory. The record's last line holds `"rejected": []`, and a
scheduler restored from it never learns that step 0 was rejected. Rebuilding the history
from the record belongs with rebuilding the chain. Until then, a scheduler can read that result
itself: `restore_scheduler` hands the record to a scheduler with a `restore_from_record` method,
after `restore_state`. The baselines below use it to charge the move their state names as pending. A resumed campaign restores its spend the same way, before its first move:
`Campaign.restore_spend` sums every move line's cost, and a line with no cost, or with unknown
dollars under a dollar budget, stops it as a live move with unknown dollars would. A move that
crashed before writing its line is not in the record, and is not charged.

**Four baseline schedulers choose among fixed moves** (`honing/campaign/baselines.py`, #178).
The moves are arms, named and grouped by lever, such as harness (GEPA, Meta-Harness) and
weights (sft, grpo, a direction edit). Round-robin takes every arm in turn, levers ignored, in
an order shuffled once from a seed. Alternation takes harness then weights, always harness
first as BetterTogether does, and each lever's arms in turn; only the order inside a lever is
seeded. UCB1 scores every arm on its total gate gain over its total cost in the budget's unit
(dollars without a budget), scaled to [0, 1] between the usable arms, plus the UCB1 bonus;
its constant is part of its state. A published move gains its candidate's gate mean less the
incumbent's; a rejection and a `nothing_found` skip gain 0; an `infrastructure` skip counts as
a pull and is charged to the spend, but stays out of the arm's gain and cost; an `exhausted`
skip removes the arm, and the scheduler stops once every arm is removed. Each choice is a pure
function of the arms' pulls, so a hindsight table can replay it. The campaign's budget stops
them; with `admit_by_expected_cost` a baseline also passes over an arm whose mean cost over
the moves that ran exceeds what is left, and stops when none fits. Always-cheapest takes the
usable arm with the lowest mean cost per move in a warm-up history, ties by the seeded order,
and never revises that estimate. Config factories are in `honing/e2e/schedulers.py`.

**A frozen warm-up history seeds the baselines** (`honing/campaign/warmup.py`, #180). Exp 1
resets the release and the chooser for every scored start and hands every chooser the same
history from development starts: a `honing-warmup` version 1 file of pulls, each with the start it was
measured on, pinned in the config by the sha256 of its bytes along with the scored start's id,
which may not be one of the file's starts. A scheduler keeps the warm-up apart from its own
pulls. UCB scores both together, always-cheapest estimates costs from the warm-up alone, and
round-robin and alternation do not read it; no scheduler folds a move into it, exports it, or
counts its cost as spent. An exhausted warm-up pull counts as an infrastructure skip, since it
describes one development run's settings. The scheduler's state names the file's checksum, so
every move line in the commit record says which warm-up the run read, and a restore under
another warm-up is refused.

**Every runner has the same scheduler slot.** The pipeline, tank, and RA2 configs take an
optional `scheduler` component. Without one, a `ScriptedScheduler` replays the moves of the
config's `schedule`, and its state names the script by a digest of its moves' kinds and
labels, so a restart refuses another script of the same length. With a scheduler, the
`schedule`'s moves are not run, and building the run warns that they are ignored. In the
pipeline a `rollback` entry stays the pipeline's own step: it
runs once as many moves as precede it in `schedule` have run, whichever scheduler chose
them, and the run fails when the scheduler stops before it.

**A campaign can hold several trainers and several harness methods.** It has one default
of each, and a move can name another: `Move.trainer` for a train move or a prune move's
recovery, and `HarnessMoveConfig.method` for a harness move, by the method's own name. A
name the campaign does not have is refused before the move draws data or runs an episode.
A `direction_edit` job can carry a `DirectionEditSpec` (question, target, strength, all
three stated) that replaces its trainer's settings for that job, so a scheduler chooses
the edit per move.

A release still carries one `method_state`. With one method it is that method's state.
With several it holds each method's own state under its name (`keyed_method_state`), so a
rollback restores all of them together. Each method, and its selector, is given only its
own state. A method that finds a head another method wrote starts from that head:
Meta-Harness adds it to its archive as a new root, and GEPA restarts its search from the
head's text, as it does after a weights change. GEPA compares the whole harness, not only
the files it rewrites, because its scores were taken with the other files too.

**Phases belong to the scheduler, not to core.** A harness move carries a
`HarnessMoveConfig` (tasks, episode budget, method, and a label) that overrides the
campaign's defaults for that move only. The campaign records the label on the candidate as
`move_label` and never interprets it. Which phase comes next, and each phase's total
budget, are decided by the scheduler, which reads the labels back from the releases.

**Every move is charged, in one budget unit (#167).** Each move records a `MoveCost`:
episodes by purpose (gate, method, rollout, demonstration), GPU-seconds, chat tokens and
dollars, and wall-clock seconds. Episodes are charged where they run, by `run_graded`, to
the move in progress; trainers report elapsed time × GPUs; a metered chat model charges each
call. Serving is charged too: each `PolicyEndpoint` reports the GPUs its server holds (0 for a
remote API, unknown when a server does not say), and every block of episodes run for one
purpose is charged its wall time × the summed GPUs of the distinct endpoints its episodes
resolved, the method's own episodes included. Demonstrations from a scripted teacher resolve
no endpoint and cost no serving time. The serving part is recorded on its own
(`serving_gpu_seconds`) inside the GPU total. A harness method's own validation run (`HarnessComponents.method_evaluator`) counts
as the method's, so `gate` episodes are the campaign gate's alone, the same overhead for
every move kind. An amount that cannot be known is recorded as unknown, never as 0, so an
unpriced move cannot look free. A rejected or skipped move is charged like a published one,
and its cost is on its `StepRecord` too. A campaign may carry a budget in dollars (GPU-hours
at a fixed price plus chat cost) or in wall-clock seconds; `Campaign.step` admits no move
once the spend reaches the limit, before it asks the scheduler, so it overshoots by at most
one move and the scheduler's state records no choice for a move that does not run. Under a
dollar budget a move it cannot price stops the run, and so does a Meta-Harness run whose
proposer is Claude Code, whose sessions are not metered.

The default scheduling policy (planned): pre-training harness pass → *N* training commits
→ when utilization is stable, prune with recovery → retune the harness → repeat until the
capacity floor → quantize → post-training harness pass.

### 2.8 Gate and release chain

[`honing/release`](../honing/release/__init__.py) is the spine every candidate settles
through.

**The gate scores what ships.** A candidate with serving weights is evaluated on them; the
gate refuses an evaluation that scored the master instead, because that would hide exactly
the regression quantization can cause. Selection policies: `WinLossSelector` for changes
meant to improve quality (training, harness), `PairedIntervalSelector` for the same changes
when a gain must be told apart from noise, `NoRegressionSelector` for changes made for
cost (prune, quantize), `AcceptAll`, or a method's own selector. `PairedIntervalSelector`
selects when the interval on the mean paired difference lies above a minimum effect. The
interval is a betting bound that assumes only independent differences in `[-1, 1]`, so a
candidate with no effect is selected at most `(1 - confidence) / 2` of the time at any
gate size, skewed or tied scores included. It decides once, or after each block of a gate
that plays in blocks and stops when the result is clear. Every look continues one betting
process with stakes tuned to the planned rounds, and the bound covers the capital's running
maximum, so every look uses the full confidence and stopping early does not raise the
false-accept rate. Because each end keeps the furthest the capital reached, tasks whose
differences change with their order can leave the ends crossed, and such an interval never
selects. To detect a gain of 0.10 with 80% power at a paired standard deviation
of 0.5, a four-look gate plans 280 rounds and plays about 205 on average. With more than
one look the gate calls its evaluator once per block, so that evaluator must play new tasks
on every call, and the decision records `stopped_early`.

**The tank gate never replays a seed.** A loop that reads gate verdicts can overfit rounds it
sees at every step. The tank gate (`honing/backends/tank/gate.py`) draws every block's seeds
from a pool of 100,000 validation seeds, in order, so no two gates of a campaign share a seed,
and records the first and last seed it played (`seed_first`, `seed_last`) beside the
interval, `rounds` and `stopped_early`. The first gate starts at the pool's first seed, or at
the config's `gate.first_seed`: campaigns that start at the same seed play the same gates,
which pairs two arms of an experiment, and repeats of one arm start elsewhere. Both seats of
a seed play the same maze, so the gate
scores a seed by the mean of its two seats and the interval counts it once (`tasks`), while
every seat's episode record stays on the evaluation. The suite file's eight validation
seeds stay fixed for GEPA's Pareto front. A suite with a task on a pool seed, in any split,
or under a pool task's id is refused before the campaign starts, so no gate replays a suite
seed. The held-out tasks, and a second pool of 100,000 held-out seeds, are refused to every
campaign code path and read only by experiment scripts (`TankSuite.heldout_tasks`).

**Comparisons are paired.** Every score is in `[0, 1]`, and selectors compare candidate and
incumbent task by task. Every gated candidate, published or rejected, records
`gate_tasks`, both means, and a bootstrap interval on the mean paired difference
(`gate_difference_low`, `gate_difference_high`), so a scheduler can tell a plateau from a
real difference.

**A release is the whole accepted candidate.**

```python
@dataclass(frozen=True)
class HoneRelease:
    release_id: str
    candidate: UpdateCandidate   # master, serving, architecture, transforms, harness, trained numerics, method state, metrics
    decision: SelectionDecision | None
```

Rolling back weights while keeping a harness evolved for them, or restoring a master while
keeping serving weights quantized from another, produces a combination no gate evaluated.
Rollback restores all of it.

**The commit record is written before the head moves (P3).** `ReleaseChain` appends each
publish, rejection, skip, and rollback to a JSON-lines record and flushes it to disk first.
A value JSON cannot represent exactly is an error, never a string. Once a scheduler has
chosen a move, every line also carries its state (`scheduler`, `scheduler_state`). Publish,
rejection and skip records also carry the move's cost; a record written before costs were
recorded has none. A trained candidate names the batch it trained on (`batch_id`), so a move
that trained on Reef's job data names that job.
Rebuilding a chain from that record is not implemented yet; the ordering that makes it
possible is, and is tested.

**The honing curve** is each release's parameter count and metrics over the chain
(`ReleaseChain.curve()`), a projection of data the chain already stores.

### 2.9 Serve Plane and telemetry

The Serve plane's live traffic, `/v1` routes, and artifact activation are not built. Its
engine is ([#103](https://github.com/HectorHHZ/llm-honing/issues/103)): every model a
campaign's runners call can be served by SGLang, pinned to one version.

- **One process per checkpoint.** `honing/backends/sglang` starts SGLang from its own
  environment (`scripts/setup-sglang.sh`, built from `scripts/sglang.lock`) and reaches
  it over HTTP; nothing in Honing imports SGLang. An environment whose versions differ
  from the pin is refused before anything loads. The server runs in its own process
  group and dies with the process that started it.
- **Readouts in Honing.** A decision is read from the log-probabilities of chosen tokens
  after a prompt, asked greedily (SGLang otherwise divides the logits by the sampling
  temperature first) with the output head in fp32. Any checkpoint answers `/v1/decide`
  through the lettered readout; a family with its own decision code (StartLux-Decision)
  keeps it and replaces only the forward pass. The same server answers OpenAI-compatible
  chat for harness runners, and for `ChatModel` callers through `LiteLLMChatModel`.
- **Endpoints for the campaign.** `SGLangPolicyEndpoints` starts a server the first time a
  runner resolves a policy, after checking the checkpoint's weights against the policy's
  checksum, so a candidate a train move has just produced is served like a release. A
  running server is reused; when every GPU is serving, the least recently used one stops.
  A running server is probed on resolve at most once every 300 s, as a declared one is; a
  hung one takes up to about 60 s to detect (two 30 s probes), and is then restarted once on
  the same GPU. One whose process has exited is restarted on the next resolve, without
  waiting for a probe. Starts, probes and restarts run on one thread the map owns, so a
  server outlives the event loop that asked for it and stops on `close()` or when the
  process ends; a resolve whose server is running and fresh returns without that thread.
- **Families that stay native.** Laya (an encoder) and djev (remote diffusion) cannot run
  on SGLang. Kev and NanoJev could (hidden states, with their heads in Honing) but are
  small and stay on their own loaders for now.

The engine reports the checksum Honing computed from the files, so a rollout it produces
names the release whose weights produced it. Serving weights (`QuantScheme`) are not
loaded yet.

```python
class TelemetryStore(Protocol):
    def observe(self, stats: UtilizationTelemetry) -> None: ...
    def window(self) -> UtilizationTelemetry | None: ...
```

Telemetry — per-expert routing counts and layer activation norms — is the line from
serving to compression. It is aggregated per window rather than stored per request, and
it can be filled before a Serve plane exists, because rollouts run on the same engines.

---

## 3. How they couple

### 3.1 The spine

```
ModelSource ──► Campaign.start ──► ReleaseChain: release 0
                    │
          CoAdaptScheduler.next_move
                    │
     ┌──────────────┼───────────────┬───────────────┐
   train          prune          quantize         harness
   Trainer        Scorer →       Quantizer        EvolveMethod
   + Data or      Selector →                      + EpisodeRunner
     Rollout      Editor → recovery (Trainer)
     └──────────────┴───── UpdateCandidate ────────┘
                    │  rules (before any weight is touched)
                    ▼
                  Gate ── Evaluator (serving weights when present) ── Selector
                    │
         ReleaseChain.commit  |  ReleaseChain.record_rejection
```

### 3.2 The interfaces

| Interface | Couples | Contract |
|---|---|---|
| `TrainingBatch` | Data → Train | one type for online and offline data; the source is invisible downstream |
| `UpdateCandidate` | every plane → Gate | the uniform candidate — *the key unification* |
| `HoneRelease` | Gate → Release chain → Serve | the whole candidate, published and restored together |
| `PolicyRef` | Release → Runner and Rollout | the exact weights an episode runs against, master or serving |
| `StructureAddress`, `ArchitectureSpec` | Compression ⇄ Train | what a plan removes and the shape a backend must build |
| `QuantScheme` | Train ⇄ Compression ⇄ Serve | one scheme for fake-quant training, export, and loading |
| `HarnessSpec`, `EpisodeRecord` | Harness ⇄ Gate ⇄ Rollout | the files an agent reads and what one episode produced |
| `BackendSupport`, `RunnerSupport` | backends → Campaign rules | what a backend or runner declares it can do |
| `UtilizationTelemetry` | Serve and Rollout → Compression | observed routing, the signal importance is scored from |

### 3.3 The joint release

The unit of publication is the whole candidate: master weights, serving weights,
architecture, the transforms applied, the harness, the precision the master was trained
in, the evolution method's state, and metrics. A release therefore answers three
questions at once — what is served, how it got that way, and what to restore if it is
wrong.

---

## 4. Lifecycles

### 4.1 Offline specialization (no feedback, no harness evolution)

```
DatasetProvider(sft corpus)
  → train (sft, lora)                          → gate (win/loss)       → release 1..N
  → prune (expert scorer from rollout telemetry, uniform top-k, recovery: distill from
           the pre-cut release served by an engine)   → gate (no regression) → release N+1
  → repeat until the capacity floor
  → quantize (PTQ, int4 group 128)             → gate on serving weights → release M
```

### 4.2 Online RL with harness rollouts

```
RolloutProvider(harness) — samples name the head's release and harness
  → train (grpo, full)   → gate → release, served → new rollouts under that release
  ⤷ every N commits: prune with recovery → same gate
  ⤷ on plateau: harness evolution (during_training) → same gate
```

### 4.3 A full campaign, with both quantization flows

```
1. pre_training harness pass           an evolution method over instructions and skills
2. train window                        grpo under one harness release
3. utilization stable?                 prune → recover (opd from the pre-cut release, engine-served) → gate
4. during_training harness pass        retune the harness for the thinned model
5. repeat 2–4 until the capacity floor
6a. flow A: quantization-aware         train with fake_quant_qat under scheme S → quantize with S
            (a different export scheme is refused)
6b. flow B: post-training              quantize the BF16 master with scheme S
7. post_training harness pass          against the serving weights
8. rollback at any point               restores weights, serving weights, harness, and method state together
```

---

## 5. HTTP surface

Reserved for the Serve plane; none of it is built. New routes are marked in bold.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions`, `/v1/messages` | provider-compatible inference |
| `POST /hone/report` | feedback: `{score?, feedback?, references[], metadata?}` |
| `POST /hone/train` | an explicit training instruction |
| `GET`/`POST` `/hone/campaigns` | list / create |
| `GET /hone/campaigns/{c}/releases` | version history |
| `POST /hone/campaigns/{c}/rollback` | restore a release |
| `GET /hone/status` | training, storage, and engine state |
| `GET /healthz` | unauthenticated liveness |
| **`GET`/`POST` `/hone/datasets`** | register and list offline dataset manifests |
| **`GET /hone/compression/plans`** | proposed and applied plans with their importance scores |
| **`POST /hone/compression`** | trigger a compression move |
| **`GET /hone/telemetry`** | the current utilization window |
| **`GET /hone/curve`** | the honing curve |

---

## 6. Configuration

One YAML per campaign. Every block except `model_source` and `training` is optional:
omitting `compression` gives training without compression; omitting `harness` gives
weight-only training.

```yaml
model_source:
  kind: compressed_init              # or: checkpoint
  base: ${MODEL_PATH}                # Hugging Face safetensors
  pipeline:
    - {scorer: expert_activation, selector: uniform_top_k, keep_ratio: 0.5}

data:
  providers:
    - {kind: dataset, manifest: ./data/sft.jsonl, epochs: 2}
    - {kind: feedback}

training:
  backend: slime                     # dpo runs on backend: local_dpo
  algorithm: grpo
  update_policy: {kind: lora, rank: 32, targets: [q_proj, v_proj]}
  numerics: {mode: bf16}
  rollout: harness

compression:
  trigger: {kind: utilization_stable, window: 200}
  prune:
    scorer: expert_activation
    selector: uniform_top_k
    budget: {keep_ratio: 0.75, min_experts_per_layer: 16}
    recovery: {algorithm: opd, steps: 500, teacher: {kind: lineage, ref: parent, placement: engine}}
    settle: after_recovery
  quantize:
    scheme: {weight_format: int4, granularity: group, group_size: 128}

gate:
  default: {kind: win_loss}
  prune: {kind: no_regression, max_regression: 0.02}
  quantize: {kind: no_regression, max_regression: 0.01}

harness:
  agent: claude_code
  method: {name: failure_driven_self_proposer}
  phases:
    pre_training:    {trigger: once, budget: {steps: 10}}
    during_training: {trigger: {on_plateau: in_domain_score}}
    post_training:   {trigger: once, budget: {steps: 5}}
```

---

## 7. Implementation steps

Steps are ordered by risk: the assumption the whole design rests on is tested first.

| Step | Deliverable | Status |
|---|---|---|
| **0** | Core contracts: value types and protocols in `honing/core` | done |
| **1** | Walking skeleton: campaign, rules, gate, and release chain, with every other plane faked | done |
| **2** | A real expert-drop editor on a small MoE, reading and writing safetensors; `hone compress` | next |
| **3** | `backends/slime`: SFT, OPD and GRPO through Slime train-only on Honing's batches, loading and saving Hugging Face weights directly, plus a test that pins Slime's model arguments to its own scripts | in progress ([#68](https://github.com/HectorHHZ/llm-honing/issues/68)) |
| **4** | `DatasetProvider` and `FeedbackProvider` | |
| **5** | A rollout provider and runner on `slime.agent`; GRPO and on-policy distillation | |
| **6** | Quantization: PTQ through Slime's tools; quantization-aware training through `numerics` | |
| **7** | In-loop compression with recovery, and a utilization-driven scheduler | |
| **8** | Harness phases with a first real evolution method; the harness contracts it needs ([#15](https://github.com/HectorHHZ/llm-honing/issues/15)) are in | in progress |
| **9** | `backends/local_dpo` | |
| **10** | `sparse_mask` training unified with `PrunePlan` | |
| **11** | Serve plane: the engine and campaign endpoints (`backends/sglang`, [#103](https://github.com/HectorHHZ/llm-honing/issues/103)) are in; live routes and serving weights are not | in progress |

Step 2 depends on nothing else and answers the riskiest question (§8.1) on its own.

---

## 8. Open questions

Gaps a reviewer should press on.

1. **Does prune-then-recover preserve in-domain quality?** The whole thesis rests on it.
   The gate protects each step, but repeated cuts may compound in ways a per-step limit
   does not catch. This needs an empirical answer on one MoE model before step 7.
2. **What is the right importance signal?** Routing frequency is not utility: a rarely
   used expert may be essential to a rare but critical input. Saliency signals may be
   necessary, at higher cost.
3. **Co-adaptation may be unstable.** Alternating optimization over two coupled surfaces
   can oscillate; the one-harness-per-window invariant and phase scheduling are the
   safeguards, and whether they suffice is empirical.
4. **Masked training and a structural cut are not numerically identical.** Padding and
   kernel selection differ, so converting a mask into a cut needs a step the gate can see.
5. **Telemetry windows may be too short.** A bounded window may not cover enough traffic
   to justify a large cut; there is no principled default length yet.
6. **Ablation doubles rollout cost.** Running direct and harness rollout arms to attribute
   a gain is worth it during method development; per deployment it is an operator choice.
7. **`slime.agent` is not a declared extension point.** It is used by one Slime example
   and carries no stability promise; step 5 needs a contract test on `BaseHarness`,
   `Sandbox`, and the adapters. The `Sandbox` one exists
   (`tests/contracts/test_slime_sandbox_protocol.py`).
8. **Unverified details.** The Codex transcript format; whether transcripts show which
   skills an agent loaded; whether SGLang loads heterogeneous architectures (it loads the
   uniform Qwen2, Qwen3 and Qwen3.5 checkpoints Honing uses, #103; a non-uniform pruned
   model is untested).
9. **Format conversion per job.** Converting a large MoE between safetensors and
   `torch_dist` around every Slime job may dominate short jobs; caching the converted
   master per release is the likely mitigation.
10. **Chain recovery is not implemented.** The record is written first; replaying it after
    a crash is still to be built.

---

## 9. The walking skeleton

[`tests/test_walking_skeleton.py`](../tests/test_walking_skeleton.py) runs a campaign
through every plane on a CPU. The campaign, the rules, the gate, the selectors, the
episode evaluator, and the release chain are real; everything else is a fake in
[`tests/fakes/`](../tests/fakes/__init__.py) that satisfies the same protocol a real
implementation will.

What it proves:

- **Every seam is crossed.** One campaign trains, prunes with recovery, quantizes, and
  evolves the harness; each step is a candidate judged by the one gate.
- **The joint release holds.** Rolling back to the training release restores its master,
  its lack of serving weights, its architecture, its harness, and its method state.
- **The gate scores what ships.** Quantize and harness candidates are evaluated on
  serving weights.
- **Refusals happen before work.** A non-uniform plan never reaches the editor; a
  mismatched export scheme never reaches the quantizer; a batch from another release
  never reaches the trainer; a rollout job without a rollout provider never edits weights.
- **Rejection leaves the head serving**, and the rejection is recorded.

[`tests/contracts/test_core_protocols.py`](../tests/contracts/test_core_protocols.py)
checks that every protocol has an implementation and that invalid values are refused at
construction; [`tests/test_campaign_rules.py`](../tests/test_campaign_rules.py) gives each
rule a case it allows and one it refuses.

What it does not prove: that any real method works. Each implementation step replaces a
fake and must keep the skeleton passing.

[`scripts/e2e/honing_pipeline.py`](../scripts/e2e/README.md) runs the same kind of
campaign from a config that names each component by import path, so a real component
joins by replacing one entry. Its harness runner is a reference at the boundary an agent
framework sits behind (harness files in a workspace, an agent process, an OpenAI-compatible
policy endpoint), and `scripts/e2e/check_runner.py` checks any runner against what a
campaign needs from it: declared support, episodes that name what they ran, delivery of
every harness file kind, concurrent episodes, a second event loop, and the gate.
`scripts/e2e/check_trainer.py` does the same for a trainer: declared support the rules
accept, jobs trained on batches drawn as the campaign draws them, new weights in the
release's format, no overwritten checkpoint, and refusal of what it does not declare.
`scripts/e2e/tank_campaign.py` runs a campaign on real tank rounds
(`honing/backends/tank`) with a stand-in decision model: a GEPA harness move, SFT on
planner-teacher demonstrations, and GRPO on sampled rollouts, each gated by the
paired interval selector on fresh validation rounds. In its dry run (`configs/e2e/tank_dry_run.json`), GEPA reflects on
the rounds' rendered decision traces, and the scripted chat model refuses a prompt that
does not show them. `configs/e2e/tank_campaign_sglang.json` runs the same schedule with
real models served through SGLang: the policy and every candidate started on demand by
`SGLangPolicyEndpoints`, and GEPA reflecting on the same rendered traces through a chat
model on its own engine.

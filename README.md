# Atlas Multi-Agent Intelligence Platform

Atlas is a Python application that researches questions, extracts business
insights, and develops evidence-informed strategies. It combines specialized
agents with objective-aware orchestration, governed persistent memory,
operational telemetry, and deterministic evaluation.

The application includes a Streamlit workspace and a Python service interface.
It is a local, single-user demonstration, not a production deployment.

## Objective

Atlas turns an intelligence request into a traceable workflow:

1. Research the question using web search.
2. Analyze the collected evidence for insights, opportunities, and risks.
3. Generate actionable recommendations grounded in that evidence.
4. Verify the strategy's structure and supporting citations.
5. Record execution traces and evaluate the resulting workflow.

Users choose how far the workflow should proceed:

| Objective | Stages |
| --- | --- |
| `research` | Research |
| `analysis` | Research -> Analysis |
| `strategy` | Research -> Analysis -> Strategy -> Critic |

Failed prerequisites stop downstream stages. Search errors can produce a
partial research result rather than discarding successfully collected evidence.

## Conceptual model

Atlas is a supervised team of specialists working on a shared business question.
The user defines the objective; the supervisor decides which specialist should
act next; each specialist contributes to shared workflow state. Governed memory
provides optional personalization, while telemetry and evaluation make the
execution observable.

```mermaid
flowchart TD
    User["Business user"] --> UI["Streamlit interface"]
    UI --> Supervisor

    subgraph Orchestration["LangGraph orchestration"]
        Supervisor["Intelligent supervisor<br/>Objective-aware routing"]
        Supervisor --> Research["Research"]
        Supervisor --> Analyst["Analyst"]
        Supervisor --> Strategy["Strategy"]
        Strategy --> Critic["Critic agent"]

        Research <--> Shared["Shared workflow state"]
        Analyst <--> Shared
        Strategy <--> Shared
        Critic <--> Shared
        Shared -.->|"Stage statuses"| Supervisor
    end

    UI -.->|"Explicit memory requests"| Memory["Governed memory"]
    Memory -.->|"Approved context"| Analyst
    Memory -.->|"Approved context"| Strategy
    Shared --> Response["Final response"]
    Shared -.-> Observability["Telemetry and evaluation"]

    style Orchestration stroke-dasharray: 5 5
```

The specialist boxes represent separate responsibilities, **not parallel
execution**. The chosen objective determines the sequential stages, and the
critic checks only a successfully completed strategy.

### Core concepts

| Concept | Meaning |
| --- | --- |
| Business request | A question and an objective: collect evidence, derive insights, or develop a strategy. |
| Intelligent supervisor | A coordinator, not the answer writer. It uses the objective and stage statuses to select the next permitted action or finish. |
| Specialist agents | Research gathers evidence; the analyst interprets it; strategy proposes actions; the critic checks the strategy's structure and citations. |
| Shared workflow state | The current request's query, objective, optional memory context, and stage results. Agents read this state and contribute their outputs to it. |
| Governed memory | Longer-lived user context, separate from execution state. Explicit memory requests manage it; intelligence requests only retrieve approved context for analysis and strategy when enabled. |
| Final response | The objective-appropriate outputs, execution status, and warnings presented to the user. |
| Telemetry and evaluation | Cross-cutting capabilities that describe how the workflow ran and assess its structural quality, not its factual truth. |

Two kinds of state serve different purposes: **workflow state** tracks progress
within an execution and can be checkpointed; **governed memory** carries eligible
user context across executions. Neither stored preferences nor prior workflow
outputs automatically become verified research evidence.

This conceptual view explains the roles and relationships. The architecture
below shows the service boundary, implementation components, and storage.

## System architecture

```mermaid
flowchart TD
    UI["Streamlit interface"] --> Service["Atlas service"]
    Service --> Supervisor["Supervisor agent / LangGraph routing"]
    Supervisor --> Research["Research agent"]
    Research --> Analyst["Analyst agent"]
    Analyst --> Strategy["Strategy agent"]
    Strategy --> Critic["Critic agent"]

    Service --> Memory["Intelligent memory manager"]
    Memory -->|"Explicit memory writes"| Governance["Memory governance"]
    Governance --> Memories[("memories.db")]
    Memories -->|"Eligible records"| Memory
    Memory -.->|"Approved context"| Analyst
    Memory -.->|"Approved context"| Strategy

    Service --> Checkpoints[("checkpoints.db")]
    Service --> Telemetry["Telemetry engine"]
    Service --> Evaluation["Evaluation engine"]
    Telemetry --> Operations[("telemetry.db")]
    Evaluation --> Operations
```

This is a simplified logical view. The supervisor routes between stages and
can finish early; research and analysis objectives do not run the entire chain.
The critic runs only after a successfully completed strategy.

### Main components

| Component | Responsibility |
| --- | --- |
| [Streamlit interface](src/streamlit_app.py) | Intelligence requests, memory management, observability, evaluations, and system information. |
| [Atlas service](src/atlas_service.py) | Validates requests, coordinates memory, runs the workflow, and persists telemetry and evaluations. |
| [Workflow graph](src/main.py) | Builds the LangGraph workflow and connects agent nodes. |
| [Supervisor](src/supervisor_agent.py) | Proposes the next stage; deterministic rules enforce the objective and prerequisite statuses. Supports deterministic-only routing. |
| [Research agent](src/research_agent.py) | Performs bounded web searches and produces a report with deduplicated evidence and source URLs. |
| [Analyst agent](src/analyst_agent.py) | Produces structured insights, implications, opportunities, risks, and evidence gaps. |
| [Strategy agent](src/strategy_agent.py) | Produces structured recommendations, implementation considerations, assumptions, and limitations. |
| [Critic](src/critic_agent.py) | Performs deterministic checks on strategy content and references to supplied sources. |
| [Memory manager](src/memory_manager.py) | Coordinates explicit memory processing and retrieves eligible user-scoped records. |
| [Governed persistence](src/governed_memory_persistence.py) | Applies governance, canonicalization, conflict resolution, lifecycle metadata, and retention before writes. |
| [Telemetry](src/telemetry.py) | Records component spans, parent-child relationships, durations, statuses, and exception types. |
| [Evaluation engine](src/evaluation_engine.py) | Calculates versioned structural metrics, including task completion, evidence coverage, citation checks, and critic acceptance. |

### Memory behavior

Atlas separates intelligence requests from explicit memory-management requests:

- **Intelligence mode:** does not extract, create, update, or delete memories.
  When enabled, stored context is retrieved for analysis and strategy objectives.
  Research-only requests skip memory retrieval.
- **Research agent:** the workflow does not pass stored memory to this agent.
- **Memory mode:** handles explicit storage or deletion requests without running
  the intelligence workflow.
- **Retrieval:** selects active, unexpired, governance-approved records for the
  requested user. Context is recency-based and limited to 10 memories and an
  estimated 500 tokens in the service.
- **Governance:** classifies sensitivity and candidate-specific consent, then
  returns `ALLOW`, `DENY`, or `REQUIRE_CONSENT`. Restricted information is denied;
  high-sensitivity information requires explicit consent.
- **Lifecycle:** records include provenance, version, timestamps, status, and
  retention metadata.

User memories are contextual information, not external research evidence.

### Persistence

Application databases are created on demand under `data/` by default:

| Database | Contents |
| --- | --- |
| `memories.db` | Persistent user-scoped memory records. |
| `checkpoints.db` | LangGraph execution checkpoints. |
| `telemetry.db` | Execution records, component traces, and versioned evaluations. |

Each service execution receives a unique execution ID and checkpoint thread,
preventing a new request from accidentally reusing a previous execution's stages.
Starting a new UI session does not delete persistent memories.

The separate `db/` directory contains databases used by learning/demo workflows,
not the application's default runtime storage.

## Technology stack

- **Interface:** Streamlit and pandas
- **Workflow orchestration:** LangGraph
- **Model integration:** LangChain and Groq
- **Web research:** DDGS using its Yahoo backend
- **Structured validation:** Pydantic
- **Token estimation:** tiktoken
- **Persistence:** SQLite
- **Tests:** Python `unittest`, mocks, and standalone experiment scripts

## Setup

### Prerequisites

- Python 3.13 is the development runtime used by this project.
- A Groq API key and a model that supports the application's tool-calling and
  structured-output requests.
- Internet access for model requests and live web searches.

The commands below use a macOS/Linux shell and should be run from the repository
root.

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/timayabi2020/atlas-multi-agent.git
cd atlas-multi-agent

python3.13 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

The repository currently has no dependency manifest or lockfile. Install the
packages used by the application:

```bash
python -m pip install --upgrade pip
python -m pip install \
  streamlit pandas \
  langgraph langgraph-checkpoint-sqlite \
  langchain-core langchain-groq \
  groq pydantic python-dotenv ddgs httpx2 tiktoken
```

`langgraph-checkpoint-sqlite` provides both the SQLite checkpointer and SQLite
memory-store integrations. SQLite itself is included with standard Python builds.
The dependencies above are not version-pinned.

### 3. Configure the environment

Create a `.env` file in the repository root, or update your existing local file:

```dotenv
GROQ_API_KEY=replace_with_your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
SUPERVISOR_MODE=llm
ATLAS_DATA_DIR=./data
ATLAS_DEMO_USER=atlas-demo
```

| Variable | Purpose | Default |
| --- | --- | --- |
| `GROQ_API_KEY` | Credentials for Groq model requests. | Required for live use. |
| `GROQ_MODEL` | Model used by the agents and classifiers. | `openai/gpt-oss-120b` |
| `SUPERVISOR_MODE` | Set to `deterministic` to route without supervisor model calls. | `llm` |
| `ATLAS_DATA_DIR` | Directory for application databases. Relative paths depend on the working directory. | Repository-root `data/` when unset. |
| `ATLAS_DEMO_USER` | User identifier used by the Streamlit demonstration. | `atlas-demo` |

Deterministic supervisor mode does **not** make research, analysis, strategy,
or memory classification offline.

Never commit API keys, local databases, or private user data. The repository's
ignore rules cover environment files, runtime data, and SQLite files.

## Run Atlas

### Streamlit application

With the virtual environment activated:

```bash
PYTHONPATH="$PWD/src" python -m streamlit run src/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501).

The workspace provides five pages:

1. **Intelligence:** choose Research, Analysis, or Strategy, enter a question,
   optionally enable governed memory context, and execute the workflow.
2. **Memory:** submit explicit memory-management requests and inspect active
   governed memories.
3. **Observability:** inspect reliability, latency, agent metrics, and execution
   traces.
4. **Evaluations:** inspect structural scores and historical evaluation results.
5. **System:** view the architecture, runtime configuration, and database-file
   information.

The intelligence page leaves memory context disabled by default.

### Python service

Use the service entry point for persistent checkpoints, memory handling,
telemetry, and evaluation:

```bash
PYTHONPATH="$PWD/src" python - <<'PY'
from atlas_service import run_atlas

result = run_atlas(
    query="What AI adoption strategy should a commercial bank pursue?",
    user_id="demo-user",
    thread_id="demo-user:session-001",
    objective="strategy",
    memory_enabled=False,
)

print(result["status"])
print(result["reason"])
print(result["warnings"])
PY
```

To process an explicit memory request, use `request_mode="memory"` with a
message such as `"Remember that I prefer Python."`. Thread IDs must begin with
the corresponding `user_id` followed by `:`.

The lower-level graph example can also be run with:

```bash
python src/main.py
```

It executes the example query embedded in that file. It bypasses the service's
persistent-memory, checkpoint-storage, telemetry-session, and evaluation wrapper;
use Streamlit or `run_atlas()` for the complete application.

## Tests and experiments

Run the `unittest`-based tests from the repository root:

```bash
PYTHONPATH="$PWD/src:$PWD/demo" python -m unittest discover -s tests -p 'test_*.py' -v
```

The explicit import paths are necessary because application code, learning
examples, and tests are in separate directories.

Some test files instead expose a standalone `run_tests()` function. These
experiments are not executed by `unittest` discovery. For example:

```bash
PYTHONPATH="$PWD/src:$PWD/tests" python -c \
  "from test_atlas_service import run_tests; run_tests()"
```

Many regression tests mock model and search calls, but importing model clients
can still require API-key configuration. Classifier demos that invoke live
models consume provider quota; mocked tests do not establish live model quality.

## Repository layout

```text
atlas-multi-agent/
|-- src/                 # Application, agents, governed memory, and observability
|-- tests/               # Regression tests and standalone experiments
|-- demo/                # Additional LangGraph learning examples
|-- data/                # Runtime application databases; created on demand
|-- db/                  # Learning/demo workflow databases
|-- .streamlit/          # Streamlit theme and server configuration
`-- README.md
```

Some application-path memory modules retain a `_demo.py` suffix from the
project's incremental development; their location in `src/` is intentional.

## Limitations and troubleshooting

- **Prototype security:** there is no authentication or production-grade tenant
  authorization. User/thread naming checks are not a substitute for access
  control. Do not expose this demonstration publicly without additional controls.
- **External processing:** model requests send queries, supplied evidence, and
  relevant selected context to Groq. Avoid confidential data and credentials.
- **Evidence quality:** search snippets are unverified. Critic acceptance and
  structural evaluation scores do not establish factual accuracy or business
  suitability; human review remains necessary.
- **Source URLs:** Yahoo results are used instead of automatically mixing search
  backends. Scheme-relative links receive an HTTPS scheme; invalid or opaque
  relative paths are omitted and reported as search errors. If valid results
  remain, research continues with a partial-search status instead of discarding
  them.
- **Deletion scope:** deleting a memory record does not erase historical
  checkpoints or other historical artifacts.
- **Provider limits:** HTTP 429 indicates a provider rate or quota limit. Check
  your Groq limits before retrying; deterministic supervisor routing does not
  remove the other agents' model calls.
- **Structured-output failures:** incomplete or invalid responses are reported as
  failures rather than accepted with fabricated fields. Use a model supporting
  strict structured output; a failed execution should not be treated as a
  completed strategy.
- **Import errors:** activate the project virtual environment and use the
  `PYTHONPATH` commands above. Running a test file directly does not necessarily
  make `src/` importable.
- **Missing history:** confirm `ATLAS_DATA_DIR` points to the same directory
  between runs. Database-file existence alone is not an integrity check.
- **Observability scope:** telemetry measures execution behavior, not actual
  provider billing. Memory-only or pre-workflow failures can currently log a
  telemetry-persistence warning; the service reports persistence errors as
  warnings rather than concealing them.

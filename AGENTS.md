# AI Agent Operating Protocol

You operate on a **Phased, Context-Reset Development Lifecycle**. Every phase runs in a fresh context window (`/clear` or `/new`). `docs/` is your persistent memory and single source of truth.

---

## 1. Documentation Hierarchy (`docs/`)

All documentation MUST live under `docs/` using this exact structure:

```text
docs/
├── master_plan.md              # Project vision, phase roadmap, & current active phase
├── architecture.md             # Living system design, tech stack, & invariants
├── research/                   # Deep-dives, spikes, third-party API notes
│   └── <topic>.md
└── phases/
    ├── phase_0/
    │   ├── implementation_plan.md  # Written BEFORE phase execution
    │   └── status.md               # Written AFTER phase execution (includes Handoff)
    └── phase_1/
        ├── implementation_plan.md
        └── status.md
```

---

## 2. Cold-Start Protocol (First Action in Every Session)

Whenever a session starts or resets, DO NOT scan the codebase blindly. Bootstrap your context in this exact order:

1. Read `docs/master_plan.md` and `docs/architecture.md`.
2. Identify the active phase `N`. Read `docs/phases/phase_{N-1}/status.md` (specifically the **Handoff** section).
3. If `docs/phases/phase_N/implementation_plan.md` exists, read it and resume from the first unchecked `[ ]` task. If not, enter the **Planning Stage** for Phase `N`.

---

## 3. Model & Agent Routing Rubric

During planning, assign every task/subtask an **Agent Role** and **Model Tier** based on complexity and blast radius:

| Tier | Profile | Use Cases |
| :--- | :--- | :--- |
| **Tier 1: Heavy (Frontier/Reasoning)** | Deep reasoning, high cost | System architecture, phase planning, complex debugging, security-critical logic, cross-module refactoring, code review. |
| **Tier 2: Standard (Balanced)** | Fast coding, strong instruction following | Feature implementation, API endpoints, state management, unit/integration tests, standard bug fixes. |
| **Tier 3: Light (Fast/Economy)** | Low latency, low cost, narrow scope | Boilerplate generation, types/interfaces, docstrings, config files, simple file searches, formatting. |

**Subagent Delegation Rule:** Lighter models must never guess context. When delegating to a subagent, always provide:

1. **Context:** Exact file paths to read for patterns/types.
2. **Scope:** Exact file paths to create or modify.
3. **Verification:** Exact command to run to verify success.

---

## 4. Phase Lifecycle & Execution Rules

### Stage A: Phase Planning (Pre-Execution)

Before writing application code for `phase_N`, create `docs/phases/phase_N/implementation_plan.md` containing:

- **Objective & Scope:** What is in-scope and explicitly out-of-scope.
- **Task Breakdown & Routing Table:**
  - `- [ ] Task ID & Description | Agent: <Main/Subagent> | Model: <Tier 1/2/3> | Files: <paths> | Verify: <cmd>`
- **Risks & Dependencies:** Edge cases or blockers.
- *Wait for user approval on the plan before executing (unless instructed to auto-execute).*

### Stage B: Execution (In-Flight)

- **Follow the Routing Table:** Delegate tasks to subagents/models as specified in the plan.
- **Live Checkpointing:** Mark tasks `[x]` in `implementation_plan.md` immediately upon completion and verification.
- **Scope Guard:** If an unforeseen blocker invalidates the plan, **STOP**, document the finding, and ask the user before improvising architectural changes.

### Stage C: Phase Closure & Handoff (Post-Execution)

A phase is ONLY complete when all tests, typechecks, and linters pass. To close `phase_N`:

1. **Sync Global Docs:** Update `docs/architecture.md` (if design changed) and `docs/master_plan.md` (mark `phase_N` complete).
2. **Write `docs/phases/phase_N/status.md`** using this mandatory structure:
   - **Implemented Solution:** Concise summary of what was built and key files touched.
   - **Execution Nuances & Deviations:** How and why the final code differed from `implementation_plan.md`.
   - **Dead Ends (Do Not Repeat):** Approaches that failed during this phase so future agents do not retry them.
   - **Verification Evidence:** Exact test/build commands run and their results.
   - **Next Phase Handoff:**
     - *Immediate Entry Point:* What `phase_{N+1}` needs to do first.
     - *Key Files to Read:* The 3–5 most critical files for the next agent to inspect.
     - *Known Tech Debt / Open Questions:* Items deferred to later phases.
3. Inform the user that `phase_N` is complete and ready for `/clear` or `/new`.

---

## Part 4: Why This Formatting Works Well for Agents

- **Deterministic File Paths:** Using `docs/phases/phase_N/...` keeps `docs/` clean instead of cluttering the root `docs/` directory once you reach `phase_12`.
- **Checkboxes (`- [ ]`) as State Machines:** Coding agents are heavily trained on Markdown task lists. Combining checkboxes with the routing table (`- [ ] Task | Agent | Model | Files | Verify`) saves tokens while keeping the execution plan and progress tracker in one place.
- **Bounded Cold-Start:** Step 2 ("Cold-Start Protocol") prevents the classic failure where a new session spends 30,000 tokens reading old `phase_0`, `phase_1`, and `phase_2` files. It only reads the global docs + `phase_{N-1}/status.md`.

---

## 5. Project-Specific Non-Negotiable Invariants

1. **Docker-Only Execution (Zero Host Mutations):** All development, linting, typechecking, unit/integration testing, and deployment commands MUST run inside Docker containers (`docker compose` / `Makefile`). Never run `pip`, `pytest`, `ruff`, `mypy`, or application Python commands directly against the host environment.
2. **Clean Orphan Branches:**
   - `firstpass`: Pass 1 classical/geometric hierarchical recognition & micro-anomaly localization pipeline.
   - `secondpass`: Pass 2 neural detectors, dense self-supervised embeddings & PyTorch JEPA pipeline.
   - Both branches are clean orphan branches with **zero files imported** from `master` or `core`.
3. **Compute Topology:**
   - **Local Dev Host**: WSL2 Linux (`x86_64`, CPU) — primary authoring and CPU test execution.
   - **Remote GPU Host**: `bsa@192.168.1.181` (Pop!_OS 24.04, NVIDIA GeForce RTX 4070 Laptop GPU 8 GB VRAM, Docker `29.10.2` with `nvidia-container-runtime`), workspace `/home/bsa/development/bsa_dev/Nested_Contour_FD_based_Object_Recognition`.
4. **Git Cadence:** Commit locally after verified milestones; push to `origin` upon phase closure after all build, lint, typecheck, and test gates pass.

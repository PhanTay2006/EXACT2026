# EXACT 2026 — Team PromptSquad (Top 12, Round 2)

[![Competition](https://img.shields.io/badge/EXACT_2026-IEEE_IJCNN_2026-blue)](https://exact-ijcnn.vercel.app/exact)
[![Result](https://img.shields.io/badge/Round_2-Top_12-success)](#overview)
[![Base Model](https://img.shields.io/badge/Base_Model-Qwen2.5--7B--Instruct-orange)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Solver](https://img.shields.io/badge/Symbolic_Solver-Z3_SMT-purple)](https://github.com/Z3Prover/z3)
[![Serving](https://img.shields.io/badge/Serving-vLLM_Multi--LoRA_%2B_FastAPI-teal)](#quick-start--deployment)

## Overview

This repository contains **Team PromptSquad**'s inference server, LoRA adapter configurations, and neuro-symbolic pipelines for [**EXACT 2026**](https://exact-ijcnn.vercel.app/exact) (*The 2nd International XAI Challenge for Transparent Educational Question-Answering*), hosted as part of **IEEE IJCNN 2026**.

Using a single shared **`Qwen/Qwen2.5-7B-Instruct`** base model serving three task-specialized LoRA adapters via **vLLM Multi-LoRA** (~7.1B active parameters, within the competition's ≤ 8B limit) coupled with the **Z3 SMT Solver**, our solution placed **Top 12 in Round 2**.

> **Model Weights:** Large LoRA weights (`*.safetensors`, `*.bin`, `tokenizer.json`) are excluded from Git and published in [GitHub Release `v1.0.0`](https://github.com/PhanTay2006/EXACT2026/releases/tag/v1.0.0).

---

## Tóm tắt Tiếng Việt

Repository này lưu trữ mã nguồn và cấu hình mô hình của đội **PromptSquad** tham dự cuộc thi [**EXACT 2026**](https://exact-ijcnn.vercel.app/exact) (*The 2nd International XAI Challenge for Transparent Educational Question-Answering*, thuộc hội nghị **IEEE IJCNN 2026**). Với kiến trúc và quy trình xử lý trong repo này, đội đã đạt **Top 12 tại Round 2**.

- **Bài toán:** Xây dựng API tự host (`POST /predict`) tuân thủ giới hạn tổng số tham số **≤ 8B**, giải quyết chính xác và đưa ra lời giải thích minh bạch cho hai nhiệm vụ:
  - **Task 1 (`type1`) — Suy luận logic:** Trả lời câu hỏi Yes/No hoặc trắc nghiệm (A–D) dựa trên tập tiền đề ngôn ngữ tự nhiên, kèm giải thích và danh sách `premises_used` (đánh chỉ số từ 0).
  - **Task 2 (`type2`) — Giải bài toán Vật lý:** Giải các bài toán điện mạch & tĩnh điện (tính toán và lý thuyết), trả về `answer`, `unit`, `explanation` và các bước lập luận `reasoning` dạng Chain-of-Thought.
- **Giải pháp cốt lõi (Neuro-Symbolic Multi-LoRA):**
  - Dùng chung **1 base model `Qwen/Qwen2.5-7B-Instruct`** kết hợp **3 LoRA adapters** (`task1_nl2fol`, `task1_explain`, `task2_physics`) chạy đồng thời trên **vLLM Multi-LoRA** (~7.1B tham số).
  - Kết hợp **Z3 SMT Solver** để kiểm chứng chứng minh logic First-Order Logic (FOL) & trích xuất `unsat_core` cho Task 1, cũng như giải hệ phương trình vật lý chính xác cho Task 2 nhằm hạn chế ảo giác tính toán.
- **Tải trọng số LoRA:** Các file trọng số nặng được đính kèm tại [GitHub Release `v1.0.0`](https://github.com/PhanTay2006/EXACT2026/releases/tag/v1.0.0) (giải nén vào `PromptSquad_LoRA_Models/models/`).

---

## Competition Problem & Requirements

EXACT 2026 requires teams to deploy a self-hosted, open-weight API endpoint (**≤ 8B total parameters**) exposing `POST /predict` and returning a JSON list containing the answer and transparent explanation for two query types:

| Type | Task | Inputs | Required Output Fields |
| :--- | :--- | :--- | :--- |
| `type1` | Logic-Based Educational Queries (Yes/No & MCQ A–D) | `query_id`, `type`, `query`, `premises`, `options` | `answer`, `unit`, `explanation`, `premises_used` (0-indexed), `reasoning` |
| `type2` | Physics Problem Solving (electric circuits & electrostatics) | `query_id`, `type`, `query`, `premises`, `options` | `answer`, `unit`, `explanation`, `premises_used`, `reasoning` (`{"type": "cot", "steps": [...]}`) |

---

## System Architecture

```mermaid
flowchart TD
    Client["Evaluation Client"] -->|"POST /predict"| API["FastAPI Server<br/>(PromptSquad_Inference_API, :8080)"]
    API --> Router{"Request type"}

    subgraph T1["Task 1: Logic Pipeline (logic_pipeline.py)"]
        Router -->|"type1"| NL2FOL["vLLM: task1_nl2fol LoRA<br/>(NL premises -> FOL JSON array)"]
        NL2FOL --> Z3Logic["FOL-to-Z3 Parser & Solver<br/>(Entailment check + unsat_core)"]
        Z3Logic --> Explain["vLLM: task1_explain LoRA<br/>(JSON-prefix steering when Z3 decisive)"]
    end

    subgraph T2["Task 2: Physics Pipeline (physics_pipeline.py)"]
        Router -->|"type2"| PhysT1["vLLM: task2_physics LoRA (Turn 1)<br/>(3-case CoT + [Z3: ...; FIND: ...])"]
        PhysT1 --> Z3Phys["Local Z3 Equation Engine<br/>(execute_tool_local)"]
        Z3Phys --> PhysT2["vLLM: task2_physics LoRA (Turn 2)<br/>(Tool output / fallback -> #### value #### unit)"]
        PhysT2 --> Post["Unit Conversion & Phase 2 Post-Processing<br/>(reasoning: type=cot, steps=[...])"]
    end

    NL2FOL -.-> VLLM["vLLM OpenAI-Compatible Server (:8000)<br/>Qwen/Qwen2.5-7B-Instruct + 3 LoRA Adapters (~7.1B params)"]
    Explain -.-> VLLM
    PhysT1 -.-> VLLM
    PhysT2 -.-> VLLM

    Explain --> Resp["JSON Response List"]
    Post --> Resp
    Resp --> Client
```

---

## Technical Approach

### Multi-LoRA Adapters

All three adapters share **`Qwen/Qwen2.5-7B-Instruct`** as their base model and target the same 7 linear modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`):

| Adapter | LoRA `r` | `lora_alpha` | `lora_dropout` | PEFT Version | Weights Size | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `task1_nl2fol` | 8 | 16 | 0.05 | 0.18.1 | ~38.5 MB | Translates natural-language premises into a JSON array of First-Order Logic (FOL) formulas |
| `task1_explain` | 8 | 16 | 0.05 | 0.18.1 | ~77.0 MB | Generates deterministic JSON explanations grounded on Z3 results and `premises_used` |
| `task2_physics` | 32 | 64 | 0.0 | 0.19.1 | ~308.0 MB | 3-case tool-calling physics solver for electric circuits and electrostatics |

> **Important:** Because `task2_physics` uses LoRA rank **32**, vLLM must be launched with `--max-lora-rank 32`.

### Task 1 — Neuro-Symbolic Logic Pipeline (`PromptSquad_Inference_API/app/services/logic_pipeline.py`)

1. **NL-to-FOL Translation:** Prompts `task1_nl2fol` (`temperature=0.0`, `max_tokens=1024`) to convert numbered natural-language premises into a JSON array of FOL strings.
2. **FOL Parsing & Z3 Entailment Check:**
   - Normalizes Unicode/ASCII logic symbols (`¬`, `~`, `→`, `⟶`, `⇒`, `∧`, `∨`, `∀`, `∃`) and recursively parses quantifiers, connectives, predicates, and constants onto a Z3 `Entity` sort (`timeout=5000 ms`).
   - Classifies the query as `mcq` or `yes_no` and maps questions/options (A–D) to Z3 goal expressions via unary predicate and constant matching with lightweight stemming.
   - Checks entailment by refutation (`Not(goal)` → `unsat` returns `Yes`, `sat` returns `No`, otherwise `Unknown`).
3. **Minimal Proof Extraction (`get_premises_used`):** Uses Z3 `unsat_core` with `assert_and_track` on both positive (`Not(goal)`) and negative (`goal`) proofs to recover the minimal **0-indexed** `premises_used`.
4. **Grounded Explanation Generation:** Calls `task1_explain` (`temperature=0.0`, `max_tokens=512`). When Z3 produces a decisive result, injects an assistant JSON prefix (`{"answer": ..., "premises_used": ..., "explanation": "`) so the generated explanation stays consistent with the formal proof. Falls back to the model's answer if Z3 is inconclusive (`Unknown`), and normalizes `premises_used` to 0-indexed integers.

### Task 2 — Two-Turn Tool-Calling Physics Pipeline (`PromptSquad_Inference_API/app/services/physics_pipeline.py`)

1. **Turn 1 — 3-Case Reasoning & Z3 Formulation:** Prompts `task2_physics` (`temperature=0.0`, `max_tokens=768`) to classify the query into one of three workflows:
   - **Case 1:** Direct SI numerical problem → step-by-step reasoning + `[Z3: ...; FIND: variable]`.
   - **Case 2:** Numerical problem requiring unit conversion or inverse → SI equations in `[Z3: ...]`, converted after tool execution.
   - **Case 3:** Theoretical, symbolic, or multi-answer problem → direct reasoning ending with `#### values #### units`.
2. **Local Z3 Equation Engine (`execute_tool_local`):**
   - Evaluates `[Z3: ...; FIND: ...]` commands in a restricted `Z3Env` (`__builtins__: None`) with automatic `z3.Real` variable instantiation.
   - Applies physical non-negativity constraints (`>= 0`) for variables starting with `m, t, C, R, L, f, T, Z, S, r, d`.
   - Provides math helpers (`pi`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sqrt`, `Sqrt`, `abs`, `radians`, `degrees`, `If`, `min`, `max`, `Real`) and converts Z3 rational approximations (`approx(10)`) to floats.
3. **Turn 2 — Synthesis & Formatting:** Sends `[Tool Output] Z3_Solver_Output: ...` (or an `[ERROR]` fallback cue requesting manual calculation) back to `task2_physics` (`max_tokens=256`) to output `#### value #### unit`.
4. **Unit Conversion & Phase 2 Post-Processing:**
   - Applies `abs()` to Z3 numeric outputs and converts SI values to target units via `process_for_api` (`nC`/`nJ`/`nF`, `pF`/`pC`, `μC`/`μJ`, `mH`/`mT`, `mm`, `cm`, `g`, rounded to 4 decimals).
   - Uses `extract_floats_from_string` (supporting scientific notation such as `\times 10^{...}`) as a fallback when Z3 does not return a value.
   - Strips internal markers (`Step N:`, `[Z3:...]`, tool/final-answer lines) and populates `reasoning: {"type": "cot", "steps": [...]}` with cleaned equation steps (lines containing `=` or `≈`).

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Base LLM** | `Qwen/Qwen2.5-7B-Instruct` |
| **Fine-Tuning / Adapters** | PEFT (LoRA), TRL (SFT) |
| **LLM Serving** | vLLM (Multi-LoRA, OpenAI-compatible HTTP API) |
| **Symbolic / SMT Solver** | Z3 (`z3-solver`) |
| **API Backend** | FastAPI, Uvicorn, Pydantic, OpenAI Python SDK (`AsyncOpenAI`), `httpx`, `python-dotenv` |
| **Deployment Environment** | Lightning AI Studio (2-terminal setup documented in `run_lightning.sh`) |

---

## Repository Structure

```text
EXACT2026/
├── README.md
├── .gitignore
├── PromptSquad_Inference_API/              # Round 2 modular FastAPI production server
│   ├── main.py                             # FastAPI entry point (/predict, /index, /v1/models)
│   ├── requirements.txt
│   ├── run_lightning.sh                    # Lightning AI Studio 2-terminal deployment guide
│   ├── test_client.py                      # Smoke test client for type1 and type2
│   └── app/
│       ├── api/v1/
│       │   ├── router.py
│       │   └── endpoints/predict.py        # Unified POST /predict dispatcher
│       ├── core/config.py                  # Env-configurable URLs, LoRA names, token limits
│       ├── schema/payload.py               # QueryRequest Pydantic schema
│       ├── services/
│       │   ├── logic_pipeline.py           # Task 1: NL2FOL + Z3 entailment/unsat_core + Explain
│       │   └── physics_pipeline.py         # Task 2: 2-turn Z3 tool-calling + unit conversion + CoT steps
│       └── util/llm_client.py              # AsyncOpenAI client wrapper for vLLM
└── PromptSquad_LoRA_Models/                # Adapter configs + legacy monolithic app.py reference
    ├── app.py                              # Earlier single-file Phase 1 server reference
    ├── requirements.txt
    └── models/                             # Configs tracked in Git; weights in Release v1.0.0
        ├── task1_nl2fol/                   # adapter_config.json, tokenizer_config.json, chat_template.jinja
        ├── task1_explain/
        └── task2_physics/
```

---

## Quick Start & Deployment

### 1. Clone the repository & download LoRA weights

```bash
git clone https://github.com/PhanTay2006/EXACT2026.git
cd EXACT2026
```

Download the 3 pre-trained LoRA adapter archives from [GitHub Release `v1.0.0`](https://github.com/PhanTay2006/EXACT2026/releases/tag/v1.0.0) and extract them into `PromptSquad_LoRA_Models/models/`:

**Using GitHub CLI (`gh`):**

```bash
gh release download v1.0.0 -R PhanTay2006/EXACT2026 --pattern '*.tar.gz' --dir /tmp/exact_lora
for f in task1_nl2fol task1_explain task2_physics; do
  tar -xzf "/tmp/exact_lora/${f}.tar.gz" -C PromptSquad_LoRA_Models/models/
done
rm -rf /tmp/exact_lora
```

**Or using `curl`:**

```bash
mkdir -p /tmp/exact_lora
for f in task1_nl2fol task1_explain task2_physics; do
  curl -L -o "/tmp/exact_lora/${f}.tar.gz" \
    "https://github.com/PhanTay2006/EXACT2026/releases/download/v1.0.0/${f}.tar.gz"
  tar -xzf "/tmp/exact_lora/${f}.tar.gz" -C PromptSquad_LoRA_Models/models/
done
rm -rf /tmp/exact_lora
```

### 2. Install dependencies

```bash
pip install -r PromptSquad_Inference_API/requirements.txt
```

### 3. Terminal 1 — Start vLLM Multi-LoRA Server (Port `8000`)

Run from the repository root (note `--max-lora-rank 32` is required for `task2_physics`):

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules \
    task1_nl2fol="$(pwd)/PromptSquad_LoRA_Models/models/task1_nl2fol" \
    task1_explain="$(pwd)/PromptSquad_LoRA_Models/models/task1_explain" \
    task2_physics="$(pwd)/PromptSquad_LoRA_Models/models/task2_physics" \
  --port 8000
```

### 4. Terminal 2 — Start FastAPI Server (Port `8080`)

```bash
cd PromptSquad_Inference_API
uvicorn main:app --host 0.0.0.0 --port 8080
```

For Lightning AI Studio deployment notes, see [`PromptSquad_Inference_API/run_lightning.sh`](PromptSquad_Inference_API/run_lightning.sh).

### Environment Variables

All defaults are defined in [`PromptSquad_Inference_API/app/core/config.py`](PromptSquad_Inference_API/app/core/config.py) and [`PromptSquad_Inference_API/main.py`](PromptSquad_Inference_API/main.py):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_API_BASE` | `http://127.0.0.1:8000/v1` | OpenAI-compatible vLLM base URL |
| `BASE_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Shared base model identifier |
| `LORA_NAME_T1_NL2FOL` | `task1_nl2fol` | LoRA module name for Task 1 NL-to-FOL |
| `LORA_NAME_T1_EXPLAIN` | `task1_explain` | LoRA module name for Task 1 explanation |
| `LORA_NAME_T2_PHYSICS` | `task2_physics` | LoRA module name for Task 2 physics |
| `HOST` | `0.0.0.0` | FastAPI bind host (when running `python main.py`) |
| `PORT` | `8080` | FastAPI bind port (when running `python main.py`) |

---

## API Usage & Verification

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/index` | Health check (`{"message": "Exact 2026 Model Server is running!"}`) |
| `GET` | `/v1/models` | Proxies `http://127.0.0.1:8000/v1/models` to verify loaded vLLM adapters |
| `POST` | `/predict` | Unified prediction endpoint for `type1` and `type2` |

Run the included smoke test client:

```bash
cd PromptSquad_Inference_API
python test_client.py
```

### Example Request — Task 1 (`type1`)

```json
{
  "query_id": "T1_0001",
  "type": "type1",
  "query": "Is Student A eligible for graduation?",
  "premises": [
    "A student who has completed at least 120 credits is eligible for graduation.",
    "Student A has completed 118 credits."
  ],
  "options": ["Yes", "No", "Uncertain"]
}
```

### Example Request — Task 2 (`type2`)

```json
{
  "query_id": "T2_0001",
  "type": "type2",
  "query": "Two resistors R1 = 4 ohm and R2 = 6 ohm are in parallel across a 12V battery. Find the total current.",
  "premises": [],
  "options": []
}
```

### Response Format

`POST /predict` returns a JSON array containing a single prediction object:

```json
[
  {
    "query_id": "T2_0001",
    "answer": "5",
    "unit": "A",
    "explanation": "...",
    "premises_used": [],
    "reasoning": {
      "type": "cot",
      "steps": ["..."]
    }
  }
]
```

*(For `type1`, `unit` is `""`, `premises_used` contains 0-indexed premise indices derived from Z3's `unsat_core`, and `reasoning` contains the model's reasoning string or `null`.)*

---

## Acknowledgements

- **EXACT 2026** organizers (IEEE IJCNN 2026): [https://exact-ijcnn.vercel.app/exact](https://exact-ijcnn.vercel.app/exact)
- **Team PromptSquad** — Top 12, Round 2

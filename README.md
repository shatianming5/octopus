<div align="center">

<h1>
  <img src="assets/octo_logo.png" alt="Octopus" height="54" align="absmiddle" />
  &nbsp;Octopus: One Brain, Many Branches
</h1>

<p><b>Learning Multi-Agent Collaboration through Shared KV Memory</b></p>

<p>
  <b>Tianming Sha</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Junnan Li</b><sup>2</sup> &nbsp;·&nbsp;
  <b>Siqi Zhao</b><sup>3</sup>
  <br/>
  <sup>1</sup>Stony Brook University &nbsp;&nbsp;
  <sup>2</sup>University of Wisconsin–Madison &nbsp;&nbsp;
  <sup>3</sup>University of Minnesota
</p>

<p>
  <a href="paper/Octopus.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Paper PDF" /></a>
  <a href="https://huggingface.co/Tommysha/Octopus-Qwen3.5-4B"><img src="https://img.shields.io/badge/Model_Weights-Tommysha%2FOctopus--Qwen3.5--4B-fcd022?style=flat-square&logo=huggingface&logoColor=black" alt="HuggingFace Model Weights" /></a>
  <a href="https://huggingface.co/datasets/Tommysha/octopus-train"><img src="https://img.shields.io/badge/Dataset_%26_Env-Tommysha%2Foctopus--train-fcd022?style=flat-square&logo=huggingface&logoColor=black" alt="HuggingFace Dataset" /></a>
  <a href="#supported-architectures"><img src="https://img.shields.io/badge/Architectures-Qwen3.5%20%7C%20Qwen3%20%7C%20Llama--3%20%7C%20Granite--4.0--H-0d9488?style=flat-square" alt="Supported Architectures" /></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Runtime-SGLang%20%2B%20AReaL%20DAG--GRPO-2563eb?style=flat-square" alt="Runtime" /></a>
</p>

<img src="assets/octo_letters.gif" alt="The Octopus logo redrawn with symbols and the letters of fork, rewind and read. Its arms sway slowly." width="460" />

</div>

---

<p align="center">
  <img src="assets/fig2_three_ways.png" alt="Three panels. (a) One window: the query, clues, dead ends and failed attempts pile up in one context until the window limit. (b) Several agents: a lead sends task text to three agents and gets summaries back, and no agent sees another agent's work. (c) Octopus: one model runs branches that hand off work (fork), forget dead ends (rewind) and consult each other (read) over one pool of KV pages." width="98%" />
</p>

A long task makes a model manage its working memory: what to hand off, what to forget, and what to look up. Today's agents make these decisions for the model. **Octopus** lets the model make them itself. It runs one model as a tree of branches over shared memory, with three memory operations the model calls as tools: `fork` hands work to a new branch, `rewind` forgets a dead end, and `read_thread` looks at another branch's work. Our training method, **`DAG-GRPO`**, rewards a whole tree only for a correct final answer.

---

## Key Highlights

- **Three operations on one shared memory.** The server keeps what the model has already computed in pages of memory on the GPU. This is the model's KV memory: the keys and values its attention layers store. A branch's context is a map to the pages it uses. A `fork`, a `rewind`, and a read only change which pages a branch points to. None of them writes a new page.
- **Read another branch, keep your own task.** On hybrid models, which mix recurrent layers with attention layers, pasting another branch's work in as text makes more than half of the reader's next replies drop its own task and continue the other branch's. A read puts the other branch's keys and values into the reader's attention layers only. Its recurrent layers skip them.
- **`DAG-GRPO`: learning when to use them.** For each question it samples several whole trees and rewards each one only for a correct final answer. Every token (a word piece) a tree generated is then scored by how that tree did against the others, whichever branch wrote it. Work that several branches share is counted once, work dropped by a rewind still gets credit, and the training signal also flows through reads.
- **A trained 4B model reaches 48.3% on BrowseComp-Plus.** OpenAI o3 scores 49.3% with the same keyword search. A 27B model reaches 64.9% with no training.
- **Training and the three operations only work together.** Given to the model before training, the operations leave it at 26.3%, next to 26.0% for ReAct, the same untrained model working in a single thread. Training alone is not enough either. Take the trained model, switch off `fork` at test time, and it falls from 48.3% to 30.2%.

---

## Main Results

We train on OpenResearcher questions and test on BrowseComp-Plus, a benchmark of 830 deep-search questions over a fixed set of documents, searched with BM25, a standard keyword search method. No training question appears in the test set.

### 1. BrowseComp-Plus by Model Size

<p align="center">
  <img src="assets/fig1_browsecomp_by_size.png" alt="Scatter plot of BrowseComp-Plus accuracy against model size. Octopus appears twice: at 4B, trained, and at 27B, not trained, joined by a dashed line. The other points are Single-Agent GRPO, published search agents, open models and closed models, with BM25 search (filled markers) or dense retrieval (hollow markers)." width="88%" />
</p>

Qwen3.5-4B on the 830 questions of BrowseComp-Plus, with the same tools and grader in every row. Budget is the number of tokens a thread may add to its context. A thread is the starting line of work or any branch, and a branch also starts with its parent's context. For reference, OpenAI o3 and GPT-5 score 49.3% and 55.9% with BM25 search.

| Agent | Trained | Budget | Accuracy |
| :--- | :---: | :---: | :---: |
| ReAct (one thread) | no | 32K | 26.0% |
| The three operations, not trained | no | 32K per thread | 26.3% |
| Single-Agent GRPO (one thread, same reward and recipe) | yes | 143K | 44.9% |
| **Octopus** | yes | 32K per thread | **48.3%** |

A larger model with no training: Qwen3.6-27B on BrowseComp-Plus, with the same search and grader as the 4B model. A short prompt describes the three operations and when each is useful, and each single agent has a strategy prompt of its own. The long-window agent and the seven runs spend about as much inference as Octopus. This comparison shows that a larger model can use Octopus without training. It does not isolate the effect of branching.

| Agent (Qwen3.6-27B, not trained) | Accuracy |
| :--- | :---: |
| One thread, 32K window | 36.8% |
| One thread, long window | 56.1% |
| Seven 32K runs, the model picks one answer | 52.7% |
| **Octopus** | **64.9%** |

### 2. Reading Another Branch

<p align="center">
  <img src="assets/fig3_read_two_ways.png" alt="Two layer stacks of a hybrid model. (a) Pasted as text: every layer processes the pasted text, the recurrent state follows the other task, and the next reply works on the other task. (b) Mounted into attention layers only: the other branch's KV pages reach the attention layers, the recurrent layers skip them, and the next reply stays on the reader's own task." width="96%" />
</p>

Six ways to let one branch read another, measured on Qwen3.5-4B at 366 reads taken from real runs. Information kept is measured against pasting the full text. Off task is the share of the reader's next replies that work on the other branch's task.

| How the other branch is read | Extra memory | Information kept | Off task |
| :--- | :---: | :---: | :---: |
| Not read | 0 | 0.0% | 0.5% |
| Pasted as text (as in AutoGen) | +100% | 100% | 57.9% |
| Its memory inserted into every layer (as in CacheBlend) | +100% | 98.1% | 55.2% |
| A copy of its memory, shifted to the reader's position (as in KVCOMM) | +100% | 91.7% | 7.1% |
| Put into attention layers only, nothing moved | 0 | 86.1% | 2.5% |
| **Put into attention layers only, and the reader carries on after what it read (Octopus)** | 0 | 92.2% | 2.7% |

### 3. What the Model Learns

<p align="center">
  <img src="assets/fig5_learning_operations.png" alt="Three line charts of the share of training episodes over training steps 1 to 43, with a dashed line at step 15. (a) Handing off: episodes with a first-turn fork, and episodes with tree depth of at least 3. (b) Forgetting: rewinds in the root and rewinds in workers. (c) Consulting: episodes that read another branch." width="96%" />
</p>

No reward names an operation, and the model learns all three. The three operations take hold together around training step 15. By the end of training nearly every episode hands off work on its first turn, rewinds have moved from the starting thread to its branches, and most episodes consult another branch. An episode is one attempt at one question.

We took the trained 4B model and removed or limited one operation at test time. Accuracy falls as fewer branches are allowed. Removing `fork` costs the most and removing `rewind` costs less. Removing `read_thread` changes accuracy by an amount that is within noise on this benchmark.

| Trained 4B model at test time | Accuracy |
| :--- | :---: |
| All three operations, up to ten branches | 48.3% |
| At most four branches | 42.7% |
| At most two branches | 37.7% |
| `fork` removed | 30.2% |
| `rewind` removed | 42.3% |
| `read_thread` removed | 46.3% |

**Limits.** The paper tests one kind of task, deep search, and one family of hybrid models. A tree also does more work per question than a single thread. At equal cost, repeated runs of Single-Agent GRPO are ahead when Octopus is limited to 2, 4, or 6 branches, and level with it at 8 and 10.

---

## Execution Primitives & Supported Architectures

### Five Cursor-Level Execution Primitives

| Primitive | Signature | GPU Radix KV & Hybrid Recurrent (`h_t`) Semantics |
| :--- | :--- | :--- |
| **`fork`** | `fork({b_1: g_1, ...})` | Increments parent radix KV page ref-counts in $\mathcal{O}(1)$ (`0` new pages), clones hybrid recurrent state $\mathbf{h}_{\text{end}}(c)$, and grants each child a fresh `32K` token budget. |
| **`rewind`** | `rewind(k, note)` | Resets active cursor to step-$k$ checkpoint $c_k$, restores exact pre-detour recurrent state $\mathbf{h}_{\text{end}}(c_k)$, and injects a concise pivot note while keeping pruned leaves in the RL credit graph. |
| **`read_thread`** | `read_thread(A, [s, e])` | Zero-copy mounts sibling $A$'s KV pages $c_A[s:e)$ into full-attention layers $\mathcal{L}_{\text{mount}}$ under monotonic position offsets $s(c'_B) = \max(p_B, e_A + 1)$; recurrent layers $\mathcal{L}_{\text{rec}}$ skip the mounted span. |
| **`wait`** | `wait([b_1, ...])` | Suspends caller decoding at zero active compute while retaining its GPU cursor handle, resuming with compact child return payloads upon completion. |
| **`done`** | `done(summary)` | Closes the active branch (or concludes the episode at the root) and freezes its radix cursor into an immutable, mountable snapshot. |

### Supported Architectures

Octopus integrates dense, sparse-MoE, and hybrid recurrent-attention families across both SGLang serving and prefix-tree packed `DAG-GRPO` training via a declarative hook registry (`octopus/rl/model_hooks.py`, `lora_targets.py`, `seq_tiles.py`):

| Model Family | Layer Topology | Serving KV Mount & State Hook | Prefix-Tree Packed Training & LoRA Hook |
| :--- | :--- | :--- | :--- |
| **`Qwen3` / `Llama-3` (Dense)** | $L$ Full-Attn + SwiGLU ($\mathcal{L}_{\text{rec}} = \emptyset$) | Middle-layer sparse mount (`OCTOPUS_MOUNT_LAYERS`, e.g., `9/36` layers, `96.9%` argmax agreement) | `CONV_CONTEXT = 0`; split mounted vs. unmounted varlen FlashAttention passes |
| **`Qwen3-MoE`** | $L$ Full-Attn + Top-$K$ MoE ($K=8$) | Attention-only Radix KV mount; `0` expert state copy on `fork`/`rewind` | Deduplicated prefix-tree tokens batched into a single grouped MoE GEMM |
| **`Qwen3.5` (Dense & MoE)** | `24` Gated DeltaNet + `8` Gated Full-Attn | All `8` Full-Attn layers 0-copy mount; `24` GDN layers clone/restore $\mathbf{h}_k$ & skip mounts | `CONV_CONTEXT = 3` (`tree_conv`) + `fla` `chunk_gated_delta_rule` + `16K` activation tiling + fused `in_proj_qkvz` LoRA |
| **`Granite-4.0-H`** | Mamba-2 SSD + GQA Full-Attn + MoE | Transitive $X \leadsto A \leadsto C$ Attn KV mount (`98.5%` agreement); Mamba-2 state skips mounts | `CONV_CONTEXT = d_conv - 1`; Mamba-2 SSD mapped to `fla` `chunk_simple_gla` + patched Mamba `out_proj` LoRA |

---

## Repository Architecture

```text
octopus/
  runtime/       Fork-tree execution runtime (tree.py: CursorRuntime), single-thread loop (core.py), OCTOPUS_* settings
  serving/       Server-resident cursor protocol (delta_render, cursor_store, cursor_audit) & attention-only KV mount (kv_mount)
  rl/            Prefix-Tree Packed DAG-GRPO trainer on AReaL: workflow / group (R = 2y - 1), prefix_tree actor, model_hooks, LoRA, proxy
  envs/search/   Offline deep-search environment (OpenResearcher training & BrowseComp-Plus evaluation, BM25 / reader service)
  envs/swe/      Containerized multi-task SWE environment on Harbor (udocker / Singularity, coupled task bundles)
  eval/          Evaluation harnesses: search_dev_eval (Validation & BrowseComp-Plus), bcp, dev_eval (SWE)
  tools/         Counterfactual probes & diagnostics (kv_read_probe, mount_check, tree_check)
scripts/         Deployment (deploy.sh, check_env.sh), RL launchers (rl_env/), evaluation runners (eval/), architecture checks
patches/         SGLang 0.5.19 & AReaL overlays for server-resident cursors, zero-copy KV mounting, and online LoRA updates
baselines/       External KV-sharing & multi-agent baseline reproductions (Route A cross-architecture KV-mount probes)
tests/           Unit & GPU integration test suites (pytest)
docs/            Detailed protocol specifications and systems design documents
paper/           Full technical report PDF (Octopus.pdf)
```

Module imports enforce a strict acyclic layering (`runtime / serving ← rl ← envs ← eval ← tools`, with `envs.swe` and `envs.search` mutually isolated), verified automatically via `python scripts/import_graph.py`.

---

## Quickstart

### 1. Environment Setup & Automated Deployment

Trained **Octopus-Qwen3.5-4B** Step-45 (`DAG-GRPO` Rank-64 LoRA) weights are hosted at [`Tommysha/Octopus-Qwen3.5-4B`](https://huggingface.co/Tommysha/Octopus-Qwen3.5-4B), and pre-packaged environments, SGLang/AReaL cursor-mount overlays, Harbor task bundles, and pre-built BM25 indices (`OpenResearcher` + `BrowseComp-Plus`) are hosted at [`Tommysha/octopus-train`](https://huggingface.co/datasets/Tommysha/octopus-train) (`code` branch: ~330 MB; `search` branch: ~57 GB).

**Prerequisites:** Linux `x86_64` (or `aarch64` GB200 via `scripts/beta/install_env.sh`), NVIDIA driver supporting CUDA 12.9, `git`, `curl`, `patch`, `gcc`, and `fusermount3` (`/dev/fuse`; root/Docker not required).

```bash
git clone https://github.com/shatianming5/octopus.git && cd octopus

# 1) Fetch codebase snapshot and datasets (--search also pulls the 57 GB BM25 search corpus & training queries)
bash scripts/deploy.sh $ROOT fetch --search

# 2) Build Python virtual environments, download Qwen3.5-4B, and apply SGLang + AReaL cursor/mount overlays
bash scripts/deploy.sh $ROOT install

# 3) Verify overlays, model checksums, dependency graph, and live serving/search health
bash scripts/deploy.sh $ROOT check --gpu 0
```

For lightweight local development and CPU unit testing without a full cluster setup:

```bash
uv sync --python 3.12 --extra tiny-lora --extra test
pytest -m "not gpu"
python scripts/import_graph.py
python scripts/check_agent_equivalence.py
```

### 2. Launching the BM25 Search & Reader Service

```bash
source $ROOT/harbor/scripts/env.sh

# Serve the OpenResearcher / BrowseComp-Plus BM25 index + 8K paginated document reader
$ROOT/areal/.venv/bin/python -m octopus.envs.search.service serve \
  --corpus browsecomp-plus \
  --root $ROOT/search-data \
  --backend bm25 \
  --port 8000 \
  --workers 8
```

### 3. Training with Prefix-Tree Packed `DAG-GRPO`

```bash
source $ROOT/harbor/scripts/env.sh

# Launch SGLang cursor/mount rollout servers + AReaL prefix-tree packed DAG-GRPO trainer
RL_ENV_FILE=scripts/rl_env/rl_run.search.env scripts/rl_env/rl_run.sh start search-run

# Check live training & KV-pool admission status, or stop cleanly
RL_ENV_FILE=scripts/rl_env/rl_run.search.env scripts/rl_env/rl_run.sh status search-run
```

### 4. Evaluating Branching Agents

```bash
# Download the trained Step-45 Rank-64 LoRA adapter from HuggingFace
hf download Tommysha/Octopus-Qwen3.5-4B --local-dir $ROOT/models/Octopus-Qwen3.5-4B

# Start SGLang evaluation servers with trained LoRA adapter(s)
scripts/rl_env/eval_serve.sh start 0,1,2,3 rq1-v45=$ROOT/models/Octopus-Qwen3.5-4B

# Evaluate on BrowseComp-Plus (830 queries) or OpenResearcher Validation (500 queries)
OCTOPUS_SEARCH_URL=http://127.0.0.1:8000 \
  python -m octopus.eval.search_dev_eval \
  --set browsecomp-plus \
  --servers http://127.0.0.1:30000,http://127.0.0.1:30001,http://127.0.0.1:30002,http://127.0.0.1:30003 \
  --lora rq1-v45 \
  --out outputs/bcp_rq1_v45.jsonl \
  --run /path/to/run_log_dir
```

---

## Documentation

| Document | Scope |
| :--- | :--- |
| **[`paper/Octopus.pdf`](paper/Octopus.pdf)** | Full technical report (*Octopus: One Brain, Many Branches—Learning Multi-Agent Collaboration through Shared KV Memory*) |
| [`docs/cursor-protocol.md`](docs/cursor-protocol.md) | Server-resident cursor protocol, cross-family chat-template delta probing, SGLang/AReaL patches, and KV mounting |
| [`docs/cross-branch-read.md`](docs/cross-branch-read.md) | `read_thread` runtime execution and differentiable prefix-tree packed + mounted-KV forward/backward pass |
| [`docs/rl-plan-episodes.md`](docs/rl-plan-episodes.md) | Tree/DAG episode RL dataflow, outcome rewards ($R = 2y - 1$), fork/done protocol, and `rewind` credit |
| [`docs/search-env.md`](docs/search-env.md) | Deep-search environment protocol, BrowseComp-Plus parity, and KV-aware episode admission (`OCTOPUS_ROUTE_KV`) |
| [`docs/trainer-memory.md`](docs/trainer-memory.md) | Prefix-tree packed memory layout, `16K` sequence tiling, pinned-host activation slabs, and `chunk_major` FSDP2 execution |
| [`docs/kv-read-probe.md`](docs/kv-read-probe.md) | Counterfactual probe suite comparing attention-only monotonic KV mounting against text copy, full splice, and RoPE relocation |
| [`docs/search-read-hijack.md`](docs/search-read-hijack.md) | Live blind-judge off-task hijacking audit and counterfactual SGLang mount diagnostics |
| [`docs/ablations.md`](docs/ablations.md) | Tree width ($W_{\max}$) and recursive depth ($D_{\max}$) scaling ablations |
| [`docs/task-bundles.md`](docs/task-bundles.md) | Coupled SWE task bundles and CooperBench multi-agent feature-pair construction |
| [`docs/dev-notes-zh.md`](docs/dev-notes-zh.md) | Archived internal engineering notes & historical run logs (Chinese) |

---

## Citation

If you find Octopus useful in your research or agent systems, please cite our technical report:

```bibtex
@techreport{sha2026octopus,
  title       = {Octopus: One Brain, Many Branches---Learning Multi-Agent Collaboration through Shared KV Memory},
  author      = {Sha, Tianming and Li, Junnan and Zhao, Siqi},
  institution = {Stony Brook University and University of Wisconsin--Madison and University of Minnesota},
  year        = {2026},
  month       = nov,
  url         = {https://shatianming5.github.io/octopus/},
  pdf         = {https://shatianming5.github.io/octopus/assets/Octopus.pdf}
}
```

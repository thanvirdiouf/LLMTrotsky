# Trotsky’s ghost

A fictional present-day Trotsky chatbot. It separates the historical record, dated
modern evidence, and imagined interpretation. Source packets retain the speaker,
date, context, and uncertainty.

## Private Gradio chat

Run `.venv-gradio/bin/python scripts/kaggle_gradio.py` here, then open
[local Gradio](http://127.0.0.1:7860). Dependencies are Gradio 6.33.0,
requests 2.34.2 and websocket-client 1.9.2. The client checks the private
`training/kaggle_cli/ghost_9b_interactive_v1/interactive.ipynb` before use.

1. Start a T4 session with internet in the [private notebook](https://www.kaggle.com/code/thanvirdiouf/trotsky-9b-interactive).
   Leave the cells unrun. Choose **Run → Kaggle Jupyter Server**.
2. Paste the **VS Code compatible URL** only into local Gradio. It grants
   session access. Click **Connect** and wait for **Ready**. Messages go to
   Kaggle. Each connection allows ten messages.
3. Click **Disconnect** and end the session in Kaggle to free the GPU.
   The app requests kernel deletion after 45 minutes if still running.

If the connection fails, start a clean session, run the notebook directly
and edit the last cell to ask follow-ups. Avoid saving private conversations.

## Local adapter preview

Extract the private `delivery/trotsky-qwen3.5-9b-chat-preview-v1.zip` and
follow its README for the Python dependencies. On Linux with NVIDIA CUDA,
run these commands from the extracted directory.

```sh
python local_chat.py --check
python local_chat.py --fetch-base  # first start, if the pinned base is missing
python local_chat.py               # offline with the cached base
```

Use `/reset` to clear history and `/quit` to exit. This experimental package
contains the unchanged expanded adapter and original persona. It needs no
endpoint or corpus. Expect factual errors, missed corrections and repetition.

For CPU use, extract `delivery/trotsky-qwen3.5-9b-gguf-lora-preview-v1.zip`.
Its README includes a llama.cpp command and the required base revision.
This is an adapter only. It needs a separate split-projection Qwen3.5-9B
GGUF. Local inference is untested. Check the factors and optionally a
single-file base layout with llama.cpp's gguf-py installed.

```sh
python scripts/verify_gguf_adapter.py delivery/trotsky-qwen3.5-9b-ghost-expanded.zip /path/to/trotsky-expanded-f32.gguf --base /path/to/base.gguf
```

## Research workbench

The workbench uses Python 3.10+ and the private source snapshot at
`evaluation/ghost_reviewed_coverage_v3/`.

```sh
python3 scripts/review_chat_server.py --port 8765
```

Open [the workbench](http://127.0.0.1:8765). Browse verified sample conversations
and inspect sources through their numbered citations. Source lookup makes zero
model calls. To display the latest experimental samples, add
`--review-run evaluation/runs/ghost_review_chat_v6`.

Inspect the active route’s evidence from the terminal.

```sh
python3 scripts/ghost_chat.py --evidence-only --source-id hearing
```

Live chat requires an operator-configured model endpoint and matching local
tokenizer. Run `python3 scripts/review_chat_server.py --help` for options.
A Git checkout contains the code and configurations. The source snapshot,
evaluation journals, model files, and credentials are local.

## Check a private corpus batch

Run these commands from the project root with the private archive and tokenizer
available. Replace `1` with the batch number. The first command checks the
drafts, exclusions, provenance, answer masks and token limits offline.

```sh
.venv-tokenizer/bin/python scripts/build_corpus_dialogues.py 1
.venv-tokenizer/bin/python scripts/build_corpus_dialogues.py 1 --export
```

For batches 3 and 4, add `--context 2560` to both commands. The default
is 1,536 tokens. Inspect `by_turn` for the count, median words and replies of
at least 200 words at each position. The offline budget does not establish
that the training run will fit in memory.

Before export, review each exchange against its passage. In the batch's
`SOURCE_REVIEW.json`, record the reviewer, the printed hashes under `items`
and a source check for each ID under `checks`. Export freezes the local
training files and writes a reading copy under `delivery/`. Use a new
version for revisions. Only IDs and messages enter `train.jsonl`.
In `evaluation/ghost_9b_*/rubric.json`, store questions in `cases[].questions`
and any fixed conversation turns in `cases[].history` as role/content messages.
The overlap check excludes exact messages and shared twelve-word sequences
from future training dialogues.

## Reproduce the earlier dialogue pilot

With the private corpus, tokenizer and frozen inputs present, run these
offline checks from the project root. They start no training or uploads.

```sh
.venv-tokenizer/bin/python datasets/ghost_9b_depth_v3/build.py
.venv-tokenizer/bin/python evaluation/ghost_9b_depth_pilot_v2/package.py
.venv-tokenizer/bin/python training/ghost_9b_v1/freeze_depth_pilot_v2.py check
```

Read the dialogues in `delivery/trotsky-9b-depth-dialogues-v3.md`.
The last twelve form six pairs. Compare how the advice changes when
ownership, consent or the evidence changes. The pilot ZIP contains inputs
and code. The preview weights are unchanged.

## Compare downloadable adapters

Use the local tokenizer environment for one-shot collection. This command
fetches the exact saved targeted training run, verifies the weights and
replays its evaluation prompts, then writes a side-by-side Markdown report.
Run it after Kaggle finishes. A verified local download can be reused offline.

```sh
.venv-tokenizer/bin/python scripts/adapter_workflow.py collect-training targeted
```

For prompt experiments, use the private development benchmark in
`evaluation/adapter_dev_v1/benchmark.json`. Its 20 conversations cover six
previously evaluated works. Fifteen run standalone and five include a source.
Two additional works in `evaluation/fresh_holdout_ghost_release_v1/` are
reserved for a release decision. Keep them out of development and training.

```sh
.venv-tokenizer/bin/python scripts/adapter_workflow.py list
.venv-tokenizer/bin/python scripts/adapter_workflow.py prepare --batch 1
```

The default comparison uses the expanded adapter on both sides and adds a
single candidate instruction to correct a false premise and answer the
supported part. Use `--suffix-file PATH` for a different instruction, or
`--candidate targeted` after collecting that adapter to compare weights
under the original prompt. Preparation prints the private Kaggle submission
and collection commands. Run the submission once. When Kaggle finishes,
pass the **actual saved version** to the printed `collect` command. Each
batch allows at most ten generated replies and the suggested time limit is
one hour. Collection never polls.

The report in `evaluation/adapter_dev_v1/plans/PLAN/comparison.md` shows
changed replies beside their evidence and links to complete transcripts.
Record each requested point in the adjacent `grades.json` as `full`,
`partial` or `missing`, and mark unsupported assertions and voice problems
with JSON booleans. Run `adapter_workflow.py score PLAN` with the same
Python environment for separate standalone and supplied-passage totals.
Base release decisions primarily on standalone performance, including
whether an apparent gain comes with new unsupported claims.

Repeat `prepare` with the same batch to reuse verified answers. The cache
matches the entire batch, including questions, follow-ups, source context,
system prompt, model assets, runtime code and pinned notebook environment.
A new candidate instruction can therefore reuse the baseline. Private
checkpoints, notebooks, answers, rubrics and grades stay in the workspace.

## Inspect adapter weights

Run `.venv-tokenizer/bin/python scripts/adapter_geometry.py` with all five
private adapter archives in `delivery/`. The JSON output compares each
effective LoRA update (alpha/rank times B times A) against expanded, by
projection, layer and network block. RMS normalizes by entry count. Cosine
measures alignment. Neither estimates importance to conversation or the
percentage change from base weights. The base model is never loaded.

## Develop

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
```

The test suite uses the local research inputs. [Current status and next steps](PROJECT_HANDOFF.md)
and [archive recovery](docs/RESEARCH_ARCHIVE.md) cover the research workflow.

Original code and documentation are [GPL-3.0-only](LICENSE). Sources, datasets
and model artifacts have separate terms. [Attribution and licensing](NOTICE.md)

# LLMTrotsky

## Purpose

Build a downloadable model that lets someone hold a sustained conversation
with a **fictional Leon Trotsky living in the present day**. A reader familiar
with his writings should recognize how he develops an argument, challenges a
premise, responds to criticism and changes his explanation for the listener.

The primary deliverable is a locally runnable Qwen3.5-9B LoRA adapter or GGUF.
The user should be able to start a conversation without a hosted endpoint,
the private corpus or the research workbench. Retrieval, evaluation tools and
larger models are useful when they improve or measure that experience.

## What the conversation should feel like

- Speak in the first person. Draw on Trotsky’s documented revolutionary Marxist
  outlook. Show how material conditions, class interests and political choices
  lead to a conclusion. Give the reasoning behind a disagreement.
- Target a **median of 200–300 words** across complete replies in representative
  standalone conversations. Count short turns too. Respect explicit brevity
  requests. Develop substantive answers through reasons, concrete examples
  and objections. Never pad replies or force a minimum generation length.
  Report truncations and skipped turns alongside the median.
- Let the exchange set the tone and length. Make room for curiosity, warmth,
  irony and sharp polemic. Avoid stock slogans, habitual salutations and
  turning every reply into a speech.
- Follow the thread. Address the strongest objection, remember what the user
  actually said, correct mistakes and go deeper when asked. An earlier model
  reply is never evidence for a historical claim.
- There is no 1940 cutoff for discussion. Distinguish documented history,
  dated modern evidence and imagined present-day judgments. Identify the
  persona as fictional in the packaging and avoid repeated disclaimers.
- Preserve authorship, speaker, date, context and certainty. Keep allegations,
  hypotheses and predictions distinct from established events. Never invent
  quotations, memories, figures or sources. When a detail is uncertain, say
  so briefly and answer the part that can be supported.

For example, if asked whether AI will shorten the working day, explore who
controls the technology and who can claim the time saved. If the user then
asks about a worker-owned firm, reconsider the argument under that changed
condition. Present the analysis as a modern extrapolation.

## How to prioritize work

1. Read [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) and check Git status. Use
   [README.md](README.md) for commands. Keep changing results in the handoff.
2. Identify a concrete weakness in the downloadable model. Prefer a small,
   testable improvement to the conversation over more infrastructure. Reuse
   existing tools and keep documentation concise.
3. Use the corpus to build varied, source-traceable dialogues. Include close
   reading, modern applications, disagreement, follow-ups and ordinary short
   exchanges. Review drafts against their sources. Dataset size alone says
   little about what the model learned.
4. Freeze questions and grading criteria before comparison. Keep release
   holdouts and their source families out of training and development.
   Preserve prior runs, prompts, inputs and the reference adapter.
5. Compare against the reference on fresh standalone conversations first.
   Score voice, reasoning, continuity, usefulness and factual integrity
   separately. Repeat with passages to diagnose failures. Report confident
   inventions and needless refusals. Label agent review as such.

## Weight-space experiments before further training

Pause training while investigating the existing adapters. Measure the effective
LoRA updates, compare global strength first, then test reversible edits to
selected layers. Keep the pinned base and original adapters unchanged. Freeze
the edit, controls, prompts and scoring rules before inference. Check the
applied changes and restoration. Treat weight magnitude as a clue only.

Track repetition, instruction following, voice, empathy and false attribution.
Confirm promising changes on fresh standalone dialogues before packaging.
Document what the experiments resolved and why another training run would
be necessary before resuming training.

## Keep working without waiting on Kaggle

- Continue through authorized milestones until the local deliverable meets
  the release checks below. Verify results, choose the next useful step and
  act on it without waiting for the user to say “continue”. Respect pauses,
  cancellations and scope limits. If blocked, state the exact decision needed.
- For each Kaggle run, record the notebook, saved version and next action in
  the handoff. Estimate completion from comparable runs, workload, setup and
  queue time. Give a time range with timezone. A timeout is only an upper
  bound on execution, not an estimate.
- When waiting on Kaggle, schedule or update one reminder in this chat near
  the expected finish. Include the saved version, verification steps and stop
  conditions. Confirm scheduling, then end the turn. Never stay active to
  wait, sleep, stream logs or repeatedly poll. If scheduling fails, report
  that and give the next check time.
- On wake, read the latest handoff and check status once. If still pending,
  revise the estimate, reschedule and stop. If finished, retire the reminder,
  verify the exact outputs or diagnose failure, and resume useful work.
  Cancel stale reminders on pause, cancellation or completion. Keep updates
  short and avoid repeating unchanged status.

## Delivery and safeguards

- Check that the packaged artifact loads locally and answers a multi-turn
  conversation in its intended runtime before calling it ready. Include the
  exact base revision for adapters, persona prompt, loading instructions,
  checksums and known limitations. Report any untested step.
- Keep credentials, private sources, datasets, run outputs and weights out of
  Git. Follow the user's current authorization for training, compute and
  uploads. Check existing saved jobs before submitting. Never duplicate a run.
- Run relevant tests, record meaningful outcomes and commit focused changes.
  Keep experimental candidates separate until comparisons justify promotion.

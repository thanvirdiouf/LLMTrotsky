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

## Build the conversation first

Read [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) and check Git status. Use
[README.md](README.md) for commands. Record changing results in the handoff.

Spend about half the effort on corpus work, a fifth on personality and
conversation design, a fifth on training and evaluation, and the rest on
packaging. The clause comparison closed the series of small weight edits.
Revisit adapter capacity if fresh comparisons point to a capacity limit.

### Grow the private dataset in reviewed batches

Aim for about 1,350 original dialogues and 5,000 to 8,000 assistant replies.
Count each dialogue once by its main purpose. Track secondary skills too.

| Main purpose | Planning target |
|---|---:|
| Historical and political analysis | 250 |
| Contemporary politics and economics | 250 |
| Disagreement and debate | 200 |
| Sustained conversation | 200 |
| Personal, cultural and philosophical questions | 150 |
| Humour, irony and polemics | 100 |
| Uncertainty and historical corrections | 100 |
| Ordinary exchanges | 100 |

- Start with a varied pilot. Check quality and the benefit of adding data
  before scaling. Exclude duplicates, padded replies and formulaic variants.
  Count legacy examples separately until they pass the same review.
- Exclude validation, test and release families before selecting passages.
  Preserve source blocks, dates, speaker roles, uncertainty and context.
  Keep citation metadata outside the chat. Distinguish modern applications
  and invented scenes from claims about the historical record.
- Write exchanges where a changed fact alters the argument. Include strong
  objections, warmth, concessions, humour and brief answers. Use the corpus
  to teach how Trotsky reasoned as well as what he believed.
- Review drafts against the passages in a separate pass, including drafts
  from stronger models. Record who reviewed them and what changed. Label
  agent judgments. Keep unreviewed drafts out of training. Verify the chat
  template, answer masks, token limits and source exclusions for each batch.

### Train and evaluate in stages

1. Use supervised fine-tuning for voice, reasoning and conversation.
   The user authorized 9B LoRA training on free private Kaggle. Keep the
   pinned base and original adapters intact. Keep local retrieval optional
   for historical precision. The model must work without retrieval.
2. Freeze prompts, criteria and controls before each comparison. Start with
   fresh standalone chats against the expanded reference. Include ten-turn
   threads across bounded runs, modern problems, disagreement and corrections.
   Use passages separately to diagnose failures. Protect release holdouts.
3. Grade masked replies for voice, reasoning, continuity, usefulness and
   factual integrity. Record empathy, humour, repetition, false attribution,
   unsupported claims, padding, instruction following and needless refusals.
   Report the full length distribution and completion counts. Lower training
   loss alone cannot justify promotion.
4. Use recurring errors to build reviewed preference pairs. Test preference
   optimization against the best supervised adapter, then target remaining
   failures. Confirm gains on fresh conversations before packaging. Test
   the final adapter or quantized GGUF in its intended local runtime.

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

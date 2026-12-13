# Project handoff

The current deliverable is a private Qwen3.5-9B PEFT adapter for a fictional
present-day Trotsky. Keep the expanded adapter and original persona as the
experimental reference. The workbench uses the base model and reviewed sources.
See the [comparison workflow](README.md#compare-downloadable-adapters).

## Verified results

- The expanded run trained on 332 retained seed conversations and 200 reviewed
  additions from 59 packets across nine works. Verification covered all 532
  updates, 24,418 supervised tokens and 496 LoRA tensors. Model drafts were excluded.
- The private `delivery/` directory holds expanded and targeted adapters,
  tokenizer, prompt, loading examples and the training data with source excerpts.
- The expanded adapter covered 5/15 standalone points versus 4/15 for the
  earlier adapter and 2/15 for the base. All six base openings hit the token cap.
- In the paired test, passages raised opening coverage from 1/9 to 6/9 and
  follow-up coverage from 0/4 to 1/4. On two other works both adapters scored
  0/6 standalone. With passages, expanded scored 4/4 and targeted 3/4.
- Both prompts scored 2/8 on the first development batch. Unsupported claims
  rose from one reply to three with the candidate instruction. See the local
  comparison and grades in `evaluation/adapter_dev_v1/plans/eedf61a67f298cf7/`.
  These are small development reviews by the implementing agent.
- Private premise check v1 verified all ten replies. On one familiar Mexico
  article, full points rose from 2/10 standalone to 9/10 with text (accurate
  premises 0→4, reversed 2→3, missing detail 0→2). From memory the adapter
  invented a 110–10 vote and a second procedure. With text it correctly
  withheld the count and explained publication. See local
  `evaluation/runs/ghost_9b_premise_check_v1/SOURCE_REVIEW.json`.

## Pending work

**Standalone dialogue first.** Expanded has 425 one-turn and 107 two-turn
examples. Calibration adds only single turns. Private Kaggle
`thanvirdiouf/trotsky-9b-dialogue-v1/1` was confirmed running on 13 December
(1 h cap, inference only). Do not resubmit. Two five-turn chats test changed
assumptions, disagreement, creative voice and attribution without passages.
Collect saved version 1 once into `evaluation/runs/ghost_9b_dialogue_v1/download/`.
Check `dev_result/plan.txt` and hashes against `evaluation/ghost_9b_dialogue_v1/protocol.json`.
Replay with `scripts/evaluate_ghost_source_pair.py` using the frozen input,
hashed result directory and expanded adapter tokenizer. Grade against the
local rubric before deciding on new training. Keep test scenarios out of training.

Local `datasets/ghost_9b_calibration_v1/` adds six triples to the unchanged
532 rows. Each pairs a missing-detail question with and without text and
adds a true or false premise control. All 550 rows fit 1,024 tokens with
25,090 supervised tokens. Source blocks, holdout families and exact question
overlap with development and premise checks were checked. Agent-authored,
untrained. Freeze a fresh comparison before training. Compare invented
specifics, useful partial answers and unnecessary refusals against expanded.
Keep both release works reserved.

The v18 conversation trial retrieved all five intended packets. All factual
bodies were supported, but three replies incorrectly announced a correction.
For future workbench research compare matched correct and erroneous prior claims against selected
evidence and use neutral wording on topic switches. Existing 27B trials use the
same private Kaggle notebook, two free T4s, at most ten displayed replies,
thirty evaluation calls and one short probe per run. Promotion, paid compute
and publication require separate scope.

See [research recovery](docs/RESEARCH_ARCHIVE.md) for the complete experiment
history, frozen designs, previous tools and original tests.

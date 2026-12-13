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

- Standalone dialogue v1 (private saved 1) verified 10/10 completed replies.
  Agent review gave 2 full, 7 partial and 1 missing turn checks. Dispatch
  repeated turn 3 verbatim instead of addressing the sister. Novel rejected
  false attribution without identifying generated lines. No confident inventions.
  See local `evaluation/runs/ghost_9b_dialogue_v1/SOURCE_REVIEW.json`.

## Pending work

Private Kaggle `thanvirdiouf/trotsky-9b-sustained-adapter/1` running as of
00:17 IST on 14 December. Never resubmit. Estimate 00:47–01:07 IST based on
the earlier 532-step run plus longer examples, setup and queue variance.
Two-hour execution cap. On completion run
`.venv-tokenizer/bin/python scripts/adapter_workflow.py collect-training sustained`.
Review the full turns, including identical replies omitted from the diff.
In the raw output `prior` is the expanded reference and `expanded` the new
candidate. Keep the key hidden while grading. Diagnose failures before retries.

Sustained v1 adds 21 agent-authored five-turn conversations from nine works
to the unchanged 532 expanded rows. The separate 18 calibration examples
remain untrained. All 553 rows fit (591 tokens maximum), with 27,639 supervised
tokens. Source blocks and holdout families checked. Local freeze and source
notes live in `datasets/ghost_9b_sustained_v1/`. Private data-only export in
`delivery/ghost-9b-sustained-dialogues-v1.zip`.

The frozen library scenario compares expanded and a fresh rank-8 LoRA
under the original prompt, five standalone turns each. Score A/B before
opening the key. Use the local rubric and report repetitions, unsupported
attribution, voice and later-turn coverage. This small comparison changes
data, update count and shuffle order. Require broader tests before promotion.
Keep release works reserved.

The v18 conversation trial retrieved all five intended packets. All factual
bodies were supported, but three replies incorrectly announced a correction.
For future workbench research compare matched correct and erroneous prior claims against selected
evidence and use neutral wording on topic switches. Existing 27B trials use the
same private Kaggle notebook, two free T4s, at most ten displayed replies,
thirty evaluation calls and one short probe per run. Promotion, paid compute
and publication require separate scope.

See [research recovery](docs/RESEARCH_ARCHIVE.md) for the complete experiment
history, frozen designs, previous tools and original tests.

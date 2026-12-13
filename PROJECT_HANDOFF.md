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
- Private sustained adapter v1 verified 553 updates, 27,639 supervised
  tokens, 496 tensors and ten completed replies. It added 21 five-turn chats
  across nine works to expanded. Calibration remains separate. Data, notes
  and key in `datasets/ghost_9b_sustained_v1/`. Experimental zip in
  `delivery/trotsky-qwen3.5-9b-ghost-sustained.zip`. Local inference untested.
- Library standalone review with adapter labels concealed until grading
  found five partial turns for expanded and three missing then two partial
  for sustained. Neither fabricated a speech. Sustained repeated its closing
  sentence despite a new constraint and neither protected small publishers.
  Keep expanded. One agent-reviewed conversation cannot isolate effects of
  changed data, order or step count. See the run's local SOURCE_REVIEW.json.

## Pending work

Private `thanvirdiouf/trotsky-9b-dev-d1ef863d1aa64293/1` submitted 01:00 IST
14 December. Do not resubmit. Estimate 01:10–01:20 IST allowing for setup,
queue and two adapter loads for ten replies. One-hour cap. On completion use
`.venv-tokenizer/bin/python training/ghost_9b_v1/books_passage.py collect d1ef863d1aa64293 --version 1`.
The wrapper binds the isolated benchmark. Review both full transcripts under
`evaluation/ghost_9b_books_passage_v1/` against unchanged library criteria.
Only a familiar 1923 excerpt on forming party opinion was added. Distinguish
useful analogy from false historical attribution. This diagnoses evidence
use, not standalone readiness. Preserve release works and avoid promotion.

The v18 conversation trial retrieved all five intended packets. All factual
bodies were supported, but three replies incorrectly announced a correction.
For future workbench research compare matched correct and erroneous prior claims against selected
evidence and use neutral wording on topic switches. Existing 27B trials use the
same private Kaggle notebook, two free T4s, at most ten displayed replies,
thirty evaluation calls and one short probe per run. Promotion, paid compute
and publication require separate scope.

See [research recovery](docs/RESEARCH_ARCHIVE.md) for the complete experiment
history, frozen designs, previous tools and original tests.

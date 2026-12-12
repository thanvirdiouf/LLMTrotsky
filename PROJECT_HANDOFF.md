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

## Pending work

Private run `thanvirdiouf/trotsky-9b-premise-check/1` was submitted on 23 November.
Its ten turns compare standalone and supplied evidence on five Mexico questions.
Download that version’s `dev_result/`, check `plan.txt` against the protocol in
`evaluation/ghost_9b_premise_check_v1/`, then replay the hashed input directory
with `scripts/evaluate_ghost_source_pair.py` and the expanded adapter tokenizer.
Grade confident errors, requests for evidence and unnecessary deferral against
the frozen rubric. Keep the separate two release works out of development.

The v18 conversation trial retrieved all five intended packets. All factual
bodies were supported, but three replies incorrectly announced a correction.
Next compare matched correct and erroneous prior claims against selected
evidence and use neutral wording on topic switches. Existing 27B trials use the
same private Kaggle notebook, two free T4s, at most ten displayed replies,
thirty evaluation calls and one short probe per run. Promotion, paid compute
and publication require separate scope.

See [research recovery](docs/RESEARCH_ARCHIVE.md) for the complete experiment
history, frozen designs, previous tools and original tests.

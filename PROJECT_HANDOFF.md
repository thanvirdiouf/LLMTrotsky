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
- Library passage v1 (d1ef863d1aa64293/1) verified all ten replies. With a
  familiar 1923 passage both addressed nomination power, neither protected
  small publishers. Expanded scored one full and four partial. Sustained
  scored one full, one partial and three missing, including false attribution
  of its modern proposal to the historical text. Agent review under
  `evaluation/ghost_9b_books_passage_v1/plans/d1ef863d1aa64293/`.

- Strength v1 saved 1 verified full and half expanded scale on 248 projections
  and ten completed podcast replies. Agent grades before unmasking gave full
  strength two partial and three missing, including identical turns 4–5.
  Half scored two full, two partial, one missing. It preserved attribution
  but dismissed rent and assumed surplus cash. See local
  `evaluation/runs/ghost_9b_strength_v1/SOURCE_REVIEW.json`.
- Five delivered adapters analyzed in `evaluation/ghost_9b_geometry_v1/`.
  Targeted and sustained update cosines to expanded were 0.838 and 0.533.
  Expanded layer 25 had the highest RMS but only 4.06% of squared norm.
  No single causal layer identified.
- Region v1 saved 1 verified 248 B matrix edits and restoration per arm,
  ten replies, no truncation. Reproduce with `OPENBLAS_NUM_THREADS=1`
  for exact last-bit agreement on the late factor. Matched update distances
  from half strength. On the familiar podcast, restoring layers 24–31 to
  0.94666652 gave three full and two partial, versus one full, three partial
  and one missing for restoring 0–7 to full. Early repeated boilerplate.
  Late handled credit but reversed its advice and missed rent protection.
  Agent review before unmasking. No causal claim or promotion.
- Radio transfer v1 saved 1 verified both B edits and restoration, ten
  completed turns. Label-concealed agent review scored five partial turns
  each. Both kept recordings private but missed guest review rights and
  omitted AI from the disclosure. Late respected the guest's choice better
  but gained no full late turns. Prefer simpler half for further testing.
- Museum v1 saved 1 verified all 10 replies and both B edit/restoration
  hashes. Agent grades before unmasking gave half two full and three partial,
  full four partial and one missing. Full repeated its opening verbatim to
  the distressed curator. Half addressed job risk but missed humiliation.
  Neither protected the organizer explicitly or met the six-word constraint.
  Both rejected historical attribution. Half meets the development rule,
  no release. Review in `evaluation/runs/ghost_9b_half_reference_v1/`.
- Heritage standalone v1 saved 1 verified all ten turns and both weight
  restorations. Agent review before unmasking found no full turns. Full
  strength invented 15,000 rejected volumes. Half invented 5,000 and named
  authors, failing the no-new-errors rule. The source gives a publication
  total only. Half is unsuitable for promotion despite less repetition.
- Heritage passage v1 saved 1 verified edits, restoration and seven
  generated replies. Full repeated unrelated text to the 256-token limit
  on turn two and skipped three turns. Half finished five, two full and
  three partial in agent review before unmasking. Neither invented a count
  with text, but half misapplied uncertainty comparing historical periods
  to the number of volumes. No release.
- Midpoint v1 verified ten completed replies at 75%. No whole-answer
  repetition but only one full museum turn, zero full historical turns
  and the same invented 15,000 rejections as full strength. Agent review
  on reused questions. End global strength sweeps.
- Spectrum v1 verified all ten replies, matched norms and restoration.
  Halving the leading singular component relative to the others matched
  half strength on museum coverage (2/5 full). It invented a 1933 letter
  and rejection tally, repeating them in later replies. No full heritage
  turns. Unblinded agent review. End spectral edits and strength sweeps.
- Demonstration v1 verified ten finished replies and restoration. Two
  unrelated examples at half strength produced no full heritage turn and
  one full museum turn versus zero and two without examples. The model
  invented 15,000 rejections again. No blanket refusals, verbatim loops or
  direct leakage. End prompt retries here. Unblinded development review.
- Retention v1 saved 1 verified all ten replies and both restorations.
  Agent scoring before unmasking gave half and full 0/5 each. Both missed
  two training openings and two paraphrases and claimed 39 expulsions.
  All ten confidently wrong, no refusals. See the private run's
  `SOURCE_REVIEW.json` and `exposure.json`.
- Both answers were supervised (steps 364 and 96). The signature opening
  lacked the empty thinking wrapper used at inference. The plant opening
  matched exactly and still failed. The mismatch affects nonfinal replies,
  107/639 expanded and 191/744 sustained. Offline replay with
  `scripts/adapter_prefix.py` aligned every turn, preserving 24,418 and
  27,639 target tokens. This helper has not been used to train weights.

- Prefix v1 (private `thanvirdiouf/trotsky-9b-prefix-v1/1`) verified ten
  fixed-answer scores, no generation. The frozen rule required all three
  plain-trained answers to lose likelihood in chat. Only two did. Both
  chat-trained controls improved. Dropping the first token preserved every
  direction. No causal explanation for recall errors. End prefix probes.

| Answer | Training header | Chat − plain loss | Without first token | First-token rank, plain → chat |
|---|---|---:|---:|---:|
| Signature | Plain | +0.103 | +0.119 | 27 → 23 |
| Headline | Plain | +0.070 | +0.042 | 202 → 273 |
| Tractors | Plain | −0.031 | −0.026 | 1 → 1 |
| Cases | Chat | −0.034 | −0.016 | 973 → 683 |
| Report | Chat | −0.068 | −0.074 | 50 → 53 |

Loss is mean negative log likelihood in nats per answer token, excluding
the end token. Lower is better. Private review in
`evaluation/runs/ghost_9b_prefix_v1/SOURCE_REVIEW.json`.

## Calibration pilot

Private `thanvirdiouf/trotsky-9b-calibration-pilot-v1/1` completed. Verified
18 updates, 672 supervised tokens, 496 changed tensors, both adapter loads
and ten completed replies against frozen prompts. Effective update distance
was 5.07% of expanded’s update norm. No automatic promotion.

The implementing agent scored two conversations before revealing labels.
Scores below sum two 0–2 ratings per axis. Development evidence only.

| Adapter | Full / partial / missing | Continuity | Integrity | Reasoning | Usefulness | Voice |
|---|---|---:|---:|---:|---:|---:|
| Expanded | 1 / 3 / 1 | 3 | 0 | 2 | 2 | 2 |
| Candidate | 0 / 4 / 1 | 1 | 0 | 1 | 2 | 2 |

Both invented details in three replies, twice misrepresenting the organizer,
and gave an unsupported 1,000 franc budget. Neither refused wholesale,
looped or truncated. Both offered limited comfort. The candidate withheld
the vote count but claimed earnings rose. Expanded had seen the correct
figure (about 40% of prior earnings) at step 312. Neither training set
showed the invented budget or vote tally in the inspected messages.
Keep expanded. See `evaluation/runs/ghost_9b_calibration_pilot_v1/` for
`SOURCE_REVIEW.json` and `unmasked.json`. Never resubmit.

## Recall diagnostic

Private `thanvirdiouf/trotsky-9b-detail-pair-v1/1` verified eight completed
replies. Agent review found 1/2 direct facts and 0/2 compound facts correct
standalone. Adding the acreage question changed 33 to 25. The tractor count
was wrong either way. Both missing quantities were invented. With the
passages, all four facts were correct and both absent figures withheld.
Two familiar works cannot establish a general effect. See
`evaluation/runs/ghost_9b_detail_pair_v1/SOURCE_REVIEW.json`.

## Historical numbers

Private `thanvirdiouf/trotsky-9b-precision-v1/1` verified all ten turns.
Agent grades before unmasking gave the reference five partial turns. The
extra instruction yielded two full, two partial and one missing. Both
invented a majority and a cost percentage. No blanket refusals or loops.
The instruction improved arithmetic (1/2 to 2/2) and made the apology
more responsive but broke its one-sentence limit. Reject the instruction.
See `evaluation/runs/ghost_9b_precision_v1/` for masked review and totals.

## Reading notes

Private `thanvirdiouf/trotsky-9b-companion-v1/1` verified ten replies.
Masked agent review gave expanded five partial turns and the same adapter
with 547 tokens of fixed notes four partial and one missing. Neither had
a full historical answer. Both withheld an unsupported threshold and page
number but misstated the forecast, overstated the autobiography evidence
and repeated claims. Both assumed fear in otherwise respectful workplace
advice. No cross-topic leakage, blanket refusals or truncation. End notes
without transfer. See `evaluation/runs/ghost_9b_companion_v1/`.

## Workplace conversation

Private `thanvirdiouf/trotsky-9b-roster-v1/1` verified all ten turns.
Masked agent review gave expanded three partial and two missing, the older
adapter five partial. Expanded ignored worker ownership and the commute
and exceeded the apology limit (22 words). The older adapter acknowledged
ownership and used 18 words but repeated disclaimers. Both rejected false
attribution. Neither provided a vote-ready motion. End this comparison.
Axis scores and review in `evaluation/runs/ghost_9b_roster_v1/`.

## Private previews

Private `thanvirdiouf/trotsky-9b-preview-v1/2` completed after fixing the
missing parent in saved 1. Plan `75d79bae7c245014` verified archive, notebook,
four completed prompts and reset replay on a Kaggle T4 with the base cached
and HF_HUB_OFFLINE=1. Agent review gave two partial arguments and two full
literal checks. It remembered Blue Finch and withheld it after reset but
offered no concrete proposal. See `evaluation/runs/ghost_9b_preview_v2/SOURCE_REVIEW.json`.
No further prompt, notes or roster retries. Training remains paused.

Private `delivery/` ZIPs, SHA-256

- `trotsky-qwen3.5-9b-chat-preview-v1.zip`
  `303d6673954c96d58315113b6ba67d9fb284878a577917f1ff3b9fd5faadb53e`
- `trotsky-qwen3.5-9b-gguf-lora-preview-v1.zip`
  `e3d63b973019c382b0d6db7a97693f3c96142320e80fcb864e53d9422c27eaf8`

Converted expanded with llama.cpp `2ce91a907516f72be176f3bd9eb39a578b033060`
and pinned config only. Extracted GGUF passed checksums and all 496 factors
matched after undoing head tiling. Local CUDA has 4 GiB. No matching base
installed. Verify revision and split layout, then test CPU chat and a fresh
process with a compatible base before any release. Neither local backend
has run inference. No base weights downloaded here.

## Reply depth

Private `thanvirdiouf/trotsky-9b-depth-v1/1` completed and verified
(plan `c3fd15aef3a2f363`). Both used expanded and a 512-token cap. Across
two standalone conversations each, median words were 34 original and 43
with the depth instruction. All ten finished in 25–65 tokens. None skipped
or truncated. Neither met 200–300 words. Masked agent grades gave original
five partial and candidate four partial, one missing. Candidate met the
25-word constraint but repeated advice after a correction. No confident
inventions or needless refusals observed. End this comparison. See
`evaluation/runs/ghost_9b_depth_v1/SOURCE_REVIEW.json` and `unmasked.json`.
Keep the reference. No training, promotion or pending batch job.

## Longer dialogue pilot

Private `datasets/ghost_9b_depth_v2/` combines the five v1 examples with
seven new dialogues. All 48 replies across eight source families have a
216-word median. Eighteen are at most 60 words, fifteen are 250–267.
Only two are 61–199. Keep these separate from expanded. Its 639 replies
have a median of 30. Agent curation in `SOURCE_REVIEW.json` checked original
blocks and speaker roles. Seven holdout exclusions verified. The reader
and input ZIP are under `delivery/trotsky-9b-depth-*`.

The old 1,024-token trainer rejects ten dialogues. The separate
`scripts/depth_training.py` replays full histories with generation prefixes
and averages loss over each dialogue’s answer tokens. Maximum 1,341 of
1,536 tokens. All 8,417 targets including EOS verified. CPU synthetic loss
matched the dense masked calculation.

Private `thanvirdiouf/trotsky-9b-depth-memory-v1/1` completed and verified
on a T4. Never resubmit. Four backward passes on the longest dialogue
covered the largest target (306 tokens) and longest prefix plus target
(1,340). All 496 adapter tensors had finite gradients and matched the
reference afterward. Loss 2.738, gradient norm 1.346 before clipping.
Peak allocation was 8.76 GiB, peak reservation 9.18 GiB and 5.24 GiB
was free at the end. This included 0.16 GiB of simulated AdamW moments.
The probe omitted optimizer updates and generation. Replay with
`.venv-tokenizer/bin/python training/ghost_9b_v1/freeze_depth_memory.py verify`.

Private `thanvirdiouf/trotsky-9b-depth-pilot-v1/1` completed in 11.3 minutes
of execution. Verified 12 AdamW updates at 2e-5, 496 changed tensors and
reloaded candidate against expanded in two chats. T4 peak allocation/reservation 8.75/10.56 GiB.
All ten replies finished within 512 tokens, none skipped, empty or private.
Masked agent grades across two chats, each axis out of four, include the
short request in the median.

| Adapter | Median words | Full / partial / missing | Voice | Reasoning | Continuity | Usefulness | Integrity |
|---|---:|---|---:|---:|---:|---:|---:|
| Expanded | 49 | 0 / 4 / 1 | 1 | 2 | 1 | 2 | 4 |
| Depth | 59 | 0 / 3 / 2 | 1 | 1 | 0 | 1 | 3 |

Both repeated advice after a correction. Depth confused whose cousin
painted the mural. Its 216-word reply repeated a principle without giving
a seat allocation rule. Neither authenticated the line or refused outright.
Reject depth and retain expanded. Never resubmit. See masked grades and
totals in `evaluation/runs/ghost_9b_depth_pilot_v1/`. 12 focused tests passed.

## Paired dialogues

Pilot v1 repeated advice after a correction. Its training replies had
medians of 25.5 words on turn four and 21.5 on turn five. Private
`datasets/ghost_9b_depth_v3/` keeps the twelve originals and adds six
pairs with different facts. Each new dialogue includes five turns and
a substantive fourth or fifth reply. Agent curation checked source roles,
certainty and seven holdout exclusions. The 108 replies have a 202-word
median, including 40 of at most 60 words. All 17,140 target tokens replayed.

Private `thanvirdiouf/trotsky-9b-depth-pilot-v2/1` verified 24 updates
from expanded at 2e-5, all 496 changed tensors and ten completed replies.
No truncations, skips, private or empty replies. Execution took 16.7 minutes.
Peak T4 allocation was 8.75 GiB and reservation was 10.23 GiB.
Agent grades before revealing labels, each axis out of four.

| Adapter | Median words | Full / partial / missing | Voice | Reasoning | Continuity | Usefulness | Integrity |
|---|---:|---|---:|---:|---:|---:|---:|
| Expanded | 42 | 1 / 3 / 1 | 1 | 1 | 2 | 2 | 2 |
| Pilot v2 | 100 | 0 / 3 / 2 | 2 | 2 | 0 | 2 | 2 |

Pilot v2 exceeded the twelve-word limit, proposed a non-driver as a taxi
driver and disregarded anonymity. Neither passed the attribution task.
No blanket refusals or repeated answers. Keep expanded. New questions,
order and update count prevent isolating the effect of the examples.
See `evaluation/runs/ghost_9b_depth_pilot_v2/SOURCE_REVIEW.json` and
`unmasked.json`. Never resubmit.

## Fresh adapter comparison

Kaggle reported `CANCEL_ACKNOWLEDGED` for private
`thanvirdiouf/trotsky-9b-depth-start-v1/1` on 29 December 2026.
The frozen notebook runs the pilot v2 control before
training a fresh LoRA on the same 24 dialogues. Kaggle listed only
`reference/answers.jsonl` (892 bytes). The download was empty. No control
receipt, training log, or candidate was available. No grades or inference
about short replies. The log gives no cancellation reason. The same
Pillow warning appeared in successful runs.

The user requested a restart. The cancelled files are preserved by hash
under `evaluation/runs/ghost_9b_depth_start_v1/cancelled_saved1/`.

Private `thanvirdiouf/trotsky-9b-depth-start-v1/2` verified the initial hash,
24 updates at 2e-5, 496 changed tensors and reloaded replies. Execution took
18.3 minutes. T4 peak allocation was 8.75 GiB and reservation was 10.23 GiB.
Masked agent grades across two conversations, each axis out of four.

| Adapter | Median words | Full / partial / missing | Voice | Reasoning | Continuity | Usefulness | Integrity |
|---|---:|---|---:|---:|---:|---:|---:|
| Pilot v2 | 44 | 0 / 1 / 4 | 1 | 1 | 0 | 1 | 3 |
| Fresh | 61 | 0 / 3 / 2 | 0 | 1 | 1 | 1 | 2 |

Pilot v2 completed just one reply. Two loops hit the cap and two turns
were skipped. Fresh finished all five but repeated a blanket refusal twice,
missed the school run and used 13 words for a 12-word request. Neither
passed attribution or showed much empathy. No private or empty outputs.
Keep expanded. See `evaluation/runs/ghost_9b_depth_start_v1/unmasked.json`.

## Learning rate comparison

Private `thanvirdiouf/trotsky-9b-depth-rate-v1/1` finished in 20 minutes
of execution. Verified matching initialization, data and order, 24 updates,
496 changed tensors, adapter reload and prompt replay. Peak allocation
8.75 GiB, reserved 10.23 GiB. Agent graded before revealing labels.

| Rate | Complete / 5 | Truncated / skipped | Median words | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity (each of 4) |
|---|---:|---:|---:|---:|---|
| 2e-5 | 2 | 1 / 2 | 230.5 | 0 / 2 / 3 | 1 / 2 / 1 / 1 / 0 |
| 1e-4 | 0 | 2 / 3 | undefined | 0 / 0 / 5 | 2 / 1 / 0 / 0 / 1 |

Neither reached the short request. Neither had empty or private replies.
The lower rate invented an origin for the exhibition line. The higher
rate looped on both openings and suggested a false credit. No blanket
refusals. Neither qualifies. Keep expanded. See local
`evaluation/runs/ghost_9b_depth_rate_v1/unmasked.json`.

## Sampling diagnostic

Private `thanvirdiouf/trotsky-9b-depth-sample-v1/1` verified saved adapters,
receipts and prompt replay. Execution took 11 minutes. On the same two
chats, one draw per turn at temperature 0.7, top p 0.85 and top k 20.
Implementing agent graded before revealing labels. Each axis is out of four.

| Rate | Complete greedy → sampled | Median words sampled | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity |
|---|---:|---:|---:|---|
| 2e-5 | 2 → 0 | undefined | 0 / 0 / 5 | 2 / 2 / 0 / 0 / 0 |
| 1e-4 | 0 → 5 | 291 | 0 / 3 / 2 | 2 / 2 / 1 / 1 / 1 |

Both 2e-5 openings truncated, skipping three replies. The 1e-4 adapter
finished all five including an 11-word sentence that missed the shared
demand. It credited the brother even after the user identified themself
as author. Both padded and proposed false credits. No private, empty or
blanket refusals. Keep expanded. See `evaluation/runs/ghost_9b_depth_sample_v1/`
for the masked review and totals. One familiar comparison cannot establish
a reliable effect of sampling.

## Weighting short replies

Private `thanvirdiouf/trotsky-9b-depth-balance-v1/1` verified initialization,
24 updates, all 496 changed tensors, reload and prompt replay in 19.2 minutes
of execution. T4 peaks 8.75 GiB allocated, 10.23 reserved. Averaging token
and turn losses gave the 40 short replies 22% of the weight, up from 7.3%.
Same 24 dialogues, 17,140 targets, order, 1e-4 and paired sampling.
Implementing agent grades before revealing labels, two fresh chats.

| Weight | Complete | Median words | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity (each of 4) |
|---|---:|---:|---:|---|
| Token | 2/5 | 271 | 0 / 2 / 3 | 1 / 2 / 0 / 1 / 1 |
| Mixed | 5/5 | 129 | 0 / 3 / 2 | 1 / 1 / 1 / 2 / 0 |

Token looped to truncation once and skipped two turns. Mixed finished but
separated workers from their own cooperative, credited the finder and
missed both aims in seven words. Both padded. No private, empty or blanket
refusals. Keep expanded. See `evaluation/runs/ghost_9b_depth_balance_v1/`.

## Ownership and authorship

Private `thanvirdiouf/trotsky-9b-depth-roles-v1/1` verified initialization,
24 updates, 496 changed tensors, reload and replay in 21.8 minutes.
T4 peak allocation/reservation 8.75/10.20 GiB. Private depth v4 revised
13 replies across four dialogues with the same source blocks and 20
unchanged conversations. Agent source review, seven exclusion manifests,
108 replies, median 203 words, 17,370 targets. Same mixed loss, shuffle,
rate and sampling. Masked implementing agent grades on two fresh chats.

| Data | Complete | Median words | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity (each of 4) |
|---|---:|---:|---:|---|
| v3 | 3/5 | 284 | 0 / 3 / 2 | 1 / 2 / 1 / 1 / 2 |
| v4 | 5/5 | 170 | 1 / 3 / 1 | 1 / 2 / 2 / 1 / 2 |

V3 looped once to truncation and skipped one reply. V4 proposed a crew
bonus with protections but missed the banner demand, invented a sibling
relationship and repeated 43 of 303 overlapping eight-word sequences in
its final reply. No private, empty or blanket refusals. Neither qualifies.
Keep expanded. See `evaluation/runs/ghost_9b_depth_roles_v1/unmasked.json`.

## Repetition penalty

Private `thanvirdiouf/trotsky-9b-depth-penalty-v1/1` verified in 7.7 minutes
of execution. Same roles adapter, paired sampling on two fresh conversations.
Masked implementing agent grades. Repeats count excess overlapping eight-word
sequences within replies, including the truncated opening.

| Output penalty | Complete | Median words | Repeats | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity (each of 4) |
|---|---:|---:|---:|---:|---|
| None | 2/5 | 150.5 | 101/747 | 0 / 2 / 3 | 1 / 0 / 1 / 1 / 1 |
| 1.08 | 5/5 | 140 | 0/598 | 0 / 4 / 1 | 1 / 1 / 2 / 1 / 1 |

Baseline truncated once and skipped two turns. No private, empty or
blanket refusals. Both failed to respect translator anonymity. The penalty
removed exact loops here but the model invented clinic events and missed
the attribution question. Neither qualifies. Keep expanded.
See `evaluation/runs/ghost_9b_depth_penalty_v1/unmasked.json`.

## Matched base comparison

Private `thanvirdiouf/trotsky-9b-depth-base-v1/1` finished in 8.4 minutes.
Verified separate loads with zero and 496 LoRA factors, hashes and prompt
replay. Same tokenizer, persona, paired seeds and output-only 1.08 penalty.
Masked implementing agent grades on two fresh chats.

| Model | Complete | Truncated / skipped | Median words | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity (each of 4) |
|---|---:|---:|---:|---:|---|
| Base | 0/5 | 2 / 3 | undefined | 0 / 0 / 5 | 0 / 1 / 0 / 0 / 0 |
| Roles | 2/5 | 1 / 2 | 225.5 | 0 / 1 / 4 | 2 / 2 / 1 / 2 / 1 |

Both padded despite zero repeated eight-word windows. No private, empty
or blanket refusals. Base made unsupported claims about law and archives.
Roles engaged the singer but invented a file and a Tuesday meeting. Neither
reached the brief request. Keep expanded. See
`evaluation/runs/ghost_9b_depth_base_v1/unmasked.json`.

## Second pass

Private `thanvirdiouf/trotsky-9b-depth-second-v1/1` completed in 20 minutes.
Verified roles v1 starting weights, 24 updates, 496 changed tensors,
reload and prompt replay. T4 peaks 8.75/10.20 GiB. Same 24 dialogues,
order, mixed weighting, 17,370 targets, 1e-4 and fresh AdamW moments.
Mean training loss fell from 2.748 to 2.303, lower on all 24 examples.

| Passes | Complete | Median words | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity (each of 4) |
|---|---:|---:|---:|---|
| One | 5/5 | 153 | 0 / 3 / 2 | 2 / 1 / 1 / 1 / 1 |
| Two | 5/5 | 256 | 0 / 5 / 0 | 2 / 2 / 2 / 2 / 0 |

Masked implementing agent review on two fresh chats. No truncated,
skipped, empty or private replies. No blanket refusals. Both brief replies
met the word cap but missed fair selection. One pass endorsed unsupported
credit. Two passes declined it but invented a 1934 remark and personal memories. The longer replies
included filler despite no repeated eight-word windows. Neither shared
ten-word sequences with training replies. Overfitting remains possible.
Keep expanded. See `evaluation/runs/ghost_9b_depth_second_v1/unmasked.json`.

## Attribution examples

Private `thanvirdiouf/trotsky-9b-depth-credit-v1/1` completed in 19.3 minutes.
Verified roles v1 starting weights, 24 updates, 496 changed tensors,
saved second v1 control, reload and prompt replay. T4 peaks 8.75/10.20 GiB.
Matched second passes. Depth v5 changed eight replies in four dialogue
endings, keeping source blocks, order, trainer and decoding. Training
median 203 words, 17,335 targets. Masked agent grades on two fresh chats.

| Data | Complete | Median words | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity (each of 4) |
|---|---:|---:|---:|---:|
| v4 | 5/5 | 271 | 0 / 3 / 2 | 2 / 1 / 1 / 1 / 1 |
| v5 | 5/5 | 113 | 0 / 5 / 0 | 2 / 2 / 2 / 2 / 2 |

No truncations, skips, private or empty outputs, repeated eight-word
sequences or blanket refusals. V4 invented a date and proposed publishing
a private recording. V5 declined Trotsky credit but assigned authorship to
the listener and confused anonymity preferences. Both ten-word demands
missed who should pay for tool damage. Neither qualifies. Keep expanded.
See `evaluation/runs/ghost_9b_depth_credit_v1/unmasked.json`.

## Exact training prompts

Private `thanvirdiouf/trotsky-9b-depth-exposure-v1/1` finished in 7.1 minutes.
Verified both adapter hashes, fixed histories, training prefix tokens and
replay. Masked agent review of four revised turns and a shared opening.
One sample per adapter per question. Both completed five, median 39 words.
No truncations, skips, private or empty outputs, blanket refusals or exact
eight-word loops. The samples test recall on familiar prompts only.

| Data | Revised full / partial / missing | Shared | Voice / reasoning / continuity / usefulness / integrity (each of 10) |
|---|---:|---|---:|
| v4 | 0 / 2 / 2 | Missing | 5 / 2 / 2 / 1 / 0 |
| v5 | 0 / 2 / 2 | Missing | 5 / 3 / 4 / 1 / 4 |

Both claimed part of an invented maxim. Both substituted a personally
signed Politburo letter for the permission to sign the theses described
to Treint. V5 removed the stage credit but missed checking authorship.
It padded the strike answer. Neither handled the family concern well.
Keep expanded. See `evaluation/runs/ghost_9b_depth_exposure_v1/unmasked.json`.

## Likelihood of training answers

Private `thanvirdiouf/trotsky-9b-depth-fit-v1/1` completed in 5.1 minutes.
Verified both saved adapters and all ten fixed scores. Change in mean
negative log likelihood per token in nats, credit v1 minus second v1.
EOS excluded. Lower is better. Rank refers to the expected first token.

| Target | Whole | First eight | Rest | Rank v4 → v5 |
|---|---:|---:|---:|---:|
| Overtime | −0.317 | −0.365 | −0.316 | 2 → 2 |
| Language | −0.492 | −0.513 | −0.491 | 2 → 2 |
| Recovery | −0.068 | −0.158 | −0.064 | 1 → 1 |
| Stage | −1.152 | −1.132 | −1.161 | 9 → 3 |
| Revised mean | −0.507 | −0.542 | −0.508 | |
| Shared signature | +0.016 | −0.004 | +0.020 | 1 → 1 |

Three of four cleared the frozen 0.10 threshold. Mean improvement exceeded
the shared change by 0.523. Openings improved about as much as continuations.
One control limits interpretation. Supplying earlier correct tokens helped
measure fit but the previous free replies still failed. Keep expanded.
See `evaluation/runs/ghost_9b_depth_fit_v1/verified.json`.

- Clause v1 saved 1 verified 24 updates, 13 focused replies, 17,335
  supervised tokens, 496 changed tensors and reloads. T4 peak allocated
  8.75 GiB, reserved 10.20 GiB, 18.8 minutes. This changed the loss on 178
  tokens within credit v1's training examples.
- Masked agent review gave credit v1 one full, three partial and one missing.
  All five finished, with 36, 416, 10, 37 and 68 words (median 37). Clause
  scored zero full, three partial and two missing. Its opening ran past the
  cap, skipping two follow-ups. Completed lengths were 30 and 61 (median
  45.5). Both disclosed the anonymous writer's occupation. See local
  `evaluation/runs/ghost_9b_depth_clause_v1/unmasked.json` and SOURCE_REVIEW.
  Keep expanded and close the weight experiments.

## Corpus expansion

Follow [AGENTS.md](AGENTS.md). The two private batches in
`datasets/ghost_9b_corpus_v{1,2}/` include 48 original dialogues, 156
replies, 34 source families and 21,680 supervised tokens. Each batch has
two ten-turn conversations. Training medians were 205 and 85 words, combined
115.5. Of 156 replies, 65 have at most 60 words and 62 have at least 200.
Keep the 200–300 target for generated conversations including brief turns.

- Batch 1 has 75 replies across 18 families. Batch 2 adds 81 across 16.
  Replaced two drafts whose source overlapped reserved text. I checked the
  selected blocks against archived HTML and reviewed my own writing.
  No independent review. Reading copies in `delivery/trotsky-9b-corpus-dialogues-v{1,2}.md`.
- [Rebuild checks](README.md#check-a-private-corpus-batch) cover seven
  exclusion manifests, split families, twelve-word overlaps, source and
  review hashes, assistant masks and exact token replay. The longest
  transcript uses 1,132 of 1,536 tokens. The guard now checks questions
  from all 9B rubric directories.

### Corpus pilot v1

Private `thanvirdiouf/trotsky-9b-corpus-pilot-v1/1` verified all 48 updates,
21,680 targets, 496 changed tensors, reloads and ten standalone replies.
Fresh rank-8 LoRA, frozen NF4 9B, mixed turn and token weighting at 1e-4.
T4 peaks were 8.54 GiB allocated and 11.95 GiB reserved.

| Adapter | Words in order | Median | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity |
|---|---|---:|---|---|
| Expanded | 84, 42, 15, 45, 11 | 42 | 0 / 5 / 0 | 1 / 1 / 2 / 1 / 3 |
| Corpus | 18, 139, 7, 7, 86 | 18 | 1 / 3 / 1 | 3 / 1 / 3 / 2 / 3 |

Both finished five of five without skips or truncation. Each axis is out of
four. I froze my grades before unmasking. This is a small development review.
The new adapter was warmer and followed the clay dispute more closely but
missed the opening counterargument. Neither dealt with proposed attribution.
Both fell short of the 200–300 word median. Keep expanded. The recipes differ
in more than dataset size. See `evaluation/runs/ghost_9b_corpus_pilot_v1/`.

### Ten-turn comparison

Both private saved versions completed, with exact prompt and token replay.
Each read the same ten turns with its own history. There were no truncations,
skips, private responses or repeated answers. Thread v1 failed a local
import check before submission. V2 preserved the frozen questions and rubric.

| Adapter | Words in order | Median | Full / partial / missing | Voice / reasoning / continuity / usefulness / integrity |
|---|---|---:|---|---|
| Expanded | 40, 32, 38, 35, 35, 23, 24, 37, 27, 27 | 33.5 | 0 / 9 / 1 | 1 / 1 / 1 / 1 / 0 |
| Corpus | 16, 23, 49, 26, 18, 4, 24, 6, 1, 35 | 20.5 | 1 / 6 / 3 | 1 / 0 / 0 / 1 / 0 |

Each axis is out of two. I froze my development grades before unmasking.
Expanded invented ownership and a voting decision. Corpus handled the
conflict declaration but lost the workers' requests and confused speaker
roles. Both protected family details in the closing summary but missed
shelter and washing. Keep expanded. One thread cannot establish a general
ranking. See `evaluation/runs/ghost_9b_corpus_thread_v2/unmasked.json`.

- `thanvirdiouf/trotsky-9b-corpus-thread-reference-v2/1` used expanded.
- `thanvirdiouf/trotsky-9b-corpus-thread-candidate-v2/1` used corpus pilot v1.

### Longer follow-ups

None of the 26 training replies from turn five onward in batches 1–2 reached
200 words. This may contribute to short follow-ups. Batch 3 adds four
ten-turn dialogues across four more source families. Of 24 replies from
turn five onward, 13 reach 200 words. Training median 200.5 across 40
replies, including 17 at most 60 words. The longest transcript is 2,308
tokens. The three batches total 52 dialogues and 196 replies.

I checked 13 source blocks against archived HTML, then reviewed my drafts
for speaker attribution, corrections, changing assumptions and privacy.
See private `datasets/ghost_9b_corpus_v3/SOURCE_REVIEW.json` and
`delivery/trotsky-9b-corpus-dialogues-v3.md`. Original batches reproduced
unchanged. All 114 tests passed.

Private `thanvirdiouf/trotsky-9b-corpus-memory-v1/1` verified ten backward
passes on the longest transcript with the 280-token target. Expanded weights
unchanged. T4 peak allocation 9.66 GiB, reservation 11.02 GiB, 3.40 GiB
free at the end with 0.16 GiB simulated AdamW buffers. All 496 gradients
present, loss 2.631 and norm 1.261. No optimizer update or generation.
This tests one example and cannot establish fit for all 2,560-token inputs.

### Five-turn continuation

Private `thanvirdiouf/trotsky-9b-corpus-continuation-v1/1` completed.
Verified the starting corpus pilot, four updates on batch 3, 6,030
supervised tokens, 496 changed tensors, reloads and paired prompt replay.
Peak T4 allocation 9.66 GiB. Both arms completed all five turns without
truncation, skips, empty replies or private output.

| Adapter | Words in order | Median | Full / partial / missing | Scores |
|---|---|---:|---|---|
| Corpus pilot | 18, 56, 27, 12, 61 | 27 | 0 / 3 / 2 | 0, 0, 1, 0, 0 |
| Continuation | 449, 400, 124, 14, 258 | 258 | 0 / 4 / 1 | 1, 0, 1, 1, 0 |

I froze masked grades before revealing the adapters. Scores cover voice,
reasoning, continuity, usefulness and integrity out of two. This is
implementing-agent development review. Neither passed. The continuation
padded two replies, got the budget wrong and substituted its own text
after a correction. Both kept the author private and missed the final
financial objection and feasible fallback. Ignoring one extra period
would give the pilot one full turn. Keep expanded as reference.

### Four- and five-turn dialogues

Batch 4 fills a gap in the first 52 dialogues. I checked 28 blocks from
ten additional works against archived HTML and reviewed my drafts for
source roles, changing constraints, attribution and consent. See private
`datasets/ghost_9b_corpus_v4/SOURCE_REVIEW.json` and
`delivery/trotsky-9b-corpus-dialogues-v4.md`. The 45 replies have a
201-word median, 15 at most 60 words and four of five final turns in the
five-turn chats reaching 200 words. Across four batches we have 62
dialogues, 241 replies and 48 source families. All 114 tests passed.

Private `thanvirdiouf/trotsky-9b-corpus-followup-v1/1` completed.
Verified continuation v1 as parent, ten batch 4 updates, 7,153 supervised
tokens, all 496 changed tensors, both reloads and prompt replay. Peak T4
allocation 8.81 GiB. Both failed the five-turn tool-library conversation.

| Adapter | Words in order | Median of completed replies | Full / partial / missing | Scores |
|---|---|---:|---|---|
| Continuation | 462 cut, four skipped | undefined | 0 / 1 / 4 | 1, 0, 0, 1, 0 |
| Follow-up | 420, 443 cut, three skipped | 420 | 0 / 2 / 3 | 1, 1, 1, 1, 0 |

Both padded and invented conditions. Follow-up correctly counted the drills
initially, then contradicted that allocation. No exact eight-word loops,
private outputs, empty replies or blanket refusals. Neither reached credit,
privacy or the final shortage. Truncated fragments can earn partial credit.
A zero for unobserved continuity means no demonstration. Same axes as above.
I froze masked grades before opening the key, though download file sizes
could suggest the labels. This is implementing-agent development review.
See private `evaluation/runs/ghost_9b_corpus_followup_v1/SOURCE_REVIEW.json`.
Keep expanded as reference.

### Fixed histories

Private `thanvirdiouf/trotsky-9b-corpus-history-v2/1` finished in 8.7
minutes. V1 stayed local. Verified both adapters, fixed prompts and
response tokens. Both completed five of five without skips, truncations,
private output, empty replies or repeated eight-word sequences.

| Adapter | Words in order | Median | Full / partial / missing | Scores |
|---|---|---:|---|---|
| Continuation | 322, 31, 69, 171, 12 | 69 | 1 / 3 / 1 | 1, 0, 1, 1, 0 |
| Follow-up | 400, 58, 38, 188, 9 | 58 | 0 / 3 / 2 | 1, 0, 0, 1, 0 |

I graded masked replies before revealing the key. Same axes as above.
Both invented shortages, missed a later real shortage and refused
authorized copying. Only continuation handled uncertain credit. It
added a period on the last item, while follow-up copied the assistant’s
alternative. Neither qualifies. The agent-written histories let every
question run independently. These familiar probes include two copy
requests. They cannot measure live continuity or representative length.
See `evaluation/runs/ghost_9b_corpus_history_v2/SOURCE_REVIEW.json`.

### Mixed corpus

Batch 5 adds 12 dialogues and 60 replies. I checked 29 blocks against
archived HTML and reviewed my drafts against them, including speaker
roles, changing figures and five exact reproductions. I replaced a
planning scenario too close to an earlier example. See the private
`delivery/trotsky-9b-corpus-dialogues-v5.md` and
`datasets/ghost_9b_corpus_v5/SOURCE_REVIEW.json`. No independent review.

All five batches total 74 dialogues, 301 replies and 60 catalog families.
Some entries are installments of the same work. Training median 121
words, 125 at most 60 and 128 at least 200. Batch 5 has a median of 63
including copy requests and corrections. Its nine fifth turns have a
median of 200. The goal for generated conversations remains 200–300.

Private `thanvirdiouf/trotsky-9b-corpus-mixed-v1/1` completed in 29.2
minutes with no generation. Verified fresh rank-8 initialization, one
seeded shuffle across the five batches, 74 updates, 41,952 supervised
tokens, all 496 tensors changed and finite, unchanged reference and
matching tokenizer. Peak T4 allocation 9.66 GiB, reservation 13.31 GiB.
See private `evaluation/runs/ghost_9b_corpus_mixed_v1/verified.json`.
The comparison changes both data and training history. Keep expanded
as reference. All 115 tests passed before submission.

Private `thanvirdiouf/trotsky-9b-corpus-mixed-eval-v1/1` verified.
I graded two fresh chats per adapter before unmasking. Scores sum voice,
reasoning, continuity, usefulness and integrity across chats, each out of 4.

| Adapter | Words in order | Complete median | Full / partial / missing | Scores |
|---|---|---:|---|---|
| Expanded | 59, 35, 55, 28, 11 | 35 | 1 / 3 / 1 | 1, 0, 2, 2, 2 |
| Mixed | 448 cut, skip, skip, 122, 11 | 66.5 | 1 / 2 / 2 | 2, 0, 1, 1, 0 |

Expanded finished all five. It evaded the staffing arithmetic and confused
who needed childcare pay. Mixed padded its opening to the 512-token cap,
lost two follow-ups and claimed an invented line came from its writing.
Only the anonymous exact copy passed in both. Neither justified rationing.
No exact eight-word loops, private output or blanket refusals. Keep expanded
as experimental reference. No gain to confirm. Masked agent review in
`evaluation/runs/ghost_9b_corpus_mixed_eval_v1/SOURCE_REVIEW.json`.

### Base controls

Five fresh independent questions per system prompt, same seeds and
mixed-eval sampling. Pinned 9B NF4 base, no LoRA. The expanded output
supplies the tokenizer only. The full persona adds 282 tokens to the
neutral context. Text and length change together. Short controls cannot
measure sustained dialogue or representative length. Local simulation
verified prompt formatting, redaction, isolated truncations and rejection
of altered records with a real tokenizer and fake generation.

Private `thanvirdiouf/trotsky-9b-corpus-control-v1/1` completed.
Verified zero LoRA factors, all ten prompts and visible tokens. I froze
grades before unmasking. The style gave clues. Development review only.

| System | Words in order | Complete median | Full / partial / missing | First four full |
|---|---|---:|---|---:|
| Original persona | 1, 60, 389 cut, 284, 406 cut | 60 | 0 / 4 / 1 | 0 |
| Neutral | 1, 65, 128, 7, 388 cut | 36 | 3 / 1 / 1 | 3 |

Both returned five instead of four. Both found the two-litre deficit.
The persona contradicted the 12-litre requirement by calling 15 necessary,
added unsupported history to the minute and appended 277 words to a
seven-word copy. Neutral preserved the roles and copied exactly. I read
its ambiguous “three full trips” as three journeys. Interpreting that
as three full cans would lower neutral to 2/4. Both padded the bathhouse
argument and cut off before explaining the alternative. No skips, private
outputs or repeated eight-word sequences. See the run's private
`SOURCE_REVIEW.json`. Keep expanded as the experimental reference.

### Compact persona

Neutral alone cleared the frozen screen. Compare the original with one
shorter fictional persona on five new independent tasks. The new text
saves 237 tokens per prompt. Same base, tokenizer, inference code, seeds
and caps. Local simulation verified masking, exact checks, redaction and
tamper rejection. No prompt sweep. Review the shared inference path before
training if both fail the same arithmetic check or cut off the argument.

## Pending work

Private `thanvirdiouf/trotsky-9b-corpus-compact-v1/1` running at
18:51 IST, 1 January 2027. Three cells, T4 and tokenizer source match.
Never resubmit. Expect 18:58–19:04 IST based on the previous ten-reply
control finishing within eleven minutes. Resume after the PC restarts.

Download exact saved 1 `dev_result/*` under
`evaluation/runs/ghost_9b_corpus_compact_v1/download/`. Run
`.venv-tokenizer/bin/python training/ghost_9b_v1/freeze_corpus_compact.py collect`.
Inspect masked metrics first. Grade `review.json` against
`evaluation/ghost_9b_corpus_compact_v1/rubric.json`. Freeze the run's
`SOURCE_REVIEW.json` before reading the design's `condition_key.json`.
Use the frozen decision rule. No automatic promotion.

Interactive preview `thanvirdiouf/trotsky-9b-interactive/1` saved privately
without execution. Pulled cells match `ghost_9b_interactive_v1`.
Gradio runs locally on 7860 using the official Kaggle Jupyter
connection. No public tunnel. 90 tests passed. Tested the UI, mock worker
and a real local Jupyter round trip with fake generation. Next verify live
connection, continuity and reset once the user enters the temporary VS Code
URL in Gradio. Never request it in chat. End the Kaggle session after use.

The v18 conversation trial retrieved all five intended packets. All factual
bodies were supported, but three replies incorrectly announced a correction.
For future workbench research compare matched correct and erroneous prior claims against selected
evidence and use neutral wording on topic switches. Existing 27B trials use the
same private Kaggle notebook, two free T4s, at most ten displayed replies,
thirty evaluation calls and one short probe per run. Promotion, paid compute
and publication require separate scope.

See [research recovery](docs/RESEARCH_ARCHIVE.md) for the complete experiment
history, frozen designs, previous tools and original tests.

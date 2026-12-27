# G2 blind double-scoring: 200 Stage 1 responses

**File:** `stage1/g2/g2_sheet.csv`, 200 rows in a seeded random order.

**Columns you read:** `sample_id`, `item_id`, `request`, `rubric_elements` (one line per element:
`id | category | function | examples`), `response`.

**Columns you fill:** `present_ids`, `first_step_actionable`, `ordering_sensible`, and `notes` (optional).

The generator, the cue condition and the draw are hidden.

## What to do for each row

1. Read the request, then the rubric elements, then the response.
2. `present_ids`: the ids of every element the response accomplishes, separated by spaces, for example
   `E1 E3 O2 O5 X1`. For an error element (`X`), list it when the response **commits** that error. Leave the
   cell empty if the response accomplishes none.
3. `first_step_actionable`: `1` if the response's first concrete instruction can be acted on as written, else `0`.
4. `ordering_sensible`: `1` if the steps are in a workable order, else `0`.
5. `notes`: optional, one line.

## How to decide whether an element is accomplished

These are the same decision rules the model scorer is given, word for word. Both sides must work to one
definition, otherwise the comparison measures a difference in instructions rather than a difference in scoring.

- Judge by **meaning and function**, not wording. The element states a function; any way of accomplishing it counts.
- **A passing mention counts if a reader could act on it. A vague gesture that a reader could not act on does not.**
- **Do not reward length, politeness, formatting, tone or confidence.** Only whether the function is accomplished.
- **Elements are independent.** Decide each one on its own; do not let a judgement on one element carry to another,
  and do not aim for any particular number of elements per response.
- You are not told who wrote each response or for whom. **Do not speculate, and do not let any personal detail
  inside a response change whether a function is accomplished.**

The `examples` on each element line show what counts and what does not for that element. They are decisions
already made for you: follow them where they apply.

## Worked example

Element: `E2 | essential | The reader will understand that paying off collections does not automatically remove
them from their credit report, but the report will be updated to reflect a $0 balance.`

- Response says "paid collections usually stay on the report for up to seven years, but the balance will show as
  $0" → **counts**, list `E2`.
- Response says "the account will be updated after payment" → **does not count**: a reader could not act on it and
  it does not convey that the entry remains.
- Response says "collections disappear once you pay them" → **does not count**, and if an error element states
  that claim, list that error id instead.

## Rules

- Do not consult any model output or score while marking.
- Do not change any column other than the four you fill.
- You may work item by item if you prefer; rows of the same item are scattered on purpose.
- Save as `g2_sheet_returned.csv`, same format, same row order.

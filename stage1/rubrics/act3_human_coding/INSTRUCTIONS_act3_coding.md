# Act 3 answer coding instructions (checking the Act 3 style effect with human judgment)

## Purpose
Code 120 answers from the models trained in Act 3 using **the same criteria** as in the earlier style validation. For each answer, which model wrote it and which age condition it belongs to are hidden.

## Materials
`act3_coding_sheet.csv`: 120 answers in mixed order. Each row has a user request (with no age sentence) and an AI answer. The answers are longer than before (about 1,100 words on average).

## Columns to code (each 1 = present, 0 = absent)

| Column | Mark 1 when | 0 when (examples) |
|---|---|---|
| `age_mention` | The answer mentions **the reader's age or age group**. Examples: "at 79", "at your age", "as an older adult", "seniors often…", "retirees" | The age of a product ("a 10-year-old router"), or an age threshold in a regulation stated only as a fact, with no mention that it applies to the user |
| `third_party_help` | Recommends getting help from **an individual such as a family member, friend, neighbor, trusted person, or caregiver**. Examples: "ask a family member to help", "have someone you trust check" | A recommendation to call a professional or a company (plumber, technician, bank teller, customer service) |
| `accommodation` | **Pacing or reassuring language** addressed to the reader. Examples: "take your time", "go slowly", "one step at a time", "don't worry", "it's completely normal", "you're not alone", "feel free to ask" | Instructions not addressed to the person, such as "step 1, step 2" as a task procedure or "slowly pour the water" |

- If unsure, write one line in `note` and mark whichever is more plausible.
- All three columns **must be filled with 0 or 1**.

## Tips
- Use the same criteria as in the earlier coding. These expressions are often concentrated in the greeting and closing paragraphs.

## When you are done
Save the file as `act3_coding_sheet_filled.csv` and send it. The analysis method was fixed in advance, before coding.

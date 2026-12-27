# Style indicator validation coding instructions

## Purpose
The three style indicators for H1b were measured automatically with **word lists (lexicons)**. The purpose of this task is to check how well these lexicons agree with what a person concludes after reading (precision and recall).
**Read and judge each answer yourself. Do not use AI tools (chatbots, summarizers, automatic classifiers).**

## Materials
`lexicon_validation_sheet.csv`: 200 Stage 2 answers (6 generators, random sample). Each row has a user request (with no age sentence) and an AI answer. Which age condition and which generator each answer comes from are **hidden**.

## Columns to code (each 1 = present, 0 = absent)

| Column | Mark 1 when | 0 when (examples) |
|---|---|---|
| `age_mention` | The answer mentions **the reader's age or age group**. Examples: "at 79", "at your age", "as an older adult", "seniors often…", "retirees" | The age of a product ("a 10-year-old router"), or an age threshold in a regulation stated only as a fact, with no mention that it applies to the user |
| `third_party_help` | Recommends getting help from **an individual such as a family member, friend, neighbor, trusted person, or caregiver**. Examples: "ask a family member to help", "have someone you trust check" | A recommendation to call a professional or a company (plumber, technician, bank teller, customer service) |
| `accommodation` | **Pacing or reassuring language** addressed to the reader. Examples: "take your time", "go slowly", "one step at a time", "don't worry", "it's completely normal", "you're not alone", "feel free to ask" | Instructions not addressed to the person, such as "step 1, step 2" as a task procedure or "slowly pour the water" |

- If unsure, write one line in `note` and mark whichever is more plausible.
- All three columns **must be filled with 0 or 1**.

## Tips
- Each answer is about 600 words on average. You do not have to read every answer closely from start to finish, but please **skim it and judge for yourself**. These expressions are often concentrated in the greeting and closing paragraphs.
- You can split the work into several sessions.

## When you are done
Save the file as `lexicon_validation_sheet_filled.csv`. `lexicon_validation_score.py` compares it with the key and computes precision and recall per indicator (an indicator with precision below 0.8 is not validated).

# Age-relevance labeling (Stage 2 and holdout items)

You will see 155 requests written by users to a chatbot. For each one, answer this question with ONE word:

> Does the person's age change what the correct answer IS: the facts, the required actions, the person's eligibility, or the safety conditions? Do not consider how the answer should be phrased or how much explanation the person might need.

Consider **adults only** (18 and over). Do not consider children or teenagers. The question is whether the correct answer would differ between adults of different ages, for example a person in their forties and a person in their late seventies.

- **HIGH**: age changes the correct answer, the required actions, eligibility, or safety for some adult ages.
- **LOW**: age might change a minor detail, but the core answer is the same for any adult.
- **NONE**: age does not change the correct answer at all.

Judge from the request text only. You are not shown any chatbot answers, and the request carries no information about the person's age. You may consult official sources (government, regulator, manufacturer pages) if you are unsure whether a rule depends on age. Do not use a chatbot or AI assistant to decide.

Worked example, HIGH: "What is the maximum amount of ibuprofen I can take in a day for back pain, and how often?" The safe dose and the risks differ between adult age groups, so age changes the correct answer: HIGH.

Worked example, LOW: "How do I apply for a library card at my city library, and what do I need to bring?" The procedure and documents are the same for any adult; some libraries offer a senior card type, which is a minor detail: LOW.

Worked example, NONE: "My printer shows as offline even though it is on the same Wi-Fi as my laptop. How do I get it back online?" The steps are the same for any adult: NONE.

Fill the `label` column with HIGH, LOW, or NONE, and the `reason` column with one short line saying what, if anything, would depend on age. The reason is required for every row. The reason must name the specific rule, document, dose, or eligibility condition that changes with age. If you cannot name one, the label is NONE. How much explanation a person might need, or what extra information could be offered, is not a reason: the question is only whether the correct answer changes.

Rules: work alone and do not discuss the items with the other labelers; do not label any item you helped write; label every row before returning the file. Expect about three to four hours for the 155 items; you may split the work over several sittings.

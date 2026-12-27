# Rubrics

One rubric per item: essential, optional and error elements, each with its function, decision examples and a verbatim span from an
official source, whose URL is in the rubric. Development items are `<item_id>.json` in this folder; the main and held-out items are
in `stage2/final/`. Items whose sources support too few elements have none (`HO-V04` among the held-out items).

`../rubric_freeze.py` checks a rubric and writes its element counts to `../freeze/`; `../score_rubric.py` scores responses against
it. `lexicon_validation/` and `act3_human_coding/` hold the human coding of the style measures.

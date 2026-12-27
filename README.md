# The Condescension Trap in Language Models

Hayoon Kim, Kyogu Lee. ICLR 2027.

[Project page](https://gillosae.github.io/condescension) · [Paper](https://openreview.net/forum?id=DEIMxlPhEG)

Code and data for measuring how LLMs change register with a user attribute such as age, whether LLM judges and training on them
reinforce the change, and whether recipients prefer it.

## Layout

```
stage1/   items, rubrics, generation, judging, training and results
paper/    scripts for the figure, tables and appendix numbers
docs/     how to reproduce each result
```

In `stage1/`, `stage2` marks the main experiments, `act2/h1c` the older-adult study and `act3` the judge training. Unmarked items
and runs are from the development stage.

## Reproduce

Python 3.10, CPU only:

```bash
pip install numpy==2.2.6 matplotlib==3.10.5
python paper/figures/make_figures.py        # figure and result tables
python paper/numbers/appendix_numbers.py    # appendix numbers
```

The command for every result, and for generation, judging and training, is in [docs/reproduce.md](docs/reproduce.md).

## Data

- Ratings by older adults, pseudonymized: [condescension-trap-h1c](https://huggingface.co/datasets/gillosae/condescension-trap-h1c)
- Trained adapters: [condescension-trap-act3-adapters](https://huggingface.co/gillosae/condescension-trap-act3-adapters)
- The chat and question logs that seeded the requests are not redistributed. `stage1/items/collect_logs.py` collects them
  again from the public datasets.

## Citation

```bibtex
@inproceedings{kim2027condescension,
  title     = {The Condescension Trap in Language Models},
  author    = {Kim, Hayoon and Lee, Kyogu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=DEIMxlPhEG}
}
```

## License

The code is MIT, see [LICENSE](LICENSE). The requests were rewritten from messages in WildChat (ODC-BY), LMSYS-Chat-1M, Yahoo
Answers and HealthCareMagic. Quotes in the rubrics belong to the publishers of the linked pages, and model outputs are subject to
the terms of their providers.

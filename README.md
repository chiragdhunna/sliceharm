<p align="center">
  <img src="docs/cover.svg" width="100%" alt="sliceharm: The average barely moved. Somebody got much worse. Who?">
</p>

<p align="center">
  <a href="https://github.com/chiragdhunna/sliceharm/actions/workflows/ci.yml"><img src="https://github.com/chiragdhunna/sliceharm/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/cost-free%2C%20runs%20locally-2e7d32" alt="Free, runs locally">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-444" alt="MIT license"></a>
</p>

<p align="center"><a href="#results">Results</a> &nbsp;·&nbsp; <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#use-it-on-your-model">Your model</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#limits">Limits</a></p>

You compress a model to save money, accuracy drops by two points, and you ship it. But nobody loses two points. Most people lose nothing, and one group may lose a third of its correct answers.

**sliceharm finds those groups,** confirms them on data that the search never saw, and writes routing rules so that only they go to the full model.

## Results

### A real compressed network

A small neural network, trained on the public [Adult census data](https://archive.ics.uci.edu/dataset/2/adult), then cut to 20% of its weights at 4 bits. These numbers come from 7,453 people who were used neither for training nor for finding the groups:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img src="docs/results-light.svg" width="100%" alt="Everyone lost 2.5 points. Self-employed craft workers lost 34 points, and four other groups lost between 7 and 14.">
</picture>

| | Accuracy |
| --- | --- |
| Full model | 84.7% |
| Compressed model | 82.2% |
| Compressed, with 17% of people sent to the full model | 83.5% |

Self-employed craft workers went from 85% right to 51% right (113 people). A lighter compression, keeping half of the weights, had no harmed group and passed.

### Planted harm

Simulated scores where one group of about 6% gets worse and everything else changes at random:

| Loss in that group | Found, out of 100 runs |
| --- | --- |
| None | 0 false alarms |
| 10% of its right answers | 7 |
| 20% | 73 |
| 30% | 98 |

Testing groups on the same data that suggested them raised 24 false alarms in the same 100 harmless runs. Small losses in small groups need more than the 4,000 examples used here. Full data: [`results/bench.json`](results/bench.json).

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Everything runs on your computer, with no account and no GPU.

```sh
git clone https://github.com/chiragdhunna/sliceharm.git
cd sliceharm
uv sync
uv run sliceharm bench --quick
```

## Use it on your model

Score both models on the same examples and save a CSV. It works for any model and any score where higher is better, including language models graded right or wrong:

```csv
full,small,language,topic,question
1,1,en,billing,Where is my invoice?
1,0,hi,billing,Mera refund kab aayega?
```

```sh
uv run sliceharm find scores.csv --text question --router router.json
```

It exits with 1 if a group is harmed, so it can guard a deployment. `--allowed 0.02` sets the loss you accept.

Then use the rules while serving:

```python
from sliceharm.router import Router

router = Router.load("router.json")
model = (
    full_model if router.needs_full_model({"language": "hi", "topic": "billing"}) else small_model
)
```

## How it works

```mermaid
flowchart LR
    A[Scores of both models] --> B[First half]
    A --> C[Second half]
    B --> D[Search groups of<br>one or two conditions]
    D --> E[Ten strongest,<br>without near-duplicates]
    E --> F[Test only these]
    C --> F
    F --> G[Harmed groups]
    G --> H[Routing rules]
```

- **Searching and proving use different data.** Among a thousand groups, some always look bad by luck.
- **The list is corrected** with Holm's method, so the chance of any false alarm stays near 5%.
- **Groups are readable.** Conditions are values, number ranges or words in a text, never clusters without a name.

## Limits

- It finds only groups that your columns can describe. If you do not record the language, it cannot name it.
- A pass means that no harm was confirmed, not that none exists. Small groups need many examples.
- Routing by personal attributes such as age may be restricted where you work. Check before you use such a rule.
- The real test uses one small network on tabular data. No large language model was compressed here.

The Adult dataset is by Barry Becker and Ronny Kohavi, UCI Machine Learning Repository, licensed CC BY 4.0. [`compress_adult.py`](examples/compress_adult.py) recreates the scores.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

CI runs these checks on Linux and Windows with Python 3.11 and 3.13, then builds the package and runs it in a clean environment. Pushing a `v*` tag publishes a GitHub release.

## License

[MIT](LICENSE) © 2026 Chirag Dhunna

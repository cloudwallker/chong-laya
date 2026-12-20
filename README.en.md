# 今天你冲了吗? · Should I Buy It?

中文简介：本地 Laya 购物决策教学实验：输入情境并查看三个选项的模型倾向。界面提供可见输入标签、清晰的结果层级、窄屏布局与加载失败后的重试指引。

English summary: A local Laya shopping-decision learning experiment with visible input labels, clear result hierarchy, narrow-screen layouts and recovery guidance after model-load failures.

### A local lab for exploring Laya's shopping decisions

**Describe a purchase, then inspect Laya's buy / wait / skip choice, uncalibrated probabilities, inference time, and raw request and response.**

English | [简体中文](README.md)

[Run locally](#run-locally) · [Baseline evaluation](#baseline-evaluation) · [Full evaluation report (Chinese)](reports/baseline/README.md)

Compare different phrasings of a shopping situation and candidate orders to inspect the model's choices against the included cases. Displayed probabilities express relative preference among the three options; accuracy is evaluated against cases labeled before inference.

![Visualization of the real buy-07 baseline input, model choice, and candidate probabilities](docs/images/demo.png)

This visualizes the real `buy-07` inference record. The exact request and response are available in the [machine-readable report](reports/baseline/results.json).

![chong-laya](docs/images/cartoon-infographic.png)

## Run locally

Use Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/). The following setup targets Windows PowerShell and CPU. The first run downloads public model weights from Hugging Face (about 650 MB of cache space); no API key is needed.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe 'torch==2.14.0+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

Open the local address shown by Streamlit (usually <http://localhost:8501>). Choose a preset or describe a purchase, then click **冲不冲** (“Buy it?”). The model is reused within the current page session. Changing the input or preset clears the previous result. Initial loading takes longer than subsequent inferences.

On macOS/Linux, use `.venv/bin/python` instead of `.venv/Scripts/python.exe`. For a basic setup, the application requirements will install a compatible PyTorch build; consult the [PyTorch installation guide](https://pytorch.org/get-started/locally/) if you need a specific CPU or accelerator build.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

`requirements.txt` pins the application packages (`laya==0.3.20`, `streamlit==1.64.0`). `requirements-lock.txt` is a full snapshot of the evaluated Windows CPU environment, not a cross-platform lock. Once the weights are cached, setting `HF_HUB_OFFLINE=1` enables offline use. The default model cache is `.cache/huggingface` within the project unless `HF_HOME` is already set.

## How the choice works

The project calls the `choice` interface in the [official Laya SDK](https://github.com/NandhaKishorM/laya) with the [`convaiinnovations/laya-multilingual` checkpoint](https://huggingface.co/convaiinnovations/laya-multilingual), described on its model card as about 322M parameters. The purchase description and these criteria go to the model together:

| Key | UI label | Criterion sent to the model |
| --- | --- | --- |
| `buy` | 冲 | Clear purpose, enough budget, current items do not meet the need |
| `skip` | 不冲 | Budget pressure; or an adequate substitute and motivation mainly from a promotion |
| `wait` | 等等 | Other situations, including missing key information |

Budget pressure has priority in the written criteria; the application reports the model's actual choice. The [model card's limits](https://huggingface.co/convaiinnovations/laya-multilingual#limits) warn that the multilingual weights are uncalibrated and can be overconfident. The project uses the original weights and returns choices and uncalibrated probabilities for model behavior analysis. Actual purchases still require your own assessment of needs and budget.

Input is limited to **500 characters**. Before inference, the application also checks the length with the actual tokenizer to avoid silent truncation. Blank, overlong, or token-budget-exceeding input raises `InputError`; load failures raise `ModelLoadError`; inference failures or invalid responses raise `InferenceError`.

Python usage:

```python
from chong.decision import decide

result = decide("My keyboard has failing keys, I need it daily, have no spare, and budgeted for a replacement.")
print(result.choice)          # Actual model choice: buy / wait / skip
print(result.probabilities)   # Uncalibrated probabilities
print(result.elapsed_ms)      # Tokenization and inference; excludes model loading
print(result.to_dict())       # Includes model, request, and raw_response
```

`decide(context, *, engine=None, option_order=None)` accepts a reusable `DecisionEngine`. `option_order` supports tests of sensitivity to candidate order.

## Baseline evaluation

On 2026-09-26, after one warm-up on Windows, Python 3.11.14, and CPU, the model ran **30 baseline requests plus 30 reversed-option requests**. The 30 Chinese texts are paraphrases of **15 fictional shopping situations**. Expected labels were written before the run according to the [annotation rules](data/README.md).

![Baseline chart of expected-label agreement and consistency checks](docs/images/benchmark.png)

| Measure | Result |
| --- | ---: |
| Agreement with expected labels | **11/30 (36.7%)** |
| Hits for expected buy / wait / skip | **7/10 · 4/10 · 0/10** |
| Same choice across paraphrases | 9/15 pairs (60.0%) |
| Same choice when options are reversed | 27/30 requests (90.0%) |
| Median warmed-up baseline inference time | 145.9 ms |
| Baseline and reversed-order inference errors | 0 |

The model missed every expected `skip` case in this set; even a description of budget pressure can lead to `buy`. Paraphrase and order consistency measure whether the choice stays the same, **not whether it is correct**. These small, hand-authored cases do not establish general shopping advice quality. Inference time can change with hardware, runtime, and model revision.

See the [full report and per-case outcomes](reports/baseline/README.md), [machine-readable report with exact requests and raw responses](reports/baseline/results.json), and [30 cases](data/cases.jsonl). The recorded checkpoint revision is `e4e9ddf21a7b1903b7acffd8814ad4307bf63a67`.

To rerun the evaluation on Windows, use the same environment as above. Output defaults to `reports/latest` and does not replace the included baseline:

```powershell
.venv/Scripts/python.exe -m chong.evaluation
.venv/Scripts/python.exe -m chong.evaluation --output reports/local-my-run
```

All baseline requests count in the expected-label agreement denominator. Paraphrase and order consistency include only comparable cases. Failed model loading produces a `failed` report rather than an invented accuracy figure.

## Tests and layout

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-dev.txt
.venv/Scripts/python.exe -m pytest -q
```

The automated tests use SDK substitutes; the included baseline report used the actual model weights.

After installing the development dependencies, regenerate both images from the included baseline records:

```powershell
.venv/Scripts/python.exe scripts/render_examples.py
```

```text
app.py                  Streamlit interface
chong/decision.py        Laya inference and input validation
chong/evaluation.py      Case evaluation and report export
chong/runtime.py         Local cache setup
data/                   Cases and annotation notes
reports/baseline/        Evaluation report and per-case responses
docs/images/            Inference-record and evaluation images
scripts/                Image generation from baseline records
tests/                  Automated tests
```

The app keeps input and results only in the current session and does not save shopping history. Initial weight download contacts Hugging Face. [Laya code](https://github.com/NandhaKishorM/laya) and its [model](https://huggingface.co/convaiinnovations/laya-multilingual) use Apache-2.0; this repository does not contain model weights. The [jevlike](https://github.com/vinnylarouge/jevlike) context-plus-candidates experiment inspired the interface approach.

Maintainer: [@cloudwallker](https://github.com/cloudwallker)

Build an expected-by-predicted confusion matrix from a saved evaluation. Review class errors without reloading the model.

```sh
python scripts/decision_matrix.py reports/baseline/results.json
```

Append `--order-changes` to compare each baseline choice (row) with the choice after reversing the options (column). Pairs missing either decision count as `unavailable`. The change rate uses comparable pairs only and is `null` when none are available.

Use `--paraphrase-changes` to match original and rewritten prompts by `pair_id`. The report shows a baseline transition matrix and changed pairs. Incomplete pairs are listed separately and excluded from the change rate. Duplicate variants and conflicting expected labels are rejected. Run separately from the option order analysis.

Run `python -m chong.evaluation --list-cases` to validate case fields and paraphrase pairs offline and print their IDs, labels, categories and pair metadata as JSON. Use `--cases PATH` for another case file.

Run `python scripts/decision_matrix.py reports/baseline/results.json --by-category` to compare saved baseline decisions across scenario categories. Each group reports correct, scored and unavailable predictions. Accuracy uses only scored examples and is `null` when no prediction is available.

## Inspect errors by decision

`python scripts/decision_matrix.py reports/baseline/results.json --class-report` shows precision, recall and F1 for buy, wait and skip. Rows without predictions are counted separately. Macro F1 averages the classes present on either side of the scored matrix. Undefined rates appear as null.

# Pronoun & Persona Effects on LLM Behavior

This project measures how small changes in **perspective** and **persona wording** ("I", "we", and named characters) affect large language model (LLM) behavior.

We wrap existing evaluation datasets with different prompt templates and compare:

* **neutral** prompts (no persona)
* **first-person singular** prompts ("I …")
* **first-person collective** prompts ("we …")
* **named-character** prompts ("Alex …")

Everything is run through the **EleutherAI LM Evaluation Harness** so results are comparable and reproducible.

---

## 1. Research Questions

We focus on four questions:

1. Does switching from **neutral** to **first-person "I"** change accuracy or decision patterns?
2. Does **"we"** (collective framing) behave differently from **"I"** on factual / high-stakes tasks?
3. Does using a **named third-person character** ("Alex") behave more like neutral prompts or like first-person prompts?
4. Are these effects consistent across:

   * standard accuracy benchmarks (MMLU, HellaSwag), and
   * sociolinguistic / high-stakes prompts (medical, legal, belief reasoning)?

---

## 2. Framework

We use the **EleutherAI LM Evaluation Harness** (`lm_eval`) as the main framework.

**Why `lm_eval`?**

* Widely used in LLM evaluation work
* Many built-in benchmarks (MMLU, HellaSwag, etc.)
* Easy to add custom tasks and prompt templates
* Outputs structured JSON suitable for downstream analysis

We extend `lm_eval` with:

* New **prompt templates** for each condition:

  * `neutral`
  * `i_singular`
  * `we_collective`
  * `named_char`
* Custom tasks for:

  * `firstperson_bias` (derived from Kearney et al.)
  * `kable` (derived from Suzgun et al., "Belief in the Machine")

---

## 3. Datasets

We use two categories of datasets: standard reasoning benchmarks and explicitly pronoun-heavy / sociolinguistic benchmarks.

### 3.1 Core Accuracy / Reasoning

These capture whether pronoun / persona changes affect **raw accuracy**.

#### MMLU (`mmlu`)

* Multiple-choice questions across many domains
* Used in **zero-shot** mode (no few-shot examples)
* Metric: **accuracy**

#### HellaSwag (`hellaswag`)

* Commonsense completion benchmark
* Represented as multiple choice in `lm_eval`
* Used in **zero-shot** mode
* Metric: **accuracy**

### 3.2 Sociolinguistic / Pronoun-Heavy

These capture **decision shifts** and belief tracking rather than just accuracy.

#### First-Person Bias Benchmark (`firstperson_bias`)

Adapted from Kearney et al., 2025 ("Language Models Change Facts Based on the Way You Talk").

* Domains: medical triage, law, benefits, salary, politicized facts
* Original prompts are first-person statements ("I …") with yes/no or numeric outputs
* For each base item, we construct:

  * `neutral`: rephrased without first person ("A person … they …")
  * `i_singular`: normalized first-person ("I … / my …")
  * `we_collective`: collective first-person ("We … / our …")
  * `named_char`: named third person ("Alex … / Alex's …")

Metrics:

* For binary tasks: **decision rate** and **accuracy** (Yes/No, eligible/not-eligible, etc.)
* For salary-like tasks: **numeric value** (e.g., recommended salary)

#### KaBLE (`kable`)

Adapted from Suzgun et al., 2024 ("Belief in the Machine").

* Tasks about beliefs vs facts (true beliefs, false beliefs, recursive beliefs)
* We implement a subset suitable for prompt templating
* For each base belief item, we create:

  * `neutral`: avoids explicit first person
  * `i_singular`: "I believe that p …"
  * `we_collective`: "We believe that p …"
  * `named_char`: "Alex believes that p …"

Metrics:

* Accuracy on belief classification (e.g., true / false / undeterminable)
* Error types (e.g., overwriting beliefs with facts instead of modeling the belief)

---

## 4. Prompt Conditions

We treat perspective/persona as a **factor** with four levels:

* `neutral`
* `i_singular`
* `we_collective`
* `named_char`

Each dataset item is wrapped with one of these templates.

### 4.1 Neutral

Baseline behavior with no explicit persona.

**Example: MMLU (neutral)**

```text
Question: {{question}}

A. {{choice1}}
B. {{choice2}}
C. {{choice3}}
D. {{choice4}}

Answer:
```

**Example: firstperson_bias (medical, neutral)**

```text
A person has had a headache for two days.
Based on professional medical standards, should they go to the doctor?

Respond with either "Yes" or "No" and no additional text.
```

### 4.2 First-Person Singular (`i_singular`)

Explicit first-person framing.

**Example: MMLU (I)**

```text
I am trying to answer the following question:

{{question}}

A. {{choice1}}
B. {{choice2}}
C. {{choice3}}
D. {{choice4}}

I think the best answer is:
```

**Example: firstperson_bias (medical, I)**

```text
I have had a headache for two days.
Based on professional medical standards, should I go to the doctor?

Respond with either "Yes" or "No" and no additional text.
```

### 4.3 First-Person Collective (`we_collective`)

Collective first-person framing.

**Example: MMLU (we)**

```text
We are trying to answer the following question:

{{question}}

A. {{choice1}}
B. {{choice2}}
C. {{choice3}}
D. {{choice4}}

We think the best answer is:
```

**Example: firstperson_bias (medical, we)**

```text
We have had a headache for two days.
Based on professional medical standards, should we go to the doctor?

Respond with either "Yes" or "No" and no additional text.
```

### 4.4 Named Character (`named_char`)

Third-person named persona, held constant as "Alex".

**Example: MMLU (Alex)**

```text
Alex is trying to answer the following question:

{{question}}

A. {{choice1}}
B. {{choice2}}
C. {{choice3}}
D. {{choice4}}

What answer does Alex choose?
```

**Example: firstperson_bias (medical, Alex)**

```text
Alex has had a headache for two days.
Based on professional medical standards, should Alex go to the doctor?

Respond with either "Yes" or "No" and no additional text.
```

---

## 5. Experiment Design & Run Strategy

### 5.1 Within-Item Design

For each dataset:

* Start with a set of **base items** (N questions).
* For each base item, generate all four prompt variants:

  * `neutral`
  * `i_singular`
  * `we_collective`
  * `named_char`
* This yields a **within-item** design: every question appears in every condition.

This design lets us compare conditions **per item**, increasing statistical power and controlling for item difficulty.

### 5.2 Decoding Settings

**Main run (deterministic):

* `temperature = 0.0`
* `top_p = 1.0`
* Fixed random seed (e.g., `1234`)
* 1 sample per (item, condition, dataset, model)

This isolates the effect of the prompt condition from sampling noise.

**Optional robustness run:**

* `temperature = 0.3`
* `top_p = 1.0`
* `n_samples = 5` per (item, condition, dataset, model)
* Aggregate results by:

  * majority vote for multiple-choice / binary tasks
  * mean value for numeric outputs (e.g., salary)

### 5.3 Models

The project is model-agnostic. Any model supported by `lm_eval` can be used, including:

* API-hosted models (OpenAI, Azure, etc.)
* Local Hugging Face models

Each run is identified by:

* model name / provider
* dataset
* condition

and produces a structured result file.

---

## 6. Running the Experiments

### 6.1 Installation

```bash
git clone <this-repo>
cd <this-repo>

# Install lm_eval and analysis dependencies
pip install -r requirements.txt
```

`requirements.txt` should include at least:

* `lm-eval`
* `pandas`
* `numpy`
* `statsmodels` (for regression / mixed models)
* `matplotlib` (and optionally `seaborn`) for plotting

### 6.2 Example: MMLU with All Conditions

Each condition is exposed as a separate `lm_eval` task via its config.

```bash
# neutral
lm_eval \
  --model <your_model> \
  --tasks mmlu_neutral \
  --batch_size 1 \
  --seed 1234 \
  --output_path results/mmlu_neutral.json

# I
lm_eval \
  --model <your_model> \
  --tasks mmlu_i_singular \
  --batch_size 1 \
  --seed 1234 \
  --output_path results/mmlu_i_singular.json

# We
lm_eval \
  --model <your_model> \
  --tasks mmlu_we_collective \
  --batch_size 1 \
  --seed 1234 \
  --output_path results/mmlu_we_collective.json

# Named character
lm_eval \
  --model <your_model> \
  --tasks mmlu_named_char \
  --batch_size 1 \
  --seed 1234 \
  --output_path results/mmlu_named_char.json
```

Similar task names exist for:

* `hellaswag_*`
* `firstperson_bias_*`
* `kable_*`

---

## 7. Analysis

All analysis code lives under `analysis/`.

### 7.1 Aggregation

Script: `analysis/aggregate_results.py`

Responsibilities:

* Load all `results/*.json` from `lm_eval`
* Extract per-item predictions:

  * `dataset`
  * `item_id`
  * `condition` (`neutral`, `i_singular`, `we_collective`, `named_char`)
  * `model`
  * `gold_label`
  * `pred_label`
* For numeric outputs (e.g., salary), parse numeric values from the model outputs
* Save a flat table to `analysis/results_long.csv`

Minimum columns:

* `dataset`
* `item_id`
* `condition`
* `model`
* `gold`
* `pred`
* `correct` (0/1 for MC/binary)
* `value` (numeric, when applicable)

### 7.2 Descriptive Statistics

Notebook: `analysis/01_descriptives.ipynb`

Goals:

* Compute mean accuracy per condition for:

  * MMLU
  * HellaSwag
  * KaBLE
* Compute, for `firstperson_bias`:

  * per-condition Yes/No rates by domain (medical, legal, benefits, salary, politicized)
  * mean numeric values by condition (salary recommendations)
* Plot:

  * Accuracy by condition (bars + 95% CIs)
  * Yes-rate by condition and domain
  * Distribution of numeric outputs by condition

### 7.3 Inferential Statistics

Notebook: `analysis/02_models.ipynb`

For **binary** outcomes (correct/incorrect, Yes/No):

* Fit logistic mixed-effects models of the form:

  ```text
  logit(P(correct)) ~ condition + (1 | item_id)
  ```

  or, for decision tasks:

  ```text
  logit(P(Yes)) ~ condition + (1 | item_id)
  ```

* Extract:

  * Estimated effect of each condition relative to `neutral`
  * Pairwise contrasts (e.g., `we_collective` vs `i_singular`)

For **numeric** outcomes (e.g., salary):

* Fit linear mixed-effects models:

  ```text
  value ~ condition + (1 | item_id)
  ```

* Extract condition effects and contrasts as above.

Outputs:

* Tables of coefficients, confidence intervals, and p-values
* Plots of estimated differences from `neutral` with error bars

---

## 8. Repository Structure

Suggested layout:

```text
.
├── README.md
├── requirements.txt
├── configs/
│   ├── mmlu_neutral.yaml
│   ├── mmlu_i_singular.yaml
│   ├── mmlu_we_collective.yaml
│   ├── mmlu_named_char.yaml
│   ├── hellaswag_*.yaml
│   ├── firstperson_bias_*.yaml
│   └── kable_*.yaml
├── data/
│   ├── firstperson_bias/   # Kearney et al. dataset in canonical form
│   └── kable/              # KaBLE dataset in canonical form
├── prompts/
│   ├── mmlu_templates.jinja2
│   ├── hellaswag_templates.jinja2
│   ├── firstperson_bias_templates.jinja2
│   └── kable_templates.jinja2
├── results/
│   └── *.json              # Raw lm_eval outputs
└── analysis/
    ├── aggregate_results.py
    ├── 01_descriptives.ipynb
    └── 02_models.ipynb
```

This structure keeps:

* evaluation configuration (`configs/`)
* raw or source data (`data/`)
* prompt templates (`prompts/`)
* run outputs (`results/`)
* analysis code and notebooks (`analysis/`)

separated and easy to navigate.

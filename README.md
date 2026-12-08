<div align="center">

<h1>
RAA: Response-Aligned Anchor for Demonstration Selection in In-Context
Learning
</h1>
<p>
<strong>AAAI 2027</strong>
</p>
<p>
<a href="https://github.com/Sheng-Ze/RAA">
<img src="https://img.shields.io/badge/Code-GitHub-black?logo=github" alt="GitHub">
</a>
<img src="https://img.shields.io/badge/Python-3.8%2B-blue" alt="Python 3.8+">
<img src="https://img.shields.io/github/license/Sheng-Ze/RAA" alt="License">
</p>
<p>
<em>A training-free, query-specific approach to selecting effective
in-context demonstrations through response-aligned anchors.</em>
</p>

</div>

------------------------------------------------------------------------

## Overview

In-context learning (ICL) performance is highly sensitive to the
demonstrations included in the prompt. Existing selection methods
commonly rely on lexical or semantic similarity, input likelihood, or
effectiveness measured on fixed labeled examples. However, these signals
may not accurately reflect how a candidate demonstration will affect the
current query.

**Response-Aligned Anchor (RAA)** addresses this problem by identifying
a labeled example whose response to a shared probe is most aligned with
the query. This example serves as an observable proxy for evaluating
candidate demonstrations. RAA then combines anchor-side effectiveness
with query-side compatibility to select the final demonstrations.

<p align="center">
<img src="assets/overview.png" alt="Overview of the RAA framework" width="96%">
</p>
<p align="center">
<em>Overview of RAA. A shared probe identifies a response-aligned
anchor; candidate demonstrations are then ranked using anchor-side and
query-side evidence.</em>
</p>

## Method

RAA consists of two stages.

### 1. Response-Aligned Anchor Selection

Given an unlabeled query $q$, a retriever first constructs a
similarity-ranked candidate pool:

$$
\mathcal{C}_q = \{c_1,c_2,\ldots,c_M\}.
$$

The first $r$ candidates form the anchor set $\mathcal{A}_q$, and the
next candidate $c_{r+1}$ is used as a shared probe $p_q$. For an input
$x$, the probe-induced response is defined as the change in input-side
log-probability:

$$
R(x;p_q)=\log p_M(x\mid p_q)-\log p_M(x\mid \varnothing).
$$

The response distance between the query and an anchor $a_i=(x_i,y_i)$ is

$$
D(q,a_i)=\left|R(q;p_q)-R(x_i;p_q)\right|.
$$

RAA selects the anchor with the smallest response distance:

$$
v_q^*=\arg\min_{a_i\in\mathcal{A}_q}D(q,a_i).
$$

The selected anchor is therefore a labeled, query-specific proxy whose
response to the same contextual evidence most closely matches the
query’s response.

### 2. Anchor-Guided Candidate Scoring

After selecting $v_q^*=(x_{v_q^*},y_{v_q^*})$, RAA evaluates each
remaining candidate demonstration $d$ using two complementary signals.

**Query-side compatibility** measures how well the candidate supports
the query:

$$
Q(d)=\log p_M(q\mid d).
$$

**Anchor-side effectiveness** evaluates the candidate on both the anchor
input and its labeled output:

$$
V(d)=
\frac{1}{|x_{v_q^*}|}\log p_M(x_{v_q^*}\mid d)
+
\frac{1}{|y_{v_q^*}|}
\log p_M(y_{v_q^*}\mid x_{v_q^*},d).
$$

The final score combines the two signals:

$$
s(d)=(1-\alpha)V(d)+\alpha Q(d),
\qquad \alpha\in[0,1].
$$

RAA selects the top-$K$ candidates according to $s(d)$, excluding the
selected anchor from the final demonstration set.

### Why response alignment?

- **Beyond input similarity:** semantically similar examples may respond
  differently to the same contextual evidence.
- **Beyond fixed validation:** a labeled validation example may not be a
  reliable proxy for a particular query.
- **Query-specific transfer:** response alignment identifies an anchor
  whose model response is closer to that of the current query.
- **Complementary scoring:** anchor-side effectiveness estimates task
  utility, while query-side compatibility preserves direct relevance to
  the query.

## Experimental Results

### Benchmarks and Models

RAA is evaluated on both natural language understanding (NLU) and
natural language generation (NLG) tasks.

| Category | Benchmarks                                                                  |
|----------|-----------------------------------------------------------------------------|
| NLU      | TREC, CR, SST-5, SST-2, AG News, Subj, SNLI                                 |
| NLG      | FLORES German-to-Russian (de-ru), FLORES English-to-Chinese (en-zh), SAMSum |

The evaluated backbones include **GPT2-XL (1.5B)**,
**Llama-3.2-3B-Base**, and **Qwen3-8B-Base**. GPT2-XL is used for
classification only because of its limited context length. The main
retrieval setup uses `all-mpnet-base-v2`; retrieval robustness is
additionally evaluated with DistilRoBERTa-v1, MiniLM-L12-v2, and BGE-M3.

Unless otherwise specified, the paper uses 8-shot ICL, a candidate pool
of $M=30$, three random seeds, and one NVIDIA RTX A6000 GPU. The tuned
settings are $r=2,\alpha=0.4$ for classification and $r=3,\alpha=0.5$
for generation.

### Main NLU Results

RAA achieves the best average accuracy across the seven classification
benchmarks for both reported backbone models.

| Backbone          | Best baseline (D.Va) |       RAA | Improvement |
|-------------------|---------------------:|----------:|------------:|
| Qwen3-8B-Base     |                84.35 | **85.37** |       +1.02 |
| Llama-3.2-3B-Base |                80.58 | **81.39** |       +0.81 |

*Values are average accuracy (%); improvements are calculated from the
values reported in Table 1.*

For NLG, RAA performs best on FLORES de-ru and SAMSum under both
backbones, while remaining competitive on FLORES en-zh.

### Alignment with Oracle Demonstration Utility

On TREC, response alignment achieves the strongest alignment with oracle
demonstration utility among the compared selection metrics:

| Metric                     | Spearman $\rho$ | Kendall $\tau$ | Oracle Utility@8 | Accuracy |
|----------------------------|----------------:|---------------:|-----------------:|---------:|
| Semantic similarity        |           0.063 |          0.044 |            9.682 |     59.4 |
| BM25                       |           0.145 |          0.100 |           10.522 |     63.8 |
| Input likelihood           |           0.079 |          0.055 |            9.728 |     64.4 |
| Labeled validation         |           0.490 |          0.459 |           10.694 |     62.8 |
| **Response-aligned (RAA)** |       **0.516** |      **0.480** |       **10.868** | **65.4** |

<p align="center">
<img src="assets/metric_alignment.png" alt="Comparison of demonstration selection metrics on TREC" width="88%">
</p>
<p align="center">
<em>Response alignment provides stronger oracle-utility ranking
alignment and higher selected utility and accuracy.</em>
</p>

### Anchor Transferability

The paper further examines the relationship between response distance
and utility-transfer error. The average error generally increases with
response-distance rank, from 9.97 for the closest anchor to 15.42 for
the farthest anchor. A one-sided Wilcoxon signed-rank test over 500
queries finds a significant difference between the closest and farthest
anchors ($p<0.001$).

<p align="center">
<img src="assets/transferability.png" alt="Utility-transfer error by anchor response-distance rank" width="78%">
</p>
<p align="center">
<em>Utility-transfer error generally increases as the anchor becomes
less response-aligned with the query.</em>
</p>

### Hyperparameter Sensitivity

RAA remains robust across different anchor budgets $r$. Moderate values
of $\alpha$ provide consistently strong performance, supporting the
complementary roles of anchor-side and query-side signals.

<p align="center">
<img src="assets/hyperparameter_sensitivity.png" alt="Hyperparameter sensitivity on TREC and SAMSum" width="88%">
</p>
<p align="center">
<em>Hyperparameter sensitivity on TREC (left) and SAMSum (right), using
Llama-3.2-3B-Base.</em>
</p>

### Computational Cost

On Llama-3.2-3B-Base across the classification datasets, RAA has linear
selection complexity with respect to candidate pool size and runtime
comparable to D.Va.

| Method  | Selection complexity | Runtime |
|---------|---------------------:|--------:|
| ConE    |               $O(M)$ |     4 h |
| D.Va    |               $O(M)$ |     5 h |
| **RAA** |        $O(M+r)=O(M)$ |     5 h |

*Runtime denotes total demonstration-selection time before final
inference, as reported in the paper.*

## Installation

The implementation is built on OpenICL and requires Python 3.8 or later.

``` bash
git clone https://github.com/Sheng-Ze/RAA.git
cd RAA
pip install -e .
```

## Quick Start

The following example runs 8-shot RAA on TREC using the classification
hyperparameters reported in the paper:

``` bash
python exp/exp.py \
    --ice_num 8 \
    --candidate_num 30 \
    --method raa \
    --model_name "/path/to/your/model" \
    --select_time 2 \
    --alpha 0.4 \
    --tasks trec
```

**Main arguments**

| Argument          | Description                                    | Example |
|-------------------|------------------------------------------------|--------:|
| `--ice_num`       | Number of demonstrations selected ($K$)        |     `8` |
| `--candidate_num` | Retrieved candidate pool size ($M$)            |    `30` |
| `--select_time`   | Anchor budget ($r$)                            |     `2` |
| `--alpha`         | Weight of query-side compatibility             |   `0.4` |
| `--model_name`    | Local path or identifier of the language model |       — |
| `--tasks`         | Evaluation task(s)                             |  `trec` |

The default sentence-transformer retriever is `all-mpnet-base-v2`.
Change the model path and task arguments according to your environment.
Additional scripts and examples are available in the
[`examples/`](examples) and [`exp/`](exp) directories.

## Repository Structure

``` text
RAA/
├── docs/          # Documentation
├── examples/      # Usage examples
├── exp/           # Experiment entry points
├── openicl/       # OpenICL-based implementation
├── scripts/       # Utility and experiment scripts
├── requirements.txt
├── setup.py
└── README.md
```

## Limitations

RAA has two limitations discussed in the paper:

1.  It evaluates candidate demonstrations individually and does not
    explicitly model interactions among selected demonstrations.
2.  It requires access to input-side token log-probabilities, which
    limits direct applicability to black-box language-model APIs that do
    not expose these values.

## Citation

If you find this work useful, please cite:

``` bibtex
@inproceedings{pang2027raa,
  title     = {RAA: Response-Aligned Anchor for Demonstration Selection in In-Context Learning},
  author    = {Pang, Guangyang and Zhang, Xianchao and Gao, Yunlong and
               Liu, Xinyue and Zong, Linlin and Liang, Wenxin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

This project is released under the [Apache-2.0 License](LICENSE).

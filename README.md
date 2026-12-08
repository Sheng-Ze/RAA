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
 <div align="center">

# RAA: Response-Aligned Anchor

**AAAI 2027**

*Response-Aligned Anchor for Demonstration Selection in In-Context Learning*

[![GitHub](https://img.shields.io/badge/Code-GitHub-black?logo=github)](https://github.com/Sheng-Ze/RAA)

</div>

## Overview

We propose **Response-Aligned Anchor (RAA)**, a training-free method for query-specific demonstration selection in in-context learning (ICL).

Existing methods mainly rely on input similarity or fixed labeled validation examples, which may not accurately reflect demonstration effectiveness for a specific query. RAA addresses this issue by identifying a labeled anchor whose response to a shared probe is most aligned with the query. The selected anchor then serves as an observable proxy for evaluating candidate demonstrations.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="RAA Framework">
</p>

## Method

RAA consists of two stages:

1. **Response-Aligned Anchor Selection.** A shared probe is applied to the query and candidate anchors. RAA selects the anchor with the smallest response distance, identifying a labeled example that behaves most similarly to the query under the same contextual evidence.

2. **Anchor-Guided Candidate Scoring.** Candidate demonstrations are evaluated using two complementary signals: anchor-side effectiveness and query-side compatibility.

The final scoring function is:

$$
s(d)=(1-\alpha)V(d)+\alpha Q(d),
$$

where \(V(d)\) measures candidate effectiveness on the selected anchor, and \(Q(d)\) measures its compatibility with the query.

## Experiments

RAA is evaluated on seven NLU datasets and three NLG benchmarks, using GPT2-XL, Llama-3.2-3B-Base, and Qwen3-8B-Base.

**Main Results**

| Backbone | Best Baseline | RAA | Improvement |
|---|---:|---:|---:|
| Qwen3-8B | 84.35 | **85.37** | +1.02 |
| Llama-3.2-3B | 80.58 | **81.39** | +0.81 |

*Average accuracy (%).*

**Oracle Utility Alignment**

<p align="center">
  <img src="assets/metric_alignment.png" width="85%" alt="Oracle Utility Alignment">
</p>

RAA achieves the strongest alignment with oracle demonstration utility, reaching a Spearman correlation of **0.516** and Oracle Utility@8 of **10.868** on TREC.

## Citation

```bibtex
@inproceedings{pang2027raa,
  title={RAA: Response-Aligned Anchor for Demonstration Selection in In-Context Learning},
  author={Pang, Guangyang and Zhang, Xianchao and Gao, Yunlong and Liu, Xinyue and Zong, Linlin and Liang, Wenxin},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

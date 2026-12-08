&#x20;\<div align="center">

# RAA: Response-Aligned Anchor

**AAAI 2027**

*Response-Aligned Anchor for Demonstration Selection in In-Context Learning*



\</div>

## Overview

We propose **Response-Aligned Anchor (RAA)**, a training-free method for query-specific demonstration selection in in-context learning (ICL).

RAA identifies a labeled anchor whose response to a shared probe is most aligned with the query. It then combines anchor-side effectiveness and query-side compatibility to select more effective demonstrations.

\<p align="center">   \<img src="assets/overview\.png" width="95%" alt="RAA Framework"> \</p>

## Method

RAA consists of two stages:

1. **Response-Aligned Anchor Selection:** Select an anchor by minimizing the response distance between the query and candidate anchors.
2. **Anchor-Guided Candidate Scoring:** Combine anchor-side effectiveness and query-side compatibility to rank candidate demonstrations.

The final scoring function is:

[
s(d)=(1-\alpha)V(d)+\alpha Q(d).
]

## Experiments

RAA is evaluated on seven NLU datasets and three NLG benchmarks, using GPT2-XL, Llama-3.2-3B-Base, and Qwen3-8B-Base.

**Main Results**

| Backbone     | Best Baseline |       RAA | Improvement |
| ------------ | ------------: | --------: | ----------: |
| Qwen3-8B     |         84.35 | **85.37** |       +1.02 |
| Llama-3.2-3B |         80.58 | **81.39** |       +0.81 |

*Average accuracy (%).*

\<p align="center">
&#x20; \<img src="assets/metric_alignment.png" width="85%" alt="Oracle Utility Alignment">
\</p>

\<p align="center">
&#x20; \<img src="assets/transferability.png" width="75%" alt="Anchor Transferability">
\</p>

## Citation

```bibtex
@inproceedings{pang2027raa,
  title={RAA: Response-Aligned Anchor for Demonstration Selection in In-Context Learning},
  author={Pang, Guangyang and Zhang, Xianchao and Gao, Yunlong and Liu, Xinyue and Zong, Linlin and Liang, Wenxin},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

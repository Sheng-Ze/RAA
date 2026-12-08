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
---
Overview
In-context learning (ICL) performance is highly sensitive to the
demonstrations included in the prompt. Existing selection methods
commonly rely on lexical or semantic similarity, input likelihood, or
effectiveness measured on fixed labeled examples. However, these signals
may not accurately reflect how a candidate demonstration will affect the
current query.
Response-Aligned Anchor (RAA) addresses this problem by identifying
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
Experimental Results
Benchmarks and Models
RAA is evaluated on both natural language understanding (NLU) and
natural language generation (NLG) tasks.
Category	Benchmarks
NLU	TREC, CR, SST-5, SST-2, AG News, Subj, SNLI
NLG	FLORES German-to-Russian (de-ru), FLORES English-to-Chinese (en-zh), SAMSum
The evaluated backbones include GPT2-XL (1.5B),
Llama-3.2-3B-Base, and Qwen3-8B-Base. 
Repository Structure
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
Citation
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
License
This project is released under the Apache-2.0 License.

# RAA: Response-Aligned Anchor for Demonstration Selection in In-Context Learning

## Overview
This code is for the paper _RAA: Response-Aligned Anchor for Demonstration Selection in In-Context Learning.

RAA selects a labeled anchor aligned with the query in model response behavior and uses it as an observable proxy for query-specific demonstration selection.

## Installation
Note: OpenICL requires Python 3.8+.

**Installation for local development:**
```bash
git clone https://github.com/Sheng-Ze/RAA

cd RAA
pip install -e .
```
## Examples

The following example shows how to perform ICL with RAA on classification tasks. More examples and tutorials can be found at examples.
```bash
python exp/exp.py \
    --ice_num 8 \
    --candidate_num 30 \
    --method raa \
    --model_name "your model path" \
    --select_time 2 \
    --alpha 0.5 \
    --tasks trec
```

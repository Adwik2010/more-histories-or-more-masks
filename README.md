# More Histories or More Masks?

[Winner changes](results/review_switch_summary.csv) · [Joint intervals](results/review_family.csv) · [Held-out recordings](results/heldout.csv)

Verify the saved results with Python 3.12.

```sh
python -m pip install numpy==2.3.5 pandas==3.0.1
python experiments/prepare.py
python experiments/review_audit.py --losses replay/masked-losses.zip
```

To rerun the experiments, review `data/README.md` after preparation for dataset credits and usage terms.

```sh
python -m pip install -r requirements.txt
python experiments/run.py --out replay
```

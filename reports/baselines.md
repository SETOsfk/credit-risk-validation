# Baselines (test set untouched)

| Part | n | Default rate | Model | AUC (95% CI) | Gini | KS | Accuracy | Precision | Recall |
|---|---|---|---|---|---|---|---|---|---|
| dev | 18,000 | 22.1% | Always "no default" | 0.500 | 0.000 | 0.000 | 0.779 | — | 0.000 |
| dev | 18,000 | 22.1% | One rule: PAY_1 (score); late ≥ 1 month (rule) | 0.681 (0.669–0.690) | 0.361 | 0.356 | 0.777 | 0.496 | 0.502 |
| validation | 6,000 | 22.1% | Always "no default" | 0.500 | 0.000 | 0.000 | 0.779 | — | 0.000 |
| validation | 6,000 | 22.1% | One rule: PAY_1 (score); late ≥ 1 month (rule) | 0.695 (0.677–0.712) | 0.390 | 0.386 | 0.785 | 0.514 | 0.528 |

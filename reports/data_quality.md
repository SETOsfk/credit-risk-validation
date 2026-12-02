# Data quality audit

Source: UCI #350, `default of credit card clients.xls`, SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. 30,000 rows; default rate 22.12%. Counts only; nothing was changed.

| Check | Expected | Rows affected |
|---|---|---|
| Missing values (any column) | 0 | 0 |
| EDUCATION code 0, 5 or 6 | codes 1–4 only | 345 |
| MARRIAGE code 0 | codes 1–3 only | 54 |
| PAY_1 code −2 or 0 | −1 (paid duly) or 1–9 (months late) | 17,496 |
| PAY_2 code −2 or 0 | −1 (paid duly) or 1–9 (months late) | 19,512 |
| PAY_3 code −2 or 0 | −1 (paid duly) or 1–9 (months late) | 19,849 |
| PAY_4 code −2 or 0 | −1 (paid duly) or 1–9 (months late) | 20,803 |
| PAY_5 code −2 or 0 | −1 (paid duly) or 1–9 (months late) | 21,493 |
| PAY_6 code −2 or 0 | −1 (paid duly) or 1–9 (months late) | 21,181 |
| PAY_1 code 1 (one month late) | similar counts across months | 3,688 |
| PAY_2 code 1 (one month late) | similar counts across months | 28 |
| PAY_3 code 1 (one month late) | similar counts across months | 4 |
| PAY_4 code 1 (one month late) | similar counts across months | 2 |
| PAY_5 code 1 (one month late) | similar counts across months | 0 |
| PAY_6 code 1 (one month late) | similar counts across months | 0 |
| Negative bill amount (any month) | credit balance is possible | 1,930 |
| Negative payment amount (any month) | 0 | 0 |
| AGE outside 18–100 | 0 | 0 |
| LIMIT_BAL ≤ 0 | 0 | 0 |
| Rows identical to another row except ID | 0 | 70 |
| … of which no bills and no payments in 6 months | — | 60 |

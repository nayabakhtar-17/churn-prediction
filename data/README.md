# Data

| Item | Detail |
|---|---|
| File | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Source | IBM Telco Customer Churn sample, https://github.com/IBM/telco-customer-churn-on-icp4d |
| Licence | Apache-2.0 (listed by the source repository). Attribution to IBM is retained here and in the report. |
| Size | 7,043 customers, 21 columns (about 1 MB) |
| Target | `Churn` (Yes / No). About 26.5 % of customers churn. |
| Privacy | Public, anonymised sample. `customerID` is an opaque code and is **not** used as a model feature. No real personal data is stored in this repository. |
| Known issue | `TotalCharges` is blank for 11 customers with tenure 0; it is converted to a number and imputed inside the training pipeline. |

`sample_customers.csv` holds 30 random customers without the `Churn` column. It is the demo file for the
app's "Upload CSV" tab.

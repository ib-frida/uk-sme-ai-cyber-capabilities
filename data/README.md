# Data sources

The source spreadsheets are not included in this repository. Download them from the original releases and save them in this folder under the file names below; the scripts look for these exact names.

| Save as | Source |
|---|---|
| `wave147dsitaiadoptionrequest.xlsx` | ONS, [Business Insights and Conditions Survey (BICS) Wave 92 to 147, Artificial Intelligence (AI) Adoption ad hoc tables: Department for Science, Innovation and Technology](https://www.ons.gov.uk/economy/economicoutputandproductivity/output/adhocs/3223businessinsightsandconditionssurveybicswave92to147artificialintellengenceaiadoptionadhoctablesdepartmentforscienceinnovationandtechnology) (released 15 January 2026, corrected 19 January 2026) |
| `DSIT_CSBS_2025-2026_tables.xlsx` | DSIT, [Cyber security breaches survey 2025/2026](https://www.gov.uk/government/statistics/cyber-security-breaches-survey-20252026), official statistics data tables (published 30 April 2026) |

DSIT publishes its tables as an `.ods` file, so it must be converted to `.xlsx`. Save it here as `csbs.ods`, then run this from the repository root (it needs `pip install odfpy`):

```bash
python -c "import pandas as pd; w = pd.ExcelWriter('data/DSIT_CSBS_2025-2026_tables.xlsx'); [d.to_excel(w, sheet_name=n, header=False, index=False) for n, d in pd.read_excel('data/csbs.ods', sheet_name=None, header=None).items()]; w.close()"
```

Both are UK official statistics released under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

Contains public sector information licensed under the Open Government Licence v3.0.

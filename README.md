# AI adoption and cyber security in UK SMEs

**A reproducible analysis for anyone working on AI and cyber security in smaller UK firms: only 21.5% of micro firms using or considering AI say they have specific cyber security practices for it.**

[Notebook with results](01_bics_csbs_descriptive.ipynb) · [Data sources](data/README.md) · [My portfolio](https://fridaibarra.me/?utm_source=github&utm_medium=referral&utm_campaign=github-readme)

<img src="docs/ai_governance.png" width="560" alt="Bar chart by firm size. AI-specific cyber practices against general cyber capability: micro 21.5% and 24.8%, small 27.3% and 40.7%, medium 45.6% and 60.0%, large 65.7% and 80.5%.">

*Blue: AI-specific cyber practices, among firms using or considering AI. Orange: general cyber capability, among all firms.*

## The problem

UK SMEs are being asked to adopt AI and strengthen their cyber defences at the same time.
If small firms lack cyber security in general, they need broad help. If they have it but have not extended it to AI, the fix is narrower.

## Question

How do AI adoption and cyber security capability combine in UK SMEs, by sector and by firm size?

## Data

| Source | Used for | Broken down by |
|---|---|---|
| ONS Business Insights and Conditions Survey, Wave 147 | AI adoption | 6 sectors |
| DSIT Cyber Security Breaches Survey 2025/26 | Cyber security and AI practices | 4 firm sizes |

Both are published as totals. There are no records of individual firms.

## Method

```mermaid
flowchart LR
  A[Official<br/>spreadsheets] --> B[Extract rates<br/>by label]
  B --> C[Compare sizes<br/>and sectors]
  C --> D[Test and<br/>verify]
```

"General cyber capability" is the average of three rates: staff training, a board member responsible for cyber security, and a formal policy. It is the baseline for the AI-specific rate.

I compared five interval methods by simulation and chose Wilson. The 30 comparisons between firm sizes use a Holm-Bonferroni correction.

## Main findings

1. **AI-specific practices are rare in the smallest firms.** 21.5% of micro firms using or considering AI say they have them, against 65.7% of large firms.
2. **From small firms upwards, they trail general cyber capability** by 13 to 15 percentage points.
3. **Of the three general measures, training differs most by size.** 14.4% of micro firms ran cyber security training in the last 12 months, against 84.4% of large firms.
4. **AI adoption varies by sector,** from 35.2% in Defence to 51.2% in Life Sciences.

| Firm size (employees) | AI-specific practices | General capability (baseline) | Difference, points (95% interval) | p-value |
|---|---:|---:|---:|---:|
| Micro (1 to 9) | 21.5% | 24.8% | -3.3 (-8.6 to 2.5) | 0.253 |
| Small (10 to 49) | 27.3% | 40.7% | -13.4 (-21.3 to -4.7) | 0.003 |
| Medium (50 to 249) | 45.6% | 60.0% | -14.5 (-24.3 to -4.3) | 0.005 |
| Large (250+) | 65.7% | 80.5% | -14.7 (-26.8 to -2.8) | 0.015 |

The micro difference is not statistically significant. Sector differences are not tested, because the ONS release gives no sample sizes.

`run_analysis.py` recomputes 33 figures quoted in the dissertation from the source spreadsheets. All 33 match.

## Limits

- The results describe groups of firms. They show no causes and no links inside individual firms.
- The two rates in the table cover different groups: firms using or considering AI, and all firms.
- Some firms counted as "using or considering AI" have not adopted it yet.
- The size of the gap depends on how the three general measures are weighted. For small firms it runs from 7.65 to 17.21 points. The direction never changes.
- The four p-values above are not corrected for multiple tests.
- With only four size bands, the correlations and the clustering are exploratory.

## What the code never does

- Fill in a value the source has hidden. It stays missing.
- Read a cell by position. If a published label changes, the code stops with an error.
- Estimate anything for a single firm.

## Run it

Tested on Linux with Python 3.11. On Windows, activate with `.venv\Scripts\activate`.

```bash
git clone https://github.com/ib-frida/uk-sme-ai-cyber-capabilities.git
cd uk-sme-ai-cyber-capabilities
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt odfpy
```

Download the two source files. DSIT publishes an `.ods` file, so the last command converts it to the `.xlsx` the code expects.

```bash
curl -L -o data/wave147dsitaiadoptionrequest.xlsx "https://www.ons.gov.uk/file?uri=/economy/economicoutputandproductivity/output/adhocs/3223businessinsightsandconditionssurveybicswave92to147artificialintellengenceaiadoptionadhoctablesdepartmentforscienceinnovationandtechnology/wave147dsitaiadoptionrequest.xlsx"
curl -L -o data/csbs.ods "https://assets.publishing.service.gov.uk/media/69f317b4ab602a88957eeeff/DSIT_Cyber_Security_Breaches_Survey_2025-2026_tables_.ods"
python -c "import pandas as pd; w = pd.ExcelWriter('data/DSIT_CSBS_2025-2026_tables.xlsx'); [d.to_excel(w, sheet_name=n, header=False, index=False) for n, d in pd.read_excel('data/csbs.ods', sheet_name=None, header=None).items()]; w.close()"
```

Run the analysis:

```bash
cd analysis
python run_analysis.py      # tables and verification report, in out/
python make_figures.py      # six figures, in figures/
python model_selection.py   # method comparisons, in out/
```

## Credits and licence

MSc Data Science and its Applications dissertation, *Organisational Capability Configurations in UK SMEs: Implications for Secure AI Adoption and Cyber Resilience*, University of Essex, August 2026. Carried out as a placement with the Institute for Analytics and Data Science (IADS).

By Frida Ibarra, [frida@fridaibarra.me](mailto:frida@fridaibarra.me). Supervisors: Dr Daniel Ahelegbey, Prof Haris Mouratidis and Dr Marta Fernández de Arroyabe Arranz.

Code: [MIT Licence](LICENSE). Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

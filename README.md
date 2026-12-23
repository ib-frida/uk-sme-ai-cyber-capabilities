# AI adoption and cyber security in UK SMEs

Analysis code for my MSc Data Science and its Applications dissertation, *Organisational Capability Configurations in UK SMEs: Implications for Secure AI Adoption and Cyber Resilience* (University of Essex, School of Mathematics, Statistics and Actuarial Science, August 2026), carried out as a placement with the Institute for Analytics and Data Science (IADS).

## Aim

UK SMEs are being asked to adopt AI and strengthen their cyber defences at the same time. I used two national statistical releases to describe how AI and cyber security capabilities are combined inside UK SMEs, and what that implies for secure AI adoption.

## Key findings

- Among micro firms using or considering AI, 78.5% report no AI-specific cyber practices.
- From the small size band upwards, the share of firms using or considering AI that have AI-specific cyber practices is 13 to 15 percentage points below the average rate of three general cyber governance measures among all firms of the same size. The two rates cover different groups of firms, so this is not a gap within the same firms.
- AI adoption by sector runs from 35.2% (Defence) to 51.2% (Life Sciences).
- Smaller firms hold technical controls at roughly two-thirds to four-fifths of the large-firm rate, but governance, response, assurance and training capabilities at roughly a fifth to a half.

![AI-specific cyber practices and general cyber capability by firm size](docs/ai_governance.png)

The chart comes from `analysis/make_figures.py`. V is AI-specific cyber practices among firms using or considering AI. C is general cyber capability among all firms.

## Methods

Both sources publish population-weighted aggregate rates (four size bands, six sectors), with no record-level data. The code is written so that no firm-level estimate can be produced by accident.

- Interval estimation: Wald, Wilson, Clopper-Pearson, Agresti-Coull and Jeffreys intervals compared by Monte Carlo simulation (20,000 replications per cell); Wilson adopted.
- Comparisons: two-proportion z-tests, Newcombe hybrid-score intervals and Cohen's h for 30 pairwise size-band contrasts, with Holm-Bonferroni family-wise error control.
- Association: Spearman rank correlation with exact permutation p-values (n = 4).
- Exploratory partitioning: k-means on standardised band-level features, k chosen by silhouette.
- Robustness: six composite-weighting schemes, leave-one-feature-out partitions and 50 random seeds.
- Reproducibility: label-based extraction from the source spreadsheets, a fixed seed (42), and an automated verification pass that recomputes every value quoted in the dissertation.

## Limits

- The sources are published totals, not records of individual firms, so the results show no firm-level links or causes.
- The 78.5% covers micro firms using or considering AI. It does not describe all micro firms, and some of those counted have not adopted AI yet.
- The sector survey publishes no sample sizes, so the sector rates are described but not tested.
- With only four size bands, the correlations and the k-means groups are exploratory.

## Repository layout

```
01_bics_csbs_descriptive.ipynb   exploratory notebook
analysis/
  load_data.py                   loading, cleaning and indicator extraction
  stats_core.py                  interval estimators, tests, effect sizes
  model_selection.py             Monte Carlo and multiplicity comparisons
  run_analysis.py                full analysis for the three research questions
  make_figures.py                figures for the results chapter
data/                            download instructions for the source spreadsheets
docs/                            chart shown above
```

## Running it

Requires Python 3.11.

```bash
# first download the two spreadsheets into data/ (see data/README.md)
pip install -r requirements.txt
cd analysis
python run_analysis.py      # tables, results.json and verification report in ../out
python make_figures.py      # figures in ../figures
```

## Data

- ONS Business Insights and Conditions Survey (BICS), AI adoption tables, Wave 147.
- DSIT Cyber Security Breaches Survey 2025/26.

Both are UK official statistics under the Open Government Licence v3.0. The spreadsheets are not redistributed here; [data/README.md](data/README.md) links to the original releases.

## Author

Frida Ibarra · [LinkedIn](https://www.linkedin.com/in/fridaibarra/)

Supervisors: Dr Daniel Ahelegbey, Prof Haris Mouratidis, Dr Marta Fernández de Arroyabe Arranz.

## Licence

Code released under the [MIT Licence](LICENSE). Data remain subject to the Open Government Licence v3.0.

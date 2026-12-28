# Data Leakage in Medical Data: an ECG Study

If the same patient's heart recordings land in both the training and test data, a model can look better than it is. This project tests how much that matters on [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/), a public set of 21,799 ECGs from 18,869 patients.

**I expected leakage to raise the scores. On this data, I couldn't measure an effect.** Over 10 repeats, splitting at random instead of by patient changed accuracy by -0.15 points on average, less than the variation from one repeat to the next.

That doesn't make random splits safe. Most PTB-XL patients have only one ECG, so there was little to leak. I'd still split by patient every time.

## The main test

Each repeat trained a Random Forest twice to tell normal ECGs from abnormal ones: once with recordings shuffled at random (leaky), and once with each patient kept on one side only (correct).

| Random split minus patient split | Accuracy | AUC |
|---|---|---|
| Average over 10 repeats | -0.15 points | +0.14 points |
| Spread between repeats (standard deviation) | 0.78 | 0.57 |
| Rough 95% range for the average | -0.7 to +0.4 | -0.3 to +0.6 |
| Repeats where the leaky split scored higher | 4 of 10 | 7 of 10 |

In each random split, 759 to 806 patients were on both sides. Source: `08_leakage_severity_score.ipynb`.

**Why the effect may be so small:** 89% of patients have a single ECG, and these models only see 84 summary numbers per recording, which may not be enough to recognise a person. I haven't tested either explanation.

## Scores without patient leakage

No patient is in both training and test here. Each model was trained once per split.

| Model | Patient split: accuracy | AUC | Official PTB-XL test fold: accuracy | AUC |
|---|---|---|---|---|
| 1D CNN on the raw signal | 88.4% | 0.956 | 86.1% | 0.946 |
| SVM | 76.4% | 0.845 | 74.3% | 0.829 |
| Random Forest | 75.5% | 0.831 | 73.6% | 0.820 |
| Logistic Regression | 73.0% | 0.801 | 71.0% | 0.781 |

The CNN reads the full 10-second signal. The others use the 84 summary numbers.

## Mistakes I found in my own study

Some notebook outputs are wrong or prove less than they claim. I've left the notebooks as they were and list the problems here:

- **Some "random" splits weren't random.** Notebooks 04, 06 and 07 use the first 80% of rows instead of shuffling. The rows run roughly in date order, so this nearly repeats the time-based split. Only 79 patients overlap, against 791 in a properly shuffled one.
- **The summary table in notebook 03 has the wrong "Random (leaky)" rows.** They don't match the shuffled experiment in the same notebook. Notebooks 04 and 06 and `graph.ipynb` reuse them, so ignore the leaky bars in those charts.
- **Notebook 06 says the CNN is hurt more by leakage. It doesn't show that.** Its comparison uses the wrong split, and the gap it prints is smaller for the CNN (0.25 points) than for the Random Forest (0.89).
- **The SHAP comparison in notebook 07** uses the same wrong split, so it says nothing reliable about leakage.
- **The Leakage Severity Score isn't validated.** I chose its weights by hand. Four of the five datasets used to check it are made up, with assumed effects, and the only real one showed no measurable effect.

## Checklist

`05_checklist.ipynb` has 16 questions to ask before trusting a medical model's score. The ones that matter most:

1. Does any patient have more than one record? If so, split by patient.
2. Is the number of patients in both training and test exactly zero? Check it in code.
3. Was the data shuffled the way you think it was? This study got that wrong.
4. Were scaling and filling in missing values fitted on the training data only?
5. Is the difference bigger than the variation between repeats?

Questions 3 and 5 come from what went wrong here and aren't in the notebook.

## Notebooks

| Notebook | What it does |
|---|---|
| `01_eda.ipynb` | Counts patients, repeat ECGs, labels and dates |
| `02_feature_extraction.ipynb` | Turns each ECG into 84 numbers (about 25 minutes) |
| `03_experiments.ipynb` | Three models on four kinds of split |
| `04_plots.ipynb` | Charts of those results |
| `05_checklist.ipynb` | Leakage checklist and flowchart |
| `06_deep_learning.ipynb` | 1D CNN in PyTorch |
| `07_shap_analysis.ipynb` | Which features the Random Forest relies on |
| `08_leakage_severity_score.ipynb` | The 10-repeat test and the severity score |
| `graph.ipynb` | Two extra charts |

You can read the saved results on GitHub without running anything.

## Run it

```bash
git clone https://github.com/arya20072004/data-leakage-medical.git
cd data-leakage-medical
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install jupyter pandas numpy matplotlib seaborn scikit-learn wfdb tqdm shap torch
```

1. Download [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (1.7 GB zip, 3 GB unpacked) and unzip it here. The folder should be called `ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3`.
2. In notebooks 04, 06 and 08, change `PATH` from my computer's folder to yours.
3. Run notebook 02 first. It creates the `.npy` files the others load.
4. Run notebook 03 before 04, 05 and 06, which need its `experiment_results.csv`.

The first two cells of notebook 06 expect an NVIDIA GPU.

## What I'd do next

1. Fix the splits in notebooks 04, 06 and 07, and run them again.
2. Repeat the CNN test 10 times with a properly shuffled split. A model that sees the raw signal is more likely to recognise a patient.
3. Try data with many records per patient, such as MRI slices, where leakage should matter more.

## Data

Wagner et al. (2020), PTB-XL, a large publicly available electrocardiography dataset, *Scientific Data*. Available from [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) under CC BY 4.0.

## License

The code is under the [MIT License](LICENSE). The PTB-XL data is not included here and has its own licence, CC BY 4.0.

---

Made by Arya Borhade. More projects on [my portfolio](https://arya-borhade.vercel.app/).

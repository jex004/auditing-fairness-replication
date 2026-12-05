# Auditing Fairness by Betting Replication

This project replicates selected Adult Income experiments from **Auditing Fairness by Betting** by Ben Chugg, Santiago Cortes-Gomez, Bryan Wilder, and Aaditya Ramdas (NeurIPS 2023). We compare how quickly statistical tests detect unequal model performance while limiting false alarms.

- [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1338c277525011f20166cf740952bb47-Abstract-Conference.html)
- [Authors' code](https://github.com/bchugg/auditing-fairness) 
- [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult)

## What we study

Using 48,842 Adult Income records, we train classifiers to predict whether income exceeds $50,000. The fairness audit compares **true positive rates**: among actual high-income people, what proportion does the model correctly identify in each sex group?

We compare sequential testing by betting with repeated permutation tests without correction (M1) and with decreasing significance thresholds (M2). The experiments examine detection speed and false-positive rates. Failing to detect a difference does not prove fairness.

## Files

| File | Purpose |
| --- | --- |
| [README.md](README.md) | Project overview and run instructions. |
| [eda.ipynb](eda.ipynb) | Combined data exploration, descriptive figures, and cleaning checks. Replaces the earlier EDA and cleaning notebooks. |
| [etl.py](etl.py) | Shared data loading and cleaning. `clean_data()` is used for modeling and experiments. The earlier `clean_df()` is retained for comparison in EDA. |
| [simple_modeling.ipynb](simple_modeling.ipynb) | Model development: logistic regression, baseline and feature comparisons, XGBoost, and validation recall by sex. |
| [methods.py](methods.py) | Real-data fairness tests imported by the experiment notebook. |
| [income_experiments.ipynb](income_experiments.ipynb) | Trains its own classifier, runs the audit, and compares testing methods on simulated streams. |

The notebooks use shared functions from `etl.py`. The experiment notebook also imports from `methods.py`. They do not pass saved models between notebooks.

## Modeling versus experiments

| Setting | Modeling notebook | Experiment notebook |
| --- | --- | --- |
| Training / validation / audit | 60% / 20% / 20% | Approximately 56% / 14% / 30% |
| Models | Logistic regression and XGBoost | Logistic regression |
| Predictors | Nine initially, also compares reduced sets | Nine, including workclass and relationship |

Both stratify splits by sex and income. The experiment audits its own model, not the reduced model selected in the modeling notebook. Detailed settings and results are included in each notebook.

## How to run

Install Python 3, open a terminal in this folder, and create an environment. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scipy matplotlib scikit-learn ucimlrepo xgboost jupyterlab ipykernel
.\.venv\Scripts\python.exe -m jupyterlab
```

Alternatively, open the notebooks in VS Code and select the `.venv` kernel. Internet access is required to install packages and fetch the dataset from UCI. No manual data download is needed.

Recommended reading and execution order:

1. `eda.ipynb`: data summaries and cleaning checks.
2. `simple_modeling.ipynb`: model and feature comparisons.
3. `income_experiments.ipynb`: fairness audit and simulation plots.

Each notebook loads its own data and can run independently. Keep `etl.py` and `methods.py` in the repository folder, restart the kernel, and run cells from top to bottom. Outputs appear inside the notebooks. The Python modules do not need to be run separately.

**Google Colab:** upload the notebook and its required Python modules to the runtime directory, then install dependencies:

```python
%pip install numpy pandas scipy matplotlib scikit-learn ucimlrepo xgboost
```

## Reproducibility notes

- Data splits use fixed seeds, but some permutation tests and randomized decisions do not. Exact results can vary between runs, and dependency versions are not pinned.
- Restart and run all cells when repeating experiments. The simulation overwrites its input variables, so rerunning only that cell can change the inputs.
- The real-data and simulation sections use different betting updates and permutation sampling schemes. Simulations use 10 repetitions and a shifted equal-mean comparison. Interpret their error estimates with those choices in mind.
- Existing split comments may be outdated. The table above reflects the executable code. Saved outputs are historical results, not verification of a fresh run.

## AI Acknowledgements

AI assistance was used primarily for documentation, including drafting this README, and for organizing and consolidating files to reduce duplicated code. It also helped translate the more complex mathematical equations in Chugg et al.’s paper into code, supported a review of the methodology in `methods.py` after we wrote the code ourselves, and helped in developing the code for the figures in `income_experiments.ipynb`. AI assistance was also used during exploratory data analysis, debugging Python code, exploring potential predictor variables, and interpreting model performance across different demographic groups in `simple_modeling.ipynb`.

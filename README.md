# Heart Disease Model Comparison

A Python notebook comparing k-nearest neighbours (kNN) and Gaussian Naïve
Bayes on a heart disease dataset. It examines the effects of feature scaling
and neighbourhood size, then uses LIME to explain individual predictions
and see which explanations change across random seeds.

## Data

The included [heart.csv](heart.csv) has 284 observations and nine input
features. The outcome column uses 1 for heart disease and 0 for no disease.
The CSV comes from the shared project. The notebook uses disease recall alongside accuracy to show how often the
models detect positive cases.

## Run locally

Use Python 3.12 and launch JupyterLab from the repository root.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab G045_notebook.ipynb
~~~

Select the Python kernel for this environment and run the
[notebook](G045_notebook.ipynb) from top to bottom. It produces cross-validation
scores, accuracy curves, and tables and plots of local explanation weights.

## Method

1. Compare both models using five-fold stratified cross-validation before and
   after Min–Max scaling. Fit the scaler inside the pipeline so validation
   data stays outside preprocessing.
2. Use a separate stratified 70/30 split to compare uniform and
   distance-weighted kNN across neighbourhood sizes from 1 to 25.
3. Compare LIME explanations for a correctly classified positive case and a
   false negative. Repeat explanations across seeds with 500 and 5,000 samples
   to assess stability.

## Results

| Five-fold mean | Accuracy | Disease recall |
| --- | ---: | ---: |
| kNN, unscaled | 59.15% | 32.86% |
| kNN, Min–Max scaled | 79.20% | 62.95% |
| Gaussian Naïve Bayes | 81.67% | 76.62% |

Scaling improved kNN's disease recall substantially. Gaussian Naïve Bayes
had the highest mean disease recall of the tested configurations. More
LIME samples made the strongest explanation weights more stable, while
local fidelity remained roughly the same.

## Limitations

The dataset is small, and a single holdout split is sensitive to which rows
land in the test set. Compare tuned models on independent data before drawing
broader conclusions. LIME approximates a model near an individual observation
and can give a plausible explanation even for a wrong prediction. This
experiment has no clinical validation.

## Credits

Developed by Martim Lopes and Guilherme Esteves (Group G045). This portfolio
version is based on the [shared project](https://github.com/guiesteves05/MachineLearning_HW2/tree/e4ad172a3a6162ca66ceb4ebc52ca106f76e0395),
where the original contributions are recorded.

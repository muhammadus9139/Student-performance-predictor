---
title: Student Performance Predictor
emoji: 🎓
sdk: gradio
app_file: app.py
---

---
title: Student Performance Predictor
emoji: 🎓
sdk: gradio
app_file: app.py
---

# Student Performance Predictor

An early-warning tool that estimates student risk from course, assessment, and learning-activity features.

## Dataset

This project uses the [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), which includes 32,593 students, seven tables, and more than 1 crore activity rows. The raw tables include student demographics, assessments, registrations, courses, and virtual learning environment (VLE) activity.

The notebook creates saved feature tables for days 14, 28, 56, and 300. The app can use those feature tables for its dashboard and student ranking; it can still start without `data/features_300.csv`.

## Method

1. Engineer student-level features by course presentation and observation cutoff.
2. Train and compare six classifiers: Logistic Regression, Random Forest, XGBoost, LightGBM, Linear SVM, and KNN.
3. Tune the top models with randomized search and evaluate early-warning cutoffs.
4. Use SHAP to explain model predictions and K-Means with PCA to explore student engagement profiles.

### Leakage prevention

`final_result` and `at_risk` are targets, not model inputs. Final Exam scores are excluded, and `date_unregistration` is used only to filter students who had already withdrawn before an early cutoffâ€”not as a feature.

## Results

Held-out performance from the saved-feature experiments:

| Observation cutoff | F1 | ROC-AUC |
| --- | ---: | ---: |
| Full course (day 300), LightGBM | 0.929 | 0.979 |
| Day 14 | 0.613 | 0.738 |
| Day 28 | 0.656 | 0.786 |
| Day 56 | 0.694 | 0.832 |

These are experiment results on OULAD data, not a guarantee of performance on another university or student population.

## Gradio app

The app includes:

- **Single Prediction:** choose a course-progress model, see a risk probability and level, review SHAP factors, compare with class averages, and explore what-if changes.
- **Batch Prediction:** upload a CSV and download predictions with risk levels and top reasons.
- **Dashboard:** view risk rates and activity patterns, with a course-module filter when feature data is present.
- **Model Comparison:** compare six model results and early-warning cutoffs.
- **At-Risk Students:** view the highest predicted risks when full-course feature data is present.
- **About:** project and dataset notes.

## Run locally

From the project directory:

```bash
pip install -r requirements.txt
python app.py
```

The app loads model artifacts from `models/`. `data/features_300.csv` is optional; without it, data-dependent dashboards and rankings show an availability message.

## Project structure

```text
student-performance-predictor/
â”œâ”€â”€ app.py
â”œâ”€â”€ notebook.ipynb
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ oulad.zip
â”‚   â”œâ”€â”€ features_14.csv
â”‚   â”œâ”€â”€ features_28.csv
â”‚   â”œâ”€â”€ features_56.csv
â”‚   â””â”€â”€ features_300.csv
â””â”€â”€ models/
    â”œâ”€â”€ feature_columns.json
    â”œâ”€â”€ model.joblib       # Full-course model
    â”œâ”€â”€ model_14.joblib
    â”œâ”€â”€ model_28.joblib
    â””â”€â”€ model_56.joblib
```

## Limitations

The models were trained on UK Open University data and have not been validated on Pakistani students. Differences in curriculum, student population, assessment practices, and access to learning resources may affect performance. Use predictions to support review and outreach, not as the sole basis for consequential decisions.

## Team

- [Add team member names here.]


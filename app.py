import json
import os
import tempfile
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap


ROOT_DIR = Path(__file__).resolve().parent
FEATURE_COLUMNS_PATH = ROOT_DIR / "models" / "feature_columns.json"
DATA_PATHS = (
    ROOT_DIR / "data" / "features_300.csv",
    ROOT_DIR / "sample_data" / "features_300.csv",
)
DATA_PATH = next(
    (path for path in DATA_PATHS if os.path.exists(path)),
    None,
)
MODEL_PATHS = {
    "Week 2": ROOT_DIR / "models" / "model_14.joblib",
    "Week 4": ROOT_DIR / "models" / "model_28.joblib",
    "Week 8": ROOT_DIR / "models" / "model_56.joblib",
    "Full course": ROOT_DIR / "models" / "model.joblib",
}

MODELS = {}
MODEL_LOAD_ERRORS = {}
MODEL_ERROR = ""
FEATURE_COLUMNS = []
if not os.path.exists(FEATURE_COLUMNS_PATH):
    MODEL_ERROR = f"Feature list was not found: {FEATURE_COLUMNS_PATH}"
else:
    with open(FEATURE_COLUMNS_PATH, "r", encoding="utf-8") as feature_file:
        FEATURE_COLUMNS = json.load(feature_file)
    if not FEATURE_COLUMNS:
        MODEL_ERROR = "The model feature list is empty."

for progress, model_path in MODEL_PATHS.items():
    if os.path.exists(model_path):
        MODELS[progress] = joblib.load(model_path)
    else:
        MODEL_LOAD_ERRORS[progress] = f"Model file was not found: {model_path}"

DEFAULT_MODEL_PROGRESS = (
    "Full course" if "Full course" in MODELS else next(iter(MODELS), None)
)
MODEL = MODELS.get(DEFAULT_MODEL_PROGRESS) if DEFAULT_MODEL_PROGRESS else None
MODEL_AVAILABLE = MODEL is not None and bool(FEATURE_COLUMNS) and not MODEL_ERROR
if not MODEL_ERROR and not MODELS:
    MODEL_ERROR = "No trained model files were found in the models folder."

DATA_FRAME = pd.read_csv(DATA_PATH) if DATA_PATH is not None else None
DATA_UNAVAILABLE_MESSAGE = (
    "`data/features_300.csv` and `sample_data/features_300.csv` are not available."
)

FALLBACK_CATEGORICAL_FEATURES = {
    "code_module",
    "code_presentation",
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
}
CATEGORICAL_FEATURES = set(FALLBACK_CATEGORICAL_FEATURES)
SHAP_EXPLAINERS = {}
TRANSFORMED_FEATURE_NAMES = []

if MODEL_AVAILABLE:
    preprocessor = MODEL.named_steps["preprocessor"]
    for name, transformer, columns in preprocessor.transformers_:
        if name == "categorical" or hasattr(transformer, "categories_"):
            CATEGORICAL_FEATURES.update(columns)
    TRANSFORMED_FEATURE_NAMES = preprocessor.get_feature_names_out().tolist()

# Use neutral categories and dataset medians for fields hidden from single entry.
SINGLE_FEATURE_DEFAULTS = {}
for feature in FEATURE_COLUMNS:
    if feature in CATEGORICAL_FEATURES:
        SINGLE_FEATURE_DEFAULTS[feature] = "Unknown"
    elif DATA_FRAME is not None and feature in DATA_FRAME.columns:
        median_value = pd.to_numeric(
            DATA_FRAME[feature], errors="coerce"
        ).median()
        SINGLE_FEATURE_DEFAULTS[feature] = (
            float(median_value) if pd.notna(median_value) else 0
        )
    else:
        SINGLE_FEATURE_DEFAULTS[feature] = 0


def prepare_features(frame):
    """Return model inputs with missing columns safely defaulted."""
    completed = frame.copy()
    for column in FEATURE_COLUMNS:
        if column not in completed.columns:
            completed[column] = (
                "Unknown" if column in CATEGORICAL_FEATURES else 0
            )
        elif column in CATEGORICAL_FEATURES:
            completed[column] = completed[column].fillna("Unknown").astype(str)
        else:
            completed[column] = pd.to_numeric(
                completed[column], errors="coerce"
            ).fillna(0)
    return completed[FEATURE_COLUMNS]


def positive_shap_values(raw_values, model):
    """Normalize SHAP's binary-class output across supported versions."""
    positive_class_index = list(model.classes_).index(1)
    if isinstance(raw_values, list):
        raw_values = raw_values[positive_class_index]
    elif hasattr(raw_values, "values"):
        raw_values = raw_values.values
    values = np.asarray(raw_values)
    if values.ndim == 3:
        values = values[:, :, positive_class_index]
    return values


def _display_feature_name(name):
    return name.replace("numeric__", "").replace("categorical__", "")


SUGGESTION_RULES = [
    (
        ("num_submitted", "num_late", "pct_late"),
        "Review upcoming assignments together and set reminders for due dates.",
    ),
    (
        ("avg_score", "weighted_score"),
        "Offer targeted feedback or a short tutoring session on difficult topics.",
    ),
    (
        ("total_clicks", "active_days", "avg_clicks_per_day", "clicks_"),
        "Check whether the learner can access course materials and suggest a regular study routine.",
    ),
    (
        ("num_of_prev_attempts", "studied_credits"),
        "Review the learner's course load and discuss a manageable study plan.",
    ),
]
FALLBACK_SUGGESTIONS = [
    "Arrange a supportive check-in to understand the learner's current challenges.",
    "Break upcoming coursework into small steps and agree on a follow-up date.",
    "Share tutoring, advising, or accessibility support options relevant to the learner.",
]


def suggestions_for_risk_features(feature_names, contributions):
    """Turn the strongest positive SHAP factors into supportive actions."""
    ranked = np.argsort(contributions)[::-1]
    suggestions = []
    for index in ranked:
        if contributions[index] <= 0:
            continue
        feature_name = feature_names[index].lower()
        suggestion = next(
            (
                text
                for tokens, text in SUGGESTION_RULES
                if any(token in feature_name for token in tokens)
            ),
            "Review this learner's recent course activity and offer appropriate support.",
        )
        if suggestion not in suggestions:
            suggestions.append(suggestion)
        if len(suggestions) == 5:
            break
    for suggestion in FALLBACK_SUGGESTIONS:
        if len(suggestions) >= 3:
            break
        if suggestion not in suggestions:
            suggestions.append(suggestion)
    return "\n".join(
        f"{number}. {suggestion}"
        for number, suggestion in enumerate(suggestions[:5], start=1)
    )


def risk_level(risk_probability):
    if risk_probability < 0.35:
        return "Low"
    if risk_probability <= 0.65:
        return "Medium"
    return "High"


def _risk_gauge_figure(risk_probability):
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_probability * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": f"{risk_level(risk_probability)} risk"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": "#34495e"},
                "steps": [
                    {"range": [0, 35], "color": "#8fd19e"},
                    {"range": [35, 65], "color": "#f9e79f"},
                    {"range": [65, 100], "color": "#f1948a"},
                ],
                "threshold": {
                    "line": {"color": "#2c3e50", "width": 4},
                    "thickness": 0.8,
                    "value": risk_probability * 100,
                },
            },
        )
    )
    figure.update_layout(height=240, margin={"l": 25, "r": 25, "t": 45, "b": 10})
    return figure


def _get_shap_explainer(progress, model):
    if progress not in SHAP_EXPLAINERS:
        SHAP_EXPLAINERS[progress] = shap.TreeExplainer(
            model.named_steps["classifier"]
        )
    return SHAP_EXPLAINERS[progress]


def _shap_bar_figure(model_input, model, progress):
    transformed = model.named_steps["preprocessor"].transform(model_input)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    explainer = _get_shap_explainer(progress, model)
    contributions = positive_shap_values(
        explainer.shap_values(transformed), model
    )[0]
    top_indices = np.argsort(np.abs(contributions))[-10:]
    chart_data = pd.DataFrame(
        {
            "feature": [
                _display_feature_name(TRANSFORMED_FEATURE_NAMES[index])
                for index in top_indices
            ],
            "contribution": contributions[top_indices],
        }
    )
    chart_data["direction"] = np.where(
        chart_data["contribution"] >= 0, "Pushes toward At Risk", "Pushes away"
    )
    chart_data = chart_data.sort_values("contribution")
    figure = px.bar(
        chart_data,
        x="contribution",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Pushes toward At Risk": "#c0392b",
            "Pushes away": "#2e8b57",
        },
        title="Top SHAP factors for this student",
    )
    figure.update_layout(
        xaxis_title="SHAP contribution",
        yaxis_title="",
        legend_title="Effect",
        height=380,
        margin={"l": 10, "r": 10, "t": 55, "b": 35},
    )
    return figure, contributions


def _risk_probabilities(model, model_input):
    positive_class_index = list(model.classes_).index(1)
    return model.predict_proba(model_input)[:, positive_class_index]


def _peer_comparison_figure(raw_row):
    if DATA_FRAME is None:
        return None
    columns = [
        "num_submitted",
        "avg_score",
        "weighted_score",
        "num_late",
        "active_days",
        "total_clicks",
        "studied_credits",
        "num_of_prev_attempts",
    ]
    rows = []
    for column in columns:
        if column not in DATA_FRAME.columns:
            continue
        class_average = pd.to_numeric(
            DATA_FRAME[column], errors="coerce"
        ).mean()
        if pd.isna(class_average):
            continue
        rows.extend(
            [
                {
                    "Feature": column.replace("_", " ").title(),
                    "Group": "This student",
                    "Value": float(raw_row.get(column, 0) or 0),
                },
                {
                    "Feature": column.replace("_", " ").title(),
                    "Group": "Class average",
                    "Value": float(class_average),
                },
            ]
        )
    if not rows:
        return None
    return px.bar(
        pd.DataFrame(rows),
        x="Feature",
        y="Value",
        color="Group",
        barmode="group",
        title="Student inputs vs. class average",
    )


def predict_single(progress, *values):
    model = MODELS.get(progress)
    if not FEATURE_COLUMNS or model is None:
        error = MODEL_ERROR or MODEL_LOAD_ERRORS.get(
            progress, f"No model is available for {progress}."
        )
        return (
            None,
            "Model unavailable",
            "Unavailable",
            None,
            None,
            error,
            None,
            None,
            None,
            0,
            0,
            0,
            error,
        )

    raw_row = SINGLE_FEATURE_DEFAULTS.copy()
    raw_row.update(dict(zip(SINGLE_INPUT_COLUMNS, values)))
    model_input = prepare_features(pd.DataFrame([raw_row]))
    risk_probability = float(_risk_probabilities(model, model_input)[0])
    predicted_label = "At Risk" if risk_probability >= 0.5 else "Not At Risk"
    shap_figure, contributions = _shap_bar_figure(model_input, model, progress)
    suggestions = suggestions_for_risk_features(
        TRANSFORMED_FEATURE_NAMES, contributions
    )
    original_state = {
        "progress": progress,
        "row": raw_row,
        "risk_probability": risk_probability,
    }
    return (
        round(risk_probability * 100, 1),
        predicted_label,
        risk_level(risk_probability),
        _risk_gauge_figure(risk_probability),
        shap_figure,
        suggestions,
        f"{progress} ({MODEL_PATHS[progress].name})",
        _peer_comparison_figure(raw_row),
        original_state,
        raw_row["num_submitted"],
        raw_row["avg_score"],
        raw_row["active_days"],
        f"Original risk: {risk_probability:.1%}. Adjust a slider to compare a what-if prediction.",
    )


def predict_what_if(original_state, num_submitted, avg_score, active_days):
    if not original_state:
        return "Run a single prediction first."
    progress = original_state["progress"]
    model = MODELS.get(progress)
    if model is None:
        return MODEL_LOAD_ERRORS.get(progress, f"No model is available for {progress}.")

    what_if_row = original_state["row"].copy()
    what_if_row.update(
        {
            "num_submitted": num_submitted,
            "avg_score": avg_score,
            "active_days": active_days,
        }
    )
    model_input = prepare_features(pd.DataFrame([what_if_row]))
    new_probability = float(_risk_probabilities(model, model_input)[0])
    original_probability = original_state["risk_probability"]
    change_points = (new_probability - original_probability) * 100
    return (
        f"Original: {original_probability:.1%} ({risk_level(original_probability)}). "
        f"What-if: {new_probability:.1%} ({risk_level(new_probability)}). "
        f"Change: {change_points:+.1f} percentage points."
    )


def predict_batch(uploaded_file):
    if not FEATURE_COLUMNS or MODEL is None:
        return pd.DataFrame(), None, pd.DataFrame(), MODEL_ERROR
    if uploaded_file is None:
        return pd.DataFrame(), None, pd.DataFrame(), "Upload a CSV file to begin."

    uploaded_path = getattr(uploaded_file, "name", uploaded_file)
    input_frame = pd.read_csv(uploaded_path)
    if input_frame.empty:
        return pd.DataFrame(), None, pd.DataFrame(), "The uploaded CSV has no rows."

    model_input = prepare_features(input_frame)
    probabilities = _risk_probabilities(MODEL, model_input)
    results = input_frame.copy()
    results["risk_probability"] = probabilities
    results["prediction"] = np.where(
        probabilities >= 0.5, "At Risk", "Not At Risk"
    )
    results["risk_level"] = [risk_level(probability) for probability in probabilities]

    reason_count = min(500, len(model_input))
    explainer = _get_shap_explainer(DEFAULT_MODEL_PROGRESS, MODEL)
    transformed = MODEL.named_steps["preprocessor"].transform(
        model_input.iloc[:reason_count]
    )
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    reason_values = positive_shap_values(
        explainer.shap_values(transformed), MODEL
    )
    reasons = []
    for row_values in reason_values:
        top_index = int(np.argmax(row_values))
        if row_values[top_index] > 0:
            reasons.append(
                _display_feature_name(TRANSFORMED_FEATURE_NAMES[top_index])
            )
        else:
            reasons.append("No positive SHAP driver")
    results["top_reason"] = reasons + [
        "Not computed (500-row SHAP cap)"
    ] * (len(results) - reason_count)

    summary = (
        results["risk_level"]
        .value_counts()
        .reindex(["Low", "Medium", "High"], fill_value=0)
        .rename_axis("Risk level")
        .reset_index(name="Count")
    )
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", suffix=".csv", delete=False
    ) as result_file:
        results.to_csv(result_file, index=False)
        result_path = result_file.name
    return (
        results.head(10),
        result_path,
        summary,
        f"Predicted {len(results):,} rows with {DEFAULT_MODEL_PROGRESS}; "
        f"SHAP reasons computed for the first {reason_count:,} rows.",
    )


def _risk_rate_by(frame, column):
    if frame is None or column not in frame.columns:
        return None
    frame = frame.copy()
    if "at_risk" not in frame.columns:
        if "final_result" not in frame.columns:
            return None
        frame["at_risk"] = frame["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    frame[column] = frame[column].fillna("Unknown").astype(str)
    rates = (
        frame.groupby(column, dropna=False)["at_risk"]
        .mean()
        .mul(100)
        .reset_index(name="At-risk rate (%)")
        .sort_values("At-risk rate (%)", ascending=False)
    )
    return px.bar(
        rates,
        x=column,
        y="At-risk rate (%)",
        title=f"At-risk rate by {column.replace('_', ' ').title()}",
        labels={column: column.replace("_", " ").title()},
    )


def _clicks_figure(frame):
    if frame is None or "total_clicks" not in frame.columns:
        return None
    frame = frame.copy()
    color_column = None
    if "at_risk" in frame.columns:
        frame["risk_group"] = frame["at_risk"].map(
            {0: "Not At Risk", 1: "At Risk"}
        ).fillna("Unknown")
        color_column = "risk_group"
    return px.histogram(
        frame,
        x="total_clicks",
        color=color_column,
        nbins=40,
        title="Distribution of total VLE clicks",
        labels={"total_clicks": "Total clicks", "risk_group": "Outcome"},
        opacity=0.75,
    )


def dashboard_figures(module):
    if DATA_FRAME is None:
        return None, None, None, None
    frame = DATA_FRAME
    if (
        module != "All modules"
        and "code_module" in frame.columns
    ):
        frame = frame.loc[frame["code_module"].astype(str) == module]
    education_figure = _risk_rate_by(frame, "highest_education")
    age_figure = _risk_rate_by(frame, "age_band")
    clicks_figure = _clicks_figure(frame)
    f1_figure = px.line(
        EARLY_WARNING,
        x="Cutoff day",
        y="F1",
        markers=True,
        title="Overall F1 by observation cutoff",
        labels={"F1": "F1 score"},
    )
    f1_figure.update_yaxes(range=[0, 1.05])
    return education_figure, age_figure, clicks_figure, f1_figure


def highest_risk_students():
    if DATA_FRAME is None:
        return pd.DataFrame(), DATA_UNAVAILABLE_MESSAGE
    if not FEATURE_COLUMNS or MODEL is None:
        return pd.DataFrame(), MODEL_ERROR
    model_input = prepare_features(DATA_FRAME)
    probabilities = _risk_probabilities(MODEL, model_input)
    display_columns = [
        column
        for column in [
            "id_student",
            "code_module",
            "code_presentation",
            "highest_education",
            "age_band",
            "at_risk",
        ]
        if column in DATA_FRAME.columns
    ]
    result = DATA_FRAME[display_columns].copy()
    result["risk_probability"] = probabilities
    result["risk_level"] = [risk_level(probability) for probability in probabilities]
    result["predicted_label"] = np.where(
        probabilities >= 0.5, "At Risk", "Not At Risk"
    )
    result = result.sort_values("risk_probability", ascending=False).head(50)
    return (
        result,
        f"Showing the 50 highest predicted risks from {len(DATA_FRAME):,} rows "
        f"using {DEFAULT_MODEL_PROGRESS}.",
    )


MODEL_COMPARISON = pd.DataFrame(
    [
        {"Model": "LightGBM", "Accuracy": 0.928, "F1": 0.929, "ROC-AUC": 0.978},
        {"Model": "XGBoost", "Accuracy": 0.927, "F1": 0.929, "ROC-AUC": 0.979},
        {"Model": "Random Forest", "Accuracy": 0.927, "F1": 0.928, "ROC-AUC": 0.978},
        {"Model": "Linear SVM", "Accuracy": 0.917, "F1": 0.920, "ROC-AUC": 0.973},
        {"Model": "Logistic Regression", "Accuracy": 0.917, "F1": 0.919, "ROC-AUC": 0.973},
        {"Model": "KNN", "Accuracy": 0.906, "F1": 0.906, "ROC-AUC": 0.951},
    ]
)
EARLY_WARNING = pd.DataFrame(
    [
        {"Cutoff day": 14, "F1": 0.613, "ROC-AUC": 0.738},
        {"Cutoff day": 28, "F1": 0.656, "ROC-AUC": 0.786},
        {"Cutoff day": 56, "F1": 0.694, "ROC-AUC": 0.832},
        {"Cutoff day": 300, "F1": 0.929, "ROC-AUC": 0.979},
    ]
)
SINGLE_INPUT_COLUMNS = [
    "num_submitted",
    "avg_score",
    "weighted_score",
    "num_late",
    "active_days",
    "total_clicks",
    "studied_credits",
    "num_of_prev_attempts",
    "gender",
    "highest_education",
    "disability",
]


def _choices_for(column, fallback):
    if DATA_FRAME is not None and column in DATA_FRAME.columns:
        choices = sorted(DATA_FRAME[column].dropna().astype(str).unique().tolist())
    else:
        choices = list(fallback)
    if "Unknown" not in choices:
        choices.append("Unknown")
    return choices


with gr.Blocks(title="Student Performance Predictor") as demo:
    gr.Markdown("# Student Performance Predictor")
    if MODEL_AVAILABLE:
        available_models = ", ".join(MODELS)
        missing_models = ", ".join(MODEL_LOAD_ERRORS)
        status = f"Models loaded: {available_models}."
        if missing_models:
            status += f" Missing: {missing_models}."
        gr.Markdown(status)
    else:
        gr.Markdown(f"**Model unavailable:** {MODEL_ERROR}")

    with gr.Tab("Single Prediction"):
        gr.Markdown(
            "Enter a small set of student and engagement features. "
            "Other model fields use neutral or dataset-median defaults."
        )
        course_progress_input = gr.Radio(
            choices=list(MODEL_PATHS),
            value=DEFAULT_MODEL_PROGRESS or "Full course",
            label="Course progress",
            info="Choose how much course activity is included in the prediction.",
        )
        with gr.Row():
            submitted_input = gr.Number(
                value=0,
                precision=0,
                label="Submissions",
                info="How many assessments the student has submitted.",
            )
            avg_score_input = gr.Number(
                value=0,
                label="Average score",
                info="Average score on assessments completed so far (0-100).",
            )
            weighted_score_input = gr.Number(
                value=0,
                label="Weighted score",
                info="Assessment score total weighted by assessment value.",
            )
            late_input = gr.Number(
                value=0,
                precision=0,
                label="Late submissions",
                info="How many submitted assessments were late.",
            )
            active_days_input = gr.Number(
                value=0,
                precision=0,
                label="Active days",
                info="Number of days with any course-site activity.",
            )
            clicks_input = gr.Number(
                value=0,
                precision=0,
                label="Total clicks",
                info="Total clicks recorded on course learning materials.",
            )
        with gr.Row():
            credits_input = gr.Number(
                value=60,
                precision=0,
                label="Studied credits",
                info="Credits the student is taking in this course period.",
            )
            attempts_input = gr.Number(
                value=0,
                precision=0,
                label="Previous attempts",
                info="Number of previous attempts at this course.",
            )
            gender_input = gr.Dropdown(
                choices=_choices_for("gender", ["F", "M"]),
                value=_choices_for("gender", ["F", "M"])[0],
                label="Gender",
                info="Recorded gender category, or Unknown if unavailable.",
            )
            education_input = gr.Dropdown(
                choices=_choices_for(
                    "highest_education",
                    ["A Level or Equivalent", "HE Qualification", "Unknown"],
                ),
                value=_choices_for(
                    "highest_education",
                    ["A Level or Equivalent", "HE Qualification", "Unknown"],
                )[0],
                label="Highest education",
                info="Highest qualification recorded for the student.",
            )
            disability_input = gr.Dropdown(
                choices=_choices_for("disability", ["N", "Y"]),
                value=_choices_for("disability", ["N", "Y"])[0],
                label="Disability",
                info="Recorded disability category, or Unknown if unavailable.",
            )
        single_inputs = [
            submitted_input,
            avg_score_input,
            weighted_score_input,
            late_input,
            active_days_input,
            clicks_input,
            credits_input,
            attempts_input,
            gender_input,
            education_input,
            disability_input,
        ]
        predict_button = gr.Button("Predict risk", variant="primary")
        with gr.Row():
            probability_output = gr.Number(
                label="At-risk probability (%)", precision=1
            )
            label_output = gr.Textbox(label="Prediction")
            risk_level_output = gr.Textbox(label="Risk level")
        with gr.Row():
            gauge_output = gr.Plot(label="Risk probability gauge")
            shap_output = gr.Plot(label="SHAP feature contributions")
        model_used_output = gr.Textbox(label="Model used", interactive=False)
        with gr.Row():
            peer_comparison_output = gr.Plot(label="Peer comparison")
            if DATA_FRAME is None:
                gr.Markdown(
                    f"Peer comparison is unavailable. {DATA_UNAVAILABLE_MESSAGE}"
                )
        suggestions_output = gr.Textbox(
            label="Suggested supportive actions", lines=6
        )
        original_prediction = gr.State(value=None)
        with gr.Accordion("What-if analysis", open=True):
            gr.Markdown(
                "Adjust a value to see how the selected model's risk estimate changes "
                "from the original prediction."
            )
            with gr.Row():
                what_if_submitted = gr.Slider(
                    minimum=0,
                    maximum=50,
                    step=1,
                    value=0,
                    label="Submissions",
                )
                what_if_score = gr.Slider(
                    minimum=0,
                    maximum=100,
                    step=1,
                    value=0,
                    label="Average score",
                )
                what_if_active_days = gr.Slider(
                    minimum=0,
                    maximum=300,
                    step=1,
                    value=0,
                    label="Active days",
                )
            what_if_output = gr.Textbox(
                label="Change versus original", interactive=False
            )
        predict_button.click(
            fn=predict_single,
            inputs=[course_progress_input, *single_inputs],
            outputs=[
                probability_output,
                label_output,
                risk_level_output,
                gauge_output,
                shap_output,
                suggestions_output,
                model_used_output,
                peer_comparison_output,
                original_prediction,
                what_if_submitted,
                what_if_score,
                what_if_active_days,
                what_if_output,
            ],
        )
        for what_if_slider in [
            what_if_submitted,
            what_if_score,
            what_if_active_days,
        ]:
            what_if_slider.input(
                fn=predict_what_if,
                inputs=[
                    original_prediction,
                    what_if_submitted,
                    what_if_score,
                    what_if_active_days,
                ],
                outputs=what_if_output,
            )

    with gr.Tab("Batch Prediction"):
        gr.Markdown(
            "Upload a CSV. Missing model features are filled with safe defaults; "
            "the full-course model is preferred."
        )
        batch_upload = gr.File(
            label="Student feature CSV", file_types=[".csv"], type="filepath"
        )
        batch_button = gr.Button("Predict batch", variant="primary")
        batch_status = gr.Markdown()
        batch_preview = gr.Dataframe(label="Prediction preview (first 10 rows)")
        batch_summary = gr.Dataframe(label="Risk-level counts")
        batch_download = gr.File(label="Download all predictions")
        batch_button.click(
            fn=predict_batch,
            inputs=batch_upload,
            outputs=[batch_preview, batch_download, batch_summary, batch_status],
        )

    with gr.Tab("Dashboard"):
        if DATA_FRAME is None:
            gr.Markdown(
                f"{DATA_UNAVAILABLE_MESSAGE} Dashboard charts are disabled."
            )
        else:
            if "code_module" in DATA_FRAME.columns:
                module_choices = [
                    "All modules",
                    *sorted(DATA_FRAME["code_module"].dropna().astype(str).unique()),
                ]
            else:
                module_choices = ["All modules"]
            module_filter = gr.Dropdown(
                choices=module_choices,
                value="All modules",
                label="Filter by course module",
            )
            gr.Markdown(
                "The F1 chart shows overall cutoff validation scores; "
                "the module filter applies to the student feature charts."
            )
            initial_dashboard = dashboard_figures("All modules")
            education_plot = gr.Plot(
                value=initial_dashboard[0], label="At-risk rate by education"
            )
            age_plot = gr.Plot(
                value=initial_dashboard[1], label="At-risk rate by age band"
            )
            clicks_plot = gr.Plot(
                value=initial_dashboard[2], label="Clicks distribution"
            )
            cutoff_f1_plot = gr.Plot(
                value=initial_dashboard[3], label="F1 by cutoff day"
            )
            module_filter.change(
                fn=dashboard_figures,
                inputs=module_filter,
                outputs=[
                    education_plot,
                    age_plot,
                    clicks_plot,
                    cutoff_f1_plot,
                ],
            )

    with gr.Tab("Model Comparison"):
        gr.Markdown("Held-out comparison from the saved-feature model experiments.")
        gr.Dataframe(value=MODEL_COMPARISON, interactive=False, label="Model metrics")
        gr.Dataframe(value=EARLY_WARNING, interactive=False, label="Early-warning metrics")
        early_warning_plot_data = EARLY_WARNING.melt(
            id_vars="Cutoff day", var_name="Metric", value_name="Score"
        )
        early_warning_figure = px.line(
            early_warning_plot_data,
            x="Cutoff day",
            y="Score",
            color="Metric",
            markers=True,
            title="Early-warning performance by observation cutoff",
            labels={"Score": "Score (0-1)"},
        )
        early_warning_figure.update_yaxes(range=[0, 1.05])
        gr.Plot(value=early_warning_figure, label="Early-warning chart")

    with gr.Tab("At-Risk Students"):
        if DATA_FRAME is None:
            gr.Markdown(
                f"{DATA_UNAVAILABLE_MESSAGE} Student ranking is disabled."
            )
        else:
            gr.Markdown("Load the 50 highest predicted at-risk probabilities.")
            top_risk_button = gr.Button("Load top 50")
            top_risk_status = gr.Markdown()
            top_risk_table = gr.Dataframe(label="Highest-risk students")
            top_risk_button.click(
                fn=highest_risk_students,
                inputs=[],
                outputs=[top_risk_table, top_risk_status],
            )

    with gr.Tab("About"):
        gr.Markdown(
            """
## Student Performance Predictor

- **Project:** Early identification of students who may need additional support.
- **Dataset:** Open University Learning Analytics Dataset (OULAD).
- **Method:** A tuned LightGBM classifier with engineered course, assessment,
  demographic, and VLE engagement features.
- **Leakage note:** `final_result` is not a model input. Final Exam scores and
  `date_unregistration` are not used as predictive features.
- **Team names:** [Add team member names here.]
"""
        )


if __name__ == "__main__":
    demo.launch()
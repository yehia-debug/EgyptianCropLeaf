"""Gradio app: drag and drop a leaf photo for a diagnosis; see how the two models compare."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets Spaces run src/app.py

import gradio as gr

from src import ROOT, classical, cnn
from src.evaluate import short_name

KNN = classical.KNNClassifier.load(ROOT / "models/classical_knn.joblib")
NET, CLASSES = cnn.load(ROOT / "models/transfer_cnn.pt")
NAMES = [short_name(c) for c in CLASSES]
UNSURE = 0.6  # below this CNN confidence the verdict carries a warning


def diagnose(path):
    if path is None:  # image was cleared
        return "", None, None
    try:
        rgb = classical.load_image(path)  # same preprocessing as training
    except OSError as e:
        raise gr.Error("That file is not a readable image.") from e
    p_knn = KNN.predict_proba(classical.extract_features(rgb)[None])[0]
    p_cnn = cnn.predict_proba(NET, [rgb])[0]
    best, other = NAMES[p_cnn.argmax()], NAMES[p_knn.argmax()]
    verdict = f"## {best}\nCNN confidence: **{p_cnn.max():.0%}**\n\n"
    verdict += ("✅ Both models agree." if best == other
                else f"⚠️ The models disagree: kNN says **{other}**. Treat with caution.")
    if p_cnn.max() < UNSURE:
        verdict += "\n\n⚠️ Low confidence. Retake the photo: one leaf, in focus, good light."
    return verdict, dict(zip(NAMES, map(float, p_cnn))), dict(zip(NAMES, map(float, p_knn)))


def comparison_tab():
    report_file = ROOT / "data/output/comparison_report.json"
    if not report_file.exists():
        gr.Markdown("No report yet. Run `python -m src.cli --compare`.")
        return
    r = json.loads(report_file.read_text())
    gr.Markdown(f"Tested on **{r['n_test']:,}** images neither model trained on. "
                f"Accuracy delta (CNN − kNN): **{r['accuracy_delta']:+.3f}**")
    rows = [["Overall accuracy", r["knn"]["accuracy"], r["cnn"]["accuracy"]],
            ["Overall macro F1", r["knn"]["macro_f1"], r["cnn"]["macro_f1"]]]
    if "per_class" in r["knn"]:
        rows += [[f"F1: {short_name(c)}", r["knn"]["per_class"][c]["f1-score"],
                  r["cnn"]["per_class"][c]["f1-score"]] for c in r["classes"]]
    gr.Dataframe([[n, f"{a:.3f}", f"{b:.3f}"] for n, a, b in rows],
                 headers=["Metric", "Classical kNN", "Transfer CNN"], interactive=False)
    chart = report_file.with_name("comparison_chart.png")
    if chart.exists():
        gr.Image(str(chart), show_label=False)


with gr.Blocks(title="Egyptian Crop Leaf-Disease Classifier") as demo:
    gr.Markdown("# 🍃 Egyptian Crop Leaf-Disease Classifier")
    with gr.Tab("Diagnose"):
        with gr.Row():
            with gr.Column():
                photo = gr.Image(type="filepath", sources=["upload", "clipboard", "webcam"],
                                 label="Drag and drop a tomato leaf photo", height=360)
                gr.Markdown("Trained on **tomato leaves only**. Any other picture still gets a "
                            "tomato label. This is a study tool, not agronomic advice.")
            with gr.Column():
                verdict = gr.Markdown()
                out_cnn = gr.Label(label="Transfer CNN", num_top_classes=3)
                out_knn = gr.Label(label="Classical kNN", num_top_classes=3)
        photo.change(diagnose, photo, [verdict, out_cnn, out_knn])
    with gr.Tab("Model comparison"):
        comparison_tab()

if __name__ == "__main__":
    demo.launch()

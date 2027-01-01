"""Export the saved training and test plots and summarize the run metrics."""
from base64 import b64decode
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def export_plots(model):
    notebook, = (ROOT / "notebooks").glob(f"{model}_*.ipynb")
    cells = json.loads(notebook.read_text(encoding="utf8"))["cells"]
    for title, suffix in [("Training History", "training"),
                          ("ROC Curves, Confusion Matrix", "roc_confusion")]:
        plots = [
            output["data"]["image/png"]
            for heading, cell in zip(cells, cells[1:])
            if heading["cell_type"] == "markdown" and title in "".join(heading["source"])
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        ]
        if len(plots) != 1:
            raise ValueError(f"Expected one saved {title} plot in {notebook.name}")
        (OUT / f"{model}_{suffix}.png").write_bytes(b64decode("".join(plots[0])))


def summarize(record):
    export_plots(record["stage"])
    model = record["stage"]
    rows = [r for r in record["history"] if r["epoch"] > 0]
    if model == "V1":
        selected = len(rows)
    elif model == "V4":
        selected = max(rows, key=lambda r: (r["auc"] > .90, r["accuracy"], r["auc"]))["epoch"]
    else:
        selected = max(rows, key=lambda r: r["auc"])["epoch"]

    return dict(model=model, epochs=len(rows), selected_epoch=selected,
                **{f"{split.lower()}_{key}": val for split, metrics in record["metrics"].items()
                   for key, val in metrics.items()})


if __name__ == "__main__":
    records = [json.loads((OUT/f"V{i}.json").read_text()) for i in range(1,5)]
    assert len({r["weights"] for r in records}) == 1
    table = [summarize(record) for record in records]
    with (OUT/"training_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

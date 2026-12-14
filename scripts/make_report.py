"""Turn training artifacts into charts and a results section in the README."""
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"


def save(out, name):
    plt.tight_layout()
    plt.savefig(out / name, dpi=140)
    plt.close()


def main(root=ROOT):
    art, out = root / "artifacts", root / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((art / "metrics.json").read_text())
    if meta["data_source"] != "uci":
        raise SystemExit("Refusing to publish results that are not from the real UCI data.")
    m = meta["test_metrics"]

    cal = pd.read_csv(art / "calibration.csv")
    ax = (cal.set_index("decile")["observed"] * 100).plot.bar(figsize=(7, 4), rot=0, color="#3b6ea8")
    ax.axhline(m["positive_rate"] * 100, color="gray", ls=":", label="Average")
    ax.set(title="Readmission rate by predicted risk group", xlabel="Risk decile (10 = highest)",
           ylabel="% readmitted within 30 days")
    ax.legend()
    save(out, "risk_deciles.png")

    ax = (cal[["predicted", "observed"]] * 100).plot(x="predicted", y="observed", marker="o",
                                                     figsize=(5.5, 4.5), label="Model")
    top = cal[["predicted", "observed"]].to_numpy().max() * 110
    ax.plot([0, top], [0, top], "k:", label="Perfect")
    ax.set(title="Calibration", xlabel="Predicted %", ylabel="Observed %")
    ax.legend()
    save(out, "calibration.png")

    imp = pd.read_csv(art / "feature_importance.csv").head(10)[::-1]
    ax = imp.plot.barh(x="feature", y="mean_abs_contribution", figsize=(7, 4.5), legend=False,
                       color="#c0604d")
    ax.set(title="What moves the risk score most", xlabel="Mean absolute contribution", ylabel="")
    save(out, "drivers.png")

    audit = pd.read_csv(art / "subgroup_audit.csv")
    labels = audit["attribute"] + ": " + audit["group"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, audit["recall_at_threshold"] * 100, color="#3b6ea8")
    ax.invert_yaxis()
    ax.set(title="Readmissions caught, by group", xlabel="Recall at the follow-up threshold (%)")
    save(out, "recall_by_group.png")

    scores = "\n".join(f"| {name.replace('_', ' ')} | {value:.3f} |"
                       for name, value in meta["validation_pr_auc"].items())
    block = f"""{START}
## Results on real data

Held-out test set of {m['n']:,} hospital stays. {m['positive_rate']:.1%} were readmitted within 30 days.

| Metric | Value |
|---|---|
| ROC AUC | {m['roc_auc']:.3f} |
| PR AUC (a random ranking scores {m['positive_rate']:.3f}) | {m['pr_auc']:.3f} |
| Stays flagged for follow-up | {m['flag_rate']:.1%} |
| Readmitted among flagged | {m['precision_at_threshold']:.1%} |
| Share of all readmissions caught | {m['recall_at_threshold']:.1%} |
| Lift over random selection | {m['lift_at_threshold']:.1f}x |

Accuracy is modest, which limits how this could be used: most readmissions are not flagged.

| Model | Validation PR AUC |
|---|---|
{scores}

Selected model: **{meta['model_name'].replace('_', ' ')}**.

![Readmission rate by risk group](docs/results/risk_deciles.png)
![Top drivers](docs/results/drivers.png)
![Calibration](docs/results/calibration.png)
![Recall by group](docs/results/recall_by_group.png)

{END}"""

    readme = root / "README.md"
    text = readme.read_text()
    if START in text:
        text = text[:text.index(START)] + block + text[text.index(END) + len(END):]
    else:
        assert "## Design decisions" in text, "README heading not found"
        text = text.replace("## Design decisions", block + "\n\n## Design decisions", 1)
    readme.write_text(text)


if __name__ == "__main__":
    main()

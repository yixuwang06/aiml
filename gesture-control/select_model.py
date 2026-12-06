"""Choose between the two augmented detectors by validation mAP50."""
import argparse
import json
from pathlib import Path


def select(runs):
    arms = {name: json.loads((runs / name / "metrics.json").read_text())
            for name in ("augmented", "gated")}
    reference = arms["augmented"]
    for key in ("seed", "size", "batch", "workers", "epochs", "lr", "backbone_weights", "no_augment"):
        if reference["settings"][key] != arms["gated"]["settings"][key]:
            raise ValueError(f"Unmatched training setting: {key}")
    if reference["epochs_completed"] != arms["gated"]["epochs_completed"]:
        raise ValueError("The two candidate runs used different epoch budgets.")
    scores = {name: arm["val"]["map50"] for name, arm in arms.items()}
    choice = "gated" if scores["gated"] > scores["augmented"] else "augmented"
    note = {"selected": choice, "criterion": "validation mAP50; ties go to sum", "val_map50": scores}
    (runs / "selection.json").write_text(json.dumps(note, indent=2)+"\n")
    tmp = runs / "selected.tmp"
    tmp.write_text(choice+"\n")
    tmp.replace(runs / "selected.txt")
    return choice


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    print(select(cli.parse_args().runs))

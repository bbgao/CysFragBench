"""Display key results from completed tasks. No training and no raw inputs."""

from pathlib import Path
import argparse, json
from zipfile import ZipFile
import pandas as pd


def display(df, columns):
    print(df.loc[:, columns.split()].round(5).to_string(index=False))


def show(path):
    with ZipFile(path) as z:
        print(z.read("tasks.txt").decode())

        def get(name):
            return pd.read_csv(z.open("reports/" + name + ".csv"))

        def ready(name):
            return "reports/" + name + "/complete.json" in z.namelist()

        fields = "study groups baseline candidate baseline_pct candidate_pct delta_pp low_pp high_pp"
        if ready("measured") or ready("pilot"):
            task = "measured" if ready("measured") else "pilot"
            a = get(task + "/paired")
            print("\nSuccess@5 by screen and site representation", task)
            display(
                a[(a.panel == "III") & ((a.candidate == "DWE") | (a.study == "ALL"))],
                fields,
            )
            print("\nFold contributions in Singh")
            b = get(task + "/folds")
            display(
                b[b.study == "CysLENS_2026"], "panel fold groups delta_pp net_successes"
            )
        if ready("threshold"):
            print("\nFixed candidates by training and evaluation cutoff")
            a = get("threshold/paired")
            digest=json.loads(z.read("settings.json")).get("source",{}).get("report7.py")
            if digest=="ff3223feba7e92af49987d0f6e5265792c259b04528a008088925cd9c96451ae":
                print("Excluding invalid CR2/4 contrasts from this older archive. Run repair_threshold_v7.py for those comparisons.")
                a=a[~a.baseline.str.startswith(("C_","fit_effect")) & ~a.candidate.str.startswith(("C_","fit_effect"))]
            display(
                a[
                    (a.study == "ALL")
                    & (
                        a.baseline.isin(
                            ["A_D", "B_D", "C_D", "D_D", "A_gain", "B_gain", "fit_effect_CR4"]
                        )
                    )
                ],
                fields,
            )
        if ready("shuffle"):
            print("\nCorrect sequence minus average reassigned sequence")
            a = get("shuffle/paired")
            display(
                a[(a.baseline == "shuffle_mean") & (a.panel == "III")],
                "subset " + fields,
            )
            print("\nRetained feature counts, first assignment")
            b = get("shuffle/retention")
            display(
                b[
                    (b.panel == "III")
                    & (b.criterion == "both_same")
                    & (b.fold == "pooled")
                    & (b.base_seed == 1701)
                ],
                "study groups affected_groups sites sites_ever_affected site_folds affected_site_folds",
            )
        if ready("warhead"):
            print("\nWithin-class comparisons")
            a = get("warhead/paired")
            display(a[(a.panel == "III") & (a.baseline == "D")], "warhead " + fields)
        if ready("series"):
            print("\nLargest single scaffold losses, descriptive")
            a = get("series/deletions")
            display(
                a.sort_values("loss_pp", ascending=False)
                .groupby(["panel", "study"])
                .head(1),
                "panel study series groups dropped_groups same_groups_before_pp after_pp loss_pp",
            )
    print("\nArchive", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path("D:/cysteine/CysInteraction_AF/review_v7/v7_summary.zip"),
    )
    show(parser.parse_args().zip)

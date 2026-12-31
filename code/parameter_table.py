"""Table of the point parameters of every model (parameters/point_parameters.csv, written by hand). No data needed.
Writes output/tables/parameters_by_model.csv: one row per parameter, one column per model (blank if the model does not have it)."""
import csv

import common


def main():
    common.ensure_dirs()
    P = common.load_point()
    names = []
    for m in common.MODELS:
        for n in P[m]:
            if n not in names:
                names.append(n)
    with open(common.TABLES / "parameters_by_model.csv", "w", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(["parameter"] + common.MODELS)
        for n in names:
            w.writerow([n] + [f"{P[m][n]:.10g}" if n in P[m] else "" for m in common.MODELS])
    print("wrote", common.TABLES / "parameters_by_model.csv", f"({len(names)} parameters)")


if __name__ == "__main__":
    main()

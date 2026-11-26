import argparse
import yaml
import csv
import ast
import numpy as np
from pathlib import Path

import torch


from dmol.diff_mfld.connection.methods.methods import DistanceMethod
from dmol.diff_mfld.mfld import Manifold
from dmol.diff_mfld.riemann import MetricField


from approx_optim.scaled_metric import get_scaled_metric


def read_vec_from_str(s: str) -> np.ndarray:
    # want to avoid replacing spaces after opening bracket [ with comma so replace until none are left
    # NOTE: there is definitely a better way for parsing in genreal but I just need it to work
    while "[ " in s:
        s = s.replace("[ ", "[")
    return np.array(ast.literal_eval(" ".join(s.split()).replace(" ", ",")))


def get_dists(p, q, metric, conn, use_bvp=False) -> dict[str, float]:
    # due to library limitations the provided vectors must be pytorch tensors
    p = torch.tensor(p)
    q = torch.tensor(q)

    # print("p: ", p)
    # print("q: ", q)

    dists = {
        "o1": DistanceMethod.APPROX_O1(
            p,
            q,
            metric,
            conn,
        ),
        "o2": DistanceMethod.APPROX_O2(
            p,
            q,
            metric,
            conn,
        ),
        "o3": DistanceMethod.APPROX_O3(
            p,
            q,
            metric,
            conn,
        ),
        "o4": DistanceMethod.APPROX_O4(
            p,
            q,
            metric,
            conn,
        ),
    }
    if use_bvp:
        try:
            dists.update(
                {
                    "bvp": DistanceMethod.BVP(
                        p,
                        q,
                        metric,
                        conn,
                    ),
                }
            )
        except:
            print("Warning: BVP failed to compute")
            dists.update({"bvp": np.nan})
    return dists


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "run_dir",
        type=Path,
        help="run directory containing run results",
    )
    args = parser.parse_args()

    run_dir = Path.absolute(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"provided run directory {run_dir} does not exist")

    # finds all configs and their associated runs
    config_files = [
        file.name
        for file in run_dir.iterdir()
        if file.is_file() and file.name.endswith("_config.yaml")
    ]
    run_files = [file.name for file in run_dir.iterdir() if file.name.endswith(".csv")]
    config_and_runs = [
        (
            config_file,
            [
                run_file
                for run_file in run_files
                if run_file.startswith(config_file.removesuffix("_config.yaml"))
            ],
        )
        for config_file in config_files
    ]

    # computes distances for each point in each run (if it doesn't already exist)
    dists_dir = run_dir / "dists"
    dists_dir.mkdir(exist_ok=True)

    for config_file, run_files in config_and_runs:
        pending_run_files = run_files
        for dist_file in dists_dir.iterdir():
            if dist_file.name in pending_run_files:
                pending_run_files.remove(dist_file.name)

        with open(run_dir / config_file, "r") as file:
            config = yaml.safe_load(file)

        coord_scaling = config["coord_scaling"]
        cost_center = read_vec_from_str(config["cost_center"])
        constr_center = read_vec_from_str(config["constr_center"])
        constr_radius = config["constr_radius"]

        print("coord_scaling: ", coord_scaling)
        print("cost_center: ", cost_center)
        print("constr_center: ", constr_center)
        print("constr_radius: ", constr_radius)

        # generate the scaled metric based on configuration
        M = Manifold[3]
        scaled_metric: MetricField = get_scaled_metric(coord_scaling, M)
        scaled_conn = scaled_metric.levi_civita()

        for pending_run in pending_run_files:

            # load the run data
            with open(run_dir / pending_run, "r") as file:
                pending_run_lines = file.readlines()

                # loads the initial yaml section
                # NOTE: for some weird reason index is not working with these strings?
                for i, line in enumerate(pending_run_lines[1:]):
                    if line == "---\n":
                        last_yaml_line = i + 1

                run_metadata = yaml.safe_load(
                    "".join(pending_run_lines[1:last_yaml_line])
                )
                reader = csv.reader(pending_run_lines[last_yaml_line + 1 :])
                next(reader)  # skips the header row

                p_hist_strs = []
                for row in reader:
                    p_hist_strs.append(row[0])

            # metadata for the bvp dist computation file
            bvp_metadata = {
                "p_initial": run_metadata["p_initial"],
                "num_iters": run_metadata["num_iters"],
                "coord_scaling": config["coord_scaling"],
                "cost_center": config["cost_center"],
                "constr_center": config["constr_center"],
                "constr_radius": config["constr_radius"],
            }

            p_initial = read_vec_from_str(run_metadata["p_initial"])
            print("computing p_initial dist from cost center")
            p_initial_cost_dists = get_dists(
                p_initial,
                cost_center,
                scaled_metric,
                scaled_conn,
                use_bvp=True,
            )
            print("computing p_initial dist from constr center")
            p_initial_constr_dists = get_dists(
                p_initial,
                constr_center,
                scaled_metric,
                scaled_conn,
                use_bvp=True,
            )

            p_initial_dists = {
                # distance to the cost center
                "p_initial_cost_bvp": p_initial_cost_dists["bvp"],
                "p_initial_cost_o1": p_initial_cost_dists["o1"],
                "p_initial_cost_o2": p_initial_cost_dists["o2"],
                "p_initial_cost_o3": p_initial_cost_dists["o3"],
                "p_initial_cost_o4": p_initial_cost_dists["o4"],
                # distance to the constr center
                "p_initial_constr_bvp": p_initial_constr_dists["bvp"],
                "p_initial_constr_o1": p_initial_constr_dists["o1"],
                "p_initial_constr_o2": p_initial_constr_dists["o2"],
                "p_initial_constr_o3": p_initial_constr_dists["o3"],
                "p_initial_constr_o4": p_initial_constr_dists["o4"],
            }

            print("p_initial_dists: ", p_initial_dists)

            with open(dists_dir / pending_run, "w") as file:
                file.write("---\n")
                yaml.dump(bvp_metadata | p_initial_dists, file)
                file.write("---\n")

                writer = csv.writer(file)
                writer.writerow(
                    [
                        # cost_bvp
                        "cost_bvp",
                        "cost_o1",
                        "cost_o2",
                        "cost_o3",
                        "cost_o4",
                        # constr_bvp
                        "constr_bvp",
                        "constr_o1",
                        "constr_o2",
                        "constr_o3",
                        "constr_o4",
                    ]
                )

                for p_str in p_hist_strs:
                    p = read_vec_from_str(p_str)
                    p_cost_dists = get_dists(
                        p,
                        cost_center,
                        scaled_metric,
                        scaled_conn,
                        use_bvp=True,
                    )
                    p_constr_dists = get_dists(
                        p,
                        constr_center,
                        scaled_metric,
                        scaled_conn,
                        use_bvp=True,
                    )

                    writer.writerow(
                        [
                            p_cost_dists["bvp"],
                            p_cost_dists["o1"],
                            p_cost_dists["o2"],
                            p_cost_dists["o3"],
                            p_cost_dists["o4"],
                            p_constr_dists["bvp"],
                            p_constr_dists["o1"],
                            p_constr_dists["o2"],
                            p_constr_dists["o3"],
                            p_constr_dists["o4"],
                        ]
                    )


if __name__ == "__main__":
    main()

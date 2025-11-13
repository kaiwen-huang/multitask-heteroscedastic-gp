from src.data.allocate import Scorer
from src.data.experiment import generate_synthetic_with_cfg, import_data, generate_configs
from src.models.forest import RandomForest, CausalForest
from src.utils.util import tf_setup, add_prefix

# Uncomment to enable GPU support
# tf_setup(use_gpu=True)
tf_setup(use_gpu=False)

import os
import time
import datetime
import p_tqdm

from src.data.synthetic import *
from src.utils.functions import *
from src.utils import DIR_RESULTS, DIR_SYNTHETIC
from src.models.gp import MHGP


def save_results(record, dataset, exp_id):
    """Save model predictions and experiment records to CSV files."""
    Y_pred, Var_pred = dataset.get_pred_data()

    # Reformat complex objects to strings
    for record_to_str in ["base_eff_cof_cov", ".W", ".W-tr",
                          "optlog_1-jac", "optlog_1-x",
                          "optlog_2-jac", "optlog_2-x",
                          "model-kernel_gen-w_bound"]:
        for k in record.keys():
            if record_to_str in k:
                record[k] = str(record[k])
                break

    for record_to_name in ["get_base_f", "get_eff_f", "get_sig_f"]:
        record[record_to_name] = record[record_to_name].__name__

    record["kernel_gen"] = str(record["kernel_gen"])

    # Save records and predictions to CSV
    pd.DataFrame(record, index=[0]).to_csv(os.path.join(DIR_RESULTS, exp_id, f"{record['CFG_ID']}_record.csv"),
                                           index=False)
    Y_pred.to_csv(os.path.join(DIR_RESULTS, exp_id, f"{record['CFG_ID']}_Y_pred.csv"), index=False)
    Var_pred.to_csv(os.path.join(DIR_RESULTS, exp_id, f"{record['CFG_ID']}_Var_pred.csv"), index=False)


def run_model(cfg: dict, print_opt=False, save_files=True):
    """Execute a single model configuration."""
    record = dict()
    start_time = time.time()

    # Load data
    dataset = import_data(cfg["EXP_ID"], cfg["DATA_ID"], cfg["SAMPLE_NO"])
    X_train, Y_train, Var_train, X_test, Y_test, Var_test = dataset.get_data()

    # Model training
    np_X_test = X_test.df.values

    if cfg["model_type"] in ("SVGP", "WeightedElboSVGP"):
        np_X_train = X_train.df.values
        np_Y_train = Y_train.df[["y", "z"]].values
        np_Y_test = Y_test.df[["y", "z"]].values

        model = MHGP(
            np_X_train, np_Y_train,
            model_type=cfg["model_type"],
            num_inducing_points=cfg["N_INDUCING_POINTS"],
            iv_type=cfg["iv_type"],
            kernel_gen=cfg["kernel_gen"]
        )

        # Optimization
        record["opt_log-fun_start"] = model.get_loss()
        optlog_1, optlog_2 = model.optimize(
            max_iter=cfg["OPT_ITER"], iter_ratio=cfg["OPT_ITER_RATIO"], tol=cfg["OPT_TOL"],
            bounds=model.get_bounds(), show_progress=print_opt)

        record.update({
            **add_prefix(model.to_record(), "model-"),
            **add_prefix(optlog_1, "optlog_1-"),
            **add_prefix(optlog_2, "optlog_2-"),
            **add_prefix(model.get_y0_y1_elbo(np_X_train, np_Y_train), "train_elbo-"),
            **add_prefix(model.get_y0_y1_elbo(np_X_train, np_Y_train, weightedElbo=True), "train_weighted_elbo-"),
            **add_prefix(model.get_y0_y1_elbo(np_X_test, np_Y_test), "test_elbo-"),
            **add_prefix(model.get_y0_y1_elbo(np_X_test, np_Y_test, weightedElbo=True), "test_weighted_elbo-"),
        })

    elif cfg["model_type"] == "RandomForest":
        model = RandomForest()
        model.fit(X_train, Y_train)

    elif cfg["model_type"] == "CausalForest":
        model = CausalForest()
        model.fit(X_train, Y_train)

    # Generate predictions
    Y_pred = model.predict(np_X_test)
    Var_pred = TreatVar()
    Var_pred.setup(Y_pred.df["eff_mu"], Y_pred.df["eff_sig"], n_constrain=cfg["N_CONSTRAINT"])
    dataset.set_pred_data(Y_pred, Var_pred)

    # Evaluate performance
    scorer = Scorer(Y_test, Var_test, Y_pred, Var_pred)

    # Aggregate results
    record.update({
        **cfg,
        **add_prefix({
            **scorer.get_var_acc(),
        }, "scorer-"),
    })

    record.update({
        **add_prefix(X_train.to_record(), "X_train-"),
        **add_prefix(Y_train.to_record(), "Y_train-"),
        **add_prefix(Var_train.to_record(), "Var_train-"),
        **add_prefix(X_test.to_record(), "X_test-"),
        **add_prefix(Y_test.to_record(), "Y_test-"),
        **add_prefix(Var_test.to_record(), "Var_test-"),
        **add_prefix(Y_pred.to_record(), "Y_pred-"),
        **add_prefix(Var_pred.to_record(), "Var_pred-"),
    })

    record.update({
        "time_spent": time.time() - start_time,
        "Y_train_z_sum": sum(Y_train.df["z"]),
        "cor_Y1_Y0": np.corrcoef(Y_test.df["y1"], Y_test.df["y0"])[0, 1],
        "cor_Y1_eff": np.corrcoef(Y_test.df["y1"], Y_test.df["eff"])[0, 1],
        "cor_Y0_eff": np.corrcoef(Y_test.df["y0"], Y_test.df["eff"])[0, 1]
    })

    if save_files:
        save_results(record, dataset, cfg["EXP_ID"])

    return record, dataset, model


def run(configs, n_samples=1, num_cpus=1):
    """Execute complete experiment pipeline: generate configs, data, and train models."""
    exp_id = datetime.datetime.now().strftime("%m%d%H%M%S")

    # Generate experiment configurations
    os.mkdir(os.path.join(DIR_SYNTHETIC, exp_id))
    cfgs = generate_configs(configs, n_samples, exp_id=exp_id)

    # Generate synthetic datasets
    os.mkdir(os.path.join(DIR_RESULTS, exp_id))
    for i, row in cfgs.drop_duplicates(subset=["DATA_ID", "SAMPLE_NO"]).iterrows():
        generate_synthetic_with_cfg(row.to_dict(), data_dir=exp_id)

    # Execute model training in parallel
    p_tqdm.p_map(
        run_model,
        [row.to_dict() for i, row in cfgs.iterrows()],
        num_cpus=num_cpus
    )

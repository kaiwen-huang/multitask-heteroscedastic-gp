import collections
import itertools
import os
from functools import lru_cache

from src.data.synthetic import *
from src.utils import DIR_RESULTS, DIR_SYNTHETIC, DATA_COLS, MODEL_COLS
from src.utils.util import filter_df, find_in_df


def reformat_cfgs(cfgs):
    cfgs = cfgs.copy()
    cfgs["get_base_f"] = cfgs["get_base_f"].apply(lambda x: x.__name__)
    cfgs["get_eff_f"] = cfgs["get_eff_f"].apply(lambda x: x.__name__)
    cfgs["get_sig_f"] = cfgs["get_sig_f"].apply(lambda x: x.__name__)
    cfgs["kernel_gen"] = cfgs["kernel_gen"].apply(lambda x: str(x))

    return cfgs


def generate_configs(configs: collections.OrderedDict, n_samples=1, exp_id=None):
    cfgs = [{**dict(zip(configs.keys(), cfg))}
            for cfg_id, cfg in enumerate(itertools.product(*configs.values()))]
    cfgs = pd.DataFrame(cfgs)

    if set(cfgs.columns) != set(DATA_COLS + MODEL_COLS):
        raise AttributeError("please check configs fields,"
                             "they must match DATA_COLS & MODEL_COLS in utils")

    # Assign DATA_ID to unique data configurations
    cfgs_with_data_id = cfgs[DATA_COLS].drop_duplicates()
    cfgs_with_data_id["DATA_ID"] = range(len(cfgs_with_data_id))
    cfgs = cfgs.merge(cfgs_with_data_id, on=DATA_COLS, how="left")

    # Assign MODEL_ID to unique model configurations
    cfgs_with_model_id = cfgs[MODEL_COLS].drop_duplicates()
    cfgs_with_model_id["MODEL_ID"] = range(len(cfgs_with_model_id))
    cfgs = cfgs.merge(cfgs_with_model_id, on=MODEL_COLS, how="left")

    # Set SAMPLE_NO and CFG_ID
    cfgs = cfgs.merge(pd.DataFrame({"SAMPLE_NO": range(n_samples)}), how="cross")
    cfgs["CFG_ID"] = range(cfgs.shape[0])

    if exp_id is not None:
        cfgs["EXP_ID"] = str(exp_id)
        reformat_cfgs(cfgs).to_csv(os.path.join(DIR_SYNTHETIC, f"{exp_id}_cfgs.csv"), index=False)

    return cfgs


def generate_synthetic_with_cfg(cfg: dict, data_dir, save_file=True):
    X_train, Y_train, Var_train = create_exp_data(
        cfg["N_TRAIN"], cfg["X_DIM"],
        cfg["get_base_f"](cfg["base_cof_cov"], cfg["base_cof_var"], cfg["base_cof_mu"]),
        cfg["get_eff_f"](),
        cfg["get_sig_f"](cof_e=cfg["sig_cof_e"]),
        e0_e1_cor=cfg["ERR_COR"])

    X_test, Y_test, Var_test = create_exp_data(
        cfg["N_TEST"], cfg["X_DIM"],
        cfg["get_base_f"](cfg["base_cof_cov"], cfg["base_cof_var"], cfg["base_cof_mu"]),
        cfg["get_eff_f"](),
        cfg["get_sig_f"](cof_e=cfg["sig_cof_e"]),
        e0_e1_cor=cfg["ERR_COR"],
        n_constrain=cfg["N_CONSTRAINT"])

    if save_file:
        f_name = f'{cfg["DATA_ID"]}-{cfg["SAMPLE_NO"]}'

        X_train.to_csv(os.path.join(DIR_SYNTHETIC, data_dir, f"{f_name}_X_train.csv"), index=False)
        Y_train.to_csv(os.path.join(DIR_SYNTHETIC, data_dir, f"{f_name}_Y_train.csv"), index=False)
        Var_train.to_csv(os.path.join(DIR_SYNTHETIC, data_dir, f"{f_name}_Var_train.csv"), index=False)
        X_test.to_csv(os.path.join(DIR_SYNTHETIC, data_dir, f"{f_name}_X_test.csv"), index=False)
        Y_test.to_csv(os.path.join(DIR_SYNTHETIC, data_dir, f"{f_name}_Y_test.csv"), index=False)
        Var_test.to_csv(os.path.join(DIR_SYNTHETIC, data_dir, f"{f_name}_Var_test.csv"), index=False)

    return TreatDataset(X_train, Y_train, Var_train, X_test, Y_test, Var_test)


def import_cfgs(exp_id):
    return pd.read_csv(os.path.join(DIR_SYNTHETIC, f"{exp_id}_cfgs.csv"), dtype={"EXP_ID": str})


def import_cfg(exp_id, cfg_id=None):
    return find_in_df(import_cfgs(exp_id), {"CFG_ID": cfg_id})


def import_records(exp_id, cfg_id=None):
    return pd.read_csv(os.path.join(DIR_RESULTS, f"{exp_id}_record.csv"), dtype={"EXP_ID": str})


def import_record(exp_id, cfg_id=None):
    return find_in_df(import_records(exp_id), {"CFG_ID": cfg_id})


def import_data(exp_id, data_id, sample_no):
    f_name = f'{data_id}-{sample_no}'

    X_train = TreatX(pd.read_csv(os.path.join(DIR_SYNTHETIC, f"{exp_id}", f"{f_name}_X_train.csv")))
    Y_train = TreatY(pd.read_csv(os.path.join(DIR_SYNTHETIC, f"{exp_id}", f"{f_name}_Y_train.csv")))
    Var_train = TreatVar(pd.read_csv(os.path.join(DIR_SYNTHETIC, f"{exp_id}", f"{f_name}_Var_train.csv")))
    X_test = TreatX(pd.read_csv(os.path.join(DIR_SYNTHETIC, f"{exp_id}", f"{f_name}_X_test.csv")))
    Y_test = TreatY(pd.read_csv(os.path.join(DIR_SYNTHETIC, f"{exp_id}", f"{f_name}_Y_test.csv")))
    Var_test = TreatVar(pd.read_csv(os.path.join(DIR_SYNTHETIC, f"{exp_id}", f"{f_name}_Var_test.csv")))

    return TreatDataset(X_train, Y_train, Var_train, X_test, Y_test, Var_test)


def import_pred_data(exp_id, cfg_id):
    cfg = import_cfg(exp_id, cfg_id)
    dataset = import_data(exp_id, cfg["DATA_ID"], cfg["SAMPLE_NO"])

    Y_pred = TreatY(pd.read_csv(os.path.join(DIR_RESULTS, f"{exp_id}", f'{cfg["CFG_ID"]}_Y_pred.csv')))
    Var_pred = TreatVar(pd.read_csv(os.path.join(DIR_RESULTS, f"{exp_id}", f'{cfg["CFG_ID"]}_Var_pred.csv')))
    dataset.set_pred_data(Y_pred, Var_pred)

    return dataset

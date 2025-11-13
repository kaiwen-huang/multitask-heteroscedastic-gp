DIR_SYNTHETIC = "data\\synthetic"
DIR_RESULTS = "data\\results"

# Data configuration columns: configurations with identical values generate the same dataset
DATA_COLS = [
    "N_TRAIN", "N_TEST", "N_CONSTRAINT", "X_DIM", "ERR_COR",
    "base_cof_cov", "base_cof_var", "base_cof_mu", "sig_cof_e",
    "get_base_f", "get_eff_f", "get_sig_f"
]

# Model configuration columns: configurations with identical values can share the same dataset
MODEL_COLS = [
    "model_type", "N_INDUCING_POINTS", "iv_type",
    "kernel_gen", "OPT_ITER", "OPT_ITER_RATIO", "OPT_TOL"
]

import seaborn as sns

COLORS = sns.color_palette()

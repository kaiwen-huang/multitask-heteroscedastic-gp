import collections
import itertools
import datetime

from src.models.kernel import SI, LC
from src.run_script import *
from src.utils.functions import *


if __name__ == "__main__":
    N_SAMPLES = 30

    configs = collections.OrderedDict([
        # Data configuration
        ("N_TRAIN", [
            # 500,
            200
        ]),
        ("N_INDUCING_POINTS", [20]),
        ("N_TEST", [100]),
        ("N_CONSTRAINT", [50]),
        ("X_DIM", [20]),
        ("base_cof_cov", [
            2,
            1,
            -1,
            -2
        ]),
        ("base_cof_var", [
            0,
            3
        ]),
        ("base_cof_mu", [
            # -2.5,
            -3,
            # -3.5
        ]),
        ("sig_cof_e", [
            # 2,
            # 3,
            4,
            # 6
        ]),
        ("get_base_f", [
            BaseEffFunction.get_base_f
        ]),
        ("get_eff_f", [
            BaseEffFunction.get_eff_f
        ]),
        ("get_sig_f", [
            SigFunction.get_square
        ]),
        ("ERR_COR", [
            0.0
        ]),

        # Model
        ("model_type", [
            "SVGP",
            # "WeightedElboSVGP",
            "RandomForest",
            "CausalForest"
        ]),
        ("kernel_gen", [
            # SI(n_out=4),
            # LC(n_out=4, n_ker=4, w_bound=W_a_2n),
            # LC(n_out=4, n_ker=4, w_bound=W_b_2n),
            LC(n_out=4, n_ker=4, w_bound=W_6n),
        ]),
        ("iv_type", [
            "SharedIndependentInducingVariables",
        ]),
        ("OPT_ITER", [
            1000
        ]),
        ("OPT_ITER_RATIO", [
            # 0.0,
            0.3,
            # 0.5
        ]),
        ("OPT_TOL", [
            None
        ])
    ])

    # Execute experiments with specified configurations
    run(configs, n_samples=N_SAMPLES, num_cpus=3)

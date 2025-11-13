import time

from src.data.experiment import import_record, import_cfgs, import_pred_data
from src.results.plot import plot_results
from src.utils.util import filter_df


if __name__ == '__main__':
    EXP_ID = "0822223633"

    _cfgs = import_cfgs(EXP_ID)
    cfgs = filter_df(_cfgs, {
        "N_TRAIN": [200],
        "base_cof_cov": [-2],
        "base_cof_var": [0],
        "base_cof_mu": [-3.5],
        "kernel_type": [
            "SeparateIndependent",
            "LinearCoregionalization-L4"
        ]
    })

    for i, cfg in cfgs.iterrows():
        dataset = import_pred_data(cfg["EXP_ID"], cfg["CFG_ID"])
        record = import_record(cfg["EXP_ID"], cfg["CFG_ID"])

        plot_results(record, dataset, cfg)
        time.sleep(1)

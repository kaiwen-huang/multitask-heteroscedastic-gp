# %%
import os
import pandas as pd

from src.utils import DIR_RESULTS

EXP_ID = "1124102116"
# %%
if __name__ == "__main__":
    result_names = os.listdir(DIR_RESULTS)
    results_to_process = [
        name for name in result_names
        if os.path.isdir(os.path.join(DIR_RESULTS, name))
        and name == EXP_ID
    ]

    for exp_id in results_to_process:
        dir_name = os.path.join(DIR_RESULTS, exp_id)

        # 讀各個 record 合在一起
        f_names = os.listdir(dir_name)
        record_names = [f for f in f_names if f.endswith("record.csv")]
        all_record = pd.DataFrame(columns=[])

        for record_name in record_names:
            all_record = pd.concat([
                all_record,
                pd.read_csv(os.path.join(dir_name, record_name)),
            ], ignore_index=True)

        all_record.to_csv(os.path.join(DIR_RESULTS, f"{exp_id}_record.csv"), index=False)
        # os.rename(dir_name, f"{dir_name}_proc")

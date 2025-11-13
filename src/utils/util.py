import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.preprocessing import MinMaxScaler


def norm_cvar(ap=0.05, mu=0, sig=1):
    # https://en.wikipedia.org/wiki/Expected_shortfall#Normal_distribution
    return mu - sig * (stats.norm.pdf(stats.norm.ppf(ap)) / ap)


def plot_interval(x, mu, sig, color):
    plt.plot(x, mu, color=color, lw=2)
    plt.fill_between(
        x[:, 0],
        mu - 2 * sig,
        mu + 2 * sig,
        color=color,
        alpha=0.4,
    )


def minmax(x, range=(0, 1)):
    _x = np.array(x).reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=range)
    scaler.fit(_x)
    return scaler.transform(_x).ravel()


def cf_matrix(actual, predicted, rowname="Actual", colname="Predicted",
              percentage=False):
    cf_matrix = pd.crosstab(actual, predicted,
                            rownames=[rowname], colnames=[colname])
    if percentage is True:
        cf_matrix /= cf_matrix.sum().sum()
    return cf_matrix


def tf_setup(use_gpu=True):
    import os

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = "3"

    import logging
    import tensorflow as tf

    logger = tf.get_logger()
    logger.setLevel(logging.ERROR)

    if use_gpu:
        tf.config.experimental.set_memory_growth(
            tf.config.experimental.get_visible_devices("GPU")[0], True)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def filter_df(df: pd.DataFrame, filters: dict):
    """
    :param df:
    :param filters: {col1: ["A", "B"], col2: ["C"]}
    :return:
    """
    _df = df.copy()
    for col, vals in filters.items():
        if not isinstance(vals, list):
            vals = [vals]

        _df = _df[_df[col].isin(vals)]

    return _df


def find_in_df(df, filters):
    results = filter_df(df, filters)

    if results.empty:
        raise AttributeError("Record not found!")

    if len(results) > 1:
        raise AttributeError("Found more than 1 Record!")

    return results.iloc[0]


def list_configs(configs: dict):
    return [{**dict(zip(configs.keys(), cfg))}
            for cfg_id, cfg in enumerate(itertools.product(*configs.values()))]


def add_prefix(d: dict, prefix=""):
    return {f"{prefix}{k}": v for k, v in d.items()}


import matplotlib.patheffects as path_effects


def add_median_labels(ax, fmt='.2f'):
    lines = ax.get_lines()
    boxes = [c for c in ax.get_children() if type(c).__name__ == 'PathPatch']
    lines_per_box = int(len(lines) / len(boxes))
    for median in lines[4:len(lines):lines_per_box]:
        x, y = (data.mean() for data in median.get_data())
        # choose value depending on horizontal or vertical plot orientation
        value = x if (median.get_xdata()[1] - median.get_xdata()[0]) == 0 else y
        text = ax.text(x, y, f'{value:{fmt}}', ha='center', va='center',
                       fontweight='bold',
                       color='white'
                       )
        # create median-colored border around white text for contrast
        text.set_path_effects([
            path_effects.Stroke(linewidth=1, foreground=median.get_color()),
            path_effects.Normal(),
        ])

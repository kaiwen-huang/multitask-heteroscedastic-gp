import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.data.synthetic import TreatY
from src.utils import COLORS


def plot_results(record, dataset, cfg):
    X_train, Y_train, Var_train, X_test, Y_test, Var_test, Y_pred, Var_pred = dataset.get_data_with_pred()

    fig, ax = plt.subplots(figsize=(12, 8))
    X = Y_test.df["y0"]

    plot_args = {
        "s": 60,
        "linewidth": 1,
        # "alpha": 0.9,
    }

    sns.scatterplot(ax=ax, x=X, y=Y_test.df["y0"], marker=(4, 1), ec=COLORS[0], fc="none", **plot_args)
    sns.scatterplot(ax=ax, x=X, y=Y_test.df["y1"], marker=(4, 1), ec=COLORS[0], fc=COLORS[0], **plot_args)
    sns.scatterplot(ax=ax, x=X, y=Y_pred.df["y0"], marker=(4, 1), ec=COLORS[1], fc="none", **plot_args)
    sns.scatterplot(ax=ax, x=X, y=Y_pred.df["y1"], marker=(4, 1), ec=COLORS[1], fc=COLORS[1], **plot_args)

    plt.legend(handles=[
        Line2D([0], [0], marker=(4, 1), color="w", markeredgecolor=COLORS[0], label='Y_test: y0', markersize=15,
               markerfacecolor="none"),
        Line2D([0], [0], marker=(4, 1), color="w", markerfacecolor=COLORS[0], label='Y_test: y1', markersize=15),
        Line2D([0], [0], marker=(4, 1), color="w", markeredgecolor=COLORS[1], label='Y_pred: y0', markersize=15,
               markerfacecolor="none"),
        Line2D([0], [0], marker=(4, 1), color="w", markerfacecolor=COLORS[1], label='Y_pred: y1', markersize=15),
    ])

    y0y1_arrays = np.array([Y_test.df["y0"], Y_pred.df["y0"], Y_test.df["y1"], Y_pred.df["y1"]])

    ax.vlines(
        x=X,
        ymin=y0y1_arrays.min(axis=0),
        ymax=y0y1_arrays.max(axis=0),
        linestyle="--", linewidth=0.5, color=COLORS[0], alpha=0.5, zorder=0)

    plt.title(f'm{cfg["MODEL_ID"]}_d{cfg["DATA_ID"]}_s{cfg["SAMPLE_NO"]}_{cfg["kernel_gen"]} acc:{record["scorer-Mean"]}')
    plt.show()


def plot_Y_pred(Y_test: TreatY, Y_pred: TreatY):
    fig, ax = plt.subplots(figsize=(12, 8))
    X = Y_test.df["y0"]

    plot_args = {
        "s": 60,
        "linewidth": 1,
        # "alpha": 0.9,
    }

    sns.scatterplot(ax=ax, x=X, y=Y_test.df["y0"], marker=(4, 1), ec=COLORS[0], fc="none", **plot_args)
    sns.scatterplot(ax=ax, x=X, y=Y_test.df["y1"], marker=(4, 1), ec=COLORS[0], fc=COLORS[0], **plot_args)
    sns.scatterplot(ax=ax, x=X, y=Y_pred.df["y0"], marker=(4, 1), ec=COLORS[1], fc="none", **plot_args)
    sns.scatterplot(ax=ax, x=X, y=Y_pred.df["y1"], marker=(4, 1), ec=COLORS[1], fc=COLORS[1], **plot_args)

    plt.legend(handles=[
        Line2D([0], [0], marker=(4, 1), color="w", markeredgecolor=COLORS[0], label='Y_test: y0', markersize=15,
               markerfacecolor="none"),
        Line2D([0], [0], marker=(4, 1), color="w", markerfacecolor=COLORS[0], label='Y_test: y1', markersize=15),
        Line2D([0], [0], marker=(4, 1), color="w", markeredgecolor=COLORS[1], label='Y_pred: y0', markersize=15,
               markerfacecolor="none"),
        Line2D([0], [0], marker=(4, 1), color="w", markerfacecolor=COLORS[1], label='Y_pred: y1', markersize=15),
    ])

    y0y1_arrays = np.array([Y_test.df["y0"], Y_pred.df["y0"], Y_test.df["y1"], Y_pred.df["y1"]])

    ax.vlines(
        x=X,
        ymin=y0y1_arrays.min(axis=0),
        ymax=y0y1_arrays.max(axis=0),
        linestyle="--", linewidth=0.5, color=COLORS[0], alpha=0.5, zorder=0)

    plt.show()

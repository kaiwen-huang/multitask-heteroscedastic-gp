import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.utils.util import norm_cvar
from src.utils.normal import Binormal


class TreatData:
    def __init__(self, df=None):
        self.df = df

    def to_record(self) -> dict:
        return dict(self.df.mean())

    def to_csv(self, *args, **kwargs):
        self.df.to_csv(*args, **kwargs)


class TreatX(TreatData):
    """
    must have columns: x0, x1, ..., xn
    """

    def setup(self, N, D):
        """
        :param n: 樣本數量
        :param d: 樣本維度
        """
        X = [np.random.normal(0, 1, size=N) if col % 2 == 0 else
             np.random.binomial(1, 0.5, size=N) for col in range(D)]

        self.df = pd.DataFrame(X).T


class TreatY(TreatData):
    """
    must have columns: y0, sig0, y1, sig1, eff_mu, eff_sig
    may have columns: base, eff, p(z), z, y, e0, e1, y0_e, y1_e
    """

    def setup(self, X: TreatX, base_f, eff_f, sig_f, e0_e1_cor):
        """
        :param X: 樣本資料
        :param base_f
        :param eff_f
        :param sig_f
        """
        X = X.df
        Y = pd.DataFrame()
        Y["base"], Y["eff"] = base_f(X), eff_f(X)
        Y["y0"], Y["y1"] = Y["base"], Y["base"] + Y["eff"]

        # create z observations
        Y["p(z)"] = np.exp(Y["y0"]) / (1 + np.exp(Y["y0"]))
        Y["z"] = np.zeros(Y.shape[0])
        Y["z"] = (np.random.rand(Y.shape[0]) <= Y["p(z)"]).astype(int)

        # while not (0 < Y["z"].sum() < Y.shape[0]):  # 至少要有一個 z=0, z=1
        #     Y["z"] = (np.random.rand(Y.shape[0]) <= Y["p(z)"]).astype(int)

        # create y observations
        Y["sig0"] = sig_f(Y["base"], Y["eff"], treated=0)
        Y["sig1"] = sig_f(Y["base"], Y["eff"], treated=1)

        # sampling errors
        Y["e0_e1_cor"] = e0_e1_cor

        def generate_sample(row):
            mu = [row["y0"], row["y1"]]
            sig = [row["sig0"], row["sig1"]]
            binormal = Binormal(mu, sig, e0_e1_cor)

            return pd.Series(binormal.sample()[0])

        if e0_e1_cor == 0.0:  # fast code
            Y["e0"] = np.random.normal(0, 1, size=Y.shape[0]) * Y["sig0"]
            Y["e1"] = np.random.normal(0, 1, size=Y.shape[0]) * Y["sig1"]
            Y["y0_e"], Y["y1_e"] = Y["y0"] + Y["e0"], Y["y1"] + Y["e1"]
        else:
            Y[["y0_e", "y1_e"]] = Y.apply(generate_sample, axis=1)
            Y["e0"] = Y["y0_e"] - Y["y0"]
            Y["e1"] = Y["y1_e"] - Y["y1"]

        Y["y"] = [row["y{}_e".format(int(row["z"]))] for i, row in Y.iterrows()]

        # create effect dist
        Y["eff_mu"] = Y["y1"] - Y["y0"]
        Y["eff_sig"] = np.sqrt(Y["sig1"] ** 2 + Y["sig0"] ** 2
                               - 2 * Y["sig1"] * Y["sig0"] * e0_e1_cor)
        self.df = Y

    def get_y0e_y1e_dist(self):
        return Binormal.create_from_samples(self.df[["y0_e", "y1_e"]].values)


class TreatVar(TreatData):
    """
    must have columns: eff_mu, eff_sig, Mean, CVaR50, ...
    may have columns: Mean_choice, CVaR50_Choice, ...
    """
    VAR_COLS = ("Mean", "CVaR50", "CVaR25", "CVaR10")

    def setup(self, mu, sig, var_cols=VAR_COLS, n_constrain=None):
        var = {"mu": mu, "sig": sig}

        # create var
        for col in var_cols:
            if "Mean" in col:
                var.update({col: mu})
            elif "CVaR" in col:
                ap = float(col.split("CVaR")[-1]) / 100
                var.update({col: norm_cvar(ap, mu, sig)})

        var = pd.DataFrame(var)

        # create choices
        if n_constrain is not None:
            for col in var_cols:
                best_i = var.sort_values(
                    col, ascending=False).head(n_constrain).index
                var[col + "_choice"] = 0
                var.loc[best_i, col + "_choice"] = 1

        self.df = var

    def plot(self):
        var = self.df.sort_values(by="mu")
        x = var["mu"]
        lower = var["mu"] - 1.96 * var["sig"]
        upper = var["mu"] + 1.96 * var["sig"]

        plt.plot(x, var["sig"], color="C2")
        plt.plot(x, lower, "--", color="C0")
        plt.plot(x, upper, "--", color="C0")
        plt.fill_between(x, lower, upper, color="C0", alpha=0.1)

        Y_choice = pd.DataFrame(columns=["mu", "choice", "criteria", "value"])

        for col in self.VAR_COLS:
            Y_choice = pd.concat([
                Y_choice,
                var[["mu", col, f"{col}_choice"]].rename(columns={f"{col}_choice": "choice"}).melt(
                    id_vars=["mu", "choice"],
                    var_name="criteria",
                    value_name="value"
                )
            ], ignore_index=True)

        sns.scatterplot(data=Y_choice, x="mu", y="value", style="criteria", hue="choice")
        plt.show()


class TreatDataset:
    def __init__(self, X_train, Y_train, Var_train, X_test, Y_test, Var_test):
        self.X_train = X_train
        self.Y_train = Y_train
        self.Var_train = Var_train
        self.X_test = X_test
        self.Y_test = Y_test
        self.Var_test = Var_test

    def set_pred_data(self, Y_pred, Var_pred):
        self.Y_pred = Y_pred
        self.Var_pred = Var_pred

    def get_pred_data(self):
        return self.Y_pred, self.Var_pred

    def get_data(self):
        return self.X_train, self.Y_train, self.Var_train, self.X_test, self.Y_test, self.Var_test

    def get_data_with_pred(self):
        """
        X_train, Y_train, Var_train, X_test, Y_test, Var_test, Y_pred, Var_pred = dataset.get_data_with_pred()
        """
        return self.X_train, self.Y_train, self.Var_train, self.X_test, self.Y_test, self.Var_test, self.Y_pred, self.Var_pred


def create_exp_data(n_train, d, base_f, eff_f, sig_f, n_constrain=None, e0_e1_cor=0.0):
    # create X
    X = TreatX()
    X.setup(n_train, d)

    # create Y
    Y = TreatY()
    Y.setup(X, base_f, eff_f, sig_f, e0_e1_cor)

    # create Var
    Var = TreatVar()
    Var.setup(Y.df["eff_mu"], Y.df["eff_sig"], n_constrain=n_constrain)

    return X, Y, Var


def plot_pred(Y_test: TreatY, Y_pred: TreatY):
    sns.scatterplot(x=Y_test.df["y"], y=Y_test.df["y0"], marker="o")
    sns.scatterplot(x=Y_test.df["y"], y=Y_test.df["y1"], marker="o")
    sns.scatterplot(x=Y_test.df["y"], y=Y_pred.df["y0"], marker="X")
    sns.scatterplot(x=Y_test.df["y"], y=Y_pred.df["y1"], marker="X")
    plt.show()

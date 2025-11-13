from src.data.synthetic import TreatVar, TreatY
from src.utils.util import cf_matrix


class Scorer:
    def __init__(self, Y_test: TreatY, Var_test: TreatVar, Y_pred: TreatY, Var_pred: TreatVar):
        self.Y_test = Y_test
        self.Var_test = Var_test
        self.Y_pred = Y_pred
        self.Var_pred = Var_pred

    def get_y0_mse(self):
        return (self.Y_test.df["y0"] - self.Y_pred.df["y0"]).mean()

    def get_y1_mse(self):
        return (self.Y_test.df["y1"] - self.Y_pred.df["y1"]).mean()

    def get_var_acc(self, var_cols=TreatVar.VAR_COLS) -> dict:
        """
        :return: {Mean: 0.9, CVaR: 0.55, ...}
        """
        acc = {}
        for var_col in var_cols:
            choice_col = var_col + "_choice"
            m = cf_matrix(self.Var_test.df[choice_col], self.Var_pred.df[choice_col], percentage=True)
            acc.update({var_col: m.loc[1, 1] + m.loc[0, 0]})

        return acc

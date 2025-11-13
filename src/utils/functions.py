import numpy as np
import tensorflow as tf

from src.utils.util import minmax


class BaseEffFunction:
    # eff var 原本就比 base 大約 3 倍
    eff = lambda x: 2 * (x[0] + x[1] + x[2] + x[3]) + (x[8] > 1).astype(int)
    base_to_cov = lambda x: x[0] + x[1] - 0.5  # ~= 0.5
    base_to_var = lambda x: x[10] + x[11] - 0.5  # ~= 0.5

    @staticmethod
    def get_base_f(cof_cov=1, cof_var=1, cof_mu=0):
        return lambda x: (cof_cov * BaseEffFunction.base_to_cov(x) +
                          cof_var * BaseEffFunction.base_to_var(x) +
                          cof_mu)

    @staticmethod
    def get_eff_f(cof_cov=1, cof_mu=0):
        return lambda x: cof_cov * BaseEffFunction.eff(x) + cof_mu


class SigFunction:
    COF04 = 3  # for 2023/11/10 test
    # 4 / np.sqrt(2)  # *1.414 = 0~4
    MINMAX_RANGE = (1e-6, 1)

    # eff_mu 跟 eff_sig 的"形狀"與"大小"都會影響 CVaR 決策是否會不同
    # 要使 eff_mu 跟 eff_sig scale 差不多，使 CVaR 決策不同

    @staticmethod
    def get_const(cof_e=COF04, power=None):
        return lambda base, eff, treated=0: cof_e * 1

    @staticmethod
    def get_linear(cof_e=COF04, power=None):
        return lambda base, eff, treated=0: cof_e * minmax(eff, range=SigFunction.MINMAX_RANGE)  # g1(x)

    @staticmethod
    def get_square(cof_e=COF04, power=2):
        return lambda base, eff, treated=0: cof_e * np.power(minmax(eff, range=SigFunction.MINMAX_RANGE),
                                                             power)  # g2(x)

    @staticmethod
    def get_sqrt(cof_e=COF04, power=0.5):
        return lambda base, eff, treated=0: cof_e * np.power(minmax(eff, range=SigFunction.MINMAX_RANGE),
                                                             power)  # g3(x)


def predict_f(model, X):
    mean, var = model.predict_f(X)
    mean = mean.numpy().squeeze()
    std = tf.sqrt(var).numpy().squeeze()
    return mean, std


def predict_y(model, X):
    mean, var = model.predict_y(X)
    mean = mean.numpy().squeeze()
    std = tf.sqrt(var).numpy().squeeze()
    return mean, std


def replace_W(w):
    dct = {
        "N": (None, None),  # Not Restricted
        "R": (-1, 1),  # Restricted
        "0": (0, 0),
        "1": (1, 1)
    }

    return [dct.get(elem) for elem in w]


W_0 = replace_W([
    "1", "0", "0", "0",
    "0", "1", "0", "0",
    "0", "0", "1", "0",
    "0", "0", "0", "1",
])
W_a_2r = replace_W([
    "1", "0", "R", "0",
    "0", "1", "0", "0",
    "R", "0", "1", "0",
    "0", "0", "0", "1",
])
W_a_2n = replace_W([
    "1", "0", "N", "0",
    "0", "1", "0", "0",
    "N", "0", "1", "0",
    "0", "0", "0", "1",
])
W_b_2r = replace_W([
    "1", "0", "0", "0",
    "R", "1", "0", "0",
    "0", "0", "1", "0",
    "0", "0", "R", "1",
])
W_b_2n = replace_W([
    "1", "0", "0", "0",
    "N", "1", "0", "0",
    "0", "0", "1", "0",
    "0", "0", "N", "1",
])
W_6r = replace_W([
    "1", "R", "R", "0",
    "R", "1", "0", "0",
    "R", "0", "1", "R",
    "0", "0", "R", "1",
])
W_6n = replace_W([
    "1", "N", "N", "0",
    "N", "1", "0", "0",
    "N", "0", "1", "N",
    "0", "0", "N", "1",
])
W_10n = replace_W([
    "N", "N", "N", "0",
    "N", "N", "0", "0",
    "N", "0", "N", "N",
    "0", "0", "N", "N",
])


def get_W_name(w):
    names = [
        (W_0, "W_0"),
        (W_a_2r, "W_a_2r"),
        (W_a_2n, "W_a_2n"),
        (W_b_2r, "W_b_2r"),
        (W_b_2n, "W_b_2n"),
        (W_6r, "W_6r"),
        (W_6n, "W_6n"),
        (W_10n, "W_10n")
    ]
    for _w, name in names:
        if _w == w:
            return name

    return None

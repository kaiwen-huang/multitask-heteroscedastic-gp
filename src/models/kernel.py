import numpy as np

from gpflow.kernels import SeparateIndependent, LinearCoregionalization, SquaredExponential, SharedIndependent
from gpflow.utilities import parameter_dict

from src.utils.functions import get_W_name
from src.utils.util import add_prefix


class KernelGen:
    """
    儲存 kernel 的設置；
    使用 get_kernel 取得新建的 gpflow kernel
    """
    def __init__(self):
        self.n_out = None
        self.n_ker = None
        self.ard_dim = None
        self.w_bound = None

    def __str__(self):
        return f"{self.__class__.__name__}" \
               f"-o{self.n_out if self.n_out else ''}" \
               f"-a{self.ard_dim if self.ard_dim else ''}" \
               f"-k{self.n_ker if self.n_ker else ''}" \
               f"-w{get_W_name(self.w_bound) if self.w_bound else ''}"

    def get_kernel(self):
        raise NotImplementedError()

    def to_record(self):
        raise NotImplementedError()


class SharedI(KernelGen):
    def __init__(self, n_out=1, ard_dim=None):
        super().__init__()
        self.n_out = n_out
        self.ard_dim = ard_dim

    def get_kernel(self):
        return SharedIndependent(
            SquaredExponential(lengthscales=[1.0] * self.ard_dim if self.ard_dim else 1.0),
            output_dim=self.n_out
        )

    def to_record(self):
        return {
            "name": self.__class__.__name__,
            "n_out": self.n_out,
            "ard_dim": self.ard_dim
        }


class SI(KernelGen):
    def __init__(self, n_out=1, ard_dim=None):
        super().__init__()
        self.n_out = n_out
        self.ard_dim = ard_dim

    def get_kernel(self):
        return SeparateIndependent(
            [SquaredExponential(lengthscales=[1.0] * self.ard_dim if self.ard_dim else 1.0)
             for _ in range(self.n_out)]
        )

    def to_record(self, prefix="kernel-"):
        return {
            "name": self.__class__.__name__,
            "n_out": self.n_out,
            "ard_dim": self.ard_dim
        }


class LC(KernelGen):
    def __init__(self, n_out=1, n_ker=1, w_bound=None, ard_dim=None):
        super().__init__()
        self.n_out = n_out  # outputs num
        self.n_ker = n_ker  # latent kernels num
        self.w_bound = w_bound
        self.ard_dim = ard_dim

    def get_kernel(self):
        return LinearCoregionalization(
            [SquaredExponential(lengthscales=[1.0] * self.ard_dim if self.ard_dim else 1.0)
             for _ in range(self.n_out)],
            W=np.identity(self.n_out)[:self.n_out, :self.n_ker]
        )

    def to_record(self):
        return {
            "name": self.__class__.__name__,
            "n_out": self.n_out,
            "n_ker": self.n_ker,
            "w_bound": self.w_bound,
            "w_bound_name": get_W_name(self.w_bound),
            "ard_dim": self.ard_dim
        }


def get_kernel_record(kernel):
    kernel_record = dict()

    for k, v in parameter_dict(kernel).items():
        kernel_record[k] = v.numpy()
        kernel_record[f"{k}-tr"] = v.transform(v.numpy()).numpy()

    if hasattr(kernel, "W"):
        for (i, j), value in np.ndenumerate(kernel.W):
            kernel_record[f"W{i}{j}"] = value

    return kernel_record

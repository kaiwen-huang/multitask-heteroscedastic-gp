import os
import time

import gpflow
from gpflow.monitor import Monitor, MonitorTaskGroup

from src.models import TreatmentEffectModel
from src.models.kernel import get_kernel_record, KernelGen, LC
from src.utils.util import add_prefix

# Fix for OpenMP duplicate library initialization on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import tensorflow_probability as tfp

from gpflow.inducing_variables import SharedIndependentInducingVariables, InducingPoints, \
    SeparateIndependentInducingVariables
from gpflow.kernels import SharedIndependent, SquaredExponential, SeparateIndependent, LinearCoregionalization
from gpflow.likelihoods import HeteroskedasticTFPConditional
from gpflow.models import SVGP
from gpflow.optimizers import Scipy
from gpflow.utilities import print_summary, parameter_dict

from src.models.likelihood import CustomSwitchedLikelihood, WeightedElboSVGP
from src.data.synthetic import TreatY


class MHGP(TreatmentEffectModel):
    """Multitask Heteroscedastic Gaussian Process for treatment effect estimation."""
    
    def __init__(self, np_X, np_Y,
                 model_type="MHGP",
                 num_inducing_points=50,
                 iv_type="SharedIndependentInducingVariables",
                 kernel_gen: KernelGen = None
                 ):
        """
        Initialize MHGP model.
        
        Args:
            np_X: Input features as numpy array [[x11, x12, ...], [x21, x22, ...], ...]
            np_Y: Target labels as numpy array [[y1, z1], [y2, z2], ...] (multitask format)
            model_type: Type of model ("MHGP", "SVGP", or "WeightedElboSVGP")
            num_inducing_points: Number of inducing points for sparse approximation
            iv_type: Type of inducing variables to use
            kernel_gen: Kernel generator instance for multitask kernels
        """
        # Initialize data
        self.X = np_X
        self.Y = np_Y

        self.num_inducing_points = num_inducing_points
        self.iv_type = iv_type
        self.init_inducing_points()

        # Initialize kernel
        self.kernel_gen = kernel_gen
        self.kernel = kernel_gen.get_kernel()
        self.init_likelihood()

        # Initialize model
        self.model_type = model_type
        self.init_model()

    def init_inducing_points(self):
        self.Z = self.X[:self.num_inducing_points]

        if self.iv_type == "SharedIndependentInducingVariables":
            self.inducing_variable = SharedIndependentInducingVariables(InducingPoints(self.Z))

    def init_likelihood(self):
        self.lik1 = HeteroskedasticTFPConditional(
            distribution_class=tfp.distributions.Normal,
            scale_transform=tfp.bijectors.Exp(),
        )
        self.lik2 = HeteroskedasticTFPConditional(
            distribution_class=tfp.distributions.Normal,
            scale_transform=tfp.bijectors.Exp(),
        )
        self.likelihood = CustomSwitchedLikelihood([self.lik1, self.lik2])

    def init_model(self):
        if self.model_type == "SVGP":
            self.model = SVGP(
                kernel=self.kernel,
                likelihood=self.likelihood,
                inducing_variable=self.inducing_variable,
                num_latent_gps=self.kernel.num_latent_gps,
            )

        if self.model_type == "WeightedElboSVGP":
            self.model = WeightedElboSVGP(
                kernel=self.kernel,
                likelihood=self.likelihood,
                inducing_variable=self.inducing_variable,
                num_latent_gps=self.kernel.num_latent_gps,
            )

    def get_bounds(self):
        bounds = [(None, None)] * len(Scipy.pack_tensors(self.model.trainable_variables))

        if isinstance(self.kernel_gen, LC):
            v_lens = [len(tf.reshape(v, (-1,))) for v in self.model.trainable_variables]
            start_i = sum(v_lens[:np.where(np.array(v_lens) == len(self.kernel_gen.w_bound))[0][0]])
            bounds[start_i: start_i + len(self.kernel_gen.w_bound)] = self.kernel_gen.w_bound

        return bounds

    def optimize(self, max_iter=2000, iter_ratio=0.5, tol=1e-5, show_progress=False, bounds=None):
        start_time = time.time()

        monitor = (
            Monitor(MonitorTaskGroup(
                [lambda i: print(f"i={i} {time.time() - start_time:.1f}s, ", end="")],
                period=max_iter // 10 if show_progress else None))
            if show_progress else None
        )

        if hasattr(self.model.kernel, "W"):
            # LinearCoregionalization
            gpflow.set_trainable(self.model.kernel.W, False)

            optlog_1 =  Scipy().minimize(
                self.model.training_loss_closure((self.X, self.Y)),
                self.model.trainable_variables,
                options={
                    "maxiter": max_iter * iter_ratio,
                },
                tol=tol,
                method="L-BFGS-B",
                step_callback=monitor
            )

            gpflow.set_trainable(self.model.kernel.W, True)

            optlog_2 = Scipy().minimize(
                self.model.training_loss_closure((self.X, self.Y)),
                self.model.trainable_variables,
                options={
                    "maxiter": max_iter * iter_ratio,
                },
                tol=tol,
                method="L-BFGS-B",
                step_callback=monitor,
                bounds=bounds
            )
        else:
            # SeparateIndependent
            optlog_1 = dict()
            optlog_2 = Scipy().minimize(
                self.model.training_loss_closure((self.X, self.Y)),
                self.model.trainable_variables,
                options={
                    "maxiter": max_iter,
                },
                tol=tol,
                method="L-BFGS-B",
                step_callback=monitor
            )

        return optlog_1, optlog_2

    def get_loss(self):
        return self.model.training_loss((self.X, self.Y)).numpy()

    def predict(self, np_X) -> TreatY:
        """
        :param np_X: numpy array [[x11, x12, ...], [x21, x22, ...], ...]
        """
        result, _ = self.model.predict_f(np_X)

        Y = pd.DataFrame()
        Y["y0"] = result[..., 0]
        Y["sig0"] = tfp.bijectors.Exp()(result[..., 1])
        Y["y1"] = result[..., 2]
        Y["sig1"] = tfp.bijectors.Exp()(result[..., 3])
        Y["eff_mu"] = Y["y1"] - Y["y0"]
        Y["eff_sig"] = np.sqrt(Y["sig1"] ** 2 + Y["sig0"] ** 2)

        return TreatY(Y)

    def get_y0_y1_elbo(self, X, Y, weightedElbo=False) -> dict:
        svgp = self.model

        kl = svgp.prior_kl()
        f_mean, f_var = svgp.predict_f(X, full_cov=False, full_output_cov=False)
        var_exp = self.likelihood.variational_expectations(f_mean, f_var, Y)
        if svgp.num_data is not None:
            num_data = tf.cast(svgp.num_data, kl.dtype)
            minibatch_size = tf.cast(tf.shape(X)[0], kl.dtype)
            scale = num_data / minibatch_size
        else:
            scale = tf.cast(1.0, kl.dtype)

        z1_ratio = tf.math.reduce_mean(Y[..., -1]) if weightedElbo else 1.0
        z0_ratio = 1 - z1_ratio if weightedElbo else 1.0

        var_exp_y0 = tf.reduce_sum(tf.math.multiply(var_exp, (1 - Y[..., -1])) * (1 / z0_ratio))
        var_exp_y1 = tf.reduce_sum(tf.math.multiply(var_exp, Y[..., -1]) * (1 / z1_ratio))

        # FIXME: 直接算 elbo 出來
        return {
            "var_exp_y0": var_exp_y0,
            "var_exp_y1": var_exp_y1,
            "scale": scale,
            "kl": kl
        }

    def print_summary(self):
        print_summary(self.model)

    def plot_W(self):
        plt.imshow(self.model.kernel.W.numpy())
        plt.colorbar()
        plt.show()

    def plot_B(self):
        raise NotImplementedError

        # W = np.matrix(self.model.kernel.W.numpy())
        # for i in range(W.shape[1]):
        #     B = np.dot(W[:, i], W[:, i].T)
        #     plt.imshow(B)
        #     plt.colorbar()
        #     plt.title(f"kernels[{i}]")
        #     plt.show()

    def to_record(self) -> dict:
        return {
            **add_prefix(self.kernel_gen.to_record(), "kernel_gen-"),
            **add_prefix(get_kernel_record(self.model.kernel), "kernel-")
        }

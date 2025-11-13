from typing import Iterable, Any, Sequence

import tensorflow as tf

from gpflow.base import TensorType
from gpflow.likelihoods import SwitchedLikelihood, QuadratureLikelihood
from gpflow.models import SVGP


class CustomSwitchedLikelihood(SwitchedLikelihood):
    def __init__(self, likelihood_list: Iterable[QuadratureLikelihood], **kwargs: Any) -> None:
        super().__init__(likelihood_list, **kwargs)

    def _check_last_dims_valid(self, F: TensorType, Y: TensorType) -> None:
        pass

    def _partition_and_stitch(self, args: Sequence[TensorType], func_name: str) -> tf.Tensor:
        # get the index from Y
        args_list = list(args)
        Y = args_list[-1]
        ind = Y[..., -1]
        ind = tf.cast(ind, tf.int32)
        Y = Y[..., :-1]
        args_list[-1] = Y

        # split up the arguments into chunks corresponding to the relevant likelihoods
        args_chunks = list(zip(*[tf.dynamic_partition(X, ind, len(self.likelihoods)) for X in args_list]))

        args_chunks[0] = tuple(F[..., :2] for F in args_chunks[0][:-1]) + (args_chunks[0][-1],)
        args_chunks[1] = tuple(F[..., 2:] for F in args_chunks[1][:-1]) + (args_chunks[1][-1],)

        # apply the likelihood-function to each section of the utils
        funcs = [getattr(lik, func_name) for lik in self.likelihoods]
        results = [f(*args_i) for f, args_i in zip(funcs, args_chunks)]

        # stitch the results back together
        partitions = tf.dynamic_partition(tf.range(0, tf.size(ind)), ind, len(self.likelihoods))
        results = tf.dynamic_stitch(partitions, results)

        return results


class WeightedElboSVGP(SVGP):
    def elbo(self, data) -> tf.Tensor:
        """
        This gives a variational bound (the evidence lower bound or ELBO) on
        the log marginal likelihood of the model.
        """
        X, Y = data
        kl = self.prior_kl()
        f_mean, f_var = self.predict_f(X, full_cov=False, full_output_cov=False)
        var_exp = self.likelihood.variational_expectations(f_mean, f_var, Y)
        if self.num_data is not None:
            num_data = tf.cast(self.num_data, kl.dtype)
            minibatch_size = tf.cast(tf.shape(X)[0], kl.dtype)
            scale = num_data / minibatch_size
        else:
            scale = tf.cast(1.0, kl.dtype)

        # 原本 z=1, var * 1 / (1 - p(z))
        # 原本 z=0, var * 1 / p(z)

        z1_ratio = tf.math.reduce_mean(Y[..., -1])
        z0_ratio = 1 - z1_ratio

        var_exp_y0 = tf.math.multiply(var_exp, (1 - Y[..., -1])) * (1 / z0_ratio)
        var_exp_y1 = tf.math.multiply(var_exp, Y[..., -1]) * (1 / z1_ratio)

        return (tf.reduce_sum(var_exp_y0) + tf.reduce_sum(var_exp_y1)) * scale - kl

"""
Deprecated
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import tensorflow_probability as tfp


class Binormal:
    """
    - 相關係數 ro 不能剛好是 0 或 1
    - std 不能是 0
    """

    def __init__(self, mu, sig, ro, samples=None):
        if samples is not None:
            self.samples = samples

        assert -1 < ro < 1, "ro should meet the condition: -1 < ro < 1"

        self.mu = tf.constant(mu, dtype=tf.float32)
        self.sig = tf.constant(sig, dtype=tf.float32)
        self.cor = tf.constant([[1.0, ro],
                                [ro, 1.0]], dtype=tf.float32)
        self.cov = self.cor_to_cov(self.cor, self.sig)
        self.scale = tf.linalg.cholesky(self.cov)

        self.mvn = tfp.distributions.MultivariateNormalTriL(
            loc=self.mu,
            scale_tril=self.scale)

    def sample(self, size=1):
        # return self.mvn.sample(sample_shape=(size,)).numpy()
        return np.random.multivariate_normal(self.mu, self.cov, size=size)  # 比較快

    @staticmethod
    def create_from_samples(samples):
        """
        :param samples: [[x11, x12],
                         [x21, x22],
                         ...]
        """
        # self.mvn = tfp.distributions.MultivariateNormalTriL.experimental_fit(self.samples)
        mu = np.mean(samples, axis=0)
        sig = np.std(samples, axis=0)
        ro = np.corrcoef(samples, rowvar=False)[0, 1]

        return Binormal(mu, sig, ro, samples)

    @staticmethod
    def plot(samples):
        sns.jointplot(x=samples[:, 0], y=samples[:, 1])
        plt.show()

    @staticmethod
    def cor_to_cov(cor, std):
        std = tf.linalg.diag(std)
        return tf.linalg.matmul(tf.linalg.matmul(std, cor), std)

    @staticmethod
    def cov_to_cor(cov):
        std = tf.linalg.diag(tf.math.sqrt(tf.linalg.diag_part(cov)))
        inv = tf.linalg.inv(std)
        return tf.linalg.matmul(tf.linalg.matmul(inv, cov), inv)

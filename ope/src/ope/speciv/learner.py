# Lint as: python3
# pylint: disable=bad-indentation,line-too-long
"""DFIV Learner implementation."""

import datetime
from typing import Dict, List

import acme
from acme.tf import savers as tf2_savers
from acme.tf import utils as tf2_utils
from acme.utils import counting
from acme.utils import loggers
import numpy as np
import sonnet as snt
import tensorflow as tf

from src.utils.tf_linear_reg_utils import fit_linear, linear_reg_loss, linear_reg_pred, add_const_col

# Default Acme checkpoint TTL is 5 days.
_CHECKPOINT_TTL = int(datetime.timedelta(days=30).total_seconds())


# NOTE: OK
@tf.function
def off_diag(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    n, d = tf.shape(x)[0], tf.shape(x)[1]
    n_float = tf.cast(n, tf.float32)

    square_term = tf.square(tf.matmul(x, y, transpose_b=True))

    # Create masks for upper and lower triangular parts (excluding diagonal)
    indices = tf.range(tf.shape(square_term)[0])
    mask_upper = tf.greater(indices[:, None], indices[None, :])
    mask_lower = tf.less(indices[:, None], indices[None, :])

    # Extract off-diagonal elements
    off_diag_elements = tf.where(tf.logical_or(mask_upper, mask_lower), square_term, tf.zeros_like(square_term))

    return tf.reduce_mean(off_diag_elements) * n_float / (n_float - 1)


@tf.function
def reg_fn(x: tf.Tensor) -> tf.Tensor:
    n, d = (tf.cast(tf.shape(x)[0], tf.float32), tf.cast(tf.shape(x)[1], tf.float32))

    x_cov = (1 / d) * tf.einsum("ij->", ((1 / n) * tf.einsum("bi,bj->ij", x, x) - tf.eye(d)) ** 2)
    x_norm = (1 / d) * tf.einsum("bi->", x**2) * (1 / n)
    return x_cov + 2 * x_norm


class SpecIVLearner(acme.Learner, tf2_savers.TFSaveable):
    """TODO"""

    # NOTE: OK
    def __init__(
        self,
        value_func: snt.Module,
        instrumental_feature: snt.Module,
        policy_net: snt.Module,
        discount: float,
        learning_rate: float,
        orthn_reg: float,
        stage1_reg: float,
        stage2_reg: float,
        dataset: tf.data.Dataset,
        d_tm1_weight: float = 1.0,
        counter: counting.Counter = None,
        logger: loggers.Logger = None,
        checkpoint: bool = True,
        checkpoint_interval_minutes: int = 10.0,
    ):
        """Initializes the learner.

        Args:
          value_func: value function network
          instrumental_feature: dual function network.
          policy_net: policy network.
          discount: global discount.
          value_learning_rate: learning rate for the treatment_net update.
          instrumental_learning_rate: learning rate for the instrumental_net update.
          value_reg: L2 regularizer for value net.
          instrumental_reg: L2 regularizer for instrumental net.
          stage1_reg: ridge regularizer for stage 1 regression
          stage2_reg: ridge regularizer for stage 2 regression
          instrumental_iter: number of iteration for instrumental net
          value_iter: number of iteration for value function,
          dataset: dataset to learn from.
          d_tm1_weight: weights for terminal state transitions.
          counter: Counter object for (potentially distributed) counting.
          logger: Logger object for writing logs to.
          checkpoint: boolean indicating whether to checkpoint the learner.
          checkpoint_interval_minutes: checkpoint interval in minutes.
        """
        self._counter = counter or counting.Counter()
        self._logger = logger or loggers.TerminalLogger("learner", time_delta=1.0)

        self.stage1_reg = stage1_reg
        self.stage2_reg = stage2_reg
        self.discount = discount
        del d_tm1_weight

        # Get an iterator over the dataset.
        self._iterator = iter(dataset)

        self.value_func = value_func
        self.value_feature = value_func._feature
        self.instrumental_feature = instrumental_feature
        self.orthn_reg = orthn_reg

        self.policy = policy_net
        self._optimizer = snt.optimizers.Adam(learning_rate)

        # Initialize weights with Gaussian N(0,1)
        self.stage1_weight = tf.Variable(
            tf.random.normal(
                shape=(instrumental_feature.feature_dim(), value_func.feature_dim()),
                mean=0.0,
                stddev=1.0,
                dtype=tf.float32,
            )
        )
        self.stage1_weight_2sls = tf.Variable(
            tf.random.normal(
                shape=(instrumental_feature.feature_dim(), value_func.feature_dim()),
                mean=0.0,
                stddev=1.0,
                dtype=tf.float32,
            )
        )
        self._num_steps = tf.Variable(0, dtype=tf.int32)

        self._variables = [
            self.value_func.trainable_variables,
            self.instrumental_feature.trainable_variables,
            self.stage1_weight,
        ]

        # # Create a checkpointer object.
        # self._checkpointer = None
        # self._snapshotter = None
        # if checkpoint:
        #     self._checkpointer = tf2_savers.Checkpointer(
        #         objects_to_save=self.state,
        #         time_delta_minutes=checkpoint_interval_minutes,
        #         checkpoint_ttl_seconds=_CHECKPOINT_TTL,
        #     )
        #     self._snapshotter = tf2_savers.Snapshotter(
        #         objects_to_save={
        #             "value_func": self.value_func,
        #             "instrumental_feature": self.instrumental_feature,
        #         },
        #         time_delta_minutes=60.0,
        #     )

    def update_batch(self):
        return next(self._iterator).data

    # NOTE: OK
    @tf.function
    def _step(self) -> Dict[str, tf.Tensor]:
        sample = self.update_batch()
        o_tm1, a_tm1, r_t, d_t, o_t = sample[:5]
        loss = self.update_model(o_tm1, a_tm1, r_t, d_t, o_t)

        # TODO: We don't need to do this every time. We could just do it before using `stage2_weight`.
        #       'stage1_weight` is being updated with gradient descent over the ncp loss.
        self.update_final_weight(sample, self.update_batch())
        self._num_steps.assign_add(1)

        # Compute the global norm of the gradients for logging.
        fetches = {"loss": loss}
        return fetches

    # NOTE: Version checked with Antoine
    # def cal_validation_err(self, valid_input):
    #     """Return prediction MSE on the validation dataset."""
    #     stage1_weight = self.stage1_weight_2sls
    #     stage2_weight = self.value_func.weight
    #     se_sum = 0.0
    #     se2_sum = 0.0
    #     count = 0.0
    #     for sample in valid_input:
    #         data = sample.data
    #         current_obs, action, reward = data[:3]
    #         instrumental_feature = self.instrumental_feature(obs=current_obs, action=action, training=False)
    #         predicted_feature = linear_reg_pred(instrumental_feature, stage1_weight)
    #         predict = linear_reg_pred(predicted_feature, stage2_weight)

    #         target = (
    #             -1.0
    #             / self.discount
    #             * (tf.expand_dims(reward, -1) - self.value_func(current_obs, action, training=False))
    #         )
    #         sq_err = tf.square(target - predict)
    #         se_sum += tf.reduce_sum(sq_err)
    #         se2_sum += tf.reduce_sum(tf.square(sq_err))
    #         count += tf.cast(sq_err.shape[0], tf.float32)
    #     mse = se_sum / count
    #     mse_err_std = tf.sqrt((se2_sum / count - mse**2) / count)
    #     return mse, mse_err_std

    # NOTE: Learner 1 without d_tm1
    def cal_validation_err(self, valid_input):
        """Return prediction MSE on the validation dataset."""
        stage1_weight = self.stage1_weight_2sls
        stage2_weight = self.value_func.weight
        se_sum = 0.0
        se2_sum = 0.0
        count = 0.0
        for sample in valid_input:
            data = sample.data
            current_obs, action, reward = data[:3]

            instrumental_feature = self.instrumental_feature(obs=current_obs, action=action, training=False)
            predicted_feature = linear_reg_pred(instrumental_feature, stage1_weight)
            current_feature = add_const_col(self.value_feature(obs=current_obs, action=action, training=True))
            predicted_feature = current_feature - self.discount * predicted_feature
            predict = linear_reg_pred(predicted_feature, stage2_weight)

            sq_err = tf.square(tf.expand_dims(reward, -1) - predict)
            se_sum += tf.reduce_sum(sq_err)
            se2_sum += tf.reduce_sum(tf.square(sq_err))
            count += tf.cast(sq_err.shape[0], tf.float32)
        mse = se_sum / count
        mse_err_std = tf.sqrt((se2_sum / count - mse**2) / count)
        return mse, mse_err_std

    def update_model(self, current_obs, action, reward, discount, next_obs):
        next_action = self.policy(next_obs)
        discount = tf.expand_dims(discount, axis=1)

        with tf.GradientTape() as tape:
            instrumental_feature = self.instrumental_feature(current_obs, action)
            value_feature = discount * add_const_col(self.value_feature(next_obs, next_action))
            # NOTE: Usually the linear layer / M matrix multiplies v(y), but here it is multiplying u(x).
            #       Transposing it would make it identical, but I don't think it should matter much.
            predicted_feature = linear_reg_pred(instrumental_feature, self.stage1_weight)

            n, d = (
                tf.cast(tf.shape(predicted_feature)[0], tf.float32),
                tf.cast(tf.shape(predicted_feature)[1], tf.float32),
            )

            t1 = off_diag(value_feature, predicted_feature)
            t2 = -2 * tf.reduce_mean(value_feature * predicted_feature) * d

            loss_ncp = t1 + t2
            loss = loss_ncp + self.orthn_reg * (reg_fn(value_feature[:, :-1]) + reg_fn(instrumental_feature[:, :-1]))

        all_variables = (
            self.instrumental_feature.trainable_variables
            + self.value_feature.trainable_variables
            + (self.stage1_weight,)
        )
        gradient = tape.gradient(loss, all_variables)
        self._optimizer.apply(gradient, all_variables)

        return loss

    # # NOTE: Version checked with Antoine
    # def update_final_weight(self, stage1_input, stage2_input):
    #     # STAGE 1   ====================================================================================================
    #     # (X1, Z1) batch
    #     current_obs_1st, action_1st, reward_1st, discount_1st, next_obs_1st = stage1_input[:5]
    #     next_action_1st = self.policy(next_obs_1st)
    #     # psi(Z1)
    #     instrumental_feature_1st = self.instrumental_feature(obs=current_obs_1st, action=action_1st, training=False)

    #     target_1st = add_const_col(self.value_feature(obs=next_obs_1st, action=next_action_1st, training=False))
    #     stage1_weight = fit_linear(target_1st, instrumental_feature_1st, self.stage1_reg)
    #     self.stage1_weight_2sls.assign(stage1_weight)
    #     # print(stage1_weight)
    #     # tf.print("Stage 1 weight:", stage1_weight) # NOTE: OK

    #     # STAGE 2   ====================================================================================================
    #     # YZ batch (Stage 2)
    #     current_obs_2nd, action_2nd, reward_2nd = stage2_input[:3]
    #     # psi(Z2), Vpsi(Z2)
    #     instrumental_feature_2nd = self.instrumental_feature(obs=current_obs_2nd, action=action_2nd, training=False)
    #     predicted_feature = linear_reg_pred(instrumental_feature_2nd, stage1_weight)

    #     # tf.print("predicted_feature", predicted_feature) # NOTE: OK

    #     # TODO: THIS IS EXPLODING
    #     target_2nd = (
    #         -1.0
    #         / self.discount
    #         * (tf.expand_dims(reward_2nd, -1) - self.value_func(current_obs_2nd, action_2nd, training=False))
    #     )
    #     tf.print("target_2nd", target_2nd)
    #     stage2_weight = fit_linear(target_2nd, predicted_feature, self.stage2_reg)
    #     self.value_func.weight.assign(stage2_weight)

    #     return stage1_weight, stage2_weight

    # NOTE: Learner 1
    def update_final_weight(self, stage1_input, stage2_input):
        # STAGE 1   ====================================================================================================
        # (X1, Z1) batch
        current_obs_1st, action_1st, reward_1st, discount_1st, next_obs_1st = stage1_input[:5]
        next_action_1st = self.policy(next_obs_1st)

        discount_1st = tf.expand_dims(discount_1st, axis=1)

        instrumental_feature_1st = self.instrumental_feature(obs=current_obs_1st, action=action_1st, training=False)

        target_1st = discount_1st * add_const_col(
            self.value_feature(obs=next_obs_1st, action=next_action_1st, training=False)
        )
        stage1_weight = fit_linear(target_1st, instrumental_feature_1st, self.stage1_reg)
        self.stage1_weight_2sls.assign(stage1_weight)

        # STAGE 2   ====================================================================================================
        # YZ batch (Stage 2)
        current_obs_2nd, action_2nd, reward_2nd = stage2_input[:3]

        # psi(Z2), Vpsi(Z2)
        instrumental_feature_2nd = self.instrumental_feature(obs=current_obs_2nd, action=action_2nd, training=False)
        predicted_feature = linear_reg_pred(instrumental_feature_2nd, stage1_weight)

        current_feature = add_const_col(self.value_feature(obs=current_obs_2nd, action=action_2nd, training=False))
        predicted_feature = current_feature - self.discount * predicted_feature

        target_2nd = tf.expand_dims(reward_2nd, -1)
        stage2_weight = fit_linear(target_2nd, predicted_feature, self.stage2_reg)
        self.value_func.weight.assign(stage2_weight)

        return stage1_weight, stage2_weight

    def step(self):
        # Do a batch of SGD.
        result = self._step()

        # Update our counts and record it.
        counts = self._counter.increment(steps=1)
        result.update(counts)

        # # Checkpoint and attempt to write the logs.
        # if self._checkpointer is not None:
        #     self._checkpointer.save()
        # if self._snapshotter is not None:
        #     self._snapshotter.save()
        if counts["learner_steps"] % 10 == 0:
            self._logger.write(result)

    def get_variables(self, names: List[str]) -> List[np.ndarray]:
        return tf2_utils.to_numpy(self._variables)

    # @property
    # def state(self):
    #     """Returns the stateful parts of the learner for checkpointing."""
    #     return {
    #         "value_func": self.value_func,
    #         "instrumental_feature": self.instrumental_feature,
    #         "stage1_weight": self.stage1_weight,
    #         "optimizer": self._optimizer,
    #         "num_steps": self._num_steps,
    #         "counter": self._counter,
    #     }

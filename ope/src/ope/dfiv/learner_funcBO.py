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


class DFIVFuncBOLearner(acme.Learner, tf2_savers.TFSaveable):
    def __init__(
        self,
        # Instrumental parameters
        instrumental_feature: snt.Module,
        instrumental_learning_rate: float,
        instrumental_iter: int,
        instrumental_reg: float,
        stage1_reg: float,
        # Adjoint parameters
        adjoint_feature: snt.Module,
        adjoint_learning_rate: float,
        adjoint_iter: int,
        adjoint_reg: float,
        # Value parameters
        value_func: snt.Module,
        value_learning_rate: float,
        value_iter: int,
        value_reg: float,
        stage2_reg: float,
        # Other parameters
        policy_net: snt.Module,
        discount: float,
        dataset: tf.data.Dataset,
        d_tm1_weight: float = 1.0,
        counter: counting.Counter = None,
        logger: loggers.Logger = None,
        checkpoint: bool = True,
        checkpoint_interval_minutes: int = 10.0,
    ):
        # Instrumental parameters
        self.instrumental_feature = instrumental_feature
        self._instrumental_func_optimizer = snt.optimizers.Adam(instrumental_learning_rate)
        self.instrumental_iter = instrumental_iter
        self.instrumental_reg = instrumental_reg
        self.stage1_reg = stage1_reg
        self.stage1_weight = tf.Variable(
            tf.zeros((instrumental_feature.feature_dim(), value_func.feature_dim()), dtype=tf.float32)
        )

        # Adjoint parameters
        self.adjoint_feature = adjoint_feature
        self._adjoint_func_optimizer = snt.optimizers.Adam(adjoint_learning_rate)
        self.adjoint_iter = adjoint_iter
        self.adjoint_reg = instrumental_reg
        self.adjoint_weight = tf.Variable(
            tf.zeros((adjoint_feature.feature_dim(), value_func.feature_dim()), dtype=tf.float32)
        )

        # Value parameters
        self.value_func = value_func
        self.value_feature = value_func._feature
        self._value_func_optimizer = snt.optimizers.Adam(value_learning_rate)
        del value_iter
        self.value_reg = value_reg
        self.stage2_reg = stage2_reg

        self.discount = discount
        self.policy = policy_net

        # Get an iterator over the dataset.
        self._iterator = iter(dataset)

        # Define additional variables.
        self._num_steps = tf.Variable(0, dtype=tf.int32)

        self._variables = [
            # Inner variables
            self.instrumental_feature.trainable_variables,
            self.stage1_weight,
            # Adjoint variables
            self.adjoint_feature.trainable_variables,
            self.adjoint_weight,
            # Outter variables
            self.value_func.trainable_variables,
        ]

        # Create a checkpointer object.
        self._checkpointer = None
        self._snapshotter = None

        self._counter = counter or counting.Counter()
        self._logger = logger or loggers.TerminalLogger("learner", time_delta=1.0)
        if checkpoint:
            self._checkpointer = tf2_savers.Checkpointer(
                objects_to_save=self.state,
                time_delta_minutes=checkpoint_interval_minutes,
                checkpoint_ttl_seconds=_CHECKPOINT_TTL,
            )
            self._snapshotter = tf2_savers.Snapshotter(
                objects_to_save={
                    "value_func": self.value_func,
                    "instrumental_feature": self.instrumental_feature,
                },
                time_delta_minutes=60.0,
            )

    def update_batch(self):
        stage1_input = next(self._iterator)
        return stage1_input.data

    @tf.function
    def _step(self) -> Dict[str, tf.Tensor]:
        """Performs a single outer step (cf. Algorithm 1 FuncID)."""
        # Inner iterations
        for _ in range(self.instrumental_iter):
            inner_loss = self.update_instrumental(stage1_input=self.update_batch())

        # Adjoint iterations
        for _ in range(self.adjoint_iter):
            adjoint_loss = self.update_adjoint(stage1_input=self.update_batch(), stage2_input=self.update_batch())

        # Total gradient
        outer_loss = self.update_value(stage1_input=self.update_batch(), stage2_input=self.update_batch())

        self._num_steps.assign_add(1)
        metrics = {"inner_loss": inner_loss, "adjoint_loss": adjoint_loss, "outer_loss": outer_loss}
        return metrics

    def cal_validation_err(self, valid_input):
        """Return prediction MSE on the validation dataset."""
        stage1_weight = self.stage1_weight
        stage2_weight = self.value_func.weight
        se_sum = 0.0
        se2_sum = 0.0
        count = 0.0
        for sample in valid_input:
            data = sample.data
            current_obs, action, reward = data[:3]
            instrumental_feature = self.instrumental_feature(obs=current_obs, action=action, training=False)
            predicted_feature = linear_reg_pred(instrumental_feature, stage1_weight)
            predict = linear_reg_pred(predicted_feature, stage2_weight)

            sq_err = tf.square(tf.expand_dims(reward, -1) - predict)
            se_sum += tf.reduce_sum(sq_err)
            se2_sum += tf.reduce_sum(tf.square(sq_err))
            count += tf.cast(sq_err.shape[0], tf.float32)
        mse = se_sum / count
        mse_err_std = tf.sqrt((se2_sum / count - mse**2) / count)
        return mse, mse_err_std

    def update_instrumental(self, stage1_input):
        current_obs, action, reward, discount, next_obs = stage1_input[:5]
        next_action = self.policy(next_obs)
        discount = tf.expand_dims(discount, axis=1)

        target = discount * add_const_col(self.value_feature(next_obs, next_action, training=False))
        target = add_const_col(self.value_feature(current_obs, action)) - self.discount * target
        l2 = snt.regularizers.L2(self.instrumental_reg)

        with tf.GradientTape() as tape:
            feature = self.instrumental_feature(obs=current_obs, action=action, training=True)
            # TODO: We could update the linear only in the end
            loss, stage1_weight = linear_reg_loss(target, feature, self.stage1_reg, return_weight=True)
            self.stage1_weight.assign(stage1_weight)
            loss = loss + l2(self.instrumental_feature.trainable_variables)
            loss /= action.shape[0]

        gradient = tape.gradient(loss, self.instrumental_feature.trainable_variables)
        self._instrumental_func_optimizer.apply(gradient, self.instrumental_feature.trainable_variables)

        return loss

    def update_adjoint(self, stage1_input, stage2_input):
        current_obs_1st, action_1st, reward_1st, discount_1st, next_obs_1st = stage1_input[:5]
        current_obs_2nd, action_2nd, reward_2nd, discount_2nd, next_obs_2nd = stage2_input[:5]
        assert action_1st.shape[0] == action_2nd.shape[0], (
            "Normalization of the loss currently assumes same batch sizes for outer and inner losses"
        )

        n = action_1st.shape[0]
        adjoint_feature_1st = self.adjoint_feature(obs=current_obs_1st, action=action_1st)
        adjoint_feature_2st = self.adjoint_feature(obs=current_obs_2nd, action=action_2nd)

        next_action_1st = self.policy(next_obs_1st)
        next_action_2nd = self.policy(next_obs_2nd)
        l2 = snt.regularizers.L2(self.adjoint_reg)

        # NOTE: Hessian matrix of l_in w.r.t. model output v: 2 * Id
        # A = 2 * tf.eye(self.adjoint_feature.feature_dim(), self.adjoint_feature.feature_dim())
        # NOTE: gradient of l_out w.r.t. model output v: -2 (y - <theta, v>)theta
        A = tf.matmul(adjoint_feature_1st, adjoint_feature_1st, transpose_a=True) / n

        stage2_weight = self.value_func.weight
        pred_feature = linear_reg_pred(self.instrumental_feature(current_obs_2nd, action_2nd), self.stage1_weight)
        predict = linear_reg_pred(pred_feature, stage2_weight)
        iv_residuals = tf.expand_dims(reward_2nd, axis=1) - predict
        hh = 2 * tf.matmul(adjoint_feature_2st, iv_residuals, transpose_a=True) / n
        b = tf.matmul(stage2_weight, hh, transpose_b=True)

        adjoint_weight = tf.linalg.lstsq(A, b)
        self.adjoint_weight = adjoint_weight

        # # TODO: Implement FuncID instead of Linear-FuncID
        # with tf.GradientTape() as tape:
        #     # First term of adjoint loss
        #     a_pred_1st = linear_reg_pred(adjoint_feature_1st, self.adjoint_weight)
        #     loss_1 = 0.5 * tf.reduce_sum(a_pred_1st * (a_pred_1st @ tf.transpose(A)))
        #     print(f"loss_1.shape: {loss_1.shape}")

        #     # Second term of adjoint loss
        #     a_pred_2nd = linear_reg_pred(adjoint_feature_2st, self.adjoint_weight)
        #     loss_2 = tf.dot(a_pred_2nd, tf.transpose(b))

        #     # Regularized loss
        #     loss = loss_1 + loss_2 + l2(self.adjoint_weight)
        #     loss /= action_1st.shape[0]

        # gradient = tape.gradient(loss, self.adjoint_weight)
        # self._adjoint_func_optimizer.apply(gradient, self.adjoint_weight)

        # return loss

    def update_value(self, stage1_input, stage2_input):
        # Process inputs
        current_obs_1st, action_1st, _, discount_1st, next_obs_1st = stage1_input[:5]
        current_obs_2nd, action_2nd, reward_2nd, discount_2nd, next_obs_2nd = stage2_input[:5]
        next_action_1st = self.policy(next_obs_1st)
        discount_1st = tf.expand_dims(discount_1st, axis=1)
        instrumental_feature_1st = self.instrumental_feature(obs=current_obs_1st, action=action_1st, training=False)
        n = action_1st.shape[0]
        # Outer loss
        # l2 = snt.regularizers.L2(self.value_reg)
        # instrumental_feature_2nd = self.instrumental_feature(obs=current_obs_1st, action=action_1st, training=True)
        # target_1st = discount_1st * add_const_col(
        #     self.value_feature(obs=next_obs_1st, action=next_action_1st, training=True)
        # )
        # target_1st = (
        #     add_const_col(self.value_feature(obs=current_obs_1st, action=action_1st, training=True))
        #     - self.discount * target_1st
        # )
        # stage1_weight = fit_linear(target_1st, instrumental_feature_1st, self.stage1_reg)
        # predicted_feature = linear_reg_pred(instrumental_feature_2nd, stage1_weight)
        # loss = linear_reg_loss(tf.expand_dims(reward_2nd, -1), predicted_feature, self.stage2_reg)
        # loss = loss + l2(self.value_feature.trainable_variables)
        # loss /= action_2nd.shape[0]

        # Total gradient
        # g_imp = del_w [2 * (f_w(t) - v)]
        #       = 2 * d [phi_w]_i d w_j (jacobian matrix of value_feature)
        # with tf.GradientTape() as tape2:
        #     with tf.GradientTape() as tape1:
        #         # First term of total gradient
        #         loss_inner = None
        with tf.GradientTape() as tape:
            value_feature_1st = self.value_feature(next_obs_1st, next_action_1st)

        jac = tape.jacobian(value_feature_1st, self.value_feature.trainable_variables)
        adjoint_feature = self.adjoint_feature(obs=current_obs_1st, action=action_1st)
        predicted_feature = linear_reg_pred(adjoint_feature, self.adjoint_weight)
        print(f"jac.shape: {jac.shape}")
        g_imp = tf.einsum("nij, nj->i", jac, predicted_feature) / n

        # NOTE: g_ext = 0
        total_grad = g_imp
        self._value_func_optimizer.apply(total_grad, self.value_feature.trainable_variables)

        # TODO: Implement theta correctly
        stage2_weight = fit_linear(tf.expand_dims(reward_2nd, -1), predicted_feature, self.stage2_reg)
        self.value_func.weight.assign(stage2_weight)

        # return loss

    def step(self):
        # Do a batch of SGD.
        result = self._step()

        # Update our counts and record it.
        counts = self._counter.increment(steps=1)
        result.update(counts)

        # Checkpoint and attempt to write the logs.
        if self._checkpointer is not None:
            self._checkpointer.save()
        if self._snapshotter is not None:
            self._snapshotter.save()
        if self._num_steps % 10 == 0:
            self._logger.write(result)

    def get_variables(self, names: List[str]) -> List[np.ndarray]:
        return tf2_utils.to_numpy(self._variables)

    @property
    def state(self):
        """Returns the stateful parts of the learner for checkpointing."""
        return {
            "value_func": self.value_func,
            "instrumental_feature": self.instrumental_feature,
            "stage1_weight": self.stage1_weight,
            "value_func_optimizer": self._value_func_optimizer,
            "instrumental_func_optimizer": self._instrumental_func_optimizer,
            "num_steps": self._num_steps,
            "counter": self._counter,
        }

    ###################################################################################


# FuncBO Library

#     def build_trainer(self):
#         """
#         Builds the trainer by setting up data, models, and optimization components (number of epochs, optimizers, etc.).
#         """
#         # Neural networks for dsprites data
#         self.inner_model, self.outer_model = build_net_for_dsprite(self.args.seed, method="sequential+linear")

#         # The outer neural network parametrized by the outer variable
#         self.outer_param = torch.nn.parameter.Parameter(state_dict_to_tensor(self.outer_model, device))
#         self.inner_param = torch.nn.parameter.Parameter(state_dict_to_tensor(self.inner_model, device))

#         self.outer_optimizer = torch.optim.Adam(
#             [self.outer_param], lr=self.args.outer_optimizer.outer_lr, weight_decay=self.args.outer_optimizer.outer_wd
#         )

#         # Outer objective function
#         def fo(g_z_out, Y):
#             res = fit_2n_stage(g_z_out, Y, self.lam_u)
#             return res["stage2_loss"]

#         # Inner objective function that depends only on the inner prediction
#         def fi(treatment_feature, instrumental_feature):  # , backward_mode=False):
#             loss = torch.norm((instrumental_feature - treatment_feature)) ** 2 + ridge_func(
#                 self.inner_model.linear.weight, self.Nlam_V
#             )
#             return loss

#         self.inner_loss = fi
#         self.outer_loss = fo

#         self.inner_solution = InnerSolution(
#             self.inner_model,
#             self.inner_loss,
#             self.inner_dataloader,
#             projector,
#             self.outer_model,
#             self.outer_param,
#             dual_model_args=self.args.dual_model,
#             inner_solver_args=self.args.inner_solver,
#             dual_solver_args=self.args.dual_solver,
#         )

#     def train(self):
#         """
#         The main optimization loop for the bilevel functional method.
#         """
#         # This is an atribute to be able to start in the middle if starting from a checkpoint
#         for Z, X, Y in self.outer_dataloader:
#             Z_outer = Z.to(self.device)
#             Y_outer = Y.to(self.device)

#             inner_value = self.inner_solution(Z_outer)
#             loss = self.outer_loss(inner_value, Y_outer)

#             # Backpropagation
#             self.outer_optimizer.zero_grad()
#             loss.backward()
#             self.outer_optimizer.step()


# class InnerSolution(nn.Module):
#     """
#     Instanciates the inner solution of the bilevel problem.
#     """

#     def __init__(
#         self,
#         inner_model,
#         inner_loss,
#         inner_dataloader,
#         inner_data_projector,
#         outer_model,
#         outer_param,
#         inner_solver_args={
#             "name": "funcBO.solver.IterativeSolver",
#             "optimizer": {"name": "torch.optim.SGD"},
#             "num_iter": 1,
#         },
#         dual_solver_args={"name": "funcBO.solver.ClosedFormSolver", "input_dim": 1, "output_dim": 1},
#         dual_model_args={"name": "funcBO.dual_networks.LinearDualNetwork"},
#     ):
#         self.inner_objective = Objective(
#             inner_loss, inner_dataloader, inner_data_projector, outer_model, self.device, self.dtype
#         )
#         self.inner_solver = config_to_instance(
#             **inner_solver_args, model=self.inner_model, objective=self.inner_objective
#         )
#         self.make_dual(dual_model_args, dual_solver_args)

#     def make_dual(self, dual_model_args, dual_solver_args):
#         inner_model_inputs = self.inner_objective.get_inner_model_input()
#         network = self.inner_model

#         self.dual_model = config_to_instance(**dual_model_args, network=network)

#         # Warning: here we really need inner model and not dual model
#         self.dual_objective = DualObjective(self.inner_model, self.inner_objective)

#         self.dual_solver = config_to_instance(**dual_solver_args, model=self.dual_model, objective=self.dual_objective)
#         if isinstance(self.dual_solver, ClosedFormSolver):
#             assert isinstance(self.dual_model, LinearDualNetwork)

#     def register_outer_parameters(self, outer_model):
#         if isinstance(outer_model, nn.Module):
#             for name, param in outer_model.named_parameters():
#                 self.register_parameter(name="outer_param_" + name, param=param)
#             self.outer_params = tuple(outer_model.parameters())
#         elif isinstance(outer_model, tuple) and isinstance(outer_model[0], nn.parameter.Parameter):
#             for i, param in enumerate(outer_model):
#                 self.register_parameter(name="outer_param_" + str(i), param=param)
#             self.outer_params = outer_model
#         elif isinstance(outer_model, nn.parameter.Parameter):
#             self.register_parameter(name="outer_param", param=outer_model)

#     def update_model_params(self):
#         outer_NN_dic = tensor_to_state_dict(self.outer_model, self.outer_param, self.device)
#         for name, param in self.outer_model.named_parameters():
#             param.data = outer_NN_dic[name]

#     def forward(self, inner_model_inputs):
#         """
#         Forward pass of a neural network that approximates the function h* for Neur. Imp. Diff.
#           param outer_param: the current outer variable
#           param Y_outer: the outer data that the dual model needs access to
#         """
#         # We use an intermediate ArgMinOp because we can only write a custom backward for functions
#         # of type torch.autograd.Function, nn.Module doesn't allow to custumize the backward.

#         if self.training:
#             self.inner_model.train()
#             self.update_model_params()
#             return ArgMinOp.apply(self, self.outer_param, inner_model_inputs)
#         else:
#             with torch.no_grad():
#                 self.inner_model.eval()
#                 val = self.inner_model(inner_model_inputs)
#                 return val

#     def cross_derivative_dual_prod(self, outer_param, inner_model_inputs, outer_model_inputs, inner_loss_inputs):
#         self.inner_model.eval()
#         self.dual_model.eval()
#         with torch.no_grad():
#             inner_value = self.inner_model(inner_model_inputs)
#             dual_value = self.dual_model(inner_model_inputs)
#         inner_value.requires_grad = True

#         def f(outer_param, inner_value):
#             outer_NN_dic = tensor_to_state_dict(self.outer_model, outer_param, self.device)
#             outer_model_outputs = torch.func.functional_call(
#                 self.outer_model, parameter_and_buffer_dicts=outer_NN_dic, args=outer_model_inputs, strict=True
#             )
#             if inner_loss_inputs is not None:
#                 return self.inner_objective.inner_loss(outer_model_outputs, inner_value, inner_loss_inputs)
#             else:
#                 return self.inner_objective.inner_loss(outer_model_outputs, inner_value)

#         # Here v has to be a tuple of the same shape as the args of f, so we put a zero vector and a*(X) into a tuple.
#         # Here args has to be a tuple with args of f, so we put outer_param and h*(X) into a tuple.
#         loss = f(outer_param, inner_value)
#         grad = autograd.grad(
#             outputs=loss,
#             inputs=inner_value,
#             grad_outputs=None,
#             retain_graph=True,
#             create_graph=True,
#             only_inputs=True,
#             allow_unused=True,
#         )[0]
#         dot_prod = torch.sum(grad * dual_value)
#         cdvp = autograd.grad(
#             outputs=dot_prod,
#             inputs=outer_param,
#             grad_outputs=None,
#             retain_graph=False,
#             create_graph=False,
#             only_inputs=True,
#             allow_unused=True,
#         )[0]
#         return cdvp


# class ArgMinOp(torch.autograd.Function):
#     """
#     A pure function that approximates h*.
#     """

#     @staticmethod
#     def forward(ctx, inner_solution, outer_param, inner_model_inputs):
#         """
#         Forward pass of a function that approximates h* for Neur. Imp. Diff.
#         """
#         # In forward autograd is disabled by default but we use it in optimize(outer_param).
#         inner_model = inner_solution.inner_solver.model
#         inner_model.train()
#         inner_solution.outer_model.train()
#         with torch.enable_grad():
#             # Train the model to approximate h* at outer_param_k
#             inner_solution.inner_solver.run()
#         # Remember the value h*(Z_outer)
#         inner_model.eval()
#         with torch.no_grad():
#             if hasattr(inner_solution.inner_solver, "run_last_fit"):
#                 inner_solution.inner_solver.run_last_fit()
#             inner_value = inner_model(inner_model_inputs)
#         # Context ctx allows to communicate from forward to backward
#         ctx.inner_solution = inner_solution
#         ctx.save_for_backward(outer_param, inner_model_inputs, inner_value)
#         return inner_value

#     @staticmethod
#     def backward(ctx, outer_grad):
#         # Computing the gradient of theta (param. of outer model) in closed form.
#         # Context ctx allows to communicate from forward to backward
#         inner_solution = ctx.inner_solution
#         # Get the saved tensors
#         outer_param, inner_model_inputs, inner_value = ctx.saved_tensors
#         # Get the inner Z and X
#         # Gradient computation should be in train mode?
#         inner_solution.outer_model.eval()
#         # Save the buffers here, reset at the start of every iteration of dual optimizer?
#         # torch.save(inner_solution.outer_model.state_dict(), './outer_model_state')
#         # inner_solution.outer_model.load_state_dict(torch.load('./outer_model_state'))
#         # Need to enable_grad because we use autograd in optimize_dual (disabled in backward() by default).
#         with torch.enable_grad():
#             # Here the model approximating a* needs to be trained on the same X_inner batches
#             # as the h* model was trained on and on X_outer batches that h was evaluated on
#             # in the outer loop where we optimize the outer objective g(outer_param, h).
#             inner_solution.dual_solver.run(inner_model_inputs, outer_grad)
#         with torch.no_grad():
#             data = inner_solution.inner_objective.get_data(use_previous_data=True)
#             inner_model_inputs, outer_model_inputs, inner_loss_inputs = inner_solution.inner_objective.data_projector(
#                 data
#             )
#         with torch.enable_grad():
#             grad = inner_solution.cross_derivative_dual_prod(
#                 outer_param, inner_model_inputs, outer_model_inputs, inner_loss_inputs
#             )
#         print("grad", grad)
#         return None, grad, None

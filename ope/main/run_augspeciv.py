# python3
# pylint: disable=line-too-long

from absl import app
from absl import flags

# from absl import logging
import tensorflow as tf

from acme import specs
from acme.utils import counting
from acme.utils import loggers
from ml_collections.config_flags import config_flags

import pathlib
import sys

ROOT_PATH = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_PATH))

from src.utils import get_problem_config, load_data_and_env, load_policy_net, ope_evaluation
from src.ope import augspeciv

import numpy as np
import pandas as pd

RESULTS_PATH = pathlib.Path(__file__).resolve().parent / "results"
RESULTS_PATH.mkdir(parents=True, exist_ok=True)


flags.DEFINE_string(
    "dataset_path",
    str(ROOT_PATH.joinpath("offline_dataset").joinpath("stochastic")),
    "Path to offline dataset directory.",
)

# Network flags.
flags.DEFINE_string("instrumental_layer_sizes", "50,50", "Instrument embedding hidden layer sizes.")
flags.DEFINE_string("value_layer_sizes", "50,50", "Treatment embedding net layer sizes.")
flags.DEFINE_float("delta", 0.0, "Delta for Boosted SpecIV.")
flags.DEFINE_float("stage1_reg", 1e-5, "ridge regularizer for stage 1 regression")
flags.DEFINE_float("stage2_reg", 1e-5, "ridge regularizer for stage 2 regression")

# Agent flags
flags.DEFINE_integer("batch_size", 1024, "Batch size.")
flags.DEFINE_float("learning_rate", 1e-4, "learning rate")

flags.DEFINE_integer("max_dev_size", 10 * 1024, "Maximum dev dataset size.")
flags.DEFINE_integer("evaluate_every", 100, "Evaluation period.")
flags.DEFINE_integer("evaluate_init_samples", 1000, "Number of initial samples for evaluation.")

flags.DEFINE_integer("max_steps", 100000, "Max number of steps.")
flags.DEFINE_float(
    "d_tm1_weight",
    0.01,  # 0.01 for cartpole, 0.03 for catch and mountain_car.
    "Weights of terminal states.",
)

flags.DEFINE_integer("device", 0, "CUDA Device Number.")
flags.DEFINE_bool("hpo", False, "Whether to perform hyperparameter optimization.")

config_flags.DEFINE_config_dict("problem_config", get_problem_config(), "ConfigDict instance for problem config.")
FLAGS = flags.FLAGS


def main(_):
    problem_config = FLAGS.problem_config

    # Run on specified device
    gpus = tf.config.list_physical_devices("GPU")
    tf.config.set_visible_devices([gpus[FLAGS.device]], "GPU")
    tf.config.experimental.set_memory_growth(gpus[FLAGS.device], True)

    results = {
        "method": "AugSpecIV",
        "task": problem_config["task_name"],
        "noise": problem_config["noise_level"],
    }
    if FLAGS.hpo:
        # Sample hyperparameters
        HPARAM_GRID = {
            "stage1_reg": [1e-8, 1e-6, 1e-4, 1e-2],
            "stage2_reg": [1e-8, 1e-6, 1e-4, 1e-2],
            "orthn_reg": [1e-8, 1e-6, 1e-4, 1e-2],
            "learning_rate": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
            "instrumental_layer_sizes": ["50,50", "100,100", "150,150"],
            "delta": [1e-3, 1e-2, 1e-1, 1],
        }
        results.update({k: v[np.random.randint(0, len(v))] for k, v in HPARAM_GRID.items()})
    elif problem_config["task_name"] == "bsuite_cartpole" and FLAGS.max_steps == 10_000:
        results.update(
            {
                "stage1_reg": 1e-08,
                "stage2_reg": 1e-08,
                "orthn_reg": 1e-08,
                "learning_rate": 1e-05,
                "instrumental_layer_sizes": "100,100",
                "delta": 1.0,
                # "best_val_loss": 0.0005858162185177,
                # "best_Q0_mean": 99.99009704589844,
                # "best_Q0_std_err": 5.897872210880488e-07,
                # "Best_Bellman_Residual_MSE": -1,
            }
        )
    elif problem_config["task_name"] == "bsuite_mountain_car" and FLAGS.max_steps == 10_000:
        results.update(
            {
                "stage1_reg": 0.01,
                "stage2_reg": 1e-08,
                "orthn_reg": 1e-06,
                "learning_rate": 0.0001,
                "instrumental_layer_sizes": "50,50",
                "delta": 0.001,
                # "best_val_loss": 2.246203166578198e-06,
                # "best_Q0_mean": -46.53963470458984,
                # "best_Q0_std_err": 0.0088735578659587,
                # "Best_Bellman_Residual_MSE": -1,
            }
        )
    elif problem_config["task_name"] == "bsuite_catch" and FLAGS.max_steps == 10_000:
        results.update(
            {
                "stage1_reg": 0.0001,
                "stage2_reg": 1e-06,
                "orthn_reg": 1e-06,
                "learning_rate": 3e-05,
                "instrumental_layer_sizes": "50,50",
                "delta": 0.01,
                # "best_val_loss": 0.0812460854649543,
                # "best_Q0_mean": 0.3319890201091766,
                # "best_Q0_std_err": 0.0041905143352998,
                # "Best_Bellman_Residual_MSE": -1,
            }
        )
    else:
        raise ValueError(f"No HPO results for {problem_config['task_name']} with {FLAGS.max_steps} steps.")
    results.update(
        {
            "batch_size": 2048,
            "max_steps": FLAGS.max_steps,
            "value_layer_sizes": "50,50",
        }
    )
    print("Running AugSpecIV with hyperparameters:", results)

    # NOTE: OK
    # Load the offline dataset and environment.
    dataset, dev_dataset, environment = load_data_and_env(
        task_name=problem_config["task_name"],
        noise_level=problem_config["noise_level"],
        near_policy_dataset=problem_config["near_policy_dataset"],
        dataset_path=FLAGS.dataset_path,
        batch_size=results["batch_size"],
        max_dev_size=FLAGS.max_dev_size,
    )
    environment_spec = specs.make_environment_spec(environment)

    # NOTE: OK
    # Create the networks to optimize.
    value_func, instrumental_feature = augspeciv.make_ope_networks(
        problem_config["task_name"],
        environment_spec,
        value_layer_sizes=results["value_layer_sizes"],
        instrumental_layer_sizes=results["instrumental_layer_sizes"],
    )

    # NOTE: OK
    # Load pretrained target policy network.
    target_policy_net = load_policy_net(
        task_name=problem_config["task_name"],
        noise_level=problem_config["noise_level"],
        near_policy_dataset=problem_config["near_policy_dataset"],
        dataset_path=FLAGS.dataset_path,
        environment_spec=environment_spec,
    )

    counter = counting.Counter()
    learner_counter = counting.Counter(counter, prefix="learner")
    logger = loggers.TerminalLogger("learner")

    # NOTE: OK
    # The learner updates the parameters (and initializes them).
    learner = augspeciv.AugSpecIVLearner(
        value_func=value_func,
        instrumental_feature=instrumental_feature,
        policy_net=target_policy_net,
        discount=problem_config["discount"],
        learning_rate=results["learning_rate"],
        delta=results["delta"],
        orthn_reg=results["orthn_reg"],
        stage1_reg=results["stage1_reg"],
        stage2_reg=results["stage2_reg"],
        dataset=dataset,
        d_tm1_weight=0.01 if problem_config["task_name"] == "bsuite_cartpole" else 0.03,
        counter=learner_counter,
        logger=logger,
    )

    eval_counter = counting.Counter(counter, "eval")
    eval_logger = loggers.TerminalLogger("eval")

    # NOTE: OK
    best_dev_mse = 1e10
    while True:
        learner.step()
        steps = learner.state["num_steps"].numpy()

        if steps % FLAGS.evaluate_every == 0:
            eval_results = {}
            if dev_dataset is not None:
                eval_results = {"dev_mse": learner.cal_validation_err(dev_dataset)}
            eval_results.update(
                ope_evaluation(
                    value_func=value_func,
                    policy_net=target_policy_net,
                    environment=environment,
                    num_init_samples=FLAGS.evaluate_init_samples,
                    discount=problem_config["discount"],
                    counter=eval_counter,
                )
            )
            eval_logger.write(eval_results)

            if eval_results["dev_mse"][0] < best_dev_mse:
                best_dev_mse = eval_results["dev_mse"][0].numpy()
                results["best_val_loss"] = best_dev_mse
                results["best_Q0_mean"] = eval_results["Q0_mean"]
                results["best_Q0_std_err"] = eval_results["Q0_std_err"]
                results["Best_Bellman_Residual_MSE"] = eval_results["Bellman_Residual_MSE"]

        if steps >= FLAGS.max_steps:
            break

    METRICS_PATH = RESULTS_PATH / "results_augspeciv_final.csv"
    try:
        df = pd.read_csv(METRICS_PATH)
        df = pd.concat([df, pd.DataFrame(data=results, index=[0])], ignore_index=True)
        df.to_csv(METRICS_PATH, index=False)
    except FileNotFoundError:
        pd.DataFrame(data=results, index=[0]).to_csv(METRICS_PATH, index=False)


if __name__ == "__main__":
    app.run(main)

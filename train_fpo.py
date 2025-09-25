import torch
import numpy as np
import json
from collections import defaultdict

from flow_policy import fpo, rollouts
from dataclasses import replace

import gymnasium as gym

import optree
optree.register_pytree_node(
    np.ndarray,
    flatten_func=lambda x: ([], x),
    unflatten_func=lambda aux, _: aux,
    namespace="numpy",
)

env_name = 'Pendulum-v1'
env = gym.vector.SyncVectorEnv(
    [lambda: gym.make(env_name) for _ in range(2048)],
    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
)

config = fpo.FpoConfig()
print(config)

agent_state = fpo.FpoState.init(env=env, config=config)
rollout_state = rollouts.BatchedRolloutState.init(env=env, num_envs=2048)

metrics_per_step = defaultdict(list)

outer_iters = 10 * config.num_timesteps // config.iterations_per_env // config.num_envs
eval_iters = set(np.arange(0, outer_iters - 1, config.num_evals, dtype=int))
for i in range(outer_iters):
    rollout_state, transitions = rollout_state.rollout(
        agent_state=agent_state,
        iterations_per_env=config.iterations_per_env,
        episode_length=config.episode_length,
        deterministic=False,
    )
    print(f"Iteration {i}, reward mean: {np.mean(transitions.reward)}.", flush=True)
    agent_state, metrics = agent_state.training_step(transitions)
    for k, v in metrics.items():
        metrics_per_step[k].append(v)

    if i in eval_iters:
        eval_num_env = 128
        eval_env = gym.vector.SyncVectorEnv(
            [lambda: gym.make(env_name) for _ in range(eval_num_env)],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )
        eval_outputs = rollouts.eval_policy(
            agent_state,
            eval_env,
            eval_num_env,
            max_episode_length=config.episode_length,
        )
        eval_env.close()

        s_np = {k: np.array(v) for k, v in eval_outputs.scalar_metrics.items()}
        print(f"Eval metrics at iteration {i}/{outer_iters}:")
        print(
            f" Reward: {s_np['reward_mean']:.3f} +/- {s_np['reward_std']:.3f}", flush=True
        )

        torch.save(agent_state.nets.state_dict(), f"./save/pendulum-v1_gaussian/fpo_{env_name}_iter{i}.pt")
json.dump(metrics_per_step, open(f"./save/fpo_gaussian_{env_name}_metrics.json", "w"))
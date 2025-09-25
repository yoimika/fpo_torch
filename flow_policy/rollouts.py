from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, Self
import gymnasium as gym
import numpy as np
# from copy import deepcopy as dc

import optree
import optree.dataclasses

from tqdm import tqdm

@optree.dataclasses.dataclass(namespace="numpy")
class TransitionStruct[TActionInfo]:
    obs: np.ndarray
    next_obs: np.ndarray
    action: np.ndarray
    action_info: TActionInfo
    reward: np.ndarray
    truncation: np.ndarray
    discount: np.ndarray

    def prepare_minibatches(
        self,
        num_minibatches: int,
        minibatch_size: int,
    ) -> Self:
        (T, num_envs, obs_dim) = self.obs.shape
        del obs_dim
        subseq_count = num_minibatches * minibatch_size
        subseq_length = (T * num_envs) // subseq_count
        shuffled_indices = np.random.permutation(subseq_count)

        def prepare_field(x: np.ndarray) -> np.ndarray:
            suffix = x.shape[2:]
            x = x.swapaxes(0, 1)
            x = x.reshape((-1, subseq_length) + suffix)
            x = x[shuffled_indices, ...]
            x = x.reshape((num_minibatches, minibatch_size, subseq_length) + suffix)
            x = x.swapaxes(1, 2)
            assert x.shape == (num_minibatches, subseq_length, minibatch_size) + suffix
            return x
        
        return optree.tree_map(prepare_field, self, namespace="numpy", is_leaf=lambda n: isinstance(n, np.ndarray))

class AgentState[TActionInfo](Protocol):
    env: gym.Env

    def sample_action(
        self, obs: np.ndarray, deterministic: bool
    ) -> tuple[np.ndarray, TActionInfo]:
        ...


@dataclass
class EvalOutputs:
    scalar_metrics: dict[str, np.ndarray]
    histogram_metrics: dict[str, np.ndarray]
    actions: np.ndarray
    action_timestep_mask: np.ndarray

def eval_policy(
    agent_state: AgentState,
    eval_env: gym.Env,
    num_envs: int,
    max_episode_length: int = 1000,
) -> EvalOutputs:
    rollout_state = BatchedRolloutState.init(eval_env, num_envs)

    _, transitions = rollout_state.rollout(
        agent_state=agent_state,
        episode_length=max_episode_length,
        iterations_per_env=max_episode_length,
        auto_reset=True,
        deterministic=True,
    )
    valid_mask = transitions.discount > 0.0

    rewards = np.sum(transitions.reward, axis=0)/(max_episode_length/200)

    steps = np.sum(valid_mask, axis=0)

    scalar_metrics = {
        "reward_mean": np.mean(rewards),
        "reward_std": np.std(rewards),
        "reward_max": np.max(rewards),
        "reward_min": np.min(rewards),
        "steps_mean": np.mean(steps),
        "steps_std": np.std(steps),
        "steps_max": np.max(steps),
        "steps_min": np.min(steps),
    }

    histogram_metrics = {
        "reward": rewards.flatten(),
        "steps": steps.flatten(),
    }

    return EvalOutputs(
        scalar_metrics=scalar_metrics,
        histogram_metrics=histogram_metrics,
        actions=transitions.action,
        action_timestep_mask=valid_mask,
    )



@dataclass
class EnvState:
    obs: np.ndarray
    reward: np.ndarray
    done : np.ndarray

@dataclass
class BatchedRolloutState:
    env: gym.Env
    env_state: EnvState
    first_obs: np.ndarray
    # first_data: np.ndarray
    steps: np.ndarray
    num_envs: int

    @staticmethod
    def init(env: gym.Env, num_envs: int) -> BatchedRolloutState:
        first_obs, _ = env.reset()
        assert isinstance(first_obs, np.ndarray)
        assert first_obs.shape[0] == num_envs
        return BatchedRolloutState(
            env=env,
            env_state=EnvState(
                obs=first_obs,
                reward=np.zeros((num_envs,), dtype=np.float32),  # type: ignore
                done=np.zeros((num_envs,)),  # type: ignore
            ),
            first_obs=first_obs,
            steps=np.zeros((num_envs,)),  # type: ignore
            num_envs=num_envs,
        )
    
    def rollout[TActionInfo](
        self,
        agent_state: AgentState[TActionInfo],
        episode_length: int,
        iterations_per_env: int,
        auto_reset: bool = True,
        deterministic: bool = False,
    ) -> tuple["BatchedRolloutState", TransitionStruct[TActionInfo]]:
        def env_step(state: "BatchedRolloutState", _):
            action, action_info = agent_state.sample_action(
                state.env_state.obs, deterministic=deterministic
            )

            # Add small noise to action for exploration N(0, 0.1)
            env_action = 2 * np.tanh(action) 
            if not deterministic:
                env_action += np.random.randn(*action.shape) * np.sqrt(0.3)
                env_action = np.clip(env_action, -2, 2)
            new_obs, reward, terminated, truncated, info = state.env.step(env_action)
            done = np.logical_or(terminated, truncated) 
            next_obs = new_obs.copy()
            if 'final_obs' in info:
                assert done.any(), "final_obs should only be present if an episode terminated"
                final_obs_array = info['final_obs'][done]
                final_obs = np.stack(final_obs_array)
                next_obs[done] = final_obs
                
            assert isinstance(next_obs, np.ndarray)

            next_steps = state.steps + 1
            truncation = next_steps >= episode_length
            done_env = done.astype(bool)
            done_or_tr = np.logical_or(done_env, truncation)
            discount = 1.0 - done_or_tr.astype(np.float32)

            transition = TransitionStruct(
                obs=state.env_state.obs,
                next_obs=next_obs,
                action=action,
                action_info=action_info,
                reward=reward,
                truncation=truncation.astype(np.float32),
                discount=discount,
            )

            next_state = state
            # Auto reset here
            # Env: gym.Env
            next_state = replace(
                next_state,
                env_state=EnvState(
                    obs=new_obs,
                    reward=reward,
                    done=np.zeros_like(done),
                ),
                steps=np.where(done_or_tr, 0, state.steps + 1)
            )
            
            return next_state, transition
        
        traj = []
        iteractions_per_env = iterations_per_env + 1
        qbar = tqdm(total=iterations_per_env, desc="Rollout", leave=False)
        while iteractions_per_env := iteractions_per_env - 1:
            self, transition = env_step(self, None)
            traj.append(transition)
            qbar.update(1)
        qbar.close()
        
        # Stack trajectories manually to mimic jax.lax.scan behavior
        def stack_field(x):
            return np.stack(x, axis=0)
        
        # Extract each field from the list of transitions and stack them
        obs_list = [t.obs for t in traj]
        next_obs_list = [t.next_obs for t in traj]
        action_list = [t.action for t in traj]
        action_info_list = [t.action_info for t in traj]
        reward_list = [t.reward for t in traj]
        truncation_list = [t.truncation for t in traj]
        discount_list = [t.discount for t in traj]
        
        # Create stacked transition
        traj_stacked = TransitionStruct(
            obs=stack_field(obs_list),
            next_obs=stack_field(next_obs_list),
            action=stack_field(action_list),
            action_info=action_info_list[0].__class__(
                loss_eps=stack_field([ai.loss_eps for ai in action_info_list]),
                loss_t=stack_field([ai.loss_t for ai in action_info_list]),
                initial_cfm_loss=stack_field([ai.initial_cfm_loss for ai in action_info_list]),
            ),
            reward=stack_field(reward_list),
            truncation=stack_field(truncation_list),
            discount=stack_field(discount_list),
        )
        
        return self, traj_stacked
    

def compute_gae(
    truncation: np.ndarray,  # (T, B)
    discount: np.ndarray,  # (T, B)
    rewards: np.ndarray,  # (T, B)
    values: np.ndarray,  # (T, B)
    bootstrap_value: np.ndarray,  # (1, B)
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes `(values, advantages)` via GAE."""
    # Truncation True -> truncated 
    # Truncation False -> not truncated
    # So we want to mask out the advantages when truncation is True
    trunc_mask = 1 - truncation

    values_t_plus_1 = np.concatenate([values[1:], bootstrap_value], axis=0)
    deltas = rewards + discount * values_t_plus_1 - values

    # We don't compute values for the "next observation" of truncated
    # timesteps, so we shouldn't compute TD errors.
    deltas = deltas * trunc_mask
    accum_scale = discount * gae_lambda * trunc_mask

    # Replace jax.lax.scan with numpy implementation
    vs_minus_v_xs = np.zeros_like(deltas)
    acc = np.zeros_like(bootstrap_value.squeeze(axis=0))
    
    # Reverse iteration to simulate jax.lax.scan with reverse=True
    for t in range(deltas.shape[0] - 1, -1, -1):
        delta_t = deltas[t]
        accum_scale_t = accum_scale[t]
        
        # discount_t is typically the constant gamma. It's set to 0 for
        # "done state" episodes.
        acc = delta_t + accum_scale_t * acc
        vs_minus_v_xs[t] = acc

    gae_values = vs_minus_v_xs + values
    gae_values_t_plus_1 = np.concatenate([gae_values[1:], bootstrap_value], axis=0)
    advantages = rewards + discount * gae_values_t_plus_1 - values

    # No advantage estimated for the final timestep of truncated episodes, since
    # the value estimate for the next observation is wrong.
    advantages = advantages * trunc_mask
    
    return gae_values, advantages 



if __name__ == "__main__":
    import gymnasium as gym

    env_name = "CartPole-v1"
    env = gym.vector.SyncVectorEnv(
        [lambda: gym.make(env_name) for _ in range(4)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
    )

    batched_rollout_state = BatchedRolloutState.init(env, num_envs=4)
    print(batched_rollout_state)


    # Verify the compute gae function
    # Verified result: Approved
    np.random.seed(0)
    # Test compute gae function
    T, B = 5, 3
    rewards = np.random.randn(T, B).astype(np.float32)
    values = np.random.randn(T, B).astype(np.float32)
    truncation = np.random.rand(T, B) < 0.2
    discount = 0.99 * np.ones((T, B), dtype=np.float32)
    bootstrap_value = np.random.randn(1, B).astype(np.float32)
    print(rewards.min(), rewards.max())
    gae_values, advantages = compute_gae(
        truncation=truncation,
        discount=discount,
        rewards=rewards,
        values=values,
        bootstrap_value=bootstrap_value,
        gae_lambda=0.95,
    )
    print(gae_values)
    print(advantages)

from __future__ import annotations

from flow_policy.networks import make_mlp
import torch
from torch import nn
from torch import Tensor
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from dataclasses import dataclass, field, replace
from typing import Literal, Self

from flow_policy.utils import RunningStats
from flow_policy import rollouts
import gymnasium as gym

from tqdm import tqdm
import optree

@dataclass
class FpoConfig:
    # Flow parameters.
    flow_steps: int = field(default=10)
    output_mode: Literal["u", "u_but_supervise_as_eps"] = field(
        default="u_but_supervise_as_eps"
    )
    timestep_embed_dim: int = field(default=8)
    """"Must be divisible by 2."""
    n_samples_per_action: int = field(default=8)
    average_losses_before_exp: bool = field(default=True)

    discretize_t_for_training: bool = field(default=True)
    feather_std: float = 0.0
    policy_mlp_output_scale: float = 0.25

    loss_mode: Literal["fpo", "denoising_mdp"] = field(default="fpo")
    final_steps_only: bool = field(default=False)

    # Fixed noise level for sampling via denoising MDP. This is used for
    # DDPO-style policy updates.
    sde_sigma: float = 0.0

    clipping_epsilon: float = 0.05

    # Based on Brax PPO config:
    batch_size: int = field(default=1024)
    discounting: float = 0.995
    episode_length: int = 1000
    learning_rate: float = 3e-4
    normalize_observations: bool = field(default=False)
    num_envs: int = field(default=2048)
    num_evals: int = field(default=10)
    num_minibatches: int = field(default=32)
    num_timesteps: int = field(default=60_000_000)
    num_updates_per_batch: int = field(default=16)
    reward_scaling: float = 10.0
    unroll_length: int = field(default=30)

    gae_lambda: float = 0.95
    normalize_advantage: bool = field(default=True)
    value_loss_coeff: float = 0.25

    def __post_init__(self):
        # 这是因为 time embed 用的是 cos 和 sin embedding
        assert self.timestep_embed_dim % 2 == 0, "timestep_embed_dim must be divisible by 2"
    
    @property
    def iterations_per_env(self) -> int :
        return (
            self.num_minibatches * self.batch_size * self.unroll_length
        ) // self.num_envs

@optree.dataclasses.dataclass(namespace="numpy")
class FpoActionInfo:
    loss_eps: np.ndarray  # (*, sample_dim, action_dim)
    loss_t: np.ndarray# (*, sample_dim, 1)
    initial_cfm_loss: np.ndarray  # (*,)


class FpoNet(nn.Module):
    def __init__(self, actor_net, critic_net):
        super(FpoNet, self).__init__()
        self.actor_net = actor_net
        self.critic_net = critic_net

@dataclass
class FlowSchedule:
    t_current: np.ndarray 
    t_next: np.ndarray  

FpoTransition = rollouts.TransitionStruct[FpoActionInfo]

@dataclass
class FpoState:

    env: gym.Env
    config: FpoConfig
    nets: FpoNet
    opt: torch.optim.Optimizer
    obs_stats: RunningStats

    @staticmethod
    def init(env: gym.Env, config: FpoConfig) -> FpoState:
        obs_size = env.observation_space.shape[-1]
        action_size = env.action_space.shape[-1]
        assert isinstance(obs_size, int)

        actor_net = make_mlp(
            (
                obs_size + action_size + config.timestep_embed_dim,
                32,
                32,
                32,
                32,
                action_size,
            ),
        )
        critic_net = make_mlp((obs_size, 256, 256, 256, 256, 256, 1))

        net = FpoNet(actor_net=actor_net, critic_net=critic_net).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=config.learning_rate)
        return FpoState(
            env=env,
            config=config,
            nets=net,
            obs_stats=RunningStats.init((obs_size,)),
            opt=opt,
        )

    def embed_timestep(self, t: np.ndarray) -> np.ndarray:
        assert t.shape[-1] == 1
        freqs = 2 ** np.arange(self.config.timestep_embed_dim // 2) * np.pi
        scaled_t = t * freqs
        out = np.concatenate([np.cos(scaled_t), np.sin(scaled_t)], axis=-1)
        assert out.shape == (*t.shape[:-1], self.config.timestep_embed_dim)
        return out
    
    def get_schedule(self) -> FlowSchedule:
        """Generate schedule for flow timesteps from 1 to 0."""
        # Generate timesteps from 1 to 0 (reverse flow)
        t_values = np.linspace(1.0, 0.0, self.config.flow_steps + 1)
        t_current = t_values[:-1]
        return FlowSchedule(
            t_current=t_current,
            t_next=t_values[1:],
        )

    def _compute_cfm_loss(
        self,
        obs_norm: np.ndarray,
        action: np.ndarray,
        eps: np.ndarray,
        t: np.ndarray,
    ) -> Tensor:
        (*batch_dims, action_dim) = action.shape
        samples_dim = self.config.n_samples_per_action
        obs_dim = self.env.observation_space.shape[-1]
        sample_shape = (*batch_dims, samples_dim)
        assert eps.shape == (*batch_dims, samples_dim, action_dim)
        assert t.shape == (*batch_dims, samples_dim, 1)
        x_t = t * eps + (1.0 - t) * action[..., None, :]
        obs = np.broadcast_to(obs_norm[..., None, :], (*sample_shape, obs_dim))
        embed_t = self.embed_timestep(t)

        inputs = (
            torch.tensor(obs, dtype=torch.float32),
            torch.tensor(x_t, dtype=torch.float32),
            torch.tensor(embed_t, dtype=torch.float32),
        )
        network_pred: Tensor = (
            self.nets.actor_net(
                torch.concat(inputs, dim=-1).to(device)
            )
            * self.config.policy_mlp_output_scale
        ).cpu()

        if self.config.output_mode == "u":
            velocity_pred: Tensor = network_pred
            velocity_gt: Tensor = torch.tensor(eps - action[..., None, :], dtype=torch.float32)
            out = torch.mean((velocity_pred - velocity_gt) ** 2, dim=-1)
        elif self.config.output_mode == "u_but_supervise_as_eps":
            tensor_x_t = torch.tensor(x_t, dtype=torch.float32)
            tensor_t = torch.tensor(t, dtype=torch.float32)
            tensor_eps = torch.tensor(eps, dtype=torch.float32)

            velocity_pred: Tensor = network_pred
            x0_pred: Tensor = tensor_x_t - tensor_t * velocity_pred
            x1_pred: Tensor = x0_pred + velocity_pred
            out = torch.mean((tensor_eps - x1_pred) ** 2, dim=-1)
        else:
            raise NotImplementedError(f"Unknown output mode {self.config.output_mode}")
        
        assert out.shape == (*batch_dims, samples_dim)
        return out
        
    
    def sample_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> tuple[np.ndarray, FpoActionInfo]:
        """Sample an action from the policy given an observation."""
        if self.config.normalize_observations:
            obs_norm = (obs - self.obs_stats.mean) / self.obs_stats.std
        else:
            obs_norm = obs

        (*batch_dims, obs_dim) = obs.shape
        assert obs_dim == self.env.observation_space.shape[-1]
        action_size = self.env.action_space.shape[-1]

        def euler_step(x_t: np.ndarray, t_current: float, t_next: float, noise: np.ndarray) -> np.ndarray:
            """Single Euler step for the flow."""
            dt = t_next - t_current
            t_embed = self.embed_timestep(np.full((*batch_dims, 1), t_current))

            inputs = (
                torch.tensor(obs_norm, dtype=torch.float32),
                torch.tensor(x_t, dtype=torch.float32),
                torch.tensor(t_embed, dtype=torch.float32),
            )
            with torch.no_grad():
                velocity = (
                    self.nets.actor_net(
                        torch.concat(inputs, dim=-1).to(device)
                    ) * self.config.policy_mlp_output_scale
                ).cpu().numpy()

            x_t_next = x_t + dt * velocity + self.config.sde_sigma * noise
            return x_t_next

        # Generate schedule from t=1 to t=0
        schedule = self.get_schedule()
        noise_path = np.random.normal(size=(self.config.flow_steps, *batch_dims, action_size))
        x_t = np.random.normal(size=(*batch_dims, action_size))
        
        # Run the flow
        for i in range(self.config.flow_steps):
            t_current = schedule.t_current[i]
            t_next = schedule.t_next[i]
            noise = noise_path[i]
            x_t = euler_step(x_t, t_current, t_next, noise)
        
        x0 = x_t
        if not deterministic:
            x0 = x0 + np.random.normal(size=(*batch_dims, action_size)) * self.config.feather_std

        # Create action info for FPO loss
        sample_shape = (*batch_dims, self.config.n_samples_per_action)
        eps = np.random.normal(size=(*sample_shape, action_size))
        
        if self.config.discretize_t_for_training:
            t_indices = np.random.randint(0, self.config.flow_steps, size=(*sample_shape, 1))
            t = schedule.t_current[t_indices]
        else:
            t = np.random.uniform(0.0, 1.0, size=(*sample_shape, 1))
        
        initial_cfm_loss = self._compute_cfm_loss(obs_norm, x0, eps=eps, t=t)

        return x0, FpoActionInfo(
            loss_eps=eps,
            loss_t=t,
            initial_cfm_loss=initial_cfm_loss.detach().cpu().numpy(),
        )
    
    def training_step(self, transitions: FpoTransition) -> tuple[FpoState, dict[str, np.ndarray]]:
        """One full training step over transitions."""
        # We're use a (T, B) shape convention, corresponding to a "scan of the
        # vmap" and not a "vmap of the scan".
        config = self.config
        assert transitions.reward.shape == (config.iterations_per_env, config.num_envs)

        # Update observation statistics.
        state = self
        if config.normalize_observations:
            state = replace(state, obs_stats=state.obs_stats.update(transitions.obs))
        
        def step_batch(state: FpoState, _) -> tuple[FpoState, dict[str, np.ndarray]]:
            """Process all minibatches for one update step."""
            # Prepare fresh minibatches with random shuffling for this update
            minibatched_transitions = transitions.prepare_minibatches(
                config.num_minibatches, config.batch_size
            )
            
            batch_metrics = {}
            
            # Process each minibatch in this update
            for minibatch_idx in range(config.num_minibatches):
                # Extract single minibatch
                minibatch = type(transitions)(
                    obs=minibatched_transitions.obs[minibatch_idx],
                    next_obs=minibatched_transitions.next_obs[minibatch_idx], 
                    action=minibatched_transitions.action[minibatch_idx],
                    action_info=type(minibatched_transitions.action_info)(
                        loss_eps=minibatched_transitions.action_info.loss_eps[minibatch_idx],
                        loss_t=minibatched_transitions.action_info.loss_t[minibatch_idx],
                        initial_cfm_loss=minibatched_transitions.action_info.initial_cfm_loss[minibatch_idx],
                    ),
                    reward=minibatched_transitions.reward[minibatch_idx],
                    truncation=minibatched_transitions.truncation[minibatch_idx],
                    discount=minibatched_transitions.discount[minibatch_idx],
                )
                
                # Update state with this minibatch
                state, metrics = state._step_minibatch(minibatch)
                
                # Accumulate metrics from this minibatch
                for key, value in metrics.items():
                    if key not in batch_metrics:
                        batch_metrics[key] = []
                    batch_metrics[key].append(value)
            
            # Average metrics across all minibatches in this update
            averaged_metrics = {key: np.mean(values) for key, values in batch_metrics.items()}
            return state, averaged_metrics
        
        # Do N updates over the full batch of transitions.
        # This mimics the outer jax.lax.scan in the original code
        all_update_metrics = {}
        tbar = tqdm(range(config.num_updates_per_batch), desc="FPO Updates")
        for update_idx in tbar:
            state, update_metrics = step_batch(state, None)
            
            # Store metrics from this update
            for key, value in update_metrics.items():
                if key not in all_update_metrics:
                    all_update_metrics[key] = []
                all_update_metrics[key].append(value)
        tbar.close()
        # Final metrics: average across all updates
        final_metrics = {key: np.mean(values) for key, values in all_update_metrics.items()}
        
        return state, final_metrics

    def _step_minibatch(
        self, transitions: FpoTransition
    ) -> tuple[Self, dict[str, np.ndarray]]:
        """One training step over a minibatch of transitions."""
        
        assert transitions.reward.shape == (
            self.config.unroll_length,
            self.config.batch_size
        )
        loss, metrics = FpoState._compute_fpo_loss(self, transitions)
        assert isinstance(loss, torch.Tensor)
        assert isinstance(metrics, dict)
        
        self.opt.zero_grad()
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(self.nets.parameters(), 0.5)
        self.opt.step()

        # Convert metrics to numpy
        metrics_np = {k: np.array(v) for k, v in metrics.items()}
        metrics_np["loss"] = loss.detach().cpu().numpy()

        return self, metrics_np
    
    def _compute_fpo_loss(
        self, transitions: FpoTransition
    ) -> tuple[Tensor, dict[str, np.ndarray]]:
        (timesteps, batch_dim) = transitions.reward.shape
        assert transitions.obs.shape == (
            timesteps,
            batch_dim,
            self.env.observation_space.shape[-1],
        )
        assert transitions.action.shape == (
            timesteps,
            batch_dim,
            self.env.action_space.shape[-1],
        )

        metrics = dict[str, np.ndarray]()

        if self.config.normalize_observations:
            obs_norm = (transitions.obs - self.obs_stats.mean) / self.obs_stats.std
        else:
            obs_norm = transitions.obs

        value_pred: Tensor = self.nets.critic_net(
            torch.tensor(obs_norm, dtype=torch.float32, device=device)
        ).squeeze(-1).cpu()
        assert value_pred.shape == (timesteps, batch_dim)

        bootstrap_obs_norm = (
            transitions.next_obs[-1:, :, :] - self.obs_stats.mean
        ) / self.obs_stats.std if self.config.normalize_observations else transitions.next_obs[-1:, :, :]
        bootstrap_value: Tensor = self.nets.critic_net(
            torch.tensor(bootstrap_obs_norm, dtype=torch.float32, device=device)
        ).squeeze(-1).cpu()
        assert bootstrap_value.shape == (1, batch_dim)

        with torch.no_grad():
            gae_vs, gae_advantages = rollouts.compute_gae(
                truncation=transitions.truncation,
                discount=transitions.discount * self.config.discounting,
                rewards=transitions.reward * self.config.reward_scaling,
                values=value_pred.detach().cpu().numpy(),
                bootstrap_value=bootstrap_value.detach().cpu().numpy(),
                gae_lambda=self.config.gae_lambda,
            )
            gae_vs: Tensor = torch.tensor(gae_vs, dtype=torch.float32)
            gae_advantages: Tensor = torch.tensor(gae_advantages, dtype=torch.float32)

            metrics["advantages_mean"] = gae_advantages.mean().item()
            metrics["advantages_std"] = gae_advantages.std().item()
            metrics["advantages_min"] = gae_advantages.min().item()
            metrics["advantages_max"] = gae_advantages.max().item()
        
        if self.config.normalize_advantage:
            gae_advantages = (gae_advantages - gae_advantages.mean()) / (
                gae_advantages.std() + 1e-8
            )

        assert isinstance(transitions.action_info, FpoActionInfo)

        assert transitions.action_info.loss_eps.shape == (
            timesteps,
            batch_dim,
            self.config.n_samples_per_action,
            self.env.action_space.shape[-1],
        )
        assert transitions.action_info.loss_t.shape == (
            timesteps,
            batch_dim,
            self.config.n_samples_per_action,
            1,
        )
        assert transitions.action_info.initial_cfm_loss.shape == (
            timesteps,
            batch_dim,
            self.config.n_samples_per_action,
        )

        cfm_loss: Tensor = self._compute_cfm_loss(
            obs_norm,
            transitions.action,
            eps=transitions.action_info.loss_eps,
            t=transitions.action_info.loss_t,
        )
        assert cfm_loss.shape == transitions.action_info.initial_cfm_loss.shape

        initial_cfm_loss: Tensor = torch.tensor(
            transitions.action_info.initial_cfm_loss, dtype=torch.float32
        )
        if self.config.average_losses_before_exp:
            rho_s: Tensor = torch.exp(
                torch.mean(
                    initial_cfm_loss,
                    axis=-1,
                    keepdim=True,
                ) - torch.mean(
                    cfm_loss,
                    axis=-1,
                    keepdim=True,
                )
            )
            assert rho_s.shape == (timesteps, batch_dim, 1)
        else:
            rho_s: Tensor = torch.exp(
                torch.clip(
                    initial_cfm_loss - cfm_loss, -3.0, 3.0
                )
            )
            assert rho_s.shape == (
                timesteps,
                batch_dim,
                self.config.n_samples_per_action,
            )
        
        assert gae_advantages.shape == (timesteps, batch_dim)

        surrogate_loss1: Tensor = rho_s * gae_advantages[..., None]
        surrogate_loss2: Tensor = (
            torch.clip(
                rho_s,
                1 - self.config.clipping_epsilon,
                1 + self.config.clipping_epsilon,
            )
            * gae_advantages[..., None]
        )

        assert surrogate_loss1.shape == rho_s.shape
        assert surrogate_loss2.shape == rho_s.shape

        policy_loss: Tensor = - torch.mean(torch.minimum(surrogate_loss1, surrogate_loss2))

        metrics["clipped_ratio_mean"] = torch.mean(
            (torch.abs(rho_s - 1.0) > self.config.clipping_epsilon).float()
        ).item()
        metrics["policy_ratio_mean"] = torch.mean(rho_s).item()
        metrics["policy_ratio_min"] = torch.min(rho_s).item()
        metrics["policy_ratio_max"] = torch.max(rho_s).item()
        metrics["policy_loss"] = policy_loss.item()
        metrics["surrogate_loss1_mean"] = torch.mean(surrogate_loss1).item()
        metrics["surrogate_loss2_mean"] = torch.mean(surrogate_loss2).item()

        # Log action distribution statistics
        metrics["action_min"] = torch.min(torch.tensor(transitions.action)).item()
        metrics["action_max"] = torch.max(torch.tensor(transitions.action)).item()


        value_error: Tensor = (gae_vs - value_pred) * (1 - torch.tensor(transitions.truncation, dtype=torch.float32))

        # Value function statistics
        metrics["value_mean"] = torch.mean(value_pred).item()
        metrics["value_std"] = torch.std(value_pred).item()
        metrics["value_min"] = torch.min(value_pred).item()
        metrics["value_max"] = torch.max(value_pred).item()
        metrics["value_target_mean"] = torch.mean(gae_vs).item()
        metrics["value_error_mean"] = torch.mean(value_error).item()
        metrics["value_error_std"] = torch.std(value_error).item()

        value_loss: Tensor = torch.mean(value_error**2) * self.config.value_loss_coeff
        metrics["v_loss"] = value_loss.item()

        total_loss: Tensor = policy_loss + value_loss

        return total_loss, metrics

if __name__ == "__main__":
    config = FpoConfig()
    env = gym.make_vec("Pendulum-v1", num_envs=2048)
    fpo_state = FpoState.init(env, config)
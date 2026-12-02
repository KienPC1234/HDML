from __future__ import annotations

import logging
from typing import Any
import gymnasium as gym
import numpy as np
import torch

from hdml.models.hdml_model import HDMLModel
from hdml.evaluation.perturbations import SensorNoisePerturbation, ForceImpulsePerturbation
from hdml.evaluation.pace_controller import PACEController
from hdml.utils.metrics import compute_action_smoothness, compute_action_rate_of_change

logger = logging.getLogger(__name__)


class HDMLEvaluator:
    """Evaluates HDML policy in closed-loop MuJoCo continuous control simulations."""

    def __init__(
        self,
        model: HDMLModel,
        env_name: str = "Ant-v5",
        context_length: int = 20,
        target_return: float = 5000.0,
        scale_return: float = 1000.0,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()

        self.env_name = env_name
        self.context_length = context_length
        self.target_return = target_return
        self.scale_return = scale_return

        self.state_mean = state_mean
        self.state_std = state_std

    def evaluate_episode(
        self,
        env: gym.Env[Any, Any],
        seed: int = 42,
        sensor_noise: SensorNoisePerturbation | None = None,
        force_perturb: ForceImpulsePerturbation | None = None,
        max_steps: int = 1000,
        macro_interval: int = 1,
        pace_controller: PACEController | None = None,
    ) -> dict[str, Any]:
        """Run a single closed-loop evaluation episode with optional hierarchical decoupling.

        Args:
            env: Active Gymnasium simulation environment.
            seed: Environment reset seed.
            sensor_noise: Optional sensor noise generator.
            force_perturb: Optional force impulse generator.
            max_steps: Maximum allowable episode steps.
            macro_interval: Number of micro-steps per Mamba macro-planning invocation (1 = synchronous, >1 = two-tier hierarchical control).
            pace_controller: Optional Phase-Aware Chunk Execution controller to monitor state deviation.

        Returns:
            Dictionary containing episodic return, length, actions, and metrics.
        """
        if macro_interval < 1:
            raise ValueError("macro_interval must be >= 1")
        obs, _ = env.reset(seed=seed)
        obs_dim = env.observation_space.shape[0]  # type: ignore
        act_dim = env.action_space.shape[0]        # type: ignore

        # Prepare state normalization
        st_mean = self.state_mean if self.state_mean is not None else np.zeros(obs_dim, dtype=np.float32)
        st_std = self.state_std if self.state_std is not None else np.ones(obs_dim, dtype=np.float32)

        # Rolling history buffers for context window
        history_states: list[np.ndarray] = []
        history_actions: list[np.ndarray] = []
        history_rtgs: list[float] = []
        history_timesteps: list[int] = []

        ep_actions: list[np.ndarray] = []
        ep_rewards: list[float] = []

        target_rtg = self.target_return
        # CfC state is carried across control steps and reset only when a new
        # episode starts, matching the step-by-step application of the same
        # recurrence used on full sequences during training.
        cfc_hx: torch.Tensor | None = None
        current_subgoal: torch.Tensor | None = None
        current_latent: torch.Tensor | None = None
        if pace_controller is not None:
            pace_controller.reset()
            if macro_interval == 1:
                logger.info(
                    "PACE monitor inactive: macro_interval=1 already replans every step"
                )

        for t in range(max_steps):
            raw_obs = np.asarray(obs, dtype=np.float32)
            if sensor_noise is not None:
                raw_obs = sensor_noise.apply(raw_obs)

            norm_obs = (raw_obs - st_mean) / st_std
            scaled_rtg = target_rtg / self.scale_return

            history_states.append(norm_obs)
            history_rtgs.append(scaled_rtg)
            history_timesteps.append(t)
            if len(history_actions) == 0:
                history_actions.append(np.zeros(act_dim, dtype=np.float32))

            t_states, t_actions, t_rtgs, t_timesteps = self._context_tensors(
                history_states, history_actions, history_rtgs, history_timesteps
            )
            t_prop_current = torch.from_numpy(norm_obs).unsqueeze(0).to(self.device)

            action_tensor, cfc_hx, current_subgoal, current_latent = self._select_action(
                t=t,
                macro_interval=macro_interval,
                t_states=t_states,
                t_actions=t_actions,
                t_rtgs=t_rtgs,
                t_timesteps=t_timesteps,
                t_prop_current=t_prop_current,
                scaled_rtg=scaled_rtg,
                cfc_hx=cfc_hx,
                current_subgoal=current_subgoal,
                current_latent=current_latent,
                pace_controller=pace_controller,
            )
            action = self._tensor_to_action(action_tensor)

            # Apply force perturbation if active
            exec_action = action
            if force_perturb is not None:
                exec_action = force_perturb.apply_action_perturbation(action)

            next_obs, reward, terminated, truncated, _ = env.step(exec_action)

            ep_actions.append(action)
            ep_rewards.append(float(reward))
            target_rtg -= float(reward)

            # Update action history with the actual action taken (the input action at
            # the final context position is thus a_{t-1}, matching the training
            # causal action-input convention).
            history_actions.append(action)

            obs = next_obs
            done = terminated or truncated
            if done:
                break

        actions_arr = np.array(ep_actions, dtype=np.float32)
        total_return = float(sum(ep_rewards))
        smoothness = compute_action_smoothness(actions_arr)
        rate_of_change = compute_action_rate_of_change(actions_arr)
        pace_stats = (
            pace_controller.statistics()
            if pace_controller is not None
            else {
                "threshold": None,
                "deviation_triggers": 0,
                "expiry_triggers": 0,
                "total_triggers": 0,
                "events": [],
            }
        )
        if pace_stats["total_triggers"] > 0:
            logger.info(
                "PACE episode summary: %d deviation trigger(s), %d expiry trigger(s); steps=%s",
                pace_stats["deviation_triggers"],
                pace_stats["expiry_triggers"],
                [event["step"] for event in pace_stats["events"]],
            )

        return {
            "episode_return": total_return,
            "episode_length": len(ep_rewards),
            "action_smoothness": smoothness,
            "action_rate_of_change": rate_of_change,
            "pace": pace_stats,
        }

    def _context_tensors(
        self,
        history_states: list[np.ndarray],
        history_actions: list[np.ndarray],
        history_rtgs: list[float],
        history_timesteps: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the causal context window tensors (no artificial zero-padding)."""
        ctx_len = min(len(history_states), self.context_length)
        ctx_states = np.array(history_states[-ctx_len:], dtype=np.float32)
        ctx_actions = np.array(history_actions[-ctx_len:], dtype=np.float32)
        ctx_rtgs = np.array(history_rtgs[-ctx_len:], dtype=np.float32).reshape(-1, 1)
        ctx_timesteps = np.array(history_timesteps[-ctx_len:], dtype=np.int64)
        return (
            torch.from_numpy(ctx_states).unsqueeze(0).to(self.device),
            torch.from_numpy(ctx_actions).unsqueeze(0).to(self.device),
            torch.from_numpy(ctx_rtgs).unsqueeze(0).to(self.device),
            torch.from_numpy(ctx_timesteps).unsqueeze(0).to(self.device),
        )

    def _select_action(
        self,
        *,
        t: int,
        macro_interval: int,
        t_states: torch.Tensor,
        t_actions: torch.Tensor,
        t_rtgs: torch.Tensor,
        t_timesteps: torch.Tensor,
        t_prop_current: torch.Tensor,
        scaled_rtg: float,
        cfc_hx: torch.Tensor | None,
        current_subgoal: torch.Tensor | None,
        current_latent: torch.Tensor | None,
        pace_controller: PACEController | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Run a macro replan or fast micro-actuation and return the action tensor.

        Control mode is explicitly subgoal-hold: the macro tier freezes a
        subgoal every ``macro_interval`` control steps and the micro tier
        regenerates an action every step through :meth:`act_from_subgoal`.
        The flow action chunk is therefore not executed action-by-action.
        """
        needs_replanning = False
        # With macro_interval=1 the backbone is already scheduled every step;
        # there is no held subgoal for PACE to protect. PACE monitoring is only
        # meaningful when a macro plan spans more than one control step.
        if pace_controller is not None and macro_interval > 1 and current_subgoal is not None:
            needs_replanning, _reason, _deviation = pace_controller.should_replan(
                t_prop_current.squeeze(0), current_step=t
            )

        if t % macro_interval == 0 or current_subgoal is None or needs_replanning:
            with torch.inference_mode():
                action_tensor, cfc_hx, info = self.model.get_action(
                    states=t_states,
                    rtgs=t_rtgs,
                    actions=t_actions,
                    timesteps=t_timesteps,
                    hx=cfc_hx,
                )
                current_subgoal = info["subgoal"]
                current_latent = info.get("latent")
                if pace_controller is not None and macro_interval > 1:
                    # The dynamics head predicts s_{t+chunk_size}; schedule the
                    # comparison at that exact absolute step, not at t+1.
                    predicted = info.get("next_state")
                    chunk = info.get("chunk")
                    due_step = t + int(getattr(self.model, "chunk_size", 1))
                    pace_controller.set_new_plan(
                        action_chunk=chunk[0] if chunk is not None else None,
                        predicted_states=(
                            predicted.squeeze(0).unsqueeze(0)
                            if predicted is not None
                            else None
                        ),
                        prediction_due_steps=[due_step],
                        horizon=macro_interval,
                        current_step=t,
                    )
            return action_tensor, cfc_hx, current_subgoal, current_latent

        # Fast Micro-Actuation: flow sampling + CfC filter using the last subgoal and latent.
        # The CfC hidden state is carried so the filter advances exactly one
        # token per control step instead of restarting from zero.
        if current_subgoal is None:
            raise RuntimeError("current_subgoal is None during micro-actuation")
        t_rtg_current = torch.tensor([[scaled_rtg]], dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            action_tensor, cfc_hx = self.model.act_from_subgoal(
                subgoal=current_subgoal,
                current_prop=t_prop_current,
                rtg=t_rtg_current,
                hx=cfc_hx,
                latent=current_latent,
            )
        return action_tensor, cfc_hx, current_subgoal, current_latent

    @staticmethod
    def _tensor_to_action(action_tensor: torch.Tensor) -> np.ndarray:
        """Convert (B, chunk, dim) or (B, dim) policy output to a clipped action vector."""
        if action_tensor.ndim == 3:  # (B, chunk_size, action_dim)
            action = action_tensor[0, 0, :].cpu().numpy().astype(np.float32)
        else:  # (B, action_dim) from get_action
            action = action_tensor[0, :].cpu().numpy().astype(np.float32)
        return np.clip(action, -1.0, 1.0)

    def evaluate_benchmark(
        self,
        num_episodes: int = 10,
        with_perturbations: bool = False,
        macro_interval: int = 1,
        seed: int = 42,
        pace_controller: PACEController | None = None,
    ) -> dict[str, Any]:
        """Evaluate HDML agent across multiple benchmark episodes.

        Args:
            num_episodes: Number of evaluation episodes.
            with_perturbations: If True, applies sensor noise & force impulses.
            macro_interval: Micro-steps per Mamba macro-planning invocation.
            seed: Base seed.
            pace_controller: Optional Phase-Aware Chunk Execution controller.

        Returns:
            Dictionary with mean and std for returns, lengths, and smoothness metrics.
        """
        env = gym.make(self.env_name)
        # Seed torch for deterministic flow-policy sampling (reproducible results).
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        sensor_noise = SensorNoisePerturbation(noise_std=0.05, seed=seed) if with_perturbations else None
        force_perturb = ForceImpulsePerturbation(impulse_prob=0.05, force_magnitude=0.5, seed=seed) if with_perturbations else None

        returns: list[float] = []
        lengths: list[int] = []
        smoothnesses: list[float] = []
        rates_of_change: list[float] = []
        pace_deviation_triggers: list[int] = []
        pace_expiry_triggers: list[int] = []
        pace_events: list[dict[str, Any]] = []

        logger.info(
            f"Evaluating HDML on {self.env_name} for {num_episodes} episodes "
            f"(Perturbations={'ON' if with_perturbations else 'OFF'}, Macro Interval={macro_interval})..."
        )

        for ep in range(num_episodes):
            ep_result = self.evaluate_episode(
                env=env,
                seed=seed + ep,
                sensor_noise=sensor_noise,
                force_perturb=force_perturb,
                macro_interval=macro_interval,
                pace_controller=pace_controller,
            )
            returns.append(ep_result["episode_return"])
            lengths.append(ep_result["episode_length"])
            smoothnesses.append(ep_result["action_smoothness"])
            rates_of_change.append(ep_result["action_rate_of_change"])
            pac = ep_result.get("pace", {})
            pace_deviation_triggers.append(int(pac.get("deviation_triggers", 0)))
            pace_expiry_triggers.append(int(pac.get("expiry_triggers", 0)))
            pace_events.extend(
                {**event, "episode": ep} for event in pac.get("events", [])
            )

        env.close()

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        results = {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "mean_length": float(np.mean(lengths)),
            "std_length": float(np.std(lengths)),
            "mean_smoothness": float(np.mean(smoothnesses)),
            "mean_rate_of_change": float(np.mean(rates_of_change)),
            "pace_deviation_triggers": float(np.mean(pace_deviation_triggers)),
            "pace_expiry_triggers": float(np.mean(pace_expiry_triggers)),
            "pace_events": pace_events,
        }

        logger.info(
            f"Evaluation Summary [{self.env_name}]: Return = {results['mean_return']:.2f} +/- {results['std_return']:.2f} "
            f"| Length = {results['mean_length']:.1f} | Smoothness (Jerk) = {results['mean_smoothness']:.4f}"
        )
        return results


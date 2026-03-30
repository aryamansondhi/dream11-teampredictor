"""
Deep Reinforcement Learning — Dynamic Batting Order Agent.

Uses Proximal Policy Optimization (PPO) or Soft Actor-Critic (SAC)
from stable-baselines3 to learn an optimal batting order policy.

MDP Formulation
---------------
  State  (6-dim): [overs_remaining, wickets_fallen, run_rate,
                   target (0 if 1st innings), run_rate_required,
                   active_bowler_economy]
  Action (discrete): select next batter index from available pool
  Reward: IRL-inferred win probability delta per delivery

This module provides:
  1. BattingOrderEnv  — gymnasium-compatible environment
  2. BattingOrderDRLAgent — trains and serves the policy
  3. predict_batting_order() — convenience wrapper

Relationship to IRL value approximation
-----------------------------------------
The reward function is derived from the IRL neural network in
src/simulation/irl_value.py (W(s') - W(s) per delivery step),
creating a tight coupling: DRL learns on top of IRL-inferred
value, which itself is trained on historical outcome data.

Usage
-----
  agent = BattingOrderDRLAgent(algorithm="PPO")
  agent.train(n_timesteps=100_000)
  order = agent.predict_order(state_dict, available_batters)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# Observation space bounds
OBS_DIM = 6    # overs_remaining, wickets, run_rate, target, rrr, bowler_economy
N_ACTIONS = 11  # max squad batters to choose from


@dataclass
class InningsState:
    """Encodes current innings state for DRL observation vector."""
    overs_remaining: float       # 0-20
    wickets_fallen: int          # 0-10
    current_run_rate: float      # 0-20
    target: float                # 0 if 1st innings
    required_run_rate: float     # 0 if 1st innings
    bowler_economy: float        # active bowler economy (runs per over)
    innings: int = 1             # 1 or 2
    available_batters: list[str] = field(default_factory=list)

    def to_obs(self) -> np.ndarray:
        """Normalise state to [0,1] observation vector."""
        return np.array([
            self.overs_remaining / 20.0,
            self.wickets_fallen / 10.0,
            min(self.current_run_rate, 20.0) / 20.0,
            min(self.target, 300.0) / 300.0,
            min(self.required_run_rate, 36.0) / 36.0,
            min(self.bowler_economy, 20.0) / 20.0,
        ], dtype=np.float32)


class BattingOrderEnv:
    """
    Gymnasium-compatible environment for batting order decisions.

    Wraps delivery-level T20 cricket dynamics. At each wicket fall
    (or tactical change point), the agent selects the next batter
    from the available pool.

    Compatible with: gym.Env interface (step, reset, render)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        delivery_histories: Optional[list[list[dict]]] = None,
        irl_value_fn=None,       # callable(state_obs) → float
        max_steps: int = 120,
    ) -> None:
        self.delivery_histories = delivery_histories or []
        self.irl_value_fn = irl_value_fn
        self.max_steps = max_steps
        self._state: Optional[InningsState] = None
        self._step_count = 0
        self._current_history_idx = 0
        self._batter_scores: dict[str, float] = {}

        # Gymnasium spaces (lazy import to avoid hard dependency)
        self._obs_space = None
        self._act_space = None

    @property
    def observation_space(self):
        if self._obs_space is None:
            try:
                import gymnasium as gym
                self._obs_space = gym.spaces.Box(
                    low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
                )
            except ImportError:
                pass
        return self._obs_space

    @property
    def action_space(self):
        if self._act_space is None:
            try:
                import gymnasium as gym
                self._act_space = gym.spaces.Discrete(N_ACTIONS)
            except ImportError:
                pass
        return self._act_space

    def reset(self, seed: Optional[int] = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            np.random.seed(seed)
        self._state = InningsState(
            overs_remaining=20.0,
            wickets_fallen=0,
            current_run_rate=0.0,
            target=0.0,
            required_run_rate=0.0,
            bowler_economy=8.0,
            available_batters=[f"batter_{i}" for i in range(N_ACTIONS)],
        )
        self._step_count = 0
        self._batter_scores = {}
        return self._state.to_obs(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one batting order decision.

        Returns: (obs, reward, terminated, truncated, info)
        """
        assert self._state is not None, "Call reset() first"

        prev_obs = self._state.to_obs()
        batter_name = (
            self._state.available_batters[action % len(self._state.available_batters)]
            if self._state.available_batters else "unknown"
        )

        # Simulate one over of play for the selected batter
        runs, wickets = self._simulate_batter_over(action)
        self._update_state(runs, wickets)

        obs = self._state.to_obs()
        reward = self._compute_reward(prev_obs, obs, runs, wickets)

        self._step_count += 1
        terminated = (
            self._state.wickets_fallen >= 10
            or self._state.overs_remaining <= 0
        )
        truncated = self._step_count >= self.max_steps

        return obs, reward, terminated, truncated, {
            "runs": runs, "wickets": wickets, "batter": batter_name
        }

    def _simulate_batter_over(self, batter_idx: int) -> tuple[float, int]:
        """Heuristic batter simulation for training episodes."""
        # Use historical delivery if available
        if self.delivery_histories and self._current_history_idx < len(self.delivery_histories):
            hist = self.delivery_histories[self._current_history_idx]
            over_start = min(
                int((20 - self._state.overs_remaining) * 6),
                max(0, len(hist) - 6)
            )
            deliveries = hist[over_start:over_start + 6]
            runs = sum(d.get("runs", 0) for d in deliveries)
            wickets = sum(1 for d in deliveries if d.get("wicket", False))
            return float(runs), int(wickets)

        # Synthetic simulation
        batter_quality = 0.4 + (batter_idx / N_ACTIONS) * 0.4
        runs = float(np.random.poisson(batter_quality * 8))
        wickets = int(np.random.random() < (0.15 - batter_quality * 0.05))
        return runs, wickets

    def _update_state(self, runs: float, wickets: int) -> None:
        s = self._state
        balls_used = 6
        s.overs_remaining = max(0, s.overs_remaining - 1.0)
        s.wickets_fallen = min(10, s.wickets_fallen + wickets)
        overs_played = 20.0 - s.overs_remaining
        total_runs = s.current_run_rate * max(overs_played - 1, 0.001) + runs
        s.current_run_rate = total_runs / max(overs_played, 0.001)
        if s.target > 0 and s.overs_remaining > 0:
            runs_needed = s.target - total_runs
            s.required_run_rate = max(0, runs_needed / s.overs_remaining)

    def _compute_reward(
        self, prev_obs: np.ndarray, curr_obs: np.ndarray,
        runs: float, wickets: int
    ) -> float:
        """
        Compute DRL reward.

        If IRL value function is available, use W(s') - W(s).
        Otherwise use a shaped reward: runs_scored - wicket_penalty.
        """
        if self.irl_value_fn is not None:
            try:
                v_next = float(self.irl_value_fn(curr_obs))
                v_prev = float(self.irl_value_fn(prev_obs))
                return v_next - v_prev
            except Exception:
                pass

        # Shaped reward: value runs, penalise wickets
        reward = runs * 0.1 - wickets * 2.0
        # Bonus for achieving target in 2nd innings
        if self._state.target > 0 and self._state.current_run_rate > self._state.required_run_rate:
            reward += 1.0
        return float(reward)


class BattingOrderDRLAgent:
    """
    DRL agent for dynamic batting order prediction.

    Trains a PPO (default) or SAC policy on the BattingOrderEnv.
    At inference, converts policy output to a batting order ranking.

    Parameters
    ----------
    algorithm    : "PPO" (recommended) or "SAC"
    policy       : "MlpPolicy" (default) — 2-layer MLP
    n_timesteps  : training steps (100k sufficient for demo; 5M for production)
    irl_value_fn : optional IRL value function for shaped rewards
    """

    def __init__(
        self,
        algorithm: str = "PPO",
        policy: str = "MlpPolicy",
        n_timesteps: int = 100_000,
        irl_value_fn=None,
        seed: int = 42,
    ) -> None:
        self.algorithm = algorithm.upper()
        self.policy = policy
        self.n_timesteps = n_timesteps
        self.irl_value_fn = irl_value_fn
        self.seed = seed
        self._model = None
        self._env = None

    def build_env(
        self,
        delivery_histories: Optional[list[list[dict]]] = None,
    ) -> BattingOrderEnv:
        self._env = BattingOrderEnv(
            delivery_histories=delivery_histories,
            irl_value_fn=self.irl_value_fn,
        )
        return self._env

    def train(
        self,
        delivery_histories: Optional[list[list[dict]]] = None,
        n_timesteps: Optional[int] = None,
    ) -> None:
        """
        Train the DRL policy.

        Requires stable-baselines3 and gymnasium. Falls back to
        heuristic ordering if libraries are unavailable.
        """
        steps = n_timesteps or self.n_timesteps
        env = self.build_env(delivery_histories)

        try:
            from stable_baselines3 import PPO, SAC
            from stable_baselines3.common.env_checker import check_env

            # Wrap env in a gymnasium-compatible wrapper
            wrapped = _SB3EnvWrapper(env)

            AlgoClass = PPO if self.algorithm == "PPO" else SAC
            self._model = AlgoClass(
                self.policy,
                wrapped,
                verbose=0,
                seed=self.seed,
                # PPO-specific hyperparameters
                **({"n_steps": 2048, "batch_size": 64, "n_epochs": 10}
                   if self.algorithm == "PPO" else
                   {"batch_size": 256, "learning_starts": 1000}),
            )
            self._model.learn(total_timesteps=steps)
            log.info("%s policy trained for %d timesteps", self.algorithm, steps)

        except ImportError as e:
            log.warning("stable-baselines3 not installed (%s). Using heuristic.", e)
            self._model = None
        except Exception as e:
            log.error("DRL training failed: %s", e)
            self._model = None

    def predict_order(
        self,
        state: InningsState,
        available_batters: list[str],
    ) -> list[str]:
        """
        Return batting order (most preferred first) for the given state.

        If trained model is available, queries the policy for each
        potential batter. Otherwise falls back to heuristic rank.
        """
        if not available_batters:
            return []

        obs = state.to_obs()

        if self._model is not None:
            try:
                # Score each batter by feeding their index as action
                # and extracting the policy's action probabilities
                scores = self._policy_scores(obs, len(available_batters))
                ranked = sorted(
                    range(len(available_batters)),
                    key=lambda i: scores[i % len(scores)],
                    reverse=True,
                )
                return [available_batters[i] for i in ranked]
            except Exception as e:
                log.warning("Policy prediction failed: %s. Using heuristic.", e)

        return self._heuristic_order(state, available_batters)

    def _policy_scores(self, obs: np.ndarray, n: int) -> np.ndarray:
        """Extract action probability distribution from trained policy."""
        try:
            from stable_baselines3 import PPO
            if isinstance(self._model, PPO):
                import torch
                obs_t = torch.FloatTensor(obs).unsqueeze(0)
                with torch.no_grad():
                    dist = self._model.policy.get_distribution(obs_t)
                    logits = dist.distribution.logits.squeeze().numpy()
                    return logits[:n] if len(logits) >= n else np.pad(logits, (0, n - len(logits)))
        except Exception:
            pass
        return np.zeros(n)

    def _heuristic_order(
        self, state: InningsState, batters: list[str]
    ) -> list[str]:
        """
        Heuristic: promote aggressive batters in death/target-chase contexts.
        In powerplay, prefer technically sound top-order players (lower index = better).
        """
        n = len(batters)
        overs_played = 20 - state.overs_remaining

        if overs_played < 6:
            # Powerplay: top-order first (preserve index order)
            return batters[:]

        if state.innings == 2 and state.required_run_rate > state.current_run_rate + 2:
            # Chase: prefer lower-order hitters (higher aggressiveness)
            return list(reversed(batters))

        # Default: maintain order
        return batters[:]

    def save(self, path: str) -> None:
        if self._model is not None:
            self._model.save(path)
            log.info("DRL model saved to %s", path)

    def load(self, path: str) -> None:
        try:
            from stable_baselines3 import PPO, SAC
            AlgoClass = PPO if self.algorithm == "PPO" else SAC
            self._model = AlgoClass.load(path)
            log.info("DRL model loaded from %s", path)
        except Exception as e:
            log.warning("Could not load DRL model: %s", e)


class _SB3EnvWrapper:
    """
    Thin wrapper to make BattingOrderEnv compatible with stable-baselines3.
    Provides the gymnasium.Env interface expected by SB3.
    """

    def __init__(self, env: BattingOrderEnv) -> None:
        self.env = env
        try:
            import gymnasium as gym
            self.observation_space = gym.spaces.Box(
                low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
            )
            self.action_space = gym.spaces.Discrete(N_ACTIONS)
        except ImportError:
            pass

    def reset(self, **kwargs):
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)

    def render(self):
        pass

    def close(self):
        pass


def predict_batting_order(
    state_dict: dict,
    available_batters: list[str],
    agent: Optional[BattingOrderDRLAgent] = None,
) -> list[str]:
    """
    Convenience function: predict batting order from a state dictionary.

    state_dict keys: overs_remaining, wickets_fallen, current_run_rate,
                     target, required_run_rate, bowler_economy, innings
    """
    state = InningsState(
        overs_remaining=float(state_dict.get("overs_remaining", 20)),
        wickets_fallen=int(state_dict.get("wickets_fallen", 0)),
        current_run_rate=float(state_dict.get("current_run_rate", 0)),
        target=float(state_dict.get("target", 0)),
        required_run_rate=float(state_dict.get("required_run_rate", 0)),
        bowler_economy=float(state_dict.get("bowler_economy", 8.0)),
        innings=int(state_dict.get("innings", 1)),
        available_batters=available_batters,
    )

    if agent is None:
        agent = BattingOrderDRLAgent()

    return agent.predict_order(state, available_batters)

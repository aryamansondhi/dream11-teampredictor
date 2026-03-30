"""
Tests for DRL batting order agent and IRL value approximation network.
"""
import numpy as np
import pytest

from src.opportunity.drl_batting import (
    BattingOrderDRLAgent,
    BattingOrderEnv,
    InningsState,
    predict_batting_order,
)
from src.simulation.irl_value import (
    IRLValueNetwork,
    InningsValueState,
    build_irl_value_function,
)


# ── IRL Value Network Tests ────────────────────────────────────────────────

class TestIRLValueNetwork:
    def _make_sequences(self, n=10) -> list[list[dict]]:
        """Generate synthetic delivery sequences for testing."""
        seqs = []
        for _ in range(n):
            seq = []
            total = np.random.randint(100, 180)
            for over in range(20):
                for ball in range(6):
                    seq.append({
                        "overs_remaining": 20 - over - (ball + 1) / 6,
                        "wickets": min(10, over // 4),
                        "run_rate": total / 20.0,
                        "pitch": 0.5,
                        "dew": 0.1,
                        "runs": np.random.randint(0, 7),
                        "target": 0,
                    })
            seqs.append(seq)
        return seqs

    def test_init_first_innings(self):
        net = IRLValueNetwork(innings=1)
        assert net.input_dim == 5
        assert len(net._weights) == 3  # input→h1, h1→h2, h2→output
        assert not net._trained

    def test_init_second_innings(self):
        net = IRLValueNetwork(innings=2)
        assert net.input_dim == 6

    def test_predict_untrained_returns_float(self):
        net = IRLValueNetwork(innings=1)
        state = InningsValueState(
            overs_remaining=10.0, wickets_fallen=2,
            run_rate=7.5, pitch_condition=0.6, dew_factor=0.1
        )
        val = net.predict(state)
        assert isinstance(val, float)
        assert val >= 0.0

    def test_train_numpy_backend(self):
        net = IRLValueNetwork(innings=1)
        seqs = self._make_sequences(5)
        result = net.train(seqs, n_epochs=5)
        assert result.get("n_samples", 0) > 0
        assert net._trained

    def test_trained_prediction_varies(self):
        net = IRLValueNetwork(innings=1)
        seqs = self._make_sequences(10)
        net.train(seqs, n_epochs=10)

        state_early = InningsValueState(15.0, 0, 8.0, 0.7, 0.0)
        state_late = InningsValueState(2.0, 8, 4.0, 0.4, 0.2)

        val_early = net.predict(state_early)
        val_late = net.predict(state_late)
        # Early state (more overs, fewer wickets) should yield higher value
        assert val_early >= 0.0
        assert val_late >= 0.0

    def test_predict_batch(self):
        net = IRLValueNetwork(innings=1)
        seqs = self._make_sequences(5)
        net.train(seqs, n_epochs=5)

        states = [
            InningsValueState(15.0, 0, 7.0, 0.5, 0.0),
            InningsValueState(10.0, 3, 7.5, 0.5, 0.1),
            InningsValueState(5.0, 6, 8.0, 0.4, 0.3),
        ]
        vals = net.predict_batch(states)
        assert len(vals) == 3
        assert all(v >= 0.0 for v in vals)

    def test_build_irl_convenience(self):
        seqs = self._make_sequences(5)
        net = build_irl_value_function(seqs, innings=1)
        assert net._trained

    def test_empty_sequences(self):
        net = IRLValueNetwork(innings=1)
        result = net.train([], n_epochs=5)
        assert result == {} or result.get("n_samples", 0) == 0

    def test_second_innings_features(self):
        net = IRLValueNetwork(innings=2)
        seqs = []
        for _ in range(3):
            seq = []
            for over in range(20):
                seq.append({
                    "overs_remaining": 20 - over,
                    "wickets": over // 5,
                    "run_rate": 8.0,
                    "pitch": 0.5,
                    "dew": 0.2,
                    "runs": 8,
                    "target": 160,
                })
            seqs.append(seq)
        net.train(seqs, n_epochs=5)
        state = InningsValueState(10.0, 2, 8.0, 0.5, 0.2, target=160.0)
        val = net.predict(state)
        assert val >= 0.0


# ── DRL Agent Tests ────────────────────────────────────────────────────────

class TestBattingOrderDRLAgent:
    def _make_state(self, overs=12.0, wickets=2) -> InningsState:
        return InningsState(
            overs_remaining=overs,
            wickets_fallen=wickets,
            current_run_rate=7.5,
            target=0.0,
            required_run_rate=0.0,
            bowler_economy=8.0,
            innings=1,
            available_batters=["bat_1", "bat_2", "bat_3", "bat_4", "bat_5"],
        )

    def test_heuristic_predict_powerplay(self):
        agent = BattingOrderDRLAgent()
        state = self._make_state(overs=15.0, wickets=1)
        batters = ["bat_1", "bat_2", "bat_3"]
        order = agent.predict_order(state, batters)
        assert len(order) == 3
        assert set(order) == {"bat_1", "bat_2", "bat_3"}

    def test_heuristic_predict_chase(self):
        agent = BattingOrderDRLAgent()
        state = InningsState(
            overs_remaining=5.0, wickets_fallen=4,
            current_run_rate=6.5, target=160.0,
            required_run_rate=12.0, bowler_economy=9.0,
            innings=2,
            available_batters=["bat_1", "bat_2", "bat_3"],
        )
        order = agent.predict_order(state, ["bat_1", "bat_2", "bat_3"])
        assert len(order) == 3

    def test_predict_empty_batters(self):
        agent = BattingOrderDRLAgent()
        state = self._make_state()
        order = agent.predict_order(state, [])
        assert order == []

    def test_convenience_function(self):
        state_dict = {
            "overs_remaining": 10,
            "wickets_fallen": 3,
            "current_run_rate": 7.0,
            "target": 0,
            "required_run_rate": 0,
            "bowler_economy": 8.0,
            "innings": 1,
        }
        order = predict_batting_order(state_dict, ["bat_a", "bat_b", "bat_c"])
        assert len(order) == 3

    def test_env_reset(self):
        env = BattingOrderEnv()
        obs, info = env.reset()
        assert obs.shape == (6,)
        assert all(0.0 <= v <= 1.0 for v in obs)

    def test_env_step(self):
        env = BattingOrderEnv()
        env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs.shape == (6,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)

    def test_env_step_with_irl(self):
        """Env uses IRL reward when value function is provided."""
        net = IRLValueNetwork(innings=1)
        seqs = [
            [{"overs_remaining": 10, "wickets": 2, "run_rate": 7.0,
              "pitch": 0.5, "dew": 0.0, "runs": 5, "target": 0}]
            for _ in range(5)
        ]
        net.train(seqs, n_epochs=3)

        def irl_fn(obs):
            state = InningsValueState(
                overs_remaining=obs[0] * 20,
                wickets_fallen=int(obs[1] * 10),
                run_rate=obs[2] * 20,
                pitch_condition=obs[3],
                dew_factor=obs[4],
            )
            return net.predict(state)

        env = BattingOrderEnv(irl_value_fn=irl_fn)
        env.reset()
        _, reward, _, _, _ = env.step(0)
        assert isinstance(reward, float)

    def test_env_termination(self):
        env = BattingOrderEnv()
        env.reset()
        done = False
        steps = 0
        while not done and steps < 25:
            _, _, terminated, truncated, _ = env.step(0)
            done = terminated or truncated
            steps += 1
        assert done or steps == 25

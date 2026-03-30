"""Tests for all addendum modules: opportunity, game theory, context, explainability."""
import numpy as np
import pytest

from src.data.models import Player, Role, VenuePrior, MatchContext


# ── Shared fixtures ────────────────────────────────────────────────────────

def _make_players():
    players = []
    roles = [Role.WK, Role.BAT, Role.BAT, Role.BAT, Role.BAT, Role.BAT,
             Role.AR, Role.AR, Role.BOWL, Role.BOWL, Role.BOWL]
    for i, role in enumerate(roles):
        players.append(Player(
            id=f"A{i}", name=f"PlayerA{i}", team="TeamA",
            role=role, salary=8.0,   # uniform salary so budget is never a bottleneck in tests
            batting_order=i + 1,
            bowling_order=(i - 6) if role in (Role.BOWL, Role.AR) else None,
        ))
    for i, role in enumerate(roles):
        players.append(Player(
            id=f"B{i}", name=f"PlayerB{i}", team="TeamB",
            role=role, salary=8.0,
            batting_order=i + 1,
            bowling_order=(i - 6) if role in (Role.BOWL, Role.AR) else None,
        ))
    return players


def _make_context(players=None):
    if players is None:
        players = _make_players()
    return MatchContext(
        match_id="test", team_a="TeamA", team_b="TeamB",
        venue_id="wankhede", toss_winner="TeamA", toss_decision="bat",
        players=players,
        venue_prior=VenuePrior(venue_id="wankhede", spin_wicket_pct=0.45, pace_wicket_pct=0.55),
    )


# ── Game Scripts ───────────────────────────────────────────────────────────

class TestGameScripts:
    def test_scripts_probabilities_sum_to_one(self):
        from src.context.game_scripts import build_game_scripts
        prior = VenuePrior(venue_id="test")
        scripts = build_game_scripts(prior)
        total = sum(s.probability for s in scripts)
        assert abs(total - 1.0) < 1e-9

    def test_three_scripts_always_built(self):
        from src.context.game_scripts import build_game_scripts
        prior = VenuePrior(venue_id="test")
        scripts = build_game_scripts(prior)
        assert len(scripts) == 3

    def test_apply_script_modifier_normalised(self):
        from src.context.game_scripts import build_game_scripts, apply_script_modifier
        from src.simulation.transition import build_phase_priors
        prior = VenuePrior(venue_id="test")
        scripts = build_game_scripts(prior)
        base = build_phase_priors()
        modified = apply_script_modifier(base, scripts[0])
        for phase, vec in modified.items():
            assert abs(vec.sum() - 1.0) < 1e-9

    def test_composite_mu_weighted_correctly(self):
        from src.context.game_scripts import build_game_scripts, composite_mu_across_scripts
        prior = VenuePrior(venue_id="test")
        scripts = build_game_scripts(prior)
        n = 10
        mus = [(s, np.ones(n) * (i + 1)) for i, s in enumerate(scripts)]
        result = composite_mu_across_scripts(mus)
        assert result.shape == (n,)
        # Result should be between 1 and len(scripts)
        assert 1.0 <= result.mean() <= len(scripts) + 0.5


# ── Overs Allocation ────────────────────────────────────────────────────────

class TestOversAllocation:
    def test_predicts_all_bowlers(self):
        from src.opportunity.overs_allocation import OversAllocationEngine
        players = _make_players()
        bowlers = [p for p in players if p.role in (Role.BOWL, Role.AR)]
        engine = OversAllocationEngine()
        allocs = engine.predict(bowlers)
        assert len(allocs) == len(bowlers)

    def test_distribution_sums_to_one(self):
        from src.opportunity.overs_allocation import OversAllocationEngine
        players = _make_players()
        bowlers = [p for p in players if p.role in (Role.BOWL, Role.AR) and p.team == "TeamA"]
        engine = OversAllocationEngine()
        allocs = engine.predict(bowlers)
        for pid, alloc in allocs.items():
            assert abs(alloc.total_overs_dist.sum() - 1.0) < 1e-9

    def test_primary_bowler_higher_expected_overs(self):
        from src.opportunity.overs_allocation import OversAllocationEngine
        players = [
            Player("p1", "Primary", "T", Role.BOWL, 9.0, bowling_order=1),
            Player("p2", "Secondary", "T", Role.BOWL, 8.0, bowling_order=5),
        ]
        engine = OversAllocationEngine()
        allocs = engine.predict(players)
        assert allocs["p1"].expected_overs > allocs["p2"].expected_overs

    def test_death_multiplier_for_specialist(self):
        from src.opportunity.overs_allocation import OversAllocationEngine
        players = [Player("p1", "Yorker King", "T", Role.BOWL, 9.0, bowling_order=2)]
        allocs = OversAllocationEngine().predict(players)
        assert allocs["p1"].death_multiplier > 1.0


# ── Impact Player ─────────────────────────────────────────────────────────

class TestImpactPlayer:
    def test_computes_for_all_players(self):
        from src.opportunity.impact_player import ImpactPlayerModel
        ctx = _make_context()
        model = ImpactPlayerModel()
        adjs = model.compute(ctx)
        assert len(adjs) == len(ctx.players)

    def test_specialist_bowler_batting_first_has_subout_risk(self):
        from src.opportunity.impact_player import ImpactPlayerModel
        ctx = _make_context()
        model = ImpactPlayerModel()
        adjs = model.compute(ctx)
        batting_first = ctx.toss_winner   # TeamA bats first
        bowlers_batting_first = [p for p in ctx.players if p.team == batting_first and p.role == Role.BOWL]
        for b in bowlers_batting_first:
            assert adjs[b.id].p_subbed_out > 0

    def test_adjusted_mu_factor_positive(self):
        from src.opportunity.impact_player import ImpactPlayerModel
        ctx = _make_context()
        adjs = ImpactPlayerModel().compute(ctx)
        for adj in adjs.values():
            assert adj.adjusted_mu_factor > 0


# ── Fielding Model ────────────────────────────────────────────────────────

class TestFieldingModel:
    def test_wk_higher_fielding_pts_than_bowler(self):
        from src.opportunity.fielding import FieldingModel
        players = _make_players()
        venue = VenuePrior(venue_id="test")
        model = FieldingModel()
        exp = model.compute(players, venue)
        wk = next(p for p in players if p.role == Role.WK)
        bowl = next(p for p in players if p.role == Role.BOWL)
        assert exp[wk.id].total_fielding_pts > exp[bowl.id].total_fielding_pts

    def test_all_players_have_positive_fielding(self):
        from src.opportunity.fielding import FieldingModel
        players = _make_players()
        venue = VenuePrior(venue_id="test")
        exp = FieldingModel().compute(players, venue)
        for e in exp.values():
            assert e.total_fielding_pts >= 0


# ── Venue Context ─────────────────────────────────────────────────────────

class TestVenueContext:
    def test_spinners_penalised_at_dew_prone_venue_bowling_second(self):
        from src.context.venue_context import VenueContextModel
        ctx = _make_context()
        # TeamA bats first → TeamB bowling first → TeamB bowlers bowl 2nd innings
        model = VenueContextModel(is_day_night=True)
        adjs = model.compute(ctx)
        team_b_bowlers = [p for p in ctx.players if p.team == "TeamB" and p.role == Role.BOWL]
        for b in team_b_bowlers:
            # Wankhede is dew-prone: TeamB bowlers bowling 2nd should have dew_factor < 1
            assert adjs[b.id].dew_factor < 1.0

    def test_no_dew_effect_for_day_match(self):
        from src.context.venue_context import VenueContextModel
        ctx = _make_context()
        model = VenueContextModel(is_day_night=False)
        adjs = model.compute(ctx)
        for adj in adjs.values():
            assert adj.dew_factor == 1.0


# ── Ownership ─────────────────────────────────────────────────────────────

class TestOwnership:
    def test_ownership_sums_to_1100_pct(self):
        from src.game_theory.ownership import OwnershipModel
        players = _make_players()
        n = len(players)
        mu = np.ones(n) * 30
        ceiling = np.ones(n) * 50
        model = OwnershipModel()
        ow = model.project(players, mu, ceiling)
        total = sum(v.projected_ownership for v in ow.values())
        assert abs(total - 1100.0) < 1.0

    def test_chalk_flag_set_correctly(self):
        from src.game_theory.ownership import OwnershipModel
        players = _make_players()
        n = len(players)
        mu = np.ones(n) * 30
        ceiling = np.ones(n) * 50
        ow = OwnershipModel().project(players, mu, ceiling)
        for v in ow.values():
            if v.is_chalk:
                assert v.projected_ownership > 40.0


# ── Late News ─────────────────────────────────────────────────────────────

class TestLateNews:
    def test_add_and_retrieve_flag(self):
        from src.context.late_news import LateNewsProcessor, PlayerFlag, DNPReason
        proc = LateNewsProcessor()
        proc.add_flag(PlayerFlag("p1", DNPReason.FITNESS_DOUBT, "Knee concern", hard_exclude=True))
        assert "p1" in proc.get_hard_exclusions()

    def test_soft_exclusion_not_in_hard(self):
        from src.context.late_news import LateNewsProcessor, PlayerFlag, DNPReason
        proc = LateNewsProcessor()
        proc.add_flag(PlayerFlag("p1", DNPReason.TRAP_PLAYER, "High ow, low ceil", hard_exclude=False))
        assert "p1" not in proc.get_hard_exclusions()
        assert "p1" in proc.get_soft_exclusions()

    def test_detect_trap_player(self):
        from src.context.late_news import LateNewsProcessor
        from src.game_theory.ownership import OwnershipProjection
        proc = LateNewsProcessor()
        players = _make_players()
        # Most players have high ceiling; one trap player has very low ceiling
        ownership = {p.id: OwnershipProjection(p.id, 50.0, -10.0, True, False) for p in players}
        ceiling = {p.id: 60.0 for p in players}
        trap_pid = players[0].id
        ceiling[trap_pid] = 5.0   # far below median (60 * 0.8 = 48) → trap candidate
        proc.detect_trap_players(players, ownership, ceiling)
        assert trap_pid in proc.get_all_flags()


# ── Percentiles ────────────────────────────────────────────────────────────

class TestPercentiles:
    def test_percentiles_ordered(self):
        from src.explainability.percentiles import compute_percentiles
        rng = np.random.default_rng(0)
        scores = rng.normal(40, 15, size=(500, 3))
        pids = ["p1", "p2", "p3"]
        percs = compute_percentiles(scores, pids)
        for pid, p in percs.items():
            assert p.floor_p10 <= p.median_p50 <= p.ceiling_p90

    def test_bust_probability_in_range(self):
        from src.explainability.percentiles import compute_percentiles
        rng = np.random.default_rng(1)
        scores = rng.normal(40, 15, size=(500, 2))
        percs = compute_percentiles(scores, ["a", "b"])
        for p in percs.values():
            assert 0.0 <= p.bust_probability <= 1.0


# ── Backtesting ────────────────────────────────────────────────────────────

class TestBacktesting:
    def test_compute_dream11_score_basic(self):
        from src.explainability.backtesting import compute_dream11_score
        pts = compute_dream11_score(
            runs=75, balls_faced=50, wickets=0, overs_bowled=0,
            runs_conceded=0, catches=1, stumpings=0,
            run_outs_direct=0, run_outs_indirect=0,
            is_duck=False, fours=5, sixes=3,
        )
        # 75 runs + 5 four-bonuses + 6 six-bonuses + 8 half-century + 1 catch
        assert pts > 80

    def test_captain_multiplier(self):
        from src.explainability.backtesting import compute_dream11_score
        normal = compute_dream11_score(30, 25, 0, 0, 0, 0, 0, 0, 0, False, 2, 1)
        captain = compute_dream11_score(30, 25, 0, 0, 0, 0, 0, 0, 0, False, 2, 1, is_captain=True)
        assert abs(captain - 2 * normal) < 0.1

    def test_backtester_mae(self):
        from src.explainability.backtesting import Backtester
        bt = Backtester()
        predicted = {"p1": 40.0, "p2": 30.0, "p3": 50.0}
        actual = {"p1": 42.0, "p2": 28.0, "p3": 55.0}
        result = bt.evaluate("m1", predicted, actual, list(predicted.keys()), "p3")
        assert result.mae > 0
        assert result.captain_correct  # p3 has highest actual score


# ── Contest Optimizer ─────────────────────────────────────────────────────

class TestContestOptimizer:
    def _make_inputs(self):
        from src.game_theory.ownership import OwnershipModel
        players = _make_players()
        n = len(players)
        rng = np.random.default_rng(7)
        mu = rng.uniform(20, 60, n)
        floor = mu * 0.5
        ceiling = mu * 1.5
        A = rng.standard_normal((n, n))
        cov = A @ A.T / n + np.eye(n) * 5
        ownership = OwnershipModel().project(players, mu, ceiling)
        return players, mu, floor, ceiling, cov, ownership

    def test_h2h_returns_valid_lineup(self):
        from src.game_theory.contest_optimizer import ContestOptimizer
        players, mu, floor, ceiling, cov, ownership = self._make_inputs()
        opt = ContestOptimizer(players, mu, floor, ceiling, cov, ownership, contest="h2h")
        results = opt.solve(n_lineups=1)
        assert len(results) == 1
        assert len(results[0].players) == 11

    def test_gl_lineups_are_distinct(self):
        from src.game_theory.contest_optimizer import ContestOptimizer
        players, mu, floor, ceiling, cov, ownership = self._make_inputs()
        opt = ContestOptimizer(players, mu, floor, ceiling, cov, ownership, contest="gl")
        results = opt.solve(n_lineups=3)
        assert len(results) >= 2
        sets = [frozenset(p.id for p in r.players) for r in results]
        assert len(set(sets)) == len(sets)

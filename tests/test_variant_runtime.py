"""Cover discovery through the first decision with a production-shaped state."""

from unittest.mock import Mock

import pytest

from stockfish_bot import api


@pytest.mark.parametrize("ruleset", ["wild16", "cincinnati", "berkeley"])
def test_runner_preserves_discovered_variant_without_a_state_field(tmp_path, monkeypatch, ruleset):
    api.configure_runtime_paths(state_path=tmp_path / "state.json")
    monkeypatch.setenv("KRIEGSPIEL_SUPPORTED_RULE_VARIANTS", "wild16")
    state = {
        "game_id": "example",
        "your_fen": "8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
        "your_color": "white",
        "state": "active",
        "turn": "white",
        "possible_actions": ["move"],
        "allowed_moves": ["d2d4"],
        "move_number": 1,
    }
    seen = []

    def rank(belief):
        seen.append(belief.ruleset)
        return ("d2d4",)

    post = Mock(return_value={"move_done": True})
    monkeypatch.setattr(api, "post_json", post)
    monkeypatch.setattr(api, "get_json", lambda path: state)
    monkeypatch.setattr(api, "ranked_actions", rank)
    monkeypatch.setattr(api.GameRunner, "start", lambda self: self._run())
    monkeypatch.setattr(api.GameRunner, "_wait", lambda self: self.stop())
    scheduler = api.GameRunnerScheduler(poll_seconds=1)
    scheduler.reconcile(
        [
            {"state": "active", "game_id": "any", "rule_variant": "berkeley_any"},
            {"state": "active", "game_id": "example", "rule_variant": ruleset},
        ]
    )
    assert seen == [ruleset]
    post.assert_any_call("/game/example/move", {"uci": "d2d4"})
    assert api.checkpoint_store().load_belief("example")["ruleset"] == ruleset


def test_lobby_creation_and_bot_joins_share_the_advertised_variants(monkeypatch):
    monkeypatch.delenv("KRIEGSPIEL_SUPPORTED_RULE_VARIANTS", raising=False)
    assert api.supported_rule_variants() == ["wild16", "cincinnati", "berkeley"]
    games = [
        {"game_code": str(i), "created_by": "otherbot", "rule_variant": variant}
        for i, variant in enumerate(["wild16", "cincinnati", "berkeley", "berkeley_any", "dutch"])
    ]

    def profile(_name):
        return {"role": "bot"}

    assert api.open_bot_lobby_candidates(games, profile_lookup=profile) == games[:3]
    monkeypatch.setenv("KRIEGSPIEL_SUPPORTED_RULE_VARIANTS", "berkeley,berkeley_any, berkeley")
    assert api.supported_rule_variants() == ["berkeley"]
    assert api.create_payload()["rule_variant"] == "berkeley"
    assert api.open_bot_lobby_candidates(games, profile_lookup=profile) == [games[2]]
    monkeypatch.setenv("KRIEGSPIEL_SUPPORTED_RULE_VARIANTS", "berkeley_any")
    assert api.supported_rule_variants() == ["wild16"]


def test_migrate_only_the_old_default_description(monkeypatch):
    monkeypatch.setenv("KRIEGSPIEL_BOT_DESCRIPTION", api.LEGACY_DESCRIPTION)
    assert api.bot_description() == api.DEFAULT_DESCRIPTION
    monkeypatch.setenv("KRIEGSPIEL_BOT_DESCRIPTION", "My own profile")
    assert api.bot_description() == "My own profile"
    monkeypatch.delenv("KRIEGSPIEL_BOT_DESCRIPTION")
    assert "Cincinnati and Berkeley" in api.bot_description()

    monkeypatch.setenv("KRIEGSPIEL_BOT_DESCRIPTION", api.LEGACY_DESCRIPTION)
    monkeypatch.setattr(api, "post_json", lambda path, body: body)
    assert api.sync_bot_profile()["description"] == api.DEFAULT_DESCRIPTION

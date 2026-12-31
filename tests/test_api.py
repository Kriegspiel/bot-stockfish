from unittest.mock import Mock, call, patch

from stockfish_bot import api

VISIBLE_WHITE_OPENING = "8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"


def test_supported_rule_variants_respect_allowlist(monkeypatch) -> None:
    monkeypatch.setenv("KRIEGSPIEL_SUPPORTED_RULE_VARIANTS", "berkeley,wild16,crazykrieg")

    assert api.supported_rule_variants() == ["berkeley", "wild16"]


def test_maybe_play_game_retries_ranked_attempts_and_persists_belief(tmp_path, monkeypatch) -> None:
    api.configure_runtime_paths(state_path=tmp_path / "state.json")
    state_payload = {
        "game_id": "game-1",
        "state": "active",
        "turn": "white",
        "your_color": "white",
        "your_fen": VISIBLE_WHITE_OPENING,
        "allowed_moves": ["e2e4", "d2d4"],
        "possible_actions": ["move"],
        "move_number": 1,
        "material_summary": {
            "white": {"pieces_remaining": 16, "pawns_captured": 0},
            "black": {"pieces_remaining": 16, "pawns_captured": 0},
        },
        "referee_log": [],
    }
    posts: list[tuple[str, dict]] = []
    responses = [
        {"announcement": "ILLEGAL_MOVE", "move_done": False},
        {"announcement": "REGULAR_MOVE", "move_done": True},
    ]

    monkeypatch.setattr(api, "get_json", lambda path: state_payload)
    monkeypatch.setattr(api, "ranked_actions", lambda belief: ("e2e4", "d2d4"))
    monkeypatch.setattr(api.time, "sleep", lambda _seconds: None)

    def fake_post(path, payload=None):
        posts.append((path, payload or {}))
        return responses.pop(0)

    monkeypatch.setattr(api, "post_json", fake_post)

    assert api.maybe_play_game({"game_id": "game-1", "rule_variant": "wild16"}) is True
    assert posts == [
        ("/game/game-1/move", {"uci": "e2e4"}),
        ("/game/game-1/move", {"uci": "d2d4"}),
    ]
    snapshot = api.checkpoint_store().load_belief("game-1")
    assert snapshot["observed_referee_log_size"] == 2


def test_open_bot_lobby_candidates_filter_to_supported_bots(monkeypatch) -> None:
    monkeypatch.setenv("KRIEGSPIEL_BOT_USERNAME", "stockfishwild")
    games = [
        {"game_code": "WLD123", "created_by": "randobot", "rule_variant": "wild16"},
        {"game_code": "BER123", "created_by": "randobot", "rule_variant": "berkeley"},
        {"game_code": "SELF12", "created_by": "stockfishwild", "rule_variant": "wild16"},
        {"game_code": "HUM123", "created_by": "fil", "rule_variant": "wild16"},
    ]

    def profile(username):
        return {"role": "bot" if username == "randobot" else "user"}

    assert api.open_bot_lobby_candidates(games, profile_lookup=profile) == games[:2]


def test_profile_opts_in_to_human_spectator_choices(monkeypatch):
    monkeypatch.setattr(api, "post_json", lambda path, body: (path, body))
    path, body = api.sync_bot_profile()
    assert path == "/bots/profile"
    assert body["follow_human_spectators"] is True
    assert body["supported_rule_variants"] == ["wild16", "cincinnati", "berkeley"]


def test_public_spectators_retry_only_failed_games_after_starting_play() -> None:
    runners = {"g1": Mock(), "WLD123": Mock()}
    scheduler = api.GameRunnerScheduler(poll_seconds=2, runner_factory=lambda ref, **kw: runners[ref])
    games = [
        {"state": "active", "game_id": "g1", "rule_variant": "wild16"},
        {"state": "active", "game_code": "WLD123", "rule_variant": "wild16"},
        {"state": "active", "game_id": "unsupported", "rule_variant": "berkeley_any"},
        {"state": "waiting", "game_id": "waiting"},
        {"state": "completed", "game_id": "done"},
    ]

    def send(path, payload, *, timeout):
        for runner in runners.values():
            runner.start.assert_called_once()
        if post.call_count == 1:
            raise api.requests.Timeout()
        return {"effective": "off"}

    with patch.object(api, "post_json", side_effect=send) as post:
        scheduler.reconcile(games)
        assert scheduler.spectators_synced == {"g1"}
        scheduler.reconcile(games)
        scheduler.reconcile(games)
        scheduler.reconcile([])

    by_code = call("/game/WLD123/spectators", {"mode": "public"}, timeout=2)
    by_id = call("/game/g1/spectators", {"mode": "public"}, timeout=2)
    assert post.call_args_list == [by_code, by_id, by_code]
    assert not scheduler.spectators_synced


def test_retry_respects_the_projected_clock_and_terminal_result(monkeypatch):
    state = {
        "game_id": "clock", "state": "active", "your_color": "white", "turn": "white",
        "your_fen": VISIBLE_WHITE_OPENING, "allowed_moves": ["e2e4", "d2d4", "b1c3", "g1f3"],
        "possible_actions": ["move"], "clock": {"white_remaining": 60},
    }
    results = iter([
        {"move_done": False, "clock": {"white_remaining": 12}},
        {"move_done": False, "clock": {"white_remaining": 4}},
        {"move_done": False, "game_over": True},
    ])
    sleeps = []
    monkeypatch.setattr(api, "get_json", lambda _: state)
    monkeypatch.setattr(api, "post_json", lambda path, payload: next(results))
    monkeypatch.setattr(api, "ranked_actions", lambda b: b.legal_actions)
    monkeypatch.setattr(api.time, "sleep", sleeps.append)
    assert not api.maybe_play_game("clock")
    assert sleeps == [api.FAILED_MOVE_RETRY_DELAY_SECONDS]
    assert api.checkpoint_store().load_belief("clock")["observed_referee_log_size"] == 3


def test_failed_profile_sync_retries_without_blocking_active_game_discovery():
    import pytest

    with (
        patch.object(api, "maybe_sync_bot_profile", side_effect=[api.requests.Timeout(), True]) as sync,
        patch.object(api, "get_json", return_value={"games": []}),
        patch.object(api, "maybe_create_lobby_game"),
        patch.object(api, "maybe_join_bot_lobby_game"),
        patch.object(api, "prune_one_checkpoint"),
        patch.object(api, "GameRunnerScheduler") as scheduler,
        patch.object(api.time, "sleep", side_effect=[None, KeyboardInterrupt]),
        pytest.raises(KeyboardInterrupt),
    ):
        api.run_loop(2)
    assert sync.call_count == 2
    assert scheduler.return_value.reconcile.call_count == 2

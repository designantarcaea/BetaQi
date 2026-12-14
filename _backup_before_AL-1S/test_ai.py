"""
test_ai.py - checks for the AI models (ai.py, arona.py).

Run with:   python test_ai.py      (or: python -m pytest test_ai.py)
"""

import time

import ai
import arona
import xiangqi as xq

EMPTY = '.........'


def position(rows, turn=xq.RED):
    """rows: dict {row number: 9-char string}; all other rows are empty."""
    return xq.GameState.from_rows([rows.get(r, EMPTY) for r in range(10)], turn)


def think(model, game, cancel=False):
    control = ai.SearchControl()
    if cancel:
        control.cancel()
    return model.choose_move(game.copy(), control), control.info


# ---------------------------------------------------------------------------

def test_push_pop_and_pseudo_moves():
    g = xq.GameState()
    before = str(g)
    pseudo = g.pseudo_moves()
    assert set(g.legal_moves()) <= set(pseudo)
    for m in pseudo:
        captured = g.push(m)
        g.pop(m, captured)
    assert str(g) == before


def test_start_position_is_balanced():
    assert arona.evaluate(xq.GameState().board) == 0


def test_arona_plays_a_legal_move():
    g = xq.GameState()
    move, info = think(arona.Arona(time_limit=1.0), g)
    assert move in g.legal_moves()
    assert info.startswith('depth')


def test_arona_wins_in_one():
    # Red can win at once: by checkmate (chariot to (0,8)) or by stalemate
    # (chariot to (1,5) leaves Black no legal move, which also loses).
    g = position({0: '....k....', 1: 'R........', 5: '........R', 9: '...K.....'})
    move, info = think(arona.Arona(time_limit=1.0), g)
    g.make_move(move)
    out = g.outcome()
    assert out is not None and out.winner == xq.RED, (move, info)
    assert 'mate in 1' in info


def test_arona_takes_a_free_chariot():
    g = position({0: '...k.....', 5: 'R.......r', 9: '....K....'})
    move, _ = think(arona.Arona(time_limit=1.0), g)
    assert move == (5, 0, 5, 8)


def test_arona_saves_an_attacked_chariot():
    # The black horse on (3,3) attacks the red chariot on (5,4).
    g = position({0: '...k.....', 3: '...n.....', 5: '....R....', 9: '....K....'})
    move, _ = think(arona.Arona(time_limit=1.0), g)
    g.make_move(move)
    assert not any(g.board[m[2]][m[3]] == 'wR' for m in g.legal_moves()), move


def test_cancel_stops_quickly():
    g = xq.GameState()
    t0 = time.time()
    move, _ = think(arona.Arona(time_limit=10.0), g, cancel=True)
    assert time.time() - t0 < 1.0
    assert move in g.legal_moves()


def test_random_model():
    g = xq.GameState()
    move, info = think(ai.RandomModel(), g)
    assert move in g.legal_moves() and '44' in info


def test_model_list():
    names = [m.name for m in ai.MODELS]
    assert names[0] == 'A.R.O.N.A.'
    for m in ai.MODELS:
        assert m.name and m.description and callable(m.choose_move)


def test_engine_board_perft():
    # A.R.O.N.A.'s own fast board must give the same move counts as the rules.
    def perft(b, depth):
        if depth == 0:
            return 1
        total = 0
        side = b.side
        for m in b.gen():
            b.make(m)
            if not b.in_check(side):
                total += perft(b, depth - 1)
            b.unmake()
        return total

    b = arona.Board(xq.GameState())
    assert [perft(b, d) for d in (1, 2, 3)] == [44, 1920, 79666]


def test_engine_board_matches_rules_in_random_games():
    import random
    rng = random.Random(1)
    for _ in range(10):
        g = xq.GameState()
        b = arona.Board(g)
        for _ in range(120):
            ref = sorted(g.legal_moves())
            assert sorted(arona.move_to_tuple(m) for m in b.legal_moves()) == ref, str(g)
            assert b.in_check(b.side) == g.in_check()
            fresh = arona.Board(g)
            assert (b.mg, b.eg, b.hash) == (fresh.mg, fresh.eg, fresh.hash)
            if not ref:
                break
            move = rng.choice(ref)
            g.make_move(move)
            b.make(arona.move_from_tuple(move))


def test_every_level_plays_a_legal_move():
    g = xq.GameState()
    for level in ai.LEVELS:
        control = ai.SearchControl(level)
        move = arona.Arona(time_limit=0.3).choose_move(g.copy(), control)
        assert move in g.legal_moves(), level
    assert set(ai.LEVELS) == set(arona.LEVELS)


def test_basic_level_is_quick_and_shallow():
    g = xq.GameState()
    control = ai.SearchControl('BASIC')
    t0 = time.time()
    arona.Arona().choose_move(g.copy(), control)
    assert time.time() - t0 < 1.5
    assert control.info.startswith('depth 2') or control.info.startswith('depth 1')


# ---------------------------------------------------------------------------

if __name__ == '__main__':
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith('test_') and callable(fn)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f'PASS  {name}  ({time.time() - t0:.1f}s)')
        except AssertionError as e:
            failed += 1
            print(f'FAIL  {name}  {e!r}')
    print(f'\n{len(tests) - failed}/{len(tests)} tests passed')
    raise SystemExit(1 if failed else 0)

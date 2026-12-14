"""Tests for the endgame tablebases (tablebase.py).

Run with:   python test_tablebase.py      (or: python -m pytest test_tablebase.py)

The tables used here are built once into a temporary folder (about a minute).
"""

import gc
import json
import os
import random
import shutil
import tempfile
import time

import numpy as np

import arona
import tablebase as tb
import xiangqi as xq

EMPTY = '.........'
KEYS = ['KR-KBB', 'KCA-K', 'KN-KAA', 'KP-KA', 'KC-KA', 'KR-KAABB']   # and the smaller ones they need
_built = {}


def tables():
    """The test tables, built with 2 processes (once)."""
    if 'dir' not in _built:
        d = tempfile.mkdtemp(prefix='betaqi_tb_')
        tb.build(KEYS, d, workers=2, quiet=True)
        _built['dir'] = d
        _built['tb'] = tb.Tablebase(d)
    return _built['tb']


def game_of(rows, black_to_move=False):
    g = xq.GameState.from_rows([rows.get(r, EMPTY) for r in range(10)])
    if black_to_move:
        g.turn = xq.BLACK
    return g


def results(key):
    """Decoded results of the strong side to move, legal positions only."""
    t = tb.Table(key)
    arr = np.load(tb.table_path(tables().directory, key))
    with open(os.path.join(tables().directory, key + '.json'), encoding='utf-8') as f:
        stats = json.load(f)
    return t, arr, stats


def random_positions(key, want, n, rng, black=False):
    """n random legal positions of table `key` with result `want` for the
    side to move (Red, the strong side, or Black if black=True), as a game
    and the table's (result, plies)."""
    t, arr, _ = results(key)
    out = []
    tries = 0
    while len(out) < n and tries < 200_000:
        tries += 1
        di = rng.randrange(t.placements)
        w, d = tb.decode(arr[2 * di + black])
        if w != want or (want == tb.WIN and not 3 <= d <= 9):    # real mates, short enough to search
            continue
        rows = [['.'] * 9 for _ in range(10)]
        squares = [s for p in t.placement(di) for s in p]
        if len(set(squares)) != len(squares):
            continue
        for g, p in zip(t.groups, t.placement(di)):
            for s in p:
                rows[s // 9][s % 9] = g[1] if g[0] == tb.RED else g[1].lower()
        game = xq.GameState.from_rows([''.join(r) for r in rows], xq.BLACK if black else xq.RED)
        b = arona.Board(game)
        if b.in_check(b.side ^ 1) or game.outcome() is not None:   # impossible (stored as 0), or over
            continue
        out.append((game, w, d))
    assert len(out) == n, (key, want, len(out))
    return out


# ---------------------------------------------------------------------------

def test_encode_decode():
    val = np.array([0, 1, 3, 25, 253, -1, -3, -61, -253], np.int16)
    codes = tb.encode(val)
    back = [tb.decode(v) for v in codes]
    assert back == [(0, 0), (1, 1), (1, 3), (1, 25), (1, 253),
                    (-1, 0), (-1, 2), (-1, 60), (-1, 252)], back


def test_table_layout():
    t = tb.Table('KRAA-KBB')
    assert [g[1] for g in t.groups] == ['K', 'R', 'A', 'K', 'B']
    assert t.radix == [6, 90, 10, 9, 21]             # Red General: left half only (mirror)
    assert t.size == 2 * 6 * 90 * 10 * 9 * 21
    for di in (0, 1234, t.placements - 1):
        pl = t.placement(di)
        assert t.index(pl, 0) == 2 * di and t.index(pl, 1) == 2 * di + 1
    assert tb.needed('KR-KBB') == ['KR-K', 'KR-KB', 'KR-KBB']
    keys = tb.all_keys()
    assert len(keys) == 324 and keys.index('KR-KB') < keys.index('KR-KBB')


def test_known_results():
    """Results every Xiangqi book agrees on."""
    for key, want in [('KR-K', 'all win'), ('KR-KBB', 'all win'), ('KCA-K', 'all win'),
                      ('KN-K', 'all win'), ('KC-K', 'all draw')]:
        _, _, st = results(key)
        r = st['red_to_move']
        if want == 'all win':
            assert r['draw'] == r['loss'] == 0 and r['win'] > 0, (key, r)
        else:
            assert r['win'] == r['loss'] == 0, (key, r)
    # 单车 vs 士象全: a draw once the defence is set up, but many positions are won
    _, _, st = results('KR-KAABB')
    assert st['red_to_move']['win'] > st['red_to_move']['draw'] > 0
    for black in (False, True):
        g = game_of({0: '..bakab..', 5: 'R........', 9: '...K.....'}, black)
        assert tables().probe(g) == (tb.DRAW, 0)
    assert st['longest_mate'] <= tb.NO_CAPTURE_PLIES
    # 单兵 vs 光将: an old pawn on the bottom rank cannot win, a higher one usually does
    t, arr, _ = results('KP-K')
    wins_by_row = {}
    for di in range(t.placements):
        row = t.placement(di)[1][0] // 9
        wins_by_row[row] = wins_by_row.get(row, 0) + (tb.decode(arr[2 * di])[0] == tb.WIN)
    assert wins_by_row[0] == 0 and all(wins_by_row[r] > 0 for r in range(1, 7)), wins_by_row
    # 马 vs 单士 is almost always won; 马 vs 双士 mostly not
    _, _, one = results('KN-KA')
    _, _, two = results('KN-KAA')
    assert one['red_to_move']['win'] > 100 * one['red_to_move']['draw']
    assert two['red_to_move']['draw'] > two['red_to_move']['win']


def test_mate_distances_agree_with_search():
    """A.R.O.N.A.'s search (its own code, without tables) finds a mate in
    every sampled won position, and never a faster one than the table; in
    drawn positions it finds none."""
    rng = random.Random(7)
    for key in ('KR-KBB', 'KCA-K', 'KN-KAA', 'KP-KA', 'KR-KAABB'):
        for game, w, d in random_positions(key, tb.WIN, 3, rng):
            s = arona.Search(game, 2.0, tables=None)
            s.run()
            assert s.score >= arona.MATE_BOUND, (key, str(game))
            assert arona.MATE - s.score >= d, (key, d, arona.describe_score(s.score), str(game))
    for key in ('KR-KAABB', 'KN-KAA', 'KP-KA', 'KC-KA'):
        for game, w, d in random_positions(key, tb.DRAW, 3, rng):
            if len(game.legal_moves()) < 2:
                continue                                 # the search gives no score then
            s = arona.Search(game, 1.0, tables=None)
            s.run()
            assert s.score < arona.MATE_BOUND, (key, str(game))


def test_perfect_play_mates_on_time():
    """Both sides playing from the tables: the game ends in a win for the
    strong side after exactly the table's number of plies."""
    for rows in ({0: '..b.k....', 2: '....b....', 6: '........R', 9: '...K.....'},     # 车胜双象
                 {0: '....k....', 5: '..C......', 8: '....A....', 9: '...K.....'},     # 炮仕胜单将
                 {0: '...a.k...', 2: '.....a...', 8: '...K.R...'}):                    # 困毙 in 7
        game = game_of(rows)
        w, d, _ = tables().best_move(game)
        assert w == tb.WIN
        for _ in range(d):
            game.make_move(tables().best_move(game)[2])
        out = game.outcome()
        assert out is not None and out.winner == xq.RED, (out, str(game))


def test_turned_and_mirrored_positions_agree():
    """Black as the strong side (board turned round) and left-right mirror
    images give the same results."""
    rng = random.Random(3)
    base = tables()
    for game, w, d in random_positions('KR-KBB', tb.WIN, 5, rng):
        rows = str(game).split('\n')[:10]
        mirrored = xq.GameState.from_rows([r[::-1] for r in rows])
        turned = xq.GameState.from_rows([r.swapcase() for r in rows[::-1]])
        turned.turn = xq.BLACK
        assert base.probe(game) == base.probe(mirrored) == base.probe(turned) == (w, d)
    g = game_of({0: '..b.k....', 2: '....b....', 6: '........R', 9: '...K.....'})
    assert base.probe(g)[0] == tb.WIN
    assert base.probe(game_of({0: '....k....', 9: '...K.....'})) is None    # no table for bare Generals


def test_fast_probe_agrees():
    """probe_board (from A.R.O.N.A.'s board, used inside the searches) gives
    the same as probe, for both colours as the strong side, both sides to
    move and mirror images."""
    rng = random.Random(5)
    base = tables()
    for key in ('KR-KBB', 'KR-KAABB', 'KCA-K', 'KP-KA', 'KN-KAA'):
        t = tb.Table(key)
        n = 0
        while n < 100:
            pl = t.placement(rng.randrange(t.placements))
            squares = [s for p in pl for s in p]
            if len(set(squares)) != len(squares):
                continue
            n += 1
            rows = [['.'] * 9 for _ in range(10)]
            for g, p in zip(t.groups, pl):
                for s in p:
                    rows[s // 9][s % 9] = g[1] if g[0] == tb.RED else g[1].lower()
            rows = [''.join(r) for r in rows]
            for variant in (rows, [r[::-1] for r in rows], [r.swapcase() for r in rows[::-1]]):
                for turn in (xq.RED, xq.BLACK):
                    g = xq.GameState.from_rows(variant, turn)
                    b = arona.Board(g)
                    if not b.in_check(b.side ^ 1):
                        assert base.probe_board(b) == base.probe(g) is not None, (key, str(g))
    assert base.probe_board(arona.Board(xq.GameState())) is None


def test_root_moves():
    """Tablebase.root: the perfect move, and the moves that give the result away."""
    base = tables()
    g = game_of({0: '..b.k....', 2: '....b....', 6: '........R', 9: '...K.....'})    # 车胜双象
    result, plies, move, worse = base.root(arona.Board(g))
    assert (result, plies) == (tb.WIN, 19)
    after = g.copy()
    after.make_move(arona.move_to_tuple(move))
    assert base.probe(after) == (tb.LOSS, 18)
    # won positions of 车 vs 士象全: the moves that let the win slip are found
    rng = random.Random(9)
    for game, _, _ in random_positions('KR-KAABB', tb.WIN, 5, rng):
        result, _, move, worse = base.root(arona.Board(game))
        assert result == tb.WIN and move not in worse
        for m in arona.Board(game).legal_moves():
            after = game.copy()
            after.make_move(arona.move_to_tuple(m))
            r = base.probe(after)
            assert (r is not None and r[0] == tb.LOSS) == (m not in worse), (str(game), m)
    # drawn positions of 车 vs 士象全, Black to move: the losing moves are found
    rng = random.Random(11)
    for game, _, _ in random_positions('KR-KAABB', tb.DRAW, 5, rng, black=True):
        result, _, move, worse = base.root(arona.Board(game))
        assert result == tb.DRAW and move not in worse
        for m in arona.Board(game).legal_moves():
            after = game.copy()
            after.make_move(arona.move_to_tuple(m))
            r = base.probe(after)                        # (None: the Chariot was taken)
            assert (r is not None and r[0] == tb.WIN) == (m in worse), (str(game), m)


def test_ais_play_endgames_perfectly():
    """With the tables, A.R.O.N.A. and AL-1S win 车胜双象 in exactly the
    table's 19 plies against themselves, and say so."""
    import ai
    import al1s
    for model in (arona.Arona(time_limit=0.5, tables=tables()),
                  al1s.AL1S(time_limit=0.5, tables=tables())):
        g = game_of({0: '..b.k....', 2: '....b....', 6: '........R', 9: '...K.....'})
        infos = []
        for _ in range(19):
            control = ai.SearchControl()
            g.make_move(model.choose_move(g.copy(), control))
            infos.append(control.info)
        out = g.outcome()
        assert out is not None and out.winner == xq.RED, (model.name, out, infos)
        assert infos[0] == 'endgame tablebase: mate in 10', infos[0]
        assert infos[1] == 'endgame tablebase: lost, mated in 9', infos[1]


def test_ais_keep_drawn_endgames():
    """In a drawn endgame both AIs play only moves that keep the draw."""
    import ai
    import al1s
    rng = random.Random(13)
    found = 0
    for game, _, _ in random_positions('KR-KAABB', tb.DRAW, 20, rng, black=True):
        worse = tables().root(arona.Board(game))[3]
        if not worse:
            continue
        found += 1
        for model in (arona.Arona(time_limit=0.3, tables=tables()),
                      al1s.AL1S(time_limit=0.3, tables=tables())):
            control = ai.SearchControl()
            move = model.choose_move(game.copy(), control)
            assert arona.move_from_tuple(move) not in worse, (model.name, str(game), move)
            assert control.info.startswith('endgame tablebase: draw · '), control.info
        if found == 3:
            break
    assert found == 3


def test_searches_use_the_tables_inside():
    """A capture into a won table is seen as a mate at once: by A.R.O.N.A.'s
    search with the exact distance, and by AL-1S's tree as a won leaf."""
    import al1s
    # Chariot vs 2 Elephants + Horse (no table): taking the horse leads into 车胜双象
    g = game_of({0: '..b.k....', 2: '....b....', 4: '....n....', 6: '....R....', 9: '...K.....'})
    assert tables().probe(g) is None
    after = g.copy()
    after.make_move((6, 4, 4, 4))
    result, plies = tables().probe(after)
    assert result == tb.LOSS
    s = arona.Search(g, 2.0, tables=tables())
    move, info = s.run()
    assert move == (6, 4, 4, 4) and s.score == arona.MATE - 1 - plies, info
    assert s.table_hits > 0 and 'tablebase hits' in info
    without = arona.Search(g, 0.5, tables=None)
    without.run()
    assert without.score < arona.MATE_BOUND
    # AL-1S: the position after the capture is a leaf with the exact value
    b = arona.Board(g)
    tree = al1s.MCTS(al1s.AL1S(None).network(), b, tables=tables())
    tree.run(sims=300)
    i = list(tree.root.moves).index(arona.move_from_tuple((6, 4, 4, 4)))
    child = tree.root.children[i]
    assert child is not None and child.terminal == -1.0 and tree.table_hits > 0
    assert tree.move_value(i) == 1.0


def test_selfplay_ends_in_the_tables():
    """Training (train_al1s_gpu.py): a self-play game that reaches a table
    ends with the table's result, and the table's perfect play to the mate
    becomes training examples."""
    try:
        import train_al1s_gpu as tg
    except ImportError:                                  # PyTorch is not installed here
        return
    rng = np.random.default_rng(1)
    start = game_of({0: '..b.k....', 2: '....b....', 6: '........R', 9: '...K.....'})    # 车胜双象
    g = tg.SelfPlayGame(rng, 50, start, tables())
    g.start_move()
    assert g.result == (arona.RED, 'tablebase') and g.tree is None
    assert len(g.positions) == g.table_positions == 19     # Red, Black, ... Red: 19 plies to mate
    for k, (side, feats, moves, pi, z) in enumerate(g.positions):
        assert side == k % 2 and z == (1.0 if side == arona.RED else -1.0)
        assert len(moves) == len(pi) and abs(pi.sum() - 1) < 1e-6
    # a drawn table: only that position, value 0
    drawn = game_of({0: '..bakab..', 5: 'R........', 9: '...K.....'})          # 车 vs 士象全, set up
    g = tg.SelfPlayGame(rng, 50, drawn, tables())
    g.start_move()
    assert g.result == (None, 'tablebase') and len(g.positions) == 1 and g.positions[0][4] == 0
    # not in a table: the game goes on with the search
    g = tg.SelfPlayGame(rng, 50, None, tables())
    g.start_move()
    assert g.result is None and g.tree is not None and not g.positions


def test_without_tables():
    """No tables built: nothing is used, and the AIs play as before."""
    d = tempfile.mkdtemp(prefix='betaqi_tb_none_')
    try:
        assert tb.shared(d) is None and arona.endgame_tables(None) is None
        assert arona.endgame_tables(tables()) is tables()
        g = game_of({0: '..b.k....', 2: '....b....', 6: '........R', 9: '...K.....'})
        info = arona.Search(g, 0.3, tables=tb.shared(d)).run()[1]
        assert 'tablebase' not in info
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_one_process_and_resume_give_the_same_table():
    """A build with one process, and one stopped half way and started again,
    give exactly the tables built with two processes."""
    d = tempfile.mkdtemp(prefix='betaqi_tb_resume_')
    old = tb.CHUNK
    try:
        tb.build(['KR-KB'], d, workers=1, quiet=True)
        os.remove(tb.table_path(d, 'KR-KB'))
        tb.CHUNK = 500                                   # many small chunks
        t = tb.Table('KR-KB')
        tmp = os.path.join(d, 'tmp_KR-KB')
        os.makedirs(tmp)
        for lo in range(0, t.placements // 2, tb.CHUNK):  # the first half, as if stopped
            tb.gen_chunk((d, 'KR-KB', lo, min(lo + tb.CHUNK, t.placements), tmp))
        tb.build(['KR-KB'], d, workers=1, quiet=True)
        with open(os.path.join(d, 'log.txt'), encoding='utf-8') as f:
            assert 'going on' in f.read()
        for key in ('KR-K', 'KR-KB'):
            a = np.load(tb.table_path(d, key))
            b = np.load(tb.table_path(tables().directory, key))
            assert np.array_equal(a, b), key
        assert not os.path.exists(tmp)
    finally:
        tb.CHUNK = old
        tb._arrays.clear()                               # the in-process build kept files open
        gc.collect()
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------

if __name__ == '__main__':
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith('test_') and callable(fn)]
    failed = 0
    try:
        for name, fn in tests:
            t0 = time.time()
            try:
                fn()
                print(f'PASS  {name}  ({time.time() - t0:.1f}s)')
            except AssertionError as e:
                failed += 1
                print(f'FAIL  {name}  {e!r}')
    finally:
        if 'dir' in _built:
            _built['tb'].close()
            gc.collect()
            shutil.rmtree(_built['dir'], ignore_errors=True)
    print(f'\n{len(tests) - failed}/{len(tests)} tests passed')
    raise SystemExit(1 if failed else 0)

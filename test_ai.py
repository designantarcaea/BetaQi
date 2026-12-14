"""
test_ai.py - checks for the AI models (ai.py, arona.py, al1s.py).

Run with:   python test_ai.py      (or: python -m pytest test_ai.py)
"""

import os
import random
import tempfile
import time

import numpy as np

import ai
import al1s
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
    assert names == ['A.R.O.N.A.', 'AL-1S', '名もなき神々の王女']     # (Random is not listed)
    for m in ai.MODELS:
        assert m.name and m.description and callable(m.choose_move) and callable(m.consider_draw)
        for level in ai.levels_of(m):
            assert level in ai.LEVELS and m.level_note(level)
    assert ai.levels_of(ai.RandomModel()) == ()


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
    assert ai.levels_of(arona.Arona()) == ai.LEVELS[:4] == tuple(arona.LEVELS)
    for level in arona.Arona.levels:
        control = ai.SearchControl(level)
        move = arona.Arona(time_limit=0.3).choose_move(g.copy(), control)
        assert move in g.legal_moves(), level


def test_basic_level_is_quick_and_shallow():
    g = xq.GameState()
    control = ai.SearchControl('BASIC')
    t0 = time.time()
    arona.Arona().choose_move(g.copy(), control)
    assert time.time() - t0 < 1.5
    assert control.info.startswith('depth 2') or control.info.startswith('depth 1')


# ----- AL-1S ---------------------------------------------------------------

def test_al1s_encodes_every_legal_move():
    rng = random.Random(2)
    for _ in range(5):
        b = arona.Board(xq.GameState())
        for _ in range(150):
            moves = b.legal_moves()
            if not moves:
                break
            assert len(set(al1s.move_indices(moves, b.side))) == len(moves)
            feats = al1s.features(b)
            assert len(set(feats)) == len(feats) == len(b.pieces[0]) + len(b.pieces[1])
            b.make(rng.choice(moves))


def test_al1s_sees_both_colours_the_same_way():
    # Turned round, the start position looks the same to Black as to Red.
    red = arona.Board(xq.GameState())
    black = arona.Board(xq.GameState(turn=xq.BLACK))
    assert sorted(al1s.features(red)) == sorted(al1s.features(black))
    assert (sorted(al1s.move_indices(red.legal_moves(), red.side))
            == sorted(al1s.move_indices(black.legal_moves(), black.side)))


def test_al1s_mirror_tables():
    n = al1s.NUM_MOVES
    assert (al1s.MIRROR_MOVE[al1s.MIRROR_MOVE] == np.arange(n)).all()
    assert (al1s.MIRROR_FEATURE[al1s.MIRROR_FEATURE] == np.arange(al1s.NUM_FEATURES)).all()


def test_al1s_network_output():
    b = arona.Board(xq.GameState())
    for net in (al1s.Network.untrained(), al1s.AL1S().network()):
        p, v = net.evaluate(b, b.legal_moves())
        assert len(p) == 44 and abs(p.sum() - 1) < 1e-5 and -1 <= v <= 1


def test_al1s_plays_a_legal_move():
    g = xq.GameState()
    move, info = think(al1s.AL1S(time_limit=0.5), g)
    assert move in g.legal_moves() and 'simulations' in info


def test_al1s_wins_in_one():
    # A move that wins at once is played without searching, with any network
    # (the trained one rates the slower win here about +1 as well).
    g = position({0: '....k....', 1: 'R........', 5: '........R', 9: '...K.....'})
    for weights in (al1s.WEIGHTS_FILE, None):
        move, info = think(al1s.AL1S(weights, time_limit=1.0), g)
        after = g.copy()
        after.make_move(move)
        out = after.outcome()
        assert out is not None and out.winner == xq.RED, (weights, move, info)
        assert 'wins at once' in info, info
    assert al1s.winning_move(arona.Board(xq.GameState())) is None


def test_al1s_takes_a_free_chariot():
    if not os.path.exists(al1s.WEIGHTS_FILE):
        return                                   # needs the trained network
    g = position({0: '...k.....', 5: 'R.......r', 9: '....K....'})
    move, _ = think(al1s.AL1S(time_limit=1.0), g)
    assert move == (5, 0, 5, 8)


def test_al1s_cancel_stops_quickly():
    g = xq.GameState()
    t0 = time.time()
    move, _ = think(al1s.AL1S(time_limit=10.0), g, cancel=True)
    assert time.time() - t0 < 1.0
    assert move in g.legal_moves()


def test_al1s_keeps_its_tree():
    g = xq.GameState()
    model = al1s.AL1S(time_limit=0.5)
    g.make_move(think(model, g)[0])
    move, info = think(model, g)                 # it also plays Black's reply
    assert move in g.legal_moves() and 'kept' in info, info


def test_ais_play_from_a_set_up_position():
    # A position from the editor (few pieces, Black to move, no history):
    # both AIs play a legal move, and A.R.O.N.A. finds the mate in one.
    rows = {0: '...k.....', 1: '....a....', 5: '.......r.', 6: '....P....', 9: '.....K...'}
    g = position(rows, xq.BLACK)
    assert xq.setup_problems(g.board, xq.BLACK) == []
    for model in (arona.Arona(time_limit=0.5), al1s.AL1S(time_limit=0.5)):
        move, info = think(model, g)
        assert move in g.legal_moves(), (model.name, move, info)
    # two Chariots: one holds row 8, the other mates on row 9
    g = position({0: '...k.....', 7: '........r', 8: 'r........', 9: '.....K...'}, xq.BLACK)
    assert xq.setup_problems(g.board, xq.BLACK) == []
    for model in (arona.Arona(time_limit=0.5), al1s.AL1S(time_limit=0.5)):
        move, info = think(model, g)
        after = g.copy()
        after.make_move(move)
        out = after.outcome()
        assert out is not None and out.winner == xq.BLACK, (model.name, move, info)


def _perpetual_check_game(start_black, plies):
    """Red's Chariot checks from files 3 and 4 in turn while the black General
    steps aside; `plies` moves of that cycle played."""
    if start_black:      # from the position after Red's first check
        g = position({0: '...k.....', 5: '...R.....', 9: '.....K...'}, xq.BLACK)
        cycle = [(0, 3, 0, 4), (5, 3, 5, 4), (0, 4, 0, 3), (5, 4, 5, 3)]
    else:
        g = position({0: '...k.....', 5: '....R....', 9: '.....K...'})
        cycle = [(5, 4, 5, 3), (0, 3, 0, 4), (5, 3, 5, 4), (0, 4, 0, 3)]
    for move in (cycle * 3)[:plies]:
        g.make_move(move)
    return g


def test_engine_board_repetition_rules():
    g = _perpetual_check_game(False, 4)          # back at the start, Red to move
    assert arona.Board(g).repetition_value() == -1      # Red gave every check: lost
    g = _perpetual_check_game(False, 5)          # Black to move, seen once before
    assert arona.Board(g).repetition_value() == 1
    g = _perpetual_check_game(False, 8)          # the third time: how self-play ends it
    assert al1s.repetition_result(arona.Board(g)) == (arona.BLACK, 'perpetual check')
    assert al1s.repetition_result(arona.Board(xq.GameState())) == (None, 'repetition')
    g = position({0: '...k.....', 1: '....a....', 9: '.....K...'})
    assert arona.Board(g).dead_draw()
    assert not arona.Board(xq.GameState()).dead_draw()


def test_ais_follow_the_repetition_rules():
    # Black: the move that repeats the position a third time wins (Red's perpetual check)
    g = _perpetual_check_game(False, 7)
    # Red: the check that would repeat the position a third time loses, so it is not played
    h = _perpetual_check_game(True, 7)
    assert h.repetition_verdicts()[(5, 4, 5, 3)].winner == xq.BLACK
    for model in (arona.Arona(time_limit=0.3), al1s.AL1S(time_limit=0.3)):
        move, info = think(model, g)
        assert move == (0, 4, 0, 3) and 'repetition rules' in info, (model.name, move, info)
        move, info = think(model, h)
        assert move in h.legal_moves() and move != (5, 4, 5, 3), (model.name, move, info)


def test_al1s_mate_check_in_endgames():
    # Two Chariots: mate in 2 (not in 1), so the mate check has to find it.
    g = position({0: '....k....', 2: 'R........', 3: '........R', 9: '...K.....'})
    assert al1s.winning_move(arona.Board(g)) is None
    move, info = think(al1s.AL1S(time_limit=1.0), g)
    assert 'forced mate found by the mate check' in info, info
    assert move in g.legal_moves()


def test_al1s_fading():
    # a leaf's network value is multiplied by its fading factor
    b = arona.Board(xq.GameState())
    b.clock = 60
    tree = al1s.MCTS(al1s.AL1S(None).network(), b)
    leaf = tree.descend()
    assert leaf[6] == 1 - 61 / (2 * xq.NO_CAPTURE_DRAW_PLIES), leaf[6]   # one more quiet ply
    assert al1s.MCTS(tree.net, b, fading=False).descend()[6] == 1.0


def test_random_endgames_for_training():
    import train_al1s_gpu
    rng = np.random.default_rng(7)
    for _ in range(30):
        g = train_al1s_gpu.random_endgame(rng)
        assert xq.setup_problems(g.board, g.turn) == [] and g.outcome() is None
        assert sum(p is not None for row in g.board for p in row) <= 14


def test_al1s_every_level_plays_a_legal_move():
    model = al1s.AL1S(time_limit=0.2)
    assert ai.levels_of(model) == ai.LEVELS
    g = xq.GameState()
    for level in model.levels:
        control = ai.SearchControl(level)
        assert model.choose_move(g.copy(), control) in g.legal_moves(), level


def test_princess_levels():
    import princess
    model = princess.Princess(time_limit=0.2)
    assert ai.levels_of(model) == ('EXPERT', 'MASTER', 'RE:MASTER') == ai.LEVELS[2:]
    assert [princess.LEVELS[x]['time'] for x in model.levels] == [4.0, 10.0, 25.0]
    g = xq.GameState()
    for level in model.levels:
        control = ai.SearchControl(level)
        assert model.choose_move(g.copy(), control) in g.legal_moves(), level
        assert control.info.startswith('AL-1S: '), control.info


def test_princess_hands_the_endgame_to_arona():
    import princess
    start = xq.GameState()
    rn_rc = position({0: '..bakab..', 2: '.r..c....', 5: 'R.....N..', 9: '...K.....'})
    two_r = position({0: '..bakab..', 2: '.r..n....', 5: 'R.......R', 9: '...K.....'})
    assert princess.phase(start) == 16 and not princess.is_endgame(start)
    assert princess.phase(rn_rc) == 6 and princess.is_endgame(rn_rc)       # R+N vs R+C
    assert princess.phase(two_r) == 7 and not princess.is_endgame(two_r)   # 2R vs R+N
    model = princess.Princess(time_limit=0.5, tables=None)
    move, info = think(model, rn_rc)
    assert move in rn_rc.legal_moves() and info.startswith('endgame, A.R.O.N.A.: depth'), info
    move, info = think(model, two_r)
    assert move in two_r.legal_moves() and info.startswith('AL-1S: '), info
    # the shortcuts still come first: two Chariots mate at once
    g = position({0: '....k....', 1: 'R........', 5: '........R', 9: '...K.....'})
    move, info = think(model, g)
    after = g.copy()
    after.make_move(move)
    assert after.outcome().winner == xq.RED and 'wins at once' in info, info


# Draw offers: Red (to move) offers, the AI plays Black.
PAWNS = {3: 'p.p.p.p.p', 6: 'P.P.P.P.P'}
ROOK_FOR_AI = {**PAWNS, 0: 'r.bakab..', 9: '..BAKAB..'}        # Black a Chariot up
ROOK_FOR_PLAYER = {**PAWNS, 0: '..bakab..', 9: 'R.BAKAB..'}    # Black a Chariot down


def _draw_answers(model):
    answers = []
    for rows in (None, ROOK_FOR_AI, ROOK_FOR_PLAYER):
        g = xq.GameState() if rows is None else position(rows)
        before = str(g)
        accept, info = model.consider_draw(g, ai.SearchControl())
        assert str(g) == before and isinstance(accept, bool), info
        assert ('accepts' if accept else 'declines') in info, info
        answers.append(accept)
    return answers


def test_arona_considers_draws():
    # level at the start, a Chariot up: no, a Chariot down: gladly
    assert _draw_answers(arona.Arona(time_limit=0.5, tables=None)) == [True, False, True]


def test_al1s_considers_draws():
    assert _draw_answers(al1s.AL1S(time_limit=0.5, tables=None)) == [True, False, True]


def test_princess_considers_draws():
    import princess
    model = princess.Princess(time_limit=0.5, tables=None)
    accept, info = model.consider_draw(xq.GameState(), ai.SearchControl())
    assert accept and info.startswith('AL-1S accepts'), info
    accept, info = model.consider_draw(position(ROOK_FOR_AI), ai.SearchControl())
    assert not accept and info.startswith('A.R.O.N.A. declines'), info


def test_draw_offer_cancel_and_random():
    g = xq.GameState()
    control = ai.SearchControl()
    control.cancel()
    for model in (arona.Arona(time_limit=10.0), al1s.AL1S(time_limit=10.0)):
        t0 = time.time()
        accept, info = model.consider_draw(g.copy(), control)
        assert time.time() - t0 < 1.5 and isinstance(accept, bool), (model.name, info)
    answers = {ai.RandomModel().consider_draw(g, control)[0] for _ in range(60)}
    assert answers == {True, False}


def test_al1s_training_gradients():
    # Backpropagation in train_al1s.py must match numerical derivatives.
    import train_al1s
    rng = np.random.default_rng(0)
    params = {k: v.astype(np.float64) for k, v in al1s.init_params(3).items()}
    params['Wp'] *= 30
    params['wv2'] *= 30
    b = 4
    x = np.zeros((b, al1s.NUM_FEATURES))
    mask = np.zeros((b, al1s.NUM_MOVES), bool)
    target = np.zeros((b, al1s.NUM_MOVES))
    for i in range(b):
        x[i, rng.choice(al1s.NUM_FEATURES, 30, replace=False)] = 1
        idx = rng.choice(al1s.NUM_MOVES, 40, replace=False)
        mask[i, idx] = True
        target[i, idx] = rng.dirichlet(np.ones(40))
    z = rng.uniform(-1, 1, b)
    _, _, grads = train_al1s.loss_and_grads(params, x, mask, target, z)
    for name, grad in grads.items():
        flat, g = params[name].reshape(-1), grad.reshape(-1)
        j = int(np.argmax(np.abs(g)))
        old = flat[j]
        flat[j] = old + 1e-5
        up = sum(train_al1s.loss_and_grads(params, x, mask, target, z)[:2])
        flat[j] = old - 1e-5
        down = sum(train_al1s.loss_and_grads(params, x, mask, target, z)[:2])
        flat[j] = old
        numeric = (up - down) / 2e-5
        assert abs(numeric - g[j]) <= 1e-6 * max(1.0, abs(numeric)), name


# ----- AL-1S's bigger network (ResNetwork) ----------------------------------

def _random_resnet_file(blocks=2, channels=8, seed=0):
    """A ResNetwork weights file with random weights."""
    rng = np.random.default_rng(seed)
    c = channels
    r = lambda *shape: (rng.standard_normal(shape) * 0.2).astype(np.float32)
    params = {'kind': np.array('resnet'), 'blocks': np.array(blocks), 'channels': np.array(c),
              'stem_w': r(9 * al1s.INPUT_PLANES, c), 'stem_b': r(c),
              'res_w': r(2 * blocks, 9 * c, c), 'res_b': r(2 * blocks, c),
              'pol_w': r(9 * c, c), 'pol_b': r(c),
              'pol_out_w': r(c, al1s.NUM_MOVE_TYPES), 'pol_out_b': r(al1s.NUM_MOVE_TYPES),
              'val_w': r(c, 4), 'val_b': r(4), 'val_fc1_w': r(360, 128), 'val_fc1_b': r(128),
              'val_fc2_w': r(128), 'val_fc2_b': r(1)}
    path = os.path.join(tempfile.mkdtemp(), 'resnet_test.npz')
    np.savez(path, **params)
    return path


def _random_positions(n_games=3, plies=60, seed=5):
    rng = random.Random(seed)
    for _ in range(n_games):
        b = arona.Board(xq.GameState())
        for _ in range(plies):
            moves = b.legal_moves()
            if not moves:
                break
            yield b
            b.make(rng.choice(moves))


def test_al1s_move_types():
    # Each move is a different (from square, move type) pair: the policy head's
    # 52 planes x 90 squares cover all 2138 moves.
    pairs = set(zip(al1s.MOVE_FROM.tolist(), al1s.MOVE_TYPE.tolist()))
    assert len(pairs) == al1s.NUM_MOVES
    assert 0 <= al1s.MOVE_TYPE.min() and al1s.MOVE_TYPE.max() < al1s.NUM_MOVE_TYPES


def test_al1s_bigger_network_plays():
    path = _random_resnet_file()
    net = al1s.load_network(path)
    assert net.kind == 'resnet'
    for b in _random_positions(n_games=1, plies=20):
        p, v = net.evaluate(b, b.legal_moves())
        assert len(p) == len(b.legal_moves()) and abs(p.sum() - 1) < 1e-5 and -1 <= v <= 1
    g = xq.GameState()
    move, info = think(al1s.AL1S(path, time_limit=0.5), g)
    assert move in g.legal_moves() and 'simulations' in info


def test_al1s_bigger_network_matches_pytorch():
    # The numpy network in the game must give exactly what PyTorch trained.
    try:
        import torch
        import train_al1s_gpu
    except ImportError:
        return                                   # PyTorch is only needed for training
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = train_al1s_gpu.AL1SNet(blocks=2, channels=8)
    for m in model.modules():                    # batch norm with non-trivial statistics
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.3, 0.3)
    model.eval()
    path = os.path.join(tempfile.mkdtemp(), 'exported.npz')
    train_al1s_gpu.export_npz(model, path)
    net = al1s.load_network(path)
    for b in _random_positions(n_games=2, plies=40):
        moves = b.legal_moves()
        p, v = net.evaluate(b, moves)
        x = np.zeros(al1s.NUM_FEATURES, np.float32)
        x[al1s.features(b)] = 1
        with torch.no_grad():
            logits, v_t = model(torch.from_numpy(x).view(1, 14, 10, 9))
        idx = al1s.move_indices(moves, b.side)
        p_t = torch.softmax(logits[0, idx], 0).numpy()
        assert np.abs(p - p_t).max() < 1e-5 and abs(v - float(v_t[0])) < 1e-5


def test_al1s_batched_search():
    # The search used on the GPU (virtual loss, 16 leaves at a time), here
    # with the numpy network: it finds the win, and afterwards every visit is
    # counted once and no leaf is left waiting.
    net = al1s.load_network(_random_resnet_file())
    batch = lambda leaves: [net.evaluate_encoded(leaf[3], leaf[4]) for leaf in leaves]
    g = position({0: '....k....', 1: 'R........', 5: '........R', 9: '...K.....'})
    tree = al1s.MCTS(net, arona.Board(g))
    tree.run_batched(batch, batch=16, sims=600)
    after = g.copy()
    after.make_move(arona.move_to_tuple(tree.root.moves[tree.best_index()]))
    assert after.outcome() is not None and after.outcome().winner == xq.RED

    tree = al1s.MCTS(net, arona.Board(xq.GameState()))
    tree.run_batched(batch, batch=16, sims=300)
    stack = [tree.root]
    while stack:
        node = stack.pop()
        assert not node.pending
        if node.N is not None:
            assert node.N.sum() == node.visits and (np.abs(node.W) <= node.N + 1e-9).all()
            stack.extend(c for c in node.children if c is not None)


def test_al1s_gpu_switch():
    # With device 'GPU', AL-1S runs the bigger network with PyTorch (here on
    # the CPU, as this test may run without a GPU) and gets the same answers.
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)
    path = _random_resnet_file()
    net = al1s.load_network(path)
    tnet = al1s.TorchNetwork(net, 'cpu')
    for b in _random_positions(n_games=1, plies=30):
        moves = b.legal_moves()
        p, v = net.evaluate(b, moves)
        p_t, v_t = tnet.evaluate(b, moves)
        assert np.abs(p - p_t).max() < 1e-5 and abs(v - v_t) < 1e-5
    model = al1s.AL1S(path, time_limit=0.5)
    model.gpu_device = 'cpu'
    assert model.gpu_status()[0]
    model.device = 'GPU'
    g = xq.GameState()
    move, info = think(model, g)
    assert move in g.legal_moves() and info.endswith('GPU'), info
    # the small network stays on the CPU (None: an untrained small network)
    small = al1s.AL1S(None, time_limit=0.3)
    small.gpu_device = 'cpu'
    small.device = 'GPU'
    assert not small.gpu_status()[0]
    move, info = think(small, g)
    assert move in g.legal_moves() and 'GPU not used' in info, info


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

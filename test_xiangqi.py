"""
test_xiangqi.py - checks for the rules in xiangqi.py.

Run with:   python test_xiangqi.py      (or: python -m pytest test_xiangqi.py)
"""

import time

import xiangqi as xq

EMPTY = '.........'


def position(rows, turn=xq.RED):
    """rows: dict {row number: 9-char string}; all other rows are empty."""
    return xq.GameState.from_rows([rows.get(r, EMPTY) for r in range(10)], turn)


def targets(game, r, c):
    return sorted((m[2], m[3]) for m in game.legal_moves_from(r, c))


def perft(game, depth):
    """Count all move sequences of the given length (a standard move-generator check)."""
    if depth == 0:
        return 1
    total = 0
    for move in game.legal_moves():
        game.make_move(move)
        total += perft(game, depth - 1)
        game.undo()
    return total


# ---------------------------------------------------------------------------

def test_perft_from_start():
    # Known reference counts for the Xiangqi starting position.
    g = xq.GameState()
    assert perft(g, 1) == 44
    assert perft(g, 2) == 1920
    assert perft(g, 3) == 79666


def test_horse_leg_blocks():
    g = xq.GameState()
    # Red horse on (9,1): its leg towards (8,3) is blocked by the Elephant on (9,2).
    assert targets(g, 9, 1) == [(7, 0), (7, 2)]


def test_elephant_eye_and_river():
    g = position({0: '....k....', 5: '..B......', 9: '...K.....'})
    # From (5,2) it may not cross the river to row 3.
    assert targets(g, 5, 2) == [(7, 0), (7, 4)]
    g = position({0: '....k....', 6: '.P.......', 5: '..B......', 9: '...K.....'})
    # The eye at (6,1) is blocked, so (7,0) is not reachable.
    assert targets(g, 5, 2) == [(7, 4)]


def test_cannon_needs_exactly_one_screen():
    g = xq.GameState()
    t = targets(g, 7, 1)
    assert (0, 1) in t          # jumps over the black cannon to take the horse
    assert (2, 1) not in t      # cannot take the black cannon without a screen
    assert (3, 1) in t and (1, 1) not in t


def test_soldier_moves():
    g = xq.GameState()
    assert targets(g, 6, 0) == [(5, 0)]               # before the river: forward only
    g = position({0: '...k.....', 4: '....P....', 9: '....K....'})
    assert targets(g, 4, 4) == [(3, 4), (4, 3), (4, 5)]  # after the river: also sideways


def test_general_and_advisor_stay_in_palace():
    g = position({0: '....k....', 9: '...KA....'})
    assert targets(g, 9, 3) == [(8, 3)]
    assert targets(g, 9, 4) == [(8, 3), (8, 5)]


def test_flying_general_pins_piece():
    # The red Chariot is the only thing between the two Generals,
    # so it may only move along the file.
    g = position({0: '....k....', 5: '....R....', 9: '....K....'})
    assert all(tc == 4 for _, tc in targets(g, 5, 4))
    # The red General may not step onto an open file facing the black General.
    g = position({0: '...k.....', 9: '....K....'})
    assert (9, 3) not in targets(g, 9, 4)


def test_must_answer_check():
    # Black chariot gives check along the file; every legal move must stop it.
    g = position({0: '...k.....', 4: '....r....', 9: '....K..R.'})
    assert g.in_check()
    for move in g.legal_moves():
        g.make_move(move)
        assert not g.in_check(xq.RED)
        g.undo()


def test_checkmate():
    g = position({0: '....k...R', 1: 'R........', 9: '...K.....'}, turn=xq.BLACK)
    assert g.in_check()
    assert g.outcome() == xq.Outcome(xq.RED, 'checkmate')


def test_stalemate_is_a_loss():
    g = position({0: '....k....', 1: 'R........', 2: '.....R...', 9: '...K.....'},
                 turn=xq.BLACK)
    assert not g.in_check()
    out = g.outcome()
    assert out is not None and out.winner == xq.RED and out.reason.startswith('stalemate')


def test_undo_restores_position():
    g = xq.GameState()
    start = str(g)
    for move in [(7, 1, 7, 4), (0, 7, 2, 6), (7, 4, 3, 4)]:   # includes a capture
        g.make_move(move)
    for _ in range(3):
        g.undo()
    assert str(g) == start and g.history == [] and g.no_capture_plies == 0
    assert g.position_counts == {g.position_key(): 1}


def test_repetition_draw():
    g = xq.GameState()
    shuffle = [(9, 1, 7, 2), (0, 1, 2, 2), (7, 2, 9, 1), (2, 2, 0, 1)]
    for _ in range(2):
        for move in shuffle:
            assert g.outcome() is None
            g.make_move(move)
    assert g.outcome() == xq.Outcome(None, 'same position three times')


def play_cycle(g, cycle, times):
    """Play the moves of `cycle` `times` times; the game must go on until the
    very last move."""
    moves = cycle * times
    for i, move in enumerate(moves):
        assert g.outcome() is None, (i, g.outcome())
        assert move in g.legal_moves(), (i, move)
        g.make_move(move)
    return g.outcome()


# Red's Chariot checks from files 3 and 4 in turn; the black General steps aside.
CHECK_ROWS = {0: '...k.....', 5: '....R....', 9: '.....K...'}
CHECK_CYCLE = [(5, 4, 5, 3), (0, 3, 0, 4), (5, 3, 5, 4), (0, 4, 0, 3)]


def test_perpetual_check_loses():
    out = play_cycle(position(CHECK_ROWS), CHECK_CYCLE, 2)
    assert out == xq.Outcome(xq.BLACK, 'Red kept giving check (perpetual check, 长将)')


def test_repetition_verdicts():
    g = position(CHECK_ROWS)
    for move in (CHECK_CYCLE * 2)[:7]:
        g.make_move(move)
    verdicts = g.repetition_verdicts()          # Black's next move ends the game
    assert verdicts == {(0, 4, 0, 3): xq.Outcome(
        xq.BLACK, 'Red kept giving check (perpetual check, 长将)')}


# Red's Chariot chases a black Cannon between files 0 and 1.
CHASE_ROWS = {0: '...aka...', 2: 'c........', 5: '.R.......', 9: '...K.....'}
CHASE_CYCLE = [(5, 1, 5, 0), (2, 0, 2, 1), (5, 0, 5, 1), (2, 1, 2, 0)]


def test_perpetual_chase_of_unprotected_piece_loses():
    g = position(CHASE_ROWS)
    assert g.classify_move((5, 1, 5, 0)) == ('chase', True)
    out = play_cycle(g, CHASE_CYCLE, 2)
    assert out is not None and out.winner == xq.BLACK and out.reason.startswith('Red'), out


def test_chasing_a_protected_piece_is_allowed():
    # A black Chariot on row 2 protects the Cannon: taking it would cost Red
    # its Chariot, so the Chariot's moves are not chases and the game is a draw.
    rows = dict(CHASE_ROWS)
    rows[2] = 'c.......r'
    g = position(rows)
    assert g.classify_move((5, 1, 5, 0)) == ('idle', False)
    assert play_cycle(g, CHASE_CYCLE, 2) == xq.Outcome(None, 'same position three times')


def test_mate_threat_and_check_are_classified():
    # Red's first Chariot holds row 1; the second, once on an open file,
    # mates on row 0. Its move to file 7 is a mate threat (杀).
    g = position({0: '....k....', 1: 'R........', 3: '........P', 5: '........R',
                  9: '.....K...'})
    assert g.classify_move((5, 8, 5, 7)) == ('mate', True)
    assert g.classify_move((5, 8, 5, 4)) == ('check', True)


def test_no_attacking_pieces_is_a_draw():
    g = position({0: '...k.....', 1: '....a....', 8: '....A....', 9: '.....K...'})
    assert g.outcome() == xq.Outcome(None, 'neither side has a piece that can attack')
    g = position({0: '...k.....', 6: 'P........', 9: '.....K...'})
    assert g.outcome() is None                  # a Soldier can still attack


def test_judge_repetition_table():
    idle, check, mate = ('idle', False), ('check', True), ('mate', True)
    chase_r, chase_p = ('chase', True), ('chase', False)   # serious / protected piece
    R, B = xq.RED, xq.BLACK
    judge = xq.judge_repetition
    assert judge({R: [check, check], B: [idle, idle]}).winner == B         # 长将
    assert judge({R: [check, idle], B: [idle, idle]}).winner is None       # 一将一闲
    assert judge({R: [check, check], B: [check, check]}).winner is None    # both 长将
    assert judge({R: [check, check], B: [chase_r, chase_r]}).winner == B   # 长将 vs 长捉
    assert judge({R: [chase_p, chase_p], B: [idle, idle]}).winner == B     # 长捉, other allowed
    assert judge({R: [chase_r, chase_r], B: [chase_p, chase_p]}).winner == B   # 26.9.1
    assert judge({R: [chase_p, chase_p], B: [chase_p, chase_p]}).winner is None  # 26.9.4
    assert judge({R: [mate, mate], B: [chase_p, chase_p]}).winner == B     # 长杀
    assert judge({R: [check, mate], B: [chase_r, chase_r]}).winner is None  # both must change


def test_can_stand_points():
    def points(piece):
        return sum(xq.can_stand(piece, r, c) for r in range(10) for c in range(9))
    for side in (xq.RED, xq.BLACK):
        assert points(side + 'K') == 9
        assert points(side + 'A') == 5
        assert points(side + 'B') == 7
        assert points(side + 'P') == 45 + 10      # enemy half + 2 rows x 5 files
        assert points(side + 'R') == 90
    # every piece of the start position stands on a point it can stand on
    board = xq.initial_board()
    assert all(xq.can_stand(p, r, c) for r, row in enumerate(board)
               for c, p in enumerate(row) if p is not None)
    assert not xq.can_stand('wA', 8, 3) and xq.can_stand('wA', 8, 4)
    assert not xq.can_stand('wB', 3, 2)              # across the river
    assert not xq.can_stand('wP', 7, 0)              # behind its starting row
    assert not xq.can_stand('wP', 6, 1) and xq.can_stand('wP', 4, 1)
    assert xq.can_stand('bP', 4, 4) and not xq.can_stand('bP', 2, 4)


def test_setup_problems():
    def problems(rows, turn=xq.RED):
        return xq.setup_problems(position(rows, turn).board, turn)
    assert xq.setup_problems(xq.initial_board(), xq.RED) == []
    assert problems({0: '...k.....', 9: '....K....'}) == []
    # Generals facing each other on an open file
    assert problems({0: '....k....', 9: '....K....'}) == [
        'The two Generals face each other on an open file']
    # Black is in check although it is Red's turn
    assert problems({0: '...k.....', 5: '...R.....', 9: '....K....'}) == [
        'Black is in check, but it is Red\'s turn']
    assert problems({0: '...k.....', 5: '...R.....', 9: '....K....'}, xq.BLACK) == []
    # missing General, too many pieces, impossible points, Soldiers sharing a file
    assert 'Black needs exactly one General' in problems({9: '....K....'})
    assert 'Red has 3 Chariots (at most 2)' in problems(
        {0: '...k.....', 5: 'RRR......', 9: '....K....'})
    assert 'Red Advisor on a point it can never reach' in problems(
        {0: '...k.....', 9: '....KA...', 8: '...A.....'})
    assert 'Two Red Soldiers share a file before the river' in problems(
        {0: '...k.....', 5: 'P........', 6: 'P........', 9: '....K....'})


def test_placement_problem():
    g = position({0: '...k.....', 6: 'P........', 9: '....K....'})
    b = g.board
    assert xq.placement_problem(b, 'wA', 8, 4) is None
    assert xq.placement_problem(b, 'wA', 8, 3) == xq.WHERE_IT_STANDS['A']
    assert xq.placement_problem(b, 'wP', 5, 0) is not None       # same file, before the river
    assert xq.placement_problem(b, 'wP', 5, 0, moving_from=(6, 0)) is None   # moving it is fine
    assert xq.placement_problem(b, 'wP', 4, 0) is None           # across the river is fine
    b[5][3] = b[5][5] = 'wR'
    assert xq.placement_problem(b, 'wR', 2, 2) == 'Red already has 2 Chariots'
    assert xq.placement_problem(b, 'wR', 2, 2, moving_from=(5, 3)) is None
    assert xq.placement_problem(b, 'wK', 7, 3) is None           # a General is moved, not counted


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

"""Must-win endgames: can the AIs finish them? Red (to move) should win each.

    python endgame_test.py [--attack 1.5] [--defend 0.5] [--who arona al1s] [--only NAME ...]

Red is played by the AI under test, Black by A.R.O.N.A. The game ends by the
real rules (mate, repetition rules, 60 moves without a capture)."""
import argparse, os, sys, time
import multiprocessing as mp

CODE = sys.argv[sys.argv.index('--code') + 1] if '--code' in sys.argv else \
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NET = sys.argv[sys.argv.index('--net') + 1] if '--net' in sys.argv else None
TABLES = None if '--no-tables' in sys.argv else True       # endgame tablebases for both sides
sys.path[:0] = [CODE, PROJECT]
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')

import xiangqi as xq
import arona
import al1s

EMPTY = '.........'
# name: rows (Red at the bottom, Red to move); all are wins for Red in theory
POSITIONS = {
    'R vs K (单车胜光将)':      {1: '....k....', 5: 'R........', 9: '...K.....'},
    'R vs 2A (车胜双士)':      {0: '...ak....', 1: '....a....', 6: 'R........', 9: '.....K...'},
    'R vs 2B (车胜双象)':      {0: '..b.k....', 2: '....b....', 6: '........R', 9: '...K.....'},
    'R vs N (车胜单马)':       {0: '....k....', 2: '....n....', 6: 'R........', 9: '...K.....'},
    'high P vs K (高兵胜单将)': {0: '...k.....', 2: '......P..', 9: '.....K...'},
    'N vs K (单马胜光将)':      {1: '....k....', 5: '....N....', 9: '...K.....'},
    'C+A vs K (炮仕胜单将)':    {0: '....k....', 5: '..C......', 8: '....A....', 9: '...K.....'},
    'R+P vs A+B (车兵胜单士象)': {0: '..bak....', 3: '......P..', 6: 'R........', 9: '.....K...'},
}
# Harder: the defender has full Advisors and Elephants (士象全), or a piece is
# missing from a middlegame-like position. Red keeps its own defenders.
FULL_BLACK = '..bakab..'
FULL_RED = {8: '....A....', 9: '..B.KAB..'}
HARD = {
    '2R vs full (双车胜士象全)':   {0: FULL_BLACK, 5: 'R.......R', **FULL_RED},
    'R+N vs full (车马胜士象全)':  {0: FULL_BLACK, 5: 'R.....N..', **FULL_RED},
    'R+C vs full (车炮胜士象全)':  {0: FULL_BLACK, 5: 'R.....C..', **FULL_RED},
    'R+2P vs full (车双兵胜士象全)': {0: FULL_BLACK, 3: '..P...P..', 5: 'R........', **FULL_RED},
}


def _start_rows(remove):
    rows = [list(r) for r in str(xq.GameState()).split('\n')[:10]]
    for r, c in remove:
        rows[r][c] = '.'
    return {r: ''.join(row) for r, row in enumerate(rows)}


HARD['Black without a Chariot (少一车)'] = _start_rows([(0, 0)])
HARD['Black without N+C (少马炮)'] = _start_rows([(0, 1), (2, 1)])
# More complex: two attacking pieces, or a defender that still has an attacking
# piece, so no table holds the starting position (book wins in Xiangqi theory).
COMPLEX = {
    'N+C vs full (马炮仕相全胜士象全)': {0: FULL_BLACK, 7: '.C.....N.', **FULL_RED},
    'R+P vs full (车兵仕相全胜士象全)': {0: FULL_BLACK, 3: '....P....', 5: 'R........', **FULL_RED},
    'R+N vs R (车马仕相全胜单车)':      {0: '....k....', 2: '........r', 5: 'R........',
                                       7: '......N..', **FULL_RED},
    'R vs N+2A (车胜马双士)':          {0: '...aka...', 2: '....n....', 5: 'R........',
                                       9: '...K.....'},
    'R vs N+2B (车胜马双象)':          {0: '..b.k.b..', 2: '....n....', 5: 'R........',
                                       9: '...K.....'},
    'Black without a Horse (少一马)':  _start_rows([(0, 1)]),
}
if '--hard' in sys.argv:
    POSITIONS = HARD
if '--complex' in sys.argv:
    POSITIONS = COMPLEX


class Control:
    def __init__(self, level):
        self.level, self.info, self.cancelled = level, '', False


def play(task):
    name, who, attack, defend = task
    rows = POSITIONS[name]
    game = xq.GameState.from_rows([rows.get(r, EMPTY) for r in range(10)])
    assert xq.setup_problems(game.board, game.turn) == [], (name, xq.setup_problems(game.board, game.turn))
    red = arona.Arona(time_limit=attack, tables=TABLES) if who == 'arona' else \
        al1s.AL1S(weights=NET or al1s.WEIGHTS_FILE, time_limit=attack, tables=TABLES)
    black = arona.Arona(time_limit=defend, tables=TABLES)
    t0 = time.time()
    infos = []
    while game.outcome() is None and len(game.history) < 400:
        player = red if game.turn == xq.RED else black
        c = Control('EXPERT')
        move = player.choose_move(game.copy(), c)
        if game.turn == xq.RED:
            infos.append(c.info)
        game.make_move(move)
    out = game.outcome()
    return name, who, out, len(game.history), time.time() - t0, str(game), infos[-3:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attack', type=float, default=1.5)
    ap.add_argument('--defend', type=float, default=0.5)
    ap.add_argument('--who', nargs='+', default=['arona', 'al1s'])
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--code')
    ap.add_argument('--net')
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--hard', action='store_true')
    ap.add_argument('--no-tables', action='store_true')
    ap.add_argument('--complex', action='store_true')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    names = [n for n in POSITIONS if not args.only or any(o in n for o in args.only)]
    tasks = [(n, w, args.attack, args.defend) for w in args.who for n in names] * args.repeat
    print('code from', CODE, '| AL-1S network', NET or 'al1s_weights.npz', '| tablebases',
          'off' if TABLES is None else ('on' if arona.endgame_tables() else 'none built'), flush=True)
    wins = {w: 0 for w in args.who}
    with mp.Pool(min(args.workers, len(tasks))) as pool:
        for name, who, out, plies, secs, board, infos in pool.imap_unordered(play, tasks):
            won = out is not None and out.winner == xq.RED
            wins[who] += won
            print(f'{who:6} {name:28} -> {"WIN " if won else "FAIL"} {out.reason if out else "move limit"}'
                  f' after {plies} plies ({secs:.0f} s)', flush=True)
            if not won:
                print('   ' + board.replace('\n', '\n   '))
                for line in infos:
                    print('   last Red info:', line)
    for w in args.who:
        print(f'{w}: {wins[w]}/{len(names) * args.repeat} must-win endgames won')


if __name__ == '__main__':
    main()

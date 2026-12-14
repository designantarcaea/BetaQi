"""Test an AL-1S network against A.R.O.N.A. at equal time per move, all games at once
(one process per game). Every finished game is written to eval_log.txt at once,
so a cut-off run still leaves its results.

    py -3.12 al1s_training_gpu\\eval_net.py                       (net_gen_101, EXPERT + MASTER)
    py -3.12 al1s_training_gpu\\eval_net.py --net net_gen_047.npz --levels EXPERT
"""
import argparse, os, random, sys, time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')

import xiangqi as xq
import al1s
import arona

LOG = os.path.join(HERE, 'eval_log.txt')


def log(text):
    line = time.strftime('%H:%M:%S ') + text
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


class Control:
    def __init__(self, level):
        self.level, self.info, self.cancelled = level, '', False


def one_game(task):
    """AL-1S vs A.R.O.N.A. at the given level, both with that level's time per move."""
    net, level, g, max_plies = task
    seconds = arona.LEVELS[level]['time']
    ai = al1s.AL1S(net, time_limit=seconds)
    opponent = arona.Arona()
    ai_side = xq.RED if g % 2 == 0 else xq.BLACK
    game = xq.GameState()
    opening = random.Random(1000 + g // 2)          # same openings as the earlier tests
    for _ in range(2):
        game.make_move(opening.choice(game.legal_moves()))
    while game.outcome() is None and len(game.history) < max_plies:
        player = ai if game.turn == ai_side else opponent
        game.make_move(player.choose_move(game.copy(), Control('EXPERT' if player is ai else level)))
    result = game.outcome()
    points = 0.5 if result is None else float(result.winner == ai_side)
    return level, g, ai_side, points, len(game.history)


def summary(points):
    return (f'{points.count(1.0)} wins, {points.count(0.5)} draws, '
            f'{points.count(0.0)} losses -> {sum(points) / len(points):.0%}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', default='net_gen_101.npz', help='file in this folder, or a path')
    ap.add_argument('--levels', nargs='+', default=['MASTER', 'EXPERT'])
    ap.add_argument('--games', type=int, default=10, help='games per level')
    ap.add_argument('--workers', type=int, default=None, help='default: one per game, at most all CPU threads')
    ap.add_argument('--max-plies', type=int, default=300)
    args = ap.parse_args()
    net = os.path.join(HERE, args.net) if not os.path.isabs(args.net) else args.net
    if not os.path.exists(net):
        sys.exit(f'not found: {net}')
    name = os.path.basename(net)
    tasks = [(net, level, g, args.max_plies) for level in args.levels for g in range(args.games)]
    workers = args.workers or min(len(tasks), os.cpu_count() or 1)
    log(f'start: AL-1S {name} vs A.R.O.N.A. {", ".join(args.levels)}, '
        f'{args.games} games each, {workers} processes')
    start = time.time()
    results = {level: [] for level in args.levels}
    with mp.Pool(workers) as pool:
        for level, g, side, points, plies in pool.imap_unordered(one_game, tasks):
            results[level].append(points)
            log(f'  {level} game {g}: AL-1S as {"red" if side == xq.RED else "black"} -> {points}, '
                f'{plies} plies  ({level} so far: {summary(results[level])})')
    for level in args.levels:
        log(f'AL-1S {name} ({arona.LEVELS[level]["time"]:g} s per move) vs A.R.O.N.A. {level}: '
            f'{summary(results[level])} ({(time.time() - start) / 60:.0f} min)')


if __name__ == '__main__':
    main()

"""Network value (for Red, to move) of each must-win endgame: old vs new network."""
import os, sys
sys.argv += ['--hard']           # import HARD too: endgame_test picks the set from argv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import endgame_test as et        # puts the dev code on sys.path
import xiangqi as xq, arona, al1s

NETS = {'gen 101': os.path.join(et.PROJECT, 'al1s_training_gpu', 'net_gen_101.npz'),
        'gen 124': os.path.join(et.PROJECT, 'al1s_training_gpu', 'net_gen_124.npz')}
nets = {k: al1s.load_network(p) for k, p in NETS.items()}
sys.argv.remove('--hard')
import importlib
easy = importlib.reload(et).POSITIONS
positions = {**easy, **et.HARD}
print(f'{"endgame":32}' + ''.join(f'{k:>10}' for k in NETS))
for name, rows in positions.items():
    game = xq.GameState.from_rows([rows.get(r, et.EMPTY) for r in range(10)])
    b = arona.Board(game)
    moves = b.legal_moves()
    vals = [nets[k].evaluate(b, moves)[1] for k in NETS]
    print(f'{name:32}' + ''.join(f'{v:+10.2f}' for v in vals))

import hashlib,json,sys,ast
from pathlib import Path
import chess
import pyarrow.parquet as pq

def select(root):
    panel=[]
    for tier,n in [('B3',267),('B4',288)]:
        rows=pq.read_table(next(root.glob(f'test_{tier}*.parquet'))).to_pylist()
        assert len(rows)==n
        def key(r):
            return hashlib.sha256(('discovery32-v1:'+r['extra_info']['PuzzleId']).encode()).digest()
        for r in sorted(rows,key=key)[:16]:
            e=r['extra_info']
            moves=e['Moves'].split()[1:]
            assert moves[::2]==ast.literal_eval(r['reward_model']['ground_truth'])
            board=chess.Board(e['FEN'])
            for m in moves: board.push_uci(m)
            panel.append(dict(tier=tier,id=e['PuzzleId'],fen=e['FEN'],line=moves))
    assert len({x['id'] for x in panel})==32
    return panel
if __name__=='__main__':
    print(json.dumps(select(Path(sys.argv[1])),indent=2))

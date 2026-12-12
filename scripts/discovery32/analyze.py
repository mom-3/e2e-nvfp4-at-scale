"""Replay model moves up to first deviation, plus exact-match and paired coverage."""
import collections, gzip, json, sys, math, random, os
from pathlib import Path
import chess, chess.engine

PANEL=json.loads(Path(__file__).with_name('panel.json').read_text())
IDS=[p['id'] for p in PANEL]
ARMS=['sft','lag0','lag64','bf16']
ALL_ARMS=ARMS+['A05','A12']
PAIRS=[('sft','lag0'),('sft','lag64'),('lag0','lag64'),('bf16','lag64'),
       ('sft','A05'),('sft','A12'),('lag0','A05'),('lag64','A12'),('A05','A12')]
def load(root,arm):
    groups={i:[] for i in IDS}
    digests=set()
    for t in (3,4):
        for i in range(8):
            with gzip.open(root/arm/f'B{t}-{i}.json.gz','rt') as f:
                obj=json.load(f)
            assert obj['seed']==202612110+(t-3)*16+i and obj['arm']==arm
            digests.add(obj['sha256'])
            assert len(obj['rows'])==128
            for row in obj['rows']:
                assert row['score'] in (0,1)
                groups[row['id']].append(row)
    assert len(digests)==1
    assert all(sorted(r['draw'] for r in g)==list(range(64)) for g in groups.values())
    return groups,digests.pop()

def pass8(w):
    return 1-math.comb(64-w,8)/math.comb(64,8)

def mismatch(p,own):
    board=chess.Board(p['fen'])
    for i,m in enumerate(p['line']):
        if i%2==0:
            if len(own)<=i//2: return 'short'
            alt=own[i//2]
            if m!=alt:
                if alt not in {x.uci() for x in board.legal_moves}: return 'illegal'
                return (p['id'],i,board.fen(),m,alt)
        board.push_uci(m)
    return 'exact' if len(own)==len(p['line'][::2]) else 'extra'

def alternative_mate(v):
    if not isinstance(v,tuple): return False
    board=chess.Board(v[2])
    board.push_uci(v[4])
    return board.is_checkmate()

def paired(a,b):
    delta=[pass8(y)-pass8(x) for x,y in zip(a,b)]
    rng=random.Random(42)
    samples=sorted(sum(rng.choices(delta[:16],k=16)+rng.choices(delta[16:],k=16))/32 for _ in range(10000))
    return dict(pass8_delta=sum(delta)/32,paired_bootstrap_95=[samples[249],samples[9749]],
                newly_observed=[i for i,x,y in zip(IDS,a,b) if x==0 and y>0],
                no_longer_observed=[i for i,x,y in zip(IDS,a,b) if x>0 and y==0],
                retained=sum(x>0 and y>0 for x,y in zip(a,b)))

def audit(root,arms):
    counts={}; mate_counts={}; seen=collections.defaultdict(collections.Counter)
    summary={}
    for arm in arms:
        groups,digest=load(root,arm)
        hits=[]; plus=[]; original=[]; types=collections.Counter()
        for p in PANEL:
            group=groups[p['id']]
            exact=mates=0
            for r in group:
                assert r['score']==int(r['moves']==p['line'][::2])
                v=mismatch(p,r['own'])
                types[v if isinstance(v,str) else 'legal_alternative']+=1
                if isinstance(v,tuple): seen[v][arm]+=1
                exact+=v=='exact'
                mates+=alternative_mate(v)
            hits.append(exact)
            plus.append(exact+mates)
            original.append(int(sum(x['score'] for x in group)))
        counts[arm]=hits
        mate_counts[arm]=plus
        summary[arm]=dict(model_hash=digest,by_puzzle=dict(zip(IDS,hits)),counts=types,
                          original_scoring=dict(zip(IDS,original)),
                          alternate_mates={pid:y-x for pid,x,y in zip(IDS,hits,plus) if y>x},
                          including_alternate_mates=dict(pass1=sum(plus)/2048,pass8=sum(map(pass8,plus))/32,
                                                         covered=sum(x>0 for x in plus)),
                          pass1=sum(hits)/2048,
                          pass8=sum(map(pass8,hits))/32,pass64=sum(x>0 for x in hits)/32)
    summary['paired']={a+'-to-'+b:paired(counts[a],counts[b]) for a,b in PAIRS
                       if a in arms and b in arms}
    summary['paired_with_mates']={a+'-to-'+b:paired(mate_counts[a],mate_counts[b]) for a,b in PAIRS
                       if a in arms and b in arms}
    (root/'coverage.json').write_text(json.dumps(summary,indent=2))
    return seen

def stockfish(root,seen):
    engine=chess.engine.SimpleEngine.popen_uci(os.environ.get('STOCKFISH','/tmp/pre2post-stockfish/extracted/usr/games/stockfish'))
    engine.configure({'Threads':1,'Hash':32})
    cache=root/'engine.jsonl'
    memo={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            x=json.loads(line);memo[tuple(x['key'])]=x
    def score(fen,move,nodes):
        key=(fen,move,nodes)
        if key not in memo:
            b=chess.Board(fen)
            info=engine.analyse(b,chess.engine.Limit(nodes=nodes),game=object(),
                          root_moves=[b.parse_uci(move)] if move else None)
            s=info['score'].pov(b.turn)
            memo[key]=dict(key=key,cp=s.score(mate_score=100000),mate=s.mate(),
                           pv=[m.uci() for m in info.get('pv',[])[:10]],engine=engine.id['name'])
            with cache.open('a') as f: print(json.dumps(memo[key]),file=f)
        return memo[key]
    result=[]
    try:
        for (pid,ply,fen,ref,move),freq in sorted(seen.items()):
            checks=[]
            for n in [60000,500000]:
                best=score(fen,None,n); gold=score(fen,ref,n); alt=score(fen,move,n)
                ok=(alt['cp']>=max(best['cp'],gold['cp'])-30 and alt['cp']>=100)
                checks.append(dict(nodes=n,best=best['cp'],reference=gold['cp'],alt=alt['cp'],
                                   pv=alt['pv'],passes=ok))
                if not ok: break
            result.append(dict(id=pid,ply=ply,fen=fen,gold=ref,alternative=move,
                               samples=dict(freq),immediate_mate=alternative_mate((pid,ply,fen,ref,move)),checks=checks,candidate=checks[-1]['passes']))
    finally: engine.quit()
    (root/'alternatives.json').write_text(json.dumps(result,indent=2))
    print(len(result),'distinct legal deviations,',sum(x['candidate'] for x in result),'candidate moves')
if __name__=='__main__':
    root=Path(sys.argv[1])
    seen=audit(root,sys.argv[2:] or ARMS)
    stockfish(root,seen)
    from report import report
    report(root)

"""Report sampled coverage, novelty controls and first-deviation evidence."""
import json,sys,collections
from pathlib import Path
from analyze import IDS,ALL_ARMS,load

def report(root):
    data=json.loads((root/'coverage.json').read_text())
    arms=[a for a in ALL_ARMS if a in data]
    out=['# Discovery pilot','',
         'The same 16 B3 and 16 B4 puzzles appear in each arm, with 64 draws each. SFT uses NVFP4. Lag 0 and lag 64 use the clean W4A4 line. The BF16 pilot starts from the clean SFT export and changes both training and evaluation precision. Compare lag 64 versus lag 0 within each W4A4 loss. A05 and A12 use TIS2 at lag 0 and 64 respectively.','',
         'Only model moves count. Pass@8 averages the probability of at least one exact solution in eight draws sampled without replacement from the 64.','',
         '| Arm | Pass@1 | Pass@8 | Puzzles solved at least once | Original scorer hits | Model-only hits |',
         '|---|---:|---:|---:|---:|---:|']
    for a in arms:
        x=data[a]
        out.append(f"| {a} | {x['pass1']:.2%} | {x['pass8']:.2%} | {round(x['pass64']*32)}/32 | {sum(x['original_scoring'].values())} | {sum(x['by_puzzle'].values())} |")
    out.extend(['','## Rules-verified alternative checkmates','',
        'Add a success when the first deviation from the gold line immediately checkmates on the actual board. This conservative correction does not award credit for other engine-preferred moves.',''])
    for a in arms:
        x=data[a]['including_alternate_mates']
        out.append(f"- {a} has {sum(data[a]['alternate_mates'].values())} additional mating draws, corrected Pass@1 {x['pass1']:.2%}, Pass@8 {x['pass8']:.2%}, and {x['covered']}/32 puzzles covered.")
    for x in json.loads((root/'alternatives.json').read_text()):
        if x.get('immediate_mate'):
            out.append(f"- {x['id']} at ply {x['ply']+1} accepts {x['alternative']} as immediate mate instead of {x['gold']}. Observed draws {x['samples']}.")
    out.extend(['','## Matched changes','',
                'Newly observed means absent in the first 64 draws and present in the comparison sample. A missing observation does not establish zero probability. Intervals resample puzzles within tier, conditional on these models and draws.',''])
    for name,p in data['paired'].items():
        lo,hi=p['paired_bootstrap_95']
        out.append(f"- {name} changed Pass@8 by {p['pass8_delta']*100:+.2f} pp (95% interval {100*lo:+.2f} to {100*hi:+.2f}). {p['retained']} retained, {len(p['newly_observed'])} newly observed, {len(p['no_longer_observed'])} no longer observed.")
    out.extend(['','## Sampling variation','',
                'Within each frozen model, compare the first and second 32 draws. Compare that turnover to equal-size cross-model samples.',''])
    sets={}
    panel=json.loads(Path(__file__).with_name('panel.json').read_text())
    for a in arms:
        groups,_=load(root,a)
        sets[a]=[{p['id'] for p in panel if any(r['draw']//32==i and r['own']==p['line'][::2] for r in groups[p['id']])} for i in [0,1]]
        x,y=sets[a]
        out.append(f'- {a} had {len(y-x)} puzzles unique to the second half and {len(x-y)} unique to the first half.')
    for a in arms[1:]:
        vals=[len(y-x) for x in sets['sft'] for y in sets[a]]
        out.append(f'- {a} versus SFT had {min(vals)} to {max(vals)} newly observed puzzles across equal half-sample comparisons.')
    alt=json.loads((root/'alternatives.json').read_text())
    candidates=[x for x in alt if x['candidate']]
    out.extend(['','## Alternative moves','',
        f'Stockfish 14.1 evaluated {len(alt)} distinct legal first deviations. {len(candidates)} met the screening threshold at both node budgets. The engine searches the opponent response from the changed board. Its continuation is not a model-generated solution. No credit is awarded for unseen continuations.',''])
    for x in candidates:
        out.append(f"- {x['id']} ply {x['ply']+1}, {x['alternative']} instead of {x['gold']}. Draw counts {dict(x['samples'])}. Engine line {' '.join(x['checks'][-1]['pv'])}.")
    out.extend(['','## Exact hits per puzzle','','| Puzzle | '+' | '.join(arms)+' |','|---|'+'---:|'*len(arms)])
    for i in IDS:out.append('| '+i+' | '+' | '.join(str(data[a]['by_puzzle'][i]) for a in arms)+' |')
    (root/'REPORT.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':report(Path(sys.argv[1]))

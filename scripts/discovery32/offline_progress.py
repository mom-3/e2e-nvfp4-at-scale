"""Stream completed samples to the CPU verifier without using another GPU."""
from analyze import *
import subprocess, time
root=Path.home()/'discovery32'
out='gs://memorylayers/neon-chess-h100-50m/20261211/discovery32-v1'
cmd=['/snap/bin/gcloud','--account=tpu-runner@memory-layers.iam.gserviceaccount.com','--project=memorylayers','storage']
byid={p['id']:p for p in PANEL}
while True:
    files=subprocess.check_output(cmd+['ls',out+'/**'],text=True).splitlines()
    remaining=[x for x in files if x.endswith('.json.gz')]
    if len(remaining)==64: break
    changed=False
    for a in ARMS:
        local=root/'preview'/a
        local.mkdir(exist_ok=True, parents=True)
        new=[x for x in remaining if x.startswith(out+'/'+a+'/') and not (local/Path(x).name).exists()]
        if new:
            subprocess.run(cmd+['cp',*new,str(local)+'/'],check=True)
            changed=True
    if changed:
        seen=collections.defaultdict(collections.Counter)
        for path in (root/'preview').glob('*/*.json.gz'):
            block=json.load(gzip.open(path))
            assert len(block['rows'])==128 and block['arm']==path.parent.name
            for row in block['rows']:
                p=byid[row['id']]
                assert len(row['tokens'])==len(row['mask'])
                assert int(row['moves']==p['line'][::2])==row['score']
                v=mismatch(p,row['own'])
                if isinstance(v,tuple): seen[v][block['arm']]+=1
        stockfish(root/'preview',seen)
        complete=[a for a in ARMS if len(list((root/'preview'/a).glob('*.json.gz')))==16]
        if complete:
            audit(root/'preview',complete)
            from report import report
            report(root/'preview')
    time.sleep(60 if len(remaining)<48 else 240)

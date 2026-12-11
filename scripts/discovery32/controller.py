import subprocess as sp, json, time, pathlib, tempfile, fcntl, os
P=pathlib.Path
os.chdir(P(__file__).resolve().parent)
work=P.home()/'discovery32'
work.mkdir(exist_ok=True)
name='chess-discovery32-v1'
out='gs://memorylayers/neon-chess-h100-50m/20261211/discovery32-v1'
bf='gs://memorylayers/neon-chess-h100-50m/20261210/pilot-50m-clean/_spot_resume/pilot50m-bf16-lag0.tar'
arms=['sft','lag0','lag64','bf16']
def gc(*args,check=True):
    r=sp.run(['/snap/bin/gcloud','--quiet','--account=tpu-runner@memory-layers.iam.gserviceaccount.com','--project=memorylayers',*args],capture_output=True,text=True,timeout=200)
    if check and r.returncode: raise RuntimeError(r.stderr[-500:])
    return r
def fleet():
    rows=json.loads(gc('compute','instances','list','--filter=name='+name,'--format=json(id,name,zone,status,labels)').stdout)
    if rows:
        assert len(rows)==1 and rows[0]['name']==name and rows[0]['labels']['experiment']==name
        return rows[0]
def release(vm):
    live=fleet()
    if live and live['id']==vm['id']:
        gc('compute','instances','delete',name,'--zone='+live['zone'].split('/')[-1])
        print('released',vm['id'])
def create(todo):
    file=work/'launch.sh'
    file.write_text(P('worker.sh').read_text().replace('ARMS_TO_RUN',' '.join(todo)))
    for zone in ['us-central1-a','us-central1-c','us-central1-b']:
        r=gc('compute','instances','create',name,'--zone='+zone,'--machine-type=a2-highgpu-1g',
             '--accelerator=type=nvidia-tesla-a100,count=1','--provisioning-model=SPOT',
             '--instance-termination-action=DELETE','--maintenance-policy=TERMINATE','--no-address',
             '--scopes=https://www.googleapis.com/auth/devstorage.read_write','--boot-disk-size=100GB',
             '--image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580','--image-project=deeplearning-platform-release',
             '--labels=experiment='+name,'--metadata-from-file=startup-script='+str(file),
             '--max-run-duration=3h',check=False)
        if not r.returncode:
            print('created',zone,todo)
            return
        print(r.stderr[-400:])
        if fleet(): return
    time.sleep(60)
def loop():
    failures=0
    while True:
        try:
            vm=fleet()
            files=set(gc('storage','ls',out+'/**').stdout.splitlines())
            todo=[a for a in arms if not all(f'{out}/{a}/B{t}-{i}.json.gz' in files for t in (3,4) for i in range(8))]
            print(time.strftime('%FT%TZ',time.gmtime()),vm and vm['status'],len([x for x in files if x.endswith('.json.gz')]),todo)
            if vm:
                exits=[x for x in files if x.startswith(out+'/'+vm['id']+'.exit-')]
                if exits or vm['status']=='TERMINATED' or not todo:
                    release(vm)
                    if exits and not exits[0].endswith('-0'):
                        print('worker failed',exits)
                        failures+=1
                        if failures>=2: return
            elif not todo:
                break
            else:
                if 'bf16' in todo and gc('storage','objects','describe',bf,'--format=value(custom_fields.step)').stdout.strip()!='600':
                    todo.remove('bf16')
                if todo: create(todo)
                else: time.sleep(90)
        except (RuntimeError,sp.TimeoutExpired) as e: print(e)
        time.sleep(25)
    for a in arms:
        (work/a).mkdir(exist_ok=True)
        gc('storage','cp',out+'/'+a+'/*.json.gz',str(work/a)+'/')
    sp.run(['/tmp/m1m2-50m-audit/venv/bin/python','analyze.py',str(work)],check=True)
if __name__=='__main__':
    lock=(work/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    loop()

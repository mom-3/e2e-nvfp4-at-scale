"""One pass over a frozen panel. Use with pilot archive 8ce53df."""
import sys, gzip, json, hashlib, subprocess
from pathlib import Path
from itertools import groupby
import torch
import pyarrow.parquet as pq
from omegaconf import OmegaConf, open_dict
from transformers import AutoModelForCausalLM
from scripts.chess_grpo.eval_full_benchmark import (BenchmarkPolicy, load_reward_manager,
    hf_tokenizer, assert_rotary_config, prepare_training_model, create_rl_dataset, collate_fn, DataProto)
from verl.reward_function_multiturn import _extract_all_my_moves, lan_to_uci

def moves(text,fen):
    out=[]
    for m in _extract_all_my_moves(text):
        try: out.append(lan_to_uci(m,'white' if fen.split()[1]=='w' else 'black') if m else '')
        except ValueError: out.append(m)
    return out

@torch.no_grad()
def run(arm,out):
    config=OmegaConf.load('run/config.yaml')
    OmegaConf.resolve(config)
    actor=config.actor_rollout_ref
    prec='bf16' if arm=='bf16' else 'nvfp4'
    lag=64 if arm in ('lag64','A12') else 0
    assert actor.model.forward_precision==actor.rollout.forward_precision==prec
    assert actor.rollout.policy_lag==lag and actor.rollout.response_length==1024
    actor.model.path=str(Path('model/final').resolve())
    tokenizer=hf_tokenizer(actor.model.path,trust_remote_code=True)
    model=AutoModelForCausalLM.from_pretrained(actor.model.path,torch_dtype=torch.float32,attn_implementation='sdpa')
    assert_rotary_config(model,1000000)
    weights=Path('model/final/model.safetensors')
    if arm!='sft':
        weights=Path('global_step_600/actor/learner.pt')
        state=torch.load(weights,map_location='cpu',weights_only=True,mmap=True)
        assert (state['version'],state['lag'],state['precision'],state.get('rollout_precision',prec))==(600,lag,prec,prec)
        model.load_state_dict(state['model'])
        del state
    digest=hashlib.file_digest(weights.open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else subprocess.check_output(['sha256sum',str(weights)]).decode().split()[0]
    prepare_training_model(model,prec,'adamw',backward_mode='bf16')
    model.to('cuda').eval()
    actor.rollout.calculate_log_probs=False
    actor.rollout.seed=42
    policy=BenchmarkPolicy(actor,tokenizer,model)
    config.custom_reward_function.path=str(Path('repo/rl/verl/reward_function_multiturn.py').resolve())
    reward=load_reward_manager(config,tokenizer,num_examine=0,**config.reward_model.get('reward_kwargs',{}))
    with open_dict(config.data):
        config.data.pop('benchmark_exclude_files',None)
        config.data.filter_overlong_prompts=False
        config.data.truncation='error'
        config.data.max_prompt_length=1024
    panel=json.loads(Path('panel.json').read_text())
    for tier,offset in [('B3',0),('B4',16)]:
        group=panel[offset:offset+16]
        src=next(Path('data/benchmark').glob('test_'+tier+'*.parquet'))
        table=pq.read_table(src)
        ids=[x['PuzzleId'] for x in table.column('extra_info').to_pylist()]
        path=Path(tier+'.parquet').resolve()
        pq.write_table(table.take([ids.index(x['id']) for x in group]),path)
        dataset=create_rl_dataset(str(path),config.data,tokenizer,None)
        assert len(dataset)==16
        for block in range(8):
            name=f'{tier}-{block}.json.gz'
            if Path('skip').exists() and name in Path('skip').read_text().split(): continue
            seed=202612110+offset+block
            policy.rollout.generator.manual_seed(seed)
            batch=collate_fn([dataset[i] for i in range(16)])
            data=DataProto.from_single_dict(batch).repeat(repeat_times=8,interleave=True)
            keys=[k for k in ('raw_prompt_ids','env_replies') if k in data.non_tensor_batch]
            prompts=data.pop(batch_keys=['input_ids','attention_mask','position_ids'],non_tensor_batch_keys=keys)
            prompts.meta_info.update(validate=True,do_sample=True)
            data=data.union(policy.generate(prompts))
            data.meta_info['validate']=True
            scores=reward(data,return_dict=True)['reward_tensor'].sum(-1).cpu().tolist()
            b=data.batch
            lens=b['attention_mask'][:,b['prompts'].shape[1]:].sum(-1).cpu().tolist()
            rows=[]
            for i,(tokens,mask,n) in enumerate(zip(b['responses'].cpu().tolist(),b['policy_mask'].cpu().tolist(),lens)):
                item=group[i//8]
                assert data.non_tensor_batch['extra_info'][i]['PuzzleId']==item['id']
                tokens=tokens[:n]
                text=tokenizer.decode(tokens,skip_special_tokens=True)
                parts=[tokenizer.decode([t for t,m in g],skip_special_tokens=True) for flag,g in groupby(zip(tokens,mask),key=lambda x:x[1]) if flag]
                own=[m for part in parts for m in moves(part,item['fen'])]
                rows.append(dict(id=item['id'],draw=8*block+i%8,score=scores[i],own=own,
                                 moves=moves(text,item['fen']),text=text,tokens=tokens,mask=mask[:n]))
            assert len(rows)==128
            with gzip.open(name,'wt') as f:
                json.dump(dict(arm=arm,sha256=digest,seed=seed,rows=rows),f)
            subprocess.run(['gcloud','storage','cp',name,out+'/'+name],check=True)
            print('UPLOADED',arm,name,sum(scores),flush=True)
if __name__=='__main__':
    run(*sys.argv[1:])

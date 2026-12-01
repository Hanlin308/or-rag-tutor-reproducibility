"""Replay the frozen single-seed protocol into a new file, never overwrite archives."""
from pathlib import Path
import argparse,json,sys,time,os
p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0,help='Smoke-test request limit; 0 runs the full protocol');args=p.parse_args()
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'app'))
os.environ.setdefault('OR_EMBEDDING_DIR',str(r/'models/e5'))
from local_index import LocalIndex
from rag_pipeline import EvidenceEngine
from engine import Engine,Question
protocol=json.loads((r/'evidence/evaluation_protocol.json').read_text(encoding='utf8'))
engine=EvidenceEngine(LocalIndex(r/'runtime/replay_index'));baseline=Engine(engine.index)
folder=r/'runtime';folder.mkdir(exist_ok=True);destination=folder/('replay_'+time.strftime('%Y%m%d_%H%M%S')+'.jsonl');count=0
with destination.open('x',encoding='utf8') as stream:
    for budget in protocol['budgets']:
        engine.generation_budget=budget;engine.seed=11
        for i,item in enumerate(protocol['items']):
            conditions=['direct','rag_only','full'];conditions=conditions[i%3:]+conditions[:i%3]
            for condition in conditions:
                start=time.perf_counter();row={'id':item['id'],'condition':condition,'budget':budget,'seed':11,'temperature':0,'question':item['question'],'smoke_test':bool(args.limit)}
                try:
                    if condition=='full' and item['type']=='numeric':
                        result=engine.answer(Question(question=item['question']));row.update(answer=result['answer'],producer=result['producer'],cards=[c['id'] for c in result['citations']],finish_reason='not_generated')
                    else:
                        chosen=baseline.retrieve(item['question']) if condition=='rag_only' else (engine.retrieve_trace(item['question'])[0] if condition=='full' else [])
                        prompt=item['question']+('\n课程资料：\n'+engine.context_text(chosen) if chosen else '')
                        row.update(answer=engine.generate(protocol['system_prompt'],prompt),producer='llm',cards=[c['id'] for c in chosen],**engine.last_generation)
                    row['ok']=True
                except Exception as error:row.update(ok=False,error=type(error).__name__+': '+str(error))
                row['seconds']=round(time.perf_counter()-start,3);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();count+=1
                print(item['id'],condition,budget,row['ok'],flush=True)
                if args.limit and count>=args.limit:print(destination);sys.exit(0 if row['ok'] else 1)
print(destination)

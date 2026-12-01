from pathlib import Path
import sys,json,time,hashlib
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'app'))
from engine import Engine
from rag_pipeline import EvidenceEngine
from local_index import LocalIndex
e=EvidenceEngine(LocalIndex(r/'runtime/source_correction'));baseline=Engine(e.index);e.seed=11
p=json.loads((r/'evidence/evaluation_protocol.json').read_text(encoding='utf8'))
original=json.loads((r/'evidence/final_evaluation.json').read_text(encoding='utf8'))
affected=[x for x in original if x['condition']!='direct' and 'lp-unbounded' in x.get('cards',[])]
assert len(affected)==8
backup=r/'evidence/final_evaluation_before_source_correction.json'
if not backup.exists():backup.write_text(json.dumps(original,ensure_ascii=False,indent=2),encoding='utf8')
rows=[]
for old in affected:
    e.generation_budget=old['budget'];start=time.perf_counter()
    cards=baseline.retrieve(old['question']) if old['condition']=='rag_only' else e.retrieve_trace(old['question'])[0]
    row={'id':old['id'],'question':old['question'],'condition':old['condition'],'budget':old['budget'],'seed':11,'correction':'lp-unbounded source changed from unsupported MIT association to project course note; every context containing that card re-evaluated','knowledge_sha256':hashlib.sha256((r/'app/knowledge.py').read_bytes()).hexdigest()}
    try:
        answer=e.generate(p['system_prompt'],old['question']+'\n课程资料：\n'+e.context_text(cards))
        row.update(answer=answer,producer='llm',cards=[c['id'] for c in cards],ok=True,**e.last_generation)
    except Exception as exc:row.update(ok=False,error=type(exc).__name__+': '+str(exc))
    row['seconds']=round(time.perf_counter()-start,3);rows.append(row)
    print(row['id'],row['condition'],row['budget'],row['ok'],flush=True)
    (r/'evidence/source_attribution_replays.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
assert len(rows)==8 and all(x['ok'] for x in rows)

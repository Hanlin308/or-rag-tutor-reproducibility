"""Re-evaluate every full configuration after the documented retrieval repair.
Direct and legacy-RAG outputs remain unchanged. No cherry-picked replacements.
"""
from pathlib import Path
import sys,json,time,hashlib
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'app'))
from rag_pipeline import EvidenceEngine
from local_index import LocalIndex
from engine import Question
p=json.loads((r/'evidence/evaluation_protocol.json').read_text(encoding='utf8'))
e=EvidenceEngine(LocalIndex(r/'runtime/final_evaluation'));e.seed=11
source_hash=hashlib.sha256((r/'app/rag_pipeline.py').read_bytes()).hexdigest()
log=r/'evidence/final_full_responses.jsonl'
done=set()
if log.exists():
    for line in log.read_text(encoding='utf8').splitlines():
        x=json.loads(line);done.add((x['id'],x['budget']))
for budget in p['budgets']:
    e.generation_budget=budget
    for item in p['items']:
        if (item['id'],budget) in done:continue
        start=time.perf_counter();row={'id':item['id'],'question':item['question'],'condition':'full','budget':budget,'seed':11,'retrieval_version':'revised','source_sha256':source_hash}
        try:
            if item['type']=='numeric':
                response=e.answer(Question(question=item['question']))
                row.update(answer=response['answer'],producer=response['producer'],finish_reason='not_generated',cards=[c['id'] for c in response['citations']],retrieval_trace=response['retrieval_trace'])
            else:
                cards,trace=e.retrieve_trace(item['question'])
                prompt=item['question']+ ('\n课程资料：\n'+e.context_text(cards) if cards else '')
                answer=e.generate(p['system_prompt'],prompt)
                row.update(answer=answer,producer='llm',cards=[c['id'] for c in cards],retrieval_trace=trace,**e.last_generation)
            row['ok']=True
        except Exception as exc:row.update(ok=False,error=type(exc).__name__+': '+str(exc))
        row['seconds']=round(time.perf_counter()-start,3)
        with log.open('a',encoding='utf8') as out:out.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(row['id'],budget,row['ok'],flush=True)
(r/'evidence/final_full_finished.json').write_text(json.dumps({'rows':80,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'source_sha256':source_hash}),encoding='utf8')

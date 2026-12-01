from pathlib import Path
import json,sys,time,hashlib
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'app'))
from engine import CARDS,Engine
from rag_pipeline import EvidenceEngine
from local_index import LocalIndex
e=EvidenceEngine(LocalIndex(r/'runtime/ablation'));old=Engine(e.index)
protocol=json.loads((r/'evidence/evaluation_protocol.json').read_text(encoding='utf8'))
rows=[]
for item in protocol['items']:
    if item['type']!='concept':continue
    expected='net-mcmf' if item['id']=='K23' else item['relevant_card']
    row={'id':item['id'],'question':item['question'],'target':expected,'annotation':'Author-specified target card, not independent relevance rating. K23 identifier corrected from nonexistent net-mincost to net-mcmf.','legacy':[c['id'] for c in old.retrieve(item['question'])]}
    for strategy in ['base','expanded_no_mmr','no_expansion_mmr','expanded_mmr']:
        cards,trace=e.retrieve_trace(item['question'],strategy=strategy)
        row[strategy]={'ids':[c['id'] for c in cards],'trace':trace}
    rows.append(row)
(r/'evidence/retrieval_ablation.json').write_text(json.dumps({'frozen_app_sha256':hashlib.sha256((r/'app/rag_pipeline.py').read_bytes()).hexdigest(),'rows':rows},ensure_ascii=False,indent=2),encoding='utf8')
for method in ['legacy','base','expanded_no_mmr','no_expansion_mmr','expanded_mmr']:
    ranks=[row[method] if method=='legacy' else row[method]['ids'] for row in rows]
    print(method,'target@1',sum(ids[:1]==[row['target']] for ids,row in zip(ranks,rows)),'target@3',sum(row['target'] in ids[:3] for ids,row in zip(ranks,rows)),flush=True)

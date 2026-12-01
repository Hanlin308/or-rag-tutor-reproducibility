"""Independent arithmetic oracles and HTTP contracts, without LLM scoring."""
from pathlib import Path
import sys,json,itertools,time
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from calculations import _queue_solve,diagnose_queue,_lp_solve,calculate,make_variant
from diagnosis import diagnose,Diagnosis
from pydantic import TypeAdapter
from engine import Question,CARDS
from local_index import LocalIndex
from rag_pipeline import EvidenceEngine

ROOT=Path(__file__).resolve().parents[1];results=[]
def check(name,predicate):
    assert predicate,name
    results.append({'name':name,'passed':True})

for unit,scale in [('秒',1),('分钟',60),('小时',3600),('天',86400)]:
    prior=f'M/M/1，λ=3人/{unit}，μ=5人/{unit}，求纯排队等待时间Wq'
    check('metric_'+unit,diagnose_queue(prior,f'我算得3/10 {unit}').get('correct') is True)
    check('seconds_'+unit,diagnose_queue(prior,f'我算得{Fraction(3,10)*scale} 秒').get('correct') is True)
    check('wrong_'+unit,diagnose_queue(prior,f'我算得1/2 {unit}').get('correct') is False)
check('missing_model',_queue_solve('λ=3人/小时，μ=5人/小时')['status']=='clarify')
check('non_mm1',_queue_solve('M/M/2 λ=3人/小时，μ=5人/小时')['status']=='clarify')
check('unstable',_queue_solve('M/M/1 λ=6人/小时，μ=6人/小时')['status']=='boundary')
check('mixed_units',_queue_solve('M/M/1 λ=3人/分钟，μ=5人/小时')['status']=='clarify')
check('zero_denominator',diagnose_queue('M/M/1 λ=3人/小时，μ=5人/小时','我算得1/0小时')['status']=='clarify')
check('queue_time_synonym',diagnose_queue('M/M/1 λ=3人/分钟，μ=5人/分钟，求平均排队时间','答案是18秒').get('correct') is True)
check('missing_answer_unit',diagnose_queue('M/M/1 λ=3人/分钟，μ=5人/分钟，求Wq','我算得0.3')['status']=='clarify')
check('explicit_rounding',diagnose_queue('M/M/1 λ=2人/小时，μ=5人/小时，求W','我算得约0.33小时').get('correct') is True)
check('utilization_percent',diagnose_queue('M/M/1 λ=3人/小时，μ=5人/小时，求利用率','我的答案是60%').get('correct') is True)
check('unsupported_count_target',diagnose_queue('M/M/1 λ=3人/小时，μ=5人/小时，求平均系统人数','我的答案是1.5人')['status']=='clarify')
for p,q in [(1,1),(4,1),(1,3),(-1,-2),(2,5)]:
    query=f'最大化 {p}x{q:+}y，约束 x+y≤3、x≤2、y≤2，x,y≥0，求最优解'
    solved=_lp_solve(query)
    # Independent brute-force half-unit grid contains every integer optimum
    # for this fixed integral polygon, rather than copying vertex enumeration.
    brute=max(p*x/2+q*y/2 for x in range(5) for y in range(5) if x+y<=6)
    check(f'lp_objective_{p}_{q}',solved['status']=='ok' and float(solved['optimum'])==brute)
adapter=TypeAdapter(Diagnosis)
payloads=[({'task':'dp','capacity':5,'items':[{'weight':2,'value':3},{'weight':3,'value':5}]},'max_value',8),
({'task':'network','nodes':3,'source':0,'target':2,'edges':[{'start':0,'end':1,'weight':2},{'start':1,'end':2,'weight':3},{'start':0,'end':2,'weight':9}]},'distance',5),
({'task':'nlp','a':2,'b':-8,'c':3},'minimum','-5'),
({'task':'inventory','demand':1000,'order_cost':20,'holding_cost':1},'economic_order_quantity',200)]
for payload,key,expected in payloads:
    answer=diagnose(adapter.validate_python(payload))
    check('structured_'+payload['task'],answer['result'][key]==expected)
engine=EvidenceEngine(LocalIndex(ROOT/'runtime/test'))
for query,expected in [('何谓LP','lp-model'),('影子价是啥意思','lp-simplex'),('最短路线算法的复杂度','net-complexity')]:
    cards,trace=engine.retrieve_trace(query)
    check('retrieval_'+expected,any(c['id']==expected for c in cards))
cards,trace=engine.retrieve_trace('明天天气怎样')
check('out_of_domain_gate',not cards)
hint=engine.answer(Question(question='线性规划是什么',mode='hint'))
check('hint_mode',hint['producer']=='course_scaffold' and hint['status']=='hint')
variant=engine.answer(Question(question='再来一道类似的题'),prior_cards=['queue-time'])
check('variant_route',variant['producer']=='deterministic_variant' and 'M/M/1' in variant['exercise'])
from fastapi.testclient import TestClient
from server import create_app
with TestClient(create_app()) as client:
    check('health_http',client.get('/ready').status_code==200)
    check('empty_input_http',client.post('/api/rag',json={'question':''}).status_code==422)
    check('structured_http',client.post('/api/diagnose',json=payloads[0][0]).json()['result']['max_value']==8)
    data=client.post('/api/rag',json={'question':'答案是18秒','session_id':'empty-history'}).json()
    check('missing_original_http',data['producer']=='missing_original_task')
    data=client.post('/api/rag',json={'question':'线性规划是什么','mode':'hint','session_id':'empty-history'})
    check('empty_history_next_http',data.status_code==200 and data.json()['status']=='hint')
    data=client.post('/api/rag',json={'question':'M/M/1，λ=3人/分钟，μ=5人/分钟，求Wq','session_id':'regression'}).json()
    check('numeric_http',data['producer']=='deterministic_solver' and '3/10' in data['answer'])
    data=client.post('/api/rag',json={'question':'我算得18秒','session_id':'regression'}).json()
    check('followup_http',data['diagnosis']['correct'] is True)
    for phrase in ['答案是18秒','我填的是18秒','得到的是18秒']:
        data=client.post('/api/rag',json={'question':phrase,'session_id':'regression'}).json()
        check('answer_cue_'+phrase,data['producer']=='deterministic_diagnosis' and data['diagnosis']['correct'] is True)
(ROOT/'evidence/system_tests.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'passed':len(results),'failed':0},ensure_ascii=False))

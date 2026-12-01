from pathlib import Path
import sys,time,json,random,hashlib
r=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(r/'app'))
from local_index import LocalIndex
from rag_pipeline import EvidenceEngine
from engine import Engine,Question,CARDS
from calculations import diagnose_queue
concepts=[('线性规划是什么','lp-model'),('何谓LP','lp-model'),('请讲讲线性模型的变量','lp-model'),('约束条件意味着什么','lp-model'),('可行解和最优解有啥区别','lp-feasible'),('满足约束就是最优吗','lp-feasible'),('不可行与无界是否相同','lp-unbounded'),('影子价是啥意思','lp-simplex'),('解释弱对偶','lp-dual'),('强对偶有什么条件','lp-dual'),('整数变量和连续变量有什么区别','ip-domain'),('零一变量的用途','ip-binary'),('凸二次函数怎么找最小值','nlp-quadratic'),('如何理解KKT条件','nlp-kkt'),('梯度是什么意思','nlp-gradient'),('动态规划的状态是什么','dp-state'),('背包为何倒序更新容量','dp-bag'),('资源分配的阶段是什么','dp-resource'),('最短路如何求解','net-short'),('Dijkstra为何不接受负边','net-short'),('最短路线算法的复杂度','net-complexity'),('最大流是什么','net-flow'),('最小费用最大流是什么','net-mincost'),('最小生成树是什么','net-mst'),('等待时间和系统时间区别','queue-time'),('m/m/1的稳定条件','queue-stability'),('Little定律是什么','queue-little'),('什么是多服务台排队','queue-mmc'),('经济订货批量是什么','inv-eoq'),('何时重新订货','inv-rop'),('安全库存的作用','inv-safety'),('库存位置是什么意思','inv-rop')]
items=[{'id':f'K{i+1:02}','question':q,'relevant_card':k,'type':'concept'} for i,(q,k) in enumerate(concepts)]
for i,(a,b,u) in enumerate([(3,5,'分钟'),(3,5,'小时'),(5,8,'小时'),(4,9,'分钟'),(2,7,'秒'),(6,6,'小时'),(7,6,'小时'),(1,4,'天')]):
 items.append({'id':f'N{i+1:02}','question':f'M/M/1到达率{a}人/{u}，服务率{b}人/{u}，求平均排队等待时间Wq','type':'numeric','arrival':a,'service':b,'unit':u})
protocol={'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'items':items,'budgets':[600,1200],'seeds':[11,22,33], 'conditions':['direct','rag_only','full'],'temperature':0,'design':'Same generator and prompt; retrieved context and deterministic route differ. Cases are authored technical examples, not independent learner data. No human scores.','system_prompt':'你是运筹学助教。直接回答问题，说明模型条件和单位；资料不足时明确说明，不要虚构出处。'}
protocol['seeds']=[11]
protocol['amendment']='One deterministic seed, two matched token budgets. Temperature-zero seeds are not independent replicates. Amendment made during collection; all prior rows retained and reused, not selected by outcome.'
original=r/'evidence/evaluation_protocol.json'
if original.exists() and not (r/'evidence/evaluation_protocol_original.json').exists():
 (r/'evidence/evaluation_protocol_original.json').write_bytes(original.read_bytes())
original.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf8')
engine=EvidenceEngine(LocalIndex(r/'runtime/evaluation'));baseline=Engine(engine.index)
retrieval=[]
for item in items:
 cards,trace=engine.retrieve_trace(item['question']);old=baseline.retrieve(item['question'])
 retrieval.append({'id':item['id'],'expected':item.get('relevant_card'),'baseline':[c['id'] for c in old],'enhanced':[c['id'] for c in cards],'trace':trace})
(r/'evidence/retrieval_evaluation.json').write_text(json.dumps(retrieval,ensure_ascii=False,indent=2),encoding='utf8')
# Focused regressions use independently computed rational reference answers.
regressions=[]
from fractions import Fraction
for a in range(1,6):
 for delta in [1,2,4]:
  b=a+delta
  for unit in ['分钟','小时']:
   for metric in ['w','wq']:
    expected=Fraction(1,delta) if metric=='w' else Fraction(a,b*delta)
    ask='平均逗留时间W' if metric=='w' else '纯排队等待时间Wq'
    prior=f'M/M/1到达率{a}人/{unit}，服务率{b}人/{unit}，求{ask}'
    text=f'我算得{expected} {unit}';result=diagnose_queue(prior,text)
    regressions.append({'prior':prior,'answer':text,'expected':str(expected),'result':result,'passed':result.get('correct') is True})
(r/'evidence/queue_regressions.json').write_text(json.dumps(regressions,ensure_ascii=False,indent=2),encoding='utf8')
assert all(x['passed'] for x in regressions),'Queue regression failed'
log=r/'evidence/generation_evaluation.jsonl'
completed=set()
if log.exists():
 for line in log.read_text(encoding='utf8').splitlines():
  row=json.loads(line);completed.add((row['id'],row['budget'],row['seed'],row['condition']))
for budget in protocol['budgets']:
 engine.generation_budget=budget
 for seed in protocol['seeds']:
  engine.seed=seed
  for i,item in enumerate(items):
   order=protocol['conditions'][i%3:]+protocol['conditions'][:i%3]
   cards=baseline.retrieve(item['question'])
   for condition in order:
    if (item['id'],budget,seed,condition) in completed:continue
    start=time.perf_counter();row={'id':item['id'],'question':item['question'],'condition':condition,'budget':budget,'seed':seed}
    try:
     if condition=='full' and item['type']=='numeric':
      response=engine.answer(Question(question=item['question']));row.update(answer=response['answer'],producer=response['producer'],finish_reason='not_generated',cards=[c['id'] for c in response['citations']])
     else:
      chosen=cards if condition=='rag_only' else (engine.retrieve_trace(item['question'])[0] if condition=='full' else [])
      prompt=item['question']+ ('\n课程资料：\n'+engine.context_text(chosen) if chosen else '')
      answer=engine.generate(protocol['system_prompt'],prompt)
      row.update(answer=answer,producer='llm',cards=[c['id'] for c in chosen],**engine.last_generation)
     row['ok']=True
    except Exception as e:row.update(ok=False,error=type(e).__name__+':'+str(e))
    row['seconds']=round(time.perf_counter()-start,3)
    with log.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(item['id'],condition,budget,seed,row['ok'],row['seconds'],flush=True)
(r/'evidence/evaluation_finished.json').write_text(json.dumps({'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'rows':sum(1 for _ in log.open(encoding='utf8'))}),encoding='utf8')

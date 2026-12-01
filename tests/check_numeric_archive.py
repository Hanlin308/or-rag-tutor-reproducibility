from pathlib import Path
from fractions import Fraction
import json,re
r=Path(__file__).resolve().parents[1]
items={x['id']:x for x in json.loads((r/'evidence/evaluation_protocol.json').read_text(encoding='utf8'))['items']}
rows=[x for x in json.loads((r/'evidence/final_evaluation.json').read_text(encoding='utf8')) if x['condition']=='full' and x['id'].startswith('N')]
results=[]
for row in rows:
    item=items[row['id']];a,mu=item['arrival'],item['service'];answer=row['answer']
    if a>=mu:
        expected='no steady state';observed='no steady state' if '不存在稳态' in answer else 'unmatched';passed=observed==expected
    else:
        expected=Fraction(a,mu*(mu-a))
        match=re.search(r'Wq=W−1/μ=([0-9]+(?:/[0-9]+)?)\s*(秒|分钟|小时|天)',answer)
        observed=Fraction(match[1]) if match else None
        passed=observed==expected and match[2]==item['unit']
    results.append({'id':row['id'],'budget':row['budget'],'expected':str(expected),'observed':str(observed),'passed':passed,'scope':'Deterministic output contract only; no semantic grading of generated responses.'})
assert len(results)==16 and all(x['passed'] for x in results)
(r/'evidence/numeric_archive_verification.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
print('16/16 archived deterministic outputs agree with independent rational references or instability boundaries.')

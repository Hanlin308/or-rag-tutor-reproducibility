"""Parse bounded course problems and compute answers without generated numbers."""
import re
from fractions import Fraction
from itertools import combinations
from math import sqrt

from pydantic import TypeAdapter
from diagnosis import Diagnosis, diagnose

NUM = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
SEP = r"\s*(?:为|是|等于|[=:：])?\s*"
RATE_UNIT = r"(?:(?:人|件|个|单)?\s*[/／每]\s*(小时|分钟|秒|天))?"
ADAPTER = TypeAdapter(Diagnosis)

HINTS = {
    "lp-model": "先画出可行域（各约束与非负条件），找出顶点，再把顶点代入目标函数比较大小。",
    "lp-feasible": "把候选解逐一代入每条约束和非负条件；全部满足才算可行，且可行不等于最优。",
    "ip-domain": "先去掉整数限制求连续松弛解，再检查取整后是否仍满足约束。",
    "nlp-quadratic": "令导数 2ax+b=0 求驻点，并确认 a>0 才适用凸二次最小值公式。",
    "dp-bag": "按容量从大到小递推，每件物品每轮只考虑一次，避免重复选用。",
    "net-short": "先确认所有边权非负；出现负边时 Dijkstra 不适用，应改用 Bellman–Ford。",
    "queue-time": "先确认 λ 与 μ 用同一时间单位并满足 λ<μ（稳态），再算 W=1/(μ−λ)；纯排队等待 Wq=W−1/μ。",
    "queue-stability": "先比较 λ 和 μ（换算成同一时间单位）：λ≥μ 时不存在稳态，不能套稳态公式。",
    "queue-little": "先统一统计边界与时间单位，再用 L=λW；只统计排队时用 Lq=λWq。",
    "inv-eoq": "确认 D 与 H 时间口径一致，再用 Q*=√(2DS/H)。",
    "inv-rop": "先算提前期需求=日需求×提前期天数，再说明是否有安全库存。",
}


def value(question, aliases):
    matches = re.findall(rf"(?:{aliases}){SEP}({NUM})(?![\d.])", question)
    return Fraction(matches[0]) if len(matches) == 1 else None


def status(answer, status="verified"):
    return {"status":status,"answer":answer}


def _queue_solve(question):
    if not re.search(r'm/m/1|M/M/1',question):
        return {'status':'clarify','error':'仅给到达率和服务率不能确定排队模型。请确认是否采用标准无限容量 M/M/1（泊松到达、独立指数服务、单服务台）及统一时间单位。'}
    if re.search(r"m/m/(?!1(?:\D|$))\d+|m/[dg]/|(?<!无)有限容量|多个服务台|确定性服务|非指数服务", question):
        return {"status":"clarify","error":"本计算适用于标准无限容量 M/M/1。请确认服务台数和容量条件。"}
    question = re.sub(rf"每(小时|分钟|秒|天)\s*(?:能|可以|可)?\s*服务\s*({NUM})\s*([人个件单])?", r"服务率=\2\3/\1", question)
    question = re.sub(rf"每(小时|分钟|秒|天)\s*(?:到达|来到)\s*({NUM})\s*([人个件单])?", r"到达率=\2\3/\1", question)
    def rates(aliases):
        return re.findall(rf"(?:{aliases}){SEP}(?:每(小时|分钟|秒|天)\s*)?({NUM})(?![\d.])\s*{RATE_UNIT}", question)
    arrivals, services = rates("到达率|到达速率|λ"), rates("服务率|服务速率|μ")
    if len(arrivals)!=1 or len(services)!=1:
        return {"status":"clarify","error":"请给出同一时间口径下的到达率 λ 和服务率 μ。缺少任一速率就无法计算稳态逗留时间。"}
    a, s = (Fraction(r[0][1]) for r in (arrivals,services))
    ua, us = (r[0][0] or r[0][2] for r in (arrivals,services))
    if ua!=us:
        return {"status":"clarify","error":"请将到达率和服务率换算为同一单位并重新输入。"}
    if a<0 or s<=0:
        return {"status":"clarify","error":"到达率须非负，服务率须为正。"}
    if a>=s:
        return {"status":"boundary","error":f"λ={a}，μ={s}，λ≥μ。标准 M/M/1 不存在稳态，不能给出稳态平均指标。"}
    if a==0:
        return {"status":"clarify","error":"λ=0 时没有到达流。请先确认需要的是空系统指标还是假想顾客的逗留时间。"}
    unit=ua or "时间单位"
    w=1/(s-a)
    wq=w-1/s
    return {"status":"ok","a":a,"s":s,"unit":unit,"w":w,"wq":wq,"rho":a/s,"service_time":1/s}


def queue(question):
    sol=_queue_solve(question)
    if sol["status"]!="ok":
        return status(sol["error"], sol["status"])
    return status(f"λ={sol['a']}<μ={sol['s']}，满足稳态条件。利用率 ρ=λ/μ={sol['rho']}。平均系统逗留时间 W=1/(μ−λ)={sol['w']} {sol['unit']}，含服务；纯排队等待 Wq=W−1/μ={sol['wq']} {sol['unit']}。平均系统人数 L=λW={sol['a']*sol['w']}，纯排队人数 Lq=λWq={sol['a']*sol['wq']}。")


def inventory(question, card):
    if card=="inv-rop":
        demand=value(question,"日需求(?:量)?|每天(?:确定)?需求")
        lead=value(question,"提前期")
        if demand is None or lead is None or min(demand,lead)<0 or re.search(r"提前期\s*(?:为)?\s*"+NUM+r"\s*(?:周|小时|月)",question):
            return status("请给出每日确定需求和以天计的固定提前期，并说明是否有安全库存。","clarify")
        safety=value(question,"安全库存")
        if safety is not None and safety<0:
            return status("安全库存应为非负数。","clarify")
        if "安全库存" in question and safety is None and not re.search(r"无安全库存|不设安全库存|没有安全库存",question):
            return status("请说明安全库存的具体数量，或确认没有安全库存。","clarify")
        return status(f"提前期需求={demand}×{lead}={demand*lead}。在需求和提前期均确定的条件下，{'若无安全库存，' if safety is None else f'安全库存为 {safety}，'}再订货点为 {demand*lead+(safety or 0)} 件。")
    demand=value(question,"年需求(?:量)?|需求(?:量)?|(?<![a-z])d")
    order=value(question,"每次订货成本|订货成本|订货费|(?<![a-z])s")
    holding=value(question,"单位年持有成本|每件年持有成本|单位持有成本|持有成本|(?<![a-z])h")
    if None in (demand,order,holding) or min(demand,order,holding)<=0:
        return status("请给出 D（周期需求）、S（每次订货成本）和 H（每单位同周期持有成本）。","clarify")
    if re.search(r"折扣|缺货惩罚|逐步补货|月需求|月持有",question):
        return status("请确认基本 EOQ 的假设及 D、H 是否采用相同时间口径。此请求可能涉及不同模型或单位。","clarify")
    radicand=2*demand*order/holding
    return status(f"在需求恒定、瞬时补货、无缺货且 D 与 H 时间口径一致时，连续最优批量 Q*=√(2DS/H)=√{radicand}≈{sqrt(radicand):.2f} 件。")


def tuples(text, arity):
    found=re.findall(r"\(\s*("+NUM+r"(?:\s*[,，]\s*"+NUM+r"){"+str(arity-1)+r"})\s*\)",text)
    return [tuple(Fraction(x) for x in re.split(r"[,，]",row)) for row in found]


def linear(question, card):
    if not re.search(r"可行|满足|违反",question) or re.search(r"求最优|求最大|求最小|求最大利润",question):
        return status("当前文字入口可检验给定候选解是否满足约束。请明确候选点及完整约束；求最优解还需要给出目标函数。","clarify")
    points=tuples(question,2)
    compact=re.sub(r"\s+","",question).replace("<=","≤").replace(">=","≥")
    # Nonnegativity is checked by the shared solver rather than duplicated as a row.
    compact=re.sub(r"(?<![a-z0-9])(?:x|y)≥0(?![0-9.])","",compact)
    row_pattern=rf"(?<![a-z0-9.])([+-]?(?:\d+(?:\.\d+)?)?)\*?x([+-](?:\d+(?:\.\d+)?)?)\*?y([≤≥])({NUM})(?![\d.])"
    rows=list(re.finditer(row_pattern,compact))
    if len(points)!=1 or not rows or len(rows)!=len(re.findall(r"[≤≥<>]",compact)):
        return status("请提供一个候选点（x，y）和完整线性约束，例如 2x+y≤7。可在结构化诊断中逐行录入。","clarify")
    def coefficient(raw):
        return Fraction(raw+"1" if raw in {"","+","-"} else raw)
    candidate=list(map(float,points[0]))
    problem={"task":"ip" if card=="ip-domain" else "lp","candidate":candidate,
             "constraints":[{"coefficients":[float(coefficient(x)),float(coefficient(y))],
                             "sense":"<=" if sense=="≤" else ">=","rhs":float(Fraction(rhs))}
                            for x,y,sense,rhs in (row.groups() for row in rows)]}
    result=diagnose(ADAPTER.validate_python(problem))["result"]
    checks=[f"第 {i} 条：左端 {sum(Fraction(str(a))*v for a,v in zip(row['coefficients'],points[0]))} {row['sense']} {row['rhs']:g}"
            for i,row in enumerate(problem["constraints"],1)]
    if result["feasible"]:
        summary="满足各行约束和变量域，候选解可行。"
    else:
        summary="候选解不可行。"
        if result["domain_errors"]:
            summary+="存在变量域错误。"
        if result["violations"]:
            summary+="存在不等式违规。"
    return status("按非负变量"+("及整数域" if card=="ip-domain" else "")+"核对。"+ "，".join(checks)+"。"+summary)


def _lp_solve(question):
    """Parse and solve a bounded two-variable LP. Return structured result dict."""
    compact=re.sub(r"\s+","",question).replace("<=","≤").replace(">=","≥")
    expression=r"([+-]?(?:\d+(?:\.\d+)?)?)\*?x([+-](?:\d+(?:\.\d+)?)?)\*?y"
    objective=re.search(r"(最大化|最小化)(?:目标函数|目标|z=)?"+expression+r"(?=[,，;；。]|约束|满足|使得)",compact)
    if not objective or not re.search(r"x,y≥0|x和y非负|x,y非负|x≥0[,、;；]y≥0|非负变量",compact):
        return {"status":"clarify","error":"请写明最大化或最小化的两变量目标、完整线性不等式和非负约束。"}
    if re.search(r"整数|严格不等|二元|且等于|平方|非线性|必选|取整",compact):
        return {"status":"clarify","error":"这个入口只执行连续、非负且有界的二维线性规划。请核对变量域和约束类型。"}
    constraints=re.sub(r"x,y≥0|x≥0[,、;；]y≥0","",compact[objective.end():])
    def coef(v):
        return Fraction(v+"1" if v in {"","+","-"} else v)
    row_pattern=rf"(?<![a-z0-9.])(?:{expression}|([+-]?(?:\d+(?:\.\d+)?)?)\*?([xy]))([≤≥])({NUM})(?![\d.])"
    matches=list(re.finditer(row_pattern,constraints))
    if not matches or len(matches)!=len(re.findall(r"[≤≥<>=]",constraints)):
        return {"status":"clarify","error":"请把约束写成可识别的线性不等式，例如 x+y≤4、x≤2、y≤3。"}
    rows=[]
    for match in matches:
        a,b,single,var,sense,rhs=match.groups()
        if var:
            a,b=(coef(single),Fraction(0)) if var=="x" else (Fraction(0),coef(single))
        else:
            a,b=coef(a),coef(b)
        rhs=Fraction(rhs)
        rows.append((a,b,rhs) if sense=="≤" else (-a,-b,-rhs))
    if not all(any(row[axis]>0 and row[1-axis]>=0 for row in rows) for axis in (0,1)):
        return {"status":"clarify","error":"从已识别的约束无法确认两个变量都有有限上界。请补充界限或使用通用求解器。"}
    rows_le=list(rows)
    rows.extend([(-1,0,0),(0,-1,0)])
    vertices=set()
    for (a,b,c),(d,e,f) in combinations(rows,2):
        determinant=a*e-b*d
        if determinant:
            x,y=Fraction(c*e-b*f,determinant),Fraction(a*f-c*d,determinant)
            if all(u*x+v*y<=w for u,v,w in rows):
                vertices.add((x,y))
    if not vertices:
        return {"status":"boundary","error":"枚举约束边界交点后没有发现可行点。该有界二维模型不可行。"}
    direction,p,q=objective.groups()
    p,q=coef(p),coef(q)
    scored=[(p*x+q*y,x,y) for x,y in sorted(vertices)]
    optimum=(max if direction=="最大化" else min)(v for v,_,_ in scored)
    optimal=[(x,y) for v,x,y in scored if v==optimum]
    return {"status":"ok","direction":direction,"p":p,"q":q,"scored":scored,
            "optimum":optimum,"optimal":optimal,"rows_le":rows_le}


def optimize_linear(question):
    """Solve a bounded two-variable LP by exact vertex enumeration."""
    sol=_lp_solve(question)
    if sol["status"]!="ok":
        return status(sol["error"], sol["status"])
    checks="、".join(f"({x},{y})→{v}" for v,x,y in sol["scored"])
    solutions="、".join(f"({x},{y})" for x,y in sol["optimal"])
    note="。有多个最优顶点，其凸组合也是最优解" if len(sol["optimal"])>1 else ""
    return status(f"将可行顶点代入目标函数：{checks}。最优目标值为 {sol['optimum']}，最优顶点为 {solutions}{note}。")


def parse_number(text):
    m=re.search(r"([+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))(?:\s*/\s*([0-9]+(?:\.[0-9]+)?))?",text)
    if not m:return None
    denominator=Fraction(m[2]) if m[2] else Fraction(1)
    return Fraction(m[1])/denominator if denominator else None


def parse_candidate_lp(text):
    pts=tuples(text,2)
    if pts:
        return pts[0]
    m=re.search(rf"x\s*=\s*({NUM})\s*[,，]?\s*y\s*=\s*({NUM})", text)
    if m:
        return (Fraction(m.group(1)),Fraction(m.group(2)))
    return None


def diagnose_lp(prior_question, student_text):
    candidate=parse_candidate_lp(student_text)
    if candidate is None:
        return status("请给出你的候选解，例如 (2,2) 或 x=2,y=2。","clarify")
    sol=_lp_solve(prior_question)
    if sol["status"]!="ok":
        return status("无法从上一题解析出完整的二维线性规划，请重新给出题目后再提交解答。","clarify")
    cx,cy=candidate
    val=sol["p"]*cx+sol["q"]*cy
    feasible = cx>=0 and cy>=0 and all(a*cx+b*cy<=rhs for a,b,rhs in sol["rows_le"])
    bx,by=sol["optimal"][0]
    if feasible and val==sol["optimum"]:
        return status(f"正确。({cx},{cy}) 的目标值为 {val}，达到最优值 {sol['optimum']}。")
    if not feasible:
        viol=[f"第{i+1}条约束" for i,(a,b,rhs) in enumerate(sol["rows_le"]) if a*cx+b*cy>rhs]
        neg=[v for v in ("x","y") if (cx if v=="x" else cy)<0]
        parts=[]
        if neg: parts.append("变量"+"、".join(neg)+"为负，违反非负条件")
        if viol: parts.append("、".join(viol)+"不满足")
        return status(f"({cx},{cy}) 不可行：{'；'.join(parts)}。请先核对可行域。","clarify")
    return status(f"({cx},{cy}) 可行，目标值为 {val}，但不是最优：最优值是 {sol['optimum']}（顶点 ({bx},{by})）。该候选点未达到最优值，请检查其他可行顶点及目标值。")


def diagnose_queue(prior_question, student_text):
    sol=_queue_solve(prior_question)
    if sol['status']!='ok':return status(sol.get('error','请补充原题条件。'),sol['status'])
    value=parse_number(student_text)
    if value is None:return status('请给出数值答案和单位。','clarify')
    metric='wq' if re.search(r'w_?q|排队(?:等待|等候)?时间|纯排队|等候时间|等待时间',prior_question,re.I) else 'w'
    if re.search(r'利用率|ρ|rho',prior_question,re.I):metric='rho'
    if re.search(r'人数|队列长度|lq|(?<![a-z])l(?![a-z])',prior_question,re.I):
        return status('当前文字答案诊断支持W、Wq和利用率；人数指标请核对计算答复中的L或Lq，或明确提交对应指标。','clarify')
    factors={'秒':Fraction(1),'分钟':Fraction(60),'小时':Fraction(3600),'天':Fraction(86400)}
    unit=next((u for u in factors if u in student_text),None)
    if metric!='rho' and unit:
        if sol['unit'] not in factors:return status('原题没有速率时间单位，不能换算答案。','clarify')
        value=value*factors[unit]/factors[sol['unit']]
    elif metric=='rho' and unit:return status('利用率无量纲，不应附时间单位。','clarify')
    elif metric!='rho' and not unit:return status('请给出时间单位，避免把秒、分钟或小时混用。','clarify')
    if metric=='rho' and re.search('%|％',student_text):value/=100
    tolerance=1e-8
    if re.search('约|≈|保留|取近似',student_text):
        decimal_match=re.search(r'\d+\.(\d+)',student_text)
        if decimal_match:
            rounding=Fraction(1,2*10**len(decimal_match[1]))
            if metric!='rho':rounding*=factors[unit]/factors[sol['unit']]
            elif re.search('%|％',student_text):rounding/=100
            tolerance=max(tolerance,float(rounding))
    expected=sol[metric];correct=abs(float(value-expected))<=tolerance
    symbol={'w':'W','wq':'Wq','rho':'ρ'}[metric]
    return {'status':'verified' if correct else 'diagnosis','answer':('数值与原题计算一致。' if correct else '提交数值与原题结果不一致。')+f" {symbol}={expected} "+('（无量纲）' if metric=='rho' else sol['unit'])+'。这只检查提交数值，不能推断实际思维过程。','correct':correct,'metric':metric,'expected':str(expected),'unit':sol['unit'],'absolute_tolerance':tolerance}


def make_variant(card_id):
    if card_id in ("lp-model","lp-feasible"):
        q="最大化 x+3y，约束 x+y≤3、x≤2、y≤2，x,y≥0，求最优解"
        sol=optimize_linear(q)
        return {"exercise":q,"hint":"画出可行域并枚举顶点，再代入目标函数。",
                "solution":sol["answer"] if sol["status"]=="verified" else ""}
    if card_id.startswith("queue-"):
        q="M/M/1，λ=3人/小时，μ=5人/小时，求平均逗留时间"
        sol=queue(q)
        return {"exercise":q,"hint":"先确认 λ<μ，再算 W=1/(μ−λ)。",
                "solution":sol["answer"] if sol["status"]=="verified" else ""}
    return None


def finite_problem(question, card):
    """Canonical input forms preserve the mathematical task used by the solver."""
    if card=="nlp-quadratic":
        pattern=rf"(?:f\(x\)\s*=\s*)?({NUM})\s*\*?\s*x(?:\^2|2)\s*([+-]\s*(?:[0-9]+(?:\.[0-9]+)?)?)\s*\*?\s*x\s*([+-]\s*(?:[0-9]+(?:\.[0-9]+)?))(?=\s*(?:[,，;；。?？]|求|的最|$))"
        m=re.search(pattern,question)
        if m and not re.search(r"约束|区间|[≤≥]|至少|至多|\bx\s*[<>]",question.replace("无约束","")):
            coefficients=[Fraction(t.replace(" ","")+("1" if t.replace(" ","") in "+-" else "")) for t in m.groups()]
            a,b,c=coefficients
            if a<=0:
                return status("二次项系数不为正。该题不具备无约束凸二次最小值公式的条件。","boundary")
            x=-b/(2*a)
            return status(f"对无约束二次模型，a={a}>0。令导数 2ax+b=0，得 x*={x}，最小值 f(x*)={a*x*x+b*x+c}。")
    if card=="dp-bag":
        capacity=value(question,"背包容量|容量")
        pairs=tuples(question,2)
        if capacity is not None and pairs and all(x.denominator==1 for row in pairs for x in row) and capacity.denominator==1 and not re.search(r"多重|可重复|无限|冲突|必选",question):
            result=diagnose(ADAPTER.validate_python({"task":"dp","capacity":int(capacity),"items":[{"weight":int(w),"value":int(v)} for w,v in pairs]}))
            return status(f"按每件最多选一次、二元组为（重量，价值）解释。按容量降序递推，最大价值为 {result['result']['max_value']}。")
    if card=="net-short":
        edges=tuples(question,3)
        source=value(question,"起点")
        target=value(question,"终点")
        if edges and None not in (source,target) and all(x.denominator==1 for x in [source,target,*[a for row in edges for a in row[:2]]]) and not re.search(r"无向|必经|限流",question):
            payload={"task":"network","nodes":1+int(max(source,target,*[a for row in edges for a in row[:2]])),
                     "source":int(source),"target":int(target),"edges":[{"start":int(a),"end":int(b),"weight":float(w)} for a,b,w in edges]}
            result=diagnose(ADAPTER.validate_python(payload))
            if result["status"]!="ok":
                return status(result["hint"],"boundary")
            path="→".join(map(str,result["result"]["path"]))
            return status(f"按有向边（起点，终点，边权）计算。最短路径为 {path}，成本为 {result['result']['distance']:g}。")
    return status("请补充完整目标、参数或约束，并使用结构化诊断录入候选解、函数系数、物品或边。","clarify")


def calculate(question, card):
    if card=="queue-little":
        a=value(question,"到达率|λ")
        w=value(question,"平均系统逗留时间|平均逗留时间|逗留时间|(?<![a-z])w")
        explicit_units=set(re.findall(r"小时|分钟|秒|天",question))
        if None in (a,w) or min(a,w)<0 or len(explicit_units)>1:
            return status("请说明平均到达率、平均逗留时间及统计边界，并将二者换算到相同时间口径。","clarify")
        return status(f"在统计边界与时间口径一致时，平均系统人数 L=λW={a}×{w}={a*w}。")
    if card.startswith("queue-"):
        return queue(question)
    if card.startswith("inv-"):
        return inventory(question,card)
    try:
        if card in {"lp-model","lp-feasible"} and re.search(r"最大化|最小化",question):
            return optimize_linear(question)
        if card in {"lp-feasible","lp-model","ip-domain"}:
            return linear(question,card)
        return finite_problem(question,card)
    except ValueError:
        return status("参数超出当前规则支持范围。请核对数值及模型条件后重试。","clarify")

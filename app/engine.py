"""Round 21: LLM-driven generative tutoring engine.

Replaces the round-20 "select statement IDs" approach. A capable local LLM
(Qwen2.5-7B) generates grounded answers; bounded deterministic routines support
numerical checking; retrieval provides traceable course evidence.
"""
import hashlib
import json
import os
import re
import unicodedata

import httpx
import numpy as np
from pydantic import BaseModel, Field

from calculations import calculate, HINTS, make_variant, diagnose_lp, diagnose_queue
from knowledge import MODULES, NOTES

BACKEND = os.environ.get("LLM_BACKEND", "http://127.0.0.1:8767")
MODEL = os.environ.get("LLM_MODEL", "qwen")
VERSION = hashlib.sha256(json.dumps(NOTES, ensure_ascii=False).encode()).hexdigest()[:12]
ANSWER_CUE = r"我算得|我的答案|我得到|我算出|答案是|得到的是|我填的是|我认为是|我算"
CARDS = {key: {"id": key, "module": MODULES[chapter], "title": title, "aliases": aliases.split("|"),
               "claims": claims, "source_label": source, "text": "\n".join(claims)}
         for key, chapter, title, aliases, claims, source in NOTES}
for _card in CARDS.values():
    if 'MIT OpenCourseWare (2006)' in _card['source_label']:
        _card['source_url']='https://ocw.mit.edu/courses/1-203j-logistical-and-transportation-planning-methods-fall-2006/resources/lec5/'
    elif 'MIT OpenCourseWare (2013)' in _card['source_label']:
        _card['source_url']='https://ocw.mit.edu/courses/15-053-optimization-methods-in-management-science-spring-2013/resources/mit15_053s13_lec1/'
DEFAULTS = ("lp-feasible", "ip-domain", "nlp-quadratic", "dp-bag", "net-short", "queue-stability", "inv-eoq")
CN_DIGITS = {char: index for index, char in enumerate("零一二三四五六七八九")} | {"两": 2}


def number_words(match):
    value = match[0]
    if "十" not in value:
        return str(CN_DIGITS[value])
    tens, units = value.split("十")
    return str(10 * CN_DIGITS.get(tens, 1) + CN_DIGITS.get(units, 0))


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=800)
    module: str = Field(default="", max_length=30)
    mode: str = Field(default="explain", pattern="^(explain|hint|review)$")
    session_id: str = Field(default="", max_length=64)


def normal(text):
    return unicodedata.normalize("NFKC", text).strip().lower().replace("−", "-")


class Engine:
    def __init__(self, index):
        self.index = index
        try:
            manifest, _, _ = index.load()
        except ValueError as error:
            if str(error) != "no published snapshot":
                raise
            records = [{"chunk_id": key, "source_id": key, "chapter": card["module"],
                        "title": card["title"], "text": card["title"] + "。" + card["text"],
                        "anchor": card["source_label"], "origin": "project_course_notes",
                        "license": "local development", "rights_status": "restricted",
                        "review_status": "draft"} for key, card in CARDS.items()]
            index.build(records)
            manifest, _, _ = index.load()
        if set(CARDS) != {x["chunk_id"] for x in manifest["records"]}:
            raise ValueError("course snapshot and card identifiers differ")
        self.snapshot = manifest["snapshot_id"]

    # ---------------- retrieval (unchanged from round 20) ----------------
    def retrieve(self, question):
        q = normal(question)
        _, results = self.index.search(q, "B2_hybrid", len(CARDS), self.snapshot)
        matched = {}
        for item in results:
            card = CARDS[item["chunk_id"]]
            aliases = [alias for alias in card["aliases"] if alias in q]
            longest = max(map(len, aliases), default=0)
            focus = 0.12 if card["id"] == "net-complexity" and "复杂度" in q and ("dijkstra" in q or "最短路" in q) else 0
            matched[card["id"]] = (item["score"] + 0.012 * longest + 0.002 * len(aliases) + focus, longest)
        ranked = sorted(matched, key=lambda k: (-matched[k][0], k))
        if not ranked:
            return []
        if not matched[ranked[0]][1]:
            if not re.search(r"约束|可行|最优|排队|服务|库存|补货|递推|路径|变量|规划|λ|μ|到达|逗留|稳态|订货|背包|最短|最大流|影子|对偶|单纯形", q):
                return []
            manifest, vectors, _ = self.index.load(self.snapshot)
            scores = vectors @ self.index.encode([q], True)[0]
            top = np.argsort(-scores, kind="stable")
            if scores[top[0]] < .86 or scores[top[0]] - scores[top[1]] < .015:
                return []
            return [CARDS[manifest["records"][top[0]]["chunk_id"]]]
        result = [CARDS[ranked[0]]]
        if re.search(r"区别|差别|比较|有什么不同|关系", q):
            other = next((key for key in ranked[1:] if matched[key][1] >= 2), None)
            if other:
                result.append(CARDS[other])
        return result

    # ---------------- LLM generation ----------------
    def generate(self, system, user, tokens=600):
        request = {"model": MODEL,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}],
                   "temperature": 0.2, "max_tokens": tokens}
        with httpx.Client(timeout=180, trust_env=False) as client:
            response = client.post(BACKEND + "/v1/chat/completions", json=request)
            response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        return content

    def context_text(self, cards):
        return "\n\n".join(f"【资料{c['id']}】{c['title']}：{c['text']}（来源：{c['source_label']}）" for c in cards)

    # ---------------- answer pipeline ----------------
    def answer(self, request, prior="", prior_cards=()):
        q = normal(request.question)
        if prior and (re.search(r"呢|那|则|它|这个|上面|刚才|接着|再算|还有|还要", q) or (len(q) <= 15 and not re.search(r"\d", q))):
            q = normal(prior) + " " + q
        if not q:
            return self.finish("clarify", "请输入具体问题。")
        if re.search(r"天气预报|股市|彩票开奖|写.*(?:诗|歌词|小说)", q):
            return self.finish("clarify", "这个请求超出运筹学导学范围。可以问概念、公式条件或具体题目。")

        # 举一反三 / 变式练习
        if re.search(r"变式|再来一[道题]|再出一[道题]|再练一[道题]|类似的题|换一道|换个数|举一反三", q):
            card_id = prior_cards[0] if prior_cards else "lp-model"
            v = make_variant(card_id)
            if v:
                return self.finish("worked", v["solution"], [CARDS[card_id]], exercise=v["exercise"], hint=v["hint"])
            return self.finish("clarify", "当前题型暂不支持自动变式，请换个知识点试试。")

        # 学生提交解答 → 诊断
        if re.search(r"我算得|我的答案|我得到|我算出|答案是|得到的是|我填的是|我认为是", q) and prior:
            card_id = prior_cards[0] if prior_cards else "lp-model"
            if card_id.startswith("queue-"):
                result = diagnose_queue(prior, q)
            elif card_id in ("lp-model", "lp-feasible"):
                result = diagnose_lp(prior, q)
            else:
                return self.finish("clarify", "目前支持对线性规划和排队论题目的答案诊断。")
            # 用大模型把诊断改写得更自然、更具指导性
            if result["status"] == "verified":
                answer = self.polish_diagnosis(result["answer"])
                return self.finish("diagnosis", answer, [CARDS[card_id]])
            return self.finish(result["status"], result["answer"], [CARDS[card_id]])

        # 常规：概念 or 计算
        cards = self.retrieve(q)
        if not cards:
            if re.search(r"定义|是什么|什么是|概念|理解|区别|比较|原理|例题|例子|举例|如何|为什么|介绍|讲解|解释|方法|算法|含义|意思", q):
                answer = self.generate_knowledge(request.question, [])
                return self.finish("knowledge", answer, [])
            return self.finish("clarify", "未找到能支持该问题的课程资料。请补充模型名称或题目条件。")
        key = cards[0]["id"]

        calc_text = re.sub(r"(?:[一二两三四五六七八九]?十[一二三四五六七八九]?|[零一二两三四五六七八九])(?=\s*(?:件|人|天|小时|分钟|秒))", number_words, q)
        numeric = bool(re.search(r"\d", re.sub(r"m/m/1|0[-–]1", "", calc_text)))
        wants_calc = bool(re.search(r"求|多少|计算|算出|可行吗|是否可行|最优点|最小值|几小时|几分钟|多久|多长时间|多长|数值|最大化|最小化", q))
        missing = bool(re.search(r"没测|没有给|只知道|只给了|未给|未知|不知道|缺少", q))

        if (numeric and wants_calc) or (missing and wants_calc):
            if request.mode == "hint":
                return self.finish("hint", HINTS.get(cards[0]["id"], "先核对模型条件与题目参数。"), cards)
            if key == "queue-stability":
                cards = [CARDS["queue-time"]]
            if key == "lp-model" and re.search(r"是否可行|可行吗|可行性|满足.*约束", q):
                cards = [CARDS["lp-feasible"]]
            result = calculate(calc_text, cards[0]["id"])
            if result["status"] == "verified":
                # 求解器给出正确数值，大模型负责讲解步骤
                answer = self.explain_calc(request.question, cards, result)
                return self.finish("verified", answer, cards, steps=result["answer"])
            return self.finish(result["status"], result["answer"], cards)

        # 概念问答：大模型生成有据可查的回答
        if request.mode == "hint":
            return self.finish("hint", self.generate_hint(request.question, cards), cards)
        if request.mode == "review":
            return self.finish("review", self.generate_review(request.question, cards), cards)
        answer = self.generate_knowledge(request.question, cards)
        return self.finish("source", answer, cards)

    # ---------------- knowledge: 讲解 + 例题 + 学习建议 ----------------
    def generate_knowledge(self, question, cards):
        grounded = bool(cards)
        ctx = self.context_text(cards) if grounded else "（本次未检索到课程资料，请基于你的运筹学通用知识回答，并注明这是通用知识而非课程原文。）"
        system = ("你是运筹学导学助手。请围绕学生的问题，用中文给出结构化讲解，必须完整包含以下三部分，"
                  "每部分用【讲解】【例题】【学习建议】作为标题："
                  "【讲解】先直接给定义或结论，再解释原理、适用条件和注意点；"
                  "【例题】举一个具体的小例题，给出完整求解步骤和答案；"
                  "【学习建议】给出掌握这个知识点的要点、常见错误和进一步学习方法。"
                  + ("请严格依据给定课程资料，不要编造资料中不存在的内容。" if grounded
                     else "课程资料缺失时，基于你的通用知识回答，并明确标注为通用知识。"))
        user = f"问题：{question}\n\n课程资料：\n{ctx}"
        try:
            return self.generate(system, user, 1200)
        except Exception:
            return cards[0]["text"] if cards else "（生成失败）"

    # ---------------- calc: 讲解求解器结果 ----------------
    def explain_calc(self, question, cards, result):
        system = ("你是运筹学导学助手。下面是受支持输入格式的程序计算结果，仍应核对原题与适用范围。"
                  "请严格依据求解器给出的顶点和数值讲解，不要自己重新枚举顶点或改动任何数值。"
                  "分步讲解：① 已知量与未知量；② 为什么选这个模型/公式、它的前提；③ 按求解器步骤解释计算；④ 结果与单位；⑤ 指出本题易错点。")
        user = f"原题：{question}\n\n求解器结果（请严格照此讲解）：{result['answer']}\n\n课程资料：\n{self.context_text(cards)}"
        try:
            return self.generate(system, user, 600)
        except Exception:
            return result["answer"]

    def polish_diagnosis(self, raw):
        system = "把下面这句诊断结论改写得更自然、更有指导性，用中文，保留关键数值，50 字以内。"
        try:
            return self.generate(system, raw, 160)
        except Exception:
            return raw

    def generate_hint(self, question, cards):
        system = "你是运筹学导学助手。给学生一个可执行的下一步提示，不要给出最终答案，用中文，40 字以内。"
        user = f"问题：{question}\n\n可参考资料：\n{self.context_text(cards)}"
        try:
            return self.generate(system, user, 120)
        except Exception:
            return HINTS.get(cards[0]["id"], "先核对模型条件与题目参数。")

    def generate_review(self, question, cards):
        system = "你是运筹学导学助手。对下面的知识点做归纳复习：列出关键概念、适用条件和一条常见错误，用中文，120 字以内。"
        user = f"问题：{question}\n\n课程资料：\n{self.context_text(cards)}"
        try:
            return self.generate(system, user, 200)
        except Exception:
            return "关键点：" + cards[0]["text"]

    def finish(self, status, answer, cards=(), **metadata):
        return {"status": status, "answer": answer, "citations": list(cards),
                "snapshot_id": self.snapshot, "corpus_version": VERSION, **metadata}

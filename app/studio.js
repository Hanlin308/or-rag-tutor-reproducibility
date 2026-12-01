"use strict";
const byId = id => document.getElementById(id);
const state = { mode: "explain", session: crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2), cards: [], module: "" };
byId('reading-mode').onclick=()=>{
  const enabled=document.body.classList.toggle('focus-reading');
  byId('reading-mode').setAttribute('aria-pressed',String(enabled));
  byId('reading-mode').textContent=enabled?'返回标准视图':'专注阅读';
};

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

function prose(text) {
  const box=el('div','','answer');
  for(const block of text.split(/(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\])/g)){
    if(!block.trim())continue;
    if(block.startsWith('$$')||block.startsWith('\\[')){box.append(el('p',block));continue;}
    for(const line of block.split(/\n+/)){
      if(!line.trim())continue;
      const heading=/^#{1,4}\s/.test(line);
      const paragraph=el(heading?'h4':'p');
      line.replace(/^#{1,4}\s+/,'').split(/\*\*([^*]+)\*\*/g).forEach((part,i)=>{
        paragraph.append(i%2?el('strong',part):document.createTextNode(part));
      });
      box.append(paragraph);
    }
  }
  if(window.renderMathInElement)window.renderMathInElement(box,{
    delimiters:[{left:'$$',right:'$$',display:true},{left:'\\[',right:'\\]',display:true},{left:'\\(',right:'\\)',display:false},{left:'$',right:'$',display:false}],
    throwOnError:false,trust:false,strict:'ignore',maxExpand:1000,
  });
  return box;
}

async function request(path, data) {
  const resp = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!resp.ok) throw new Error("本地服务返回 " + resp.status);
  return resp.json();
}

// ---- 知识库渲染 ----
function renderCards(module) {
  const box = byId("cards");
  box.replaceChildren();
  const list = module ? state.cards.filter(c => c.module === module) : state.cards;
  for (const c of list) {
    const card = el("div", "", "card");
    card.append(el("h3", c.title), el("p", c.text));
    card.append(el("div", c.source_label || "", "source"));
    if (c.pdf_url) {
      const a = el("a", "打开原讲义页 ↗", "src-link");
      a.href = c.pdf_url; a.target = "_blank"; a.rel = "noopener";
      card.append(a);
    }
    box.append(card);
  }
}

function buildKnowledge(cards) {
  state.cards = cards;
  const modules = [...new Set(cards.map(c => c.module))];
  const bar = byId("chapters");
  bar.replaceChildren();
  const all = el("button", "全部", "chapter active");
  all.type = "button";
  all.onclick = () => { bar.querySelectorAll(".chapter").forEach(b => b.classList.toggle("active", b === all)); renderCards(""); };
  bar.append(all);
  for (const m of modules) {
    const b = el("button", m, "chapter");
    b.type = "button";
    b.onclick = () => { bar.querySelectorAll(".chapter").forEach(x => x.classList.toggle("active", x === b)); renderCards(m); };
    bar.append(b);
  }
  renderCards("");
}

// ---- 对话渲染 ----
function renderAnswer(data, question) {
  const thread = byId("thread");
  const um = el("div", "", "msg user");
  um.append(el("div", "你", "label"), el("p", question, "q"));
  thread.append(um);

  const am = el("div", "", "msg " + (data.status || ""));
  const label = {
    clarify: "需要补充", verified: "数值检查结果", diagnosis: "数值差异反馈", source: "课程讲解",
    hint: "提示", review: "归纳复习", worked: "变式练习", boundary: "边界条件",
  }[data.status] || "回答";
  am.append(el("div", label, "label"));

  if (data.exercise) am.append(el("p", "【变式题】" + data.exercise, "exercise"));
  if (data.steps && data.steps !== data.answer) am.append(el("div", "求解器步骤：" + data.steps, "steps"));
  am.append(prose(data.answer || "（空）"));

  if (data.citations && data.citations.length) {
    const box = el("div", "", "sources");
    box.append(el("div", "本次检索到的课程依据", "label"));
    for (const c of data.citations) {
      const detail=el('details','','evidence-card');
      detail.append(el('summary',c.title+' ['+c.id+']'));
      detail.append(el('p',c.text||((c.claims||[]).join('\n')),'evidence-text'));
      detail.append(el('p',c.source_label||'项目课程说明','source'));
      if(c.source_url){const link=el('a','查看关联来源页面');link.href=c.source_url;link.target='_blank';link.rel='noopener';detail.append(link);}
      box.append(detail);
    }
    am.append(box);
  }

  if ((data.citations||[]).some(c=>['lp-model','lp-feasible'].includes(c.id)||c.id.startsWith('queue-'))) {
    const btn = el("button", "举一反三 · 再做一道变式", "variant-btn");
    btn.type = "button";
    btn.onclick = () => { byId("question").value = "再来一道类似的题"; byId("ask-form").requestSubmit(); };
    am.append(btn);
  }
  if(data.retrieval_trace){
    const details=el("details","","trace"); details.append(el("summary","检索证据与处理记录"));
    const t=data.retrieval_trace;
    details.append(el("p","查询："+(t.queries||[]).join(" → ")));
    details.append(el("p","入选资料："+(t.selected||[]).join(" · ")));
    details.append(el("p","输出路径："+data.producer+"；检索耗时："+t.milliseconds+" ms"));
    if(t.candidates&&t.candidates.length){
      const list=el('ol','','rank-list');
      [...t.candidates].sort((a,b)=>b.engineering_score-a.engineering_score).slice(0,5).forEach(c=>list.append(el('li',c.id+'，语义相似度 '+c.cosine.toFixed(3)+(t.selected.includes(c.id)?'，已入选':''))));
      details.append(list);
    }
    details.append(el("p","显示来源不等于逐句验证。数值核验仅覆盖已实现的题型和输入格式。"));
    am.append(details);
  }
  thread.append(am);
  am.scrollIntoView({ behavior: "smooth", block: "end" });
}

document.querySelectorAll(".mode").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".mode").forEach(x => x.classList.toggle("active", x === b));
  state.mode = b.dataset.mode;
}));

byId("ask-form").onsubmit = async ev => {
  ev.preventDefault();
  const question = byId("question").value.trim();
  if (!question) return;
  const btn = byId("ask");
  btn.disabled = true; btn.textContent = "思考中…";
  try {
    const data = await request("/api/rag", { question, mode: state.mode, session_id: state.session });
    renderAnswer(data, question);
    byId("question").value = "";
  } catch (e) {
    renderAnswer({ status: "clarify", answer: "请求失败：" + e.message, citations: [] }, question);
  } finally {
    btn.disabled = false; btn.textContent = "提问";
  }
};

async function connect() {
  try {
    const s = await (await fetch("/ready")).json();
    byId("dot").classList.toggle("ready", s.generation);
    byId("health").textContent = s.generation ? "本地模型已连接" : "模型未连接，可检索与计算";
    if (s.course) {
      const cards = await (await fetch("/api/rag/cards")).json();
      buildKnowledge(cards);
    }
  } catch {
    byId("health").textContent = "连接失败";
  }
}
connect();

// 深链：?q=问题 自动填入并提交（便于分享与截图）
const qp = new URLSearchParams(location.search).get("q");
if (qp) {
  byId("question").value = qp;
  setTimeout(() => { if (byId("question").value.trim()) byId("ask-form").requestSubmit(); }, 1200);
}

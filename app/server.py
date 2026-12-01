"""Round 21 server: LLM-driven tutoring with deterministic verification."""
import os
import re
import sys
import threading
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from engine import Question, VERSION, CARDS, ANSWER_CUE
from rag_pipeline import EvidenceEngine as Engine

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("OR_PROJECT") or HERE.parents[1])
NO_CACHE = {"Cache-Control": "no-store"}
SESSIONS = {}
LOCK = threading.Lock()
SESSION_SEEN = {}


def establishes_context(question):
    q = question.strip()
    if re.search(ANSWER_CUE, q):
        return False
    if re.search(r"什么是|什么叫|如何理解|怎么理解|解释|讲讲|介绍|说明一下", q):
        return True
    if re.search(r"呢|那|则|它|这个|上面|刚才|接着|再算|还有|还要", q):
        return False
    if len(q) <= 5 and not re.search(r"\d", q):
        return False
    return True


def create_app():
    app = FastAPI(title="Operations Research Tutoring Studio")
    app.mount('/vendor',StaticFiles(directory=HERE/'vendor'),name='vendor')
    from versioning import release_fingerprint,instance_id
    loaded_release=release_fingerprint(HERE)
    loaded_instance=instance_id(HERE.parent)
    from local_index import LocalIndex
    Tutor = LocalIndex
    state = Path(os.environ.get("OR_STUDIO_STATE", HERE / "runtime"))
    engine = Engine(Tutor(state / ("rag-" + VERSION)))

    @app.get("/ready")
    def ready():
        generation = False
        try:
            generation = httpx.get("http://127.0.0.1:8767/health", timeout=1, trust_env=False).is_success
        except httpx.HTTPError:
            pass
        return JSONResponse({"app": "or-studio-rag-20261201", "course": True, "generation": generation,"snapshot":engine.snapshot,"release_hash":loaded_release,"instance_id":loaded_instance,"service_pid":os.getpid()},
                            headers=NO_CACHE)

    @app.get("/")
    def home():
        return FileResponse(HERE / "studio.html", headers=NO_CACHE)

    @app.get("/studio.css")
    def css():
        return FileResponse(HERE / "studio.css", media_type="text/css", headers=NO_CACHE)

    @app.get("/studio.js")
    def js():
        return FileResponse(HERE / "studio.js", media_type="text/javascript", headers=NO_CACHE)

    @app.post("/api/rag")
    def answer(request: Question):
        with LOCK:
            return answer_locked(request)

    def answer_locked(request):
        now=time.monotonic()
        for old in list(SESSIONS):
            if now-SESSION_SEEN.get(old,0)>3600:
                SESSIONS.pop(old,None);SESSION_SEEN.pop(old,None)
        if len(SESSIONS)>=200 and request.session_id not in SESSIONS:
            oldest=min(SESSION_SEEN,key=SESSION_SEEN.get)
            SESSIONS.pop(oldest,None);SESSION_SEEN.pop(oldest,None)
        sid = request.session_id
        prior = ""
        prior_cards = ()
        if sid and SESSIONS.get(sid):
            prior = SESSIONS[sid][-1]["question"]
            prior_cards = SESSIONS[sid][-1]["cards"]
        result = engine.answer(request, prior=prior, prior_cards=prior_cards)
        if sid:
            SESSION_SEEN[sid]=now
            turns = SESSIONS.setdefault(sid, [])
            if establishes_context(request.question):
                turns.append({"question": result.get("exercise") or request.question,
                              "cards": [c["id"] for c in result.get("citations", [])]})
            if len(turns) > 8:
                del turns[: len(turns) - 8]
        return result

    @app.get("/api/rag/cards")
    def course_cards():
        return list(CARDS.values())

    from diagnosis import Diagnosis,diagnose
    @app.post('/api/diagnose')
    def structured_diagnosis(request: Diagnosis):
        try:return diagnose(request)
        except (ValueError,IndexError) as exc:raise HTTPException(status_code=422,detail=str(exc))

    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("OR_STUDIO_PORT", "8891")))

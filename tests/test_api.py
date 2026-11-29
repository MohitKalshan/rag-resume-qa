from fastapi.testclient import TestClient

from app.main import create_app
from app.rag import Hit, LLMError, RAGResult
from app.store import Chunk


class FakeRAG:
    def __init__(self, result: RAGResult | None = None, fail: bool = False):
        self.result, self.fail, self.calls = result, fail, []

    async def answer(self, question, top_k=None, **options):
        self.calls.append((question, top_k, options))
        if self.fail:
            raise LLMError("boom")
        return self.result


def client(rag) -> TestClient:
    return TestClient(create_app(rag=rag))


def test_grounded_answer_returns_sources():
    hit = Hit(Chunk(text="Virginia Tech, May 2027", source="resume.pdf", page=1), score=0.61)
    rag = FakeRAG(RAGResult(answer="She studies at Virginia Tech.", grounded=True, hits=[hit]))
    with client(rag) as c:
        r = c.post("/query", json={"question": "  education?  ", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True
    assert body["sources"][0] == {"source": "resume.pdf", "page": 1, "score": 0.61, "excerpt": "Virginia Tech, May 2027"}
    assert rag.calls == [("education?", 3, {"model": None, "temperature": None, "min_similarity": None})]


def test_generation_options_are_passed_through():
    rag = FakeRAG(RAGResult(answer=None, grounded=False, hits=[]))
    with client(rag) as c:
        c.post("/query", json={"question": "q", "model": "command-r7b-12-2024", "temperature": 0.7, "min_similarity": 0.4})
    assert rag.calls[0][2] == {"model": "command-r7b-12-2024", "temperature": 0.7, "min_similarity": 0.4}


def test_irrelevant_question_is_not_grounded():
    with client(FakeRAG(RAGResult(answer=None, grounded=False, hits=[]))) as c:
        body = c.post("/query", json={"question": "weather in Paris?"}).json()
    assert body["grounded"] is False and body["sources"] == []


def test_llm_failure_maps_to_502():
    with client(FakeRAG(fail=True)) as c:
        assert c.post("/query", json={"question": "hi"}).status_code == 502


def test_validation():
    with client(FakeRAG()) as c:
        assert c.post("/query", json={"question": ""}).status_code == 422
        assert c.post("/query", json={"question": "x", "top_k": 99}).status_code == 422
        assert c.post("/query", json={"question": "x", "model": "gpt-4"}).status_code == 422
        assert c.post("/query", json={"question": "x", "temperature": 1.5}).status_code == 422

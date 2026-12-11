"""Offline tests for the hybrid BM25 + pluggable embedding clause index."""

import json

import httpx

from legal_doc_analyzer.pipeline.parser import parse_contract_bytes
from legal_doc_analyzer.pipeline.retriever import (
    APIEmbedder,
    ClauseIndex,
    LexicalEmbedder,
)
from legal_doc_analyzer.pipeline.segmenter import segment_contract

CONTRACT_TEXT = """1. ПРЕДМЕТ ДОГОВОРА
1.1. Поставщик обязуется поставить оборудование, а Покупатель оплатить его.

2. ЦЕНА И ПОРЯДОК РАСЧЁТОВ
2.1. Общая цена договора составляет 1 500 000 рублей, включая НДС 20%.

3. ОТВЕТСТВЕННОСТЬ СТОРОН
3.1. За просрочку поставки Поставщик уплачивает неустойку в размере 0.5% за каждый день.

4. РАЗРЕШЕНИЕ СПОРОВ
4.1. Все споры подлежат рассмотрению в Арбитражном суде города Москвы.
"""


def test_hybrid_index_retrieves_relevant_russian_clauses():
    doc = parse_contract_bytes(CONTRACT_TEXT.encode("utf-8"), "supply.txt")
    clauses = segment_contract(doc)
    index = ClauseIndex(clauses, embedder=LexicalEmbedder())

    price_hits = index.search("стоимость и НДС по договору", top_k=2)
    assert price_hits
    assert price_hits[0].clause.unique_id == "2.1"

    court_hits = index.search("в каком суде рассматриваются споры", top_k=2)
    assert court_hits
    assert court_hits[0].clause.unique_id == "4.1"


def test_api_embedder_works_with_mock_transport():
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        body = json.loads(request.content)
        inputs = body["input"]
        data = [
            {"index": i, "embedding": [1.0, float(i + 1)]} for i in range(len(inputs))
        ]
        return httpx.Response(200, json={"data": data})

    embedder = APIEmbedder(
        api_key="test-key",
        model="text-embedding-test",
        base_url="https://api.example.test/v1",
        transport=httpx.MockTransport(respond),
    )
    doc = parse_contract_bytes(CONTRACT_TEXT.encode("utf-8"), "supply.txt")
    clauses = segment_contract(doc)
    index = ClauseIndex(clauses, embedder=embedder)
    hits = index.search("неустойка за просрочку", top_k=3)
    assert len(calls) == 2
    assert any(hit.clause.unique_id == "3.1" for hit in hits)

"""Offline tests for field extraction, quote grounding, and multi-step risks."""

import json

import httpx

from legal_doc_analyzer.llm_baseline import LLMConfig
from legal_doc_analyzer.pipeline.extractor import extract_summary
from legal_doc_analyzer.pipeline.llm_client import StructuredLLMClient
from legal_doc_analyzer.pipeline.models import PenaltyPartyTerms
from legal_doc_analyzer.pipeline.parser import parse_contract_bytes
from legal_doc_analyzer.pipeline.retriever import ClauseIndex
from legal_doc_analyzer.pipeline.risks import analyze_risks, compare_penalty_symmetry
from legal_doc_analyzer.pipeline.segmenter import segment_contract

CONTRACT_TEXT = (
    "ДОГОВОР ОКАЗАНИЯ УСЛУГ № 10\n"
    "ООО «Альфа» (Заказчик) и ООО «Бета» (Исполнитель) заключили настоящий договор.\n\n"
    "1. ПРЕДМЕТ И ЦЕНА\n"
    "1.1. Исполнитель обязуется оказать консультационные услуги.\n"
    "1.2. Цена договора составляет 300 000 рублей.\n\n"
    "2. СРОК ДЕЙСТВИЯ\n"
    "2.1. Договор действует 1 год и автоматически продлевается на тот же срок, "
    "если стороны не заявят об отказе за 30 дней.\n\n"
    "3. ОТВЕТСТВЕННОСТЬ СТОРОН\n"
    "3.1. За просрочку оплаты Заказчик уплачивает пеню 0.05% в день, "
    "но не более 5% от суммы договора.\n"
    "3.2. За просрочку оказания услуг Исполнитель уплачивает пеню 0.5% в день "
    "без ограничения максимальной суммы.\n\n"
    "4. РАСТОРЖЕНИЕ И СПОРЫ\n"
    "4.1. Заказчик вправе в одностороннем порядке отказаться от исполнения "
    "договора без объяснения причин.\n"
    "4.2. Споры рассматриваются в Арбитражном суде г. Москвы.\n"
)


def _mock_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(payload, ensure_ascii=False)},
                }
            ]
        },
    )


def test_compare_penalty_symmetry_detects_rate_and_cap_imbalance():
    asymmetric = compare_penalty_symmetry(
        [
            PenaltyPartyTerms(
                party_role="Заказчик",
                daily_rate_percent=0.05,
                cap_percent=5.0,
                has_cap=True,
            ),
            PenaltyPartyTerms(
                party_role="Исполнитель",
                daily_rate_percent=0.5,
                cap_percent=None,
                has_cap=False,
            ),
        ]
    )
    assert asymmetric.asymmetric is True
    assert len(asymmetric.reasons) >= 2

    symmetric = compare_penalty_symmetry(
        [
            PenaltyPartyTerms(
                party_role="Заказчик",
                daily_rate_percent=0.1,
                cap_percent=10.0,
                has_cap=True,
            ),
            PenaltyPartyTerms(
                party_role="Исполнитель",
                daily_rate_percent=0.1,
                cap_percent=10.0,
                has_cap=True,
            ),
        ]
    )
    assert symmetric.asymmetric is False


def test_extract_summary_grounds_valid_quotes_and_rejects_hallucinations():
    doc = parse_contract_bytes(CONTRACT_TEXT.encode("utf-8"), "service.txt")
    index = ClauseIndex(segment_contract(doc))
    responses = iter(
        [
            {
                "fields": [
                    {
                        "key": "parties",
                        "found": True,
                        "value": "ООО «Альфа» и ООО «Бета»",
                        "citations": [
                            {
                                "clause_id": "Преамбула",
                                "quote": (
                                    "ООО «Альфа» (Заказчик) и ООО «Бета» (Исполнитель)"
                                ),
                            },
                            {
                                "clause_id": "Преамбула",
                                "quote": "Выдуманная цитата которой нет в тексте",
                            },
                        ],
                    },
                    {
                        "key": "subject",
                        "found": True,
                        "value": "Консультационные услуги",
                        "citations": [
                            {
                                "clause_id": "1.1",
                                "quote": (
                                    "Исполнитель обязуется оказать "
                                    "консультационные услуги."
                                ),
                            }
                        ],
                    },
                    {
                        "key": "price",
                        "found": True,
                        "value": "300 000 рублей",
                        "citations": [
                            {
                                "clause_id": "1.2",
                                "quote": "Цена договора составляет 300 000 рублей.",
                            }
                        ],
                    },
                    {"key": "term", "found": False, "value": "", "citations": []},
                ]
            },
            {
                "fields": [
                    {
                        "key": "liability",
                        "found": True,
                        "value": "Пеня 0.05% для Заказчика и 0.5% для Исполнителя",
                        "citations": [
                            {
                                "clause_id": "3.2",
                                "quote": (
                                    "Исполнитель уплачивает пеню 0.5% в день "
                                    "без ограничения максимальной суммы."
                                ),
                            }
                        ],
                    },
                    {
                        "key": "termination",
                        "found": True,
                        "value": "Односторонний отказ Заказчика",
                        "citations": [
                            {
                                "clause_id": "4.1",
                                "quote": (
                                    "Заказчик вправе в одностороннем порядке "
                                    "отказаться от исполнения договора"
                                ),
                            }
                        ],
                    },
                    {
                        "key": "jurisdiction",
                        "found": True,
                        "value": "Арбитражный суд г. Москвы",
                        "citations": [
                            {
                                "clause_id": "4.2",
                                "quote": (
                                    "Споры рассматриваются в Арбитражном суде "
                                    "г. Москвы."
                                ),
                            }
                        ],
                    },
                ]
            },
        ]
    )
    client = StructuredLLMClient(
        LLMConfig(api_key="test-key", model="test-model"),
        transport=httpx.MockTransport(lambda request: _mock_response(next(responses))),
    )
    summary = extract_summary(index, client)
    assert summary.fields["parties"].found is True
    assert len(summary.fields["parties"].citations) == 1
    assert any("ungrounded" in w for w in summary.fields["parties"].warnings)
    assert summary.fields["jurisdiction"].citations[0].clause_id == "4.2"


def test_analyze_risks_runs_multistep_penalty_and_grounds_gk_rf():
    doc = parse_contract_bytes(CONTRACT_TEXT.encode("utf-8"), "service.txt")
    index = ClauseIndex(segment_contract(doc))
    responses = iter(
        [
            # 1. unilateral_termination
            {
                "present": True,
                "severity": "high",
                "explanation": (
                    "Заказчик может отказаться без причины (ст. 310, 450.1 ГК РФ)."
                ),
                "legal_basis": ["ст. 310 ГК РФ", "ст. 450.1 ГК РФ"],
                "citations": [
                    {
                        "clause_id": "4.1",
                        "quote": (
                            "Заказчик вправе в одностороннем порядке отказаться "
                            "от исполнения договора без объяснения причин."
                        ),
                    }
                ],
            },
            # 2. auto_renewal
            {
                "present": True,
                "severity": "medium",
                "explanation": (
                    "Договор продлевается автоматически при пропуске "
                    "срока уведомления (ст. 425 ГК РФ)."
                ),
                "legal_basis": ["ст. 425 ГК РФ"],
                "citations": [
                    {
                        "clause_id": "2.1",
                        "quote": "автоматически продлевается на тот же срок",
                    }
                ],
            },
            # 3a. asymmetric_penalty step 1: extract party terms
            {
                "parties": [
                    {
                        "party_role": "Заказчик",
                        "daily_rate_percent": 0.05,
                        "fixed_rate_percent": None,
                        "cap_percent": 5.0,
                        "has_cap": True,
                        "clause_id": "3.1",
                        "quote": (
                            "Заказчик уплачивает пеню 0.05% в день, "
                            "но не более 5% от суммы договора."
                        ),
                    },
                    {
                        "party_role": "Исполнитель",
                        "daily_rate_percent": 0.5,
                        "fixed_rate_percent": None,
                        "cap_percent": None,
                        "has_cap": False,
                        "clause_id": "3.2",
                        "quote": (
                            "Исполнитель уплачивает пеню 0.5% в день "
                            "без ограничения максимальной суммы."
                        ),
                    },
                ]
            },
            # 3b. asymmetric_penalty step 2: explain comparison
            {
                "severity": "high",
                "explanation": (
                    "Ставка пени для Исполнителя в 10 раз выше "
                    "и не ограничена пределом (ст. 330, 333 ГК РФ)."
                ),
                "legal_basis": ["ст. 330 ГК РФ", "ст. 333 ГК РФ"],
            },
        ]
    )
    client = StructuredLLMClient(
        LLMConfig(api_key="test-key", model="test-model"),
        transport=httpx.MockTransport(lambda request: _mock_response(next(responses))),
    )
    risks = analyze_risks(index, client)
    assert [risk.risk_type for risk in risks] == [
        "unilateral_termination",
        "auto_renewal",
        "asymmetric_penalty",
    ]
    penalty_risk = risks[2]
    assert penalty_risk.penalty_comparison is not None
    assert penalty_risk.penalty_comparison.asymmetric is True
    assert len(penalty_risk.citations) == 2
    assert "ст. 330 ГК РФ" in penalty_risk.legal_basis


def test_unilateral_change_is_not_classified_as_unilateral_termination():
    text = (
        "1.1. Университет вправе изменять условия договора в одностороннем порядке.\n"
        "1.2. При расторжении договора заказчик оплачивает полный месяц."
    )
    index = ClauseIndex(
        segment_contract(parse_contract_bytes(text.encode(), "demo.txt"))
    )
    incorrect_response = {
        "present": True,
        "explanation": "Ошибочная классификация модели",
        "citations": [
            {
                "clause_id": "1.1",
                "quote": (
                    "Университет вправе изменять условия договора "
                    "в одностороннем порядке."
                ),
            },
            {
                "clause_id": "1.2",
                "quote": ("При расторжении договора заказчик оплачивает полный месяц."),
            },
        ],
    }

    def dispatch(request):
        messages = json.loads(request.content)["messages"]
        if '"_PenaltyExtractionResponse"' in messages[0]["content"]:
            return _mock_response({"parties": []})
        if "unilateral_termination" in messages[1]["content"]:
            return _mock_response(incorrect_response)
        return _mock_response({"present": False})

    client = StructuredLLMClient(
        LLMConfig(api_key="test-key", model="test-model"),
        transport=httpx.MockTransport(dispatch),
    )
    assert analyze_risks(index, client) == []


def test_per_field_candidate_selection_does_not_starve_late_sections():
    from legal_doc_analyzer.pipeline.extractor import _select_group_candidates

    lines = ["ДОГОВОР\nООО «А» (Заказчик) и ООО «Б» (Исполнитель).\n\n1. ПРЕДМЕТ"]
    for i in range(1, 20):
        lines.append(f"1.{i}. Подробное описание услуги номер {i}.")
    lines.append("\n2. ЦЕНА\n2.1. Цена договора составляет 500 000 рублей.")
    lines.append(
        "\n10. СРОК ДЕЙСТВИЯ\n"
        "10.1. Договор вступает в силу с даты подписания и действует до 31.12.2026."
    )
    lines.append("\n11. ОТВЕТСТВЕННОСТЬ")
    for i in range(1, 20):
        lines.append(f"11.{i}. Ответственность за нарушение обязательства {i}.")
    lines.append(
        "\n12. РАСТОРЖЕНИЕ\n"
        "12.1. Заказчик вправе в одностороннем порядке отказаться от исполнения."
    )
    lines.append(
        "\n13. СПОРЫ\n13.1. Споры рассматриваются в Арбитражном суде города Москвы."
    )
    doc = parse_contract_bytes("\n".join(lines).encode("utf-8"), "long.txt")
    index = ClauseIndex(segment_contract(doc))

    g1_ids = {
        c.unique_id
        for c in _select_group_candidates(
            index, ("parties", "subject", "price", "term")
        )
    }
    assert "2.1" in g1_ids
    assert "10.1" in g1_ids

    g2_ids = {
        c.unique_id
        for c in _select_group_candidates(
            index, ("liability", "termination", "jurisdiction")
        )
    }
    assert "12.1" in g2_ids
    assert "13.1" in g2_ids

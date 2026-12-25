"""Deterministic generator for synthetic Russian validation contracts (DOCX)."""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import docx
from docx.document import Document as DocxDocument

from legal_doc_analyzer.pipeline.parser import parse_contract

__all__ = [
    "SYNTHETIC_SPECS",
    "build_synthetic_manifest_dict",
    "generate_synthetic_docx",
    "generate_synthetic_files",
]

FIXED_TIMESTAMP = datetime(2026, 1, 1, 0, 0, 0)
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class _SyntheticContractSpec:
    document_id: str
    file: str
    paragraphs: tuple[str, ...]
    table: tuple[tuple[str, ...], ...] | None
    trailing_paragraphs: tuple[str, ...]
    fields: dict[str, dict[str, Any]]
    risks: dict[str, bool | None]
    questions: tuple[dict[str, Any], ...]


SYNTHETIC_SPECS: tuple[_SyntheticContractSpec, ...] = (
    _SyntheticContractSpec(
        document_id="synth-it-services-risks",
        file="synth-it-services-risks.docx",
        paragraphs=(
            "ДОГОВОР ОКАЗАНИЯ ИТ-УСЛУГ № 101/2026",
            (
                "г. Москва, 15 января 2026 г. Общество с ограниченной "
                "ответственностью «ТехноПлатформа» (именуемое в дальнейшем "
                "«Заказчик») и ООО «КодМастер» (именуемое в дальнейшем "
                "«Исполнитель») заключили настоящий Договор о нижеследующем."
            ),
            "1. ПРЕДМЕТ ДОГОВОРА",
            (
                "1.1. Исполнитель обязуется выполнить разработку и внедрение "
                "модуля аналитики данных согласно Спецификации."
            ),
            "2. ЦЕНА И ПОРЯДОК РАСЧЁТОВ",
            (
                "2.1. Общая стоимость услуг по Договору составляет "
                "1 250 000 (один миллион двести пятьдесят тысяч) рублей, "
                "включая НДС 20%."
            ),
            (
                "2.2. Оплата производится Заказчиком в течение 15 рабочих дней "
                "после подписания акта сдачи-приёмки."
            ),
        ),
        table=(
            ("Этап", "Срок", "Стоимость"),
            ("Проектирование", "30 календарных дней", "450 000 руб."),
            ("Разработка и тестирование", "60 календарных дней", "800 000 руб."),
        ),
        trailing_paragraphs=(
            "3. СРОК ДЕЙСТВИЯ И ПРОЛОНГАЦИЯ",
            (
                "3.1. Договор вступает в силу с 15 января 2026 года и действует "
                "до 31 декабря 2026 года."
            ),
            (
                "3.2. Договор автоматически продлевается на каждый последующий "
                "календарный год на тех же условиях, если ни одна из Сторон не "
                "направит письменное уведомление о непродлении не менее чем за "
                "30 календарных дней до окончания срока."
            ),
            "4. ОТВЕТСТВЕННОСТЬ СТОРОН",
            (
                "4.1. За просрочку оплаты Заказчик уплачивает пеню в размере "
                "0,05% от просроченной суммы за каждый день просрочки, но не "
                "более 5% от общей цены Договора."
            ),
            (
                "4.2. За просрочку сдачи любого этапа Исполнитель уплачивает "
                "пеню в размере 0,5% от общей цены Договора за каждый день "
                "просрочки без ограничения максимального размера."
            ),
            "5. РАСТОРЖЕНИЕ И ПОДСУДНОСТЬ",
            (
                "5.1. Заказчик вправе в одностороннем внесудебном порядке "
                "отказаться от исполнения Договора в любое время без объяснения "
                "причин, уведомив Исполнителя за 5 рабочих дней."
            ),
            (
                "5.2. Все споры по настоящему Договору подлежат рассмотрению "
                "в Арбитражном суде города Москвы."
            ),
        ),
        fields={
            "parties": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "Преамбула",
                        "quote": "«ТехноПлатформа» (именуемое в дальнейшем «Заказчик»)",
                    }
                ],
            },
            "subject": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.1",
                        "quote": (
                            "выполнить разработку и внедрение модуля аналитики данных"
                        ),
                    }
                ],
            },
            "price": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": (
                            "1 250 000 (один миллион двести пятьдесят тысяч) рублей"
                        ),
                    }
                ],
            },
            "term": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.1",
                        "quote": "действует до 31 декабря 2026 года",
                    }
                ],
            },
            "liability": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "4.2",
                        "quote": (
                            "пеню в размере 0,5% от общей цены Договора за каждый день"
                        ),
                    }
                ],
            },
            "termination": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "5.1",
                        "quote": (
                            "в одностороннем внесудебном порядке отказаться "
                            "от исполнения Договора"
                        ),
                    }
                ],
            },
            "jurisdiction": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "5.2",
                        "quote": "Арбитражном суде города Москвы",
                    }
                ],
            },
        },
        risks={
            "unilateral_termination": True,
            "auto_renewal": True,
            "asymmetric_penalty": True,
        },
        questions=(
            {
                "question_id": "price",
                "question": "Какова общая стоимость услуг по договору?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": (
                            "1 250 000 (один миллион двести пятьдесят тысяч) рублей"
                        ),
                    }
                ],
                "answer_contains": ["1 250 000"],
            },
            {
                "question_id": "renewal",
                "question": (
                    "За сколько дней нужно уведомить об отказе от автопролонгации?"
                ),
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.2",
                        "quote": (
                            "не менее чем за 30 календарных дней до окончания срока"
                        ),
                    }
                ],
                "answer_contains": ["30"],
            },
            {
                "question_id": "executor-penalty",
                "question": "Какая ежедневная пеня установлена для Исполнителя?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "4.2",
                        "quote": "пеню в размере 0,5% от общей цены Договора",
                    }
                ],
                "answer_contains": ["0,5"],
            },
            {
                "question_id": "court",
                "question": "В каком суде рассматриваются споры?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "5.2",
                        "quote": "Арбитражном суде города Москвы",
                    }
                ],
                "answer_contains": ["Москвы"],
            },
            {
                "question_id": "currency-clause",
                "question": "Предусмотрена ли оплата договора в евро или долларах США?",
                "present": False,
                "evidence": [],
                "answer_contains": [],
            },
        ),
    ),
    _SyntheticContractSpec(
        document_id="synth-office-lease-renewal",
        file="synth-office-lease-renewal.docx",
        paragraphs=(
            "ДОГОВОР АРЕНДЫ НЕЖИЛОГО ПОМЕЩЕНИЯ № 14",
            (
                "г. Екатеринбург, 1 февраля 2026 г. АО «УралНедвижимость» "
                "(«Арендодатель») и ООО «ВекторЛогистика» («Арендатор») "
                "заключили настоящий Договор."
            ),
            "1. ПРЕДМЕТ ДОГОВОРА",
            (
                "1.1. Арендодатель передаёт во временное владение и пользование "
                "офисное помещение площадью 95 кв. м по адресу г. Екатеринбург, "
                "ул. Ленина, д. 50."
            ),
            "2. АРЕНДНАЯ ПЛАТА",
            (
                "2.1. Ежемесячная арендная плата составляет 180 000 рублей, "
                "НДС не облагается."
            ),
            "3. СРОК АРЕНДЫ И ПРОДЛЕНИЕ",
            (
                "3.1. Срок аренды составляет 11 месяцев с 1 февраля 2026 года "
                "по 31 декабря 2026 года."
            ),
            (
                "3.2. По истечении срока аренды Договор считается автоматически "
                "продлённым на тот же срок, если ни одна из Сторон не заявит "
                "письменный отказ за 60 календарных дней."
            ),
            "4. ОТВЕТСТВЕННОСТЬ И РАСТОРЖЕНИЕ",
            (
                "4.1. За просрочку внесения арендной платы Арендатор уплачивает "
                "пеню 0,1% за каждый день просрочки, но не более 10% от суммы "
                "долга."
            ),
            (
                "4.2. За просрочку передачи помещения Арендодатель уплачивает "
                "пеню 0,1% за каждый день просрочки, но не более 10% от суммы "
                "месячной арендной платы."
            ),
            (
                "4.3. Досрочное расторжение Договора допускается исключительно "
                "по соглашению Сторон либо в судебном порядке."
            ),
            "5. РАЗРЕШЕНИЕ СПОРОВ",
            (
                "5.1. Споры подлежат рассмотрению в Арбитражном суде "
                "Свердловской области."
            ),
        ),
        table=None,
        trailing_paragraphs=(),
        fields={
            "parties": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "Преамбула",
                        "quote": (
                            "АО «УралНедвижимость» («Арендодатель») и "
                            "ООО «ВекторЛогистика»"
                        ),
                    }
                ],
            },
            "subject": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.1",
                        "quote": "офисное помещение площадью 95 кв. м",
                    }
                ],
            },
            "price": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": "Ежемесячная арендная плата составляет 180 000 рублей",
                    }
                ],
            },
            "term": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.1",
                        "quote": "Срок аренды составляет 11 месяцев",
                    }
                ],
            },
            "liability": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "4.1",
                        "quote": "уплачивает пеню 0,1% за каждый день просрочки",
                    }
                ],
            },
            "termination": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "4.3",
                        "quote": (
                            "исключительно по соглашению Сторон либо в судебном порядке"
                        ),
                    }
                ],
            },
            "jurisdiction": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "5.1",
                        "quote": "Арбитражном суде Свердловской области",
                    }
                ],
            },
        },
        risks={
            "unilateral_termination": False,
            "auto_renewal": True,
            "asymmetric_penalty": False,
        },
        questions=(
            {
                "question_id": "rent",
                "question": "Каков размер ежемесячной арендной платы?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": "Ежемесячная арендная плата составляет 180 000 рублей",
                    }
                ],
                "answer_contains": ["180 000"],
            },
            {
                "question_id": "area",
                "question": "Какая площадь арендуемого помещения?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.1",
                        "quote": "офисное помещение площадью 95 кв. м",
                    }
                ],
                "answer_contains": ["95"],
            },
            {
                "question_id": "renewal-notice",
                "question": "За сколько дней нужно отказаться от продления аренды?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.2",
                        "quote": "письменный отказ за 60 календарных дней",
                    }
                ],
                "answer_contains": ["60"],
            },
            {
                "question_id": "court",
                "question": "Какой арбитражный суд рассматривает споры?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "5.1",
                        "quote": "Арбитражном суде Свердловской области",
                    }
                ],
                "answer_contains": ["Свердловской"],
            },
            {
                "question_id": "sublease",
                "question": "Разрешена ли субаренда помещения третьим лицам?",
                "present": False,
                "evidence": [],
                "answer_contains": [],
            },
        ),
    ),
    _SyntheticContractSpec(
        document_id="synth-supply-balanced",
        file="synth-supply-balanced.docx",
        paragraphs=(
            "ДОГОВОР ПОСТАВКИ ОБОРУДОВАНИЯ № 77",
            (
                "г. Казань, 10 марта 2026 г. ООО «ВолгаПром» («Поставщик») и "
                "АО «КамЗавод» («Покупатель») заключили настоящий Договор."
            ),
            "1. ПРЕДМЕТ И ЦЕНА",
            (
                "1.1. Поставщик обязуется поставить промышленные датчики "
                "температуры, а Покупатель принять и оплатить товар."
            ),
            (
                "1.2. Цена Договора составляет 640 000 рублей, включая доставку "
                "до склада Покупателя в г. Казань."
            ),
            "2. СРОК ПОСТАВКИ И ДЕЙСТВИЯ",
            (
                "2.1. Поставка осуществляется единовременно в течение 20 рабочих "
                "дней с даты подписания. Договор действует до 30 июня 2026 года "
                "и автоматическому продлению не подлежит."
            ),
            "3. ОТВЕТСТВЕННОСТЬ СТОРОН",
            (
                "3.1. За просрочку поставки Поставщик уплачивает пеню в размере "
                "0,1% от стоимости непоставленного товара за каждый день "
                "просрочки, но не более 10%."
            ),
            (
                "3.2. За просрочку оплаты Покупатель уплачивает пеню в размере "
                "0,1% от просроченной суммы за каждый день просрочки, но не "
                "более 10%."
            ),
            "4. РАСТОРЖЕНИЕ И ПОДСУДНОСТЬ",
            (
                "4.1. Расторжение Договора возможно по взаимному письменному "
                "соглашению Сторон или по решению суда."
            ),
            ("4.2. Споры разрешаются в Арбитражном суде Республики Татарстан."),
            "ПРИЛОЖЕНИЕ № 1",
            "1.1. Гарантийный срок на поставленные датчики составляет 24 месяца.",
        ),
        table=(
            ("Наименование", "Количество", "Сумма"),
            ("Датчик ДТ-200", "40 шт.", "640 000 руб."),
        ),
        trailing_paragraphs=(),
        fields={
            "parties": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "Преамбула",
                        "quote": (
                            "ООО «ВолгаПром» («Поставщик») и АО «КамЗавод» "
                            "(«Покупатель»)"
                        ),
                    }
                ],
            },
            "subject": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.1",
                        "quote": "поставить промышленные датчики температуры",
                    }
                ],
            },
            "price": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.2",
                        "quote": "Цена Договора составляет 640 000 рублей",
                    }
                ],
            },
            "term": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": "Договор действует до 30 июня 2026 года",
                    }
                ],
            },
            "liability": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.1",
                        "quote": (
                            "пеню в размере 0,1% от стоимости непоставленного товара"
                        ),
                    }
                ],
            },
            "termination": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "4.1",
                        "quote": (
                            "по взаимному письменному соглашению Сторон "
                            "или по решению суда"
                        ),
                    }
                ],
            },
            "jurisdiction": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "4.2",
                        "quote": "Арбитражном суде Республики Татарстан",
                    }
                ],
            },
        },
        risks={
            "unilateral_termination": False,
            "auto_renewal": False,
            "asymmetric_penalty": False,
        },
        questions=(
            {
                "question_id": "price",
                "question": "Какова общая цена поставки датчиков?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.2",
                        "quote": "Цена Договора составляет 640 000 рублей",
                    }
                ],
                "answer_contains": ["640 000"],
            },
            {
                "question_id": "delivery-term",
                "question": "В какой срок должна быть выполнена поставка?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": "в течение 20 рабочих дней с даты подписания",
                    }
                ],
                "answer_contains": ["20"],
            },
            {
                "question_id": "warranty",
                "question": "Каков гарантийный срок на поставленные датчики?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "Прил.1:1.1",
                        "quote": (
                            "Гарантийный срок на поставленные датчики "
                            "составляет 24 месяца"
                        ),
                    }
                ],
                "answer_contains": ["24"],
            },
            {
                "question_id": "court",
                "question": "В каком суде разрешаются споры?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "4.2",
                        "quote": "Арбитражном суде Республики Татарстан",
                    }
                ],
                "answer_contains": ["Татарстан"],
            },
            {
                "question_id": "prepayment",
                "question": "Указан ли в договоре размер предоплаты в процентах?",
                "present": False,
                "evidence": [],
                "answer_contains": [],
            },
        ),
    ),
    _SyntheticContractSpec(
        document_id="synth-consulting-asymmetric",
        file="synth-consulting-asymmetric.docx",
        paragraphs=(
            "ДОГОВОР КОНСУЛЬТАЦИОННЫХ УСЛУГ № 8",
            (
                "г. Новосибирск, 5 апреля 2026 г. ООО «СибФинанс» («Заказчик») "
                "и ИП Смирнов А.В. («Исполнитель») заключили настоящий Договор."
            ),
            "1. ПРЕДМЕТ И ВОЗНАГРАЖДЕНИЕ",
            ("1.1. Исполнитель оказывает услуги по налоговому аудиту за 2025 год."),
            (
                "1.2. Вознаграждение Исполнителя составляет 220 000 рублей и "
                "выплачивается после сдачи итогового отчёта."
            ),
            "2. СРОКИ ОКАЗАНИЯ УСЛУГ",
            "2.1. Итоговый отчёт передаётся Заказчику до 31 мая 2026 года.",
            "3. ОТВЕТСТВЕННОСТЬ И РАСТОРЖЕНИЕ",
            (
                "3.1. За нарушение срока передачи отчёта Исполнитель уплачивает "
                "Заказчику неустойку в размере 0,3% от вознаграждения за каждый "
                "день просрочки. Неустойка для Заказчика Договором не "
                "предусмотрена."
            ),
            (
                "3.2. Заказчик вправе в одностороннем порядке отказаться от "
                "Договора в любой момент без объяснения причин."
            ),
        ),
        table=None,
        trailing_paragraphs=(),
        fields={
            "parties": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "Преамбула",
                        "quote": (
                            "ООО «СибФинанс» («Заказчик») и "
                            "ИП Смирнов А.В. («Исполнитель»)"
                        ),
                    }
                ],
            },
            "subject": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.1",
                        "quote": "услуги по налоговому аудиту за 2025 год",
                    }
                ],
            },
            "price": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.2",
                        "quote": "Вознаграждение Исполнителя составляет 220 000 рублей",
                    }
                ],
            },
            "term": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": "передаётся Заказчику до 31 мая 2026 года",
                    }
                ],
            },
            "liability": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.1",
                        "quote": (
                            "неустойку в размере 0,3% от вознаграждения за каждый день"
                        ),
                    }
                ],
            },
            "termination": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.2",
                        "quote": (
                            "в одностороннем порядке отказаться от Договора "
                            "в любой момент"
                        ),
                    }
                ],
            },
            "jurisdiction": {"present": False, "evidence": []},
        },
        risks={
            "unilateral_termination": True,
            "auto_renewal": False,
            "asymmetric_penalty": True,
        },
        questions=(
            {
                "question_id": "fee",
                "question": "Каков размер вознаграждения Исполнителя?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.2",
                        "quote": "Вознаграждение Исполнителя составляет 220 000 рублей",
                    }
                ],
                "answer_contains": ["220 000"],
            },
            {
                "question_id": "deadline",
                "question": "До какой даты передаётся итоговый отчёт?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": "передаётся Заказчику до 31 мая 2026 года",
                    }
                ],
                "answer_contains": ["31 мая 2026"],
            },
            {
                "question_id": "penalty",
                "question": "Какая неустойка установлена за задержку отчёта?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.1",
                        "quote": "неустойку в размере 0,3% от вознаграждения",
                    }
                ],
                "answer_contains": ["0,3"],
            },
            {
                "question_id": "court",
                "question": "Какой конкретный суд указан в договоре для споров?",
                "present": False,
                "evidence": [],
                "answer_contains": [],
            },
            {
                "question_id": "renewal",
                "question": "Есть ли в договоре автоматическая пролонгация?",
                "present": False,
                "evidence": [],
                "answer_contains": [],
            },
        ),
    ),
    _SyntheticContractSpec(
        document_id="synth-nda-minimal",
        file="synth-nda-minimal.docx",
        paragraphs=(
            "СОГЛАШЕНИЕ О КОНФИДЕНЦИАЛЬНОСТИ № 3",
            (
                "г. Самара, 20 мая 2026 г. АО «БиоЛаб» («Раскрывающая сторона») "
                "и ООО «МедТест» («Получающая сторона») заключили настоящее "
                "Соглашение."
            ),
            "1. ПРЕДМЕТ СОГЛАШЕНИЯ",
            (
                "1.1. Стороны устанавливают режим неразглашения коммерческой "
                "тайны и технической документации, передаваемой при переговорах."
            ),
            "2. СРОК ДЕЙСТВИЯ",
            (
                "2.1. Соглашение действует 3 года с даты подписания и "
                "автоматически продлевается на каждый следующий год, если за "
                "45 дней до истечения срока не поступит письменное возражение."
            ),
            "3. ОТВЕТСТВЕННОСТЬ И СПОРЫ",
            (
                "3.1. За каждый факт разглашения конфиденциальной информации "
                "Получающая сторона уплачивает фиксированный штраф в размере "
                "500 000 рублей. Штрафные санкции для Раскрывающей стороны не "
                "установлены."
            ),
            ("3.2. Споры рассматриваются в Арбитражном суде Самарской области."),
        ),
        table=None,
        trailing_paragraphs=(),
        fields={
            "parties": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "Преамбула",
                        "quote": "АО «БиоЛаб» («Раскрывающая сторона») и ООО «МедТест»",
                    }
                ],
            },
            "subject": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "1.1",
                        "quote": (
                            "режим неразглашения коммерческой тайны и "
                            "технической документации"
                        ),
                    }
                ],
            },
            "price": {"present": False, "evidence": []},
            "term": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": "Соглашение действует 3 года с даты подписания",
                    }
                ],
            },
            "liability": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.1",
                        "quote": "фиксированный штраф в размере 500 000 рублей",
                    }
                ],
            },
            "termination": {"present": False, "evidence": []},
            "jurisdiction": {
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.2",
                        "quote": "Арбитражном суде Самарской области",
                    }
                ],
            },
        },
        risks={
            "unilateral_termination": False,
            "auto_renewal": True,
            "asymmetric_penalty": True,
        },
        questions=(
            {
                "question_id": "fine",
                "question": "Какой штраф предусмотрен за разглашение информации?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.1",
                        "quote": "фиксированный штраф в размере 500 000 рублей",
                    }
                ],
                "answer_contains": ["500 000"],
            },
            {
                "question_id": "duration",
                "question": "Сколько лет действует соглашение изначально?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "2.1",
                        "quote": "Соглашение действует 3 года с даты подписания",
                    }
                ],
                "answer_contains": ["3"],
            },
            {
                "question_id": "court",
                "question": "Какой суд рассматривает споры по соглашению?",
                "present": True,
                "evidence": [
                    {
                        "clause_id": "3.2",
                        "quote": "Арбитражном суде Самарской области",
                    }
                ],
                "answer_contains": ["Самарской"],
            },
            {
                "question_id": "price",
                "question": "Какова стоимость услуг по этому соглашению?",
                "present": False,
                "evidence": [],
                "answer_contains": [],
            },
            {
                "question_id": "unilateral",
                "question": "Описан ли порядок одностороннего отказа от соглашения?",
                "present": False,
                "evidence": [],
                "answer_contains": [],
            },
        ),
    ),
)

_SPECS_BY_ID = {spec.document_id: spec for spec in SYNTHETIC_SPECS}


def _save_deterministic_docx(document: DocxDocument, path: Path) -> bytes:
    """Write a DOCX with pinned metadata and ZIP timestamps for stable SHA256."""
    document.core_properties.author = "legal-doc-analyzer"
    document.core_properties.created = FIXED_TIMESTAMP
    document.core_properties.modified = FIXED_TIMESTAMP
    document.core_properties.last_modified_by = "legal-doc-analyzer"
    raw = io.BytesIO()
    document.save(raw)
    raw.seek(0)

    normalized = io.BytesIO()
    with (
        zipfile.ZipFile(raw, "r") as src,
        zipfile.ZipFile(normalized, "w", compression=zipfile.ZIP_STORED) as dst,
    ):
        for name in sorted(src.namelist()):
            info = zipfile.ZipInfo(filename=name, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 0
            info.external_attr = 0
            info.flag_bits = 0
            dst.writestr(info, src.read(name))
    payload = normalized.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def generate_synthetic_docx(document_id: str, output_path: Path) -> bytes:
    """Build one synthetic Russian contract DOCX from SYNTHETIC_SPECS."""
    spec = _SPECS_BY_ID.get(document_id)
    if spec is None:
        raise ValueError(f"Unknown synthetic document ID: {document_id}")
    document = docx.Document()
    for text in spec.paragraphs:
        document.add_paragraph(text)
    if spec.table:
        table = document.add_table(rows=len(spec.table), cols=len(spec.table[0]))
        for row_idx, row in enumerate(spec.table):
            for col_idx, cell_value in enumerate(row):
                table.cell(row_idx, col_idx).text = cell_value
    for text in spec.trailing_paragraphs:
        document.add_paragraph(text)
    return _save_deterministic_docx(document, output_path)


def generate_synthetic_files(data_dir: Path) -> dict[str, Path]:
    """Generate all synthetic Russian DOCX contracts into data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for spec in SYNTHETIC_SPECS:
        target = data_dir / spec.file
        generate_synthetic_docx(spec.document_id, target)
        paths[spec.document_id] = target
    return paths


def build_synthetic_manifest_dict(data_dir: Path) -> dict[str, Any]:
    """Generate synthetic DOCX files and return a verified PilotManifest dict."""
    paths = generate_synthetic_files(data_dir)
    cases: list[dict[str, Any]] = []
    for spec in SYNTHETIC_SPECS:
        file_path = paths[spec.document_id]
        file_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
        parsed = parse_contract(file_path)
        cases.append(
            {
                "document_id": spec.document_id,
                "source_page": "synthetic://legal-doc-analyzer/synthetic_data.py",
                "url": f"synthetic://{spec.document_id}",
                "file": spec.file,
                "file_sha256": file_sha,
                "text_sha256": parsed.text_sha256,
                "fields": spec.fields,
                "risks": spec.risks,
                "questions": list(spec.questions),
            }
        )
    return {
        "schema_version": 1,
        "annotation_status": "reviewed",
        "annotation_note": (
            "Синтетический контрольный набор из 5 заполненных русскоязычных "
            "договоров (DOCX с таблицами и приложением), специально покрывающий "
            "все три категории рисков (односторонний отказ, автопролонгация, "
            "несимметричная неустойка), положительные и отрицательные поля, "
            "а также 25 вопросов (18 с ответом и 7 без ответа)."
        ),
        "cases": cases,
    }

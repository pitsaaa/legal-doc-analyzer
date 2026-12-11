"""Small Streamlit interface over the existing contract analysis service."""

import hashlib
import html
import logging
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

from legal_doc_analyzer.pipeline.models import ChatAnswer, Clause, FieldCitation
from legal_doc_analyzer.pipeline.service import AnalyzedContract, ContractAnalyzer

__all__ = ["main"]

LOGGER = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_QUESTION_CHARS = 2000
SEVERITY_LABELS = {"high": "Высокий", "medium": "Средний", "low": "Низкий"}


def _show_error(exc: Exception, *, question: bool = False) -> None:
    """Show a safe error without provider bodies, keys, or document fragments."""
    LOGGER.warning(
        "%s failed (%s)", "Question" if question else "Analysis", type(exc).__name__
    )
    if isinstance(exc, httpx.TimeoutException):
        message = "Модель не ответила вовремя. Можно повторить запуск вручную."
    elif isinstance(exc, httpx.HTTPError):
        message = "Не удалось связаться с сервисом модели. Проверьте соединение."
    elif isinstance(exc, ValueError) and "No extractable text" in str(exc):
        message = "В файле не найден текст. Для сканированного PDF нужен OCR."
    elif isinstance(exc, ValueError) and "API_KEY" in str(exc):
        message = "Не настроен ключ модели. Укажите NEURAL_DEEP_API_KEY в .env."
    elif isinstance(exc, ValueError) and "LLM HTTP" in str(exc):
        message = "Сервис модели отклонил запрос. Проверьте ключ, квоту и лимиты."
    else:
        message = (
            "Не удалось получить ответ по документу. Попробуйте ещё раз."
            if question
            else "Не удалось обработать файл. Проверьте его формат и настройки модели."
        )
    st.error(message)


def _citation_buttons(citations: list[FieldCitation], key: str) -> None:
    for index, citation in enumerate(citations):
        st.caption(citation.quote)
        if st.button(f"Показать пункт {citation.clause_id}", key=f"cite:{key}:{index}"):
            st.session_state["source_clause"] = citation.unique_id
            st.session_state["source_citations"] = citations


def _highlight_clause(clause: Clause, citations: list[FieldCitation]) -> str:
    """Escape document HTML and highlight only verified quote offsets."""
    ranges = sorted(
        (citation.start - clause.start, citation.end - clause.start)
        for citation in citations
        if citation.unique_id == clause.unique_id
        and clause.start <= citation.start < citation.end <= clause.end
    )
    parts: list[str] = []
    cursor = 0
    for start, end in ranges:
        if start < cursor:
            continue
        parts.append(html.escape(clause.text[cursor:start]))
        parts.append(f"<mark>{html.escape(clause.text[start:end])}</mark>")
        cursor = end
    parts.append(html.escape(clause.text[cursor:]))
    return (
        '<div style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + "".join(parts)
        + "</div>"
    )


def _render_summary(analyzed: AnalyzedContract) -> None:
    st.subheader("Сводка")
    for key, field in analyzed.result.summary.fields.items():
        with st.expander(field.label, expanded=key in {"parties", "subject", "price"}):
            st.write(field.value if field.found else "В документе не найдено.")
            _citation_buttons(field.citations, f"field:{key}")
            if field.found and not field.citations:
                st.warning("Для этого значения не удалось подтвердить цитату.")
    st.subheader("Риски")
    if not analyzed.result.risks:
        st.info("По трём проверяемым категориям риски не найдены.")
    for index, risk in enumerate(analyzed.result.risks):
        with st.expander(risk.title, expanded=True):
            st.write(f"Уровень: {SEVERITY_LABELS[risk.severity]}")
            st.write(risk.explanation)
            if risk.legal_basis:
                st.caption("; ".join(risk.legal_basis))
            _citation_buttons(risk.citations, f"risk:{index}")


def _render_chat(analyzer: ContractAnalyzer, analyzed: AnalyzedContract) -> None:
    st.subheader("Вопросы по договору")
    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "Ваш вопрос",
            placeholder="Какой суд рассматривает споры?",
            max_chars=MAX_QUESTION_CHARS,
        )
        submitted = st.form_submit_button("Задать вопрос")
    if submitted:
        if not question.strip():
            st.warning("Введите вопрос по договору.")
        else:
            try:
                with st.spinner("Ищу ответ в договоре…"):
                    answer = analyzer.ask(question, analyzed)
                st.session_state["answers"] = [
                    *st.session_state.get("answers", []),
                    answer,
                ][-10:]
            except Exception as exc:
                _show_error(exc, question=True)
    answers: list[ChatAnswer] = st.session_state.get("answers", [])
    for index, answer in enumerate(answers):
        with st.chat_message("user"):
            st.write(answer.question)
        with st.chat_message("assistant"):
            st.write(answer.answer)
            _citation_buttons(answer.citations, f"answer:{index}")
            if answer.warnings:
                st.caption("Часть ответа или цитат не прошла проверку по тексту.")


def _render_source(analyzed: AnalyzedContract) -> None:
    st.subheader("Текст договора")
    clauses = {clause.unique_id: clause for clause in analyzed.result.clauses}
    selected = st.selectbox(
        "Пункт",
        options=list(clauses),
        key="source_clause",
        format_func=lambda key: (
            f"{clauses[key].clause_id} — {clauses[key].section_title}"
        ),
    )
    if selected:
        st.html(
            _highlight_clause(
                clauses[selected], st.session_state.get("source_citations", [])
            )
        )
    with st.expander("Полный извлечённый текст"):
        st.text(analyzed.result.document.text)


def main() -> None:
    """Render upload, summary, risk list, grounded Q&A, and source clauses."""
    load_dotenv(Path.cwd() / ".env", override=False)
    st.set_page_config(page_title="Анализатор договоров", layout="wide")
    st.title("Анализатор договоров")
    st.write("Загрузите договор, изучите условия и задайте вопрос по его тексту.")
    st.caption(
        "DOCX или PDF с текстовым слоем, до 20 МБ. "
        "Текст отправляется настроенному LLM-провайдеру. "
        "Проверяются односторонний отказ, автопролонгация и несимметричная неустойка."
    )
    uploaded = st.file_uploader(
        "Выберите договор", type=["docx", "pdf"], max_upload_size=20
    )
    data = uploaded.getvalue() if uploaded else b""
    fingerprint = (
        hashlib.sha256(uploaded.name.encode() + b"\0" + data).hexdigest()
        if uploaded and data
        else None
    )
    if fingerprint != st.session_state.get("upload_fingerprint"):
        for key in (
            "analyzed",
            "analyzer",
            "answers",
            "source_clause",
            "source_citations",
        ):
            st.session_state.pop(key, None)
        st.session_state["upload_fingerprint"] = fingerprint
    too_large = len(data) > MAX_UPLOAD_BYTES
    if too_large:
        st.error("Файл превышает 20 МБ. Выберите файл меньшего размера.")
    if st.button(
        "Проанализировать договор", type="primary", disabled=not data or too_large
    ):
        assert uploaded is not None
        try:
            analyzer = ContractAnalyzer.from_environment()
            with st.status("Обработка договора…", expanded=True) as status:
                result = analyzer.analyze_bytes(
                    data, uploaded.name, on_progress=st.write
                )
                status.update(
                    label="Договор обработан", state="complete", expanded=False
                )
            st.session_state["analyzer"] = analyzer
            st.session_state["analyzed"] = result
            for key in ("answers", "source_clause", "source_citations"):
                st.session_state.pop(key, None)
        except Exception as exc:
            _show_error(exc)
    analyzed = st.session_state.get("analyzed")
    if analyzed is None:
        st.info("Выберите файл и нажмите «Проанализировать договор».")
        return
    st.caption(f"Документ: {analyzed.result.document.filename}")
    if analyzed.result.warnings:
        st.warning(
            "При обработке есть замечания. Проверьте извлечённый текст и цитаты."
        )
        with st.expander("Замечания обработки"):
            for warning in dict.fromkeys(analyzed.result.warnings):
                st.text(warning)
    st.download_button(
        "Скачать результат JSON",
        analyzed.result.model_dump_json(indent=2),
        file_name="analysis.json",
        mime="application/json",
        on_click="ignore",
    )
    left, right = st.columns(2)
    with left:
        _render_summary(analyzed)
        _render_chat(st.session_state["analyzer"], analyzed)
    with right:
        _render_source(analyzed)


if __name__ == "__main__":
    main()

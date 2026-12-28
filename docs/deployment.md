# Деплой в Streamlit Community Cloud

Для развёртывания в [Streamlit Community Cloud](https://share.streamlit.io/)
в корне репозитория подготовлены `streamlit_app.py`, `requirements.txt` и
`.streamlit/config.toml`:

1. Войдите через GitHub на `share.streamlit.io` и нажмите **New app**.
2. Выберите репозиторий, ветку `main` и главный файл `streamlit_app.py`.
3. В **Advanced settings → Secrets** вставьте настройки модели (в формате TOML):

```toml
NEURAL_DEEP_API_KEY = "ваш_ключ"
LLM_MODEL = "qwen3.6-35b-a3b"
LLM_BASE_URL = "https://api.neuraldeep.ru/v1"
EMBEDDING_BACKEND = "lexical"
```

4. Нажмите **Deploy**. Приложение читает настройки из переменных окружения.
5. Откройте ссылку в приватном окне и проверьте доступ для демонстрации.

Точка входа [streamlit_app.py](../streamlit_app.py) запускает тот же интерфейс,
что и локальная команда из [README](../README.md). При изменении зависимостей
сверяйте `requirements.txt` с `pyproject.toml`.

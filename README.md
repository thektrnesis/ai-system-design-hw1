# Поиск по разделам документации PostgreSQL

Проект сравнивает плоский и структурный векторный поиск по документации PostgreSQL. Оба метода возвращают по 10 уникальных разделов на запрос. Метрики оценки — Hit@5 и MRR@10.

[Отчёт об эксперименте](results/REPORT.md)

## Корпус

В [корпус](data/pg17/) входят 34 HTML-страницы англоязычной документации PostgreSQL 17.11, объединяющие 117 разделов. Источники — главы [4. SQL Syntax](https://www.postgresql.org/docs/17/sql-syntax.html), [5. Data Definition](https://www.postgresql.org/docs/17/ddl.html), [6. Data Manipulation](https://www.postgresql.org/docs/17/dml.html) и [7. Queries](https://www.postgresql.org/docs/17/queries.html). [Лицензия PostgreSQL](data/pg17/COPYRIGHT).

[Набор запросов](data/questions.json) содержит 30 вопросов на русском языке с эталонными `section_id`. В выборке 10 локальных вопросов, 10 иерархических и 10 вопросов с перекрёстными ссылками.

## Реализация

Оба метода используют [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), окна до 192 токенов с перекрытием 32 токена и косинусное сходство. Исходная оценка раздела равна максимальному сходству запроса с его фрагментами.

- **Плоский поиск** (`baseline`) обрабатывает весь корпус как единый текст. Фрагмент на границе разделов учитывается в каждом из них.
- **Структурный поиск** (`structure`) формирует фрагменты внутри разделов и корректирует оценки родителей по результатам поиска в подразделах. [Правило агрегации](results/REPORT.md#агрегация-по-дереву).

## Запуск

Требуется Python 3.11. Команды выполняются из корня проекта.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r src/requirements.txt
python src/main.py --replay
```

`--replay` запускает поиск и оценку по готовому индексу. Для пересборки индекса из HTML выполните `python src/main.py`. При первой сборке потребуются `curl` и доступ к Hugging Face для загрузки модели и токенизатора (около 464 МиБ).

Оба режима перезаписывают [метрики](results/metrics.csv) и [выдачу по запросам](results/rankings.jsonl).

## Структура репозитория

| Путь | Назначение |
|---|---|
| [src/main.py](src/main.py) | Запуск эксперимента, чтение и запись индекса |
| [src/corpus.py](src/corpus.py) | Разбор HTML, восстановление дерева и проверка разметки |
| [src/embedding.py](src/embedding.py) | Нарезка текста и вычисление векторов |
| [src/search.py](src/search.py) | Ранжирование разделов и агрегация по дереву |
| [src/evaluate.py](src/evaluate.py) | Сравнение векторов и расчёт метрик |
| [src/requirements.txt](src/requirements.txt) | Версии зависимостей |
| [data/](data/) | Исходные страницы, вопросы и эталоны |
| [index/](index/) | Фрагменты, векторы, параметры и контрольные суммы |
| [results/](results/) | Метрики, выдача и отчёт об эксперименте |

"""Тесты ядра компаньона. Запуск из корня проекта: python -m pytest scripts/test_companion.py -v

Сеть и тяжёлые зависимости (qdrant, sentence-transformers) не нужны — облако подменяется заглушкой."""
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import companion as companion_module
from modules.companion import (
    CompanionCore, format_now, humanize_ago, parse_json_object, parse_reply, part_of_day, plural, stems,
)


@pytest.fixture()
def core(tmp_path):
    instance = CompanionCore({"enabled": True, "db_path": str(tmp_path / "c.db"), "recent_turns": 3,
                              "facts_every_turns": 2, "summary_every_turns": 3, "max_recall": 2})
    yield instance
    instance.wait_idle()


# === Время ===

def test_format_now_is_russian_and_exact():
    now = datetime(2026, 12, 9, 23, 41, tzinfo=timezone.utc)  # среда
    assert format_now(now) == "среда, 9 декабря 2026 года, 23:41 — поздний вечер"


@pytest.mark.parametrize("hour,expected", [(5, "утро"), (12, "день"), (19, "вечер"), (23, "поздний вечер"),
                                           (0, "поздний вечер"), (3, "глубокая ночь")])
def test_part_of_day(hour, expected):
    assert part_of_day(hour) == expected


@pytest.mark.parametrize("seconds,expected", [
    (10, "только что"), (5 * 60, "5 минут назад"), (3 * 3600, "3 часа назад"), (21 * 3600, "21 час назад"),
    (30 * 3600, "вчера"), (3 * 86400, "3 дня назад"), (14 * 86400, "2 недели назад"), (65 * 86400, "2 месяца назад"),
])
def test_humanize_ago(seconds, expected):
    assert humanize_ago(seconds) == expected


def test_plural_teens():
    assert [plural(n, "час", "часа", "часов") for n in (1, 2, 5, 11, 12, 21, 22, 25)] == \
           ["час", "часа", "часов", "часов", "часов", "час", "часа", "часов"]


# === Разбор ответа модели ===

def test_parse_reply_strips_think_markup_and_reads_emotion():
    raw = "<think>надо ответить тепло</think>\n[playful] **Привет**, друг 🦉 *(машет крылом)* Как ты?"
    text, emotion = parse_reply(raw)
    assert emotion == "playful"
    assert text == "Привет, друг Как ты?"


def test_parse_reply_unknown_tag_dropped_and_name_prefix_removed():
    text, emotion = parse_reply("[wild] Сорен: Ну здравствуй.")
    assert (text, emotion) == ("Ну здравствуй.", None)


def test_parse_reply_unclosed_think_gives_empty():
    assert parse_reply("<think>рассуждаю и рассуждаю без конца")[0] == ""


def test_parse_reply_limits_length_on_sentence_boundary():
    text, _ = parse_reply("Раз. " * 200, max_chars=50)
    assert len(text) <= 50 and text.endswith(".")


def test_parse_json_object_tolerates_fences():
    assert parse_json_object('```json\n{"add": [], "remove": [1]}\n```') == {"add": [], "remove": [1]}
    assert parse_json_object("не json") is None


def test_stems_drop_stopwords_and_cut():
    assert stems("Расскажи про программирование сегодня") == ["прогр"]


# === Память ===

def test_prompt_has_time_facts_history_and_format(core):
    core.add_fact("user", "Собеседника зовут Никита")
    core.add_fact("self", "Сорен любит слушать дождь на ветках")
    core.record_turn("привет", "Привет!", "greeting")

    messages = core.build_messages("как дела?", vision_context="человек за столом")
    system = messages[0]["content"]

    assert messages[0]["role"] == "system" and messages[-1] == {"role": "user", "content": "как дела?"}
    assert "Сейчас:" in system and "Разговор идёт без перерыва" in system
    assert "Собеседника зовут Никита" in system and "слушать дождь" in system
    assert "человек за столом" in system and "[calm]" in system
    assert [m["role"] for m in messages[1:-1]] == ["user", "assistant"]


def test_first_conversation_note_when_no_history(core):
    assert "самый первый разговор" in core.build_messages("привет")[0]["content"]


def test_memory_survives_restart(tmp_path):
    cfg = {"enabled": True, "db_path": str(tmp_path / "c.db")}
    first = CompanionCore(cfg)
    first.add_fact("user", "Собеседник учится на веб-разработчика")
    first.record_turn("привет", "Здравствуй!", "greeting")

    second = CompanionCore(cfg)
    messages = second.build_messages("что помнишь?")
    assert "веб-разработчика" in messages[0]["content"]
    assert messages[1]["content"] == "привет"


def test_long_gap_adds_greeting_hint(core):
    core.record_turn("привет", "Здравствуй!", "greeting")
    core._db().execute("UPDATE messages SET ts = ts - 7 * 3600")
    system = core.build_messages("я вернулся")[0]["content"]
    assert "7 часов назад" in system and "новый" in system


def test_reset_context_keeps_facts_but_clears_recent_window(core):
    core.add_fact("user", "Собеседник любит чай")
    core.record_turn("привет", "Здравствуй!", "greeting")
    core.reset_context()
    messages = core.build_messages("а теперь?")
    assert len(messages) == 2 and "любит чай" in messages[0]["content"]


def test_recall_finds_old_exchange_outside_recent_window(core):
    core.record_turn("Я собираюсь на экзамен по программированию", "Удачи, всё получится!", "calm")
    for i in range(4):  # вытесняем из окна recent_turns=3
        core.record_turn(f"болтаем о погоде номер {i}", "Да, погода такая.", "calm")
    system = core.build_messages("помнишь про экзамен?")[0]["content"]
    assert "из прошлых разговоров" in system and "экзамен по программированию" in system


def test_disabled_core_does_not_record(tmp_path):
    off = CompanionCore({"enabled": False, "db_path": str(tmp_path / "off.db")})
    off.record_turn("привет", "привет")
    assert not (tmp_path / "off.db").exists()


# === Фоновое обслуживание ===

def test_urgent_phrase_extracts_facts_in_background(core):
    seen = {}

    def fake_llm(messages, max_tokens):
        seen["transcript"] = messages[-1]["content"]
        return '{"add": [{"scope": "user", "text": "Собеседника зовут Никита"}, {"scope": "bad", "text": "x"}], "remove": []}'

    core.record_turn("Запомни, меня зовут Никита", "Запомнил, Никита!", "calm", llm_call=fake_llm)
    core.wait_idle()

    assert [f["text"] for f in core.list_facts("user")] == ["Собеседника зовут Никита"]
    assert "Собеседник: Запомни" in seen["transcript"]
    assert core._db().execute("SELECT COUNT(*) FROM messages WHERE extracted = 0").fetchone()[0] == 0


def test_extraction_can_remove_fact_by_id(core):
    core.add_fact("user", "Собеседник живёт в Сочи")
    fact_id = core.list_facts()[0]["id"]
    llm = lambda messages, max_tokens: json.dumps({"add": [], "remove": [fact_id]})
    core.record_turn("Забудь, где я живу", "Хорошо, забыл.", "calm", llm_call=llm)
    core.wait_idle()
    assert core.list_facts() == []


def test_broken_json_is_retried_then_skipped(core):
    llm = lambda messages, max_tokens: "не json"
    for _ in range(3):
        core.record_turn("Запомни это пожалуйста", "Запомнил.", "calm", llm_call=llm)
        core.wait_idle()
    assert core.list_facts() == []
    assert core._extract_failures == 0  # после 3 сбоев кусок диалога пропущен, а не завис навсегда


def test_old_messages_are_summarized_and_shown(core):
    answers = iter(['{"add": [], "remove": []}'] * 20)

    def fake_llm(messages, max_tokens):
        if "Сожми диалог" in messages[0]["content"]:
            return "Обсуждали проект с совой и планы на неделю."
        return next(answers)

    for i in range(10):
        core.record_turn(f"реплика {i}", f"ответ {i}", "calm", llm_call=fake_llm)
        core.wait_idle()

    assert core.stats()["summaries"] >= 1
    system = core.build_messages("ну что")[0]["content"]
    assert "Итоги прошлых разговоров" in system and "проект с совой" in system


# === Облачный движок (без сети) ===

@pytest.fixture()
def llm_module(monkeypatch):
    for name in ("qdrant_client", "sentence_transformers"):
        stub = types.ModuleType(name)
        stub.QdrantClient = object
        stub.SentenceTransformer = object
        monkeypatch.setitem(sys.modules, name, stub)
    sys.modules.pop("modules.qdrant_singleton", None)
    sys.modules.pop("modules.llm", None)
    import modules.llm as llm
    yield llm
    sys.modules.pop("modules.llm", None)
    sys.modules.pop("modules.qdrant_singleton", None)


@pytest.fixture()
def engine(llm_module, core, monkeypatch):
    monkeypatch.setattr(llm_module, "companion", core)
    monkeypatch.setattr(llm_module, "CLOUD_API_KEY", "test-key")
    instance = llm_module.CloudLLMEngine.__new__(llm_module.CloudLLMEngine)
    instance.api_key, instance.model, instance.base_url = "test-key", "test-model", "http://x/chat/completions"
    instance.conversation_history, instance.keyword_rag, instance.vector_rag = [], None, None
    instance.emotion_keywords = {"calm": [], "playful": [], "sleepy": []}
    return instance


def test_engine_companion_turn_records_and_returns_emotion(engine, core):
    engine._request_completion = lambda messages, max_tokens=256, temperature=None: ("[playful] Здравствуй, друг!", None)
    result = engine.generate("привет")
    assert result == {"text": "Здравствуй, друг!", "action": None, "emotion": "playful"}
    assert core.stats()["messages"] == 2


def test_engine_retries_ai_style_answer_once(engine):
    replies = iter(["[calm] Как языковая модель, я не имею чувств.", "[calm] Рад тебя слышать."])
    seen = []

    def fake(messages, max_tokens=256, temperature=None):
        seen.append(messages[-1]["content"])
        return next(replies), None

    engine._request_completion = fake
    result = engine.generate("ты рад?")
    assert result["text"] == "Рад тебя слышать."
    assert "без фраз ИИ-ассистента" in seen[1] and "без фраз" not in seen[0]


def test_engine_error_returns_graceful_phrase_and_error_flag(engine, core):
    engine._request_completion = lambda messages, max_tokens=256, temperature=None: (None, "HTTP 503")
    result = engine.generate("привет")
    assert result["error"] == "HTTP 503" and result["emotion"] == "calm"
    assert core.stats()["messages"] == 0  # неудачный обмен в память не попадает


def test_request_completion_retries_on_5xx_then_succeeds(llm_module, monkeypatch):
    import requests

    class Resp:
        def __init__(self, code, body=None):
            self.status_code, self._body, self.text = code, body or {}, ""

        def json(self):
            return self._body

    calls = iter([Resp(503), requests.Timeout("slow"), Resp(200, {"choices": [{"message": {"content": " ок "}}]})])

    def fake_post(*args, **kwargs):
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    engine = llm_module.CloudLLMEngine.__new__(llm_module.CloudLLMEngine)
    engine.api_key, engine.model, engine.base_url = "k", "m", "http://x"
    assert engine._request_completion([{"role": "user", "content": "hi"}]) == ("ок", None)


def test_non_retryable_error_stops_immediately(llm_module, monkeypatch):
    import requests

    class Resp:
        status_code, text = 401, ""

        def json(self):
            return {"error": {"message": "bad key"}}

    attempts = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: attempts.append(1) or Resp())
    engine = llm_module.CloudLLMEngine.__new__(llm_module.CloudLLMEngine)
    engine.api_key, engine.model, engine.base_url = "k", "m", "http://x"
    assert engine._request_completion([{"role": "user", "content": "hi"}]) == (None, "bad key")
    assert len(attempts) == 1


# === Конфиг ===

def test_conversational_quick_answer_ids_exist_in_dictionary():
    from config.settings import QUICK_ANSWERS_COMPANION_IDS
    ids = {item["id"] for item in json.loads((Path(__file__).resolve().parent.parent /
                                              "character" / "quick_answers.json").read_text(encoding="utf-8"))}
    assert QUICK_ANSWERS_COMPANION_IDS <= ids
    assert not {"wave_hello", "nod_yes", "shake_no"} & QUICK_ANSWERS_COMPANION_IDS  # движения остаются мгновенными


def test_persona_template_builds_with_canon():
    persona = companion_module.CompanionCore({"enabled": True})._persona()
    assert "{canon}" not in persona and "Ноктус" in persona and "ЗАПРЕТЫ" not in persona


# === Запасная локальная модель ===

def test_trim_unfinished_and_pick_emotion():
    assert companion_module.trim_unfinished("Привет, друг. Как твой день? Я вот думал про") == "Привет, друг. Как твой день?"
    assert companion_module.trim_unfinished("Без точек вообще") == "Без точек вообще"
    assert companion_module.pick_emotion("playful", "calm") == "playful"
    assert companion_module.pick_emotion(None, "sad") == "calm"
    assert companion_module.pick_emotion("wild", "sleepy", ["calm", "sleepy"]) == "sleepy"


def test_local_profile_moves_volatile_context_into_user_message(core):
    core.add_fact("user", "Собеседника зовут Никита")
    core.record_turn("привет", "Здравствуй!", "greeting")
    messages = core.build_messages("как дела?", vision_context="человек за столом", profile="local")
    system, user = messages[0]["content"], messages[-1]["content"]

    assert "Собеседника зовут Никита" in system
    assert "Сейчас:" not in system and "человек за столом" not in system  # меняющееся — не в system
    assert user.startswith("[Справка]") and "Сейчас:" in user and "человек за столом" in user
    assert user.endswith("как дела?")


def test_local_system_prompt_is_stable_between_turns_for_kv_cache(core):
    core.add_fact("user", "Собеседник любит чай")
    core.record_turn("привет", "Здравствуй!", "greeting")
    first = core.build_messages("расскажи про сов", profile="local")
    core.record_turn("расскажи про сов", "Совы тихо летают.", "calm")
    second = core.build_messages("а про филинов?", vision_context="камера видит лампу", profile="local")

    assert first[0] == second[0]                              # system идентичен -> KV-кэш переиспользуется
    assert [m["content"] for m in second[1:3]] == ["привет", "Здравствуй!"]  # старая история — тот же префикс


def test_local_profile_is_much_smaller_than_cloud(core):
    core.set_lore_search(lambda query, k: ["Длинный фрагмент канона. " * 30] * k)
    cloud = sum(len(m["content"]) for m in core.build_messages("расскажи про Гильфи", profile="cloud"))
    local = sum(len(m["content"]) for m in core.build_messages("расскажи про Гильфи", profile="local"))
    assert local < cloud * 0.6
    persona = core._persona(core.profile("local"))
    assert "Примеры манеры" in persona and "РОЛЬ" in persona and "ВНЕШНОСТЬ" not in persona


def test_build_fitted_degrades_until_prompt_fits(core):
    core.set_lore_search(lambda query, k: ["Фрагмент канона о Гильфи. " * 20] * k)
    for i in range(4):
        core.record_turn(f"реплика номер {i} про сов", f"ответ {i} про сов", "calm")
    count = lambda messages: sum(len(m["content"]) for m in messages) // 3

    roomy, roomy_profile = core.build_fitted("расскажи про сов", "", None, count, budget=10_000)
    tight, tight_profile = core.build_fitted("расскажи про сов", "", None, count, budget=count(roomy) - 1)
    assert roomy_profile.name == "local" and tight_profile.name in ("local_tight", "local_min")
    assert count(tight) < count(roomy)

    _, last_resort = core.build_fitted("расскажи про сов", "", None, count, budget=1)
    assert last_resort.name == "local_min"


class FakeLlama:
    def __init__(self, reply="[playful] Привет, друг!", finish="stop"):
        self.reply, self.finish, self.calls = reply, finish, []

    def tokenize(self, data, add_bos=False):
        return [0] * (len(data) // 4 + 1)

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self.reply}, "finish_reason": self.finish}]}


@pytest.fixture()
def local_engine(llm_module, core, monkeypatch):
    import threading
    monkeypatch.setattr(llm_module, "companion", core)
    monkeypatch.setattr(llm_module, "LLM_LOCAL_COMPANION", {"temperature": 0.7, "repeat_penalty": 1.08})
    engine = llm_module.LocalLLMEngine.__new__(llm_module.LocalLLMEngine)
    engine.model, engine._lock = FakeLlama(), threading.Lock()
    engine.conversation_history, engine.keyword_rag, engine.vector_rag = [], None, None
    engine.emotion_keywords = {"calm": [], "playful": [], "sleepy": []}
    return engine


def test_local_engine_companion_turn_uses_local_profile_and_records_once(local_engine, core):
    result = local_engine.generate("привет")
    call = local_engine.model.calls[0]

    assert result == {"text": "Привет, друг!", "action": None, "emotion": "playful"}
    assert call["max_tokens"] == core.profile("local").max_reply_tokens
    assert call["temperature"] == 0.7 and call["repeat_penalty"] == 1.08
    assert "<|im_end|>" in call["stop"]
    assert call["messages"][-1]["content"].startswith("[Справка]")
    assert core.stats()["messages"] == 2


def test_local_engine_trims_reply_cut_by_token_limit(local_engine):
    local_engine.model = FakeLlama(reply="[calm] Конечно, расскажу. Так вот, однажды я летел над", finish="length")
    assert local_engine.generate("расскажи")["text"] == "Конечно, расскажу."


def test_local_engine_never_runs_memory_maintenance(local_engine, core):
    local_engine.generate("Запомни, меня зовут Никита")
    core.wait_idle()
    assert core.list_facts() == [] and len(local_engine.model.calls) == 1  # только ответ, без вызова извлечения


def test_local_engine_empty_reply_is_reported(local_engine, core):
    local_engine.model = FakeLlama(reply="<think>ничего</think>")
    result = local_engine.generate("привет")
    assert result["error"] == "empty local reply" and core.stats()["messages"] == 0


# --- Переключение облако -> локальная ---

class FakeCloud:
    def __init__(self, results):
        self.results, self.calls = list(results), 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        return self.results.pop(0)


class FakeLocal:
    def __init__(self):
        self.model, self.calls = object(), 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        return {"text": "локально", "action": None, "emotion": "calm"}


@pytest.fixture()
def failover_engine(llm_module, core, monkeypatch):
    import threading
    monkeypatch.setattr(llm_module, "companion", core)
    monkeypatch.setattr(llm_module, "local_fallback_available", lambda: True)
    monkeypatch.setattr(llm_module, "LLM_FAILOVER", {"cooldown_sec": 45})
    engine = llm_module.LLMEngine.__new__(llm_module.LLMEngine)
    engine.mode, engine.memory, engine._cloud_down_until = "cloud", None, 0.0
    engine._local_lock = threading.Lock()
    engine.local_engine = FakeLocal()
    return engine


CLOUD_OK = {"text": "облако", "action": None, "emotion": "calm"}
CLOUD_FAIL = {"text": "ошибка", "action": None, "emotion": "calm", "error": "network: down"}


def test_failover_breaker_skips_dead_cloud_until_cooldown_ends(failover_engine):
    engine = failover_engine
    engine.cloud_engine = FakeCloud([CLOUD_FAIL, CLOUD_OK])

    assert engine.generate("раз")["text"] == "локально"
    assert engine.generate("два")["text"] == "локально"
    assert engine.cloud_engine.calls == 1 and engine.local_engine.calls == 2  # облако не дёргали на второй реплике

    engine._cloud_down_until = 0.0  # пауза истекла
    assert engine.generate("три")["text"] == "облако"
    assert engine.cloud_engine.calls == 2 and engine._cloud_down_until == 0.0


def test_failover_tries_cloud_anyway_if_local_model_not_loaded(failover_engine):
    engine = failover_engine
    engine.local_engine.model = None
    engine.cloud_engine = FakeCloud([CLOUD_FAIL, CLOUD_OK])
    engine.generate("раз")                      # облако упало, локальной нет -> отдаём ошибку облака
    assert engine.generate("два")["text"] == "облако"  # пауза не мешает, если локальная не загружена


def test_failover_turn_is_recorded_exactly_once(failover_engine, llm_module, core, monkeypatch):
    import threading
    engine = failover_engine
    engine.cloud_engine = FakeCloud([CLOUD_FAIL])
    real_local = llm_module.LocalLLMEngine.__new__(llm_module.LocalLLMEngine)
    real_local.model, real_local._lock = FakeLlama(reply="[calm] Я тут."), threading.Lock()
    real_local.conversation_history, real_local.keyword_rag, real_local.vector_rag = [], None, None
    real_local.emotion_keywords = {"calm": [], "playful": []}
    engine.local_engine = real_local

    assert engine.generate("ты тут?")["text"] == "Я тут."
    assert core.stats()["messages"] == 2  # раньше запись делали и движок, и обёртка — теперь только движок


def test_cloud_fast_fail_only_when_local_model_exists(llm_module, monkeypatch):
    import requests
    seen = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: seen.append(k["timeout"]) or (_ for _ in ()).throw(requests.Timeout("x")))
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm_module, "LLM_FAILOVER", {"cloud_timeout_sec": 10, "cloud_retries": 1})
    monkeypatch.setattr(llm_module, "CLOUD_TIMEOUT_SEC", 30)
    monkeypatch.setattr(llm_module, "CLOUD_RETRIES", 2)
    engine = llm_module.CloudLLMEngine.__new__(llm_module.CloudLLMEngine)
    engine.api_key, engine.model, engine.base_url = "k", "m", "http://x"
    messages = [{"role": "user", "content": "hi"}]

    monkeypatch.setattr(llm_module, "local_fallback_available", lambda: True)
    engine._request_completion(messages)
    assert seen == [10, 10]                       # быстрый отказ: 1 повтор, таймаут 10 с

    seen.clear()
    engine._request_completion(messages, fast_fail=False)  # фоновая память ждёт полный таймаут
    assert seen == [30, 30, 30]

    seen.clear()
    monkeypatch.setattr(llm_module, "local_fallback_available", lambda: False)
    engine._request_completion(messages)
    assert seen == [30, 30, 30]                   # запасной модели нет — терпеливо ждём облако

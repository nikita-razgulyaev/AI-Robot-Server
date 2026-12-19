"""Ядро ИИ-компаньона Сорена: постоянная память, знание времени, сборка промпта.

Что делает:
  * хранит ВСЕ реплики в SQLite (memory/companion.db) — переживает перезапуск сервера;
  * в фоне (не задерживая ответ) вынимает из диалога долговременные факты:
      user   — о собеседнике,
      self   — что Сорен рассказал/придумал о себе (чтобы не противоречить себе),
      shared — общие шутки, договорённости;
  * в фоне же сжимает старые реплики в короткие «итоги разговоров»;
  * на каждый запрос собирает system-промпт: персона + канон + текущее время ПК +
    факты + итоги + похожие моменты из прошлого + то, что видит камера;
  * чистит ответ модели (<think>, markdown, эмодзи, ремарки, метка эмоции).

Модуль не импортирует llm.py (иначе циклический импорт): HTTP-вызов модели и поиск по
канону передаются снаружи (llm_call / set_lore_search).
"""
import json
import logging
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from config.settings import BASE_DIR, CHARACTER_DIR, COMPANION_CONFIG

logger = logging.getLogger(__name__)

# (messages, max_tokens) -> текст ответа модели или "" при ошибке
LlmCall = Callable[[List[Dict], int], str]

DEFAULT_EMOTIONS = ["calm", "curious", "greeting", "sleepy", "alert", "playful", "shy", "proud", "displeased"]
VALID_SCOPES = ("user", "self", "shared")
CANON_SECTIONS = ("РОЛЬ", "ВНЕШНОСТЬ", "КЛЮЧЕВЫЕ ТРИГГЕРЫ")
# Сколько канона класть в промпт: полный (облако), только роль (локальная 7B), без канона
CANON_BY_MODE = {"full": CANON_SECTIONS, "role": ("РОЛЬ",), "none": ()}

WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня",
          "июля", "августа", "сентября", "октября", "ноября", "декабря"]

# «Запомни / забудь / меня зовут…» — повод не ждать N реплик, а вынуть факты сразу.
URGENT_MEMORY_RE = re.compile(r"запомни|забудь|не забывай|меня зовут|мо[ёе] имя|зови меня|не называй меня", re.I)

STOPWORDS = {
    "это", "этот", "эта", "эти", "того", "тоже", "очень", "просто", "когда", "тогда", "потом",
    "сейчас", "сегодня", "вообще", "ничего", "что-то", "какой", "какая", "какие", "такой",
    "меня", "тебя", "тебе", "мне", "себя", "если", "чтобы", "потому", "почему", "только",
    "есть", "было", "быть", "будет", "дела", "дело", "можно", "надо", "нужно", "давай",
    "сорен", "расскажи", "скажи", "хочу", "может", "ещё", "еще", "всё", "все", "они", "она", "оно",
}

AI_LEAK_RE = re.compile(
    r"как (?:языков\w+ модел\w+|ии\b|искусственн\w+ интеллект\w*|ai\b)"
    r"|у меня нет (?:чувств|эмоций|личного опыта|тела)"
    r"|я (?:всего лишь|просто|лишь) (?:программа|бот|ии|нейросеть|модель)"
    r"|не могу (?:испытывать|чувствовать) (?:эмоци|чувств)",
    re.I,
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.S | re.I)
_EMOTION_TAG_RE = re.compile(r"^\s*\[([A-Za-z_]{3,20})\]\s*")
_PREFIX_RE = re.compile(r"^\s*(?:Сорен|Soren|Assistant|AI)\s*:\s*", re.I)
_STAGE_RE = re.compile(r"\*[^*\n]{0,80}\*")
_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
_MARKDOWN_RE = re.compile(r"(\*\*|__|`+|^#+\s*|^\s*[-•]\s+)", re.M)


# === Время ===

def plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(n) % 100
    if 11 <= n <= 14:
        return many
    last = n % 10
    if last == 1:
        return one
    if 2 <= last <= 4:
        return few
    return many


def humanize_ago(seconds: float) -> str:
    """«3 часа назад», «вчера», «2 недели назад» — на русском, без точных минут для давних событий"""
    seconds = max(0, int(seconds))
    if seconds < 90:
        return "только что"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} {plural(minutes, 'минуту', 'минуты', 'минут')} назад"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} {plural(hours, 'час', 'часа', 'часов')} назад"
    days = hours // 24
    if days == 1:
        return "вчера"
    if days < 7:
        return f"{days} {plural(days, 'день', 'дня', 'дней')} назад"
    if days < 30:
        weeks = days // 7
        return f"{weeks} {plural(weeks, 'неделю', 'недели', 'недель')} назад"
    months = days // 30
    return f"{months} {plural(months, 'месяц', 'месяца', 'месяцев')} назад"


def part_of_day(hour: int) -> str:
    if 5 <= hour < 11:
        return "утро"
    if 11 <= hour < 17:
        return "день"
    if 17 <= hour < 22:
        return "вечер"
    if hour >= 22 or hour < 1:
        return "поздний вечер"
    return "глубокая ночь"


def now_local(tz_name: str = "") -> datetime:
    """Текущее время ПК (или заданного пояса). Невалидный пояс -> часовой пояс системы"""
    if tz_name:
        try:
            return datetime.now(ZoneInfo(tz_name))
        except Exception as e:
            logger.warning(f"Companion: неизвестный часовой пояс '{tz_name}' ({e}) — беру системный")
    return datetime.now().astimezone()


def format_now(now: datetime) -> str:
    return (f"{WEEKDAYS[now.weekday()]}, {now.day} {MONTHS[now.month - 1]} {now.year} года, "
            f"{now:%H:%M} — {part_of_day(now.hour)}")


# === Текст ===

def stems(text: str) -> List[str]:
    """Грубые основы слов (первые 5 букв) для поиска без морфологии — достаточно для русского"""
    result = []
    for word in re.findall(r"[а-яёa-z0-9]{4,}", text.lower()):
        if word in STOPWORDS:
            continue
        stem = word[:5]
        if stem not in result:
            result.append(stem)
    return result[:8]


def normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def limit_length(text: str, max_chars: int) -> str:
    """Режет по границе предложения — длинный ответ дорог для облачного TTS и звучит как лекция"""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"), cut.rfind("…"))
    if end >= max_chars * 0.5:
        return cut[:end + 1]
    return cut[:cut.rfind(" ")].rstrip(",;:") + "…" if " " in cut else cut


def trim_unfinished(text: str) -> str:
    """Ответ оборвался по лимиту токенов — убираем недосказанный хвост после последнего законченного предложения"""
    end = max(text.rfind(ch) for ch in ".!?…")
    return text[:end + 1] if end >= 0 else text


def pick_emotion(tag: Optional[str], detected: Optional[str], emotions: Optional[List[str]] = None) -> str:
    """Метка модели, иначе эмоция по ключевым словам, иначе calm — всегда из набора, для которого есть поза"""
    allowed = emotions or DEFAULT_EMOTIONS
    for candidate in (tag, detected):
        if candidate in allowed:
            return candidate
    return "calm"


def parse_reply(raw: str, emotions: Optional[List[str]] = None, max_chars: int = 420) -> Tuple[str, Optional[str]]:
    """Сырой ответ модели -> (чистый текст для озвучки, эмоция из метки [calm] или None)"""
    allowed = emotions or DEFAULT_EMOTIONS
    text = _THINK_RE.sub("", raw or "")
    text = _THINK_OPEN_RE.sub("", text).strip()

    emotion = None
    for _ in range(2):  # метка может стоять до и после «Сорен:»
        tag = _EMOTION_TAG_RE.match(text)
        if tag:
            if tag.group(1).lower() in allowed:
                emotion = tag.group(1).lower()
            text = text[tag.end():]
        text = _PREFIX_RE.sub("", text)

    text = _STAGE_RE.sub("", text)
    text = _EMOJI_RE.sub("", text)
    text = _MARKDOWN_RE.sub("", text)
    text = " ".join(text.split())
    if len(text) > 1 and text[0] in "«\"" and text[-1] in "»\"":
        text = text[1:-1].strip()
    return limit_length(text, max_chars), emotion


def parse_json_object(text: str) -> Optional[dict]:
    """Достаёт первый JSON-объект из ответа модели (она может обернуть его в ```json или пояснения)"""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


# === Промпты фоновых задач ===

EXTRACT_PROMPT = """Ты — модуль памяти ИИ-компаньона. Из диалога выбери ДОЛГОВРЕМЕННЫЕ факты.

scope:
- "user" — о собеседнике: имя, возраст, учёба/работа, увлечения, проекты, вкусы, планы, люди вокруг, важные события, как он просит с ним говорить;
- "self" — то, что Сорен рассказал или придумал О СЕБЕ в разговоре (привычки, вкусы, воспоминания), чтобы потом не противоречить себе;
- "shared" — общие шутки, прозвища, договорённости, ритуалы.

Не записывай: приветствия, мимолётное настроение, то, что и так есть в каноне книг, пересказ реплик.
Факт — одна короткая законченная фраза от третьего лица («Собеседника зовут …», «Сорен любит …»).
Если новая информация уточняет или опровергает уже известный факт — добавь новый и удали старый по id.
Удаляй факт также, если собеседник просит забыть его.

Уже известные факты (id: текст):
{known}

Верни ТОЛЬКО JSON без пояснений:
{{"add": [{{"scope": "user", "text": "..."}}], "remove": [id, ...]}}
Если нечего записывать — {{"add": [], "remove": []}}."""

SUMMARY_PROMPT = """Сожми диалог Сорена с собеседником в 3–5 предложений от третьего лица.
Сохрани: о чём говорили, важные подробности (имена, числа, даты), обещания и договорённости, настроение собеседника.
Без оценок, морали и воды. Только сам текст итога."""


@dataclass(frozen=True)
class Profile:
    """Сколько контекста класть в промпт. cloud — щедро; local* — под 7B на CPU, где каждый токен
    промпта стоит секунды, а контекст ограничен n_ctx.

    dynamic_in_user=True: стабильная часть (персона, факты, итоги) остаётся в system, а «меняющееся»
    (время, камера, воспоминания, лор) уходит в последнюю реплику пользователя. Тогда системный
    промпт и старая история одинаковы от хода к ходу, и llama.cpp переиспользует их KV-кэш,
    пересчитывая только последний обмен."""
    name: str
    persona_file: Path
    canon: str
    recent_turns: int
    max_facts: int
    max_summaries: int
    max_recall: int
    lore_top_k: int
    lore_chars: int
    dynamic_in_user: bool
    max_reply_tokens: int
    max_reply_chars: int


class CompanionCore:
    """Постоянная память + контекст + сборка промпта. Один пользователь, одна БД."""

    def __init__(self, config: Optional[dict] = None):
        cfg = COMPANION_CONFIG if config is None else config
        self.enabled = bool(cfg.get("enabled", False))
        self._db_path = Path(cfg.get("db_path", "memory/companion.db"))
        if not self._db_path.is_absolute():
            self._db_path = BASE_DIR / self._db_path
        self._tz_name = cfg.get("timezone", "") or ""
        self._recent_turns = int(cfg.get("recent_turns", 12))
        self._facts_every = int(cfg.get("facts_every_turns", 4))
        self._summary_every = int(cfg.get("summary_every_turns", 16))
        self._max_facts = int(cfg.get("max_facts_in_prompt", 30))
        self._max_summaries = int(cfg.get("max_summaries_in_prompt", 4))
        self._recall_limit = int(cfg.get("max_recall", 3))
        self._lore_top_k = int(cfg.get("lore_top_k", 3))
        self.max_reply_tokens = int(cfg.get("max_reply_tokens", 220))
        self.max_reply_chars = int(cfg.get("max_reply_chars", 420))
        self._persona_file = Path(cfg.get("persona_file", "character/companion_prompt.txt"))
        if not self._persona_file.is_absolute():
            self._persona_file = BASE_DIR / self._persona_file

        self._conn: Optional[sqlite3.Connection] = None
        self._fts = False
        self._lock = threading.RLock()
        self._maintenance_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="companion-memory")
        self._extract_failures = 0
        self._context_floor = 0
        self._persona_cache: Dict[Tuple[Path, str], str] = {}
        self._canon_cache: Dict[str, str] = {}
        self._lore_search: Optional[Callable[[str, int], List[str]]] = None
        self._profiles = self._make_profiles(cfg)

    # --- Подключение внешних частей ---

    def set_lore_search(self, search: Callable[[str, int], List[str]]):
        """search(query, top_k) -> список текстов канона (обычно KeywordRAG.search)"""
        self._lore_search = search

    # --- БД ---

    def _db(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is None:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, role TEXT NOT NULL,
                        text TEXT NOT NULL, emotion TEXT,
                        summarized INTEGER NOT NULL DEFAULT 0, extracted INTEGER NOT NULL DEFAULT 0);
                    CREATE TABLE IF NOT EXISTS facts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL, text TEXT NOT NULL,
                        norm TEXT NOT NULL UNIQUE, created REAL NOT NULL, updated REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS summaries (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, ts_from REAL, ts_to REAL, text TEXT NOT NULL);
                """)
                try:
                    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts "
                                 "USING fts5(text, tokenize='unicode61 remove_diacritics 2')")
                    self._fts = True
                except sqlite3.OperationalError:
                    logger.warning("Companion: SQLite без FTS5 — поиск по прошлому через LIKE (медленнее)")
                    self._fts = False
                conn.commit()
                self._conn = conn
                logger.info(f"🧠 Companion: память открыта ({self._db_path.name})")
            return self._conn

    def _insert_message(self, role: str, text: str, emotion: Optional[str] = None) -> int:
        conn = self._db()
        cur = conn.execute("INSERT INTO messages (ts, role, text, emotion) VALUES (?, ?, ?, ?)",
                           (time.time(), role, text, emotion))
        if self._fts:
            conn.execute("INSERT INTO messages_fts (rowid, text) VALUES (?, ?)", (cur.lastrowid, text.lower()))
        return cur.lastrowid

    # --- Факты (используются и фоновым извлечением, и CLI) ---

    def add_fact(self, scope: str, text: str) -> bool:
        text = " ".join(text.split())[:220]
        if scope not in VALID_SCOPES or len(text) < 5:
            return False
        now = time.time()
        with self._lock:
            conn = self._db()
            conn.execute(
                "INSERT INTO facts (scope, text, norm, created, updated) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(norm) DO UPDATE SET updated = excluded.updated",
                (scope, text, normalize(text), now, now))
            conn.commit()
        return True

    def remove_fact(self, fact_id: int) -> bool:
        with self._lock:
            conn = self._db()
            cur = conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            conn.commit()
            return cur.rowcount > 0

    def list_facts(self, scope: Optional[str] = None) -> List[dict]:
        with self._lock:
            sql, args = "SELECT id, scope, text FROM facts", ()
            if scope:
                sql, args = sql + " WHERE scope = ?", (scope,)
            return [dict(r) for r in self._db().execute(sql + " ORDER BY updated DESC", args)]

    def wipe(self):
        """Полный сброс памяти (только из CLI) — реплики, факты, итоги"""
        with self._lock:
            conn = self._db()
            conn.executescript("DELETE FROM messages; DELETE FROM facts; DELETE FROM summaries;")
            if self._fts:
                conn.execute("DELETE FROM messages_fts")
            conn.commit()
        self._context_floor = 0

    def stats(self) -> dict:
        with self._lock:
            conn = self._db()
            count = lambda table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            return {"messages": count("messages"), "facts": count("facts"), "summaries": count("summaries")}

    def reset_context(self):
        """Кнопка «Очистить историю»: недавний контекст начинается заново, но память
        (факты, итоги, поиск по прошлому) остаётся — стирание всего делает только CLI wipe"""
        with self._lock:
            row = self._db().execute("SELECT COALESCE(MAX(id), 0) FROM messages").fetchone()
            self._context_floor = row[0]

    # --- Профили ---

    def profile(self, name: str = "cloud") -> Profile:
        return self._profiles[name]

    def _make_profiles(self, cfg: dict) -> Dict[str, Profile]:
        cloud = Profile(
            name="cloud", persona_file=self._persona_file, canon="full",
            recent_turns=self._recent_turns, max_facts=self._max_facts, max_summaries=self._max_summaries,
            max_recall=self._recall_limit, lore_top_k=self._lore_top_k, lore_chars=400, dynamic_in_user=False,
            max_reply_tokens=self.max_reply_tokens, max_reply_chars=self.max_reply_chars)

        local_cfg = cfg.get("local", {}) or {}
        local_persona = Path(local_cfg.get("persona_file", "character/companion_prompt_local.txt"))
        if not local_persona.is_absolute():
            local_persona = BASE_DIR / local_persona
        local = Profile(
            name="local", persona_file=local_persona, canon="role",
            recent_turns=int(local_cfg.get("recent_turns", 4)), max_facts=int(local_cfg.get("max_facts", 12)),
            max_summaries=int(local_cfg.get("max_summaries", 2)), max_recall=int(local_cfg.get("max_recall", 1)),
            lore_top_k=int(local_cfg.get("lore_top_k", 2)), lore_chars=240, dynamic_in_user=True,
            max_reply_tokens=int(local_cfg.get("max_reply_tokens", 110)),
            max_reply_chars=int(local_cfg.get("max_reply_chars", 300)))
        # Запасные уровни, если local не влез в контекст: сначала без канона/итогов/воспоминаний, потом без истории
        tight = replace(local, name="local_tight", canon="none", recent_turns=min(2, local.recent_turns),
                        max_facts=min(6, local.max_facts), max_summaries=0, max_recall=0, lore_top_k=0)
        minimal = replace(tight, name="local_min", recent_turns=0, max_facts=min(3, tight.max_facts))
        return {p.name: p for p in (cloud, local, tight, minimal)}

    # --- Сборка промпта ---

    def _persona(self, profile: Optional[Profile] = None) -> str:
        profile = profile or self._profiles["cloud"]
        key = (profile.persona_file, profile.canon)
        if key not in self._persona_cache:
            try:
                template = profile.persona_file.read_text(encoding="utf-8")
            except OSError as e:
                logger.error(f"Companion: не прочитан {profile.persona_file}: {e}")
                template = "Ты — Сорен, амбарная сова, друг и компаньон собеседника. Говори тепло и коротко.\n{canon}"
            canon = self._canon(profile.canon)
            heading = "## Твой мир и ты (канон)\n" if canon else ""
            self._persona_cache[key] = template.replace("{canon}", heading + canon).rstrip()
        return self._persona_cache[key]

    def _canon(self, mode: str = "full") -> str:
        """Фактическая часть канона из Soren.txt (роль, внешность, ключевые факты) без
        старых правил тона — их заменяет companion_prompt*.txt"""
        sections = CANON_BY_MODE.get(mode, ())
        if not sections:
            return ""
        if mode not in self._canon_cache:
            path = CHARACTER_DIR / "Soren.txt"
            blocks, keep = [], False
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("## "):
                        keep = line[3:].startswith(sections)
                        if keep:
                            blocks.append(line[3:].split(" (")[0])
                    elif keep and line.strip():
                        blocks.append(line)
            except OSError as e:
                logger.warning(f"Companion: канон из {path.name} не загружен: {e}")
            self._canon_cache[mode] = "\n".join(blocks)
        return self._canon_cache[mode]

    def _time_block(self, last_ts: Optional[float]) -> str:
        now = now_local(self._tz_name)
        lines = [f"Сейчас: {format_now(now)}."]
        if last_ts is None:
            lines.append("Это ваш самый первый разговор — познакомьтесь.")
        else:
            gap = time.time() - last_ts
            if gap < 20 * 60:
                lines.append("Разговор идёт без перерыва.")
            else:
                lines.append(f"Последний раз вы говорили {humanize_ago(gap)}. Реплики ниже — из того разговора; "
                             "сейчас начинается новый, поздоровайся естественно, как после такого перерыва.")
        return "\n".join(lines)

    def _select_facts(self, profile: Profile, query_stems: List[str]) -> List[sqlite3.Row]:
        rows = list(self._db().execute("SELECT id, scope, text, norm FROM facts ORDER BY updated DESC"))
        if len(rows) > profile.max_facts:
            if profile.dynamic_in_user:
                # без зависимости от реплики — иначе системный промпт меняется каждый ход и KV-кэш не работает
                rows = sorted(rows[:profile.max_facts], key=lambda r: r["id"])
            else:
                rows = sorted(rows, key=lambda r: -sum(1 for s in query_stems if s in r["norm"]))[:profile.max_facts]
        elif profile.dynamic_in_user:
            rows.sort(key=lambda r: r["id"])
        return rows

    def _recall(self, query: str, before_id: int, limit: int) -> List[str]:
        """Похожие реплики из прошлого (вне недавнего окна) вместе с ответом/вопросом-соседом"""
        query_stems = stems(query)
        if not query_stems or limit <= 0:
            return []
        conn = self._db()
        if self._fts:
            match = " OR ".join(f'"{s}"*' for s in query_stems)
            sql = ("SELECT m.id FROM messages_fts f JOIN messages m ON m.id = f.rowid "
                   "WHERE messages_fts MATCH ? AND m.id < ? ORDER BY bm25(messages_fts) LIMIT ?")
            args = (match, before_id, limit * 2)
        else:
            clause = " OR ".join("text LIKE ?" for _ in query_stems)
            sql = f"SELECT id FROM messages WHERE ({clause}) AND id < ? ORDER BY id DESC LIMIT ?"
            args = tuple(f"%{s}%" for s in query_stems) + (before_id, limit * 2)
        try:
            hit_ids = [r[0] for r in conn.execute(sql, args)]
        except sqlite3.OperationalError as e:
            logger.warning(f"Companion: поиск по прошлому не удался: {e}")
            return []

        exchanges, seen = [], set()
        for hit_id in hit_ids:
            row = conn.execute("SELECT id, ts, role, text FROM messages WHERE id = ?", (hit_id,)).fetchone()
            user_id = row["id"] if row["role"] == "user" else row["id"] - 1
            if user_id in seen or user_id < 1:
                continue
            seen.add(user_id)
            pair = conn.execute("SELECT ts, role, text FROM messages WHERE id IN (?, ?) ORDER BY id",
                                (user_id, user_id + 1)).fetchall()
            if not pair or pair[0]["role"] != "user":
                continue
            line = f"({humanize_ago(time.time() - pair[0]['ts'])}) собеседник: {pair[0]['text'][:160]}"
            if len(pair) > 1:
                line += f" → ты: {pair[1]['text'][:160]}"
            exchanges.append(line)
            if len(exchanges) >= limit:
                break
        return exchanges

    def _recent_history(self, profile: Profile) -> Tuple[List[Dict], int]:
        if profile.recent_turns <= 0:
            return [], 10 ** 12
        rows = self._db().execute(
            "SELECT id, role, text FROM messages WHERE id > ? ORDER BY id DESC LIMIT ?",
            (self._context_floor, profile.recent_turns * 2)).fetchall()
        rows.reverse()
        while rows and rows[0]["role"] != "user":
            rows.pop(0)
        first_id = rows[0]["id"] if rows else 10 ** 12
        return [{"role": r["role"], "content": r["text"]} for r in rows], first_id

    def build_messages(self, user_text: str, vision_context: str = "",
                       emotions: Optional[List[str]] = None, profile: str = "cloud") -> List[Dict]:
        """messages для chat-completions: system + недавний диалог + реплика.
        profile: cloud | local | local_tight | local_min (см. Profile)"""
        emotions = emotions or DEFAULT_EMOTIONS
        prof = self._profiles[profile]
        with self._lock:
            conn = self._db()
            last = conn.execute("SELECT ts FROM messages ORDER BY id DESC LIMIT 1").fetchone()
            history, first_recent_id = self._recent_history(prof)
            facts = self._select_facts(prof, stems(user_text))
            summaries = conn.execute("SELECT ts_to, text FROM summaries ORDER BY id DESC LIMIT ?",
                                     (prof.max_summaries,)).fetchall() if prof.max_summaries > 0 else []
            recall = self._recall(user_text, first_recent_id, prof.max_recall)
            time_block = self._time_block(last["ts"] if last else None)

        lore = self._lore_search(user_text, prof.lore_top_k) if (self._lore_search and prof.lore_top_k > 0) else []
        lore_lines = [f"- {t[:prof.lore_chars]}" for t in lore]
        tags = ", ".join(f"[{e}]" for e in emotions)

        def facts_block(title: str, scope: str, empty: str = "") -> Optional[str]:
            items = [f"- {f['text']}" for f in facts if f["scope"] == scope]
            if not items and not empty:
                return None
            return f"## {title}\n" + ("\n".join(items) if items else empty)

        stable = [self._persona(prof)]
        for block in (
            facts_block("Что ты знаешь о собеседнике", "user",
                        "Пока почти ничего — узнавай его постепенно, без допроса."),
            facts_block("Что ты уже рассказал о себе (держись этого, не противоречь)", "self"),
            facts_block("Ваше общее", "shared"),
        ):
            if block:
                stable.append(block)
        if summaries:
            lines = [f"- {humanize_ago(time.time() - s['ts_to'])}: {s['text']}" for s in reversed(summaries)]
            stable.append("## Итоги прошлых разговоров\n" + "\n".join(lines))

        if prof.dynamic_in_user:
            stable.append(f"## Формат ответа\nМетка эмоции в квадратных скобках — одна из: {tags} — затем 1–2 короткие "
                          "фразы живой речью. Метка не произносится. Сверху в реплике собеседника стоит справка "
                          "(время, что видишь, что вспомнилось): используй её, но вслух не зачитывай.")
            context = [time_block.replace("\n", " ")]
            if vision_context:
                context.append(f"Ты видишь: {vision_context}")
            if recall:
                context.append("Возможно, связано (из прошлых разговоров):\n" + "\n".join(recall))
            if lore_lines:
                context.append("Детали твоего мира по теме:\n" + "\n".join(lore_lines))
            user_content = "[Справка]\n" + "\n".join(context) + "\n[/Справка]\n\n" + user_text
            return [{"role": "system", "content": "\n\n".join(stable)}, *history,
                    {"role": "user", "content": user_content}]

        parts = [stable[0], "## Время\n" + time_block, *stable[1:]]
        if recall:
            parts.append("## Возможно, связано с тем, что он сейчас сказал (из прошлых разговоров)\n" + "\n".join(recall))
        if lore_lines:
            parts.append("## Подробности твоего мира по теме\n" + "\n".join(lore_lines))
        if vision_context:
            parts.append(f"## Ты сейчас видишь\n{vision_context}")
        parts.append("## Формат ответа\nОдна метка эмоции в квадратных скобках — одна из: " + tags +
                     " — затем сам ответ: живая устная речь, 1–3 короткие фразы, без списков, markdown, эмодзи и "
                     "ремарок в звёздочках. Метка не произносится.")
        return [{"role": "system", "content": "\n\n".join(parts)}, *history,
                {"role": "user", "content": user_text}]

    def build_fitted(self, user_text: str, vision_context: str, emotions: Optional[List[str]],
                     count_tokens: Callable[[List[Dict]], int], budget: int,
                     chain: Tuple[str, ...] = ("local", "local_tight", "local_min")) -> Tuple[List[Dict], Profile]:
        """Берёт самый богатый профиль из chain, который укладывается в budget токенов промпта"""
        messages = []
        for name in chain:
            messages = self.build_messages(user_text, vision_context, emotions, profile=name)
            used = count_tokens(messages)
            if used <= budget:
                return messages, self._profiles[name]
            logger.info(f"Companion: профиль '{name}' не влез ({used} > {budget} токенов) — упрощаю")
        logger.warning("Companion: даже минимальный профиль не влез в контекст — увеличь llm.n_ctx")
        return messages, self._profiles[chain[-1]]

    # --- Запись и фоновое обслуживание ---

    def record_turn(self, user_text: str, reply: str, emotion: str = "calm", llm_call: Optional[LlmCall] = None):
        """Сохраняет реплику пользователя и ответ; при необходимости запускает фоновое
        извлечение фактов / сжатие итогов (llm_call=None — только запись, без обслуживания)"""
        if not self.enabled or not user_text.strip() or not reply.strip():
            return
        with self._lock:
            self._insert_message("user", user_text)
            self._insert_message("assistant", reply, emotion)
            self._db().commit()
        if llm_call is not None and (URGENT_MEMORY_RE.search(user_text) or self._maintenance_due()):
            self._executor.submit(self._maintain, llm_call)

    def _maintenance_due(self) -> bool:
        with self._lock:
            conn = self._db()
            pending = conn.execute("SELECT COUNT(*) FROM messages WHERE extracted = 0").fetchone()[0]
            if pending >= self._facts_every * 2:
                return True
            return self._old_unsummarized_count() >= self._summary_every * 2

    def _old_unsummarized_count(self) -> int:
        conn = self._db()
        max_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM messages").fetchone()[0]
        cutoff = max_id - self._recent_turns * 2
        return conn.execute("SELECT COUNT(*) FROM messages WHERE summarized = 0 AND id <= ?", (cutoff,)).fetchone()[0]

    def _maintain(self, llm_call: LlmCall):
        if not self._maintenance_lock.acquire(blocking=False):
            return
        try:
            self._extract_facts(llm_call)
            self._summarize(llm_call)
        except Exception:
            logger.exception("Companion: сбой фонового обслуживания памяти")
        finally:
            self._maintenance_lock.release()

    def wait_idle(self, timeout: float = 30.0):
        """Ждёт завершения фоновых задач (тесты, корректное выключение сервера)"""
        self._executor.submit(lambda: None).result(timeout=timeout)

    def _extract_facts(self, llm_call: LlmCall):
        with self._lock:
            rows = self._db().execute(
                "SELECT id, role, text FROM messages WHERE extracted = 0 ORDER BY id LIMIT 24").fetchall()
            known = self._db().execute("SELECT id, scope, text FROM facts ORDER BY updated DESC LIMIT 80").fetchall()
        if not rows:
            return

        known_text = "\n".join(f"{f['id']}: [{f['scope']}] {f['text']}" for f in known) or "(пока ничего)"
        transcript = "\n".join(
            f"{'Собеседник' if r['role'] == 'user' else 'Сорен'}: {r['text']}" for r in rows)
        answer = llm_call([{"role": "system", "content": EXTRACT_PROMPT.format(known=known_text)},
                           {"role": "user", "content": transcript}], 400)
        data = parse_json_object(answer or "")

        if data is None:
            self._extract_failures += 1
            logger.warning(f"Companion: извлечение фактов не удалось (подряд: {self._extract_failures})")
            if self._extract_failures < 3:
                return  # попробуем снова на следующем обслуживании с тем же куском диалога
        self._extract_failures = 0

        added = removed = 0
        for item in (data or {}).get("add", [])[:6]:
            if isinstance(item, dict) and self.add_fact(str(item.get("scope", "")), str(item.get("text", ""))):
                added += 1
        for fact_id in (data or {}).get("remove", [])[:6]:
            if isinstance(fact_id, int) and self.remove_fact(fact_id):
                removed += 1

        with self._lock:
            ids = ",".join(str(r["id"]) for r in rows)
            self._db().execute(f"UPDATE messages SET extracted = 1 WHERE id IN ({ids})")
            self._db().commit()
        if added or removed:
            logger.info(f"🧠 Companion: факты +{added} / -{removed}")

    def _summarize(self, llm_call: LlmCall):
        with self._lock:
            if self._old_unsummarized_count() < self._summary_every * 2:
                return
            conn = self._db()
            max_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM messages").fetchone()[0]
            rows = conn.execute(
                "SELECT id, ts, role, text FROM messages WHERE summarized = 0 AND id <= ? ORDER BY id LIMIT 60",
                (max_id - self._recent_turns * 2,)).fetchall()
        if not rows:
            return

        transcript = "\n".join(
            f"{'Собеседник' if r['role'] == 'user' else 'Сорен'}: {r['text']}" for r in rows)
        summary = (llm_call([{"role": "system", "content": SUMMARY_PROMPT},
                             {"role": "user", "content": transcript}], 300) or "").strip()
        if not summary:
            return
        with self._lock:
            conn = self._db()
            conn.execute("INSERT INTO summaries (ts_from, ts_to, text) VALUES (?, ?, ?)",
                         (rows[0]["ts"], rows[-1]["ts"], summary[:900]))
            ids = ",".join(str(r["id"]) for r in rows)
            conn.execute(f"UPDATE messages SET summarized = 1 WHERE id IN ({ids})")
            conn.commit()
        logger.info(f"🧠 Companion: сжато {len(rows)} реплик в итог")


companion = CompanionCore()

"""Просмотр и правка памяти компаньона (memory/companion.db). Запуск из корня проекта:

    python scripts/companion_memory.py stats
    python scripts/companion_memory.py facts [user|self|shared]
    python scripts/companion_memory.py add user "Собеседника зовут Никита"
    python scripts/companion_memory.py forget 7
    python scripts/companion_memory.py summaries
    python scripts/companion_memory.py tail 20
    python scripts/companion_memory.py wipe --yes     # стирает ВСЮ память безвозвратно
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.companion import VALID_SCOPES, CompanionCore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stats")
    facts = sub.add_parser("facts")
    facts.add_argument("scope", nargs="?", choices=VALID_SCOPES)
    add = sub.add_parser("add")
    add.add_argument("scope", choices=VALID_SCOPES)
    add.add_argument("text")
    forget = sub.add_parser("forget")
    forget.add_argument("fact_id", type=int)
    sub.add_parser("summaries")
    tail = sub.add_parser("tail")
    tail.add_argument("count", type=int, nargs="?", default=10)
    wipe = sub.add_parser("wipe")
    wipe.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    core = CompanionCore({"enabled": True, **__import__("config.settings", fromlist=["x"]).COMPANION_CONFIG})
    db = core._db()

    if args.command == "stats":
        print(core.stats())
    elif args.command == "facts":
        for fact in core.list_facts(args.scope):
            print(f"{fact['id']:>4}  [{fact['scope']}]  {fact['text']}")
    elif args.command == "add":
        print("добавлено" if core.add_fact(args.scope, args.text) else "не добавлено (слишком короткий текст?)")
    elif args.command == "forget":
        print("удалено" if core.remove_fact(args.fact_id) else "факта с таким id нет")
    elif args.command == "summaries":
        for row in db.execute("SELECT ts_to, text FROM summaries ORDER BY id"):
            print(f"{datetime.fromtimestamp(row['ts_to']):%Y-%m-%d %H:%M}  {row['text']}\n")
    elif args.command == "tail":
        rows = db.execute("SELECT ts, role, text FROM messages ORDER BY id DESC LIMIT ?", (args.count,)).fetchall()
        for row in reversed(rows):
            who = "Я   " if row["role"] == "user" else "Сорен"
            print(f"{datetime.fromtimestamp(row['ts']):%m-%d %H:%M}  {who}: {row['text']}")
    elif args.command == "wipe":
        if not args.yes:
            print("Добавь --yes, чтобы подтвердить полное стирание памяти.")
            return 1
        core.wipe()
        print("память стёрта")
    return 0


if __name__ == "__main__":
    sys.exit(main())

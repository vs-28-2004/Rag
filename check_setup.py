"""Test your .env before starting the app:  python check_setup.py
Never prints your full key."""

from rag import ENV_FILE, list_models, load_settings, ask_llm

cfg = load_settings()
print(f".env file: {ENV_FILE}  ->  {'found' if cfg['env_found'] else 'NOT FOUND'}")
if cfg["problem"]:
    raise SystemExit("PROBLEM: " + cfg["problem"])
key = cfg["api_key"]
print(f"Provider: {cfg['provider']} | model: {cfg['model']} | key starts with '{key[:4]}', length {len(key)}")
try:
    names = list_models(cfg["provider"], key)
    print(f"Key works. {len(names)} models available, e.g. {', '.join(names[:5])}")
    if cfg["model"] not in names:
        print(f"WARNING: model '{cfg['model']}' is not in your list. Change {cfg['provider'].upper()}_MODEL in .env.")
    chunk = [{"text": "Venus is the hottest planet.", "source": "test", "page": 1}]
    print("Test answer:", ask_llm(cfg["provider"], key, cfg["model"], "Which planet is hottest?", chunk))
except Exception as err:
    print("FAILED:", str(err)[:300])

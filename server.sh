#!/usr/bin/env bash
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
exec .venv/bin/uvicorn studio.main:app --host 127.0.0.1 --port 8765 --workers 1

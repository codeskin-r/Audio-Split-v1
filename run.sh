#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PATH="$SCRIPT_DIR/venv/bin:$PATH"
exec "$SCRIPT_DIR/venv/bin/python" "$SCRIPT_DIR/separador.py" "$@"

#!/usr/bin/env bash
# Optional: install ACE-Step 1.5 (MIT-licensed music generator) into tools/ace-step with its own env.
# Kept separate from videofabriik's env because it pins its own PyTorch (CUDA builds; they run on CPU too).
# Model weights (~10 GB) download on first generation into tools/ace-step/checkpoints.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/tools/ace-step"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"

if [[ ! -d "$DEST/.git" ]]; then
  git clone --depth 1 https://github.com/ACE-Music/ACE-Step-1.5.git "$DEST"
else
  git -C "$DEST" pull --ff-only
fi
cd "$DEST"
"$UV" sync
"$UV" run python -c "import acestep, torch; print('ACE-Step ready; torch', torch.__version__)"
echo ">> try: uv run vf gen-music work/<project>/music --style electroswing --seeds 1,2,3"

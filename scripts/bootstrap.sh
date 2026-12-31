#!/usr/bin/env bash
# One-time setup: static ffmpeg (with libx264/libx265/zimg/libplacebo) + Python env.
#
# Why a vendored ffmpeg: Fedora ships "ffmpeg-free", which has no libx264/libx265.
# The hardware encoders it lists (AMF/NVENC/VAAPI) don't work inside WSL on this box, so the only
# H.264 encoder left would be OpenH264, and its quality isn't acceptable for final renders.
# BtbN's static GPL builds include every encoder we need and don't touch system packages.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/tools"
FFMPEG_SERIES="${FFMPEG_SERIES:-8.1}"
FFMPEG_URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n${FFMPEG_SERIES}-latest-linux64-gpl-${FFMPEG_SERIES}.tar.xz"

mkdir -p "$TOOLS"

if [[ ! -x "$TOOLS/ffmpeg/bin/ffmpeg" ]]; then
  echo ">> fetching static ffmpeg ${FFMPEG_SERIES}"
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  curl -fL --progress-bar -o "$tmp/ffmpeg.tar.xz" "$FFMPEG_URL"
  # python instead of tar -J: a minimal WSL image may not have xz installed
  python3 -c 'import sys, tarfile; tarfile.open(sys.argv[1]).extractall(sys.argv[2], filter="data")' "$tmp/ffmpeg.tar.xz" "$tmp"
  rm -rf "$TOOLS/ffmpeg"
  mv "$tmp"/ffmpeg-n"${FFMPEG_SERIES}"*-linux64-gpl-* "$TOOLS/ffmpeg"
fi
"$TOOLS/ffmpeg/bin/ffmpeg" -hide_banner -version | head -1
for enc in libx264 libx265 libsvtav1 aac; do
  if "$TOOLS/ffmpeg/bin/ffmpeg" -hide_banner -encoders 2>/dev/null | grep -q " $enc "; then
    echo "   encoder ok: $enc"
  else
    echo "   encoder missing: $enc"
  fi
done

# Poppins (SIL OFL): the house font for titles, lower thirds and captions in episode jobs
mkdir -p "$TOOLS/fonts"
for w in Bold SemiBold Medium Regular; do
  f="$TOOLS/fonts/Poppins-$w.ttf"
  [[ -s "$f" ]] || curl -fsSL -o "$f" "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-$w.ttf"
done
[[ -s "$TOOLS/fonts/OFL-Poppins.txt" ]] || curl -fsSL -o "$TOOLS/fonts/OFL-Poppins.txt" \
  "https://github.com/google/fonts/raw/main/ofl/poppins/OFL.txt"

if ! command -v uv >/dev/null 2>&1 && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  echo ">> installing uv"
  # pip --user is refused on Debian/Ubuntu (PEP 668); the official installer works everywhere
  python3 -m pip install --user --quiet uv 2>/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"

echo ">> syncing Python env"
cd "$ROOT"
"$UV" sync --all-extras

echo ">> done. Try:  uv run vf doctor"

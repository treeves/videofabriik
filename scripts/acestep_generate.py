#!/usr/bin/env python
"""Generate instrumental music with ACE-Step 1.5 (MIT; its model card clears outputs for commercial use).

Runs under ACE-Step's own interpreter, not videofabriik's (their PyTorch pins differ):

    tools/ace-step/.venv/bin/python scripts/acestep_generate.py \
        --caption "electro swing, ..." --bpm 125 --duration 60 --seeds 1 2 3 --out work/<project>/music

`vf gen-music` wraps this. Each track gets a .json sidecar recording the model, license, prompt and
seed: provenance for anything published.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caption", required=True, help="style description (genre, instruments, mood)")
    ap.add_argument("--bpm", type=int, default=None)
    ap.add_argument("--key", default="", help='e.g. "D minor"; empty lets the model choose')
    ap.add_argument("--duration", type=float, default=60.0, help="seconds (10-600)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[-1], help="one track per seed; -1 = random")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", default="track", help="output filename prefix")
    ap.add_argument("--model", default="acestep-v15-turbo")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--shift", type=float, default=3.0, help="3.0 is recommended for turbo models")
    ap.add_argument("--lm", default=None, help="enable the 5Hz planner LM, e.g. acestep-5Hz-lm-0.6B")
    ap.add_argument("--quantization", default=None, help="int8_weight_only to cut DiT memory ~4x")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    root = Path(os.environ.get("ACESTEP_ROOT", REPO / "tools" / "ace-step")).resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(root)

    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    t0 = time.time()
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=str(root), config_path=args.model, device=args.device, quantization=args.quantization
    )
    if not ok:
        print(f"DiT init failed: {msg}", file=sys.stderr)
        return 1
    llm = None
    if args.lm:
        llm = LLMHandler()
        msg, ok = llm.initialize(
            checkpoint_dir=str(root / "checkpoints"), lm_model_path=args.lm, backend="pt", device=args.device
        )
        if not ok:
            print(f"LM init failed: {msg}", file=sys.stderr)
            return 1
    print(f"models loaded in {time.time() - t0:.0f}s", flush=True)

    for seed in args.seeds:
        params = GenerationParams(
            caption=args.caption,
            lyrics="[Instrumental]",
            instrumental=True,
            bpm=args.bpm,
            keyscale=args.key,
            timesignature="4",
            duration=args.duration,
            inference_steps=args.steps,
            shift=args.shift,
            seed=seed,
            thinking=bool(args.lm),
        )
        config = GenerationConfig(
            batch_size=1,
            use_random_seed=seed < 0,
            seeds=None if seed < 0 else [seed],
            audio_format="wav",
        )
        t1 = time.time()
        tmp = out / ".acestep_tmp"
        result = generate_music(dit, llm, params, config, save_dir=str(tmp))
        if not result.success:
            print(f"seed {seed}: failed: {result.error}", file=sys.stderr)
            continue
        for audio in result.audios:
            used_seed = audio.get("params", {}).get("seed", seed)
            dest = out / f"{args.name}_s{used_seed}.wav"
            shutil.move(audio["path"], dest)
            sidecar = {
                "generator": "ACE-Step 1.5",
                "generator_repo": "https://github.com/ACE-Music/ACE-Step-1.5",
                "license": "MIT; model card: generated music may be used commercially",
                "model": args.model,
                "lm": args.lm,
                "caption": args.caption,
                "bpm": args.bpm,
                "keyscale": args.key or None,  # empty = model's choice
                "track_id": audio.get("key"),
                "duration": args.duration,
                "seed": used_seed,
                "steps": args.steps,
                "shift": args.shift,
                "seconds_to_generate": round(time.time() - t1, 1),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            dest.with_suffix(".json").write_text(json.dumps(sidecar, indent=1))
            print(f"seed {used_seed}: {dest} ({time.time() - t1:.0f}s)", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

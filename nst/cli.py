import argparse
import os
from typing import Optional

from nst.engine.classic import stylize_classic
from nst.core.utils import save_artifact


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Neural Style Transfer CLI")
    p.add_argument("--content", required=True, help="Path to content image or video")
    p.add_argument("--style", help="Path to style image (classic mode)")
    p.add_argument("--preset", help="Style preset name (fast mode)")
    p.add_argument("--mode", choices=["classic", "fast"], default="classic")
    p.add_argument("--output", required=True, help="Output path")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--content-weight", dest="content_weight", type=float, default=1.0)
    p.add_argument("--style-weight", dest="style_weight", type=float, default=5e2)
    p.add_argument("--tv-weight", dest="tv_weight", type=float, default=1e-6)
    p.add_argument("--device", default="auto")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--smooth", type=int, default=0)
    return p


def main():
    args = build_parser().parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if args.mode == "classic":
        if not args.style:
            raise SystemExit("--style is required for classic mode")
        img, meta = stylize_classic(
            content_path=args.content,
            style_path=args.style,
            size=args.size,
            steps=args.steps,
            content_weight=args.content_weight,
            style_weight=args.style_weight,
            tv_weight=args.tv_weight,
            device_preference=args.device,
            fp16=args.fp16,
        )
        save_artifact(img, {**meta, "mode": "classic"}, args.output)
    else:
        raise SystemExit("Fast mode not yet implemented in CLI")


if __name__ == "__main__":
    main()

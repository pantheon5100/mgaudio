import argparse
import json
from pathlib import Path

import torch
from audioldm_eval import EvaluationHelper


def main(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    evaluator = EvaluationHelper(
        sampling_rate=args.sample_rate,
        device=device,
        backbone=args.backbone,
    )
    metrics = evaluator.main(
        str(args.pred_audio_dir),
        str(args.gt_audio_dir),
        limit_num=args.limit_num if args.limit_num > 0 else None,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated audio with AudioLDM metrics.")
    parser.add_argument("--pred-audio-dir", type=Path, required=True)
    parser.add_argument("--gt-audio-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/eval/audioldm_metrics.json"))
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--backbone", type=str, default="cnn14", choices=["cnn14", "mert"])
    parser.add_argument("--limit-num", type=int, default=-1)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())

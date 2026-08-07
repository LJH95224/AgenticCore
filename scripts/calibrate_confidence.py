"""从人工标注 JSON 生成 confidence reliability calibration 报告。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.evaluation.confidence_calibration import (  # noqa: E402
    build_calibration_report,
    load_calibration_dataset,
)


def _repo_path(value: str | Path) -> Path:
    """将相对路径按仓库根目录解释。"""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _relative_repo_path(path: Path) -> str:
    """将仓库内路径保存为跨机器可复现的 POSIX 相对路径。"""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def generate_report(
    input_path: str | Path,
    *,
    bin_count: int = 10,
    minimum_samples: int = 30,
) -> dict:
    """加载人工标签并生成带来源路径的离线报告。"""
    resolved_input = _repo_path(input_path)
    dataset = load_calibration_dataset(resolved_input)
    report = build_calibration_report(
        dataset,
        bin_count=bin_count,
        minimum_samples=minimum_samples,
        input_path=resolved_input,
    )
    if report["source"] is not None:
        report["source"]["path"] = _relative_repo_path(resolved_input)
    report["generated_at"] = datetime.now(UTC).isoformat()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 confidence reliability calibration 报告")
    parser.add_argument(
        "--input",
        "--samples",
        dest="input_path",
        required=True,
        help="人工标注 JSON，字段包括 item_id、confidence、correct，可选 strategy",
    )
    parser.add_argument("--output", default=None, help="报告输出路径，默认写入仓库根目录")
    parser.add_argument("--bin-count", type=int, default=10)
    parser.add_argument("--minimum-samples", type=int, default=30)
    args = parser.parse_args()

    report = generate_report(
        args.input_path,
        bin_count=args.bin_count,
        minimum_samples=args.minimum_samples,
    )
    output = (
        _repo_path(args.output)
        if args.output
        else ROOT / f"confidence_calibration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

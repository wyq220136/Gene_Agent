"""只读比较真机与仿真的同类、同阶段失败；不会连接设备或重规划。"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gene_agent.feedback.failure_archive import compare_failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-run", required=True, type=Path)
    parser.add_argument("--simulation-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="新输出文件，不覆盖原始日志")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出已存在；请指定新文件，避免覆盖原始证据")
    report = compare_failures(args.real_run, args.simulation_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    matched = sum(row["status"] == "matched_failure_class" for row in report["comparisons"])
    incomplete = sum(row["status"] == "insufficient_simulation_evidence" for row in report["comparisons"])
    print(json.dumps({"real_errors": len(report["comparisons"]), "matched_same_phase": matched,
                      "not_observed": len(report["comparisons"]) - matched - incomplete,
                      "insufficient_simulation_evidence": incomplete,
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""运行归档不是阶段之间的数据通道；写盘失败不能覆盖动作结果。"""
import json
from pathlib import Path


def save_optional_json(path, value, **json_options):
    path = Path(path)
    content = json.dumps(value, ensure_ascii=False, indent=2, **json_options) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as error:
        print(f"[archive] 归档写入失败：{path}：{error}", flush=True)

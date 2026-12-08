"""只为微波炉把手增加固定顺序的分割 prompt 回退。"""
from pathlib import Path
import numpy as np
from PIL import Image

HANDLE_PROMPTS = ("brown handle", "red handle", "microwave handle", "pink handle",
                  "handle", "microwave door handle")


def segment_with_handle_fallback(segment, server, image_path, items):
    """保留首次批量请求；仅在把手失败时重分割把手，其它对象不重试。"""
    status, response = segment(server, image_path, items)
    handle = next((item for item in items if item["category"] == "handle"), None)
    if handle is None:
        return status, response
    with Image.open(image_path) as image:
        size = image.size

    def accepted(item, code, payload):
        rows = [row for row in payload.get("results", [])
                if row.get("category") == item["category"]]
        if (code != 200 or payload.get("ok") is False
                or any(row.get("ok") is False for row in rows)
                or (not rows and payload.get("success") is False)):
            return False
        try:
            with Image.open(item["mask_path"]) as mask:
                return mask.size == size and bool(np.any(np.asarray(mask.convert("L")) > 0))
        except (OSError, ValueError):
            return False

    if accepted(handle, status, response):
        return status, response
    others_ok = all(accepted(item, status, response) for item in items if item is not handle)
    seen = {handle["prompt"]}
    for prompt in HANDLE_PROMPTS:
        if prompt in seen:
            continue
        seen.add(prompt)
        # 失败请求不能把上一轮残留 mask 当成本次成功。
        Path(handle["mask_path"]).unlink(missing_ok=True)
        print(f"[segmentation] 把手分割失败，尝试 prompt={prompt!r}", flush=True)
        retry = {**handle, "prompt": prompt}
        code, payload = segment(server, image_path, [retry])
        if accepted(retry, code, payload):
            if others_ok:
                rows = [row for row in response.get("results", [])
                        if row.get("category") != handle["category"]]
                rows.extend(payload.get("results", []))
                return 200, {**response, "ok": True, "success": True,
                             "results": rows, "failures": [], "handle_prompt": prompt}
            return status, response
    return code, {**payload, "ok": False, "success": False,
                  "error": "把手所有 prompt 均未生成有效 mask"}

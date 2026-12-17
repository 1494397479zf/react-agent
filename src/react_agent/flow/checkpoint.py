"""Checkpoint 存储：把 Flow 的执行进度存成 JSON 文件，便于中断后续跑。

每个任务一个文件：``<directory>/<run_id>.json``。
写入采用「先写临时文件再替换」的原子方式，避免写一半断电导致文件损坏。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class CheckpointStore:
    """checkpoint 的文件读写，不关心流程逻辑。"""

    def __init__(self, directory: str | Path = ".checkpoints") -> None:
        self.directory = Path(directory)

    def _path(self, run_id: str) -> Path:
        """由 run_id 得到文件路径，并做基本的合法性检查。"""
        if not run_id or "/" in run_id or "\\" in run_id or ":" in run_id or run_id in (".", ".."):
            raise ValueError(f"非法的 run_id: {run_id!r}（不能为空，不能包含路径分隔符）")
        return self.directory / f"{run_id}.json"

    def save(self, run_id: str, record: dict[str, Any]) -> None:
        """保存一条记录（原子写入：先写临时文件，再 os.replace 替换）。"""
        path = self._path(run_id)

        # 先序列化：如果 payload 之类的字段不能转 JSON，这里会明确报错
        try:
            text = json.dumps(record, ensure_ascii=False, indent=2)
        except TypeError as exc:
            raise ValueError(
                f"checkpoint 数据无法序列化为 JSON（payload 需为可 JSON 序列化的对象）: {exc}"
            ) from exc

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)   # 原子替换

    def load(self, run_id: str) -> dict[str, Any] | None:
        """读取记录；不存在返回 None。"""
        path = self._path(run_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def delete(self, run_id: str) -> None:
        """删除某个任务的断点文件（不存在则忽略）。"""
        path = self._path(run_id)
        if path.exists():
            path.unlink()

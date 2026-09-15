"""
Lazy web browser for Edit3D-Bench style datasets.

Features:
  - directory tree
  - search by dataset/object/prompt text
  - previous/next sample navigation
  - on-demand loading for the currently selected object/prompt only
  - media preview for images and GLB files

Usage:
  python browse_edit3d_bench.py --data_root /path/to/Edit3D-Bench/data
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import posixpath
import re
import urllib.parse
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


PROMPT_PATTERN = re.compile(r"^prompt_\d+$")
FRAME_PATTERN = re.compile(r"^(?P<prefix>.+?)_(?P<index>\d+)$")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MODEL_EXTS = {".glb", ".gltf", ".obj", ".ply", ".stl"}


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def sort_key(name: str) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", name.lower())
    key: list[Any] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part)
    return tuple(key)


class DatasetIndex:
    def __init__(self, data_root: str):
        self.root = Path(data_root).expanduser().absolute()
        if not self.root.exists():
            raise FileNotFoundError(f"Data root does not exist: {self.root}")
        if not self.root.is_dir():
            raise NotADirectoryError(f"Data root is not a directory: {self.root}")

        self.metadata_by_object = self._load_metadata()
        self.index_payload = self._build_index_payload()

    def _load_metadata(self) -> dict[tuple[str, str], dict[str, Any]]:
        metadata_path = self.root / "metadata.json"
        if not metadata_path.exists():
            return {}

        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        except Exception:
            return {}

        if not isinstance(metadata, list):
            return {}

        result: dict[tuple[str, str], dict[str, Any]] = {}
        for item in metadata:
            if not isinstance(item, dict):
                continue
            dataset = item.get("dataset")
            source_model = item.get("source_model")
            if not dataset or not source_model:
                continue
            result[(str(dataset), str(source_model))] = item
        return result

    def _build_index_payload(self) -> dict[str, Any]:
        datasets_payload: list[dict[str, Any]] = []
        entries: list[dict[str, Any]] = []

        dataset_dirs = [path for path in self.root.iterdir() if path.is_dir() and not path.name.startswith(".")]
        dataset_dirs.sort(key=lambda path: sort_key(path.name))

        for dataset_dir in dataset_dirs:
            objects_payload: list[dict[str, Any]] = []
            object_dirs = [path for path in dataset_dir.iterdir() if path.is_dir() and not path.name.startswith(".")]
            object_dirs.sort(key=lambda path: sort_key(path.name))

            for object_dir in object_dirs:
                metadata = self.metadata_by_object.get((dataset_dir.name, object_dir.name), {})
                prompt_dirs = [
                    child for child in object_dir.iterdir()
                    if child.is_dir() and PROMPT_PATTERN.match(child.name)
                ]
                prompt_dirs.sort(key=lambda path: sort_key(path.name))

                prompt_nodes: list[dict[str, Any]] = []
                for prompt_dir in prompt_dirs:
                    prompt_text = str(metadata.get(prompt_dir.name, "") or "")
                    entry = {
                        "id": self.entry_id(dataset_dir.name, object_dir.name, prompt_dir.name),
                        "dataset": dataset_dir.name,
                        "object_name": object_dir.name,
                        "prompt_name": prompt_dir.name,
                        "prompt_text": prompt_text,
                        "source_prompt": str(metadata.get("source_prompt", "") or ""),
                        "search_text": " ".join(
                            [
                                dataset_dir.name,
                                object_dir.name,
                                prompt_dir.name,
                                str(metadata.get("source_prompt", "") or ""),
                                prompt_text,
                            ]
                        ).lower(),
                    }
                    entries.append(entry)
                    prompt_nodes.append(
                        {
                            "name": prompt_dir.name,
                            "text": prompt_text,
                            "entry_id": entry["id"],
                        }
                    )

                objects_payload.append(
                    {
                        "name": object_dir.name,
                        "dataset": dataset_dir.name,
                        "source_prompt": str(metadata.get("source_prompt", "") or ""),
                        "has_source_model": (object_dir / "source_model").is_dir(),
                        "prompt_count": len(prompt_nodes),
                        "default_prompt": prompt_nodes[0]["name"] if prompt_nodes else None,
                        "prompts": prompt_nodes,
                    }
                )

            datasets_payload.append(
                {
                    "name": dataset_dir.name,
                    "object_count": len(objects_payload),
                    "sample_count": sum(obj["prompt_count"] for obj in objects_payload),
                    "objects": objects_payload,
                }
            )

        return {
            "title": f"{self.root.name} Browser",
            "data_root": str(self.root),
            "summary": {
                "dataset_count": len(datasets_payload),
                "object_count": sum(dataset["object_count"] for dataset in datasets_payload),
                "sample_count": len(entries),
            },
            "datasets": datasets_payload,
            "entries": entries,
            "default_entry_id": entries[0]["id"] if entries else None,
        }

    @staticmethod
    def entry_id(dataset: str, object_name: str, prompt_name: str | None) -> str:
        if prompt_name:
            return f"{dataset}/{object_name}/{prompt_name}"
        return f"{dataset}/{object_name}"

    def get_index_payload(self) -> dict[str, Any]:
        return self.index_payload

    def get_default_prompt(self, dataset: str, object_name: str) -> str | None:
        for dataset_node in self.index_payload["datasets"]:
            if dataset_node["name"] != dataset:
                continue
            for object_node in dataset_node["objects"]:
                if object_node["name"] == object_name:
                    return object_node["default_prompt"]
        return None

    def get_entry_neighbors(self, dataset: str, object_name: str, prompt_name: str | None) -> dict[str, str | None]:
        current_id = self.entry_id(dataset, object_name, prompt_name)
        entry_ids = [entry["id"] for entry in self.index_payload["entries"]]
        try:
            index = entry_ids.index(current_id)
        except ValueError:
            return {"previous": None, "next": None}

        return {
            "previous": entry_ids[index - 1] if index > 0 else None,
            "next": entry_ids[index + 1] if index + 1 < len(entry_ids) else None,
        }

    def safe_path(self, rel_path: str) -> Path:
        normalized = posixpath.normpath("/" + rel_path).lstrip("/")
        candidate = (self.root / normalized).absolute()
        root_str = str(self.root)
        candidate_str = str(candidate)
        if os.path.commonpath([root_str, candidate_str]) != root_str:
            raise ValueError("Path escapes data root")
        return candidate

    def rel_path(self, path: Path) -> str:
        return path.absolute().relative_to(self.root).as_posix()

    def media_url(self, path: Path) -> str:
        return "/media/" + urllib.parse.quote(self.rel_path(path), safe="/")

    def file_kind(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTS:
            return "image"
        if suffix in MODEL_EXTS:
            return "model"
        return "other"

    def describe_file(self, path: Path) -> dict[str, Any]:
        stat = path.stat()
        return {
            "name": path.name,
            "rel_path": self.rel_path(path),
            "url": self.media_url(path),
            "kind": self.file_kind(path),
            "size_bytes": stat.st_size,
            "size_label": human_size(stat.st_size),
            "suffix": path.suffix.lower(),
        }

    def collect_render_bundle(self, render_dir: Path) -> dict[str, Any]:
        files = [child for child in render_dir.iterdir() if child.is_file()]
        files.sort(key=lambda path: sort_key(path.name))

        series_map: dict[str, list[tuple[int, Path]]] = {}
        singles: list[dict[str, Any]] = []

        for file_path in files:
            match = FRAME_PATTERN.match(file_path.stem)
            if file_path.suffix.lower() in IMAGE_EXTS and match:
                prefix = match.group("prefix")
                index = int(match.group("index"))
                series_map.setdefault(prefix, []).append((index, file_path))
                continue

            if self.file_kind(file_path) == "image":
                singles.append(self.describe_file(file_path))

        series_payload = []
        for name in sorted(series_map, key=sort_key):
            frames = sorted(series_map[name], key=lambda item: item[0])
            series_payload.append(
                {
                    "name": name,
                    "frame_count": len(frames),
                    "frames": [
                        {
                            "index": frame_index,
                            **self.describe_file(frame_path),
                        }
                        for frame_index, frame_path in frames
                    ],
                }
            )

        return {
            "path": self.rel_path(render_dir),
            "series": series_payload,
            "files": singles,
        }

    def collect_directory_payload(self, directory: Path) -> dict[str, Any] | None:
        if not directory.is_dir():
            return None

        direct_files = [child for child in directory.iterdir() if child.is_file()]
        direct_files.sort(key=lambda path: sort_key(path.name))

        payload: dict[str, Any] = {
            "path": self.rel_path(directory),
            "direct_images": [],
            "direct_models": [],
            "render": None,
        }

        for file_path in direct_files:
            kind = self.file_kind(file_path)
            if kind == "image":
                payload["direct_images"].append(self.describe_file(file_path))
            elif kind == "model":
                payload["direct_models"].append(self.describe_file(file_path))

        render_dir = directory / "render"
        if render_dir.is_dir():
            payload["render"] = self.collect_render_bundle(render_dir)

        return payload

    @lru_cache(maxsize=512)
    def get_object_payload(self, dataset: str, object_name: str, prompt_name: str | None) -> dict[str, Any]:
        object_dir = self.safe_path(f"{dataset}/{object_name}")
        if not object_dir.is_dir():
            raise FileNotFoundError(f"Object directory not found: {dataset}/{object_name}")

        prompt_name = prompt_name or self.get_default_prompt(dataset, object_name)
        if prompt_name and not (object_dir / prompt_name).is_dir():
            prompt_name = self.get_default_prompt(dataset, object_name)
        metadata = self.metadata_by_object.get((dataset, object_name), {})
        available_prompts = []
        for child in sorted(object_dir.iterdir(), key=lambda path: sort_key(path.name)):
            if child.is_dir() and PROMPT_PATTERN.match(child.name):
                available_prompts.append(
                    {
                        "name": child.name,
                        "text": str(metadata.get(child.name, "") or ""),
                        "id": self.entry_id(dataset, object_name, child.name),
                    }
                )

        source_model = self.collect_directory_payload(object_dir / "source_model")
        prompt_payload = self.collect_directory_payload(object_dir / prompt_name) if prompt_name else None

        return {
            "dataset": dataset,
            "object_name": object_name,
            "object_path": self.rel_path(object_dir),
            "source_prompt": str(metadata.get("source_prompt", "") or ""),
            "current_prompt": prompt_name,
            "current_prompt_text": str(metadata.get(prompt_name, "") or "") if prompt_name else "",
            "available_prompts": available_prompts,
            "neighbors": self.get_entry_neighbors(dataset, object_name, prompt_name),
            "source_model": source_model,
            "prompt": prompt_payload,
        }


class DatasetBrowserServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], data_index: DatasetIndex):
        super().__init__(server_address, DatasetBrowserHandler)
        self.data_index = data_index


class DatasetBrowserHandler(BaseHTTPRequestHandler):
    server: DatasetBrowserServer

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self.send_html(INDEX_HTML)
            return
        if parsed.path == "/api/index":
            self.send_json(self.server.data_index.get_index_payload())
            return
        if parsed.path == "/api/object":
            self.handle_object_request(parsed.query)
            return
        if parsed.path.startswith("/media/"):
            self.handle_media_request(parsed.path.removeprefix("/media/"))
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def log_message(self, format: str, *args: Any) -> None:
        return

    def handle_object_request(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        dataset = params.get("dataset", [None])[0]
        object_name = params.get("object", [None])[0]
        prompt_name = params.get("prompt", [None])[0]
        if not dataset or not object_name:
            self.send_error(HTTPStatus.BAD_REQUEST, "dataset and object are required")
            return

        try:
            payload = self.server.data_index.get_object_payload(dataset, object_name, prompt_name)
        except FileNotFoundError as exc:
            self.send_error(HTTPStatus.NOT_FOUND, str(exc))
            return
        except ValueError as exc:
            self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
            return

        self.send_json(payload)

    def handle_media_request(self, raw_rel_path: str) -> None:
        rel_path = urllib.parse.unquote(raw_rel_path)
        try:
            path = self.server.data_index.safe_path(rel_path)
        except ValueError as exc:
            self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
            return

        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Media file not found")
            return

        self.serve_file(path)

    def send_json(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def serve_file(self, path: Path) -> None:
        file_size = path.stat().st_size
        content_type, _ = mimetypes.guess_type(path.name)
        content_type = content_type or "application/octet-stream"

        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                start_str, end_str = match.groups()
                if start_str:
                    start = int(start_str)
                if end_str:
                    end = int(end_str)
                if start_str and not end_str:
                    end = file_size - 1
                if not start_str and end_str:
                    suffix_length = int(end_str)
                    start = max(file_size - suffix_length, 0)
                    end = file_size - 1
                if start > end or start >= file_size:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                status = HTTPStatus.PARTIAL_CONTENT

        length = end - start + 1

        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "public, max-age=3600")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Edit3D-Bench Browser</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;700&display=swap" rel="stylesheet" />
  <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.1.0/model-viewer.min.js"></script>
  <style>
    :root {
      --bg: #f6f0e7;
      --paper: rgba(255, 251, 246, 0.92);
      --paper-strong: #fffaf3;
      --line: rgba(16, 62, 58, 0.14);
      --text: #143c3a;
      --muted: #5f706c;
      --accent: #c25633;
      --accent-soft: rgba(194, 86, 51, 0.12);
      --teal: #0d5b57;
      --teal-soft: rgba(13, 91, 87, 0.1);
      --shadow: 0 20px 60px rgba(57, 36, 20, 0.10);
      --radius-xl: 26px;
      --radius-lg: 20px;
      --radius-md: 16px;
      --radius-sm: 12px;
    }

    * { box-sizing: border-box; }

    html, body {
      margin: 0;
      min-height: 100%;
      background:
        radial-gradient(circle at top left, rgba(194, 86, 51, 0.10), transparent 26%),
        radial-gradient(circle at top right, rgba(13, 91, 87, 0.14), transparent 24%),
        linear-gradient(180deg, #f7efe4 0%, #f3eee6 42%, #ebe5dc 100%);
      color: var(--text);
      font-family: "Space Grotesk", "PingFang SC", "Microsoft YaHei", sans-serif;
    }

    body {
      display: grid;
      grid-template-columns: 300px minmax(0, 1fr);
      gap: 12px;
      padding: 12px;
    }

    .sidebar, .main {
      background: var(--paper);
      border: 1px solid rgba(255, 255, 255, 0.72);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow);
      backdrop-filter: blur(16px);
    }

    .sidebar {
      display: flex;
      flex-direction: column;
      min-height: calc(100vh - 24px);
      overflow: hidden;
    }

    .sidebar-header {
      padding: 16px 16px 12px;
      border-bottom: 1px solid var(--line);
      background:
        linear-gradient(135deg, rgba(13, 91, 87, 0.14), transparent 55%),
        linear-gradient(180deg, rgba(255, 255, 255, 0.64), rgba(255, 255, 255, 0.18));
    }

    .eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 12px;
      border-radius: 999px;
      background: rgba(20, 60, 58, 0.08);
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    h1, h2, h3, h4, p {
      margin: 0;
    }

    .sidebar h1 {
      margin-top: 10px;
      font-size: 22px;
      line-height: 1;
    }

    .sidebar-subtitle {
      margin-top: 6px;
      color: var(--muted);
      line-height: 1.35;
      font-size: 12px;
    }

    .summary-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 6px;
      margin-top: 12px;
    }

    .summary-pill {
      padding: 8px;
      border-radius: var(--radius-md);
      background: rgba(255, 255, 255, 0.76);
      border: 1px solid rgba(255, 255, 255, 0.7);
    }

    .summary-pill strong {
      display: block;
      font-size: 15px;
      margin-bottom: 2px;
    }

    .summary-pill span {
      color: var(--muted);
      font-size: 11px;
    }

    .sidebar-controls {
      padding: 12px 12px 8px;
      border-bottom: 1px solid var(--line);
    }

    .search-box {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 9px 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.86);
      border: 1px solid rgba(20, 60, 58, 0.12);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.88);
    }

    .search-box input {
      flex: 1;
      border: 0;
      outline: none;
      background: transparent;
      font-size: 13px;
      font-family: inherit;
      color: var(--text);
    }

    .chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin-top: 8px;
    }

    .chip {
      border: 1px solid rgba(20, 60, 58, 0.14);
      background: rgba(255, 255, 255, 0.72);
      color: var(--text);
      padding: 5px 9px;
      border-radius: 999px;
      font-family: inherit;
      cursor: pointer;
      transition: transform 120ms ease, background 120ms ease, border-color 120ms ease;
    }

    .chip.active {
      background: var(--teal);
      color: #fffaf2;
      border-color: transparent;
    }

    .chip:hover {
      transform: translateY(-1px);
    }

    .tree {
      flex: 1;
      overflow: auto;
      padding: 8px 6px 10px 8px;
    }

    .tree-section + .tree-section {
      margin-top: 8px;
    }

    .dataset-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 8px 10px;
      border-radius: var(--radius-md);
      background: rgba(13, 91, 87, 0.08);
      font-size: 13px;
      font-weight: 700;
    }

    .dataset-meta, .object-meta, .muted {
      color: var(--muted);
      font-size: 11px;
      font-weight: 500;
    }

    .object-card {
      margin-top: 6px;
      padding: 8px;
      border-radius: var(--radius-md);
      background: rgba(255, 255, 255, 0.74);
      border: 1px solid rgba(20, 60, 58, 0.08);
    }

    .object-button, .prompt-button {
      width: 100%;
      text-align: left;
      border: 0;
      background: transparent;
      padding: 0;
      font-family: inherit;
      cursor: pointer;
      color: inherit;
    }

    .object-button {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 8px;
      font-size: 13px;
      font-weight: 700;
    }

    .object-body {
      margin-top: 6px;
      display: grid;
      gap: 5px;
    }

    .prompt-button {
      padding: 7px 9px;
      border-radius: var(--radius-sm);
      background: rgba(13, 91, 87, 0.05);
      border: 1px solid transparent;
      transition: transform 120ms ease, background 120ms ease, border-color 120ms ease;
    }

    .prompt-button.active {
      border-color: rgba(194, 86, 51, 0.45);
      background: var(--accent-soft);
    }

    .prompt-button:hover {
      transform: translateX(2px);
      border-color: rgba(13, 91, 87, 0.22);
    }

    .prompt-title {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      font-weight: 700;
      font-size: 11px;
    }

    .prompt-text {
      margin-top: 3px;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.35;
    }

    .main {
      min-height: calc(100vh - 24px);
      overflow: auto;
    }

    .main-shell {
      padding: 12px;
    }

    .hero {
      padding: 14px;
      border-radius: var(--radius-xl);
      background:
        linear-gradient(135deg, rgba(194, 86, 51, 0.14), transparent 55%),
        linear-gradient(180deg, rgba(13, 91, 87, 0.12), rgba(255, 255, 255, 0.44));
      border: 1px solid rgba(255, 255, 255, 0.65);
    }

    .hero-top {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: flex-start;
    }

    .hero-title {
      font-size: 24px;
      line-height: 1.02;
      margin-top: 6px;
      word-break: break-word;
    }

    .hero-subtitle {
      margin-top: 6px;
      color: var(--muted);
      line-height: 1.35;
      font-size: 12px;
      max-width: 920px;
    }

    .nav-buttons {
      display: flex;
      gap: 6px;
    }

    .nav-button, .tab-button, .ghost-link {
      border: 0;
      font-family: inherit;
      cursor: pointer;
      transition: transform 120ms ease, opacity 120ms ease, background 120ms ease;
    }

    .nav-button {
      padding: 8px 12px;
      border-radius: 999px;
      background: var(--paper-strong);
      color: var(--text);
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.7);
    }

    .nav-button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
      transform: none;
    }

    .nav-button:not(:disabled):hover,
    .tab-button:hover,
    .ghost-link:hover {
      transform: translateY(-1px);
    }

    .hero-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 10px;
    }

    .hero-meta .badge {
      padding: 5px 8px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.68);
      border: 1px solid rgba(255, 255, 255, 0.75);
      font-size: 10px;
      color: var(--muted);
    }

    .prompt-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 12px;
    }

    .tab-button {
      padding: 7px 10px;
      border-radius: var(--radius-md);
      background: rgba(255, 255, 255, 0.72);
      color: var(--text);
      border: 1px solid rgba(20, 60, 58, 0.10);
      min-width: 108px;
      text-align: left;
    }

    .tab-button.active {
      background: var(--teal);
      color: #fffaf3;
      border-color: transparent;
    }

    .tab-button small {
      display: block;
      margin-top: 3px;
      font-size: 11px;
      line-height: 1.25;
      opacity: 0.85;
    }

    .section {
      margin-top: 12px;
      padding: 12px;
      border-radius: var(--radius-xl);
      background: rgba(255, 252, 247, 0.74);
      border: 1px solid rgba(20, 60, 58, 0.08);
    }

    .section-header {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: flex-end;
      margin-bottom: 8px;
    }

    .section-title {
      font-size: 16px;
    }

    .section-note {
      color: var(--muted);
      line-height: 1.3;
      font-size: 11px;
      max-width: 760px;
    }

    .card-grid {
      display: grid;
      gap: 10px;
      grid-template-columns: repeat(12, minmax(0, 1fr));
    }

    .panel {
      grid-column: span 12;
      padding: 12px;
      border-radius: var(--radius-lg);
      background: rgba(255, 255, 255, 0.82);
      border: 1px solid rgba(20, 60, 58, 0.08);
      min-width: 0;
    }

    .panel.half {
      grid-column: span 6;
    }

    .panel.narrow {
      grid-column: span 4;
    }

    .panel.wide {
      grid-column: span 8;
    }

    .panel.third {
      grid-column: span 4;
    }

    .panel-title {
      font-size: 13px;
      font-weight: 700;
      margin-bottom: 6px;
    }

    .panel-subtitle {
      color: var(--muted);
      margin-bottom: 8px;
      line-height: 1.3;
      font-size: 11px;
    }

    .image-grid {
      display: grid;
      gap: 8px;
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }

    .overview-grid {
      display: grid;
      gap: 8px;
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }

    .info-card {
      background: rgba(246, 240, 231, 0.82);
      border-radius: var(--radius-md);
      border: 1px solid rgba(20, 60, 58, 0.08);
      padding: 10px;
      min-width: 0;
    }

    .info-card strong {
      display: block;
      font-size: 11px;
      margin-bottom: 4px;
    }

    .info-card span {
      display: block;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.35;
      word-break: break-word;
    }

    .image-card {
      background: rgba(246, 240, 231, 0.82);
      border-radius: var(--radius-md);
      border: 1px solid rgba(20, 60, 58, 0.08);
      overflow: hidden;
    }

    .image-card img, model-viewer {
      display: block;
      width: 100%;
      background: linear-gradient(180deg, #efe6d8, #f7f2ea);
    }

    model-viewer {
      height: 240px;
      border-radius: var(--radius-md);
      overflow: hidden;
    }

    .media-caption {
      padding: 8px 10px 10px;
    }

    .media-caption strong {
      display: block;
      font-size: 11px;
      margin-bottom: 2px;
    }

    .media-caption span {
      color: var(--muted);
      font-size: 10px;
    }

    .sequence-shell {
      display: grid;
      gap: 8px;
    }

    .sequence-hero {
      overflow: hidden;
      border-radius: var(--radius-md);
      background: rgba(246, 240, 231, 0.82);
      border: 1px solid rgba(20, 60, 58, 0.08);
      min-height: 180px;
    }

    .sequence-hero img {
      display: block;
      width: 100%;
      height: auto;
    }

    .sequence-controls {
      display: grid;
      gap: 6px;
    }

    .sequence-series {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }

    .sequence-mode {
      padding: 5px 8px;
      border-radius: 999px;
      border: 1px solid rgba(20, 60, 58, 0.12);
      background: rgba(255, 255, 255, 0.76);
      cursor: pointer;
      font-family: inherit;
    }

    .sequence-mode.active {
      background: var(--accent);
      border-color: transparent;
      color: #fff7f2;
    }

    .range-row {
      display: grid;
      grid-template-columns: auto 1fr auto;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 10px;
    }

    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
    }

    .kv-list {
      display: grid;
      gap: 6px;
    }

    .kv-item {
      padding: 8px 10px;
      border-radius: var(--radius-md);
      background: rgba(13, 91, 87, 0.06);
    }

    .kv-item strong {
      display: block;
      font-size: 11px;
      margin-bottom: 3px;
    }

    .kv-item span {
      color: var(--muted);
      font-size: 11px;
      line-height: 1.3;
    }

    .ghost-link {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 7px 10px;
      border-radius: 999px;
      background: rgba(13, 91, 87, 0.08);
      color: var(--text);
      text-decoration: none;
    }

    .placeholder, .loading, .error-box {
      padding: 22px;
      text-align: center;
      color: var(--muted);
    }

    .loading strong, .error-box strong {
      display: block;
      color: var(--text);
      font-size: 16px;
      margin-bottom: 8px;
    }

    .fade-in {
      animation: fadeIn 220ms ease;
    }

    @keyframes fadeIn {
      from {
        opacity: 0;
        transform: translateY(6px);
      }
      to {
        opacity: 1;
        transform: translateY(0);
      }
    }

    @media (max-width: 1200px) {
      body {
        grid-template-columns: 280px minmax(0, 1fr);
      }

      .image-grid,
      .overview-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }

      .panel.third, .panel.narrow, .panel.wide {
        grid-column: span 6;
      }

      .panel.half {
        grid-column: span 6;
      }
    }

    @media (max-width: 920px) {
      body {
        grid-template-columns: 1fr;
      }

      .sidebar, .main {
        min-height: auto;
      }

      .sidebar {
        min-height: auto;
      }

      .hero-top {
        flex-direction: column;
      }

      .nav-buttons {
        width: 100%;
      }

      .nav-button {
        flex: 1;
      }

      .image-grid,
      .overview-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }

      .panel.half, .panel.third, .panel.narrow, .panel.wide {
        grid-column: span 6;
      }
    }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="sidebar-header">
      <div class="eyebrow">Lazy Dataset Browser</div>
      <h1 id="sidebar-title">Loading</h1>
      <p class="sidebar-subtitle" id="sidebar-subtitle">Reading dataset index...</p>
      <div class="summary-grid" id="summary-grid"></div>
    </div>
    <div class="sidebar-controls">
      <label class="search-box">
        <span>⌕</span>
        <input id="search-input" type="search" placeholder="Search object name, prompt, source prompt..." />
      </label>
      <div class="chip-row" id="dataset-chips"></div>
    </div>
    <div class="tree" id="tree"></div>
  </aside>

  <main class="main">
    <div class="main-shell">
      <div id="main-content" class="placeholder">
        <strong>Preparing browser...</strong>
      </div>
    </div>
  </main>

  <script>
    const state = {
      index: null,
      search: "",
      activeDataset: "ALL",
      selected: null,
      detail: null,
    };

    const dom = {
      sidebarTitle: document.getElementById("sidebar-title"),
      sidebarSubtitle: document.getElementById("sidebar-subtitle"),
      summaryGrid: document.getElementById("summary-grid"),
      datasetChips: document.getElementById("dataset-chips"),
      tree: document.getElementById("tree"),
      main: document.getElementById("main-content"),
      searchInput: document.getElementById("search-input"),
    };

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
    }

    function truncate(value, max = 84) {
      if (!value) return "";
      return value.length > max ? value.slice(0, max - 1) + "…" : value;
    }

    function getSelectedEntryId() {
      if (!state.selected) return null;
      return [state.selected.dataset, state.selected.objectName, state.selected.promptName].filter(Boolean).join("/");
    }

    function findEntryById(entryId) {
      return state.index?.entries.find((entry) => entry.id === entryId) || null;
    }

    function parseEntryId(entryId) {
      const [dataset, objectName, promptName] = entryId.split("/");
      return { dataset, objectName, promptName };
    }

    function setHash(selection) {
      const params = new URLSearchParams();
      if (selection?.dataset) params.set("dataset", selection.dataset);
      if (selection?.objectName) params.set("object", selection.objectName);
      if (selection?.promptName) params.set("prompt", selection.promptName);
      if (state.search) params.set("q", state.search);
      if (state.activeDataset && state.activeDataset !== "ALL") params.set("scope", state.activeDataset);
      history.replaceState(null, "", "#" + params.toString());
    }

    function restoreFromHash() {
      const raw = location.hash.startsWith("#") ? location.hash.slice(1) : "";
      const params = new URLSearchParams(raw);
      const dataset = params.get("dataset");
      const objectName = params.get("object");
      const promptName = params.get("prompt");
      const search = params.get("q") || "";
      const scope = params.get("scope") || "ALL";
      state.search = search;
      dom.searchInput.value = search;
      state.activeDataset = scope;
      if (dataset && objectName) {
        return { dataset, objectName, promptName };
      }
      return null;
    }

    function renderSummary(summary) {
      dom.summaryGrid.innerHTML = [
        ["dataset_count", "Datasets"],
        ["object_count", "Objects"],
        ["sample_count", "Samples"],
      ].map(([key, label]) => `
        <div class="summary-pill">
          <strong>${summary[key]}</strong>
          <span>${label}</span>
        </div>
      `).join("");
    }

    function renderDatasetChips() {
      const datasetNames = state.index.datasets.map((dataset) => dataset.name);
      const chips = [{ name: "ALL", label: "All" }, ...datasetNames.map((name) => ({ name, label: name }))];
      dom.datasetChips.innerHTML = chips.map((chip) => `
        <button class="chip ${state.activeDataset === chip.name ? "active" : ""}" data-dataset-scope="${escapeHtml(chip.name)}">
          ${escapeHtml(chip.label)}
        </button>
      `).join("");

      dom.datasetChips.querySelectorAll("[data-dataset-scope]").forEach((button) => {
        button.addEventListener("click", () => {
          state.activeDataset = button.dataset.datasetScope;
          renderDatasetChips();
          renderTree();
          setHash(state.selected);
        });
      });
    }

    function objectMatchesSearch(objectNode, datasetName, search) {
      if (!search) return true;
      const haystack = [
        datasetName,
        objectNode.name,
        objectNode.source_prompt || "",
        ...objectNode.prompts.map((prompt) => `${prompt.name} ${prompt.text || ""}`),
      ].join(" ").toLowerCase();
      return haystack.includes(search);
    }

    function filterPrompts(objectNode, search) {
      if (!search) return objectNode.prompts;
      const objectLevelMatch = objectMatchesSearch(objectNode, objectNode.dataset, search);
      if (objectLevelMatch) return objectNode.prompts;
      return objectNode.prompts.filter((prompt) => {
        return `${prompt.name} ${prompt.text || ""}`.toLowerCase().includes(search);
      });
    }

    function renderTree() {
      const search = state.search.trim().toLowerCase();
      const selectedId = getSelectedEntryId();

      const sections = state.index.datasets
        .filter((dataset) => state.activeDataset === "ALL" || dataset.name === state.activeDataset)
        .map((dataset) => {
          const objects = dataset.objects
            .filter((objectNode) => objectMatchesSearch(objectNode, dataset.name, search))
            .map((objectNode) => {
              const prompts = filterPrompts({ ...objectNode, dataset: dataset.name }, search);
              if (!prompts.length) return "";
              const promptHtml = prompts.map((prompt) => `
                <button class="prompt-button ${selectedId === prompt.entry_id ? "active" : ""}" data-entry-id="${escapeHtml(prompt.entry_id)}">
                  <div class="prompt-title">
                    <span>${escapeHtml(prompt.name)}</span>
                    <span class="muted">${escapeHtml(prompt.entry_id.split("/")[1])}</span>
                  </div>
                  <div class="prompt-text">${escapeHtml(truncate(prompt.text || "No prompt text", 110))}</div>
                </button>
              `).join("");

              return `
                <div class="object-card">
                  <button class="object-button" data-entry-id="${escapeHtml(objectNode.prompts[0]?.entry_id || "")}">
                    <span>${escapeHtml(objectNode.name)}</span>
                    <span class="object-meta">${objectNode.prompt_count} prompts</span>
                  </button>
                  <div class="prompt-text">${escapeHtml(truncate(objectNode.source_prompt || "No source prompt", 92))}</div>
                  <div class="object-body">${promptHtml}</div>
                </div>
              `;
            }).filter(Boolean).join("");

          if (!objects) return "";
          return `
            <section class="tree-section">
              <div class="dataset-header">
                <span>${escapeHtml(dataset.name)}</span>
                <span class="dataset-meta">${dataset.object_count} objects</span>
              </div>
              ${objects}
            </section>
          `;
        }).filter(Boolean).join("");

      dom.tree.innerHTML = sections || `
        <div class="placeholder">
          <strong>No matches</strong>
          <div>Try another keyword or dataset scope.</div>
        </div>
      `;

      dom.tree.querySelectorAll("[data-entry-id]").forEach((button) => {
        button.addEventListener("click", () => {
          const entryId = button.dataset.entryId;
          if (!entryId) return;
          const entry = parseEntryId(entryId);
          loadDetail(entry);
        });
      });
    }

    function renderLoading(message) {
      dom.main.innerHTML = `
        <div class="loading fade-in">
          <strong>${escapeHtml(message)}</strong>
          <div>Only the currently selected sample is being fetched.</div>
        </div>
      `;
    }

    function renderError(error) {
      dom.main.innerHTML = `
        <div class="error-box fade-in">
          <strong>Unable to load this sample</strong>
          <div>${escapeHtml(error?.message || String(error))}</div>
        </div>
      `;
    }

    function renderMediaCard(file, title) {
      if (!file) return "";
      return `
        <article class="image-card">
          <img src="${escapeHtml(file.url)}" alt="${escapeHtml(title)}" loading="lazy" />
          <div class="media-caption">
            <strong>${escapeHtml(title)}</strong>
            <span>${escapeHtml(file.name)} · ${escapeHtml(file.size_label)}</span>
          </div>
        </article>
      `;
    }

    function renderInfoCard(title, value) {
      return `
        <article class="info-card">
          <strong>${escapeHtml(title)}</strong>
          <span>${escapeHtml(value || "N/A")}</span>
        </article>
      `;
    }

    function renderModelCard(file, title, subtitle = "", panelClass = "") {
      if (!file) {
        return `
          <div class="panel ${escapeHtml(panelClass)}">
            <div class="panel-title">${escapeHtml(title)}</div>
            <div class="panel-subtitle">${escapeHtml(subtitle || "No model file found")}</div>
          </div>
        `;
      }

      return `
        <div class="panel ${escapeHtml(panelClass)}">
          <div class="panel-title">${escapeHtml(title)}</div>
          <div class="panel-subtitle">${escapeHtml(subtitle || file.name)}</div>
          <model-viewer
            src="${escapeHtml(file.url)}"
            camera-controls
            auto-rotate
            shadow-intensity="1"
            exposure="1"
            touch-action="pan-y"
            interpolation-decay="200"
          ></model-viewer>
          <div style="margin-top: 12px;">
            <a class="ghost-link" href="${escapeHtml(file.url)}" target="_blank" rel="noopener">Open ${escapeHtml(file.name)}</a>
          </div>
        </div>
      `;
    }

    function renderSequenceMount(id, title, note, panelClass = "") {
      return `
        <div class="panel ${escapeHtml(panelClass)}">
          <div class="panel-title">${escapeHtml(title)}</div>
          <div class="panel-subtitle">${escapeHtml(note)}</div>
          <div id="${escapeHtml(id)}"></div>
        </div>
      `;
    }

    function mountSequenceViewer(targetId, renderBundle, preferredSeries = []) {
      const mount = document.getElementById(targetId);
      if (!mount) return;

      const seriesList = renderBundle?.series || [];
      if (!seriesList.length) {
        mount.innerHTML = `<div class="muted">No frame sequence found.</div>`;
        return;
      }

      let activeSeries = seriesList.find((item) => preferredSeries.includes(item.name)) || seriesList[0];
      let frameIndex = 0;

      mount.innerHTML = `
        <div class="sequence-shell">
          <div class="sequence-hero"><img alt="${escapeHtml(activeSeries.name)}" /></div>
          <div class="sequence-controls">
            <div class="sequence-series"></div>
            <div class="range-row">
              <span data-seq-start>Frame 0</span>
              <input data-seq-range type="range" min="0" max="${Math.max(activeSeries.frames.length - 1, 0)}" value="0" />
              <span data-seq-end>${activeSeries.frames.length - 1}</span>
            </div>
            <div class="muted" data-seq-meta></div>
          </div>
        </div>
      `;

      const heroImg = mount.querySelector("img");
      const range = mount.querySelector("[data-seq-range]");
      const meta = mount.querySelector("[data-seq-meta]");
      const startLabel = mount.querySelector("[data-seq-start]");
      const endLabel = mount.querySelector("[data-seq-end]");
      const seriesContainer = mount.querySelector(".sequence-series");

      function renderSeriesButtons() {
        seriesContainer.innerHTML = seriesList.map((series) => `
          <button class="sequence-mode ${series.name === activeSeries.name ? "active" : ""}" data-series="${escapeHtml(series.name)}">
            ${escapeHtml(series.name)} <span class="muted">(${series.frame_count})</span>
          </button>
        `).join("");

        seriesContainer.querySelectorAll("[data-series]").forEach((button) => {
          button.addEventListener("click", () => {
            activeSeries = seriesList.find((series) => series.name === button.dataset.series) || activeSeries;
            frameIndex = 0;
            range.max = Math.max(activeSeries.frames.length - 1, 0);
            range.value = "0";
            endLabel.textContent = String(activeSeries.frames.length - 1);
            renderSeriesButtons();
            updateFrame();
          });
        });
      }

      function updateFrame() {
        const frame = activeSeries.frames[frameIndex];
        heroImg.src = frame.url;
        heroImg.alt = `${activeSeries.name} ${frame.index}`;
        startLabel.textContent = `Frame ${frame.index}`;
        meta.textContent = `${frame.name} · ${frame.size_label}`;
      }

      range.addEventListener("input", () => {
        frameIndex = Number(range.value);
        updateFrame();
      });

      renderSeriesButtons();
      updateFrame();
    }

    function pickDirectFileByName(group, fileName) {
      return (group?.direct_images || []).find((file) => file.name === fileName) || null;
    }

    function pickModelFile(group, preferredName = null) {
      if (!group?.direct_models?.length) return null;
      if (preferredName) {
        return group.direct_models.find((file) => file.name === preferredName) || group.direct_models[0];
      }
      return group.direct_models[0];
    }

    function renderDetail(detail) {
      const previousId = detail.neighbors?.previous;
      const nextId = detail.neighbors?.next;
      const source = detail.source_model;
      const prompt = detail.prompt;

      dom.main.innerHTML = `
        <div class="fade-in">
          <section class="hero">
            <div class="eyebrow">Directory / ${escapeHtml(detail.dataset)}</div>
            <div class="hero-top">
              <div>
                <h2 class="hero-title">${escapeHtml(detail.object_name)}</h2>
                <p class="hero-subtitle">
                  Browse one sample at a time. The page only fetches media for the current object and the selected prompt.
                </p>
              </div>
              <div class="nav-buttons">
                <button class="nav-button" id="nav-prev" ${previousId ? "" : "disabled"}>← Previous</button>
                <button class="nav-button" id="nav-next" ${nextId ? "" : "disabled"}>Next →</button>
              </div>
            </div>
            <div class="hero-meta">
              <span class="badge">${escapeHtml(detail.object_path)}</span>
              ${detail.source_prompt ? `<span class="badge">Source: ${escapeHtml(detail.source_prompt)}</span>` : ""}
              ${detail.current_prompt ? `<span class="badge">${escapeHtml(detail.current_prompt)}</span>` : ""}
              ${detail.current_prompt_text ? `<span class="badge">Target: ${escapeHtml(detail.current_prompt_text)}</span>` : ""}
            </div>
            <div class="prompt-tabs">
              ${detail.available_prompts.map((promptInfo) => `
                <button class="tab-button ${detail.current_prompt === promptInfo.name ? "active" : ""}" data-switch-prompt="${escapeHtml(promptInfo.name)}">
                  ${escapeHtml(promptInfo.name)}
                  <small>${escapeHtml(truncate(promptInfo.text || "No prompt text", 120))}</small>
                </button>
              `).join("")}
            </div>
          </section>

          <section class="section">
            <div class="section-header">
              <div>
                <h3 class="section-title">Prompt Overview</h3>
                <p class="section-note">先看 source prompt、target prompt 和 2D 结果图，再往下看 3D 相关内容。</p>
              </div>
            </div>
            <div class="overview-grid">
              ${renderInfoCard("Source Prompt", detail.source_prompt || "No source prompt available")}
              ${renderInfoCard("Target Prompt", detail.current_prompt_text || "No target prompt available")}
              ${renderInfoCard("Prompt Slot", detail.current_prompt || "N/A")}
              ${renderInfoCard("Directory", prompt?.path || "N/A")}
              ${[
                ["2d_render.png", "2D Render"],
                ["2d_mask.png", "2D Mask"],
                ["2d_edit.png", "2D Edit"],
                ["2d_visual.png", "2D Visual"],
              ].map(([name, label]) => renderMediaCard(pickDirectFileByName(prompt, name), label)).join("")}
            </div>
          </section>

          <section class="section">
            <div class="section-header">
              <div>
                <h3 class="section-title">Prompt 3D</h3>
                <p class="section-note">右侧按帧查看 render 图，左侧直接预览编辑区域 GLB。</p>
              </div>
            </div>
            <div class="card-grid">
              ${renderModelCard(
                pickModelFile(prompt, "3d_edit_region.glb"),
                "3D Edit Region",
                "Interactive preview of the selected edit region.",
                "half"
              )}
              ${renderSequenceMount(
                "prompt-sequence",
                "Prompt Render Frames",
                "Switch between render groups and scrub frame by frame.",
                "half"
              )}
            </div>
          </section>

          <section class="section">
            <div class="section-header">
              <div>
                <h3 class="section-title">Source Model</h3>
                <p class="section-note">原始模型和 source render 并列展示，不再单独拉成一整列。</p>
              </div>
            </div>
            <div class="card-grid">
              ${renderModelCard(
                pickModelFile(source, "model.glb"),
                "Source GLB",
                detail.source_prompt || "Original asset",
                "half"
              )}
              ${renderSequenceMount(
                "source-sequence",
                "Source Render Frames",
                "Drag the slider to inspect the rendered viewpoints one by one.",
                "half"
              )}
            </div>
          </section>
        </div>
      `;

      document.getElementById("nav-prev")?.addEventListener("click", () => {
        if (!previousId) return;
        loadDetail(parseEntryId(previousId));
      });
      document.getElementById("nav-next")?.addEventListener("click", () => {
        if (!nextId) return;
        loadDetail(parseEntryId(nextId));
      });
      dom.main.querySelectorAll("[data-switch-prompt]").forEach((button) => {
        button.addEventListener("click", () => {
          loadDetail({
            dataset: detail.dataset,
            objectName: detail.object_name,
            promptName: button.dataset.switchPrompt,
          });
        });
      });

      mountSequenceViewer("source-sequence", source?.render, ["render"]);
      mountSequenceViewer("prompt-sequence", prompt?.render, ["visual", "visual3d", "mask"]);
    }

    async function loadDetail(selection) {
      state.selected = selection;
      renderTree();
      renderLoading(`Loading ${selection.dataset}/${selection.objectName}/${selection.promptName || ""}`.replace(/\/$/, ""));
      setHash(selection);

      try {
        const params = new URLSearchParams({
          dataset: selection.dataset,
          object: selection.objectName,
        });
        if (selection.promptName) params.set("prompt", selection.promptName);
        const response = await fetch(`/api/object?${params.toString()}`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const detail = await response.json();
        state.detail = detail;
        renderDetail(detail);
      } catch (error) {
        renderError(error);
      }
    }

    async function boot() {
      try {
        const response = await fetch("/api/index");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        state.index = await response.json();

        dom.sidebarTitle.textContent = state.index.title;
        dom.sidebarSubtitle.textContent = state.index.data_root;
        renderSummary(state.index.summary);
        const restored = restoreFromHash();
        renderDatasetChips();
        renderTree();

        let initialSelection = restored;
        if (!initialSelection && state.index.default_entry_id) {
          initialSelection = parseEntryId(state.index.default_entry_id);
        }
        if (initialSelection) {
          await loadDetail(initialSelection);
        } else {
          dom.main.innerHTML = `
            <div class="placeholder fade-in">
              <strong>No prompt samples found</strong>
              <div>This directory did not expose any <code>prompt_x</code> entries.</div>
            </div>
          `;
        }
      } catch (error) {
        renderError(error);
      }
    }

    dom.searchInput.addEventListener("input", (event) => {
      state.search = event.target.value || "";
      renderTree();
      setHash(state.selected);
    });

    window.addEventListener("hashchange", () => {
      if (!state.index) return;
      const restored = restoreFromHash();
      renderDatasetChips();
      renderTree();
      if (!restored) return;
      const selectedId = getSelectedEntryId();
      const restoredId = [restored.dataset, restored.objectName, restored.promptName].filter(Boolean).join("/");
      if (selectedId !== restoredId) {
        loadDetail(restored);
      }
    });

    boot();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Browse Edit3D-Bench style datasets in a local web UI.")
    parser.add_argument("--data_root", type=str, required=True, help="Dataset root path")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8766, help="Port to serve")
    args = parser.parse_args()

    data_index = DatasetIndex(args.data_root)

    print(f"Dataset root: {data_index.root}")
    print(f"Datasets: {data_index.index_payload['summary']['dataset_count']}")
    print(f"Objects: {data_index.index_payload['summary']['object_count']}")
    print(f"Samples: {data_index.index_payload['summary']['sample_count']}")
    browser_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"Web UI: http://{browser_host}:{args.port}")
    print("Press Ctrl+C to stop.")

    with DatasetBrowserServer((args.host, args.port), data_index) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()

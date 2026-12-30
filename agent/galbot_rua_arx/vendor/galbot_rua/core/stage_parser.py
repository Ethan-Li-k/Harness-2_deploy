"""Streaming Incremental Python AST Stage Chunker & JSON Code Extractor for SSE Pipelines."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import re

_STAGE_RE = re.compile(r"^\s*#\s*@(?:stage|phase)\s*[:\-]?\s*(.+?)\s*$", re.IGNORECASE)
_FINISH_RE = re.compile(r"^\s*(?:#\s*@finish\b|DUPLEX_FINISH\b)", re.IGNORECASE)
_FENCE_START_RE = re.compile(r"^\s*```(?:python|py)?\s*$", re.IGNORECASE)
_FENCE_INLINE_START_RE = re.compile(r"^(?P<prose>.*?)```(?:python|py)?(?P<rest>.*)$", re.IGNORECASE)
_FENCE_END_RE = re.compile(r"^\s*```\s*$")
_FENCE_INLINE_END_RE = re.compile(r"^(?P<before>.*?)```\s*$")


@dataclass(frozen=True)
class CodeStage:
    index: int
    label: str
    code: str
    is_final_flush: bool = False


def _is_valid_nonempty_python(src: str) -> bool:
    stripped = src.strip()
    if not stripped:
        return False
    lines = [ln for ln in stripped.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return False
    try:
        tree = ast.parse(stripped)
        return bool(tree.body)
    except SyntaxError:
        return False


def _has_robo_call(src: str) -> bool:
    return "robo." in src


class StreamingPythonChunker:
    """Incrementally parses streamed SSE text into AST-validated executable Python CodeStages."""

    def __init__(self, *, expect_fenced: bool = True, auto_split_without_markers: bool = False) -> None:
        self.expect_fenced = bool(expect_fenced)
        self.auto_split_without_markers = bool(auto_split_without_markers)
        self._line_buf: str = ""
        self._in_code: bool = not expect_fenced
        self._saw_fence: bool = False
        self._saw_stage_marker: bool = False
        self._cur_label: str = "stage_1"
        self._cur_lines: list[str] = []
        self._emitted_count: int = 0
        self.finish_requested: bool = False
        self.finish_summary: str = ""
        self.non_code_lines: list[str] = []

    def _emit_current(self, *, is_final: bool = False) -> CodeStage | None:
        raw = "\n".join(self._cur_lines).strip()
        if not raw:
            self._cur_lines = []
            return None
        if not _is_valid_nonempty_python(raw):
            if is_final:
                self._cur_lines = []
            return None
        self._emitted_count += 1
        stage = CodeStage(
            index=self._emitted_count,
            label=self._cur_label or f"stage_{self._emitted_count}",
            code=raw,
            is_final_flush=is_final,
        )
        self._cur_lines = []
        return stage

    def _process_line(self, line: str) -> list[CodeStage]:
        emitted: list[CodeStage] = []
        if _FINISH_RE.match(line):
            self.finish_requested = True
            self.finish_summary = line.strip()
            if self._in_code:
                st = self._emit_current(is_final=False)
                if st is not None:
                    emitted.append(st)
            return emitted

        if self.expect_fenced:
            if not self._in_code:
                if _FENCE_START_RE.match(line):
                    self._in_code = True
                    self._saw_fence = True
                    return emitted
                m_inl = _FENCE_INLINE_START_RE.match(line)
                if m_inl:
                    prose = m_inl.group("prose").strip()
                    if prose:
                        self.non_code_lines.append(prose)
                    self._in_code = True
                    self._saw_fence = True
                    rest = m_inl.group("rest")
                    if rest.strip():
                        return self._process_line(rest)
                    return emitted
                if line.strip():
                    self.non_code_lines.append(line.strip())
                return emitted
            if _FENCE_END_RE.match(line):
                st = self._emit_current(is_final=False)
                if st is not None:
                    emitted.append(st)
                self._in_code = False
                return emitted
            m_end = _FENCE_INLINE_END_RE.match(line)
            if m_end and "```" not in m_end.group("before"):
                before = m_end.group("before")
                if before.strip():
                    emitted.extend(self._process_line(before))
                st = self._emit_current(is_final=False)
                if st is not None:
                    emitted.append(st)
                self._in_code = False
                return emitted

        m = _STAGE_RE.match(line)
        if m:
            self._saw_stage_marker = True
            st = self._emit_current(is_final=False)
            if st is not None:
                emitted.append(st)
            self._cur_label = m.group(1).strip()[:80]
            return emitted

        if (
            self.auto_split_without_markers
            and not self._saw_stage_marker
            and not line.strip()
            and self._cur_lines
        ):
            candidate = "\n".join(self._cur_lines).strip()
            if _has_robo_call(candidate) and _is_valid_nonempty_python(candidate):
                self._cur_label = f"block_{self._emitted_count + 1}"
                st = self._emit_current(is_final=False)
                if st is not None:
                    emitted.append(st)
                return emitted

        self._cur_lines.append(line)
        return emitted

    def feed(self, delta: str) -> list[CodeStage]:
        if not delta:
            return []
        self._line_buf += delta
        out: list[CodeStage] = []
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            out.extend(self._process_line(line.rstrip("\r")))
        return out

    def finish(self) -> list[CodeStage]:
        out: list[CodeStage] = []
        if self._line_buf:
            tail = self._line_buf.rstrip("\r")
            self._line_buf = ""
            out.extend(self._process_line(tail))
        if self._cur_lines:
            st = self._emit_current(is_final=True)
            if st is not None:
                out.append(st)
        return out


class StreamingJsonCodeExtractor:
    """Incrementally extracts and unescapes the `"code"` string value from streamed tool JSON arguments."""

    def __init__(self, target_key: str = "code") -> None:
        self.target_key = target_key
        self._state = "WAIT_OBJ"
        self._key_buf: list[str] = []
        self._key_esc = False
        self._key_u_rem = 0
        self._key_u_buf = ""
        self._code_esc = False
        self._code_u_rem = 0
        self._code_u_buf = ""
        self._skip_in_str = False
        self._skip_esc = False
        self._skip_depth = 0
        self._cur_key = ""
        self.started: bool = False
        self.finished: bool = False

    @staticmethod
    def _unescape_simple(ch: str) -> str:
        return {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", '"': '"', "\\": "\\", "/": "/"}.get(ch, ch)

    def feed(self, delta: str) -> str:
        if not delta or self._state == "DONE":
            return ""
        out: list[str] = []
        for ch in delta:
            st = self._state
            if st == "DONE":
                break
            if st == "WAIT_OBJ":
                if ch == "{":
                    self._state = "WAIT_KEY"
                continue
            if st == "WAIT_KEY":
                if ch == '"':
                    self._key_buf = []
                    self._key_esc = False
                    self._key_u_rem = 0
                    self._key_u_buf = ""
                    self._state = "IN_KEY"
                elif ch == "}":
                    self._state = "DONE"
                continue
            if st == "IN_KEY":
                if self._key_u_rem > 0:
                    self._key_u_buf += ch
                    self._key_u_rem -= 1
                    if self._key_u_rem == 0:
                        try:
                            self._key_buf.append(chr(int(self._key_u_buf, 16)))
                        except ValueError:
                            pass
                        self._key_u_buf = ""
                    continue
                if self._key_esc:
                    self._key_esc = False
                    if ch == "u":
                        self._key_u_rem = 4
                        self._key_u_buf = ""
                    else:
                        self._key_buf.append(self._unescape_simple(ch))
                    continue
                if ch == "\\":
                    self._key_esc = True
                    continue
                if ch == '"':
                    self._cur_key = "".join(self._key_buf)
                    self._state = "WAIT_COLON"
                    continue
                self._key_buf.append(ch)
                continue
            if st == "WAIT_COLON":
                if ch == ":":
                    self._state = "WAIT_VAL"
                continue
            if st == "WAIT_VAL":
                if ch in " \t\r\n":
                    continue
                if self._cur_key == self.target_key and ch == '"':
                    self._state = "IN_CODE"
                    self.started = True
                    self._code_esc = False
                    self._code_u_rem = 0
                    self._code_u_buf = ""
                    continue
                self._state = "SKIP_VAL"
                self._skip_in_str = (ch == '"')
                self._skip_esc = False
                self._skip_depth = 1 if ch in "{[" else 0
                continue
            if st == "IN_CODE":
                if self._code_u_rem > 0:
                    self._code_u_buf += ch
                    self._code_u_rem -= 1
                    if self._code_u_rem == 0:
                        try:
                            out.append(chr(int(self._code_u_buf, 16)))
                        except ValueError:
                            pass
                        self._code_u_buf = ""
                    continue
                if self._code_esc:
                    self._code_esc = False
                    if ch == "u":
                        self._code_u_rem = 4
                        self._code_u_buf = ""
                    else:
                        out.append(self._unescape_simple(ch))
                    continue
                if ch == "\\":
                    self._code_esc = True
                    continue
                if ch == '"':
                    self.finished = True
                    self._state = "DONE"
                    continue
                out.append(ch)
                continue
            if st == "SKIP_VAL":
                if self._skip_in_str:
                    if self._skip_esc:
                        self._skip_esc = False
                    elif ch == "\\":
                        self._skip_esc = True
                    elif ch == '"':
                        self._skip_in_str = False
                    continue
                if ch == '"':
                    self._skip_in_str = True
                    self._skip_esc = False
                elif ch in "{[":
                    self._skip_depth += 1
                elif ch in "}]":
                    if self._skip_depth > 0:
                        self._skip_depth -= 1
                    elif ch == "}":
                        self._state = "DONE"
                elif ch == "," and self._skip_depth == 0:
                    self._state = "WAIT_KEY"
        return "".join(out)


__all__ = ["CodeStage", "StreamingJsonCodeExtractor", "StreamingPythonChunker"]

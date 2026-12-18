# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic metric extractors and sanity checks for PLE deliverables."""

from __future__ import annotations

import atexit
import csv
import importlib
import json
import math
import os
import re
import shutil
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

XLSX_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME|NaN)\b")
NONFINITE_RE = re.compile(r"\b(?:inf|infinity|nan)\b", re.IGNORECASE)

# PLE tasks often ask for one `submission.zip` holding several workbooks,
# drawings and PDFs. The pre-check sees only the archive unless its members are
# expanded, so an empty or half-built bundle would otherwise pass silently.
ARCHIVE_SUFFIXES = (".zip",)
ARCHIVE_MAX_MEMBERS = 200
ARCHIVE_MAX_MEMBER_BYTES = 64 * 1024 * 1024
ARCHIVE_MAX_TOTAL_BYTES = 256 * 1024 * 1024

# EXPRESS-rule validation is ~40x slower than parsing: a 200 KiB model takes
# several seconds, and the whole precheck must finish within its 45 s budget.
# Larger files keep the cheaper header/entity checks instead of risking a
# timeout that would abort every deliverable check.
IFC_EXPRESS_MAX_BYTES = 1024 * 1024


def _opt_import(name: str) -> Any:
  try:
    return __import__(name)
  except Exception:
    return None


def _opt_module(name: str) -> Any:
  """Imports a dotted submodule (unlike `__import__`, which returns the root)."""
  try:
    return importlib.import_module(name)
  except Exception:
    return None


_RANGE_RE = re.compile(
    r"^\s*-?\d+(?:\.\d+)?\s*(?:-|\u2013|\u2014|to)\s*\d+(?:\.\d+)?"
)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_MIXED_FRACTION_RE = re.compile(r"(-?\d+)\s+(\d+)/(\d+)(?![\d/])")
_FRACTION_RE = re.compile(r"(-?\d+)/(\d+)(?![\d/])")


def _parse_number(val: Any) -> float:
  """Parses one number from a cell or text, refusing ambiguous readings.

  "1/4 in" is 0.25 and "1 1/4" is 1.25. A range like "10-15" raises instead
  of silently returning its first end.
  """
  if isinstance(val, (int, float)) and not isinstance(val, bool):
    return float(val)
  text = str(val).replace(",", "")
  if _RANGE_RE.match(text):
    raise ValueError(f"Ambiguous range, not a single value: {val!r}")
  m = _NUMBER_RE.search(text)
  if not m:
    raise ValueError(f"No numeric value found in {val!r}")
  mixed = _MIXED_FRACTION_RE.match(text, m.start())
  if mixed:
    whole, num, den = int(mixed.group(1)), int(mixed.group(2)), int(mixed.group(3))
    if den:
      sign = -1.0 if mixed.group(1).startswith("-") else 1.0
      return sign * (abs(whole) + num / den)
  frac = _FRACTION_RE.match(text, m.start())
  if frac and int(frac.group(2)):
    return int(frac.group(1)) / int(frac.group(2))
  return float(m.group(0))


def _empty_cell_message(
    openpyxl: Any, path: str, sheet_name: str, cell_ref: str
) -> str:
  """Explains an empty cell, flagging formulas that were never calculated."""
  base = f"Empty cell {sheet_name}!{cell_ref} in {path}"
  try:
    wb = openpyxl.load_workbook(path, data_only=False, read_only=True)
    try:
      ws = wb[sheet_name] if sheet_name else wb.active
      raw = ws[cell_ref].value
    finally:
      wb.close()
    if isinstance(raw, str) and raw.startswith("="):
      return (
          f"{base}: it holds the formula {raw!r} but no calculated value is "
          "cached (the workbook was written without being opened in a "
          "spreadsheet app). Recalculate it, for example with LibreOffice "
          "headless, or write the computed number as a value."
      )
  except Exception:
    pass
  return base


def _extract_xlsx(path: str, fragment: str, query: dict[str, list[str]]) -> tuple[float, str | None]:
  openpyxl = _opt_import("openpyxl")
  if openpyxl is None:
    raise RuntimeError("openpyxl not installed in task container")
  wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
  try:
    if "!" in fragment:
      sheet_name, cell_ref = fragment.split("!", 1)
      ws = wb[sheet_name] if sheet_name else wb.active
      val = ws[cell_ref].value
      if val is None:
        raise ValueError(_empty_cell_message(openpyxl, path, sheet_name, cell_ref))
      return _parse_number(val), None
    ws = wb[fragment] if fragment else wb.active
    row_q = (query.get("row") or [""])[0].strip().lower()
    col_q = (query.get("col") or [""])[0].strip().lower()
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
      raise ValueError(f"Empty sheet in {path}")
    col_idx = None
    if col_q:
      for r in rows[:5]:
        for idx, cell in enumerate(r):
          if cell is not None and col_q in str(cell).strip().lower():
            col_idx = idx
            break
        if col_idx is not None:
          break
    for r in rows:
      joined = " ".join(str(c) for c in r if c is not None).lower()
      if row_q and row_q in joined:
        if col_idx is not None and col_idx < len(r) and r[col_idx] is not None:
          return _parse_number(r[col_idx]), None
        for cell in reversed(r):
          if cell is not None:
            try:
              return _parse_number(cell), None
            except ValueError:
              continue
    raise ValueError(f"Row {row_q!r} / col {col_q!r} not found in {path}")
  finally:
    wb.close()


def _extract_json(path: str, fragment: str) -> tuple[float, str | None]:
  with open(path, "r", encoding="utf-8") as fh:
    cur: Any = json.load(fh)
  unit: str | None = None
  for part in [p for p in fragment.split(".") if p]:
    if isinstance(cur, list) and part.isdigit():
      cur = cur[int(part)]
    elif isinstance(cur, dict) and part in cur:
      cur = cur[part]
    else:
      raise KeyError(f"JSON path {fragment!r} missing {part!r} in {path}")
  if isinstance(cur, dict) and "value" in cur:
    unit = str(cur.get("unit") or "") or None
    cur = cur["value"]
  return _parse_number(cur), unit


def _csv_col_query(query: dict[str, list[str]]) -> str:
  return (
      (query.get("col") or query.get("column") or [""])[0]
      .strip()
      .lower()
  )


def _extract_csv(path: str, query: dict[str, list[str]]) -> tuple[float, str | None]:
  row_q = (query.get("row") or [""])[0].strip().lower()
  col_q = _csv_col_query(query)
  with open(path, "r", encoding="utf-8", newline="") as fh:
    rows = list(csv.reader(fh))
  if not rows:
    raise ValueError(f"Empty CSV: {path}")
  headers = [h.strip().lower() for h in rows[0]]
  col_idx = headers.index(col_q) if col_q in headers else None
  for r in rows[1:]:
    if not row_q or any(row_q in c.lower() for c in r):
      target = r[col_idx] if (col_idx is not None and col_idx < len(r)) else r[-1]
      return _parse_number(target), None
  raise ValueError(f"CSV row {row_q!r} / col {col_q!r} not found in {path}")


def _extract_csv_column(
    path: str, query: dict[str, list[str]]
) -> tuple[list[float], str | None]:
  col_q = _csv_col_query(query)
  with open(path, "r", encoding="utf-8", newline="") as fh:
    rows = list(csv.reader(fh))
  if not rows:
    raise ValueError(f"Empty CSV: {path}")
  headers = [h.strip().lower() for h in rows[0]]
  if col_q not in headers:
    raise ValueError(f"CSV column {col_q!r} not found in {path}")
  col_idx = headers.index(col_q)
  values: list[float] = []
  for r in rows[1:]:
    if col_idx < len(r) and str(r[col_idx]).strip() != "":
      values.append(_parse_number(r[col_idx]))
  if not values:
    raise ValueError(f"CSV column {col_q!r} has no values in {path}")
  return values, None


def _read_pdf_text(path: str) -> str:
  pypdf = _opt_import("pypdf") or _opt_import("PyPDF2")
  if pypdf is not None:
    reader = pypdf.PdfReader(path)
    return "\n".join((p.extract_text() or "") for p in reader.pages)
  fitz = _opt_import("fitz")
  if fitz is not None:
    doc = fitz.open(path)
    try:
      return "\n".join(page.get_text() for page in doc)
    finally:
      doc.close()
  raise RuntimeError("Neither pypdf nor PyMuPDF installed in task container")


def _read_docx_text(path: str) -> str:
  docx = _opt_import("docx")
  if docx is not None:
    d = docx.Document(path)
    parts = [p.text for p in d.paragraphs if p.text]
    for tbl in d.tables:
      for row in tbl.rows:
        parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts)
  with zipfile.ZipFile(path, "r") as zf:
    root = ET.fromstring(zf.read("word/document.xml"))
  return " ".join(t.text for t in root.iter() if t.text)


def _extract_regex(text: str, query: dict[str, list[str]], path: str) -> tuple[float, str | None]:
  pattern = (query.get("regex") or [""])[0]
  if not pattern:
    raise ValueError(f"Missing ?regex=... in source_ref for {path}")
  m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
  if not m:
    raise ValueError(f"Pattern {pattern!r} not matched in {path}")
  val = _parse_number(m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0))
  unit = m.group(2).strip() if m.lastindex and m.lastindex >= 2 and m.group(2) else None
  return val, unit


def _extract_ifc(path: str, fragment: str, query: dict[str, list[str]]) -> tuple[float, str | None]:
  ifcopenshell = _opt_import("ifcopenshell")
  if ifcopenshell is None:
    raise RuntimeError("ifcopenshell not installed in task container")
  model = ifcopenshell.open(path)
  entity_type = fragment or "IfcProduct"
  pset_prop = next(iter(query.keys()), "")
  if "." not in pset_prop:
    raise ValueError(f"IFC query must be ?PsetName.PropName, got {pset_prop!r}")
  pset_name, prop_name = pset_prop.split(".", 1)
  for elem in model.by_type(entity_type):
    for rel in getattr(elem, "IsDefinedBy", ()) or ():
      pdef = getattr(rel, "RelatingPropertyDefinition", None)
      if pdef and getattr(pdef, "Name", None) == pset_name:
        for prop in getattr(pdef, "HasProperties", ()) or ():
          if getattr(prop, "Name", None) == prop_name:
            nv = getattr(prop, "NominalValue", None)
            if nv is not None:
              return _parse_number(getattr(nv, "wrappedValue", nv)), None
  raise ValueError(f"IFC property {pset_name}.{prop_name} on {entity_type} not found in {path}")


def _parse_query(raw_query: str) -> dict[str, list[str]]:
  """Parses query pairs with percent-decoding while preserving literal `+` in regexes."""
  out: dict[str, list[str]] = {}
  for part in (raw_query or "").split("&"):
    if not part:
      continue
    if "=" in part:
      k, v = part.split("=", 1)
    else:
      k, v = part, ""
    out.setdefault(urllib.parse.unquote(k), []).append(urllib.parse.unquote(v))
  return out


def _ref_path_from_url(parsed: urllib.parse.ParseResult) -> str:
  """Returns the local filesystem path from a source_ref URI.

  `scheme:///abs/path` is absolute; `scheme://relative/path` is accepted as a
  workdir-relative path (the netloc is the first path component).
  """
  if parsed.netloc and parsed.netloc.lower() != "localhost":
    return f"{parsed.netloc}{parsed.path}"
  return parsed.path


def _resolve_ref_path(path: str, base_dir: str | None = None) -> str:
  """Resolves an absolute or relative deliverable path from a source_ref."""
  if os.path.isabs(path):
    candidates = [path]
  else:
    candidates = []
    if base_dir:
      candidates.append(os.path.join(base_dir, path))
    candidates.append(os.path.join(os.getcwd(), path))
    candidates.append(path)
  for candidate in candidates:
    if os.path.isfile(candidate):
      return candidate
  raise FileNotFoundError(f"Deliverable not found for source_ref: {path}")


def extract_from_source_ref(
    source_ref: str, base_dir: str | None = None
) -> tuple[float, str | None]:
  """Extracts `(numeric_value, optional_unit)` from a deliverable `source_ref` URI."""
  parsed = urllib.parse.urlparse(source_ref)
  scheme = parsed.scheme.lower()
  path = _resolve_ref_path(_ref_path_from_url(parsed), base_dir)
  query = _parse_query(parsed.query)
  fragment = urllib.parse.unquote(parsed.fragment)
  if scheme in ("xlsx", "xlsm"):
    return _extract_xlsx(path, fragment, query)
  if scheme == "json":
    return _extract_json(path, fragment)
  if scheme == "csv":
    return _extract_csv(path, query)
  if scheme == "pdf":
    return _extract_regex(_read_pdf_text(path), query, path)
  if scheme == "docx":
    return _extract_regex(_read_docx_text(path), query, path)
  if scheme == "ifc":
    return _extract_ifc(path, fragment, query)
  raise ValueError(f"Unsupported source_ref scheme: {scheme!r}")


def extract_values_from_source_ref(
    source_ref: str, base_dir: str | None = None
) -> tuple[list[float], str | None]:
  """Extracts one value, or every data row for a whole-column CSV ref.

  A `csv://...?column=<header>` (or `col=`) reference without `row=` covers
  all data rows in that column, so a single input to a `reduce` can summarize
  a whole schedule without listing one URI per row.
  """
  parsed = urllib.parse.urlparse(source_ref)
  if parsed.scheme.lower() == "csv":
    path = _resolve_ref_path(_ref_path_from_url(parsed), base_dir)
    query = _parse_query(parsed.query)
    row_q = (query.get("row") or [""])[0].strip()
    col_q = _csv_col_query(query)
    if not row_q and col_q:
      return _extract_csv_column(path, query)
  value, unit = extract_from_source_ref(source_ref, base_dir)
  return [float(value)], unit


_STEP_DEF_RE = re.compile(r"^#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*)\)\s*;\s*$", re.S)
_STEP_STR_RE = re.compile(r"'(?:''|[^'])*'")
_STEP_REF_RE = re.compile(r"#(\d+)")
# Entities whose trailing (...) list argument holds entity references, not scalars.
_STEP_REF_LIST_TYPES = {
    "IFCSHAPEREPRESENTATION",
    "IFCPRODUCTDEFINITIONSHAPE",
    "IFCUNITASSIGNMENT",
    "IFCRELAGGREGATES",
    "IFCRELCONTAINEDINSPATIALSTRUCTURE",
    "IFCRELDEFINESBYPROPERTIES",
    "IFCPROPERTYSET",
    "IFCPROJECT",
}


def _iter_step_statements(data_block: str) -> list[str]:
  """Splits a STEP DATA block on `;`, ignoring `;` inside strings and `/* */` comments."""
  stmts: list[str] = []
  buf: list[str] = []
  i, n = 0, len(data_block)
  in_str = False
  while i < n:
    ch = data_block[i]
    if in_str:
      buf.append(ch)
      if ch == "'":
        if i + 1 < n and data_block[i + 1] == "'":
          buf.append("'")
          i += 2
          continue
        in_str = False
      i += 1
    elif ch == "'":
      in_str = True
      buf.append(ch)
      i += 1
    elif ch == "/" and i + 1 < n and data_block[i + 1] == "*":
      end = data_block.find("*/", i + 2)
      i = n if end == -1 else end + 2
      buf.append(" ")
    elif ch == ";":
      s = "".join(buf).strip()
      if s:
        stmts.append(s)
      buf.clear()
      i += 1
    else:
      buf.append(ch)
      i += 1
  s = "".join(buf).strip()
  if s:
    stmts.append(s)
  return stmts


def _check_ifc_step_stdlib(path: str) -> list[str]:
  """Lightweight ISO-10303-21 STEP validator when ifcopenshell is absent."""
  errors: list[str] = []
  with open(path, "r", encoding="utf-8", errors="replace") as fh:
    raw = fh.read()
  stripped = raw.strip()
  if not stripped.startswith("ISO-10303-21;") or not stripped.endswith(
      "END-ISO-10303-21;"
  ):
    return [f"IFC missing ISO-10303-21 header/footer: {path}"]
  m_data = re.search(r"\bDATA\s*;(.*?)\bENDSEC\s*;", raw, re.S)
  if not m_data:
    return [f"IFC missing DATA; ... ENDSEC; section: {path}"]

  data_block = m_data.group(1)
  defined: set[int] = set()
  entities: list[tuple[int, str, str]] = []
  has_project = False
  has_units = False
  for s in _iter_step_statements(data_block):
    m = _STEP_DEF_RE.match(s + ";")
    if not m:
      errors.append(f"IFC malformed STEP entity in {path}: {s[:80]!r}")
      break
    eid, etype, args = int(m.group(1)), m.group(2).upper(), m.group(3)
    if eid in defined:
      errors.append(f"IFC duplicate entity #{eid} in {path}")
    defined.add(eid)
    entities.append((eid, etype, args))
    if etype == "IFCPROJECT":
      has_project = True
    elif etype == "IFCUNITASSIGNMENT":
      has_units = True

  if not has_project:
    errors.append(f"IFC missing IFCPROJECT: {path}")
  if not has_units:
    errors.append(f"IFC missing IfcUnitAssignment: {path}")

  for eid, etype, args in entities:
    no_strings = _STEP_STR_RE.sub("''", args)
    for ref in _STEP_REF_RE.findall(no_strings):
      if int(ref) not in defined:
        errors.append(
            f"IFC #{eid} ({etype}) references undefined #{ref} in {path}"
        )
        break
    if etype in _STEP_REF_LIST_TYPES:
      # Catch bare integers inside flat reference lists like (23) instead of (#23).
      for lst in re.finditer(r"(?<!\()\(([^()]+)\)(?!\))", no_strings):
        items = [x.strip() for x in lst.group(1).split(",") if x.strip()]
        if items and all(re.fullmatch(r"(?:#\d+|\d+)", x) for x in items):
          bad = [x for x in items if not x.startswith("#")]
          if bad:
            errors.append(
                f"IFC #{eid} ({etype}) has unprefixed entity reference(s) "
                f"{bad} (missing '#') in {path}"
            )
            break
  return errors


def _ifc_express_errors(model: Any, path: str) -> list[str]:
  """Runs IFC schema/EXPRESS validation and reports the first violations.

  The grader rejects a model with `ERR_VALIDATE` when `ifcopenshell.validate`
  finds EXPRESS-rule violations, which the cheaper attribute checks miss. This
  mirrors that call so the worker sees the same failure.

  Args:
    model: An open `ifcopenshell.file`.
    path: File name used in the message.

  Returns:
    One summary string when violations exist, otherwise an empty list. When
    the installed `ifcopenshell.validate` API is unavailable or fails, returns
    an empty list: a validator we cannot run must not fail a deliverable.
  """
  validate = _opt_module("ifcopenshell.validate")
  if validate is None:
    return []
  try:
    logger = validate.json_logger()
  except Exception:
    return []
  try:
    validate.validate(model, logger, express_rules=True)
  except TypeError:
    try:
      validate.validate(model, logger)
    except Exception:
      return []
  except Exception:
    return []
  statements = getattr(logger, "statements", None) or []
  errors = [
      s for s in statements
      if isinstance(s, dict) and str(s.get("level", "")).lower() == "error"
  ]
  if not errors:
    return []
  first = " ".join(
      str(errors[0].get("message") or errors[0].get("msg") or "").split()
  )
  more = len(errors) - 1
  suffix = f" (and {more} more)" if more > 0 else ""
  return [
      f"INVALID IFC SCHEMA: {len(errors)} EXPRESS violation(s) in {path}; "
      f"first: {first[:300]}{suffix}"
  ]


def _safe_member_name(name: str) -> str:
  """Returns a normalised relative member path, or "" if it escapes the root."""
  if not name or name.endswith(("/", "\\")):
    return ""
  norm = os.path.normpath(name.replace("\\", "/"))
  if os.path.isabs(norm) or norm == ".." or norm.startswith("../"):
    return ""
  return norm


def expand_archives(paths: list[str]) -> tuple[list[str], list[str]]:
  """Extracts the members of `.zip` deliverables so they can be checked.

  Args:
    paths: Candidate deliverable paths; non-archive entries are ignored.

  Returns:
    A tuple `(member_paths, errors)`. `member_paths` are the extracted files,
    in a temporary directory that is removed when the interpreter exits.
    `errors` are structural failures (empty, oversized, corrupt or unsafe).
  """
  member_paths: list[str] = []
  errors: list[str] = []
  for path in paths:
    if not os.path.isfile(path) or not path.lower().endswith(ARCHIVE_SUFFIXES):
      continue
    try:
      with zipfile.ZipFile(path, "r") as zf:
        members = [i for i in zf.infolist() if not i.is_dir()]
        if not members:
          errors.append(f"EMPTY ARCHIVE ({path}): no files inside")
          continue
        if len(members) > ARCHIVE_MAX_MEMBERS:
          errors.append(
              f"ARCHIVE TOO LARGE ({path}): {len(members)} members "
              f"(limit {ARCHIVE_MAX_MEMBERS})"
          )
          continue
        total = sum(max(0, int(i.file_size)) for i in members)
        if total > ARCHIVE_MAX_TOTAL_BYTES:
          errors.append(
              f"ARCHIVE TOO LARGE ({path}): {total} uncompressed bytes "
              f"(limit {ARCHIVE_MAX_TOTAL_BYTES})"
          )
          continue
        dest = tempfile.mkdtemp(
            prefix=os.path.splitext(os.path.basename(path))[0] + "_"
        )
        atexit.register(shutil.rmtree, dest, True)
        for info in members:
          rel = _safe_member_name(info.filename)
          if not rel:
            errors.append(f"UNSAFE ARCHIVE MEMBER ({path}): {info.filename}")
            continue
          if info.file_size > ARCHIVE_MAX_MEMBER_BYTES:
            errors.append(
                f"ARCHIVE MEMBER TOO LARGE ({path}): {info.filename} "
                f"({info.file_size} bytes)"
            )
            continue
          out = os.path.join(dest, rel)
          os.makedirs(os.path.dirname(out) or dest, exist_ok=True)
          with zf.open(info) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
          member_paths.append(out)
    except (zipfile.BadZipFile, OSError) as exc:
      errors.append(f"INVALID ARCHIVE ({path}): {exc}")
  return member_paths, errors


def _sanity_check_path(path: str, openpyxl: Any, ifcopenshell: Any) -> list[str]:
  """Checks one file; raises if it cannot be read at all."""
  errors: list[str] = []
  ext = os.path.splitext(path)[1].lower()
  if ext in (".xlsx", ".xlsm") and openpyxl is not None:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
      for sheet in wb.sheetnames:
        ws = wb[sheet]
        for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
          for c_idx, val in enumerate(row, start=1):
            if isinstance(val, str) and val.strip() in XLSX_ERRORS:
              errors.append(f"Excel error {val.strip()} at {path}#{sheet}!R{r_idx}C{c_idx}")
              break
            if isinstance(val, float) and not math.isfinite(val):
              errors.append(
                  f"Non-finite number {val} at {path}#{sheet}!R{r_idx}C{c_idx}"
              )
            elif isinstance(val, str) and NONFINITE_RE.search(val):
              errors.append(
                  f"Non-finite text {val.strip()!r} at {path}#{sheet}!R{r_idx}C{c_idx}"
              )
    finally:
      wb.close()
  elif ext in (".csv", ".tsv"):
    try:
      with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t" if ext == ".tsv" else ","))
    except (OSError, UnicodeDecodeError):
      return errors
    for r_idx, row in enumerate(rows, start=1):
      for c_idx, val in enumerate(row, start=1):
        if NONFINITE_RE.search(val or ""):
          errors.append(
              f"Non-finite text {val.strip()!r} at {path}!R{r_idx}C{c_idx}"
          )
  elif ext == ".pdf":
    try:
      txt = _read_pdf_text(path)
      if txt.strip() and PLACEHOLDER_RE.search(txt):
        errors.append(f"PDF contains placeholder text (TODO/TBD/NaN): {path}")
    except RuntimeError:
      pass
  elif ext == ".ifc":
    if ifcopenshell is not None:
      try:
        model = ifcopenshell.open(path)
        if not model.by_type("IfcUnitAssignment"):
          errors.append(f"IFC missing IfcUnitAssignment: {path}")
        elif os.path.getsize(path) <= IFC_EXPRESS_MAX_BYTES:
          errors.extend(_ifc_express_errors(model, path))
      except Exception as exc:
        errors.append(f"IFC failed to parse ({exc}): {path}")
    else:
      errors.extend(_check_ifc_step_stdlib(path))
  return errors


_METRIC_REL_TOL = 1e-6
_METRIC_REDUCERS = ("sum", "min", "max", "mean", "count", "product")


def _metric_close_tol(
    reported: Any, computed: Any, rtol: float, atol: float
) -> bool:
  if isinstance(reported, bool) or not isinstance(reported, (int, float)):
    return False
  if isinstance(computed, bool) or not isinstance(computed, (int, float)):
    return False
  a, b = float(reported), float(computed)
  if not math.isfinite(a) or not math.isfinite(b):
    return False
  return abs(a - b) <= atol + rtol * max(1.0, abs(a), abs(b))


def _metric_close(reported: Any, computed: float) -> bool:
  return _metric_close_tol(reported, computed, _METRIC_REL_TOL, 0.0)


def _metric_unit_matches(reported: Any, extracted: str | None) -> bool:
  if extracted is None or str(extracted).strip() == "":
    return True
  if reported is None or str(reported).strip() == "":
    return True
  return str(reported).strip().lower() == str(extracted).strip().lower()


def _eval_metric_decl(
    entry: dict[str, Any],
    tag: str,
    base_dir: str,
    errors: list[str],
) -> tuple[float, str | None, str] | None:
  """Evaluates one metric declaration and returns `(value, unit, summary)`."""
  ref = entry.get("source_ref")
  reducer = entry.get("reduce")
  if ref and reducer:
    errors.append(
        f"METRIC DECLARATION INVALID ({tag}): use either source_ref or "
        "reduce+inputs, not both"
    )
    return None
  if ref:
    try:
      computed, extracted_unit = extract_from_source_ref(
          str(ref), base_dir=base_dir
      )
    except Exception as exc:
      errors.append(f"METRIC EXTRACTION FAILED ({tag}): {ref}: {exc}")
      return None
    if not _metric_unit_matches(entry.get("unit"), extracted_unit):
      errors.append(
          f"METRIC UNIT MISMATCH ({tag}): reported "
          f"{entry.get('unit')!r} but {ref} contains {extracted_unit!r}"
      )
    return (
        float(computed),
        extracted_unit,
        f"{ref} contains {computed:.6g}",
    )
  if reducer:
    op = str(reducer).strip().lower()
    inputs = entry.get("inputs")
    if op not in _METRIC_REDUCERS:
      errors.append(
          f"METRIC DECLARATION INVALID ({tag}): unsupported reduce "
          f"{reducer!r}; expected one of {', '.join(_METRIC_REDUCERS)}"
      )
      return None
    if not isinstance(inputs, list) or not inputs:
      errors.append(
          f"METRIC DECLARATION INVALID ({tag}): reduce {op!r} requires a "
          "non-empty inputs list of source_refs"
      )
      return None
    values: list[float] = []
    units: set[str] = set()
    failed_input = False
    for idx, item in enumerate(inputs):
      if not isinstance(item, str) or not item.strip():
        errors.append(
            f"METRIC DECLARATION INVALID ({tag}): inputs[{idx}] is not a "
            "source_ref string"
        )
        failed_input = True
        continue
      try:
        extracted_values, ext_unit = extract_values_from_source_ref(
            item, base_dir=base_dir
        )
      except Exception as exc:
        errors.append(
            f"METRIC INPUT EXTRACTION FAILED ({tag}): inputs[{idx}]={item}: "
            f"{exc}"
        )
        failed_input = True
        continue
      values.extend(float(val) for val in extracted_values)
      if ext_unit is not None and str(ext_unit).strip():
        units.add(str(ext_unit).strip())
    if failed_input:
      return None
    if op == "count":
      computed = float(len(values))
    elif op == "sum":
      computed = float(sum(values))
    elif op == "product":
      computed = 1.0
      for val in values:
        computed *= val
    elif op == "min":
      computed = float(min(values))
    elif op == "max":
      computed = float(max(values))
    else:
      computed = float(sum(values)) / len(values)

    unit_note = ""
    extracted_unit: str | None = None
    if op != "count":
      folded = {u.lower() for u in units}
      if len(folded) > 1:
        unit_note = (
            f" (inputs have mixed units: {', '.join(sorted(units))})"
        )
      elif units:
        extracted_unit = next(iter(units))
        if not _metric_unit_matches(entry.get("unit"), extracted_unit):
          errors.append(
              f"METRIC UNIT MISMATCH ({tag}): reported "
              f"{entry.get('unit')!r} but inputs contain {extracted_unit!r}"
          )
    summary = (
        f"{op} of {len(values)} value(s) from {len(inputs)} input(s) is "
        f"{computed:.6g}{unit_note}"
    )
    return computed, extracted_unit, summary
  if "value" in entry:
    value = entry.get("value")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
      errors.append(
          f"METRIC DECLARATION INVALID ({tag}): value must be a finite number"
      )
      return None
    return float(value), entry.get("unit"), f"declared value {float(value):.6g}"
  return None


def check_metrics_consistency(
    metrics_path: str,
    deliverables: list[str] | None = None,
    base_dir: str | None = None,
) -> list[str]:
  """Recomputes declared metrics from source_refs in the written deliverables.

  A metric entry may point at one value with `source_ref`, or declare a
  derived total with `reduce` and `inputs` (a list of source_refs). Directly
  readable values are re-extracted, and derived values are recomputed from the
  files themselves; any disagreement is a hard precheck failure.

  An entry may also carry an optional `cross_check` object (same declaration
  fields, or a plain `value`) for a second independent derivation. It must
  agree with the primary value within `rtol`/`atol` (default relative 1e-6).
  """
  del deliverables  # reserved for future artifact-level cross-checks
  if base_dir is None:
    base_dir = os.getcwd()
  if not metrics_path or not os.path.isfile(metrics_path):
    return []
  try:
    with open(metrics_path, "r", encoding="utf-8") as fh:
      metrics = json.load(fh)
  except Exception as exc:
    return [f"METRIC REPORT INVALID ({metrics_path}): {exc}"]
  if not isinstance(metrics, dict):
    return [f"METRIC REPORT INVALID ({metrics_path}): expected a JSON object"]

  errors: list[str] = []
  for key, entry in metrics.items():
    if not isinstance(entry, dict):
      continue
    reported = entry.get("value")
    ref = entry.get("source_ref")
    reducer = entry.get("reduce")
    if ref and reducer:
      errors.append(
          f"METRIC DECLARATION INVALID ({key}): use either source_ref or "
          "reduce+inputs, not both"
      )
      continue
    if ref or reducer:
      if reported is None:
        errors.append(
            f"METRIC MISSING VALUE ({key}): declared source_ref/reduce but no "
            "computed value"
        )
        continue
      evaluated = _eval_metric_decl(entry, key, base_dir, errors)
      if evaluated is None:
        continue
      computed, _unit, summary = evaluated
      if not _metric_close(reported, computed):
        errors.append(
            f"METRIC MISMATCH ({key}): reported {reported!r} but {summary}"
        )

    cross_check = entry.get("cross_check")
    if cross_check is None:
      continue
    if not isinstance(cross_check, dict):
      errors.append(
          f"METRIC DECLARATION INVALID ({key}): cross_check must be an object"
      )
      continue
    if reported is None:
      errors.append(
          f"METRIC MISSING VALUE ({key}): cross_check requires a primary value"
      )
      continue
    cc_ref = cross_check.get("source_ref")
    cc_reducer = cross_check.get("reduce")
    cc_value = cross_check.get("value")
    if cc_ref and cc_reducer:
      errors.append(
          f"METRIC DECLARATION INVALID ({key}.cross_check): use either "
          "source_ref or reduce+inputs, not both"
      )
      continue
    if cc_ref or cc_reducer:
      cc_evaluated = _eval_metric_decl(
          cross_check, f"{key}.cross_check", base_dir, errors
      )
      if cc_evaluated is None:
        continue
      alt, alt_unit, cc_summary = cc_evaluated
      if cc_value is not None and not _metric_close(cc_value, alt):
        errors.append(
            f"METRIC CROSS-CHECK MISMATCH ({key}.cross_check): reported "
            f"{cc_value!r} but {cc_summary}"
        )
    elif cc_value is not None:
      if (
          isinstance(cc_value, bool)
          or not isinstance(cc_value, (int, float))
          or not math.isfinite(float(cc_value))
      ):
        errors.append(
            f"METRIC DECLARATION INVALID ({key}.cross_check): value must be "
            "a finite number"
        )
        continue
      alt = float(cc_value)
      alt_unit = cross_check.get("unit")
    else:
      errors.append(
          f"METRIC DECLARATION INVALID ({key}.cross_check): requires value, "
          "source_ref, or reduce+inputs"
      )
      continue

    rtol_raw = cross_check.get("rtol", entry.get("rtol", _METRIC_REL_TOL))
    atol_raw = cross_check.get("atol", entry.get("atol", 0.0))
    try:
      rtol = float(rtol_raw)
      atol = float(atol_raw)
    except (TypeError, ValueError):
      errors.append(
          f"METRIC DECLARATION INVALID ({key}.cross_check): rtol/atol must "
          "be numbers"
      )
      continue
    if not (
        math.isfinite(rtol)
        and math.isfinite(atol)
        and rtol >= 0.0
        and atol >= 0.0
    ):
      errors.append(
          f"METRIC DECLARATION INVALID ({key}.cross_check): rtol/atol must "
          "be finite and non-negative"
      )
      continue
    if not _metric_close_tol(reported, alt, rtol, atol):
      errors.append(
          f"METRIC CROSS-CHECK MISMATCH ({key}): primary {reported!r} vs "
          f"cross_check {alt:.6g} (rtol={rtol:g}, atol={atol:g})"
      )
    if not _metric_unit_matches(entry.get("unit"), alt_unit):
      errors.append(
          f"METRIC CROSS-CHECK UNIT MISMATCH ({key}): primary "
          f"{entry.get('unit')!r} vs cross_check {alt_unit!r}"
      )
  return errors


def sanity_check_deliverables(paths: list[str]) -> list[str]:
  """Runs deterministic content sanity checks on `.xlsx`, `.pdf`, `.ifc`, `.csv`.

  `.zip` deliverables are expanded first, so a bundle is held to the same
  checks as the files it contains. A file that cannot be read is reported
  rather than skipped: swallowing the error would hide every later check too.
  """
  member_paths, errors = expand_archives(paths)
  paths = list(paths) + member_paths
  openpyxl = _opt_import("openpyxl")
  ifcopenshell = _opt_import("ifcopenshell")
  for path in paths:
    if not os.path.isfile(path):
      continue
    try:
      errors.extend(_sanity_check_path(path, openpyxl, ifcopenshell))
    except Exception as exc:
      errors.append(f"Could not inspect {path}: {exc}")
  return list(dict.fromkeys(errors))


def sanity_warnings(paths: list[str]) -> list[str]:
  """Non-fatal observations about deliverables (never fail the spec gate)."""
  warnings: list[str] = []
  for path in paths:
    if not os.path.isfile(path) or not path.lower().endswith(".pdf"):
      continue
    try:
      if not _read_pdf_text(path).strip():
        warnings.append(
            f"PDF has no extractable text layer (drawings and scans are "
            f"expected to look like this): {path}"
        )
    except RuntimeError:
      pass
  return warnings

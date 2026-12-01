#!/usr/bin/env python3
"""Standalone engineering file inventory and structured content extractor.

Supports `--inventory <workdir>` and `--extract <file>` using optional
engineering libraries (`pypdf`, `pdfplumber`, `fitz`, `python-docx`, `openpyxl`,
`ifcopenshell`, `ezdxf`, `pyyaml`) with stdlib fallbacks so it never crashes on
missing libraries or corrupt/binary files.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", ".mypy_cache"}
FLAG_RE = re.compile(
    r"(?:\b(?:addend(?:um|a)|rfi|bulletin|rev(?:ision)?|errat(?:a|um)|"
    r"spec(?:ification)?s?|amendment|change[_\s-]?order|asi|submittal)\b|"
    r"(?:^|[_\s-])rev[_\s-]*\d+|(?:^|[_\s-])v\d+(?:\.\d+)?)",
    re.I,
)


def opt_import(name: str):
  """Imports `name` if available, returning `None` otherwise."""
  try:
    return __import__(name)
  except Exception:
    return None


def truncate(text: str, max_chars: int) -> str:
  """Truncates `text` cleanly if it exceeds `max_chars`."""
  if max_chars <= 0 or len(text) <= max_chars:
    return text
  return (
      f"{text[:max_chars]}\n[... truncated {len(text) - max_chars} chars ...]"
  )


def run_inventory(workdir: str) -> str:
  """Scans `workdir` and produces a structured file & revision inventory."""
  root = os.path.abspath(workdir)
  if not os.path.isdir(root):
    return f"ERROR: inventory directory not found: {workdir}"

  entries: list[tuple[str, int, str, str, bool]] = []
  ext_counts: Counter[str] = Counter()

  for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
    for fname in sorted(filenames):
      fpath = os.path.join(dirpath, fname)
      rel = os.path.relpath(fpath, root)
      try:
        st = os.stat(fpath)
        size = st.st_size
        mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
      except OSError:
        size, mtime = -1, "unknown"
      ext = os.path.splitext(fname)[1].lower() or "(none)"
      flagged = bool(FLAG_RE.search(rel))
      ext_counts[ext] += 1
      entries.append((rel, size, mtime, ext, flagged))

  lines = [
      f"=== WORKDIR INVENTORY: {root} ===",
      f"Total files: {len(entries)}",
      "Extensions: "
      + (", ".join(f"{k}={v}" for k, v in ext_counts.most_common()) or "none"),
  ]

  flagged_entries = [e for e in entries if e[4]]
  lines.append("")
  lines.append(
      "=== FLAGGED REVISION / ADDENDUM / RFI / BULLETIN / SPEC FILES"
      f" ({len(flagged_entries)}) ==="
  )
  if flagged_entries:
    for rel, size, mtime, ext, _ in flagged_entries:
      lines.append(f"- {rel} | {size} bytes | {mtime} UTC | {ext}")
  else:
    lines.append("- (none flagged by filename)")

  lines.append("")
  lines.append("=== ALL FILES ===")
  for rel, size, mtime, ext, flagged in entries:
    tag = " [FLAGGED]" if flagged else ""
    lines.append(f"{rel} | {size} B | {mtime} UTC | {ext}{tag}")
  return "\n".join(lines)


def extract_pdf(path: str, max_chars: int) -> tuple[str, str, str]:
  """Extracts text and metadata from a PDF using available libraries/tools."""
  fitz = opt_import("fitz")
  if fitz is not None:
    try:
      doc = fitz.open(path)
      pages = [f"--- Page {i + 1} ---\n{p.get_text()}" for i, p in enumerate(doc)]
      meta = doc.metadata or {}
      count = doc.page_count
      doc.close()
      body = f"Pages: {count}\nMetadata: {json.dumps(meta, default=str)}\n\n" + "\n".join(pages)
      return "PyMuPDF", "OK", truncate(body, max_chars)
    except Exception as exc:
      fitz_err = str(exc)
  else:
    fitz_err = None

  pdfplumber = opt_import("pdfplumber")
  if pdfplumber is not None:
    try:
      parts = []
      with pdfplumber.open(path) as pdf:
        count = len(pdf.pages)
        meta = pdf.metadata or {}
        for i, page in enumerate(pdf.pages):
          txt = page.extract_text() or ""
          tables = page.extract_tables() or []
          tbl_txt = ""
          for t_idx, tbl in enumerate(tables):
            rows = [" | ".join((c or "").replace("\n", " ") for c in r) for r in tbl]
            tbl_txt += f"\n[Table {t_idx + 1}]\n" + "\n".join(rows)
          parts.append(f"--- Page {i + 1} ---\n{txt}{tbl_txt}")
      body = f"Pages: {count}\nMetadata: {json.dumps(meta, default=str)}\n\n" + "\n".join(parts)
      return "pdfplumber", "OK", truncate(body, max_chars)
    except Exception:
      pass

  pypdf = opt_import("pypdf") or opt_import("PyPDF2")
  if pypdf is not None:
    try:
      reader = pypdf.PdfReader(path)
      pages = [
          f"--- Page {i + 1} ---\n{page.extract_text() or ''}"
          for i, page in enumerate(reader.pages)
      ]
      meta = dict(reader.metadata or {})
      body = f"Pages: {len(reader.pages)}\nMetadata: {json.dumps(meta, default=str)}\n\n" + "\n".join(pages)
      return "pypdf", "OK", truncate(body, max_chars)
    except Exception as exc:
      return "pypdf", f"ERROR ({exc})", ""

  if shutil.which("pdftotext"):
    try:
      proc = subprocess.run(
          ["pdftotext", "-layout", path, "-"],
          capture_output=True,
          text=True,
          timeout=30,
          check=False,
      )
      if proc.returncode == 0:
        return "pdftotext", "OK", truncate(proc.stdout, max_chars)
      return "pdftotext", f"ERROR (exit {proc.returncode}: {proc.stderr.strip()})", ""
    except Exception as exc:
      return "pdftotext", f"ERROR ({exc})", ""

  status = f"WARN ({fitz_err})" if fitz_err else "WARN (no PDF extractor installed)"
  return "none", status, ""


def extract_docx(path: str, max_chars: int) -> tuple[str, str, str]:
  """Extracts paragraphs and tables from a DOCX file."""
  docx = opt_import("docx")
  if docx is not None:
    try:
      doc = docx.Document(path)
      lines = []
      for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
          style = p.style.name if p.style else ""
          prefix = f"[{style}] " if style and style != "Normal" else ""
          lines.append(f"{prefix}{txt}")
      for idx, tbl in enumerate(doc.tables):
        lines.append(f"\n[Table {idx + 1}]")
        for row in tbl.rows:
          lines.append(" | ".join(c.text.strip().replace("\n", " ") for c in row.cells))
      return "python-docx", "OK", truncate("\n".join(lines), max_chars)
    except Exception:
      pass

  try:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    parts = []
    with zipfile.ZipFile(path, "r") as zf:
      xml_names = [
          n for n in zf.namelist()
          if n == "word/document.xml"
          or (n.startswith("word/header") and n.endswith(".xml"))
          or (n.startswith("word/footer") and n.endswith(".xml"))
      ]
      if not xml_names:
        return "zipfile-xml", "ERROR (missing word/document.xml)", ""
      for name in sorted(xml_names):
        root = ET.fromstring(zf.read(name))
        for p in root.findall(".//w:p", ns):
          texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
          if texts:
            parts.append("".join(texts))
    return "zipfile-xml", "OK", truncate("\n".join(parts), max_chars)
  except Exception as exc:
    return "zipfile-xml", f"ERROR ({exc})", ""


def extract_xlsx(path: str, max_chars: int) -> tuple[str, str, str]:
  """Extracts sheet names and cell values from XLSX/XLSM files."""
  openpyxl = opt_import("openpyxl")
  if openpyxl is not None:
    try:
      wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
      lines = [f"Sheets ({len(wb.sheetnames)}): {', '.join(wb.sheetnames)}"]
      for name in wb.sheetnames:
        ws = wb[name]
        lines.append(f"\n--- Sheet: {name} ---")
        row_count = 0
        for row in ws.iter_rows(values_only=True):
          if any(v is not None for v in row):
            lines.append(" | ".join("" if v is None else str(v) for v in row))
            row_count += 1
            if row_count >= 500:
              lines.append("[... sheet truncated at 500 non-empty rows ...]")
              break
      wb.close()
      return "openpyxl", "OK", truncate("\n".join(lines), max_chars)
    except Exception:
      pass

  try:
    with zipfile.ZipFile(path, "r") as zf:
      names = set(zf.namelist())
      shared: list[str] = []
      if "xl/sharedStrings.xml" in names:
        ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in ss_root:
          shared.append("".join(si.itertext()))
      sheets = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
      if not sheets:
        return "zipfile-xml", "ERROR (no worksheets found)", ""
      lines = [f"Worksheet XMLs: {', '.join(sheets)}"]
      for sname in sheets:
        lines.append(f"\n--- {sname} ---")
        sroot = ET.fromstring(zf.read(sname))
        row_count = 0
        for row in sroot.iter():
          if not row.tag.endswith("}row") and row.tag != "row":
            continue
          vals = []
          for cell in row:
            ctype = cell.attrib.get("t", "")
            val = ""
            for child in cell:
              if child.tag.endswith("}v") or child.tag == "v":
                raw = child.text or ""
                if ctype == "s" and raw.isdigit() and int(raw) < len(shared):
                  val = shared[int(raw)]
                else:
                  val = raw
              elif child.tag.endswith("}is") or child.tag == "is":
                val = "".join(child.itertext())
            vals.append(val)
          if any(vals):
            lines.append(" | ".join(vals))
            row_count += 1
            if row_count >= 500:
              lines.append("[... sheet truncated at 500 rows ...]")
              break
    return "zipfile-xml", "OK", truncate("\n".join(lines), max_chars)
  except Exception as exc:
    return "zipfile-xml", f"ERROR ({exc})", ""


def extract_ifc(path: str, max_chars: int) -> tuple[str, str, str]:
  """Extracts schema, units, storeys, and entity counts from an IFC file."""
  ifcopenshell = opt_import("ifcopenshell")
  if ifcopenshell is not None:
    try:
      model = ifcopenshell.open(path)
      counts = Counter(e.is_a() for e in model)
      units = []
      for u in model.by_type("IfcSIUnit"):
        units.append(f"{u.UnitType}={getattr(u, 'Prefix', '') or ''}{u.Name}")
      storeys = [
          f"{s.Name or s.GlobalId} (elev={getattr(s, 'Elevation', None)})"
          for s in model.by_type("IfcBuildingStorey")
      ]
      lines = [
          f"Schema: {model.schema}",
          f"Total entities: {len(model)}",
          f"SI Units: {', '.join(units) or 'none'}",
          f"Storeys ({len(storeys)}): {', '.join(storeys) or 'none'}",
          "Top entity types: "
          + ", ".join(f"{k}={v}" for k, v in counts.most_common(40)),
      ]
      return "ifcopenshell", "OK", truncate("\n".join(lines), max_chars)
    except Exception:
      pass

  try:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
      txt = fh.read()
    if "ISO-10303-21" not in txt[:200]:
      return "text-fallback", "ERROR (missing ISO-10303-21 header)", ""
    schema_m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", txt)
    entities = Counter(re.findall(r"=\s*(IFC[A-Z0-9_]+)\s*\(", txt, re.I))
    storeys = re.findall(r"IFCBUILDINGSTOREY\s*\(([^;]+)\);", txt, re.I)
    units = re.findall(r"IFCSIUNIT\s*\(([^;]+)\);", txt, re.I)
    lines = [
        f"Schema: {schema_m.group(1) if schema_m else 'unknown'}",
        f"Total parsed entities: {sum(entities.values())}",
        f"SI Units ({len(units)}): " + "; ".join(units[:20]),
        f"Storeys ({len(storeys)}): " + "; ".join(storeys[:20]),
        "Top entity types: "
        + ", ".join(f"{k}={v}" for k, v in entities.most_common(40)),
    ]
    return "text-fallback", "OK", truncate("\n".join(lines), max_chars)
  except Exception as exc:
    return "text-fallback", f"ERROR ({exc})", ""


def extract_dxf(path: str, max_chars: int) -> tuple[str, str, str]:
  """Extracts DXF version, units, layers, entity counts, and text notes."""
  ezdxf = opt_import("ezdxf")
  if ezdxf is not None:
    try:
      doc = ezdxf.readfile(path)
      layers = [l.dxf.name for l in doc.layers]
      msp = doc.modelspace()
      ecounts = Counter(e.dxftype() for e in msp)
      texts = []
      for e in msp:
        if e.dxftype() == "TEXT" and e.dxf.text:
          texts.append(e.dxf.text.strip())
        elif e.dxftype() == "MTEXT":
          texts.append(e.text.strip())
        if len(texts) >= 200:
          break
      insunits = doc.header.get("$INSUNITS", "unset")
      lines = [
          f"DXF Version: {doc.dxfversion} | $INSUNITS: {insunits}",
          f"Layers ({len(layers)}): {', '.join(layers[:100])}",
          "Modelspace entities: "
          + ", ".join(f"{k}={v}" for k, v in ecounts.most_common()),
          f"Sample TEXT/MTEXT ({len(texts)}):",
          *texts,
      ]
      return "ezdxf", "OK", truncate("\n".join(lines), max_chars)
    except Exception:
      pass

  try:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
      txt = fh.read()
    if "SECTION" not in txt or "EOF" not in txt:
      return "text-fallback", "ERROR (missing SECTION/EOF)", ""
    lines_raw = [l.strip() for l in txt.splitlines()]
    acadver = "unknown"
    for i, line in enumerate(lines_raw[:-2]):
      if line == "$ACADVER" and i + 2 < len(lines_raw):
        acadver = lines_raw[i + 2]
        break
    entities = Counter()
    in_entities = False
    for i, line in enumerate(lines_raw[:-1]):
      if line == "ENTITIES":
        in_entities = True
      elif in_entities and line == "ENDSEC":
        break
      elif in_entities and line == "0":
        entities[lines_raw[i + 1]] += 1
    out = [
        f"DXF Version ($ACADVER): {acadver}",
        "Entities: " + ", ".join(f"{k}={v}" for k, v in entities.most_common(40)),
    ]
    return "text-fallback", "OK", truncate("\n".join(out), max_chars)
  except Exception as exc:
    return "text-fallback", f"ERROR ({exc})", ""


def _png_chunks(data: bytes):
  """Yields `(chunk_type, chunk_data)` from raw PNG bytes."""
  if data[:8] != b"\x89PNG\r\n\x1a\n":
    raise ValueError("not a PNG file")
  pos = 8
  while pos + 12 <= len(data):
    length = struct.unpack(">I", data[pos:pos + 4])[0]
    ctype = data[pos + 4:pos + 8]
    cdata = data[pos + 8:pos + 8 + length]
    yield ctype, cdata
    pos += 12 + length
    if ctype == b"IEND":
      break


def extract_png_info(path: str) -> tuple[str, str, str]:
  """Reads PNG dimensions, color type, and text chunks using stdlib only."""
  with open(path, "rb") as fh:
    data = fh.read()
  width = height = bit_depth = color_type = 0
  texts: list[str] = []
  for ctype, cdata in _png_chunks(data):
    if ctype == b"IHDR" and len(cdata) >= 13:
      width, height, bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
    elif ctype == b"tEXt" and b"\x00" in cdata:
      k, v = cdata.split(b"\x00", 1)
      texts.append(f"{k.decode('latin1')}: {v.decode('latin1', 'replace')}")
  ctypes = {0: "Grayscale", 2: "RGB", 3: "Indexed", 4: "Gray+Alpha", 6: "RGBA"}
  lines = [
      f"Dimensions: {width}x{height} px",
      f"Format: {ctypes.get(color_type, str(color_type))}, {bit_depth}-bit",
  ]
  if texts:
    lines.append("Metadata: " + "; ".join(texts))
  lines.append(
      f"Inspect visually with view_image(path={path!r}), or crop a region with:"
      f"\n  python3 /tmp/ple_extract.py --crop {path} x1 y1 x2 y2 /tmp/crop.png"
      f"\n  python3 /tmp/ple_extract.py --tiles {path} /tmp/tiles --grid 2 2"
  )
  return "png_stdlib", "OK", "\n".join(lines)


def _paeth(a: int, b: int, c: int) -> int:
  p = a + b - c
  pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
  if pa <= pb and pa <= pc:
    return a
  return b if pb <= pc else c


def _read_png_rows(path: str) -> tuple[int, int, int, int, list[bytes]]:
  """Decodes an 8-bit non-interlaced PNG into `(w, h, color_type, bpp, rows)`."""
  with open(path, "rb") as fh:
    data = fh.read()
  w = h = bit_depth = color_type = interlace = 0
  idat = bytearray()
  for ctype, cdata in _png_chunks(data):
    if ctype == b"IHDR":
      w, h, bit_depth, color_type, _, _, interlace = struct.unpack(
          ">IIBBBBB", cdata[:13]
      )
    elif ctype == b"IDAT":
      idat.extend(cdata)
  channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
  if bit_depth != 8 or interlace != 0 or channels is None:
    raise ValueError(
        f"unsupported PNG mode (bit_depth={bit_depth}, color_type={color_type},"
        f" interlace={interlace}); install Pillow or convert"
    )
  raw = zlib.decompress(bytes(idat))
  stride = w * channels
  rows: list[bytes] = []
  prev = bytearray(stride)
  pos = 0
  for _ in range(h):
    flt = raw[pos]
    pos += 1
    scan = raw[pos:pos + stride]
    pos += stride
    cur = bytearray(stride)
    if flt == 0:
      cur[:] = scan
    elif flt == 1:
      for i in range(stride):
        a = cur[i - channels] if i >= channels else 0
        cur[i] = (scan[i] + a) & 0xFF
    elif flt == 2:
      for i in range(stride):
        cur[i] = (scan[i] + prev[i]) & 0xFF
    elif flt == 3:
      for i in range(stride):
        a = cur[i - channels] if i >= channels else 0
        cur[i] = (scan[i] + ((a + prev[i]) >> 1)) & 0xFF
    elif flt == 4:
      for i in range(stride):
        a = cur[i - channels] if i >= channels else 0
        b = prev[i]
        c = prev[i - channels] if i >= channels else 0
        cur[i] = (scan[i] + _paeth(a, b, c)) & 0xFF
    else:
      raise ValueError(f"unsupported PNG filter {flt}")
    rows.append(bytes(cur))
    prev = cur
  return w, h, color_type, channels, rows


def _png_chunk(ctype: bytes, cdata: bytes) -> bytes:
  return (
      struct.pack(">I", len(cdata))
      + ctype
      + cdata
      + struct.pack(">I", zlib.crc32(ctype + cdata) & 0xFFFFFFFF)
  )


def _write_png_rows(
    out_path: str, w: int, h: int, color_type: int, rows: list[bytes]
) -> None:
  os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
  ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
  raw = b"".join(b"\x00" + r for r in rows)
  idat = zlib.compress(raw, 6)
  with open(out_path, "wb") as fh:
    fh.write(b"\x89PNG\r\n\x1a\n")
    fh.write(_png_chunk(b"IHDR", ihdr))
    fh.write(_png_chunk(b"IDAT", idat))
    fh.write(_png_chunk(b"IEND", b""))


def _pil_image():
  """Imports `PIL.Image` if Pillow is installed, else `None`."""
  try:
    from PIL import Image  # type: ignore
    return Image
  except Exception:
    return None


def crop_png(
    path: str, x1: int, y1: int, x2: int, y2: int, out_path: str
) -> str:
  """Crops `path` to `[x1:x2, y1:y2]` and writes `out_path`."""
  pil_img = _pil_image()
  if pil_img is not None:
    im = pil_img.open(path)
    w, h = im.size
    x1c, y1c = max(0, min(x1, w)), max(0, min(y1, h))
    x2c, y2c = max(x1c + 1, min(x2, w)), max(y1c + 1, min(y2, h))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    im.crop((x1c, y1c, x2c, y2c)).save(out_path)
    return f"Cropped {path} ({w}x{h}) -> {out_path} [{x1c}:{x2c}, {y1c}:{y2c}] ({x2c-x1c}x{y2c-y1c})"

  w, h, ctype, ch, rows = _read_png_rows(path)
  x1c, y1c = max(0, min(x1, w)), max(0, min(y1, h))
  x2c, y2c = max(x1c + 1, min(x2, w)), max(y1c + 1, min(y2, h))
  cropped = [row[x1c * ch:x2c * ch] for row in rows[y1c:y2c]]
  _write_png_rows(out_path, x2c - x1c, y2c - y1c, ctype, cropped)
  return f"Cropped {path} ({w}x{h}) -> {out_path} [{x1c}:{x2c}, {y1c}:{y2c}] ({x2c-x1c}x{y2c-y1c})"


def tile_png(
    path: str, out_dir: str, grid_rows: int = 2, grid_cols: int = 2
) -> str:
  """Splits `path` into overlapping `grid_rows x grid_cols` PNG tiles."""
  os.makedirs(out_dir, exist_ok=True)
  stem = os.path.splitext(os.path.basename(path))[0]
  pil_img = _pil_image()
  if pil_img is not None:
    im = pil_img.open(path)
    w, h = im.size
    rows_data = None
    ctype = ch = 0
  else:
    w, h, ctype, ch, rows_data = _read_png_rows(path)

  lines = [f"Tiled {path} ({w}x{h}) into {grid_rows}x{grid_cols} in {out_dir}:"]
  cw, ch_px = w / grid_cols, h / grid_rows
  pad_x, pad_y = int(cw * 0.08), int(ch_px * 0.08)
  for r in range(grid_rows):
    for c in range(grid_cols):
      x1 = max(0, int(c * cw) - pad_x)
      y1 = max(0, int(r * ch_px) - pad_y)
      x2 = min(w, int((c + 1) * cw) + pad_x)
      y2 = min(h, int((r + 1) * ch_px) + pad_y)
      out_path = os.path.join(out_dir, f"{stem}_r{r}_c{c}.png")
      if pil_img is not None:
        im.crop((x1, y1, x2, y2)).save(out_path)
      else:
        assert rows_data is not None
        cropped = [row[x1 * ch:x2 * ch] for row in rows_data[y1:y2]]
        _write_png_rows(out_path, x2 - x1, y2 - y1, ctype, cropped)
      lines.append(f"  {out_path}: x=[{x1},{x2}] y=[{y1},{y2}] ({x2-x1}x{y2-y1})")
  return "\n".join(lines)


def extract_file(path: str, max_chars: int = 60000) -> str:
  """Extracts structured content from `path` without crashing."""
  if not os.path.exists(path):
    return f"=== FILE: {path} ===\nStatus: ERROR (file not found)"
  if not os.path.isfile(path):
    return f"=== FILE: {path} ===\nStatus: ERROR (not a regular file)"

  size = os.path.getsize(path)
  ext = os.path.splitext(path)[1].lower()
  if size == 0:
    return f"=== FILE: {path} ===\nSize: 0 | Ext: {ext} | Status: WARN (empty file)"

  method, status, body = "unknown", "OK", ""
  try:
    if ext == ".pdf":
      method, status, body = extract_pdf(path, max_chars)
    elif ext == ".docx":
      method, status, body = extract_docx(path, max_chars)
    elif ext in (".xlsx", ".xlsm"):
      method, status, body = extract_xlsx(path, max_chars)
    elif ext == ".ifc":
      method, status, body = extract_ifc(path, max_chars)
    elif ext == ".dxf":
      method, status, body = extract_dxf(path, max_chars)
    elif ext in (".json", ".geojson"):
      method = "json"
      with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
      body = truncate(json.dumps(data, indent=2, ensure_ascii=False), max_chars)
    elif ext in (".yaml", ".yml"):
      yaml = opt_import("yaml")
      with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
      if yaml is not None:
        method = "pyyaml"
        yaml.safe_load(raw)
      else:
        method = "text"
      body = truncate(raw, max_chars)
    elif ext in (".csv", ".tsv"):
      method = "csv"
      delim = "\t" if ext == ".tsv" else ","
      with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.reader(fh, delimiter=delim))
      body = truncate(
          f"Rows: {len(rows)}\n"
          + "\n".join(" | ".join(r) for r in rows[:500]),
          max_chars,
      )
    elif ext in (".xml", ".svg"):
      method = "xml"
      tree = ET.parse(path)
      root = tree.getroot()
      with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
      body = truncate(f"Root: {root.tag} (children={len(root)})\n{raw}", max_chars)
    elif ext == ".png":
      method, status, body = extract_png_info(path)
    else:
      with open(path, "rb") as fh:
        sample = fh.read(4096)
      if b"\x00" in sample:
        method = "binary"
        status = f"BINARY (magic={sample[:16].hex()})"
      else:
        method = "text"
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
          body = truncate(fh.read(), max_chars)
  except Exception as exc:
    status = f"ERROR ({exc})"

  header = (
      f"=== FILE: {path} ===\n"
      f"Size: {size} | Ext: {ext or '(none)'} | Extractor: {method} | Status: {status}"
  )
  return f"{header}\n\n{body}" if body else header


def main() -> int:
  parser = argparse.ArgumentParser(description="PLE file inventory and extractor")
  group = parser.add_mutually_exclusive_group(required=True)
  group.add_argument("--inventory", metavar="WORKDIR", help="Scan workdir files")
  group.add_argument("--extract", metavar="FILE", help="Extract file content")
  group.add_argument(
      "--crop",
      nargs=6,
      metavar=("FILE", "X1", "Y1", "X2", "Y2", "OUT"),
      help="Crop PNG rectangle [x1:x2, y1:y2] to OUT",
  )
  group.add_argument(
      "--tiles",
      nargs=2,
      metavar=("FILE", "OUT_DIR"),
      help="Split PNG into overlapping grid tiles in OUT_DIR",
  )
  parser.add_argument("--max-chars", type=int, default=60000)
  parser.add_argument("--grid", nargs=2, type=int, default=[2, 2], metavar=("ROWS", "COLS"))
  args = parser.parse_args()

  if args.inventory:
    print(run_inventory(args.inventory))
  elif args.extract:
    print(extract_file(args.extract, max_chars=args.max_chars))
  elif args.crop:
    src, x1, y1, x2, y2, out_p = args.crop
    print(crop_png(src, int(x1), int(y1), int(x2), int(y2), out_p))
  else:
    src, out_dir = args.tiles
    print(tile_png(src, out_dir, grid_rows=args.grid[0], grid_cols=args.grid[1]))
  return 0


if __name__ == "__main__":
  sys.exit(main())

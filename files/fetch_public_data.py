"""Step 1: Scaffold portfolio/site directories, download verified open-access
Nature / Nature Methods Source Data workbooks, inspect S-BSST1436 ZIP central
directory via HTTP Range request, and parse all spreadsheets into tidy CSVs
using pure Python stdlib (zero dependency on openpyxl).
"""

from __future__ import annotations

import csv
import io
import json
import os
import posixpath
import re
import struct
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PORTFOLIO_DIR = os.path.join(ROOT, "portfolio")
DATA_DIR = os.path.join(PORTFOLIO_DIR, "data")
RESULTS_DIR = os.path.join(PORTFOLIO_DIR, "results")
SCRIPTS_DIR = os.path.join(PORTFOLIO_DIR, "scripts")
SITE_DIR = os.path.join(ROOT, "site")

for d in [
    DATA_DIR,
    RESULTS_DIR,
    SCRIPTS_DIR,
    os.path.join(SITE_DIR, "assets", "css"),
    os.path.join(SITE_DIR, "assets", "figures"),
    os.path.join(SITE_DIR, "dossiers"),
    os.path.join(SITE_DIR, "files"),
]:
    os.makedirs(d, exist_ok=True)

SOURCES: List[Tuple[str, str]] = [
    (
        "scott2025_MOESM3_patients.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-09460-7/MediaObjects/41586_2025_9460_MOESM3_ESM.xlsx",
    ),
    (
        "scott2025_MOESM4_fig1_washin.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-09460-7/MediaObjects/41586_2025_9460_MOESM4_ESM.xlsx",
    ),
    (
        "bezwada2024_MOESM3_clinical.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-07812-3/MediaObjects/41586_2024_7812_MOESM3_ESM.xlsx",
    ),
    (
        "bezwada2024_MOESM10_fig1.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-07812-3/MediaObjects/41586_2024_7812_MOESM10_ESM.xlsx",
    ),
    (
        "bezwada2024_MOESM11_fig2.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-07812-3/MediaObjects/41586_2024_7812_MOESM11_ESM.xlsx",
    ),
    (
        "isoscope2022_MOESM7_kidney_fig2.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41592-021-01378-y/MediaObjects/41592_2021_1378_MOESM7_ESM.xlsx",
    ),
    (
        "isoscope2022_MOESM9_brain_fig4.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41592-021-01378-y/MediaObjects/41592_2021_1378_MOESM9_ESM.xlsx",
    ),
]

_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _col_idx(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx


def _norm_target(target: str) -> str:
    t = target.replace("\\", "/")
    if t.startswith("/"):
        return t.lstrip("/")
    if not t.startswith("xl/"):
        t = posixpath.join("xl", t)
    return posixpath.normpath(t)


def read_xlsx_grid(path: str) -> Dict[str, List[List[Any]]]:
    """Pure-stdlib .xlsx reader returning dense 2D grids per worksheet."""
    out: Dict[str, List[List[Any]]] = {}
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        shared: List[str] = []
        if "xl/sharedStrings.xml" in names:
            ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss:
                if _local_tag(si.tag) != "si":
                    continue
                shared.append(
                    "".join(
                        e.text or "" for e in si.iter() if _local_tag(e.tag) == "t"
                    )
                )
        rels: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rr = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rr:
                if _local_tag(rel.tag) == "Relationship":
                    rels[rel.attrib.get("Id", "")] = _norm_target(
                        rel.attrib.get("Target", "")
                    )
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        entries: List[Tuple[str, str]] = []
        for elem in wb.iter():
            if _local_tag(elem.tag) == "sheet":
                sname = elem.attrib.get("name", "")
                rid = ""
                for ak, av in elem.attrib.items():
                    if _local_tag(ak) == "id":
                        rid = av
                        break
                tgt = rels.get(rid, "")
                if sname and tgt in names:
                    entries.append((sname, tgt))

        for sname, spath in entries:
            root = ET.fromstring(zf.read(spath))
            cells: Dict[Tuple[int, int], Any] = {}
            max_r, max_c = 0, 0
            for row in root.iter():
                if _local_tag(row.tag) != "row":
                    continue
                r_fallback = int(row.attrib.get("r", max_r + 1))
                c_cursor = 0
                for c in row:
                    if _local_tag(c.tag) != "c":
                        continue
                    ref = c.attrib.get("r", "")
                    m = _CELL_REF_RE.match(ref)
                    if m:
                        r_i = int(m.group(2))
                        c_i = _col_idx(m.group(1))
                    else:
                        r_i = r_fallback
                        c_i = c_cursor + 1
                    c_cursor = c_i
                    ctype = c.attrib.get("t", "")
                    val: Any = None
                    for ch in c:
                        lt = _local_tag(ch.tag)
                        if lt == "v" and ch.text is not None:
                            if ctype == "s":
                                val = shared[int(ch.text)]
                            elif ctype == "b":
                                val = ch.text == "1"
                            elif ctype == "str":
                                val = ch.text
                            else:
                                try:
                                    fval = float(ch.text)
                                    val = fval
                                except ValueError:
                                    val = ch.text
                        elif lt == "is":
                            val = "".join(
                                x.text or ""
                                for x in ch.iter()
                                if _local_tag(x.tag) == "t"
                            )
                    if val is not None:
                        cells[(r_i, c_i)] = val
                        if r_i > max_r:
                            max_r = r_i
                        if c_i > max_c:
                            max_c = c_i
            grid: List[List[Any]] = [
                [cells.get((r, c)) for c in range(1, max_c + 1)]
                for r in range(1, max_r + 1)
            ]
            out[sname] = grid
    return out


def _as_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s.lower() in ("na", "n/a", "nd", "nan", "-", "--", "none"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def download_all() -> None:
    print("=== Downloading verified Nature / Nature Methods Source Data ===")
    for fname, url in SOURCES:
        dst = os.path.join(DATA_DIR, fname)
        if os.path.isfile(dst) and os.path.getsize(dst) > 1000:
            print(f"  [cached] {fname} ({os.path.getsize(dst)/1024:.1f} KB)")
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"  [fetched] {fname} ({len(raw)/1024:.1f} KB)")


def inspect_spacem_zip_tail() -> Dict[str, Any]:
    """Peek the last 64 KB of BioStudies S-BSST1436 ACLYac ZIP to list contents without downloading 1.6 GB."""
    url = "https://ftp.ebi.ac.uk/biostudies/fire/S-BSST/436/S-BSST1436/Files/20220411_AB_DKFZACLYac.zip"
    info: Dict[str, Any] = {"url": url, "status": "checked", "entries": [], "compact_tables": []}
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            total = int(r.headers.get("Content-Length", "0"))
        info["total_bytes"] = total
        start = max(0, total - 65536)
        req2 = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{total-1}"}
        )
        with urllib.request.urlopen(req2, timeout=20) as r:
            tail = r.read()
        # Locate End of Central Directory (PK\x05\x06)
        eocd_idx = tail.rfind(b"PK\x05\x06")
        if eocd_idx >= 0 and eocd_idx + 22 <= len(tail):
            cd_size, cd_offset = struct.unpack("<II", tail[eocd_idx + 12 : eocd_idx + 20])
            info["cd_size"] = cd_size
            info["cd_offset"] = cd_offset
            # If central directory is inside the tail, parse entries
            cd_rel = cd_offset - start
            if cd_rel >= 0:
                pos = cd_rel
                entries = []
                while pos + 46 <= len(tail) and tail[pos : pos + 4] == b"PK\x01\x02":
                    comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack(
                        "<IIHHH", tail[pos + 20 : pos + 34]
                    )
                    name = tail[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
                    entries.append({"name": name, "uncomp_bytes": uncomp_sz, "comp_bytes": comp_sz})
                    if name.lower().endswith((".csv", ".tsv", ".h5ad", ".json", ".txt")) and uncomp_sz < 50_000_000:
                        info["compact_tables"].append(name)
                    pos += 46 + fn_len + ex_len + cm_len
                info["entries"] = entries[:40]
                info["n_entries"] = len(entries)
            else:
                info["note"] = f"Central directory ({cd_size} B) starts before last 64KB tail (likely ZIP64 or large archive)"
        else:
            info["note"] = "EOCD not found in last 64KB (likely ZIP64 archive of raw MSI tiles)"
    except Exception as e:
        info["status"] = f"error: {e}"
    with open(os.path.join(RESULTS_DIR, "spacem_zip_inspection.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"=== S-BSST1436 ZIP peek: {info.get('n_entries', 0)} entries, compact={len(info['compact_tables'])}, note={info.get('note','ok')} ===")
    for e in info.get("entries", [])[:15]:
        print(f"  {e['uncomp_bytes']/1e6:7.2f} MB  {e['name']}")
    return info


def parse_scott2025() -> None:
    """Parse Scott et al. (Nature 2025) 8 GBM patients × 3 regions MDVs + full plasma glucose wash-in."""
    p_path = os.path.join(DATA_DIR, "scott2025_MOESM3_patients.xlsx")
    w_path = os.path.join(DATA_DIR, "scott2025_MOESM4_fig1_washin.xlsx")

    # 1. Patients sheet
    sheets = read_xlsx_grid(p_path)
    grid = sheets["Patients"]
    mdv_rows: List[Dict[str, Any]] = []
    abund_rows: List[Dict[str, Any]] = []
    plasma_mdv_rows: List[Dict[str, Any]] = []

    r_idx = 0
    while r_idx < len(grid):
        row = grid[r_idx]
        c0 = str(row[0]).strip() if row and row[0] is not None else ""
        joined = " ".join(str(x) for x in row[1:25] if x is not None)
        if c0 and ("Cortex" in joined) and ("Tumor" in joined) and r_idx + 1 < len(grid):
            met_name = c0
            region_row = row
            pat_row = grid[r_idx + 1]
            col_meta: List[Tuple[int, str, str]] = []
            cur_region = ""
            for ci in range(1, max(len(region_row), len(pat_row))):
                rv = region_row[ci] if ci < len(region_row) else None
                if rv is not None and str(rv).strip():
                    cur_region = str(rv).strip()
                pv = pat_row[ci] if ci < len(pat_row) else None
                if pv is not None and str(pv).strip().startswith("Patient"):
                    col_meta.append((ci, cur_region, str(pv).strip()))
            k = r_idx + 2
            while k < len(grid):
                kr = grid[k]
                label = str(kr[0]).strip() if kr and kr[0] is not None else ""
                if not label:
                    break
                low = label.lower()
                if low.startswith("abundance"):
                    for ci, reg, pat in col_meta:
                        val = _as_float(kr[ci]) if ci < len(kr) else None
                        if val is not None:
                            abund_rows.append(
                                {"metabolite": met_name, "region": reg, "patient": pat, "abundance": val}
                            )
                elif re.match(r"^m\s*\+\s*\d+$", low):
                    m_shift = low.replace(" ", "")
                    for ci, reg, pat in col_meta:
                        val = _as_float(kr[ci]) if ci < len(kr) else None
                        if val is not None:
                            mdv_rows.append(
                                {
                                    "metabolite": met_name,
                                    "isotopologue": m_shift,
                                    "region": reg,
                                    "patient": pat,
                                    "pct_labeled": val,
                                }
                            )
                k += 1
            r_idx = k
            continue
        # Parse Plasma glucose full m+0..m+6 time-courses inside Patients sheet
        if c0.lower().startswith("patient") and "corrected abundance" in joined.lower():
            pat_name = c0
            hdr_r = grid[r_idx + 1] if r_idx + 1 < len(grid) else []
            m_cols = [
                (ci, str(x).strip().lower().replace(" ", ""))
                for ci, x in enumerate(hdr_r)
                if x is not None and re.match(r"^m\s*\+\s*\d+$", str(x).strip().lower())
            ]
            k = r_idx + 2
            while k < len(grid):
                kr = grid[k]
                if not kr or kr[0] is None:
                    break
                t_val = _as_float(kr[0])
                if t_val is None:
                    break
                for ci, mlbl in m_cols:
                    val = _as_float(kr[ci]) if ci < len(kr) else None
                    if val is not None:
                        plasma_mdv_rows.append(
                            {"patient": pat_name, "time_min": t_val, "isotopologue": mlbl, "pct": val}
                        )
                k += 1
            r_idx = k
            continue
        r_idx += 1

    def write_csv(name: str, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            print(f"  [WARN] empty {name}")
            return
        path = os.path.join(RESULTS_DIR, name)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"  [wrote] {name}: {len(rows)} rows")

    write_csv("scott2025_patient_mdvs.csv", mdv_rows)
    write_csv("scott2025_patient_abundances.csv", abund_rows)
    write_csv("scott2025_plasma_glucose_mdvs.csv", plasma_mdv_rows)

    # 2. Plasma wash-in curves (Fig 1c)
    wsheets = read_xlsx_grid(w_path)
    wash_rows: List[Dict[str, Any]] = []
    for sname in wsheets:
        wg = wsheets[sname]
        if "1c" in sname.lower():
            cur_pat = None
            for row in wg:
                if not row:
                    continue
                c0 = row[0]
                if isinstance(c0, str) and c0.strip().lower().startswith("patient"):
                    cur_pat = c0.strip()
                    continue
                t_val = _as_float(c0)
                enr = _as_float(row[1]) if len(row) > 1 else None
                if cur_pat and t_val is not None and enr is not None:
                    wash_rows.append(
                        {"patient": cur_pat, "time_min": t_val, "plasma_glc_m6_pct": enr}
                    )
    write_csv("scott2025_plasma_washin.csv", wash_rows)

    mets = sorted(set(r["metabolite"] for r in mdv_rows))
    pats = sorted(set(r["patient"] for r in mdv_rows))
    regs = sorted(set(r["region"] for r in mdv_rows))
    print(f"  Scott 2025 summary: {len(pats)} patients, {len(regs)} regions ({regs}), {len(mets)} metabolites")
    print(f"  Scott metabolites: {mets}")
    print(f"  Scott plasma MDV patients: {sorted(set(r['patient'] for r in plasma_mdv_rows))}, rows={len(plasma_mdv_rows)}")


def parse_bezwada2024() -> None:
    """Parse Bezwada et al. (Nature 2024) clinical metadata + Fig 1 & Fig 2 Source Data."""
    c_grid = read_xlsx_grid(os.path.join(DATA_DIR, "bezwada2024_MOESM3_clinical.xlsx"))["Sheet1"]
    hdr = [str(x).strip() if x is not None else f"col_{i}" for i, x in enumerate(c_grid[1])]
    clin_rows: List[Dict[str, Any]] = []
    for r in c_grid[2:]:
        if r and r[0] is not None and str(r[0]).strip():
            clin_rows.append({hdr[i]: (r[i] if i < len(r) else "") for i in range(len(hdr))})
    p_clin = os.path.join(RESULTS_DIR, "bezwada2024_clinical.csv")
    with open(p_clin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(clin_rows)
    print(f"  [wrote] bezwada2024_clinical.csv: {len(clin_rows)} patients")

    # Fig 1 & Fig 2 sheets — dump each panel as clean long CSV
    out_rows: List[Dict[str, Any]] = []
    for tag, fname in [("fig1", "bezwada2024_MOESM10_fig1.xlsx"), ("fig2", "bezwada2024_MOESM11_fig2.xlsx")]:
        sheets = read_xlsx_grid(os.path.join(DATA_DIR, fname))
        for sname, grid in sheets.items():
            title = ""
            # Find header row (first row with >= 2 non-numeric strings after row 0)
            hdr_idx = None
            for ri, row in enumerate(grid[:10]):
                if ri == 0 and row and row[0]:
                    title = str(row[0]).strip()
                non_empty_str = [str(x).strip() for x in row if isinstance(x, str) and str(x).strip()]
                if len(non_empty_str) >= 2 and ri >= 1:
                    hdr_idx = ri
                    break
            if hdr_idx is None:
                continue
            cols = [str(x).strip() if x is not None else "" for x in grid[hdr_idx]]
            for row in grid[hdr_idx + 1 :]:
                for ci, cname in enumerate(cols):
                    if not cname:
                        continue
                    v = _as_float(row[ci]) if ci < len(row) else None
                    if v is not None:
                        out_rows.append(
                            {
                                "source": tag,
                                "panel": sname,
                                "metric": title or sname,
                                "group": cname,
                                "value": v,
                            }
                        )
    p_data = os.path.join(RESULTS_DIR, "bezwada2024_source_ratios.csv")
    with open(p_data, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source", "panel", "metric", "group", "value"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"  [wrote] bezwada2024_source_ratios.csv: {len(out_rows)} observations")
    # Print panels summary
    by_panel: Dict[str, Tuple[str, List[str]]] = {}
    for r in out_rows:
        k = f"{r['source']}:{r['panel']}"
        if k not in by_panel:
            by_panel[k] = (r["metric"], [])
        if r["group"] not in by_panel[k][1]:
            by_panel[k][1].append(r["group"])
    for k, (m, gs) in by_panel.items():
        print(f"    {k:10s} | {m[:48]:48s} | groups={gs}")


def _parse_zone_matrix(grid: List[List[Any]], panel: str) -> List[Dict[str, Any]]:
    """Parse IsoScope horizontal zone blocks (cortex | OS | medulla, or cortex | cc | ic)."""
    rows: List[Dict[str, Any]] = []
    ri = 0
    while ri < len(grid):
        row = grid[ri]
        if not row:
            ri += 1
            continue
        # Detect zone header row (contains 'cortex' case-insensitively)
        low_vals = [str(x).strip().lower() if x is not None else "" for x in row]
        if any(v == "cortex" for v in low_vals):
            # Assign zone name forward across columns
            zone_map: Dict[int, str] = {}
            cur_z = ""
            for ci, x in enumerate(row):
                if x is not None and str(x).strip():
                    cur_z = str(x).strip()
                if cur_z:
                    zone_map[ci] = cur_z
            k = ri + 1
            while k < len(grid):
                kr = grid[k]
                if not kr:
                    k += 1
                    continue
                low_k = [str(x).strip().lower() if x is not None else "" for x in kr]
                if any(v == "cortex" for v in low_k):
                    break
                lbl = str(kr[0]).strip() if kr[0] is not None else ""
                if not lbl:
                    k += 1
                    continue
                n_nums = 0
                for ci in range(1, len(kr)):
                    val = _as_float(kr[ci])
                    z = zone_map.get(ci, "")
                    if val is not None and z:
                        rows.append({"panel": panel, "label": lbl, "zone": z, "value": val})
                        n_nums += 1
                k += 1
            ri = k
            continue
        ri += 1
    return rows


def parse_isoscope2022() -> None:
    """Parse IsoScope (Nature Methods 2022) kidney Fig. 2 & brain Fig. 4 spatial datasets."""
    k_sheets = read_xlsx_grid(os.path.join(DATA_DIR, "isoscope2022_MOESM7_kidney_fig2.xlsx"))
    k_rows: List[Dict[str, Any]] = []
    for sname, grid in k_sheets.items():
        k_rows.extend(_parse_zone_matrix(grid, sname))
    pk = os.path.join(RESULTS_DIR, "isoscope2022_kidney_spatial.csv")
    with open(pk, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "label", "zone", "value"])
        w.writeheader()
        w.writerows(k_rows)
    print(f"  [wrote] isoscope2022_kidney_spatial.csv: {len(k_rows)} rows")
    k_summary: Dict[Tuple[str, str, str], List[float]] = {}
    for r in k_rows:
        k_summary.setdefault((r["panel"], r["label"], r["zone"]), []).append(r["value"])
    for (pan, lbl, z), vs in sorted(k_summary.items()):
        if z.lower() in ("cortex", "os", "medulla"):
            mean_v = sum(vs) / len(vs)
            if pan in ("Figure2c", "Figure2d", "Figure2e", "Figure2f") or "malate" in lbl.lower():
                print(f"    {pan} | {lbl:22s} | {z:8s} | n={len(vs):2d} | mean={mean_v:.4f}")

    b_sheets = read_xlsx_grid(os.path.join(DATA_DIR, "isoscope2022_MOESM9_brain_fig4.xlsx"))
    b_rows: List[Dict[str, Any]] = []
    for sname, grid in b_sheets.items():
        b_rows.extend(_parse_zone_matrix(grid, sname))
    pb = os.path.join(RESULTS_DIR, "isoscope2022_brain_spatial.csv")
    with open(pb, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["panel", "label", "zone", "value"])
        w.writeheader()
        w.writerows(b_rows)
    print(f"  [wrote] isoscope2022_brain_spatial.csv: {len(b_rows)} rows")
    b_summary: Dict[Tuple[str, str, str], List[float]] = {}
    for r in b_rows:
        b_summary.setdefault((r["panel"], r["label"], r["zone"]), []).append(r["value"])
    for (pan, lbl, z), vs in sorted(b_summary.items()):
        mean_v = sum(vs) / len(vs)
        print(f"    {pan} | {lbl:28s} | {z:8s} | n={len(vs):2d} | mean={mean_v:.4f}")


def main() -> None:
    download_all()
    inspect_spacem_zip_tail()
    print("\n=== Parsing Scott et al. (Nature 2025) Human Glioblastoma ===")
    parse_scott2025()
    print("\n=== Parsing Bezwada et al. (Nature 2024) Human Kidney Cancer ===")
    parse_bezwada2024()
    print("\n=== Parsing IsoScope (Nature Methods 2022) Spatial Kidney & Brain ===")
    parse_isoscope2022()
    print("\n[OK] Step 1 complete.")


if __name__ == "__main__":
    main()

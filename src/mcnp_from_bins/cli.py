
import argparse
import os
import re
import sys
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
from zipfile import ZipFile

#CSV loaders (ZAID Map/fracs)


def load_zaid_map(path: str) -> Dict[int, str]:
    """
    CSV schema:
      local_id,zaid
      1,92235.00c
      ...
    """
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to read ZAID map CSV: {e}")
    for col in ("local_id", "zaid"):
        if col not in df.columns:
            raise ValueError(f"ZAID map CSV missing required column '{col}'")
    out: Dict[int, str] = {}
    for _, row in df.iterrows():
        try:
            lid = int(row["local_id"])
        except Exception:
            raise ValueError(f"Invalid local_id in ZAID map: {row['local_id']!r}")
        zaid = str(row["zaid"]).strip()
        if not zaid:
            raise ValueError(f"Empty ZAID for local_id={lid}")
        out[lid] = zaid
    if not out:
        raise ValueError("ZAID map CSV produced an empty mapping.")
    return out


def load_fracs(path: str, allow_empty: bool = True) -> List[Tuple[int, float]]:
    """
    CSV schema:
      local_id,fraction
      1,0.123
      ...
    (No normalization here; we normalize later.)
    """
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Failed to read fractions CSV ({path}): {e}")
    if df.empty:
        if allow_empty:
            return []
        raise ValueError(f"Fractions CSV '{path}' is empty.")
    for col in ("local_id", "fraction"):
        if col not in df.columns:
            raise ValueError(f"Fractions CSV '{path}' missing required column '{col}'")
    out: List[Tuple[int, float]] = []
    for _, row in df.iterrows():
        lid = int(row["local_id"])
        try:
            frac = float(row["fraction"])
        except Exception:
            raise ValueError(f"Invalid fraction for local_id={lid} in '{path}'")
        if frac < 0:
            raise ValueError(f"Negative fraction for local_id={lid} in '{path}'")
        out.append((lid, frac))
    return out



#Composition helpers


def _norm(fracs: List[Tuple[int, float]]) -> Dict[int, float]:
    s = sum(m for _, m in fracs)
    if s <= 0:
        return {}
    return {ii: m / s for ii, m in fracs}


def GetComponentFractions(
    concentration: float,
    fissilefracs: List[Tuple[int, float]],
    displacemediumfracs: List[Tuple[int, float]],
    nondisplacedfracs: List[Tuple[int, float]],
    media_density: float,
    fissile_density: float,
    media_porosity: float = 1.0,
    mf_min: float = 1e-12,
) -> Tuple[List[Tuple[int, float]], float]:
    """
    Given local fissile concentration (mass/vol), combine with host fractions to
    produce [(local_id, mass_fraction)] and total bulk density [g/cc].
    Drops entries with mass_fraction <= mf_min and renormalizes the rest.
    """
    if fissile_density <= 0 or media_density < 0:
        raise ValueError("Densities must be positive (fissile) / non-negative (media).")
    if not (0.0 < media_porosity <= 1.0):
        raise ValueError("media_porosity must be in (0, 1].")
    if concentration < 0:
        raise ValueError("concentration must be >= 0.")

    f = _norm(fissilefracs)
    d = _norm(displacemediumfracs)
    n = _norm(nondisplacedfracs)

    #Remaining displaceable volume (linear displacement model)
    v_rem = (media_porosity - concentration / fissile_density) / media_porosity if media_porosity > 0 else 1.0
    v_rem = max(0.0, min(1.0, v_rem))

    rho_nd = media_density * sum(n.values())
    rho_d  = media_density * sum(d.values()) * v_rem
    rho_f  = concentration
    rho    = rho_f + rho_nd + rho_d
    if rho <= 0:
        return [], 0.0

    mass: Dict[int, float] = {}
    for ii, mf in f.items():
        part = mf * rho_f
        if part > 0.0:
            mass[ii] = mass.get(ii, 0.0) + part
    for ii, mf in d.items():
        part = mf * rho_d
        if part > 0.0:
            mass[ii] = mass.get(ii, 0.0) + part
    for ii, mf in n.items():
        part = mf * rho_nd
        if part > 0.0:
            mass[ii] = mass.get(ii, 0.0) + part

    combined: List[Tuple[int, float]] = []
    for ii in sorted(mass):
        mf = mass[ii] / rho
        if mf > mf_min:
            combined.append((ii, mf))

    s = sum(m for _, m in combined)
    combined = [(ii, m / s) for ii, m in combined] if s > 0 else []
    return combined, rho



#Parse x-columns from CSV


def parse_x_columns(df: pd.DataFrame) -> np.ndarray:
    """Parse x-positions from CSV header. Accepts 'x=...' or raw numeric column names."""
    xs = []
    for c in df.columns:
        if c == "time":
            continue
        m = re.search(r"x\s*=\s*([0-9eE\+\-\.]+)", c)
        if m:
            xs.append(float(m.group(1)))
        else:
            try:
                xs.append(float(c))
            except Exception:
                raise ValueError(f"Cannot parse x from column name '{c}'")
    return np.array(xs)



#Template helpers


def ensure_surfaces(txt: str) -> str:
    """
    Make sure the surface section starts with exactly these lines:
      C 101 PX 0.0
      *102 PY -50
      *103 PY 50
      *104 PZ -50
      *105 PZ 50
      *1000  PX 0.000000E+00
    Keep other lines that don't start with 1000/101..105.
    """
    desired_surface_block = [
        "C 101 PX 0.0",
        "*102 PY -50",
        "*103 PY 50",
        "*104 PZ -50",
        "*105 PZ 50",
        "*1000  PX 0.000000E+00",
    ]
    start = re.search(r"C\s+Surface cards.*?\n", txt, flags=re.I)
    end   = re.search(r"#surfacecardsend#", txt, flags=re.I)
    if not start or not end:
        raise ValueError("Cannot find surface cards section in template.")
    s_idx, e_idx = start.end(), end.start()

    section_lines = txt[s_idx:e_idx].splitlines()
    kept_lines = [
        line for line in section_lines
        if not re.match(r"^\s*[C\*]?\s*(1000|101|102|103|104|105)\b", line)
    ]
    new_section = "\n".join(desired_surface_block + kept_lines) + "\n"
    return txt[:s_idx] + new_section + txt[e_idx:]


def sanitize_materials_area(txt: str) -> str:
    """
    Inside the 'Material Cards' block, comment out any headerless isotope lines
    so that only generated m-cards are active.
    """
    start = re.search(r"^\s*C\s*Material Cards.*?$", txt, flags=re.M | re.I)
    end   = re.search(r"^\s*#matcardscardsend#.*?$", txt, flags=re.M)
    if not start or not end:
        return txt
    s, e = start.end(), end.start()
    block = txt[s:e]

    def comment_headerless(lines: str) -> str:
        out = []
        in_mcard = False
        for line in lines.splitlines():
            if re.match(r"^\s*m\d+\s*&", line, flags=re.I):
                in_mcard = True
                out.append(line); continue
            if re.match(r"^\s*[A-Za-z]", line) and not line.strip().startswith("m"):
                in_mcard = False
                out.append(line); continue
            if re.match(r"^\s*C", line):
                out.append(line); continue
            if re.match(r"^\s*\d{5}\.\d{2}[a-z]\s+-", line):
                out.append("C " + line)
            else:
                out.append(line)
        return "\n".join(out)

    new_block = comment_headerless(block)
    return txt[:s] + new_block + txt[e:]


def AddLayer(
    template_text: str,
    *,
    layer_idx: int,
    x_left: float,
    x_right: float,
    combined_mass_fracs: List[Tuple[int, float]],
    combined_density: float,          # mixture bulk density (g/cc)
    lateral_surfaces=(102, -103, 104, -105),
    world_cell_num=1000,
    row_cell_num=999,
    fmt_digits=6,
    zaid_map: Optional[Dict[int, str]] = None,
    mf_min_print: float = 1e-12,
    x_to_cm: float = 100.0,            # CSV x (m) -> MCNP (cm). If CSV already cm, use 1.0
    fissile_mass_fraction: Optional[float] = None,  # sum of mass fracs of fissile IDs in final mix
) -> str:
    def insert_before(tag: str, block: str, txt: str) -> str:
        i = txt.find(tag)
        if i < 0:
            raise ValueError(f"Sentinel tag '{tag}' not found in template.")
        prefix, suffix = txt[:i], txt[i:]
        if not prefix.endswith("\n"):
            prefix += "\n"
        return prefix + block + ("" if block.endswith("\n") else "\n") + suffix

    def fnum(v: float) -> str:
        return f"{v:.{fmt_digits}f}" if 1e-3 <= abs(v) < 1e4 else f"{v:.6E}"

    left_id  = 1000 + layer_idx - 1
    right_id = 1000 + layer_idx
    cell_id  = right_id

    # write surfaces (cm)
    x_left_cm  = float(x_left)  * x_to_cm
    x_right_cm = float(x_right) * x_to_cm

    surf_lines = []
    if layer_idx == 1:
        already_has_1000 = re.search(r"(?m)^\s*\*?\s*1000\b", template_text) is not None
        if not already_has_1000:
            surf_lines.append(f"{left_id}  PX {fnum(x_left_cm)}")
    surf_lines.append(f"{right_id} PX {fnum(x_right_cm)}")
    if surf_lines:
        template_text = insert_before("#surfacecardsend#", "\n".join(surf_lines) + "\n", template_text)

    # m-card
    if zaid_map is None:
        raise ValueError("Provide ZAID map {local_id: 'ZZAAA.00c'}.")
    m_lines = [f"m{cell_id} &"]
    for ii, mf in combined_mass_fracs:
        if mf <= mf_min_print:
            continue
        if ii not in zaid_map:
            raise KeyError(f"No ZAID mapping for local id {ii}.")
        m_lines.append(f"     {zaid_map[ii]}  {-mf:.8E}")
    template_text = insert_before("#matcardscardsend#", "\n".join(m_lines) + "\n", template_text)
    # areal masses (g/cm^2)
    lat = " ".join(str(s) for s in lateral_surfaces)
    thickness_cm = max(0.0, x_right_cm - x_left_cm)
    areal_mass_total = max(0.0, float(combined_density)) * thickness_cm
    
    fiss_str = ""
    if fissile_mass_fraction is not None:
        fiss_areal = areal_mass_total * float(fissile_mass_fraction)
        fiss_str = f" $fiss_areal:{fnum(fiss_areal)} g/cm^2"

    cell_line = (
         f"{cell_id}  {cell_id}  {-combined_density:.6f} "
         f"{left_id} -{right_id} {lat} imp:n=1"
         f"      $areal_mass:{fnum(areal_mass_total)} g/cm^2{fiss_str}"
)








    template_text = insert_before("#cellcardsend#", cell_line + "\n", template_text)

    # ROW cell
    row_line = f"{row_cell_num}  0  {right_id} {lat} imp:n=0"
    row_pattern = re.compile(rf"(?m)^\s*{row_cell_num}\s+0\b.*\n?")
    template_text = row_pattern.sub("", template_text)
    template_text = insert_before("#cellcardsend#", row_line + "\n", template_text)

    return template_text

# def AddLayer(
#     template_text: str,
#     *,
#     layer_idx: int,
#     x_left: float,
#     x_right: float,
#     combined_mass_fracs: List[Tuple[int, float]],
#     combined_density: float,          # mixture bulk density (g/cc)
#     lateral_surfaces=(102, -103, 104, -105),
#     world_cell_num=1000,
#     row_cell_num=999,
#     fmt_digits=6,
#     zaid_map: Optional[Dict[int, str]] = None,
#     mf_min_print: float = 1e-12,
#     x_to_cm: float = 1.0,             # convert x-units -> cm
#     fissile_mass_fraction: Optional[float] = None,  # sum of mf for fissile isotopes
# ) -> str:
#     def insert_before(tag: str, block: str, txt: str) -> str:
#         i = txt.find(tag)
#         if i < 0:
#             raise ValueError(f"Sentinel tag '{tag}' not found in template.")
#         prefix, suffix = txt[:i], txt[i:]
#         if not prefix.endswith("\n"):
#             prefix += "\n"
#         return prefix + block + ("" if block.endswith("\n") else "\n") + suffix

#     def fnum(v: float) -> str:
#         return f"{v:.{fmt_digits}f}" if 1e-3 <= abs(v) < 1e4 else f"{v:.6E}"

#     left_id  = 1000 + layer_idx - 1
#     right_id = 1000 + layer_idx
#     cell_id  = right_id

#     # Surfaces (write in cm to match MCNP default units)
#     x_left_cm  = float(x_left)  * x_to_cm
#     x_right_cm = float(x_right) * x_to_cm

#     surf_lines = []
#     if layer_idx == 1:
#         already_has_1000 = re.search(r"(?m)^\s*\*?\s*1000\b", template_text) is not None
#         if not already_has_1000:
#             surf_lines.append(f"{left_id}  PX {fnum(x_left_cm)}")
#     surf_lines.append(f"{right_id} PX {fnum(x_right_cm)}")
#     if surf_lines:
#         template_text = insert_before("#surfacecardsend#", "\n".join(surf_lines) + "\n", template_text)

#     # m-card
#     if zaid_map is None:
#         raise ValueError("Provide ZAID map {local_id: 'ZZAAA.00c'}.")
#     m_lines = [f"m{cell_id} &"]
#     for ii, mf in combined_mass_fracs:
#         if mf <= mf_min_print:
#             continue
#         if ii not in zaid_map:
#             raise KeyError(f"No ZAID mapping for local id {ii}.")
#         m_lines.append(f"     {zaid_map[ii]}  {-mf:.8E}")
#     template_text = insert_before("#matcardscardsend#", "\n".join(m_lines) + "\n", template_text)

#     # Cell line + areal masses (g/cm^2)
#     lat = " ".join(str(s) for s in lateral_surfaces)
#     thickness_cm = max(0.0, x_right_cm - x_left_cm)               # cm
#     areal_mass_total = max(0.0, float(combined_density)) * thickness_cm    # g/cc * cm = g/cm^2

#     fiss_str = ""
#     if fissile_mass_fraction is not None:
#         fiss_areal = max(0.0, float(combined_density) * float(fissile_mass_fraction)) * thickness_cm
#         fiss_str = f"  $fiss_areal:{fnum(fiss_areal)} g/cm^2"

#     cell_line = (
#         f"{cell_id}  {cell_id}  {-combined_density:.6f} "
#         f"{left_id} -{right_id} {lat} imp:n=1"
#         f"      $areal_mass:{fnum(areal_mass_total)} g/cm^2{fiss_str}"
#     )
#     template_text = insert_before("#cellcardsend#", cell_line + "\n", template_text)

#     # ROW cell
#     row_line = f"{row_cell_num}  0  {right_id} {lat} imp:n=0"
#     row_pattern = re.compile(rf"(?m)^\s*{row_cell_num}\s+0\b.*\n?")
#     template_text = row_pattern.sub("", template_text)
#     template_text = insert_before("#cellcardsend#", row_line + "\n", template_text)

#     return template_text

# def AddLayer(
#     template_text: str,
#     *,
#     layer_idx: int,
#     x_left: float,
#     x_right: float,
#     combined_mass_fracs: List[Tuple[int, float]],
#     combined_density: float,          # total bulk density (g/cc)
#     lateral_surfaces=(102, -103, 104, -105),
#     world_cell_num=1000,
#     row_cell_num=999,
#     fmt_digits=6,
#     zaid_map: Optional[Dict[int, str]] = None,
#     mf_min_print: float = 1e-12,
#     x_to_cm: float = 1.0,             # convert x-units -> cm for surfaces & thickness
#     fissile_conc_gcc: Optional[float] = None,  # optional: fissile conc (g/cc) if you also want a fissile areal mass
# ) -> str:
#     def insert_before(tag: str, block: str, txt: str) -> str:
#         i = txt.find(tag)
#         if i < 0:
#             raise ValueError(f"Sentinel tag '{tag}' not found in template.")
#         prefix, suffix = txt[:i], txt[i:]
#         if not prefix.endswith("\n"):
#             prefix += "\n"
#         return prefix + block + ("" if block.endswith("\n") else "\n") + suffix

#     def fnum(v: float) -> str:
#         return f"{v:.{fmt_digits}f}" if 1e-3 <= abs(v) < 1e4 else f"{v:.6E}"

#     left_id  = 1000 + layer_idx - 1
#     right_id = 1000 + layer_idx
#     cell_id  = right_id

#     #Surfaces (write in cm if template uses cm)
#     x_left_cm  = float(x_left)  * x_to_cm
#     x_right_cm = float(x_right) * x_to_cm

#     surf_lines = []
#     if layer_idx == 1:
#         already_has_1000 = re.search(r"(?m)^\s*\*?\s*1000\b", template_text) is not None
#         if not already_has_1000:
#             surf_lines.append(f"{left_id}  PX {fnum(x_left_cm)}")
#     surf_lines.append(f"{right_id} PX {fnum(x_right_cm)}")
#     if surf_lines:
#         template_text = insert_before("#surfacecardsend#", "\n".join(surf_lines) + "\n", template_text)

#     #m-card
#     if zaid_map is None:
#         raise ValueError("Provide ZAID map {local_id: 'ZZAAA.00c'}.")
#     m_lines = [f"m{cell_id} &"]
#     for ii, mf in combined_mass_fracs:
#         if mf <= mf_min_print:
#             continue
#         if ii not in zaid_map:
#             raise KeyError(f"No ZAID mapping for local id {ii}.")
#         m_lines.append(f"     {zaid_map[ii]}  {-mf:.8E}")
#     template_text = insert_before("#matcardscardsend#", "\n".join(m_lines) + "\n", template_text)

#     #Cell line + areal mass (g/cm^2) 
#     lat = " ".join(str(s) for s in lateral_surfaces)
#     thickness_cm = max(0.0, x_right_cm - x_left_cm)                # cm

#     areal_mass_total = max(0.0, float(combined_density)) * thickness_cm         # g/cc * cm = g/cm^2
#     fiss_str = ""
#     if fissile_mass_fraction is not None:
#         fiss_areal = max(0.0, float(combined_density) * float(fissile_mass_fraction)) * thickness_cm
#         fiss_str = f"  $fiss_areal:{fnum(fiss_areal)} g/cm^2"

#     cell_line = (
#         f"{cell_id}  {cell_id}  {-combined_density:.6f} "
#         f"{left_id} -{right_id} {lat} imp:n=1"
#         f"      $areal_mass:{fnum(areal_mass_total)} g/cm^2{fiss_str}"
#     )
#     template_text = insert_before("#cellcardsend#", cell_line + "\n", template_text)

#     # --- ROW cell (void) ---
#     row_line = f"{row_cell_num}  0  {right_id} {lat} imp:n=0"
#     row_pattern = re.compile(rf"(?m)^\s*{row_cell_num}\s+0\b.*\n?")
#     template_text = row_pattern.sub("", template_text)
#     template_text = insert_before("#cellcardsend#", row_line + "\n", template_text)

#     return template_text

# def AddLayer(
#     template_text: str,
#     *,
#     layer_idx: int,
#     x_left: float,
#     x_right: float,
#     combined_mass_fracs: List[Tuple[int, float]],
#     combined_density: float,
#     lateral_surfaces=(102, -103, 104, -105),
#     world_cell_num=1000,
#     row_cell_num=999,
#     fmt_digits=6,
#     zaid_map: Optional[Dict[int, str]] = None,
#     mf_min_print: float = 1e-12,
# ) -> str:
#     def insert_before(tag: str, block: str, txt: str) -> str:
#         i = txt.find(tag)
#         if i < 0:
#             raise ValueError(f"Sentinel tag '{tag}' not found in template.")
#         prefix, suffix = txt[:i], txt[i:]
#         if not prefix.endswith("\n"):
#             prefix += "\n"
#         return prefix + block + ("" if block.endswith("\n") else "\n") + suffix

#     def fnum(v: float) -> str:
#         return f"{v:.{fmt_digits}f}" if 1e-3 <= abs(v) < 1e4 else f"{v:.6E}"

#     left_id  = 1000 + layer_idx - 1
#     right_id = 1000 + layer_idx
#     cell_id  = right_id

#     #Surfaces: left boundary on the first layer (unless 1000 already exists),
#     #and right boundary on every layer
#     surf_lines = []
#     if layer_idx == 1:
#         already_has_1000 = re.search(r"(?m)^\s*\*?\s*1000\b", template_text) is not None
#         if not already_has_1000:
#             surf_lines.append(f"{left_id}  PX {fnum(x_left)}")
#     surf_lines.append(f"{right_id} PX {fnum(x_right)}")
#     if surf_lines:
#         template_text = insert_before("#surfacecardsend#", "\n".join(surf_lines) + "\n", template_text)

#     #m-card
#     if zaid_map is None:
#         raise ValueError("Provide ZAID map {local_id: 'ZZAAA.00c'}.")
#     m_lines = [f"m{cell_id} &"]
#     for ii, mf in combined_mass_fracs:
#         if mf <= mf_min_print:
#             continue
#         if ii not in zaid_map:
#             raise KeyError(f"No ZAID mapping for local id {ii}.")
#         m_lines.append(f"     {zaid_map[ii]}  {-mf:.8E}")
#     template_text = insert_before("#matcardscardsend#", "\n".join(m_lines) + "\n", template_text)

  
#     #Cell line + per-cell mass in grams)
#     lat = " ".join(str(s) for s in lateral_surfaces)

#     #thickness and cross-sectional area
#     thickness = float(x_right) - float(x_left)          #length units(cm if using MCNP defaults0
#     fissile_mass = max(0.0, float(fisille_density)) * thickness  # aerial mass

#     cell_line = (
#         f"{cell_id}  {cell_id}  {-combined_density:.6f} "
#         f"{left_id} -{right_id} {lat} imp:n=1"
#         f"      $mass:{fnum(fissile_mass)} g"
#     )
#     template_text = insert_before("#cellcardsend#", cell_line + "\n", template_text)


#     #Single ROW cell just before sentinel
#     row_line = f"{row_cell_num}  0  {right_id} {lat} imp:n=0"
#     row_pattern = re.compile(rf"(?m)^\s*{row_cell_num}\s+0\b.*\n?")
#     template_text = row_pattern.sub("", template_text)
#     template_text = insert_before("#cellcardsend#", row_line + "\n", template_text)

#     return template_text


def add_mt_after_mcards(txt: str, cmt_text: str = "H-H2O.40t  u-uo2.40t") -> str:
    """Append mt#### line after each m#### block (if missing)."""
    pat = re.compile(r"(?m)^m(\d+)\s*&[\s\S]*?(?=^m\d+\s*&|\Z)")

    def repl(m: re.Match) -> str:
        matnum = m.group(1)
        block = m.group(0)
        if re.search(rf"(?m)^mt{matnum}\b", block):
            return block
        if not block.endswith("\n"):
            block += "\n"
        return block + f"mt{matnum} {cmt_text}\n"

    return pat.sub(repl, txt)



#Concentration CSV generator


def generate_concentration_csv(
    *,
    L: float,
    De: float,
    M: float,
    Nx: int,
    Nt: int,
    Tmax: float,
    M_terms: int,
    csv_out: str,
    quiet: bool = False,
) -> str:
    """
    Generate a CSV with columns: time, x=..., x=..., ...
    Domain is [-L/2, L/2]; source centered at 0.
    """
    x = np.linspace(-L/2, L/2, Nx + 1)
    t = np.linspace(0, Tmax, Nt + 1)

    def C_xt(x_val, t_val, M, L, De, M_terms):
        # Series WITHOUT (-1)^m because source is at x=0
        m = np.arange(1, M_terms + 1, dtype=float)
        # vectorized sum for speed
        cos_part = np.cos(2 * np.pi * m[:, None] * x_val / L) if np.ndim(x_val) else np.cos(2 * np.pi * m * x_val / L)
        decay = np.exp(-De * (2 * np.pi * m / L) ** 2 * t_val)
        series_sum = np.sum((cos_part.T * decay).T, axis=0) if np.ndim(x_val) else np.sum(cos_part * decay)
        return M / L + (2 * M / L) * series_sum

    C_vals = np.zeros((Nt + 1, Nx + 1), dtype=float)
    for i, ti in enumerate(t):
        C_vals[i, :] = C_xt(x, ti, M, L, De, M_terms)

    df = pd.DataFrame(C_vals, columns=[f"x={xi:.6f}" for xi in x])
    df.insert(0, "time", t)
    os.makedirs(os.path.dirname(csv_out) or ".", exist_ok=True)
    df.to_csv(csv_out, index=False)

    if not quiet:
        print(f"[gen-csv] wrote: {csv_out}")
    return csv_out


#MNCP input files at every timestep

def build_inputs_for_all_times(
    template_text: str,
    df: pd.DataFrame,
    *,
    bin_width: float,
    clip_neg: bool,
    renormalize: bool,
    center_is_x0: bool,
    x0_override: Optional[float],
    zaid_map: Dict[int, str],
    fissilefracs: List[Tuple[int, float]],
    displacemediumfracs: List[Tuple[int, float]],
    nondisplacedfracs: List[Tuple[int, float]],
    media_density: float,
    fissile_density: float,
    media_porosity: float,
    lateral_surfaces: Tuple[int, int, int, int],
    world_cell_num: int,
    row_cell_num: int,
    mf_min_print: float,
    quiet: bool,
    add_terminal_layer: bool = False,
    terminal_right: Optional[float] = None,
    terminal_conc: Optional[float] = None,
) -> List[Tuple[str, str]]:
    """
    Returns list of (filename, filetext) for each time row in df.
    """
    # Prepare template
    template_text = ensure_surfaces(template_text)
    template_text = sanitize_materials_area(template_text)
    template_original = template_text
    # set these to suit your units:
    x_to_cm = 1.0     # meters -> cm. If your CSV x is already in cm, use 1.0
    conc_to_gcc = 1  # kg/m^3 -> g/cc. If your CSV conc is already g/cc, use 1.0

    fissile_ids = {ii for ii, _ in fissilefracs}

    if "time" not in df.columns:
        raise ValueError("CSV must have a 'time' column.'")

    x_cols = [c for c in df.columns if c != "time"]
    x_vals = parse_x_columns(df[["time"] + x_cols])
    order = np.argsort(x_vals)
    x_vals = x_vals[order]
    times = df["time"].values

    out_pairs: List[Tuple[str, str]] = []

    for idx, t_actual in enumerate(times):
        if not quiet:
            print(f"[build] t={t_actual:.6f}s …")
        txt = template_original

        # row concentrations ordered by x
        C_row = df.iloc[idx][x_cols].values.astype(float)[order]

        x = x_vals
        x0 = (x[0] + x[-1]) / 2.0 if (center_is_x0 and x0_override is None) else (
            x0_override if x0_override is not None else x[0]
        )
        if x0 < x[0] or x0 > x[-1]:
            raise ValueError("x0 outside domain.")
        mask_right = x >= x0
        xR = x[mask_right]
        CR = C_row[mask_right]

        mass_half_before = np.trapezoid(CR, xR)
        if clip_neg:
            CR = np.clip(CR, 0.0, None)
        mass_half_after = np.trapezoid(CR, xR)
        if renormalize and mass_half_after > 0:
            CR *= (mass_half_before / mass_half_after)

        x_min, x_max = xR[0], xR[-1]
        edges = np.arange(x_min, x_max + 1e-12, bin_width)
        if edges[-1] < x_max - 1e-12:
            edges = np.append(edges, x_max)
        lefts  = edges[:-1]
        rights = edges[1:]

        c_bins = []
        for xl, xr in zip(lefts, rights):
            sel = (xR >= xl) & (xR <= xr)
            if not np.any(sel):
                j = int(np.argmin(np.abs(xR - 0.5 * (xl + xr))))
                c_bins.append(CR[j])
            else:
                c_bins.append(float(np.mean(CR[sel])))
        c_bins = np.array(c_bins, dtype=float)
        c_bins = np.clip(c_bins, 0.0, None)

        layer_count = 0
        for k, (xl, xr, conc) in enumerate(zip(lefts, rights, c_bins), start=1):
            mix, rho = GetComponentFractions(
                concentration=float(conc),
                fissilefracs=fissilefracs,
                displacemediumfracs=displacemediumfracs,
                nondisplacedfracs=nondisplacedfracs,
                media_density=media_density,
                fissile_density=fissile_density,
                media_porosity=media_porosity,
                mf_min=mf_min_print,
            )
                # TRUE fissile mass fraction: rho_fiss / rho_mix
            f_fiss = (conc / rho) if rho > 0 else 0.0
            f_fiss = max(0.0, min(1.0, f_fiss))
            txt = AddLayer(
                txt,
                layer_idx=k,
                x_left=float(xl),
                x_right=float(xr),
                combined_mass_fracs=mix,
                combined_density=rho,
                lateral_surfaces=lateral_surfaces,
                world_cell_num=world_cell_num,
                row_cell_num=row_cell_num,
                zaid_map=zaid_map,
                mf_min_print=mf_min_print,
                x_to_cm=x_to_cm,
                fissile_mass_fraction=f_fiss,
            )
            layer_count += 1

        
        last_idx = layer_count

        if add_terminal_layer:
            if layer_count == 0:
                raise ValueError("No layers were generated; cannot append a terminal layer.")
            x_left_extra = rights[-1]
            # default: same thickness as the last bin
            last_width = rights[-1] - lefts[-1]
            x_right_extra = terminal_right if terminal_right is not None else (x_left_extra + last_width)
            if x_right_extra <= x_left_extra:
                raise ValueError("terminal_right must be > last right surface.")

            mix_extra, rho_extra = GetComponentFractions(
                concentration=float(terminal_conc),
                fissilefracs=fissilefracs,
                displacemediumfracs=displacemediumfracs,
                nondisplacedfracs=nondisplacedfracs,
                media_density=media_density,
                fissile_density=fissile_density,
                media_porosity=media_porosity,
                mf_min=mf_min_print,
            )

            txt = AddLayer(
                txt,
                layer_idx=last_idx + 1,           # e.g., 1051
                x_left=float(x_left_extra),
                x_right=float(x_right_extra),      # e.g., 105.0 if you want a long buffer
                combined_mass_fracs=mix_extra,
                combined_density=rho_extra,
                lateral_surfaces=lateral_surfaces,
                world_cell_num=world_cell_num,
                row_cell_num=row_cell_num,         # ROW cell will now use the new right_id
                zaid_map=zaid_map,
                mf_min_print=mf_min_print,
            )
            layer_count += 1


        txt = re.sub(r"\n{3,}", "\n\n", txt)
        txt = add_mt_after_mcards(txt, "H-H2O.40t  u-uo2.40t")
        txt = re.sub(r"(?m)^#(?:cellcardsend|surfacecardsend|matcardscardsend)#.*\n?", "", txt)

        out_name = f"Slab_t{t_actual:.6f}s.i"
        out_pairs.append((out_name, txt))

        if not quiet:
            print(f"[build]   wrote spec: {out_name} (layers={layer_count})")

    return out_pairs




def run_build_from_csv(
    *,
    template_path: str,
    csv_path: str,
    zaid_map_path: str,
    fissile_fracs_path: str,
    displace_fracs_path: str,
    nondisp_fracs_path: str,
    outdir: str,
    zip_name: str,
    bin_width: float,
    mf_min: float,
    media_density: float,
    fissile_density: float,
    media_porosity: float,
    clip_neg: bool,
    renormalize: bool,
    center_is_x0: bool,
    x0_override: Optional[float],
    quiet: bool,
    add_terminal_layer: bool = False,
    terminal_right: Optional[float] = None,
    terminal_conc: Optional[float] = None,
) -> None:
    try:
        with open(template_path, "r") as f:
            template_text = f.read()
    except Exception as e:
        print(f"ERROR: unable to read template: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"ERROR: unable to read CSV: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        zaid_map       = load_zaid_map(zaid_map_path)
        fissile_fracs  = load_fracs(fissile_fracs_path, allow_empty=False)
        displace_fracs = load_fracs(displace_fracs_path, allow_empty=False)
        nondisp_fracs  = load_fracs(nondisp_fracs_path, allow_empty=True)
    except Exception as e:
        print(f"ERROR: composition CSV problem: {e}", file=sys.stderr)
        sys.exit(1)
        
    pairs = build_inputs_for_all_times(
        template_text,df,
        bin_width=bin_width,
        clip_neg=clip_neg,
        renormalize=renormalize,
        center_is_x0=center_is_x0,
        x0_override=x0_override,
        zaid_map=zaid_map,
        fissilefracs=fissile_fracs,
        displacemediumfracs=displace_fracs,
        nondisplacedfracs=nondisp_fracs,
        media_density=media_density,
        fissile_density=fissile_density,
        media_porosity=media_porosity,
        lateral_surfaces=(102, -103, 104, -105),
        world_cell_num=1000, row_cell_num=999,
        mf_min_print=mf_min,
        quiet=quiet,
        add_terminal_layer=add_terminal_layer,
        terminal_right=terminal_right,
        terminal_conc=terminal_conc,
)


    os.makedirs(outdir, exist_ok=True)
    written = []
    for name, text in pairs:
        path = os.path.join(outdir, name)
        with open(path, "w") as f:
            f.write(text)
        written.append(path)

    zip_path = os.path.join(outdir, zip_name)
    with ZipFile(zip_path, "w") as z:
        for path in written:
            z.write(path, arcname=os.path.basename(path))

    if not quiet:
        print(f"\nWrote {len(written)} inputs to: {outdir}")
        print(f"ZIP: {zip_path}")


def run_gen_build(args) -> None:
    #generate concentration CSV
    csv_path = generate_concentration_csv(
        L=args.L, De=args.De, M=args.M,
        Nx=args.Nx, Nt=args.Nt, Tmax=args.Tmax, M_terms=args.M_terms,
        csv_out=args.csv_out, quiet=args.quiet
    )
    #feed in builder
    run_build_from_csv(
        template_path=args.template,
        csv_path=csv_path,
        zaid_map_path=args.zaid_map,
        fissile_fracs_path=args.fissile_fracs,
        displace_fracs_path=args.displace_fracs,
        nondisp_fracs_path=args.non_displace_fracs,
        outdir=args.outdir,
        zip_name=args.zip_name,
        bin_width=args.bin_width,
        mf_min=args.mf_min,
        media_density=args.media_density,
        fissile_density=args.fissile_density,
        media_porosity=args.media_porosity,
        clip_neg=args.clip_neg,
        renormalize=args.renormalize,
        center_is_x0=args.center_is_x0,
        x0_override=args.x0_override,
        quiet=args.quiet,
        add_terminal_layer=args.add_terminal_layer,
        terminal_right=args.terminal_right,
        terminal_conc=args.terminal_conc,

    )



# CLI


def add_gen_csv_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--L", type=float, required=True, help="Domain length (m)")
    p.add_argument("--De", type=float, required=True, help="Effective diffusivity (m^2/s)")
    p.add_argument("--M", type=float, required=True, help="Total released mass per unit area (kg/m^2)")
    p.add_argument("--Nx", type=int, required=True, help="Number of spatial bins")
    p.add_argument("--Nt", type=int, required=True, help="Number of time steps")
    p.add_argument("--Tmax", type=float, required=True, help="Total time (s)")
    p.add_argument("--M-terms", dest="M_terms", type=int, default=500, help="Number of Fourier terms")
    p.add_argument("--csv-out", required=True, help="Where to write the generated concentration CSV")


def add_build_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--template", required=True, help="Path to MCNP template file")
    p.add_argument("--zaid-map", required=True, help="CSV: local_id,zaid")
    p.add_argument("--fissile-fracs", required=True, help="CSV: local_id,fraction")
    p.add_argument("--displace-fracs", required=True, help="CSV: local_id,fraction")
    p.add_argument("--non-displace-fracs", required=True, help="CSV: local_id,fraction (may be empty)")
    p.add_argument("--outdir", default="mcnp_outputs", help="Directory to write inputs")
    p.add_argument("--zip-name", default="mcnp_inputs_all_times.zip", help="Final zip filename")
    p.add_argument("--bin-width", type=float, default=0.10, help="Bin thickness (m)")
    p.add_argument("--mf-min", type=float, default=1e-12, help="Min mass fraction to print in m-cards")
    p.add_argument("--media-density", type=float, default=1.0, help="Host density (g/cc)")
    p.add_argument("--fissile-density", type=float, default=10.5, help="Fissile density (g/cc)")
    p.add_argument("--media-porosity", type=float, default=1.0, help="Media porosity (0..1)")
    p.add_argument("--clip-neg", dest="clip_neg", action="store_true", default=True, help="Clip negative concentrations (default)")
    p.add_argument("--no-clip-neg", dest="clip_neg", action="store_false", help="Do not clip negatives")
    p.add_argument("--renormalize", dest="renormalize", action="store_true", default=True, help="Renormalize mass on half-domain (default)")
    p.add_argument("--no-renormalize", dest="renormalize", action="store_false", help="Do not renormalize")
    p.add_argument("--center-is-x0", dest="center_is_x0", action="store_true", default=True, help="Split at center (default)")
    p.add_argument("--no-center-is-x0", dest="center_is_x0", action="store_false", help="Split at min x instead")
    p.add_argument("--x0-override", type=float, default=None, help="Explicit x0 location (m)")
    p.add_argument("--quiet", action="store_true", help="Reduce console output")
    p.add_argument("--add_terminal_layer", action="store_true",
               help="Append one thick reflective layer after the last bin.")
    p.add_argument("--terminal_right", type=float, default=None,
               help="Absolute x of the extra layer’s right surface (same units as L). "
                    "If omitted, uses one more bin of the last width.")
    p.add_argument("--terminal_conc", type=float, default=0.0,
               help="Concentration to assign to the extra layer for e.g., 0 for host-only")



def main():
    p = argparse.ArgumentParser(prog="mcnp-from-bins", description="Generate concentration CSVs and/or build MCNP inputs.")
    subp = p.add_subparsers(dest="mode", required=True)

    #gen-csv
    p_csv = subp.add_parser("gen-csv", help="Generate concentration CSV only")
    add_gen_csv_args(p_csv)

    #build from existing CSV
    p_build = subp.add_parser("build", help="Build MCNP inputs from an existing concentration CSV")
    p_build.add_argument("--csv", required=True, help="Concentration CSV to consume (must have 'time' column)")
    add_build_common_args(p_build)

    #gen-build(generate CSV + build MNCP input files in one go)
    p_genbuild = subp.add_parser("gen-build", help="Generate concentration CSV and immediately build MCNP inputs")
    add_gen_csv_args(p_genbuild)
    add_build_common_args(p_genbuild)

    args = p.parse_args()

    if args.mode == "gen-csv":
        generate_concentration_csv(
            L=args.L, De=args.De, M=args.M,
            Nx=args.Nx, Nt=args.Nt, Tmax=args.Tmax, M_terms=args.M_terms,
            csv_out=args.csv_out, quiet=False
        )
        return

    if args.mode == "build":
        run_build_from_csv(
            template_path=args.template,
            csv_path=args.csv,
            zaid_map_path=args.zaid_map,
            fissile_fracs_path=args.fissile_fracs,
            displace_fracs_path=args.displace_fracs,
            nondisp_fracs_path=args.non_displace_fracs,
            outdir=args.outdir,
            zip_name=args.zip_name,
            bin_width=args.bin_width,
            mf_min=args.mf_min,
            media_density=args.media_density,
            fissile_density=args.fissile_density,
            media_porosity=args.media_porosity,
            clip_neg=args.clip_neg,
            renormalize=args.renormalize,
            center_is_x0=args.center_is_x0,
            x0_override=args.x0_override,
            quiet=args.quiet,
            add_terminal_layer=args.add_terminal_layer,
            terminal_right=args.terminal_right,
            terminal_conc=args.terminal_conc,

        )
        return

    if args.mode == "gen-build":
        run_gen_build(args)
        return


if __name__ == "__main__":
    main()





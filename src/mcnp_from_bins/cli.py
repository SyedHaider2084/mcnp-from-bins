
"""
mcnp-from-bins

End-to-end helper to:
  1) Generate a 1D diffusion-like concentration CSV on a slab domain, and/or
  2) Convert any such CSV into layered MCNP input decks, where each layer's
     material card (m####) and cell card are synthesized from:
        - A fissile concentration field (mass/volume),
        - A host/displaceable composition split,
        - A simple linear displacement/porosity model.

Note: Please use the MNCP Input Template provided for the tool to avoid any errors. 

This file includes explicit comments explaining units(Note: I refer to cc as centimeter cube), modeling choices,
and where/why conversions happen to avoid any unit errors. Note: For your parameters you can ensure they are all in g/cm or kg/m and put conversation factor to 1.0 everywhere.
"""


import argparse
import os
import re
import sys
from typing import List, Tuple, Dict, Optional
from zipfile import ZipFile
import numpy as np  #python libraries
import pandas as pd


#CSV loaders: ZAID map and mass-fraction lists

def load_zaid_map(path: str) -> Dict[int, str]:
    """
    Read a CSV mapping internal/local material IDs to MCNP ZAIDs.

    CSV schema (header required):
        local_id,zaid
        1,92235.00c
        2,8016.00c
        ...

    Returns
    -------
    Dict[int, str]
        {local_id: 'ZZAAA.##c'} mapping for use when printing m-cards.

    Raises
    ------
    ValueError if CSV cannot be read / schema is wrong / mapping is empty.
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
    Load a list of (local_id, fraction) rows.

    CSV schema (header required):
        local_id,fraction
        1,0.123
        2,0.877
        ...

    Notes
    -----
    - These "fraction" values are NOT normalized here. We normalize later with _norm().
    - Negative fractions are rejected.

    Returns
    -------
    List[(int, float)]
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
    """
    Normalize a list of (id, fraction) pairs so that their sum is 1.0.
    Empty input or zero-sum => return {}.
    """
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
    Core mixture model.

    Parameters
    ----------
    concentration : float
        Fissile concentration in the voxel/layer (mass/volume) in g/cc. 
        (If your CSV is not g/cc (g/cm3), convert it BEFORE calling; the build()
        function does that via conc_to_gcc.)

    fissilefracs, displacemediumfracs, nondisplacedfracs : List[(id, fraction)]
        Unnormalized composition splits within fissile, displaceable host, and
        non-displaceable host pools. _norm() is applied internally.

    media_density : float
        Bulk density of the host medium in g/cc (if fully present).
    fissile_density : float
        Solid density of fissile (used only for displacement calculation).
    media_porosity : float in (0, 1]
        1.0 => fully dense host. <1.0 => host has void fraction 1-porosity.
        We assume fissile intrudes into porous/displaceable volume first.

    Returns
    -------
    combined : List[(local_id, mass_fraction)]
        Final combined mass fractions (i.e., per-species mass / mixture mass).
        Entries below mf_min are dropped and the remainder re-normalized.
    rho : float
        Final bulk density of the mixture [g/cc].

    Model details
    -------------
    We split host into two normalized pools (d = displaceable, n = non-displaceable).
    Let:
        f  = normalized fissile split (over fissile species)
        d  = normalized displaceable split (over host species)
        n  = normalized non-displaceable split (over host species)

    Linear displacement with porosity:
        v_rem = clamp( (porosity - concentration/ρ_fissile) / porosity , 0..1 )

    Partial densities:
        ρ_f  = concentration
        ρ_d  = ρ_media * sum(d.values()) * v_rem
        ρ_nd = ρ_media * sum(n.values())

    Bulk density:
        ρ_mix = ρ_f + ρ_d + ρ_nd

    The species masses are each pool's partial density apportioned by the pool's
    (within-pool) composition split, and then divided by ρ_mix to give mass fractions.
    """
    if fissile_density <= 0 or media_density < 0:
        raise ValueError("Densities must be positive (fissile) / non-negative (media).")
    if not (0.0 <= media_porosity <= 1.0):
        raise ValueError("media_porosity must be in [0, 1].")
    if concentration < 0:
        raise ValueError("concentration must be >= 0.")

    #Normalize per-pool splits (safe on empty lists).
    f = _norm(fissilefracs)
    d = _norm(displacemediumfracs)
    n = _norm(nondisplacedfracs)

    #Remaining displaceable volume (simple linear model).
    #If porosity is 1, fissile intrudes until conc/ρ_fissile reaches 1, then v_rem→0.
    v_rem = (media_porosity - concentration / fissile_density) / media_porosity if media_porosity > 0 else 1.0
    v_rem = max(0.0, min(1.0, v_rem))

    #Partial densities of each pool
    rho_nd = media_density * sum(n.values())
    rho_d  = media_density * sum(d.values()) * v_rem
    rho_f  = concentration

    #Bulk mixture density
    rho    = rho_f + rho_nd + rho_d
    if rho <= 0:
        return [], 0.0

    #Accumulate pool masses per species (mass per volume that is partial density * within-pool fraction)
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

    #Convert per-species "mass per volume" into mass fractions by dividing by bulk density
    combined: List[Tuple[int, float]] = []
    for ii in sorted(mass):
        mf = mass[ii] / rho
        if mf > mf_min:
            combined.append((ii, mf))

    #Renormalize after removing tiny entries
    s = sum(m for _, m in combined)
    combined = [(ii, m / s) for ii, m in combined] if s > 0 else []
    return combined, rho



#Parse x-columns from a CSV ("x=..." or raw numeric column names)


def parse_x_columns(df: pd.DataFrame) -> np.ndarray:
    """
    Parse spatial coordinates from CSV column headers.

    Accepts either:
        - 'x=<number>' (e.g., 'x=0.25'), or
        - plain numeric headers (e.g., '0.25').

    The 'time' column (if present) is ignored.
    """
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



#Template helpers (Surface/Material/Cell blocks)
def ensure_surfaces(txt: str) -> str:
    """
    Lightweight validator: only require that the three sentinel tokens exist
    somewhere in the template (even if they are on commented lines).
    """
    required = ("#surfacecardsend#", "#matcardscardsend#", "#cellcardsend#")
    missing = [tag for tag in required if tag not in txt]
    if missing:
        raise ValueError(
            "Template is missing required sentinel(s): "
            + ", ".join(missing)
            + ". Please include these tokens in the appropriate sections."
        )
    return txt





def AddLayer(
    template_text: str,
    *,
    layer_idx: int,
    x_left: float,
    x_right: float,
    combined_mass_fracs: List[Tuple[int, float]],
    combined_density: float,          # mixture bulk density (g/cc)
    lateral_surfaces=(102, -103, 104, -105),
    world_cell_num=1000,              # reserved for future use; not modified here
    row_cell_num=999,                 # id for the ROW/void cell that closes +x
    fmt_digits=6,
    zaid_map: Optional[Dict[int, str]] = None,
    mf_min_print: float = 1e-12,
    x_to_cm: float = 1.0,             # convert CSV x-units -> cm for MCNP PX surfaces
    fissile_mass_fraction: Optional[float] = None,  # TRUE fissile mf in mixture (ρ_fiss / ρ_mix); used only for a comment tag
) -> str:
    """
    Insert one MCNP 'layer' (a slab in x) into the template.

    What this function does
    -----------------------
    1) SURFACES: Adds two PX planes that bound this layer in x:
         left  = 1000 + (layer_idx - 1)
         right = 1000 +  layer_idx
       For the first layer only, a left plane is inserted *unless* a surface 1000
       is already present. Coordinates are written in centimeters (using x_to_cm).

    2) MATERIAL (m-card): Emits an m<cell_id> block whose isotope entries are the
       *combined* mass fractions for this layer. MCNP expects *negative* numbers
       for weight fractions, so we print -mf.

    3) CELL LINE: Adds the cell that occupies the x-interval between left/right PX
       and is bounded laterally by 'lateral_surfaces' (e.g., ±Y, ±Z reflectors).
       Density is set to -combined_density (g/cc). We optionally append a
       comment tag with the fissile *areal mass* (= total areal mass × fissile mf).

    4) ROW CELL: Ensures a single “rest-of-world”/void cell follows the last layer
       by (a) removing any existing row_cell_num line and (b) inserting one that
       starts at the most recent right surface and extends outward in +x.

    Assumptions / requirements
    --------------------------
    - The template contains the sentinels:
        #surfacecardsend#   #matcardscardsend#   #cellcardsend#
      These are *not* printed to the final deck (they are removed later).
    - Surface numbering scheme is sequential: 1000, 1001, 1002, ...
      where the right surface id equals the cell id for convenience.
    - 'zaid_map' maps local species ids to MCNP ZAIDs ('ZZAAA.##c').

    Parameters
    ----------
    x_left, x_right : float
        Bin edges in the same units as the CSV x; they’re multiplied by x_to_cm.
    combined_mass_fracs : list[(local_id, mf)]
        Final per-species *mass fractions* of the mixture for this layer.
    combined_density : float
        Bulk mixture density (g/cc) for this layer.
    fissile_mass_fraction : Optional[float]
        If provided, used only to annotate the cell line with "$fiss_areal:...".
        MCNP ignores comments; this is for human readability / post-processing.

    Returns
    -------
    str
        Updated template text with this layer’s surfaces, m-card, cell line,
        and refreshed ROW cell inserted before their respective sentinel tags.
    """
    # --- small helper: insert a text block immediately before a sentinel tag ---
    def insert_before(tag: str, block: str, txt: str) -> str:
        i = txt.find(tag)
        if i < 0:
            raise ValueError(f"Sentinel tag '{tag}' not found in template.")
        prefix, suffix = txt[:i], txt[i:]
        if not prefix.endswith("\n"):
            prefix += "\n"
        return prefix + block + ("" if block.endswith("\n") else "\n") + suffix

    # --- small helper: format numbers (plain for moderate magnitude, sci otherwise) ---
    def fnum(v: float) -> str:
        return f"{v:.{fmt_digits}f}" if 1e-3 <= abs(v) < 1e4 else f"{v:.6E}"

    # ---------------------------
    # 1) SURFACES (PX planes in x)
    # ---------------------------
    # Numbering: the cell id equals the right surface id (convenient convention).
    left_id  = 1000 + layer_idx - 1
    right_id = 1000 + layer_idx
    cell_id  = right_id

    # Convert bin edges to cm for MCNP geometry.
    x_left_cm  = float(x_left)  * x_to_cm
    x_right_cm = float(x_right) * x_to_cm

    # Build the surface card lines we need for this layer.
    surf_lines = []
    if layer_idx == 1:
        # For the first layer, emit the left boundary unless 1000 already exists
        # somewhere in the template (some users pre-define it).
        already_has_1000 = re.search(r"(?m)^\s*\*?\s*1000\b", template_text) is not None
        if not already_has_1000:
            surf_lines.append(f"{left_id}  PX {fnum(x_left_cm)}")
    # Every layer gets its right boundary.
    surf_lines.append(f"{right_id} PX {fnum(x_right_cm)}")

    # Insert the new surfaces before the '#surfacecardsend#' sentinel.
    if surf_lines:
        template_text = insert_before("#surfacecardsend#", "\n".join(surf_lines) + "\n", template_text)

    # --------------------------
    # 2) MATERIAL CARD (m-card)
    # --------------------------
    # Validate map -> ZAID strings used on the m-card.
    if zaid_map is None:
        raise ValueError("Provide ZAID map {local_id: 'ZZAAA.00c'}.")

    # m<cell_id> &   (continuation style)
    m_lines = [f"m{cell_id} &"]
    for ii, mf in combined_mass_fracs:
        if mf <= mf_min_print:
            continue  # suppress extremely tiny fractions
        if ii not in zaid_map:
            raise KeyError(f"No ZAID mapping for local id {ii}.")
        # MCNP convention: negative values indicate weight fractions.
        m_lines.append(f"     {zaid_map[ii]}  {-mf:.8E}")

    template_text = insert_before("#matcardscardsend#", "\n".join(m_lines) + "\n", template_text)

    # ----------------------------
    # 3) CELL LINE (the slab cell)
    # ----------------------------
    # Lateral boundary surfaces (e.g., Y and Z reflectors/voids) are passed in.
    lat = " ".join(str(s) for s in lateral_surfaces)

    # Areal mass bookkeeping (for a helpful comment tag):
    # thickness in cm × density in g/cc = g/cm^2
    thickness_cm = max(0.0, x_right_cm - x_left_cm)
    areal_mass_total = max(0.0, float(combined_density)) * thickness_cm

    fiss_str = ""
    if fissile_mass_fraction is not None:
        # TRUE fissile areal mass = total areal mass × fissile mass fraction.
        fiss_areal = areal_mass_total * float(fissile_mass_fraction)
        # Purely a comment (not read by MCNP); useful for audits/post-proc.
        fiss_str = f" $fiss_areal:{fnum(fiss_areal)} g/cm^2"
        # If you also want the total areal mass, you could append it too:
        # fiss_str = f" $areal_mass:{fnum(areal_mass_total)} g/cm^2 $fiss_areal:{fnum(fiss_areal)} g/cm^2"

    # Build and insert the cell card for this layer. Negative density per MCNP.
    cell_line = (
        f"{cell_id}  {cell_id}  {-combined_density:.6f} "
        f"{left_id} -{right_id} {lat} imp:n=1"
        f"{fiss_str}"
    )
    template_text = insert_before("#cellcardsend#", cell_line + "\n", template_text)

    # ------------------------------------------
    # 4) ROW CELL (void outside the last surface)
    # ------------------------------------------
    # Keep exactly one ROW cell that starts at the most recent 'right_id'.
    row_line = f"{row_cell_num}  0  {right_id} {lat} imp:n=0"

    # Remove any previous instance of the ROW cell (same id) to avoid duplicates.
    row_pattern = re.compile(rf"(?m)^\s*{row_cell_num}\s+0\b.*\n?")
    template_text = row_pattern.sub("", template_text)

    # Re-insert the ROW cell just before '#cellcardsend#'.
    template_text = insert_before("#cellcardsend#", row_line + "\n", template_text)

    return template_text



def add_mt_after_mcards(txt: str, cmt_text: str = "H-H2O.40t  u-uo2.40t") -> str:
    """
    After each 'm#### &' block, append a matching 'mt#### ...' line if missing.

    This makes it easy to attach any mt block for
    each material without having to hand-edit after generation.
    """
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
    Generate a concentration CSV using a 1-D slab, Fourier–cosine series solution.

    Parameters
    ----------
    L : float
        Slab length [cm]. The spatial domain is [-L/2, L/2].
    De : float
        Effective diffusivity [cm^2/s].
    M : float
        Total released mass per unit area [g/cm^2]. In this cosine series,
        C(x,t) scales as M/L, so the concentration has units [g/cm^3].
    Nx : int
        Number of equal spatial intervals. The CSV gets Nx+1 x-columns (bin edges).
    Nt : int
        Number of time steps. The CSV gets Nt+1 time rows from t=0 to Tmax.
    Tmax : float
        Final time [s].
    M_terms : int
        Number of Fourier cosine terms to include in the truncated series.
        Larger means more accurate but slower.
    csv_out : str
        Output path for the generated CSV.
    quiet : bool, optional
        If True, suppress the console message confirming the output file.

    Returns
    -------
    str
        The path written (csv_out).

    Notes
    -----
    - Output CSV schema:
        time, x=<x0>, x=<x1>, ..., x=<x_Nx>
      where x_k are the (Nx+1) coordinates from -L/2 to L/2.
    - The resulting C(x,t) is in [g/cm^3]. 

    """
    x = np.linspace(-L/2, L/2, Nx + 1)
    t = np.linspace(0, Tmax, Nt + 1)

    def C_xt(x_val, t_val, M, L, De, M_terms):
        # Series WITHOUT (-1)^m because the source is centered at x=0.
        m = np.arange(1, M_terms + 1, dtype=float)
        # Vectorized cosine sum for speed
        cos_part = np.cos(2 * np.pi * m[:, None] * x_val / L) if np.ndim(x_val) else np.cos(2 * np.pi * m * x_val / L)
        decay = np.exp(-De * (2 * np.pi * m / L) ** 2 * t_val)
        series_sum = np.sum((cos_part.T * decay).T, axis=0) if np.ndim(x_val) else np.sum(cos_part * decay)
        return M / L + (2 * M / L) * series_sum  # units: g/cm^3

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



#Build MCNP inputs for every time slice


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
    x_to_cm_for_surfaces: float = 1.0,   # CSV x units -> cm (1.0 if CSV already cm; 100 if meters)
    conc_to_gcc: float = 1.0,            # CSV conc units -> g/cc (e.g., 0.001 if kg/m^3)
) -> List[Tuple[str, str]]:
    """
    Build one MCNP input deck per time row in a concentration CSV.

    What this does (high level)
    ---------------------------
    For each time 't' in the CSV:
      1) Parse/sort spatial coordinates (x) and the concentration profile C(x,t).
      2) Optionally clip negative C to zero, and (optionally) renormalize the *right-half*
         mass so that the clipped profile preserves the original (unclipped) mass.
      3) Bin the right half-domain into slabs of width 'bin_width' and average C in each bin.
      4) Convert each bin’s concentration to g/cc (via conc_to_gcc) and compute a mixture:
           - combined per-isotope mass fractions (for the m-card),
           - combined bulk density (for the cell card),
           - true fissile mass fraction (ρ_fiss / ρ_mix) for optional areal-mass annotation.
      5) Append surfaces, m-cards, and cell lines into a copy of the template and write out.

    Inputs (units + intent)
    -----------------------
    template_text : str
        MCNP template text. Must include the sentinels: #surfacecardsend#, #matcardscardsend#, #cellcardsend#.
    df : pd.DataFrame
        CSV as DataFrame with a 'time' column and columns named 'x=<number>' (or bare numeric headers).
        Values are concentrations in *CSV units* (converted later via 'conc_to_gcc').
    bin_width : float
        Spatial bin thickness in the same x-units as the CSV.
    clip_neg : bool
        If True, negative concentrations are clipped to 0 before binning.
    renormalize : bool
        If True, after clipping we scale the profile on the right half so its mass matches
        the original (unclipped) right-half mass.
    center_is_x0 / x0_override : bool/float
        Split the domain at x0. If center_is_x0 is True and x0_override is None, use mid-point;
        else use x0_override or the minimum x if both False/None.
    fissilefracs / displacemediumfracs / nondisplacedfracs :
        Composition lists used by GetComponentFractions to build per-slab mixtures.
    media_density / fissile_density / media_porosity :
        Mixture model parameters (g/cc, g/cc, and 0..1 respectively).
    lateral_surfaces, world_cell_num, row_cell_num, mf_min_print :
        Geometry and printing controls passed to AddLayer.
    x_to_cm_for_surfaces : float
        Multiplier to convert CSV x-units → centimeters for MCNP PX surfaces.
    conc_to_gcc : float
        Multiplier to convert CSV concentration units → g/cc.

    Returns
    -------
    List[(filename, filetext)]
        One (name, text) pair per time row, suitable for writing to disk.

    Notes on mass conservation step
    -------------------------------
    Let M_unclipped = ∫ C(x,t) dx over the right half *before* clipping,
        M_clipped   = ∫ max(C,0) dx over the same region.
    If 'renormalize' and M_clipped > 0, we scale the clipped profile by
        scale = M_unclipped / M_clipped
    to preserve original mass while enforcing non-negativity.
    """
    # ---- Prepare a clean template copy; validate that required sentinels exist ----
    template_text = ensure_surfaces(template_text)
    template_original = template_text

    if "time" not in df.columns:
        raise ValueError("CSV must have a 'time' column.")

    # ---- Parse and sort spatial coordinates from headers; compute row order accordingly ----
    x_columns = [c for c in df.columns if c != "time"]
    x_coords = parse_x_columns(df[["time"] + x_columns])
    sort_idx = np.argsort(x_coords)
    x_coords = x_coords[sort_idx]
    times = df["time"].values

    outputs: List[Tuple[str, str]] = []

    for row_idx, t_val in enumerate(times):
        if not quiet:
            print(f"[build] t={t_val:.6f}s …")

        text_working = template_original

        # Concentration row (aligned to ascending x_coords), still in CSV units
        conc_row_csv_units = df.iloc[row_idx][x_columns].values.astype(float)[sort_idx]

        # ---- Choose split point x0 and restrict to the right half (x >= x0) ----
        if center_is_x0 and x0_override is None:
            x0 = 0.5 * (x_coords[0] + x_coords[-1])
        else:
            x0 = x_coords[0] if x0_override is None else float(x0_override)

        if not (x_coords[0] <= x0 <= x_coords[-1]):
            raise ValueError("x0 outside domain.")

        right_mask = x_coords >= x0
        x_right_half = x_coords[right_mask]
        conc_right_half_csv = conc_row_csv_units[right_mask]

        # ---- Mass conservation (right half only) with optional clipping + renormalization ----
        mass_half_unclipped = np.trapezoid(conc_right_half_csv, x_right_half)  # before clipping
        conc_right_half_working = np.clip(conc_right_half_csv, 0.0, None) if clip_neg else conc_right_half_csv
        mass_half_clipped = np.trapezoid(conc_right_half_working, x_right_half)  # after clipping

        if renormalize and mass_half_clipped > 0.0:
            scale = mass_half_unclipped / mass_half_clipped
            conc_right_half_working = conc_right_half_working * scale  # preserve total mass after enforcing non-negativity

        # ---- Build uniform bins on the right half and average concentration in each bin ----
        x_min, x_max = x_right_half[0], x_right_half[-1]
        bin_edges = np.arange(x_min, x_max + 1e-12, bin_width)
        if bin_edges[-1] < x_max - 1e-12:  # ensure we include the last coordinate
            bin_edges = np.append(bin_edges, x_max)

        bin_left_edges = bin_edges[:-1]
        bin_right_edges = bin_edges[1:]

        bin_conc_csv_units: List[float] = []
        for left_edge, right_edge in zip(bin_left_edges, bin_right_edges):
            in_bin = (x_right_half >= left_edge) & (x_right_half <= right_edge)
            if not np.any(in_bin):
                # fallback to nearest neighbor to the bin center
                j = int(np.argmin(np.abs(x_right_half - 0.5 * (left_edge + right_edge))))
                bin_conc_csv_units.append(float(conc_right_half_working[j]))
            else:
                bin_conc_csv_units.append(float(np.mean(conc_right_half_working[in_bin])))

        bin_conc_csv_units = np.clip(np.asarray(bin_conc_csv_units, dtype=float), 0.0, None)

        # ---- Emit one layer per bin ----
        layer_count = 0
        for k, (left_edge, right_edge, conc_csv) in enumerate(
            zip(bin_left_edges, bin_right_edges, bin_conc_csv_units), start=1
        ):
            # Convert CSV concentration -> g/cc for the mixture model
            conc_gcc = float(conc_csv) * conc_to_gcc

            # Compute mixture: per-isotope mass fractions and bulk density
            cell_mass_fractions, combined_density = GetComponentFractions(
                concentration=conc_gcc,                    # g/cc
                fissilefracs=fissilefracs,
                displacemediumfracs=displacemediumfracs,
                nondisplacedfracs=nondisplacedfracs,
                media_density=media_density,              # g/cc
                fissile_density=fissile_density,          # g/cc
                media_porosity=media_porosity,
                mf_min=mf_min_print,
            )

            # True fissile mass fraction for annotation: (ρ_fiss / ρ_mix)
            fissile_mass_fraction = (conc_gcc / combined_density) if combined_density > 0.0 else 0.0
            fissile_mass_fraction = max(0.0, min(1.0, fissile_mass_fraction))

            # Append this bin as a layer into the template
            text_working = AddLayer(
                text_working,
                layer_idx=k,
                x_left=float(left_edge),
                x_right=float(right_edge),
                combined_mass_fracs=cell_mass_fractions,
                combined_density=combined_density,
                lateral_surfaces=lateral_surfaces,
                world_cell_num=world_cell_num,
                row_cell_num=row_cell_num,
                zaid_map=zaid_map,
                mf_min_print=mf_min_print,
                x_to_cm=x_to_cm_for_surfaces,
                fissile_mass_fraction=fissile_mass_fraction,
            )
            layer_count += 1

        last_layer_idx = layer_count

        # ---- Optional terminal layer after the last bin (e.g., long buffer) ----
        if add_terminal_layer:
            if layer_count == 0:
                raise ValueError("No layers were generated; cannot append a terminal layer.")
            left_edge_extra = bin_right_edges[-1]
            last_width = bin_right_edges[-1] - bin_left_edges[-1]
            right_edge_extra = float(terminal_right) if terminal_right is not None else (left_edge_extra + last_width)
            if right_edge_extra <= left_edge_extra:
                raise ValueError("terminal_right must be > last right surface.")

            terminal_conc_gcc = float(terminal_conc if terminal_conc is not None else 0.0) * conc_to_gcc
            cell_mass_fractions_extra, combined_density_extra = GetComponentFractions(
                concentration=terminal_conc_gcc,
                fissilefracs=fissilefracs,
                displacemediumfracs=displacemediumfracs,
                nondisplacedfracs=nondisplacedfracs,
                media_density=media_density,
                fissile_density=fissile_density,
                media_porosity=media_porosity,
                mf_min=mf_min_print,
            )

            text_working = AddLayer(
                text_working,
                layer_idx=last_layer_idx + 1,
                x_left=float(left_edge_extra),
                x_right=float(right_edge_extra),
                combined_mass_fracs=cell_mass_fractions_extra,
                combined_density=combined_density_extra,
                lateral_surfaces=lateral_surfaces,
                world_cell_num=world_cell_num,
                row_cell_num=row_cell_num,
                zaid_map=zaid_map,
                mf_min_print=mf_min_print,
                x_to_cm=x_to_cm_for_surfaces,
                fissile_mass_fraction=(terminal_conc_gcc / combined_density_extra) if combined_density_extra > 0 else 0.0,
            )
            layer_count += 1

        # ---- Final tidy-ups on the generated text ----
        text_working = re.sub(r"\n{3,}", "\n\n", text_working)
        text_working = add_mt_after_mcards(text_working, "H-H2O.40t  u-uo2.40t")
        # Remove sentinels now that we are finished inserting blocks
        text_working = re.sub(r"(?m)^#(?:cellcardsend|surfacecardsend|matcardscardsend)#.*\n?", "", text_working)

        out_name = f"Slab_t{t_val:.6f}s.i"
        outputs.append((out_name, text_working))
        if not quiet:
            print(f"[build]   wrote spec: {out_name} (layers={layer_count})")

    return outputs

#Orchestration helpers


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
    # Unit control knobs (change only if user provided units in meters):
    x_to_cm_for_surfaces: float = 1.0,    #if length/x is provided in meters, pass 100.0
    conc_to_gcc: float = 1,           #if conc is kg/m^3, 0.001 -> g/cc
) -> None:
    """
    Read inputs, build all MCNP decks, write plain files and a ZIP archive.
    """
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
        template_text, df,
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
        x_to_cm_for_surfaces=x_to_cm_for_surfaces,
        conc_to_gcc=conc_to_gcc,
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
    """
    Convenience: generate the CSV and immediately build MCNP inputs from it.
    """
    csv_path = generate_concentration_csv(
        L=args.L, De=args.De, M=args.M,
        Nx=args.Nx, Nt=args.Nt, Tmax=args.Tmax, M_terms=args.M_terms,
        csv_out=args.csv_out, quiet=args.quiet
    )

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
        x_to_cm_for_surfaces=1.0,   #no unit conversation when user supplies parameters in length in cm,De in cm^2/s 
        conc_to_gcc=1,            # and mass in g
    )


#CLI
def add_gen_csv_args(p: argparse.ArgumentParser) -> None:
    """
    CSV generator inputs — choose units so NO conversion is needed later:
      L in cm, De in cm^2/s, M in g/cm^2, time in s.
    """
    p.add_argument("--L",       type=float, required=True,
                   help="Domain length (cm). Example: 200 for a 2 m slab sampled in cm.")
    p.add_argument("--De",      type=float, required=True,
                   help="Effective diffusivity (cm^2/s).")
    p.add_argument("--M",       type=float, required=True,
                   help="Total released mass per unit area (g/cm^2).")
    p.add_argument("--Nx",      type=int,   required=True,
                   help="Number of spatial intervals (produces Nx+1 x-columns).")
    p.add_argument("--Nt",      type=int,   required=True,
                   help="Number of time steps (produces Nt+1 time rows).")
    p.add_argument("--Tmax",    type=float, required=True,
                   help="Total simulation time (s).")
    p.add_argument("--M-terms", dest="M_terms", type=int, default=500,
                   help="Fourier cosine terms in series solution (default: 500).")
    p.add_argument("--csv-out", required=True,
                   help="Path to write the generated concentration CSV.")

def add_build_common_args(p: argparse.ArgumentParser) -> None:
    """
    Builder inputs — recommended CSV units to avoid conversions:
      x in cm, concentration in g/cc.
    """
    p.add_argument("--template",            required=True,
                   help="Path to MCNP template file with sentinel tags.")
    p.add_argument("--zaid-map",            required=True,
                   help="CSV mapping: local_id,zaid (e.g., 1,92235.00c).")
    p.add_argument("--fissile-fracs",       required=True,
                   help="CSV: local_id,fraction — composition within fissile pool.")
    p.add_argument("--displace-fracs",      required=True,
                   help="CSV: local_id,fraction — host DISPLACEABLE pool fractions.")
    p.add_argument("--non-displace-fracs",  required=True,
                   help="CSV: local_id,fraction — host NON-DISPLACEABLE pool fractions (may be empty).")

    p.add_argument("--outdir",   default="mcnp_outputs",
                   help="Directory to write inputs (default: mcnp_outputs).")
    p.add_argument("--zip-name", default="mcnp_inputs_all_times.zip",
                   help="Name of the ZIP archive for all generated inputs.")

    p.add_argument("--bin-width", type=float, default=0.10,
                   help="Bin thickness for layering (same units as CSV x in cm).")
    p.add_argument("--mf-min",    type=float, default=1e-12,
                   help="Minimum mass fraction to print in m-cards (entries below are dropped).")

    p.add_argument("--media-density",   type=float, default=1.0,
                   help="Host bulk density (g/cc).")
    p.add_argument("--fissile-density", type=float, default=10.5,
                   help="Fissile solid density (g/cc).")
    p.add_argument("--media-porosity",  type=float, default=1.0,
                   help="Host porosity in [0,1]. 1.0 means fully dense host (no void).")

    p.add_argument("--clip-neg",        dest="clip_neg", action="store_true",  default=True,
                   help="Clip negative CSV concentrations to 0 before binning (default).")
    p.add_argument("--no-clip-neg",     dest="clip_neg", action="store_false",
                   help="Do NOT clip negatives.")
    p.add_argument("--renormalize",     dest="renormalize", action="store_true", default=True,
                   help="Mass-conserve on right half after clipping (rescales to original integral).")
    p.add_argument("--no-renormalize",  dest="renormalize", action="store_false",
                   help="Do NOT renormalize.")

    p.add_argument("--center-is-x0",    dest="center_is_x0", action="store_true",  default=True,
                   help="Split the domain at its center (default).")
    p.add_argument("--no-center-is-x0", dest="center_is_x0", action="store_false",
                   help="Split at the minimum x instead.")
    p.add_argument("--x0-override",     type=float, default=None,
                   help="Explicit split plane x0 (same units as CSV x).")

    p.add_argument("--quiet", action="store_true",
                   help="Reduce console output.")

    # Optional terminal layer
    p.add_argument("--add_terminal_layer", action="store_true",
                   help="Append an extra layer after the last bin (e.g., buffer/reflector).")
    p.add_argument("--terminal_right", type=float, default=None,
                   help="Right surface of the extra layer (same units as CSV x). "
                        "Default: one more bin of last width.")
    p.add_argument("--terminal_conc", type=float, default=0.0,
                   help="Concentration for the extra layer (same units as CSV conc; recommended g/cc).")

    # Advanced (only needed if your CSV uses OTHER units)
    p.add_argument("--x-to-cm",      dest="x_to_cm",      type=float, default=None,
                   help="[Advanced] Multiply CSV x by this to get cm for surfaces. "
                        "Examples: 100 if CSV x is meters; 1 if already cm.")
    p.add_argument("--conc-to-gcc",  dest="conc_to_gcc",  type=float, default=None,
                   help="[Advanced] Multiply CSV concentration by this to get g/cc. "
                        "Examples: 0.001 if CSV is kg/m^3; 1 if already g/cc.")


def main():
    p = argparse.ArgumentParser(prog="mcnp-from-bins", description="Generate concentration CSVs and/or build MCNP inputs.")
    subp = p.add_subparsers(dest="mode", required=True)

    #Generate concentration CSV only
    p_csv = subp.add_parser("gen-csv", help="Generate concentration CSV only")
    add_gen_csv_args(p_csv)

    #Build MCNP inputs from an existing concentration CSV
    p_build = subp.add_parser("build", help="Build MCNP inputs from an existing concentration CSV")
    p_build.add_argument("--csv", required=True, help="Concentration CSV to consume (must have 'time' column)")
    add_build_common_args(p_build)

    #Generate CSV and immediately build MCNP inputs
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
        return 0

    if args.mode == "build":
        #Use CLI overrides if provided; otherwise keep defaults suitable for CSV produced by generator
        x_to_cm = args.x_to_cm if args.x_to_cm is not None else 1.0
        conc_to_gcc = args.conc_to_gcc if args.conc_to_gcc is not None else 1.0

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
            x_to_cm_for_surfaces=x_to_cm,
            conc_to_gcc=conc_to_gcc,
        )
        return 0

    if args.mode == "gen-build":
        run_gen_build(args)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())


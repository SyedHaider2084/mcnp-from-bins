#!/usr/bin/env python3
import argparse
import os
import re
import sys
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
from zipfile import ZipFile

# ---------------------------------
# CSV loaders (no hardcoding here!)
# ---------------------------------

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
    Returns list[(local_id, fraction)] without normalization; normalization is done later.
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


# --------------------------
# Composition helpers
# --------------------------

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

    # Remaining displaceable volume (simple linear displacement model)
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


# --------------------------
# PDE-based CSV generator
# --------------------------

def generate_concentration_dataframe(
    *,
    L: float,
    De: float,
    M: float,
    Nx: int,
    Nt: int,
    Tmax: float,
    M_terms: int,
) -> pd.DataFrame:
    """
    Generate concentration C(x,t) for a 1D slab with Neumann BCs,
    source centered at x=0, domain [-L/2, L/2].
    Returns DataFrame with columns: time, x=-L/2..L/2
    """
    x = np.linspace(-L/2.0, L/2.0, Nx + 1)
    t = np.linspace(0.0, Tmax, Nt + 1)

    def C_xt(x_val: float, t_val: float) -> float:
        # Cosine series centered at 0: no (-1)^m factor
        series_sum = 0.0
        for m in range(1, M_terms + 1):
            k = 2.0 * np.pi * m / L
            series_sum += np.cos(k * x_val) * np.exp(-De * (k*k) * t_val)
        return M/L + (2.0 * M / L) * series_sum

    C_vals = np.zeros((Nt + 1, Nx + 1), dtype=float)
    for i, ti in enumerate(t):
        for j, xj in enumerate(x):
            C_vals[i, j] = C_xt(xj, ti)

    df = pd.DataFrame(C_vals, columns=[f"x={xi:.6f}" for xi in x])
    df.insert(0, "time", t)
    return df


# --------------------------
# Concentration CSV parsing
# --------------------------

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


# --------------------------
# Template mutation helpers
# --------------------------

def ensure_surfaces(txt: str) -> str:
    """
    Force the surface section to contain exactly these 6 lines at the top:
      C 101 PX 0.0
      *102 PY -50
      *103 PY 50
      *104 PZ -50
      *105 PZ 50
      *1000  PX 0.000000E+00
    Keep any other lines in that section that don't start with 1000/101..105.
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
    end = re.search(r"#surfacecardsend#", txt, flags=re.I)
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
    end = re.search(r"^\s*#matcardscardsend#.*?$", txt, flags=re.M)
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
    combined_density: float,
    lateral_surfaces=(102, -103, 104, -105),
    world_cell_num=1000,
    row_cell_num=999,
    fmt_digits=6,
    zaid_map: Optional[Dict[int, str]] = None,
    mf_min_print: float = 1e-12,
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

    # Surfaces
    surf_lines = []
    if layer_idx == 1:
        already_has_1000 = re.search(r"(?m)^\s*\*?\s*1000\b", template_text) is not None
        if not already_has_1000:
            surf_lines.append(f"{left_id}  PX {fnum(x_left)}")
    surf_lines.append(f"{right_id} PX {fnum(x_right)}")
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

    # cell
    lat = " ".join(str(s) for s in lateral_surfaces)
    cell_line = f"{cell_id}  {cell_id}  {-combined_density:.6f} {left_id} -{right_id} {lat} imp:n=1"
    template_text = insert_before("#cellcardsend#", cell_line + "\n", template_text)

    # ROW cell
    row_line = f"{row_cell_num}  0  {right_id} {lat} imp:n=0"
    row_pattern = re.compile(rf"(?m)^\s*{row_cell_num}\s+0\b.*\n?")
    template_text = row_pattern.sub("", template_text)
    template_text = insert_before("#cellcardsend#", row_line + "\n", template_text)

    return template_text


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


# --------------------------
# Build core
# --------------------------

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
) -> List[Tuple[str, str]]:
    # Prepare template
    template_text = ensure_surfaces(template_text)
    template_text = sanitize_materials_area(template_text)
    template_original = template_text

    if "time" not in df.columns:
        raise ValueError("CSV must have a 'time' column.")

    x_cols = [c for c in df.columns if c != "time"]
    x_vals = parse_x_columns(df[["time"] + x_cols])
    order = np.argsort(x_vals)
    x_vals = x_vals[order]
    times = df["time"].values

    out_pairs: List[Tuple[str, str]] = []

    for idx, t_actual in enumerate(times):
        if not quiet:
            print(f"[t={t_actual:.6f}s] building…")
        txt = template_original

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
            )
            layer_count += 1

        txt = re.sub(r"\n{3,}", "\n\n", txt)
        txt = add_mt_after_mcards(txt, "H-H2O.40t  u-uo2.40t")
        txt = re.sub(r"(?m)^#(?:cellcardsend|surfacecardsend|matcardscardsend)#.*\n?", "", txt)

        out_name = f"Slab_t{t_actual:.6f}s.i"
        out_pairs.append((out_name, txt))

        if not quiet:
            print(f"[t={t_actual:.6f}s] layers: {layer_count}, file: {out_name}")

    return out_pairs


# --------------------------
# CLI
# --------------------------

def add_common_build_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--template", required=True, help="Path to MCNP template file")
    p.add_argument("--outdir", default="mcnp_outputs", help="Directory to write inputs")
    p.add_argument("--zip-name", default="mcnp_inputs_all_times.zip", help="Final zip filename")

    p.add_argument("--zaid-map", required=True, help="CSV with columns: local_id,zaid")
    p.add_argument("--fissile-fracs", required=True, help="CSV with columns: local_id,fraction")
    p.add_argument("--displace-fracs", required=True, help="CSV with columns: local_id,fraction")
    p.add_argument("--non-displace-fracs", required=True, help="CSV with columns: local_id,fraction (may be empty)")

    p.add_argument("--bin-width", type=float, default=0.10, help="Bin thickness (m)")
    p.add_argument("--clip-neg", dest="clip_neg", action="store_true", default=True, help="Clip negatives (default)")
    p.add_argument("--no-clip-neg", dest="clip_neg", action="store_false", help="Do not clip negatives")
    p.add_argument("--renormalize", dest="renormalize", action="store_true", default=True, help="Renormalize mass (default)")
    p.add_argument("--no-renormalize", dest="renormalize", action="store_false", help="Do not renormalize")
    p.add_argument("--center-is-x0", dest="center_is_x0", action="store_true", default=True, help="Split at center (default)")
    p.add_argument("--no-center-is-x0", dest="center_is_x0", action="store_false", help="Split at min x instead")
    p.add_argument("--x0-override", type=float, default=None, help="Explicit x0 location (m)")
    p.add_argument("--mf-min", type=float, default=1e-12, help="Min mass fraction to print in m-cards")
    p.add_argument("--quiet", action="store_true", help="Reduce console output")

    p.add_argument("--media-density", type=float, default=1.0, help="Host density (g/cc)")
    p.add_argument("--fissile-density", type=float, default=10.5, help="Fissile density (g/cc)")
    p.add_argument("--media-porosity", type=float, default=1.0, help="Media porosity (0..1)")


def add_generator_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--L", type=float, default=10.0, help="Domain length L (m)")
    p.add_argument("--De", type=float, default=0.10, help="Effective diffusivity (m^2/s)")
    p.add_argument("--M", type=float, default=1.0, help="Total released mass (kg/m^2)")
    p.add_argument("--Nx", type=int, default=1000, help="Number of spatial bins")
    p.add_argument("--Nt", type=int, default=50, help="Number of time steps")
    p.add_argument("--Tmax", type=float, default=0.1, help="Total time (s)")
    p.add_argument("--M-terms", dest="M_terms", type=int, default=500, help="Number of Fourier terms")


def run_build_from_df(args, template_text: str, df: pd.DataFrame) -> None:
    # Load composition CSVs
    zaid_map       = load_zaid_map(args.zaid_map)
    fissile_fracs  = load_fracs(args.fissile_fracs, allow_empty=False)
    displace_fracs = load_fracs(args.displace_fracs, allow_empty=False)
    nondisp_fracs  = load_fracs(args.non_displace_fracs, allow_empty=True)

    out_pairs = build_inputs_for_all_times(
        template_text,
        df,
        bin_width=args.bin_width,
        clip_neg=args.clip_neg,
        renormalize=args.renormalize,
        center_is_x0=args.center_is_x0,
        x0_override=args.x0_override,
        zaid_map=zaid_map,
        fissilefracs=fissile_fracs,
        displacemediumfracs=displace_fracs,
        nondisplacedfracs=nondisp_fracs,
        media_density=args.media_density,
        fissile_density=args.fissile_density,
        media_porosity=args.media_porosity,
        lateral_surfaces=(102, -103, 104, -105),
        world_cell_num=1000,
        row_cell_num=999,
        mf_min_print=args.mf_min,
        quiet=args.quiet,
    )

    os.makedirs(args.outdir, exist_ok=True)
    written = []
    for name, text in out_pairs:
        path = os.path.join(args.outdir, name)
        with open(path, "w") as f:
            f.write(text)
        written.append(path)

    zip_path = os.path.join(args.outdir, args.zip_name)
    with ZipFile(zip_path, "w") as z:
        for path in written:
            z.write(path, arcname=os.path.basename(path))

    if not args.quiet:
        print(f"\nWrote {len(written)} inputs to: {args.outdir}")
        print(f"ZIP: {zip_path}")


def main():
    ap = argparse.ArgumentParser(
        prog="mcnp-from-bins",
        description="Generate MCNP inputs from concentration bins, with an optional PDE-based CSV generator."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # gen-csv: produce CSV only
    p_gen = sub.add_parser("gen-csv", help="Generate a concentration CSV from PDE parameters.")
    add_generator_args(p_gen)
    p_gen.add_argument("--out", default="concentration_bins.csv", help="CSV output path")
    p_gen.add_argument("--quiet", action="store_true", help="Reduce console output")

    # build: build MCNP inputs from existing CSV + composition CSVs
    p_build = sub.add_parser("build", help="Build MCNP inputs from an existing concentration CSV.")
    add_common_build_args(p_build)
    p_build.add_argument("--csv", required=True, help="Path to concentration CSV (must have 'time' column)")

    # gen-build: generate CSV from PDE params, then build (still needs composition CSVs)
    p_gb = sub.add_parser("gen-build", help="Generate CSV and build MCNP inputs in one step.")
    add_generator_args(p_gb)
    add_common_build_args(p_gb)
    p_gb.add_argument("--csv-out", default=None, help="(Optional) also save the generated CSV here")

    args = ap.parse_args()

    if args.cmd == "gen-csv":
        df = generate_concentration_dataframe(
            L=args.L, De=args.De, M=args.M, Nx=args.Nx, Nt=args.Nt, Tmax=args.Tmax, M_terms=args.M_terms
        )
        df.to_csv(args.out, index=False)
        if not args.quiet:
            x_cols = [c for c in df.columns if c != "time"]
            x_vals = parse_x_columns(df[["time"] + x_cols])
            mass_over_time = np.trapezoid(df[x_cols].values, x=x_vals, axis=1)
            print(f"Wrote CSV: {args.out}")
            print(f"Mass (first,last): {mass_over_time[0]:.6g}, {mass_over_time[-1]:.6g}")

    elif args.cmd == "build":
        # read template + CSV
        try:
            with open(args.template, "r") as f:
                template_text = f.read()
        except Exception as e:
            print(f"ERROR: unable to read template: {e}", file=sys.stderr); sys.exit(1)
        try:
            df = pd.read_csv(args.csv)
        except Exception as e:
            print(f"ERROR: unable to read CSV: {e}", file=sys.stderr); sys.exit(1)
        run_build_from_df(args, template_text, df)

    elif args.cmd == "gen-build":
        # generate df from PDE
        df = generate_concentration_dataframe(
            L=args.L, De=args.De, M=args.M, Nx=args.Nx, Nt=args.Nt, Tmax=args.Tmax, M_terms=args.M_terms
        )
        if args.csv_out:
            df.to_csv(args.csv_out, index=False)

        try:
            with open(args.template, "r") as f:
                template_text = f.read()
        except Exception as e:
            print(f"ERROR: unable to read template: {e}", file=sys.stderr); sys.exit(1)

        run_build_from_df(args, template_text, df)


if __name__ == "__main__":
    main()



#Without conc csv gen
# import argparse
# import os
# import re
# import sys
# from typing import List, Tuple, Dict, Optional
# import numpy as np
# import pandas as pd
# from zipfile import ZipFile

# # 
# # CSV loaders
# #

# def load_zaid_map(path: str) -> Dict[int, str]:
#     """
#     CSV schema:
#       local_id,zaid
#       1,92235.00c
#       ...
#     """
#     try:
#         df = pd.read_csv(path)
#     except Exception as e:
#         raise ValueError(f"Failed to read ZAID map CSV: {e}")
#     for col in ("local_id", "zaid"):
#         if col not in df.columns:
#             raise ValueError(f"ZAID map CSV missing required column '{col}'")
#     # Clean + validate
#     out: Dict[int, str] = {}
#     for _, row in df.iterrows():
#         try:
#             lid = int(row["local_id"])
#         except Exception:
#             raise ValueError(f"Invalid local_id in ZAID map: {row['local_id']!r}")
#         zaid = str(row["zaid"]).strip()
#         if not zaid:
#             raise ValueError(f"Empty ZAID for local_id={lid}")
#         out[lid] = zaid
#     if not out:
#         raise ValueError("ZAID map CSV produced an empty mapping.")
#     return out


# def load_fracs(path: str, allow_empty: bool = True) -> List[Tuple[int, float]]:
#     """
#     CSV schema:
#       local_id,fraction
#       1,0.123
#       ...
#     Returns list[(local_id, fraction)] without normalization; normalization
#     happens later.
#     """
#     try:
#         df = pd.read_csv(path)
#     except Exception as e:
#         raise ValueError(f"Failed to read fractions CSV ({path}): {e}")
#     if df.empty:
#         if allow_empty:
#             return []
#         raise ValueError(f"Fractions CSV '{path}' is empty.")
#     for col in ("local_id", "fraction"):
#         if col not in df.columns:
#             raise ValueError(f"Fractions CSV '{path}' missing required column '{col}'")
#     out: List[Tuple[int, float]] = []
#     for _, row in df.iterrows():
#         lid = int(row["local_id"])
#         try:
#             frac = float(row["fraction"])
#         except Exception:
#             raise ValueError(f"Invalid fraction for local_id={lid} in '{path}'")
#         if frac < 0:
#             raise ValueError(f"Negative fraction for local_id={lid} in '{path}'")
#         out.append((lid, frac))
#     return out


# # --------------------------
# # Composition utils
# # --------------------------

# def _norm(fracs: List[Tuple[int, float]]) -> Dict[int, float]:
#     s = sum(m for _, m in fracs)
#     if s <= 0:
#         return {}
#     return {ii: m / s for ii, m in fracs}

# def GetComponentFractions(
#     concentration: float,
#     fissilefracs: List[Tuple[int, float]],
#     displacemediumfracs: List[Tuple[int, float]],
#     nondisplacedfracs: List[Tuple[int, float]],
#     media_density: float,
#     fissile_density: float,
#     media_porosity: float = 1.0,
#     mf_min: float = 1e-12,
# ) -> Tuple[List[Tuple[int, float]], float]:
#     """
#     Given local fissile concentration (mass/vol), combine with host fractions to
#     produce [(local_id, mass_fraction)] and total bulk density [g/cc].
#     Drops entries with mass_fraction <= mf_min and renormalizes the rest.
#     """
#     if fissile_density <= 0 or media_density < 0:
#         raise ValueError("Densities must be positive (fissile) / non-negative (media).")
#     if not (0.0 < media_porosity <= 1.0):
#         raise ValueError("media_porosity must be in (0, 1].")
#     if concentration < 0:
#         raise ValueError("concentration must be >= 0.")

#     f = _norm(fissilefracs)
#     d = _norm(displacemediumfracs)
#     n = _norm(nondisplacedfracs)

#     # Remaining displaceable volume (simple linear displacement model)
#     v_rem = (media_porosity - concentration / fissile_density) / media_porosity if media_porosity > 0 else 1.0
#     v_rem = max(0.0, min(1.0, v_rem))

#     rho_nd = media_density * sum(n.values())
#     rho_d = media_density * sum(d.values()) * v_rem
#     rho_f = concentration
#     rho = rho_f + rho_nd + rho_d
#     if rho <= 0:
#         return [], 0.0

#     # Mass contributions by local id
#     mass: Dict[int, float] = {}
#     for ii, mf in f.items():
#         part = mf * rho_f
#         if part > 0.0:
#             mass[ii] = mass.get(ii, 0.0) + part
#     for ii, mf in d.items():
#         part = mf * rho_d
#         if part > 0.0:
#             mass[ii] = mass.get(ii, 0.0) + part
#     for ii, mf in n.items():
#         part = mf * rho_nd
#         if part > 0.0:
#             mass[ii] = mass.get(ii, 0.0) + part

#     combined: List[Tuple[int, float]] = []
#     for ii in sorted(mass):
#         mf = mass[ii] / rho
#         if mf > mf_min:
#             combined.append((ii, mf))

#     s = sum(m for _, m in combined)
#     combined = [(ii, m / s) for ii, m in combined] if s > 0 else []
#     return combined, rho


# # --------------------------
# # CSV parsing of concentration grid
# # --------------------------

# def parse_x_columns(df: pd.DataFrame) -> np.ndarray:
#     """Parse x-positions from CSV header. Accepts 'x=...' or raw numeric column names."""
#     xs = []
#     for c in df.columns:
#         if c == "time":
#             continue
#         m = re.search(r"x\s*=\s*([0-9eE\+\-\.]+)", c)
#         if m:
#             xs.append(float(m.group(1)))
#         else:
#             try:
#                 xs.append(float(c))
#             except Exception:
#                 raise ValueError(f"Cannot parse x from column name '{c}'")
#     return np.array(xs)


# # --------------------------
# # Template mutation helpers
# # --------------------------

# def ensure_surfaces(txt: str) -> str:
#     """
#     Force the surface section to contain exactly these 6 lines at the top:
#       C 101 PX 0.0
#       *102 PY -50
#       *103 PY 50
#       *104 PZ -50
#       *105 PZ 50
#       *1000  PX 0.000000E+00
#     Keep any other lines in that section that don't start with 1000/101..105.
#     """
#     desired_surface_block = [
#         "C 101 PX 0.0",
#         "*102 PY -50",
#         "*103 PY 50",
#         "*104 PZ -50",
#         "*105 PZ 50",
#         "*1000  PX 0.000000E+00",
#     ]
#     start = re.search(r"C\s+Surface cards.*?\n", txt, flags=re.I)
#     end = re.search(r"#surfacecardsend#", txt, flags=re.I)
#     if not start or not end:
#         raise ValueError("Cannot find surface cards section in template.")
#     s_idx, e_idx = start.end(), end.start()

#     section_lines = txt[s_idx:e_idx].splitlines()
#     kept_lines = [
#         line for line in section_lines
#         if not re.match(r"^\s*[C\*]?\s*(1000|101|102|103|104|105)\b", line)
#     ]
#     new_section = "\n".join(desired_surface_block + kept_lines) + "\n"
#     return txt[:s_idx] + new_section + txt[e_idx:]


# def sanitize_materials_area(txt: str) -> str:
#     """
#     Inside the 'Material Cards' block, comment out any headerless isotope lines
#     so that only generated m-cards are active.
#     """
#     start = re.search(r"^\s*C\s*Material Cards.*?$", txt, flags=re.M | re.I)
#     end = re.search(r"^\s*#matcardscardsend#.*?$", txt, flags=re.M)
#     if not start or not end:
#         return txt
#     s, e = start.end(), end.start()
#     block = txt[s:e]

#     def comment_headerless(lines: str) -> str:
#         out = []
#         in_mcard = False
#         for line in lines.splitlines():
#             if re.match(r"^\s*m\d+\s*&", line, flags=re.I):
#                 in_mcard = True
#                 out.append(line)
#                 continue
#             if re.match(r"^\s*[A-Za-z]", line) and not line.strip().startswith("m"):
#                 in_mcard = False
#                 out.append(line)
#                 continue
#             if re.match(r"^\s*C", line):
#                 out.append(line)
#                 continue
#             if re.match(r"^\s*\d{5}\.\d{2}[a-z]\s+-", line):
#                 out.append("C " + line)
#             else:
#                 out.append(line)
#         return "\n".join(out)

#     new_block = comment_headerless(block)
#     return txt[:s] + new_block + txt[e:]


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

#     left_id = 1000 + layer_idx - 1
#     right_id = 1000 + layer_idx
#     cell_id = right_id

#     # Surfaces: left boundary on the first layer (unless 1000 already exists),
#     # and right boundary on every layer.
#     surf_lines = []
#     if layer_idx == 1:
#         already_has_1000 = re.search(r"(?m)^\s*\*?\s*1000\b", template_text) is not None
#         if not already_has_1000:
#             surf_lines.append(f"{left_id}  PX {fnum(x_left)}")
#     surf_lines.append(f"{right_id} PX {fnum(x_right)}")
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

#     # Cell line
#     lat = " ".join(str(s) for s in lateral_surfaces)
#     cell_line = f"{cell_id}  {cell_id}  {-combined_density:.6f} {left_id} -{right_id} {lat} imp:n=1"
#     template_text = insert_before("#cellcardsend#", cell_line + "\n", template_text)

#     # Single ROW cell just before sentinel
#     row_line = f"{row_cell_num}  0  {right_id} {lat} imp:n=0"
#     row_pattern = re.compile(rf"(?m)^\s*{row_cell_num}\s+0\b.*\n?")
#     template_text = row_pattern.sub("", template_text)
#     template_text = insert_before("#cellcardsend#", row_line + "\n", template_text)

#     return template_text


# def add_mt_after_mcards(txt: str, cmt_text: str = "H-H2O.40t  u-uo2.40t") -> str:
#     """Append mt#### line after each m#### block (if missing)."""
#     pat = re.compile(r"(?m)^m(\d+)\s*&[\s\S]*?(?=^m\d+\s*&|\Z)")

#     def repl(m: re.Match) -> str:
#         matnum = m.group(1)
#         block = m.group(0)
#         if re.search(rf"(?m)^mt{matnum}\b", block):
#             return block
#         if not block.endswith("\n"):
#             block += "\n"
#         return block + f"mt{matnum} {cmt_text}\n"

#     return pat.sub(repl, txt)


# # --------------------------
# # Core build
# # --------------------------

# def build_inputs_for_all_times(
#     template_text: str,
#     df: pd.DataFrame,
#     *,
#     bin_width: float,
#     clip_neg: bool,
#     renormalize: bool,
#     center_is_x0: bool,
#     x0_override: Optional[float],
#     zaid_map: Dict[int, str],
#     fissilefracs: List[Tuple[int, float]],
#     displacemediumfracs: List[Tuple[int, float]],
#     nondisplacedfracs: List[Tuple[int, float]],
#     media_density: float,
#     fissile_density: float,
#     media_porosity: float,
#     lateral_surfaces: Tuple[int, int, int, int],
#     world_cell_num: int,
#     row_cell_num: int,
#     mf_min_print: float,
#     quiet: bool,
# ) -> List[Tuple[str, str]]:
#     """
#     Returns list of (filename, filetext) for each time row in df.
#     """
#     # Prepare template
#     template_text = ensure_surfaces(template_text)
#     template_text = sanitize_materials_area(template_text)
#     template_original = template_text

#     if "time" not in df.columns:
#         raise ValueError("CSV must have a 'time' column.")

#     x_cols = [c for c in df.columns if c != "time"]
#     x_vals = parse_x_columns(df[["time"] + x_cols])
#     order = np.argsort(x_vals)
#     x_vals = x_vals[order]
#     times = df["time"].values

#     out_pairs: List[Tuple[str, str]] = []

#     for idx, t_actual in enumerate(times):
#         if not quiet:
#             print(f"[t={t_actual:.6f}s] building…")
#         # fresh template for this time
#         txt = template_original

#         # row’s concentrations, ordered by x
#         C_row = df.iloc[idx][x_cols].values.astype(float)[order]

#         # symmetry cut
#         x = x_vals
#         x0 = (x[0] + x[-1]) / 2.0 if (center_is_x0 and x0_override is None) else (
#             x0_override if x0_override is not None else x[0]
#         )
#         if x0 < x[0] or x0 > x[-1]:
#             raise ValueError("x0 outside domain.")
#         mask_right = x >= x0
#         xR = x[mask_right]
#         CR = C_row[mask_right]

#         # clip + renormalize on right half
#         mass_half_before = np.trapezoid(CR, xR)
#         if clip_neg:
#             CR = np.clip(CR, 0.0, None)
#         mass_half_after = np.trapezoid(CR, xR)
#         if renormalize and mass_half_after > 0:
#             CR *= (mass_half_before / mass_half_after)

#         # bins
#         x_min, x_max = xR[0], xR[-1]
#         edges = np.arange(x_min, x_max + 1e-12, bin_width)
#         if edges[-1] < x_max - 1e-12:
#             edges = np.append(edges, x_max)
#         lefts = edges[:-1]
#         rights = edges[1:]

#         # average concentration in each bin
#         c_bins = []
#         for xl, xr in zip(lefts, rights):
#             sel = (xR >= xl) & (xR <= xr)
#             if not np.any(sel):
#                 j = int(np.argmin(np.abs(xR - 0.5 * (xl + xr))))
#                 c_bins.append(CR[j])
#             else:
#                 c_bins.append(float(np.mean(CR[sel])))
#         c_bins = np.array(c_bins, dtype=float)
#         c_bins = np.clip(c_bins, 0.0, None)

#         # build
#         layer_count = 0
#         for k, (xl, xr, conc) in enumerate(zip(lefts, rights, c_bins), start=1):
#             mix, rho = GetComponentFractions(
#                 concentration=float(conc),
#                 fissilefracs=fissilefracs,
#                 displacemediumfracs=displacemediumfracs,
#                 nondisplacedfracs=nondisplacedfracs,
#                 media_density=media_density,
#                 fissile_density=fissile_density,
#                 media_porosity=media_porosity,
#                 mf_min=mf_min_print,
#             )
#             txt = AddLayer(
#                 txt,
#                 layer_idx=k,
#                 x_left=float(xl),
#                 x_right=float(xr),
#                 combined_mass_fracs=mix,
#                 combined_density=rho,
#                 lateral_surfaces=lateral_surfaces,
#                 world_cell_num=world_cell_num,
#                 row_cell_num=row_cell_num,
#                 zaid_map=zaid_map,
#                 mf_min_print=mf_min_print,
#             )
#             layer_count += 1

#         # tidy + mt lines + remove sentinels
#         txt = re.sub(r"\n{3,}", "\n\n", txt)
#         txt = add_mt_after_mcards(txt, "H-H2O.40t  u-uo2.40t")
#         txt = re.sub(r"(?m)^#(?:cellcardsend|surfacecardsend|matcardscardsend)#.*\n?", "", txt)

#         out_name = f"Slab_t{t_actual:.6f}s.i"
#         out_pairs.append((out_name, txt))

#         if not quiet:
#             print(f"[t={t_actual:.6f}s] layers: {layer_count}, file: {out_name}")

#     return out_pairs


# # --------------------------
# # CLI
# # --------------------------

# def main():
#     p = argparse.ArgumentParser(
#         description="Generate MCNP inputs for every time row in a concentration CSV."
#     )
#     p.add_argument("--template", required=True, help="Path to MCNP template file")
#     p.add_argument("--csv", required=True, help="Path to concentration CSV (must have 'time' column)")
#     p.add_argument("--zaid-map", required=True, help="CSV with columns: local_id,zaid")
#     p.add_argument("--fissile-fracs", required=True, help="CSV with columns: local_id,fraction")
#     p.add_argument("--displace-fracs", required=True, help="CSV with columns: local_id,fraction")
#     p.add_argument("--non-displace-fracs", required=True, help="CSV with columns: local_id,fraction (may be empty)")
#     p.add_argument("--outdir", default="mcnp_outputs", help="Directory to write inputs")
#     p.add_argument("--zip-name", default="mcnp_inputs_all_times.zip", help="Final zip filename")

#     p.add_argument("--bin-width", type=float, default=0.10, help="Bin thickness (m)")
#     p.add_argument("--clip-neg", dest="clip_neg", action="store_true", default=True, help="Clip negatives (default)")
#     p.add_argument("--no-clip-neg", dest="clip_neg", action="store_false", help="Do not clip negatives")
#     p.add_argument("--renormalize", dest="renormalize", action="store_true", default=True, help="Renormalize mass (default)")
#     p.add_argument("--no-renormalize", dest="renormalize", action="store_false", help="Do not renormalize")
#     p.add_argument("--center-is-x0", dest="center_is_x0", action="store_true", default=True, help="Split at center (default)")
#     p.add_argument("--no-center-is-x0", dest="center_is_x0", action="store_false", help="Split at min x instead")
#     p.add_argument("--x0-override", type=float, default=None, help="Explicit x0 location (m)")
#     p.add_argument("--mf-min", type=float, default=1e-12, help="Min mass fraction to print in m-cards")
#     p.add_argument("--quiet", action="store_true", help="Reduce console output")

#     # Densities / media
#     p.add_argument("--media-density", type=float, default=1.0, help="Host density (g/cc)")
#     p.add_argument("--fissile-density", type=float, default=10.5, help="Fissile density (g/cc)")
#     p.add_argument("--media-porosity", type=float, default=1.0, help="Media porosity (0..1)")

#     args = p.parse_args()

#     # Read files
#     try:
#         with open(args.template, "r") as f:
#             template_text = f.read()
#     except Exception as e:
#         print(f"ERROR: unable to read template: {e}", file=sys.stderr)
#         sys.exit(1)

#     try:
#         df = pd.read_csv(args.csv)
#     except Exception as e:
#         print(f"ERROR: unable to read CSV: {e}", file=sys.stderr)
#         sys.exit(1)

#     # Load composition data from CSVs
#     try:
#         zaid_map = load_zaid_map(args.zaid_map)
#         fissile_fracs = load_fracs(args.fissile_fracs, allow_empty=False)
#         displace_fracs = load_fracs(args.displace_fracs, allow_empty=False)
#         nondisp_fracs  = load_fracs(args.non_displace_fracs, allow_empty=True)
#     except Exception as e:
#         print(f"ERROR: composition CSV problem: {e}", file=sys.stderr)
#         sys.exit(1)

#     # Build
#     out_pairs = build_inputs_for_all_times(
#         template_text,
#         df,
#         bin_width=args.bin_width,
#         clip_neg=args.clip_neg,
#         renormalize=args.renormalize,
#         center_is_x0=args.center_is_x0,
#         x0_override=args.x0_override,
#         zaid_map=zaid_map,
#         fissilefracs=fissile_fracs,
#         displacemediumfracs=displace_fracs,
#         nondisplacedfracs=nondisp_fracs,
#         media_density=args.media_density,
#         fissile_density=args.fissile_density,
#         media_porosity=args.media_porosity,
#         lateral_surfaces=(102, -103, 104, -105),
#         world_cell_num=1000,
#         row_cell_num=999,
#         mf_min_print=args.mf_min,
#         quiet=args.quiet,
#     )

#     # Write outputs
#     os.makedirs(args.outdir, exist_ok=True)
#     written = []
#     for name, text in out_pairs:
#         path = os.path.join(args.outdir, name)
#         with open(path, "w") as f:
#             f.write(text)
#         written.append(path)

#     # Zip them
#     zip_path = os.path.join(args.outdir, args.zip_name)
#     with ZipFile(zip_path, "w") as z:
#         for path in written:
#             z.write(path, arcname=os.path.basename(path))

#     if not args.quiet:
#         print(f"\nWrote {len(written)} inputs to: {args.outdir}")
#         print(f"ZIP: {zip_path}")


# if __name__ == "__main__":
#     main()



#Hardoded zaid map n fissile fracs
 
# import argparse

# def main():
#     parser = argparse.ArgumentParser(
#         description="Generate MCNP inputs from concentration bin CSV files."
#     )
#     parser.add_argument(
#         "template",
#         help="Path to the MCNP template text file"
#     )
#     parser.add_argument(
#         "csv",
#         help="Path to the concentration CSV file"
#     )
#     parser.add_argument(
#         "-o", "--outdir", default=".",
#         help="Directory to save generated input files (default: current directory)"
#     )
#     args = parser.parse_args()

#     # For now, just show parsed args.
#     print("Template:", args.template)
#     print("CSV:", args.csv)
#     print("Output directory:", args.outdir)
# #!/usr/bin/env python3
# import argparse
# import os
# import re
# import sys
# from typing import List, Tuple, Dict, Optional
# import numpy as np
# import pandas as pd
# from zipfile import ZipFile

# # --------------------------
# # Composition / ZAID mapping
# # --------------------------
# ZAID_MAP: Dict[int, str] = {
#     1: "92235.00c",
#     2: "92238.00c",
#     3: "08016.00c",
#     4: "08017.00c",
#     5: "08018.00c",
#     6: "01001.00c",
#     7: "01002.00c",
# }

# # UO2 fissile mass split (IDs map to ZAID_MAP above)
# FISSILE_FRACS = [
#     (1, 0.0220370),
#     (2, 0.8594430),
#     (3, 0.118232),
#     (4, 0.000045),
#     (5, 0.000243),
# ]
# # Water (H2O) displaceable host split
# DISPLACE_MEDIUM_FRACS = [
#     (6, 0.111873),
#     (7, 2.57139e-05),
#     (3, 0.885695),
#     (4, 3.58566e-04),
#     (5, 0.00204816),
# ]
# NONDISPLACED_FRACS: List[Tuple[int, float]] = []  # add entries if needed


# def _norm(fracs: List[Tuple[int, float]]) -> Dict[int, float]:
#     s = sum(m for _, m in fracs)
#     if s <= 0:
#         return {}
#     return {ii: m / s for ii, m in fracs}


# def GetComponentFractions(
#     concentration: float,
#     fissilefracs: List[Tuple[int, float]],
#     displacemediumfracs: List[Tuple[int, float]],
#     nondisplacedfracs: List[Tuple[int, float]],
#     media_density: float,
#     fissile_density: float,
#     media_porosity: float = 1.0,
#     mf_min: float = 1e-12,
# ) -> Tuple[List[Tuple[int, float]], float]:
#     """
#     Given local fissile concentration (mass/vol), combine with host fractions to
#     produce [(local_id, mass_fraction)] and total bulk density [g/cc].
#     Drops entries with mass_fraction <= mf_min and renormalizes the rest.
#     """
#     if fissile_density <= 0 or media_density < 0:
#         raise ValueError("Densities must be positive (fissile) / non-negative (media).")
#     if not (0.0 < media_porosity <= 1.0):
#         raise ValueError("media_porosity must be in (0, 1].")
#     if concentration < 0:
#         raise ValueError("concentration must be >= 0.")

#     f = _norm(fissilefracs)
#     d = _norm(displacemediumfracs)
#     n = _norm(nondisplacedfracs)

#     # Remaining displaceable volume (simple linear displacement model)
#     v_rem = (media_porosity - concentration / fissile_density) / media_porosity if media_porosity > 0 else 1.0
#     v_rem = max(0.0, min(1.0, v_rem))

#     rho_nd = media_density * sum(n.values())
#     rho_d = media_density * sum(d.values()) * v_rem
#     rho_f = concentration
#     rho = rho_f + rho_nd + rho_d
#     if rho <= 0:
#         return [], 0.0

#     # Mass contributions by local id
#     mass: Dict[int, float] = {}
#     for ii, mf in f.items():
#         part = mf * rho_f
#         if part > 0.0:
#             mass[ii] = mass.get(ii, 0.0) + part
#     for ii, mf in d.items():
#         part = mf * rho_d
#         if part > 0.0:
#             mass[ii] = mass.get(ii, 0.0) + part
#     for ii, mf in n.items():
#         part = mf * rho_nd
#         if part > 0.0:
#             mass[ii] = mass.get(ii, 0.0) + part

#     combined: List[Tuple[int, float]] = []
#     for ii in sorted(mass):
#         mf = mass[ii] / rho
#         if mf > mf_min:
#             combined.append((ii, mf))

#     s = sum(m for _, m in combined)
#     combined = [(ii, m / s) for ii, m in combined] if s > 0 else []
#     return combined, rho


# def parse_x_columns(df: pd.DataFrame) -> np.ndarray:
#     """Parse x-positions from CSV header. Accepts 'x=...' or raw numeric column names."""
#     xs = []
#     for c in df.columns:
#         if c == "time":
#             continue
#         m = re.search(r"x\s*=\s*([0-9eE\+\-\.]+)", c)
#         if m:
#             xs.append(float(m.group(1)))
#         else:
#             try:
#                 xs.append(float(c))
#             except Exception:
#                 raise ValueError(f"Cannot parse x from column name '{c}'")
#     return np.array(xs)


# def ensure_surfaces(txt: str) -> str:
#     """
#     Force the surface section to contain exactly these 6 lines at the top:
#       C 101 PX 0.0
#       *102 PY -50
#       *103 PY 50
#       *104 PZ -50
#       *105 PZ 50
#       *1000  PX 0.000000E+00
#     Keep any other lines in that section that don't start with 1000/101..105.
#     """
#     desired_surface_block = [
#         "C 101 PX 0.0",
#         "*102 PY -50",
#         "*103 PY 50",
#         "*104 PZ -50",
#         "*105 PZ 50",
#         "*1000  PX 0.000000E+00",
#     ]
#     start = re.search(r"C\s+Surface cards.*?\n", txt, flags=re.I)
#     end = re.search(r"#surfacecardsend#", txt, flags=re.I)
#     if not start or not end:
#         raise ValueError("Cannot find surface cards section in template.")
#     s_idx, e_idx = start.end(), end.start()

#     section_lines = txt[s_idx:e_idx].splitlines()
#     kept_lines = [
#         line for line in section_lines
#         if not re.match(r"^\s*[C\*]?\s*(1000|101|102|103|104|105)\b", line)
#     ]
#     new_section = "\n".join(desired_surface_block + kept_lines) + "\n"
#     return txt[:s_idx] + new_section + txt[e_idx:]


# def sanitize_materials_area(txt: str) -> str:
#     """
#     Inside the 'Material Cards' block, comment out any headerless isotope lines
#     so that only generated m-cards are active.
#     """
#     start = re.search(r"^\s*C\s*Material Cards.*?$", txt, flags=re.M | re.I)
#     end = re.search(r"^\s*#matcardscardsend#.*?$", txt, flags=re.M)
#     if not start or not end:
#         return txt
#     s, e = start.end(), end.start()
#     block = txt[s:e]

#     def comment_headerless(lines: str) -> str:
#         out = []
#         in_mcard = False
#         for line in lines.splitlines():
#             if re.match(r"^\s*m\d+\s*&", line, flags=re.I):
#                 in_mcard = True
#                 out.append(line)
#                 continue
#             if re.match(r"^\s*[A-Za-z]", line) and not line.strip().startswith("m"):
#                 in_mcard = False
#                 out.append(line)
#                 continue
#             if re.match(r"^\s*C", line):
#                 out.append(line)
#                 continue
#             if re.match(r"^\s*\d{5}\.\d{2}[a-z]\s+-", line):
#                 out.append("C " + line)
#             else:
#                 out.append(line)
#         return "\n".join(out)

#     new_block = comment_headerless(block)
#     return txt[:s] + new_block + txt[e:]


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

#     left_id = 1000 + layer_idx - 1
#     right_id = 1000 + layer_idx
#     cell_id = right_id

#     # Surfaces: left boundary on the first layer (unless 1000 already exists),
#     # and right boundary on every layer.
#     surf_lines = []
#     if layer_idx == 1:
#         already_has_1000 = re.search(r"(?m)^\s*\*?\s*1000\b", template_text) is not None
#         if not already_has_1000:
#             surf_lines.append(f"{left_id}  PX {fnum(x_left)}")
#     surf_lines.append(f"{right_id} PX {fnum(x_right)}")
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

#     # Cell line
#     lat = " ".join(str(s) for s in lateral_surfaces)
#     cell_line = f"{cell_id}  {cell_id}  {-combined_density:.6f} {left_id} -{right_id} {lat} imp:n=1"
#     template_text = insert_before("#cellcardsend#", cell_line + "\n", template_text)

#     # Single ROW cell just before sentinel
#     row_line = f"{row_cell_num}  0  {right_id} {lat} imp:n=0"
#     row_pattern = re.compile(rf"(?m)^\s*{row_cell_num}\s+0\b.*\n?")
#     template_text = row_pattern.sub("", template_text)
#     template_text = insert_before("#cellcardsend#", row_line + "\n", template_text)

#     return template_text


# def add_mt_after_mcards(txt: str, cmt_text: str = "H-H2O.40t  u-uo2.40t") -> str:
#     """Append mt#### line after each m#### block (if missing)."""
#     pat = re.compile(r"(?m)^m(\d+)\s*&[\s\S]*?(?=^m\d+\s*&|\Z)")

#     def repl(m: re.Match) -> str:
#         matnum = m.group(1)
#         block = m.group(0)
#         if re.search(rf"(?m)^mt{matnum}\b", block):
#             return block
#         if not block.endswith("\n"):
#             block += "\n"
#         return block + f"mt{matnum} {cmt_text}\n"

#     return pat.sub(repl, txt)


# def build_inputs_for_all_times(
#     template_text: str,
#     df: pd.DataFrame,
#     *,
#     bin_width: float,
#     clip_neg: bool,
#     renormalize: bool,
#     center_is_x0: bool,
#     x0_override: Optional[float],
#     zaid_map: Dict[int, str],
#     fissilefracs: List[Tuple[int, float]],
#     displacemediumfracs: List[Tuple[int, float]],
#     nondisplacedfracs: List[Tuple[int, float]],
#     media_density: float,
#     fissile_density: float,
#     media_porosity: float,
#     lateral_surfaces: Tuple[int, int, int, int],
#     world_cell_num: int,
#     row_cell_num: int,
#     mf_min_print: float,
#     quiet: bool,
# ) -> List[Tuple[str, str]]:
#     """
#     Returns list of (filename, filetext) for each time row in df.
#     """
#     # Prepare template
#     template_text = ensure_surfaces(template_text)
#     template_text = sanitize_materials_area(template_text)
#     template_original = template_text

#     if "time" not in df.columns:
#         raise ValueError("CSV must have a 'time' column.")

#     x_cols = [c for c in df.columns if c != "time"]
#     x_vals = parse_x_columns(df[["time"] + x_cols])
#     order = np.argsort(x_vals)
#     x_vals = x_vals[order]
#     times = df["time"].values

#     out_pairs: List[Tuple[str, str]] = []

#     for idx, t_actual in enumerate(times):
#         if not quiet:
#             print(f"[t={t_actual:.6f}s] building…")
#         # fresh template for this time
#         txt = template_original

#         # row’s concentrations, ordered by x
#         C_row = df.iloc[idx][x_cols].values.astype(float)[order]

#         # symmetry cut
#         x = x_vals
#         x0 = (x[0] + x[-1]) / 2.0 if (center_is_x0 and x0_override is None) else (
#             x0_override if x0_override is not None else x[0]
#         )
#         if x0 < x[0] or x0 > x[-1]:
#             raise ValueError("x0 outside domain.")
#         mask_right = x >= x0
#         xR = x[mask_right]
#         CR = C_row[mask_right]

#         # clip + renormalize on right half
#         mass_half_before = np.trapezoid(CR, xR)
#         if clip_neg:
#             CR = np.clip(CR, 0.0, None)
#         mass_half_after = np.trapezoid(CR, xR)
#         if renormalize and mass_half_after > 0:
#             CR *= (mass_half_before / mass_half_after)

#         # bins
#         x_min, x_max = xR[0], xR[-1]
#         edges = np.arange(x_min, x_max + 1e-12, bin_width)
#         if edges[-1] < x_max - 1e-12:
#             edges = np.append(edges, x_max)
#         lefts = edges[:-1]
#         rights = edges[1:]

#         # average concentration in each bin
#         c_bins = []
#         for xl, xr in zip(lefts, rights):
#             sel = (xR >= xl) & (xR <= xr)
#             if not np.any(sel):
#                 j = int(np.argmin(np.abs(xR - 0.5 * (xl + xr))))
#                 c_bins.append(CR[j])
#             else:
#                 c_bins.append(float(np.mean(CR[sel])))
#         c_bins = np.array(c_bins, dtype=float)
#         c_bins = np.clip(c_bins, 0.0, None)

#         # build
#         layer_count = 0
#         for k, (xl, xr, conc) in enumerate(zip(lefts, rights, c_bins), start=1):
#             mix, rho = GetComponentFractions(
#                 concentration=float(conc),
#                 fissilefracs=fissilefracs,
#                 displacemediumfracs=displacemediumfracs,
#                 nondisplacedfracs=nondisplacedfracs,
#                 media_density=media_density,
#                 fissile_density=fissile_density,
#                 media_porosity=media_porosity,
#                 mf_min=mf_min_print,
#             )
#             txt = AddLayer(
#                 txt,
#                 layer_idx=k,
#                 x_left=float(xl),
#                 x_right=float(xr),
#                 combined_mass_fracs=mix,
#                 combined_density=rho,
#                 lateral_surfaces=lateral_surfaces,
#                 world_cell_num=world_cell_num,
#                 row_cell_num=row_cell_num,
#                 zaid_map=zaid_map,
#                 mf_min_print=mf_min_print,
#             )
#             layer_count += 1

#         # tidy + mt lines + remove sentinels
#         txt = re.sub(r"\n{3,}", "\n\n", txt)
#         txt = add_mt_after_mcards(txt, "H-H2O.40t  u-uo2.40t")
#         txt = re.sub(r"(?m)^#(?:cellcardsend|surfacecardsend|matcardscardsend)#.*\n?", "", txt)

#         out_name = f"Slab_t{t_actual:.6f}s.i"
#         out_pairs.append((out_name, txt))

#         if not quiet:
#             print(f"[t={t_actual:.6f}s] layers: {layer_count}, file: {out_name}")

#     return out_pairs


# def main():
#     p = argparse.ArgumentParser(
#         description="Generate MCNP inputs for every time row in a concentration CSV."
#     )
#     p.add_argument("--template", required=True, help="Path to MCNP template file")
#     p.add_argument("--csv", required=True, help="Path to concentration CSV (must have 'time' column)")
#     p.add_argument("--outdir", default="mcnp_outputs", help="Directory to write inputs")
#     p.add_argument("--zip-name", default="mcnp_inputs_all_times.zip", help="Final zip filename")

#     p.add_argument("--bin-width", type=float, default=0.10, help="Bin thickness (m)")
#     p.add_argument("--clip-neg", dest="clip_neg", action="store_true", default=True, help="Clip negatives (default)")
#     p.add_argument("--no-clip-neg", dest="clip_neg", action="store_false", help="Do not clip negatives")
#     p.add_argument("--renormalize", dest="renormalize", action="store_true", default=True, help="Renormalize mass (default)")
#     p.add_argument("--no-renormalize", dest="renormalize", action="store_false", help="Do not renormalize")
#     p.add_argument("--center-is-x0", dest="center_is_x0", action="store_true", default=True, help="Split at center (default)")
#     p.add_argument("--no-center-is-x0", dest="center_is_x0", action="store_false", help="Split at min x instead")
#     p.add_argument("--x0-override", type=float, default=None, help="Explicit x0 location (m)")
#     p.add_argument("--mf-min", type=float, default=1e-12, help="Min mass fraction to print in m-cards")
#     p.add_argument("--quiet", action="store_true", help="Reduce console output")

#     # Densities / media
#     p.add_argument("--media-density", type=float, default=1.0, help="Host density (g/cc)")
#     p.add_argument("--fissile-density", type=float, default=10.5, help="Fissile density (g/cc)")
#     p.add_argument("--media-porosity", type=float, default=1.0, help="Media porosity (0..1)")

#     args = p.parse_args()

#     # Read files
#     try:
#         with open(args.template, "r") as f:
#             template_text = f.read()
#     except Exception as e:
#         print(f"ERROR: unable to read template: {e}", file=sys.stderr)
#         sys.exit(1)

#     try:
#         df = pd.read_csv(args.csv)
#     except Exception as e:
#         print(f"ERROR: unable to read CSV: {e}", file=sys.stderr)
#         sys.exit(1)

#     # Build
#     out_pairs = build_inputs_for_all_times(
#         template_text,
#         df,
#         bin_width=args.bin_width,
#         clip_neg=args.clip_neg,
#         renormalize=args.renormalize,
#         center_is_x0=args.center_is_x0,
#         x0_override=args.x0_override,
#         zaid_map=ZAID_MAP,
#         fissilefracs=FISSILE_FRACS,
#         displacemediumfracs=DISPLACE_MEDIUM_FRACS,
#         nondisplacedfracs=NONDISPLACED_FRACS,
#         media_density=args.media_density,
#         fissile_density=args.fissile_density,
#         media_porosity=args.media_porosity,
#         lateral_surfaces=(102, -103, 104, -105),
#         world_cell_num=1000,
#         row_cell_num=999,
#         mf_min_print=args.mf_min,
#         quiet=args.quiet,
#     )

#     # Write outputs
#     os.makedirs(args.outdir, exist_ok=True)
#     written = []
#     for name, text in out_pairs:
#         path = os.path.join(args.outdir, name)
#         with open(path, "w") as f:
#             f.write(text)
#         written.append(path)

#     # Zip them
#     zip_path = os.path.join(args.outdir, args.zip_name)
#     with ZipFile(zip_path, "w") as z:
#         for path in written:
#             z.write(path, arcname=os.path.basename(path))

#     if not args.quiet:
#         print(f"\nWrote {len(written)} inputs to: {args.outdir}")
#         print(f"ZIP: {zip_path}")


# if __name__ == "__main__":
#     main()


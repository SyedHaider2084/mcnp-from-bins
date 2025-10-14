# mcnp-from-bins

Automate the workflow from **1-D diffusion profiles** of fissile material to **layered MCNP input decks**. Generate closed-form concentration profiles on a finite Neumann slab, bin them, and synthesize MCNP surfaces, materials (m-cards), and cells for **k-eigenvalue** studies and criticality trends over time.

---

## ✨ What this tool does

- **Generate** diffusion-style concentration fields $C(x,t)$ on $[-L/2, +L/2]$ (Neumann ends; centered source).  
- **Build** layered MCNP decks from any compatible concentration CSV via spatial binning and a displacement/porosity model.  
- **One-shot** mode to generate and build in a single command for parameter sweeps.

**Why:** Many industry assessments assume **uniform slabs**; this tool models **diffusive plumes** (spatial gradients) so you can compare plume-based reactivity against uniform benchmarks at fixed **areal density**.

---

## 📦 Installation

```bash
# create env (optional)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# install package (after you make this pip-installable), or run as a CLI module
pip install -e .
```

- Python ≥ **3.9** recommended. Typical runs are CPU-light unless you set very large `Nx`, `Nt`, or `M-terms`.

---

## 🧪 Physics model (short)

We solve 1-D diffusion for an initially concentrated release on a **finite slab** with **zero flux** (Neumann) boundaries. A cosine-series solution yields  
$$
C(x,t) = a_0 \;+\; \sum_{n=1}^{\infty} a_n \,\cos\!\left(\frac{2\pi n}{L}\,x\right)\,
\exp\!\left(-D_{\mathrm{eff}}\left(\frac{2\pi n}{L}\right)^2 t\right).
$$
; only even modes survive for a centered source. The plume spreads with characteristic time $\tau_2 = L^2/(4\pi^2 D_{\mathrm{eff}})$. Areal density $\Sigma=\int C\,dx$ is conserved in time, while the shape of $C(x,t)$ sets reactivity trends.

**Why max $C(t)$ (hotspot) not mean?** It’s robust to domain length/binning and directly comparable to a uniform slab’s single concentration parameter; it exposes the timing of the near-critical window.

---

## 🧰 Command-line usage

### 1) Generate diffusion CSV
```bash
mcnp-from-bins gen-csv   --L 100              --De 1.77e-9         --M 0.53             --Nx 200 --Nt 50     --Tmax 1.0e11        --M-terms 500        --csv-out out/conc.csv
```
- Units (recommended): `x` in **cm**, `De` in **cm²/s**, `M` (released mass/area) in **g/cm²**; output `C` is **g/cc**.  
- Increase `--M-terms` if you see ringing at early times; ignore `t=0` in physics analyses.

### 2) Build MCNP decks from a CSV
```bash
mcnp-from-bins build   --csv out/conc.csv   --template templates/TemplateFileInfSlabNRVB.txt   --zaid-map inputs/NRVB_zaid_map.csv   --fissile-fracs inputs/U_enriched_fissile_fracs.csv   --displace-fracs inputs/nrvb_displace.csv   --non-displace-fracs inputs/nrvb_non_displace.csv   --outdir decks/ --zip-name decks.zip   --bin-width 0.5 --mf-min 1e-12   --media-density 1.701 --fissile-density 10.97 --media-porosity 0.5   --clip-neg --renormalize --add_terminal_layer --terminal_right 105.0 --terminal_conc 0.0
```

Your MCNP **template** must contain these sentinel tokens on their own lines:

```
#surfacecardsend#
#matcardscardsend#
#cellcardsend#
```

The builder inserts new planes (PX), materials (m####), and cells immediately **before** these markers, then strips the markers in outputs. Keep your **kcode/physics libraries/ROW cell** in the template for reuse. Reserve **cell 999** for ROW.

### 3) One-shot
```bash
mcnp-from-bins gen-build <all gen-csv flags> <all build flags>
```
Runs generator, then immediately layers into MCNP decks (handy for sweeps).

---

## 🧾 Inputs & formats

- **ZAID map (CSV):** `local_id,zaid` (e.g., `1,92235.00c`). Every isotope referenced in pools must exist here; suffix (e.g., `.00c`) must match your XS library.  
- **Composition CSVs:**  
  - `fissile-fracs.csv` (fissile pool)  
  - `displace-fracs.csv` (host, displaceable)  
  - `non-displace-fracs.csv` (host, non-displaceable)  
  Host pools are **jointly normalized** to represent the host partition; each pool is normalized internally across species.
- **Concentration CSV:** Rectangular table with `time` column and numeric spatial headers (`X=<number>`); values are $C(x,t)$. By default, the builder assumes symmetry and layers the **right half** (centered at $x_0$). Use `--no-center-is-x0` or `--x0-override` for asymmetric profiles.

---

## 📐 Units & conversions

Recommended units: **cm**, **cm²/s**, **g**, **g/cc**, **s**.  
If your CSV is in SI: `--x-to-cm 100` (m→cm), `--conc-to-gcc 0.001` (kg/m³→g/cc).

---

## 🧱 Geometry, materials, and ROW cell

- Layers are stacked along **x**; two planes per layer (sequential ids).  
- Lateral boundaries (±Y, ±Z) pass through from your template (e.g., `102 -103 104 -105`).  
- The tool rewrites the **ROW** cell each build to avoid duplicates; keep any prior ROW out of the template or ensure id alignment.  
- Optional **terminal layer** (e.g., right side at 105 cm, zero fissile) provides a buffer/reflector region consistent with the Neumann boundary and maintains robust far-field geometry.

---

## 🔎 Validation & examples (from the report)

- **Uniform-limit check (L ≈ 17 cm):** Diffusive solution tends to uniform $C\to M/L$ at long times, reproducing $k_{\text{eff}}\approx1$ at the tabulated $\Sigma$ (100% HEU case).  
- **Free-space vs finite slab (L = 100 cm):** RMS plume width from CSV tracks $\sqrt{2D_{\mathrm{eff}}t}$ well within the time window; boundary effects remain a small correction.  
- **Effective diffusivity sensitivity:** Max $k_{\text{eff}}$ occurs months (high $D_{\mathrm{eff}}$) to Myr (low $D_{\mathrm{eff}}$) after release; the same rise-peak-fall moderation trajectory appears across cases.  
- **Benchmarking vs uniform slabs:** At equal $\Sigma$, plume and uniform cases achieve comparable peak $k_{\text{eff}}$ across 100%, 5%, 1.9% enrichments, with plume peaks shifted in concentration due to leakage from spatial gradients.

---

## 🧭 Typical settings (from study)

- **Median** $D_{\mathrm{eff}}$ example: $1.77\times10^{-9}\,\text{cm}^2/\text{s}$; `L=100 cm`, `Tmax≈1×10^11 s` (≈3.2 kyr), `M-terms=500`. Tune `k` around the expected peak window per enrichment and $\Sigma$.  
- **Printing threshold:** `--mf-min 1e-12` to suppress machine noise while preserving mass balance. Keep `--clip-neg --renormalize` on.

---

## 🧩 Tuning & troubleshooting

- **Ringy early times:** Increase `--M-terms`; drop `t=0` from analyses.  
- **Huge decks / slow MCNP:** Increase `--bin-width` or reduce `Nx`.  
- **Missing ZAID mapping:** Extend `NRVB_zaid_map.csv`.  
- **Bad densities / odd m-cards:** Check unit multipliers; apply `--conc-to-gcc 0.001` if your CSV is in kg/m³.  
- **ROW overlaps:** Ensure only one ROW cell (id 999 by default) is produced—the builder rewrites it.

---

## 📂 Repo structure (suggested)

```
mcnp-from-bins/
├─ mcnp_from_bins/            # package
├─ templates/
│  └─ TemplateFileInfSlabNRVB.txt
├─ inputs/
│  ├─ NRVB_zaid_map.csv
│  ├─ U_enriched_fissile_fracs.csv
│  ├─ nrvb_displace.csv
│  └─ nrvb_non_displace.csv
├─ examples/
│  ├─ gen_csv_example.sh
│  └─ build_example.sh
├─ out/                       # generated CSVs
├─ decks/                     # generated MCNP inputs + zip
└─ README.md
```

---

## 🔬 Reproducible study notes

The accompanying report documents (could be requested for reading) parameter choices (areal density benchmarks, diffusivity derivations), slab length justification, validation against uniform benchmarks, enrichment sweeps (100%, 5%, 1.9%), and moderation-driven interpretation of $k_{\text{eff}}(t)$. Use it to justify scenario design and to cite equivalence between diffusive and uniform slabs at critical $\Sigma$.

---

## 🙏 Acknowledgements

This repository reflects work carried out in collaboration with EGIS/Galson Sciences context and draws on internal templates and validation procedures for NRVB-hosted systems.

---

## 📄 License

Choose and add a LICENSE (e.g., MIT/BSD-3) appropriate to your institution’s policy.

---

## 📣 Citation

If you use this tool or reproduce figures/tables, please cite:

- Haider, S. *Modelling diffusive profiles of fissile material in NRVB* (Technical Report, Produced for EGIs UK, 2025).  
- *MNCP-from-Bins Tool User Guide* (Produced for EGIs UK, 2025).

---

## 🗺️ Quick start (copy-paste)

```bash
# 1) Generate plume
mcnp-from-bins gen-csv   --L 100 --De 1.77e-9 --M 0.53   --Nx 200 --Nt 50 --Tmax 1.0e11 --M-terms 500   --csv-out out/conc.csv

# 2) Build layered MCNP decks
mcnp-from-bins build   --csv out/conc.csv   --template templates/TemplateFileInfSlabNRVB.txt   --zaid-map inputs/NRVB_zaid_map.csv   --fissile-fracs inputs/U_enriched_fissile_fracs.csv   --displace-fracs inputs/nrvb_displace.csv   --non-displace-fracs inputs/nrvb_non_displace.csv   --outdir decks/ --zip-name decks.zip   --bin-width 0.5 --mf-min 1e-12   --media-density 1.701 --fissile-density 10.97 --media-porosity 0.5   --clip-neg --renormalize --add_terminal_layer --terminal_right 105.0 --terminal_conc 0.0
```


## Intellectual Property & Use

© 2025 Syed Muhammad Shahzaib Haider. All rights reserved.

This repository and its contents (code, scripts, documentation, figures, and generated MCNP decks) are provided for portfolio/research review only. **No license is granted** to use, copy, modify, merge, publish, distribute, sublicense, or sell any part of this work without prior **written permission** from the author.

**Attribution & third-party context:** Certain templates, parameters, and validation procedures reflect work carried out in collaboration with **EGIS UK/ Galson Sciences** in a nuclear criticality context. Those materials and any derivative insights remain subject to contractual and institutional IP restrictions and **are not authorized for reuse**. MCNP is a trademark of Los Alamos National Laboratory; users are responsible for complying with all third-party licenses and export controls.

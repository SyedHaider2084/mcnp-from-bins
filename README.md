**mcnp-from-bins

Generate a 1D concentration grid over time and turn every timestep into a layered MCNP input deck — all from the command line.

Concentration generator: builds a time × x CSV using a cosine-series transient on a finite slab.

Builder: reads the CSV, bins the right half-domain, mixes materials from your ZAID map + fraction CSVs, and writes one MCNP input per time row (plus a zip).

This CLI exposes one workflow: gen-build — generate the concentration CSV and build MCNP inputs in one shot.

Installation
Editable dev install (recommended while iterating)
git clone git@github.com:SyedHaider2084/mcnp-from-bins.git
cd mcnp-from-bins
pip install -e .


This installs a terminal command: mcnp-from-bins.

If you get “command not found”, ensure your Python scripts dir is on PATH (e.g. ~/.local/bin or your conda env’s bin).

Quick start
1) Prepare composition CSVs

Create these four CSV files (you can copy/paste the samples).

zaid_map.csv

local_id,zaid
1,92235.00c
2,92238.00c
3,08016.00c
4,08017.00c
5,08018.00c
6,01001.00c
7,01002.00c


fissile_fracs.csv (composition of the separated fissile; not normalized here)

local_id,fraction
1,0.0220370
2,0.8594430
3,0.118232
4,0.000045
5,0.000243


displace_fracs.csv (composition of the displaceable host; e.g., water that gets pushed out)

local_id,fraction
6,0.111873
7,2.57139e-05
3,0.885695
4,3.58566e-04
5,0.00204816


non_displace_fracs.csv (composition of non-displaceable host; can be empty)

local_id,fraction
# optional rows here; file may be empty

2) Ensure your MCNP template has the sentinels

Your template must include:

A line that contains C Surface cards (the tool uses this to find the surface section),

And these sentinel tags (the tool injects new lines before each):

#surfacecardsend#

#matcardscardsend#

#cellcardsend#

The tool also ensures the lateral reflecting surfaces *102, *103, *104, *105 and the negative-X reflecting plane *1000 PX 0.0 appear under the surface section (with * to mark reflecting).

3) Run gen-build
mcnp-from-bins gen-build \
  --L 10 --De 0.10 --M 1.0 --Nx 1000 --Nt 50 --Tmax 0.1 --M-terms 500 \
  --csv-out ~/Downloads/concentration_bins_generated.csv \
  --template  ~/Downloads/TemplateFileInfSlabNRVB.txt \
  --zaid-map  ~/Downloads/zaid_map.csv \
  --fissile-fracs ~/Downloads/fissile_fracs.csv \
  --displace-fracs ~/Downloads/displace_fracs.csv \
  --non-displace-fracs ~/Downloads/non_displace_fracs.csv \
  --outdir   ~/Downloads/outputs \
  --zip-name mcnp_all_times.zip \
  --bin-width 0.10 \
  --mf-min 1e-12 \
  --media-density 1.0 \
  --fissile-density 10.5 \
  --media-porosity 1.0


Outputs

One MCNP input per time row in ~/Downloads/outputs/, named like Slab_t0.000000s.i, …

A zip at ~/Downloads/outputs/mcnp_all_times.zip.

The generated concentration CSV at ~/Downloads/concentration_bins_generated.csv.

What the tool does
Concentration generator

Solves a finite-slab transient with a cosine series on 
[
−
𝐿
/
2
,
𝐿
/
2
]
[−L/2,L/2]:

𝐶
(
𝑥
,
𝑡
)
=
𝑀
𝐿
+
2
𝑀
𝐿
∑
𝑚
=
1
𝑀
terms
cos
⁡
 ⁣
(
2
𝜋
𝑚
𝑥
𝐿
)
exp
⁡
 ⁣
(
−
𝐷
𝑒
(
2
𝜋
𝑚
𝐿
)
2
𝑡
)
C(x,t)=
L
M
	​

+
L
2M
	​

m=1
∑
M
terms
	​

	​

cos(
L
2πmx
	​

)exp(−D
e
	​

(
L
2πm
	​

)
2
t)

Creates a CSV with columns:
time, x=-L/2, x=..., ..., x=+L/2 (actually in x=<value> format).

MCNP builder

For each time row:

(Default) Split at the center; use the right half only.

Bin into slabs of --bin-width.

Clip negative concentrations (unless --no-clip-neg) and optionally renormalize the half-domain mass.

Mix bulk density and mass fractions using:

fissile composition (from --fissile-fracs) at --fissile-density,

displaceable host (from --displace-fracs) scaled by remaining --media-porosity,

non-displaceable host (from --non-displace-fracs) at --media-density.

Insert surfaces (PX), m#### blocks, and cell lines before the template sentinels.

Append mt#### H-H2O.40t u-uo2.40t after each m#### if missing.

Write one input per time row + a zip.

CLI reference
Subcommand: gen-build

Generate the concentration CSV and build MCNP inputs in one go.

Generator (required)

--L FLOAT  Slab length

--De FLOAT Effective diffusivity

--M FLOAT  Total released mass per unit area (sets scale of C)

--Nx INT  Number of spatial bins (CSV has Nx+1 x-columns)

--Nt INT  Number of time steps (CSV has Nt+1 rows)

--Tmax FLOAT Total time span

--M-terms INT Number of cosine terms (default 500)

--csv-out PATH Write the generated CSV here

Builder (required)

--template PATH MCNP template file (must contain the 3 sentinels)

--zaid-map PATH CSV with local_id,zaid

--fissile-fracs PATH CSV with local_id,fraction

--displace-fracs PATH CSV with local_id,fraction

--non-displace-fracs PATH CSV with local_id,fraction (may be empty)

--outdir PATH Output directory (default mcnp_outputs)

--zip-name NAME.zip Zip name (default mcnp_inputs_all_times.zip)

--bin-width FLOAT Slab thickness (same units as x)

--mf-min FLOAT Drop mass-fraction terms ≤ this (default 1e-12)

--media-density FLOAT Host density (g/cc or your consistent unit)

--fissile-density FLOAT Separated fissile density (same unit system)

--media-porosity FLOAT Displaceable fraction (0..1)

--clip-neg / --no-clip-neg Clip negatives (default: clip)

--renormalize / --no-renormalize Conserve half-domain mass (default: yes)

--center-is-x0 / --no-center-is-x0 Split at center vs min-x

--x0-override FLOAT Explicit split location

--quiet Less console output

Units
The tool treats CSV concentration values as mass density of fissile. Use a consistent unit system across the CSV and the density flags.

CSV schemas (composition)
zaid_map.csv
column	example
local_id	1
zaid	92235.00c
fissile_fracs.csv, displace_fracs.csv, non_displace_fracs.csv
column	example
local_id	3
fraction	0.118232

Values don’t need to be normalized; the tool normalizes internally.

Fractions ≤ --mf-min are dropped before printing m#### lines.

Template expectations

A line containing C Surface cards exists.

Sentinels:

#surfacecardsend#

#matcardscardsend#

#cellcardsend#

The builder reserves IDs 999 (ROW cell) and 1000+ (slab planes). Avoid hand-using them.

The tool ensures these under the surface section (with * for reflecting):

C 101 PX 0.0
*102 PY -50
*103 PY 50
*104 PZ -50
*105 PZ 50
*1000 PX 0.000000E+00

Examples
Default water + UO₂ case (matches the CSV samples above)
mcnp-from-bins gen-build \
  --L 10 --De 0.10 --M 1.0 --Nx 1000 --Nt 50 --Tmax 0.1 --M-terms 500 \
  --csv-out ./concentration_bins.csv \
  --template ./TemplateFileInfSlabNRVB.txt \
  --zaid-map ./zaid_map.csv \
  --fissile-fracs ./fissile_fracs.csv \
  --displace-fracs ./displace_fracs.csv \
  --non-displace-fracs ./non_displace_fracs.csv \
  --outdir ./outputs --zip-name mcnp_all_times.zip \
  --bin-width 0.10 --mf-min 1e-12 \
  --media-density 1.0 --fissile-density 10.5 --media-porosity 1.0

Troubleshooting

mcnp-from-bins: command not found
Re-install from repo root:
pip uninstall mcnp-from-bins -y && pip install -e .
Ensure your Python scripts directory is on PATH.

ModuleNotFoundError: No module named 'mcnp_from_bins'
You ran the command outside the installed environment or didn’t install from repo root. Reinstall with pip install -e ..

ERROR: unable to read template/CSV
Use absolute paths or quote paths with spaces.

“Cannot parse x from column name …”
Non-time columns must be either raw numbers (0.0, 0.1, …) or x=<number>.

Unexpected densities/fractions
Check unit consistency and consider --clip-neg (default) to remove tiny negatives.

Contributing

PRs welcome. Python ≥ 3.10. Core deps: numpy, pandas.

License

MIT (see LICENSE).**

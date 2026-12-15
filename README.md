# Challenge 2.5: fast atomic-resolution TEM images, both tracks

| File | Track | What it does |
|---|---|---|
| `solution.py` | 1 | physics generator; amorphous texture from the specimen seed |
| `solution_meso.py` | 1 | the same, film texture only from the mesoscale exit wave (`hd.patch_input`) |
| `solution_track2.py` | 2 | finds the field, rebuilds its description, uses the same generator; both evaluation modes |
| `unet/solution_unet.py` | 1 | trained networks: U-Net (particles, films), BeamNet (single crystals); grains: two-beam model |
| `unet/solution_unet_track2.py` | 2 | the same networks, option B |

## Run

Replace `/path/to/hakthon`, `YOUR_USER` and `YOUR_ACCOUNT` in the scripts first. The folder `src` is `$HK/work` in the commands below.
`hk_tables.npz` (203 MB, too large for GitHub) is not included: create it once with `python src/make_tables.py src/hk_tables.npz`.
The network weights are not included yet; training is still running.


    source /path/to/hakthon/env.sh
    python -m mlm3.hrtem_desc $HK/work/solution.py --seed 777
    python -m mlm3.hrtem $HK/work/solution_track2.py --backend harness --seed 777
    sbatch $HK/work/official.slurm                # track 1, seeds 777 and 4242
    sbatch $HK/work/official2.slurm               # track 2, option B
    sbatch $HK/work/dev/official2a.slurm          # track 2, option A: starts the TEM twin on the node
    sbatch $HK/work/unet/official_nn.slurm        # the networks, both tracks

The official scorer imports `resource` and runs on Linux only.

## Physics generator (`hkgen.py`, `hkphys.py`, `hkframe.py`)

| Specimens | Model |
|---|---|
| amorphous films | thickness from the spec, texture, absorption for the atomic level's collection angle |
| particles | many-beam scattering matrix over the chord thickness; core-shell: shell, core, shell; more than 4 million atoms: two-beam model, as in the reference |
| polycrystals | two-beam model per grain; amorphous grain-boundary film with texture |
| single crystals | one-period scattering matrices computed offline (`make_tables.py` -> `hk_tables.npz`), lattice displacement of defects |

## Track 2, running twin (`hkregister.py`)

The stage misses its target by up to about 500 nm. The field is found in the input image: texture fingerprint and
mass-thickness map (films, particles), bend contours (Si wedge), grain boundaries (HEA); then cross-correlation.
The column's aberrations are constants of the twin's default start state (`COLUMN` in `solution_track2.py`).
The Si bicrystal is not found: its input image holds almost no signal.

## What it takes from the twin (check with the organisers)

* `hd.patch_input`; specimen geometry from the spec; `RenderContext.field`; `ReflectionSet`;
* texture functions `gaussian_potential`, `amorphous_tile`, `projected_potential` (in every variant for the Si3N4 grain
  boundaries, the Si wedge's surface layer and the bicrystal's glue);
* offline only: atomic planes of one crystal period (`make_tables.py`), multislice images and zone-axis tables as training data.

No `lod="atomic"`, `Multislice` or `ZoneLUT` at run time. White noise of 3e-6 (crystals 3e-5) is added: otherwise float
rounding and lattice fringes parallel to the pixel rows count as seams.

`dev/` holds diagnostic scripts; they do use the reference renderer.

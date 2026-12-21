# Pipeline Methods

Algorithmic and mathematical description of the linumpy serial-OCT processing
pipelines, prepared for a methods section. Two Nextflow workflows are covered:

1. **Preprocessing** — `workflows/preproc/preproc_rawtiles.nf`
2. **3-D Reconstruction** — `workflows/reconst_3d/soct_3d_reconst.nf`

## Notation

| Symbol | Meaning |
|--------|---------|
| $I(z, y, x)$ | 3-D volume, axes ordered (Z, Y, X) |
| $\mathrm{AIP}(y, x) = \tfrac{1}{N_z}\sum_z I(z, y, x)$ | average intensity projection along Z |
| $\mathrm{NCC}(a, b) = \tfrac{\sum (a-\bar a)(b-\bar b)}{\sqrt{\sum(a-\bar a)^2\sum(b-\bar b)^2}}$ | zero-lag normalized cross-correlation (Pearson) |
| $\delta = (\delta_y, \delta_x)$ | XY translation (pixels unless noted) |
| $\Delta$ | axial voxel size |
| $r$ | lateral resolution (mm/pixel) |

All file/line citations refer to the linumpy source tree.

---

## 1. Preprocessing Pipeline (`preproc_rawtiles.nf`)

**Input.** Raw OCT tiles in directories named `tile_x{X}_y{Y}_z{Z}/`, each
containing `.bin` frames plus acquisition metadata.

**Output.** Per-slice 3-D mosaic grids `mosaic_grid_3d_z{Z}.ome.zarr`, a
pairwise XY shift file `shifts_xy.csv`, and an optional `slice_config.csv`.

### 1.1 Mosaic grid assembly — `linum_create_mosaic_grid_3d.py`

Each slice's tiles are placed on a **regular, non-overlapping grid** indexed by
their `(mx, my)` motor coordinates extracted from the folder name
(<ref_file file="/Users/frans/code/linumpy/linumpy/mosaic/discovery.py" />).
Tiles are resampled to an isotropic output resolution $r_\text{out}$ (default:
native, i.e. no resampling) and written into a sharded OME-Zarr:

$$
\text{tile\_size}_d = \left\lfloor N_d \cdot r_d \cdot 1000 \,/\, r_\text{out} \right\rfloor,
\qquad
\text{mosaic\_shape} = \bigl[N_z,\; N_\text{tiles,y}\,\text{tile\_size}_y,\; N_\text{tiles,x}\,\text{tile\_size}_x\bigr]
$$

(<ref_snippet file="/Users/frans/code/linumpy/scripts/mosaic/linum_create_mosaic_grid_3d.py" lines="342-348" />).
Resampling uses anti-aliased Gaussian pre-filtering followed by spline zoom
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/gpu/interpolation.py" lines="163-195" />).
No overlap blending is applied at this stage — that is deferred to the
reconstruction pipeline.

### 1.2 Galvo shift correction — `--fix_galvo_shift`

The galvo mirror's return sweep records a few extra A-lines at a different
optical state, producing a dark/bright band. Let $A \in \mathbb{R}^{N_a \times N_b}$
be the per-tile AIP and $\bar A(y) = \mathrm{mean}_x A(y,x)$ the median-filtered
(size 5) 1-D profile. With the return-window width $w = n_\text{extra}$ known
from metadata, the band start $p$ is found by matched gradients
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/geometry/galvo.py" lines="62-101" />):

$$
\mathbf g(y) = |\bar A(y{+}1) - \bar A(y)|,\qquad
p = \arg\max_y \mathbf g(y)\cdot \mathbf g(y+w).
$$

The corrective circular shift is $s = N_a - p - w$. A confidence score
$C = 0.40\,c_b + 0.35\,c_s + 0.25\,c_d \in [0,1]$ combines boundary contrast,
significant-drop ratio, and average drop depth
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/geometry/galvo.py" lines="182-250" />);
the fix is applied only when $C \ge$ `galvo_confidence_threshold` (default 0.6).
For multi-tile slices, up to 5 centre tiles are sampled and the best confidence
is penalised by $\sqrt{n_\text{consistent}/n_\text{sampled}}$.

### 1.3 Camera shift correction — `--fix_camera_shift` (legacy)

For old data with a saturated first A-line, the brightest row of the AIP is
rolled to the edge of the A-scan axis and the saturated corner is filled from
its neighbour (<ref_snippet file="/Users/frans/code/linumpy/linumpy/microscope/oct.py" lines="124-133" />).

### 1.4 XY shift estimation from metadata — `linum_estimate_xy_shift_from_metadata.py`

For each consecutive slice pair $(i, i{+}1)$ the mosaic extents
$(x_\text{min}, x_\text{max}, y_\text{min}, y_\text{max})$ in mm are computed
from motor stage positions (<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/discovery.py" lines="66-147" />).
Two boundary estimates of the inter-slice drift are formed:

$$
\Delta x_\text{min} = x_\text{min}^{(i)} - x_\text{min}^{(i+1)},\qquad
\Delta x_\text{max} = x_\text{max}^{(i)} - x_\text{max}^{(i+1)},
$$

and similarly for $y$. The estimate with the **smaller absolute magnitude** is
selected, since grid expansion moves only one boundary while the opposite
boundary reflects true tissue drift
(<ref_snippet file="/Users/frans/code/linumpy/scripts/stacking/linum_estimate_xy_shift_from_metadata.py" lines="94-115" />).
A transition is flagged `reliable=0` when the grid shape changed between slices.
Shifts are stored in mm and pixels in `shifts_xy.csv`.

### 1.5 Slice config generation — `linum_generate_slice_config.py`

Produces `slice_config.csv` with columns `slice_id, use, exclude_reason, ...`.
The first `exclude_first_slices` (default 1) calibration slices are marked
`use=false`. When `--detect_galvo` is set, per-slice galvo confidence is
stamped via `detect_galvo_for_slice`
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/geometry/galvo.py" lines="104-179" />).

### 1.6 Optional QC outputs

- **AIPs** (`generate_aip`): mean Z-projection saved as PNG.
- **Mosaic previews** (`generate_mosaic_preview`): orthogonal-view screenshots.

---

## 2. 3-D Reconstruction Pipeline (`soct_3d_reconst.nf`)

**Input.** Mosaic grids + `shifts_xy.csv` (+ optional `slice_config.csv`).

**Output.** Multi-resolution OME-Zarr volume `{subject}.ome.zarr` with pyramid
levels at 10, 25, 50, 100 µm, plus previews, metrics, and (optionally) an
atlas-aligned volume.

### Stage 1 — Per-slice preprocessing

#### 1a. Resampling (optional, `resolution > 0`)

Mosaic grids are resampled to the target lateral resolution (default 10 µm/px)
via anti-aliased Gaussian + spline zoom
(<ref_file file="/Users/frans/code/linumpy/scripts/mosaic/linum_resample_mosaic_grid.py" />).

#### 1b. Focal curvature correction (optional, `fix_curvature_enabled`)

The tissue–water interface is where the brightness rises most steeply with
depth, $z_0(y,x) = \arg\max_z \partial_z I$, after a mean over
$\sigma_{xy}$ pixels in the plane and Gaussian smoothing over $\sigma_z$ planes.
It is looked for in every tile by itself, and a parabola through the steepest
plane and its neighbours gives a fraction of a plane.

Tiles without a surface in the window (water, tissue that starts above the
window) are left out. The others are brought to one common depth $d$, because
curvature shifts every depth by the same amount while the fit multiplies. The
mean tilt $T(y,x)$ of these tiles is taken out, a smooth "flatfield" $F(y,x)$ is
fitted to the rest with linum-basic (`fix_curvature_smoothness`, default 3).

This shape still holds the mean shape of the tissue surface, which is not flat.
In the overlap of two tiles the tissue is the same, so a depth difference there
comes from the optics alone: for tiles $s$ pixels apart it is $f(y) - f(y-s)$.
Its mean over the overlap gives the slope of $f$, its change across the overlap
the bend. With the median of these differences over all pairs of neighbours, a
plane and a parabola along each axis, $P(y,x)$, bring both to the measured values
(nominal overlap from `stitch_overlap_fraction`). The per-A-line correction is

$$
\text{corr}(y,x) = T(y,x) + (F(y,x) - 1)\,d + P(y,x),\qquad
I'(z, y, x) = I\bigl(z + \text{corr}(y,x),\; y,\; x\bigr)
$$

implemented as a sub-voxel shift with linear interpolation between adjacent
planes; beyond either end of the window the outermost plane is repeated
(`shift_a_lines` in <ref_file file="/Users/frans/code/linumpy/linumpy/geometry/focal_curvature.py" />).
The smoothness was chosen on 276 slabs of five brains: of the weights 0.3, 1, 3
and 10, a weight of 3 left the flattest surface.
A smoothing in depth of 2 planes instead of 1 adds curvature that is not there.
The tilt is taken out before the fit because the fit is a sum of cosines, which
bend a tilted tile back at its edges.
On 276 slabs of five brains the depth step left in the overlaps is 0.1 to 0.7 µm
(median per brain and axis); without the step on the overlaps it is 0.5 to 3.6 µm.
A slab with fewer than five usable tiles has no shape of its own.

**One shape per acquisition** (`fix_curvature_pooled`, default on). The optics are
the same for all slabs, so the shape taken out is the pixelwise median over the
slabs. Slabs further from it than four robust standard deviations (and at least
0.1 plane rms) are left out and the median is taken again until nothing changes.
These are the slabs whose tissue starts above the imaging window: the detected
surface is not the tissue surface there, and its step between tiles is wrong by up
to 13 µm. The step was also measured without a surface, by matching the texture of
the tissue in the overlaps: it is the same in all slabs of a brain, and in the slabs
left out it differs from the pooled shape by 0.4 to 3.5 µm (median per brain and
axis) where the slab's own shape is off by 1 to 10 µm.
A quadratic surface $\hat z_0 = a + by + cx + dy^2 + exy + fx^2$ is also
available in `linumpy/geometry/interface.py:fit_interface` but is not used by
the current script.

#### 1c. Illumination correction (optional, `fix_illum_enabled`)

**Model (BaSiC).** Each tile $A_i$ is decomposed as
$A_i = F \odot B_i + D + E_i$, where $F$ is a smooth multiplicative flat-field,
$D$ an additive dark-field, $B_i$ a per-tile baseline, and $E_i$ a sparse
residual. The optimisation is a reweighted $\ell_1$ problem
(<ref_file file="/Users/frans/code/linumpy/scripts/illumination/linum_fix_illumination_basic.py" />):

$$
\min_{F, D, B_i}\; \sum_i \|A_i - F\odot B_i - D\|_{1,w} + \lambda_F\|F\|_* + \lambda_D\|D\|_1
$$

Correction: $\hat A_i = (A_i - D)/F$. The fit is done by linum-basic, with
$\lambda_s = \mathrm{dct\_energy}(\bar D)/800$ and
$\lambda_d = \mathrm{dct\_energy}(\bar D)/2000$ unless
`fix_illum_smoothness_flatfield` sets the first, solved by inexact ALM with
DCT-domain soft-thresholding.

When `fix_illum_per_z_fit=true`, a separate flat-field is fitted per axial
plane; otherwise one global field is applied to all planes. The dark-field is
optionally estimated externally as a per-pixel low percentile of the pooled
tile stack (default `darkfield_percentile=10`).

A per-plane flat-field already makes every plane uniform as acquired. Rolling
the A-lines afterwards (1b) moves each one to a plane with a different mean
level and leaves a ramp across every tile. With `fix_illum_per_z_fit=true`, set
`fix_curvature_before_illum=true` so the roll runs first and each plane is
fitted in the flattened geometry.

### Stage 2 — XY tile stitching

#### 2a. Global transform estimation (optional, `stitch_global_transform`)

A single $2\times2$ affine $M$ is fitted across a pool of mid-brain slices to
capture the instrument's scan-to-stage geometry (slice-invariant). For each
neighbour tile pair, the sub-pixel displacement is measured by **phase
correlation** on the Z-projected overlap
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/registration/phase_correlation.py" lines="44-68" />):

$$
R(\boldsymbol\xi) = \mathcal F^{-1}\!\left\{\frac{\mathcal F(a)\,\overline{\mathcal F(b)}}{|\mathcal F(a)\,\overline{\mathcal F(b)}|}\right\},\qquad
\hat{\boldsymbol\delta} = \arg\max_{\boldsymbol\xi} R(\boldsymbol\xi).
$$

All pair displacements are pooled and a least-squares affine is solved
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/motor.py" lines="333-347" />):

$$
\begin{bmatrix} \vdots \\ \delta_y^{(i)} \\ \delta_x^{(i)} \\ \vdots \end{bmatrix}
= \begin{bmatrix} \vdots \\ r_i\; c_i\; 0\; 0 \\ 0\; 0\; r_i\; c_i \\ \vdots \end{bmatrix}
\begin{bmatrix} a\\b\\c\\d \end{bmatrix},\qquad
M = \begin{bmatrix} a&b\\c&d \end{bmatrix}.
$$

Optional histogram matching and Otsu-based empty-overlap filtering are applied
before phase correlation. The fitted $M$ is reused for every slice.

#### 2b. 3-D stitching with blend-shift refinement — `stitch_3d_with_refinement`

Tile positions are computed from $M$ (or the per-slice LS fit) via
$\mathbf p_{ij} = M\,[i,\, j]^\top$
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/motor.py" lines="545-601" />).
The Lefebvre (2017) motor model extracts scan-to-stage rotation
$\theta = \arctan2(-b, d)$, motor-axis non-perpendicularity
$\phi = \arctan2(a, c) + \theta$, and effective overlaps
$O_x = 1 - \sqrt{b^2+d^2}/W$, $O_y = 1 - \sqrt{a^2+c^2}/H$.

**Blend-shift refinement** (`refinement_mode=blend_shift`): for each tile, the
mean sub-pixel offset from all neighbour phase-correlation estimates is
applied as a cubic-interpolation shift to the tile content before blending
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/motor.py" lines="645-681" />):

$$
\bar{\delta} = \frac{1}{2n}\sum_{k=1}^{n} \boldsymbol\delta_k,\qquad
\text{tile}' = \mathrm{shift}(\text{tile},\; (0, \bar\delta_y, \bar\delta_x),\;\text{order}=1).
$$

Shifts exceeding `max_blend_refinement_px` (default 10) are clamped.

**Blending methods** (`stitch_blending_method`, default `diffusion`):

- `none`: overwrite.
- `average`: $\alpha = 0.5$ in overlap, $\alpha = 1$ elsewhere
  (<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/grid.py" lines="686-701" />).
- `diffusion`: solve Laplace's equation on the overlap mask with tile
  boundaries as Dirichlet conditions
  (<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/grid.py" lines="734-752" />):
  $$\nabla^2 u = 0 \;\text{in}\; \Omega,\quad u|_{\partial\Omega_1}=t_1,\; u|_{\partial\Omega_2}=t_2.$$

### Stage 3 — Per-slice corrections

#### 3a. Beam-profile / PSF correction (`compensate_psf_enabled`)

Three estimators:

- **Model-free** (default, `compensate_psf_method='model_free'`): the
  tissue-averaged axial profile $p(z) = \mathrm{median}_{(y,x)\in\mathcal M} I(z,y,x)$
  is estimated from agarose (Otsu-masked) A-lines, background-subtracted and
  normalised, then divided out
  (<ref_file file="/Users/frans/code/linumpy/scripts/attenuation/linum_compensate_psf_model_free.py" />):
  $$I'(z,y,x) = \frac{I(z,y,x)}{1 + \mathrm{psf}(z)},\qquad \mathrm{psf}(z) = \frac{p(z) - p_\text{bg}}{p_\text{bg}}.$$

- **Pooled** (`compensate_psf_method='pooled'`): the agarose profile of a
  single slab is not a stable estimate of the beam. The agarose share of a
  slab varies, so the same tissue comes out flat in one slab and steep in the
  next. The beam belongs to the optics: its focus sits at the same plane of
  the imaging window in every slab, while the tissue face sits higher or
  lower from slab to slab. Here every slab contributes its agarose profile
  $p_s(z)$ and the plane $f_s$ of its tissue face
  (<ref_file file="/Users/frans/code/linumpy/linumpy/psf/profile.py" />). With
  $z$ the plane of the window, the pooled profile is built from its change
  between successive planes, the median over the slabs that have agarose at
  both, which are those with $z > f_s$:
  $$\log P(z+1) - \log P(z) = \mathrm{median}_{s:\,z > f_s}\,[\log p_s(z+1) - \log p_s(z)],$$
  which does not step where the slabs with a deep tissue face come in.
  Every slab is then divided by the same value at the same plane:
  $$I'_s(z,y,x) = \frac{I_s(z,y,x)}{P(z)/\min_{z'} P(z')}.$$
  Three processes: `estimate_beam_profile` (per slab), `pool_beam_profile`
  (once), `apply_beam_profile` (per slab).

- **Confocal model** (`compensate_psf_method='model'`): a confocal Lorentzian
  PSF $\mathrm{PSF}(z; z_f, z_R, A) = A/[(z-z_f)^2/z_R^2 + 1]$ is fit to agarose
  profiles by grid search + iterative refinement
  (<ref_file file="/Users/frans/code/linumpy/linumpy/psf/extract.py" />), then
  $$I' = (I - p_\text{bg})/\mathrm{PSF}_{3D} + p_\text{bg}.$$
  The model fit falls back to model-free on failure.

#### 3b. Interface cropping — `crop_interface`

The tissue surface is detected as $z_0 = \arg\max_z \partial_z I$ (smoothed
Gaussian, restricted to the top half of Z) and the volume is cropped to
$I[z_0 : z_0 + D]$ with $D = $ `crop_interface_out_depth` (default 600 µm)
(<ref_file file="/Users/frans/code/linumpy/scripts/mosaic/linum_crop_3d_mosaic_below_interface.py" />).

The crop is one depth for the whole slab, so it assumes a cut face parallel to
the scan plane. When the blade and the scan plane are at an angle the cut face
is a tilted plane in the volume: the crop then starts above the tissue on one
side of the slab and inside it on the other, and the first slab cut after the
sample is re-levelled is a wedge. With `crop_interface_flatten_tilt` the
surface depth of every tissue A-line (the steepest rise of the smoothed
signal) is fitted with a plane $z = a + b\,y + c\,x$, leaving out A-lines more
than three planes from it. When at least 75 % of the tissue A-lines lie within
three planes of the plane and it spans four planes or more over the tissue,
every A-line is slid along Z, with linear interpolation, so that
the plane is level at its median depth. The crop follows as before. A slab
whose surface fits a plane less well is left as scanned; that includes the
wedge itself, whose lower face is level. This is
the axial counterpart of the angle between the motor axes in the tile
position model of §4b (Lefebvre et al. 2017): one more angle between two
frames that are nominally aligned.

#### 3c. Depth attenuation compensation (`compensate_attenuation_enabled`)

All four estimators share the Vermeer (2014) depth-resolved attenuation
coefficient (<ref_file file="/Users/frans/code/linumpy/linumpy/intensity/attenuation.py" />):

$$
\hat\mu[i] = \frac{1}{2\Delta}\ln\!\left(1 + \frac{I[i]}{\sum_{j=i+1}^{N-1} I[j] + C}\right).
$$

The methods differ in the finite-range term $C$ and preprocessing:

| Method | $C$ | Preprocessing |
|--------|-----|---------------|
| Vermeer 2014 | $0$ | raw |
| Smith 2015 | $I[i_\text{max}]/(2\hat\mu_E\Delta)$ (linearised) | XY median, log-gradient $\hat\mu_E$ |
| Liu 2019 | $I[i_\text{max}]/(\exp(2\hat\mu_E\Delta)-1)$ (exact) | XY median, per-A-line LSQ $\hat\mu_E$ |
| **Li 2020** (default) | same as Liu | + noise-floor subtraction + SNR truncation at 6 dB |

The attenuation map is converted to a multiplicative bias field via cumulative
optical depth
(<ref_snippet file="/Users/frans/code/linumpy/scripts/attenuation/linum_compensate_attenuation_inplace.py" lines="188-193" />):

$$
\mathrm{OD}[i] = \int_0^i \mu_\text{vox}(z)\,dz,\qquad
\mathrm{bias}[i] = \exp(-2\cdot s\cdot\mathrm{OD}[i]),\qquad
I' = I / \mathrm{bias},
$$

with strength $s = $ `compensate_attenuation_strength` (default 0.3) and
$\mathrm{bias}$ clamped to $\ge$ `min_bias` (default 0.05) to limit noise gain.
With `compensate_attenuation_calibrate_strength` the strength is fitted on each
slab instead: the value at which the median tissue level has no trend over the
planes below the surface that go into the stack
(`compensate_attenuation_calibrate_planes`). A fixed strength over-corrects the
slabs imaged with the focus deep below the surface.

The tissue mask is a 3D Otsu threshold on the slab by default
(`compensate_attenuation_tissue_mask='voxel'`). That marks bright voxels, not
tissue: where the signal falls quickly with depth only the top planes of the
brightest tissue pass, the gain is applied inside that part alone (a step
along its outline) and the calibration finds no column to fit on. With
`'column'` a column is tissue over its whole depth or not at all. Its score
is the mean of its ten brightest planes, which does not depend on the height
of the surface along the column, and the Otsu threshold is taken on the
logarithm of the score, because a threshold on the score itself cuts between
dim and bright tissue.

#### 3d. Per-slice intensity normalization — `normalize`

For each slice $k$: clip at $P_{99.9}$, subtract the agarose median background,
and divide by a global divisor $P_{90}(P_{\max,z} - \text{bg}_z)$
(<ref_file file="/Users/frans/code/linumpy/scripts/illumination/linum_normalize_intensities_per_slice.py" />):

$$
I'_k = \frac{\min(I_k,\, P_{99.9}(I_k)) - \mathrm{median}(I_k[\text{agarose}])}{P_{90}(\{P_{\max,z} - \text{bg}_z\}_k)}.
$$

### Stage 4 — Common-space alignment

#### 4a. Re-homing detection (optional, `detect_rehoming`)

For each pairwise step $s_i$ with $\|s_i\| >$ `rehoming_max_shift_mm`, a glitch
is detected when an adjacent step nearly cancels it
(<ref_file file="/Users/frans/code/linumpy/scripts/analysis/linum_detect_rehoming.py" />):

$$
\exists\, j\in\{i{-}1,\, i{+}1\}:\; \|s_i + s_j\| < f_\text{return}\,\|s_i\|,
\qquad f_\text{return} = \texttt{rehoming\_return\_fraction}\;(0.4).
$$

Glitches are replaced by the local median of non-outlier neighbours; genuine
re-homing events (large steps that persist) are preserved. Output:
`shifts_xy_clean.csv` with a `reliable` column.

#### 4b. Bring to common space — `plan_common_space`, `bring_to_common_space`

`plan_common_space` runs once: it integrates the shifts, sizes the common
frame and writes where each slice sits in it (`common_space_plan.csv`).
`bring_to_common_space` then resamples one slice per task from its row of
that table, so the slices run side by side.

Pairwise shifts are integrated into cumulative positions and centred on the
middle slice (<ref_file file="/Users/frans/code/linumpy/linumpy/stack_alignment/io.py" />):

$$
C_k = \sum_{i\le k} s_i\;[\text{mm}],\qquad
P_k = C_k / r\;[\text{px}],\qquad
P'_k = P_k - P_{k_\text{mid}}.
$$

Excluded-slice shifts are replaced by `local_median` of neighbours (default).
When `common_space_refine_unreliable=true`, transitions flagged `reliable=0`
are re-estimated by 2-D phase cross-correlation on the central-20% Z
max-projection, gated by `refine_min_correlation` and
`refine_max_discrepancy_px`. Each slice is resampled onto the common canvas via
a SimpleITK `TranslationTransform` with linear interpolation
(<ref_file file="/Users/frans/code/linumpy/linumpy/imaging/transform.py" />).

### Stage 5 — Missing-slice interpolation (optional, `interpolate_missing_slices`)

**zmorph** (default): the boundary planes of the two neighbouring slices are
registered with a 2-D affine $T = (M, \mathbf t)$. For each output plane at
fractional depth $\alpha \in [0,1]$
(<ref_file file="/Users/frans/code/linumpy/linumpy/mosaic/interpolation.py" />):

$$
P_\alpha(\mathbf x) = (1-\alpha)\,B_\text{before}(T^{\alpha}\mathbf x) + \alpha\,B_\text{after}(T^{\alpha-1}\mathbf x),
$$

where the fractional affine $T^\alpha$ uses the matrix fractional power
$M^\alpha$ (Schur decomposition) and translation
$\mathbf t_\alpha = (I - M^\alpha)(I - M)^{-1}\mathbf t$ (Log-Euclidean
framework; Arsigny et al. 2006). Blending is Gaussian-feathered via distance
transforms. Quality gates hard-skip (no volume) when
$\mathrm{NCC} < $ `min_overlap_correlation` or no foreground planes exist.
A rejected warp morphs with identity ($T=I$) from the two cut-adjacent
planes rather than blending interiors.

### Stage 6 — Pairwise registration — `register_pairwise`

For each consecutive pair (fixed $F$, moving $M$):

1. **Z-plane matching.** The best-matching fixed Z-plane is found by NCC on a
   centre-cropped 25% margin-free ROI over a search range around the expected
   overlap (<ref_snippet file="/Users/frans/code/linumpy/linumpy/registration/refinement.py" lines="40-66" />):
   $$z^\star = \arg\max_z \mathrm{NCC}\bigl(F[z,\,\text{crop}],\; M[0,\,\text{crop}]\bigr).$$

2. **Intensity refinement** (SimpleITK, <ref_snippet file="/Users/frans/code/linumpy/linumpy/registration/refinement.py" lines="122-142" />):
   $$\hat T = \arg\min_{T\in\mathcal E} -\mathrm{NCC}(F_{z^\star},\; M_0\circ T),$$
   with $\mathcal E$ = Euler2D (rotation + translation, default) or
   Translation2D, optimised by regular-step gradient descent (learning rate
   1.0, 200 iterations, 3 pyramid levels with shrink factors $[4,2,1]$ and
   smoothing sigmas $[2,1,0]$). Optional initial alignment via Sobel gradient
   magnitude phase correlation and/or centre-of-mass offset. Parameters are
   clamped to `registration_max_translation` (200 px) and
   `registration_max_rotation` (5°); a fallback identity transform is written
   on bound-hit or metric failure.

The 2-D transform is embedded in a 3-D Euler transform (rotation about Z,
in-plane translation) and saved as `.tfm`; the Z-match index is stored
separately in `offsets.txt`.

### Stage 6.5 — Manual alignment refinement (optional)

`refine_manual_transforms` re-runs pairwise registration initialised from a
manual transform, searching a tight residual (default 10 px, 2°)
(<ref_file file="/Users/frans/code/linumpy/scripts/stitching/linum_refine_manual_transforms.py" />).

The images it compares are mean projections of `refine_overlap_px` planes. By
default these are the last planes of the fixed slab and the first planes of the
moving slab, as in the manual-align tool. When the stack takes Z from the cut
thickness (`use_expected_z_overlap = true`, `use_manual_z_overlap = false`) the
workflow passes `--slicing_interval_mm`, and the fixed projection starts one cut
thickness below the fixed surface instead. That is the tissue the top of the
moving slab is joined to. For a slab deeper than the cut thickness plus
`refine_overlap_px`, the last planes lie deeper than that tissue and the two
projections do not show the same structures.

In that mode a slab that follows a missing slice is refined too. It has no
automated transform, so its manual transform stands in for one, and the fixed
projection starts one cut thickness per missing slice further down. Without
this the stack applies that manual transform unchanged.

`refine_coarse_max_translation_px > 0` adds a coarse search before the residual:
phase correlation on the tissue outline and on band-passed texture proposes a
translation, and it is kept only when tissue NCC rises by at least 0.05. Use it
when manual transforms no longer fit because the slab placement under them
changed.

`refine_similarity` chooses the score behind both decisions. With `'intensity'`
it is the NCC of the two projections inside the tissue. That score also
correlates the broad brightness pattern, which is not the same on both sides
of a joint: one projection is the deep end of a slab, the other the top of the
next, and brightness falls with depth at a rate that varies across the section.
Without agarose signal around the tissue to anchor it, the score can sit near
zero at the correct alignment and rise for a shift of a hundred pixels that
overlays the bright halves. With `'structure'` each projection is first divided
by its own smooth trend (Gaussian, 20 px, inside the common tissue mask), so
only finer structure is compared.

`refine_coarse_min_ncc > 0` also asks for that score at the new position. The
gain test alone accepts a move from -0.04 to 0.03, two positions at which the
projections do not match.

### Stage 6.75 — Auto-exclude clusters (optional, `auto_exclude_enabled`)

Consecutive pairs with $z_\text{correlation} < $ `auto_exclude_z_corr` (0.6)
are accumulated; runs of length $\ge$ `auto_exclude_consecutive` (3) are
stamped `auto_excluded` in `slice_config.csv`
(<ref_snippet file="/Users/frans/code/linumpy/scripts/analysis/linum_auto_exclude_slices.py" lines="97-116" />).
Excluded slices fall back to motor-only positioning during stacking.

### Stage 7 — Volume stacking — `stack`

#### 7a. XY placement

Cumulative motor shifts are computed (as in §4b), converted to pixels, centred
on the middle slice, and the output canvas is sized to bound all slice extents
(<ref_file file="/Users/frans/code/linumpy/linumpy/stack_alignment/motor_stack.py" />).

#### 7b. Z-overlap matching

Three modes (<ref_file file="/Users/frans/code/linumpy/scripts/stacking/linum_stack_slices_motor.py" />):

- **Expected overlap** (default, `use_expected_z_overlap`):
  $o = N_z - \text{moving\_z} - \lfloor\text{slicing\_interval}/\Delta\rfloor$,
  optionally refined by searching $\pm$`blend_z_refine_vox` voxels for the
  best-NCC tissue boundary.
- **Registration-derived**: $o = N_z - \text{fixed\_z}$ from the pairwise
  transform.
- **Correlation-based** (`find_z_overlap`): NCC sweep over
  $[o_\text{exp} - \Delta_\text{search},\; o_\text{exp} + \Delta_\text{search}]$
  on a centre ROI (<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/stacking.py" lines="98-175" />).

With the correlation search, outlier overlaps are corrected by local median
interpolation. With the expected overlap they are not: the overlap is the
depth of the slab above minus the step, the slabs differ in depth by up to
twenty planes, and an overlap far from the median says nothing about the step.

With `stack_z_step_from_structure` the expected overlap is replaced, joint by
joint, by a measured one. The top of a slab is not always one slicing interval
below the top of the slab above: the surface found by the interface crop moves
by several planes from slab to slab, a cut can be thicker or thinner, tissue
can stand above the block face, and after the sample is re-levelled one slab
is a wedge. Plain intensity cannot find the depth, because the top planes of
every slab are the least attenuated and look alike (Lefebvre et al. 2017, who
correlate the image gradient for this reason). Each plane is divided by its
own smooth trend, which leaves the outlines of structures, and planes 1 to 10
of the moving slab are each matched against the fixed slab within
$\pm$`stack_z_step_search_vox` planes of the interval. Before the planes are matched, a
shift between the two slabs is estimated by phase correlation of the structure
of a few planes averaged; it is used only when the slabs match at least as well
with it as they do as placed, since on slabs with little tissue the phase
correlation can be tens of pixels off. The best matches lie on
a line, moving plane $p$ against fixed plane $s + m\,p$. The slope $m$ is not
always one (0.8 in sub-19, 1.1 in sub-21): the same tissue does not span the
same number of planes near the top of a slab and deep in the slab above. The
step is therefore read at $p = 0$, the cut face of the moving slab, where the
stack hands over from one slab to the next; read at a deeper plane it is off
by up to two planes. The line is the median of the pairwise slopes, limited to
0.7 to 1.3, with the median intercept. The measurement is used when at least
five planes are placed, their median distance from the line is at most one
plane, the median correlation is at least 0.08 and exceeds the correlation
five or more planes away by 0.03, and no best match sits at the edge of the
search. Otherwise the interval is kept. A slab that starts above the interval
gives its planes from the interval on, so the hand-over stays at the interval
of the slab above: what lies above it is either above the real cut face or is
covered by the slab above.

With `stack_joint_level_planes` the two slabs at a joint are brought to a
common brightness before they are blended. In the overlap both slabs show the
same tissue at the same depth, the slab above deep below its cut face and the
incoming slab just under its own, so what differs between them there is not
anatomy: it is what the depth corrections left, the falloff with depth and
the shadows under bright structures. The log ratio of the two slabs is
averaged over the voxels that are tissue in both, in the planes of the
cross-fade without the first two, in XY cells of 4 pixels smoothed over one
cell. Each slab takes half of it: the gain is full at the joint and falls
linearly to one over `stack_joint_level_planes` planes into each slab, so the
middle of a slab keeps its level and nothing is carried from one joint to the
next. The fine cells need the two slabs to be aligned: they are used at joints
whose depth was measured and whose match found the slabs within 3 pixels of
each other. At the other joints the ratio is taken in cells of 8 pixels
smoothed over 4 cells, since a fine field on misaligned slabs would copy the
structure of one slab into the other. The ratio is measured in the first ten
planes of the overlap, which are the planes of the hand-over, on the voxels of
the incoming slab that lie below its own surface: an A-line counts from the
first plane on which it reaches 0.7 of its own mean over planes 6 to 13.
Deeper in the overlap the slab above has run out of signal in white matter
(at the background level 280 um below its cut face in the cerebellum), and a
ratio measured there says little about the planes that are handed over.

With `stack_surface_handover_planes` an A-line is handed over where the
incoming slab comes out of its own surface. A slab is cropped at one depth,
but the cut face is not flat: near free edges and over soft tissue it lies a
few planes lower. There the first planes of the slab are empty and the next
ones ramp up from a few percent of the tissue level. That ramp is above the
background threshold, so it counts as tissue, and blended into the stack it
draws a thin dark line over the slab above, which shows the same place at full
brightness. After the two slabs are levelled, both are smoothed over 2 pixels
in XY and compared plane by plane from the top of the incoming slab. On each
A-line the incoming slab gets weight zero while it is below 0.5 of the slab
above, weight one from the first plane where it reaches 0.8, and it keeps
that weight on every plane below, so a dark structure further down is not
taken for the surface. The weight multiplies the cross-fade. Where only the
slab above has tissue it is written unchanged.

A slab can lose its signal below its first planes: in sub-18 z21, z23 and z25
the middle of the tissue is bright for seven planes and black below. Such a
slab is trusted from its surface down and pastes a black band over the slab
above, which still shows that tissue. For the slices flagged `signal_lost` in
`slice_config.csv` the slab above is kept wherever the flagged slab lies
below half of it, except on the last two planes of the slab above. The flag is set by
hand and per slab: applied to every joint the
rule keeps the slab above where the two slabs merely disagree, most at the
edge of the tissue.

`stack_mask_above_surface_planes` handles a cut face that is tilted or uneven.
A slab is cropped at one depth, the average surface, so on part of it the first
planes are water. Those voxels are dim but above the background threshold, and
pasted into the stack they would replace the tissue of the slab above. A voxel
within the first N planes is zeroed when it, and every voxel above it on the
same A-line, is below half of that A-line's brightest smoothed value in the top
of the slab; the stack then keeps the slab above there. This is the per-A-line
water/tissue mask of Lefebvre et al. 2017.

`stack_fill_joint_gap_planes` closes what is then left at a joint. Near the
tissue outline the cut face of the incoming slab lies a few planes lower than
the crop, and the deep end of the slab above is too dim to have survived as
tissue, so neither slab has a value there. Along each A-line a run of
background that spans the joint, is at most that many planes long and has
tissue directly above and below is filled by linear interpolation between the
two. Longer runs and runs open on one side are left empty.

`stack_local_depth_gain` removes the depth trend that is left inside a slab.
After the beam-profile and attenuation corrections the signal still changes
with depth below the cut face, and by a different amount in each tissue: white
matter keeps a stronger trend than grey matter. In the stack that is one band
per slab whose strength follows the anatomy, so a correction per plane or per
slab cannot remove it. The stacked volume is reduced to the mean log intensity
of the tissue in cells of 8 x 8 pixels. In each cell the depth profile of a
slab is its log level minus its own mean, and the profile to remove is the
median of that over the slab and `stack_local_depth_gain_slabs` (3) slabs on
each side. Anatomy differs from slab to slab and drops out of the median; the
trend of the system is the same in all of them and stays. A cell needs tissue
through the whole slab in at least 4 slabs of the window; elsewhere the profile
comes from the cells around it (Gaussian, one cell). The profile is zero-mean
over the slab, brought to the pixel grid by bilinear interpolation and removed
as a gain, so the level of a slab does not change, the image inside a plane
keeps its detail, and nothing is filtered along the slicing axis.

`stack_slab_depth_trend` (off by default) measures the same trend on the slabs
before they are joined, and replaces `stack_local_depth_gain` when it is on.
On the stacked volume a joint is not a plane: every A-line is handed over where
the incoming slab comes out of its surface, so around a joint a cell holds
voxels of two slabs at two depths, and where the signal of a slab runs out
before the next cut face, which is where the band is darkest, a cell is not
full of tissue and gets no correction. On a slab every voxel has one depth
below the surface of its A-line. Each slab is read once more and reduced to the
mean intensity of 8 x 8 pixel cells against that depth, empty voxels included.
In each cell the profile of a slab is its log level minus its level over the
reference planes (plane 4 to half the slicing interval plus 2, the shallow
planes below the dim first ones), and the trend is the median of that over the
slab and `stack_local_depth_gain_slabs` slabs on each side. It is removed as a
gain per voxel, so every depth of a slab is brought to its level in the
reference planes. A few slabs do not follow their neighbours: their signal
falls off faster below the surface in all of their tissue, and they stay a
darker slab (sub-18 z11, z21, z23). The own curve of a slab is the median over
its cells of its profile minus the trend, per plane; a slab whose own curve
departs from the trend by more than 8 % is brought to its own curve as well.
Three things follow from the same measurement:

- **Lost end of a slab.** A trend is removed up to a gain of
  `stack_slab_depth_trend_max_gain` (4). Below the depth at which more would be
  needed the signal of the slab counts as lost. At a joint those voxels are
  dropped where the incoming slab has tissue, at most
  `stack_fill_joint_gap_planes` above its surface, and the run that opens is
  closed like any other joint gap. A dropped voxel that nothing replaces gets
  its value back.
- **Slab gains.** Two neighbouring slabs show almost the same anatomy in their
  reference planes, one slice apart. The difference of their levels on most of
  the cells they share (the median around the densest half of the differences:
  where a brain ends the tissue of one slab stops under part of those cells) is
  the step of their gains. The steps are chained into one gain per slab, with
  the level of each slab as an anchor (0.2 in log units), and removed with the
  trend. The steps decide from one slab to the next; over more than about
  seven slabs their errors add up and the levels decide. The level of a slab
  is taken on a rim inside its tissue outline, 2 to 7 cells (160 to 560 µm)
  from it, which over most of a brain is cortex. The median of all cells is
  not used: it moves with the share of white matter in the slab and with the
  embedding medium that passes the tissue threshold (6 to 15 % of the cells,
  a factor 10 to 20 darker, and most of the cells in the slabs at the ends of
  a brain). Those cells are left out where the levels of a slab fall into two
  groups a factor 4 or more apart. A slab with fewer than 300 rim cells, or
  whose tissue is not one group, has no level and follows its steps. In slabs
  where the rim is not cortex (cerebellum, brainstem) the level pulls that
  tissue towards the cortex level by a few percent. No step is measured
  across a missing slice. Removed before the
  joint, a slab that is brighter as a whole no longer enters the joint as a
  local difference. `bias_slab_gain` measures slab gains again on the stacked
  volume; with this option on it has nothing left to remove and adds steps of
  its own at joints that were level, so set `bias_slab_gain=false`.
- **Joint levelling.** With the slabs flattened and on one scale, what
  `stack_joint_level_planes` measures in the overlap is the error of the deep
  end of the slab above. That slab takes the whole difference, ramped in from
  its reference planes to the joint; the incoming slab is left as it is.
- **Lift along the profile of the slab.** The fade of a slab changes from slab
  to slab and from place to place: in a white matter bundle one slab keeps 0.9
  of its level to its last plane and its neighbour 0.02. The trend is a median
  over neighbours and does not follow that, and a ramp from the reference
  planes leaves a slab that fades from its first plane dark above the joint.
  With `stack_joint_profile_lift` the difference at the joint is spread over
  the whole slab above along the profile of that slab itself: on each plane the
  share of the difference by which the profile has left the straight line from
  its level in planes 2 to 4 to the level of the incoming slab, growing in one
  direction and never above the difference at the joint. The difference is
  measured on the first three planes of the overlap in 4-pixel cells at every
  joint, with the lost end of the slab above still in place: once that end is
  set to zero the overlap has nothing to measure, and the end that fades most
  would get no lift. A lift and a pull-down are held by different evidence. A
  lift repairs a fade, and a slab that fades was brighter at its own top: no
  plane is lifted more than 1.5 times above the top level of its own slab, up
  to `stack_joint_profile_max_lift` (16). That holds on the level each plane
  has itself: where the surface of the incoming slab dips, the planes of the
  overlap above the dip take the gain of a plane further down, and the fade
  down there is no reason to lift them. The first planes of the incoming
  slab alone are no reason to lift. In places they are several times brighter
  than the tissue below them, and a slab above that holds its level there
  would be raised to a level no tissue has, a bright sheet on the joint plane.
  Under the middle of every tile they carry a bright spot, which a lift copies
  onto the slab above as a lattice of dots. A lift on the first three planes
  of the overlap is therefore never larger than the planes below them lead to,
  the difference of planes 4 to 6 carried on along its trend from planes 7 to
  9: a spot is back to its level two planes down, a bundle that fades fast in
  the incoming slab keeps falling and keeps its lift. A voxel lifted by more
  than `stack_joint_profile_drop_lift` (2) within `stack_fill_joint_gap_planes`
  above the surface of the incoming slab holds little more than noise and is
  dropped and closed like a lost end; where nothing replaces it, it keeps a
  lift of at most that. A pull-down darkens signal on the word
  of the incoming slab: it never exceeds the difference over the whole overlap
  (nothing where the two slabs do not share tissue on 30 % of it, as at a
  brain edge), it is taken down by the rise of the incoming slab under its own
  first planes, which are dim at some joints, and it reaches its full size on
  the last plane of the slab above. Measured after the bias field step as the
  share of 8-pixel cells whose level steps by more than 20 % across a joint:
  12.4 % to 8.3 % in sub-21, 9.6 % to 6.7 % in sub-18, 8.5 % to 6.6 % in
  sub-19 and 14.8 % to 10.6 % in sub-22, against 6.0 %, 6.0 %, 8.5 % and 8.9 %
  for the same measure in the middle of the slabs. A step across the joint
  does not see a sheet that lies on both sides of it, so the joint planes are
  measured too: the share of the voxels in the seven planes around a joint
  that are above 1.5 times the tissue 6 to 8 planes above and below them went
  from 0.51 % to 0.30 % in sub-21, 0.26 % to 0.22 % in sub-18, 0.19 % to
  0.16 % in sub-19 and 0.65 % to 0.36 % in sub-22. A structure that
  brightens inside a slab is part of the profile of that slab, so a pull-down
  dims it over a few planes more than the ramp did.

The first slab is water-masked like the others when the option is on. Two
side effects: tissue that attenuates fast takes the level of its shallow
planes at every depth, so dense tissue comes out brighter than with the
after-stack correction, and the closed runs are interpolated, not measured.
Where a cut was thicker than the slab has signal (a joint of 25 planes or more
in dense tissue) there is no data to close the band with, and it stays.

`stack_notch_seams` is the earlier correction for the same band: a Fourier
notch at the slab period and its harmonics in every voxel column. It removes
the mean band of a column, and with it the anatomy at that period, which
softens thin structures that cross the slabs. It is off by default.

#### 7c. Pairwise transform application

Each slice's 2-D Euler transform is applied per Z-plane via SimpleITK
(<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/stacking.py" lines="178-258" />).
Rotation is clamped to `max_rotation_deg` (5°). A confidence score gates
degradation (<ref_snippet file="/Users/frans/code/linumpy/linumpy/metrics/collectors.py" lines="281-290" />):

$$
c = 0.5\,\max(0, z_\text{corr}) + 0.3\,(1 - \|\tau\|/\tau_\text{max}) + 0.2\,(1 - |\theta|/\theta_\text{max}).
$$

Slices with $c \ge$ `transform_confidence_high` (0.6) get the full transform;
$c \in$ [`transform_confidence_low`, `high`] get rotation-only; $c <$ `low`
(0.3) get identity.

#### 7d. Cumulative translation accumulation

When `stack_accumulate_translations=true`, pairwise translations are
accumulated as canvas offsets (with optional confidence weighting), smoothed by
a 1-D Gaussian ($\sigma =$ `stack_translation_smooth_sigma`, 3.0 slices), and
clamped to `stack_max_cumulative_drift_px` (50 px) from the motor baseline
(<ref_file file="/Users/frans/code/linumpy/linumpy/stack_alignment/motor_stack.py" />):

$$
u_k = \mathrm{smooth}_\sigma\!\Bigl(\sum_{i\le k} c_i\,\tau_i\Bigr),\qquad
\|u_k\| \le \text{drift\_max}.
$$

Per-slice rotations are moving-average-smoothed
(`stack_smooth_window`, 5 slices).

#### 7e. Z-blending

In the overlap region a Hann (cosine) ramp cross-fades the fixed and moving
volumes (<ref_snippet file="/Users/frans/code/linumpy/linumpy/mosaic/stacking.py" lines="340-384" />):

$$
w(z) = \tfrac12\bigl(1 - \cos\tfrac{\pi z}{n_z-1}\bigr),\qquad
B = (1-w)\,F + w\,M.
$$

Intensity matching: by default a scalar median scale (clamped to $[0.5, 2]$)
is applied to the incoming slice. When `stack_overlap_z_gain` is enabled, that
scale is skipped. Instead a 1-D gain is fitted on the **Z-end overlap only**
(previous bottom vs next top after `moving_z_start`, both-tissue voxels) as
$\log(I_\text{next}/I_\text{prev}) = a + b i$, then applied to the previous slab
(ramp from 1 at the surface to $e^{a+bi}$ in the overlap). Optional XY
phase-correlation refinement ($\le$ `blend_refinement_px`) is applied before
blending.

#### 7f. Pyramid construction

The output OME-Zarr is finalised with multi-resolution levels at
`pyramid_resolutions` (default $[10, 25, 50, 100]$ µm). Isotropic resampling
scales each axis independently to the target spacing
(<ref_file file="/Users/frans/code/linumpy/linumpy/io/zarr.py" />).

Each lower level is the full-resolution volume resized with a Gaussian
against aliasing ($\sigma = (f - 1)/2$ for a factor $f$) and linear
interpolation, at exactly the ratio of the voxel sizes. All levels are made
in one pass over level 0, as matrix products on the GPU or in NumPy
(`linumpy/io/pyramid.py`). The chunk-wise resize used before rounded the
scale to the chunk size: with 128-voxel chunks the 25 µm level came out
0.4 % too large.

### Stage 8 — Bias-field correction (optional, `correct_bias_field`)

N4 bias correction assumes a multiplicative bias $s(x) = u(x)\,b(x)$; in log
space, $\log s = \log u + \log b + n$. The N4 algorithm alternates histogram
sharpening (Wiener deconvolution of the log-histogram) and cubic B-spline
fitting of $\log b$ across a multi-resolution pyramid
(<ref_file file="/Users/frans/code/linumpy/scripts/illumination/linum_correct_bias_field.py" />).

Pre-passes: per-Z-plane histogram matching to a global reference CDF, and
Gaussian-smoothed Z-profile gain correction. Modes: `per_section`,
`global`, or `two_pass` (default). Strength blend:
$I_\text{out} = s\cdot I_\text{corr} + (1-s)\,I_\text{in}$.

CPU backend: SimpleITK `N4BiasFieldCorrectionImageFilter`. GPU backend: CuPy
port with separable B-spline fitting and FFT Wiener sharpening.

### Stage 9 — Report generation (optional, `generate_report`)

Aggregates per-step metrics (`*_metrics.json`) into an HTML/zip report with
OK/warning/error status flags.

### Stage 10 — Atlas registration (optional, `align_to_ras_enabled`)

Rigid registration of the stacked volume to the Allen Mouse Brain Atlas (CCF)
in RAS orientation (<ref_file file="/Users/frans/code/linumpy/linumpy/reference/allen.py" />):

$$
\hat T = \arg\min_{T\in\mathrm{SE}(3)} -\mathrm{MI}(A,\; V\circ T),
$$

with Mattes mutual information (50 histogram bins), regular-step gradient
descent (learning rate 0.5, 1000 iterations), 4-level pyramid
(shrink $[8,4,2,1]$, physical sigmas $[4,2,1,0]$). Initial alignment by
centre-translation and optional MOMENTS initializer. The atlas is reoriented
from PIR to RAS+ (PermuteAxes + Flip). The output is resampled into the atlas
grid at all pyramid levels, and the 4×4 affine is stored in OME-Zarr
`.zattrs`.

---

## 3. Key references

| Method | Reference |
|--------|-----------|
| BaSiC illumination correction | Peng et al., *Nat. Commun.* 8, 14836 (2017) |
| Phase-correlation stitching | Preibisch et al., *BMC Bioinformatics* 10, 411 (2009) |
| Motor displacement model | Lefebvre et al. (2017) |
| Log-Euclidean fractional affine | Arsigny et al., *MICCAI* 2006 |
| OCT attenuation (Vermeer) | Vermeer et al., *Biomed. Opt. Express* 5, 322 (2014) |
| OCT attenuation (Smith) | Smith et al., *IEEE TMI* 34, 2592 (2015) |
| OCT attenuation (Liu) | Liu et al., *J. Biomed. Opt.* 24, 035002 (2019) |
| OCT attenuation (Li) | Li et al., *Biomed. Opt. Express* 11, 672 (2020) |
| Attenuation accuracy review | Neubrand et al., *J. Biomed. Opt.* 28, 066001 (2023) |
| Confocal PSF model | Faber et al., *Opt. Express* 12, 4353 (2004) |
| N4 bias correction | Tustison et al., *IEEE TMI* 29, 1310 (2010) |
| N3 bias correction | Sled et al., *IEEE TMI* 17, 87 (1998) |
| Allen CCF atlas | Allen Institute for Brain Science, CCF v3 |

---

## 4. Default parameter summary

Key defaults from `workflows/reconst_3d/nextflow.config`:

| Parameter | Default | Stage |
|-----------|---------|-------|
| `resolution` | 10 µm | 1a |
| `fix_illum_enabled` | true | 1c |
| `stitch_overlap_fraction` | 0.2 | 2 |
| `stitch_blending_method` | diffusion | 2b |
| `max_blend_refinement_px` | 10 | 2b |
| `compensate_psf_method` | model_free | 3a |
| `crop_interface_out_depth` | 600 µm | 3b |
| `crop_interface_flatten_tilt` | false | 3b |
| `compensate_attenuation_method` | li | 3c |
| `compensate_attenuation_strength` | 0.3 | 3c |
| `compensate_attenuation_calibrate_strength` | false | 3c |
| `compensate_attenuation_tissue_mask` | voxel | 3c |
| `clip_percentile_upper` | 99.9 | 3d |
| `normalize_outline_margin` | 1.2 | 3d |
| `detect_rehoming` | true | 4a |
| `rehoming_return_fraction` | 0.4 | 4a |
| `interpolate_missing_slices` | true | 5 |
| `interpolation_method` | zmorph | 5 |
| `registration_transform` | euler | 6 |
| `registration_max_rotation` | 5.0° | 6 |
| `registration_slicing_interval_mm` | 0.200 | 6/7 |
| `registration_allowed_drifting_mm` | 0.100 | 6/7 |
| `auto_exclude_enabled` | true | 6.75 |
| `stack_blend_enabled` | true | 7e |
| `stack_overlap_z_gain` | false | 7e |
| `stack_accumulate_translations` | true | 7d |
| `stack_max_cumulative_drift_px` | 50 | 7d |
| `stack_translation_smooth_sigma` | 3.0 | 7d |
| `transform_confidence_high/low` | 0.6 / 0.3 | 7c |
| `pyramid_resolutions` | [10, 25, 50, 100] µm | 7f |
| `pyramid_make_isotropic` | true | 7f |
| `correct_bias_field` | false | 8 |
| `bias_mode` | two_pass | 8 |
| `align_to_ras_enabled` | false | 10 |
| `allen_metric` | MI | 10 |

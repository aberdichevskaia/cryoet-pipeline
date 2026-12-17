# IsoNet2 restoration

IsoNet2 (Liu et al. 2025, bioRxiv 10.64898/2025.12.09.693325;
github.com/IsoNet-cryoET/IsoNet2) trains one network per dataset. The network
fills the missing wedge, denoises and corrects the CTF amplitude. The pipeline
runs it in two steps:

- `train-restoration` trains on the tomograms of several series. It registers
  a `restoration_model` artifact scoped to every series it saw.
- `restore-tomogram` applies that model to one series. It registers a
  `denoised_tomogram` beside the tomogram. Later steps keep taking the
  tomogram unless they are told otherwise.

Two IsoNet2 methods are wired:

- `isonet2` trains and predicts on the full tomograms. It is the path for data
  without halves.
- `isonet2-n2n` (Noise2Noise) trains on the even and odd half tomograms of each
  series, made by `reconstruct-halves` (below). Prediction gives IsoNet2 both
  halves; IsoNet2 predicts each and averages them. The result is registered as
  the restored version of the full tomogram. This is the method of the paper's
  recipe.

## What IsoNet2 is given

**Orientation.** IsoNet2 builds its missing wedge in the (kz, kx) plane of the
volume as mrcfile reads it. A tilt θ in [tilt_min, tilt_max] samples the line
kz = tan θ · kx. The pipeline's canonical volume is IMOD's standard orientation
reversed in z, and that reversal turns the wedge over. So IsoNet2 is given the
canonical volume reversed in z, with the tilt range as reconstruction used it,
and its output is reversed back.

This was measured on 2026-12-15. Random tilt images over −60..+20 were
reconstructed with IMOD `tilt -PERPENDICULAR` and made canonical by
reconstruction's own writer. The canonical volume's sampled region is
[−20, +60] in IsoNet2's terms; the reversed volume's is [−60, +20].
`tests/test_isonet2.py::test_isonet2_wedge_matches_imod_reconstruction` repeats
this whenever IMOD is installed. It checks both lopsided ranges and both
orientations against IsoNet2's own mask code (mw2D, identical in 2.0.0-beta and
2.1.0).

**Tilt range.** This is the lowest and highest angle in the `.tlt` the
tomogram was reconstructed from. Each series has its own range: alignment and
correct-ctf leave out views. The pipeline writes IsoNet2's `tomograms.star`
itself, because IsoNet2's `prepare_star` takes one range for every tomogram.

**CTF.** By default the input is our CTF-corrected (phase-flipped) tomogram,
with `--CTF_mode network --isCTFflipped True`. This needs no second
reconstruction, and IsoNet2 sees the same tomogram that picking sees.

- Whether a tomogram was flipped is what reconstruction recorded on it
  (`ctf_corrected`). It is not an option.
- Training refuses a mix of flipped and unflipped tomograms, and prediction
  refuses a model trained the other way.
- The defocus (`rlnDefocus`) is the mean defocus of the view nearest 0° among
  the views the tomogram kept. It comes from the CTF model that corrected the
  tomogram.
- `CTF_mode` is always passed. The installed 2.0.0-beta defaults it to `None`,
  while 2.1.0 defaults it to `network`.

An unflipped tomogram also works (`isCTFflipped False`, with the series' CTF
model): that is the paper's route. Comparing the two routes is worth running
only if the default result looks clearly worse than the paper's figures. No
automatic metric exists, so the comparison is by eye, plus ResMap as in the
paper.

**Pixel size.** One network is trained at one pixel size, and prediction
refuses a tomogram at another.

## Half tomograms (`reconstruct-halves`)

`reconstruct-halves` splits the views of a series' full tomogram in two and
reconstructs each half. The split is by tilt: the views are ranked by angle
and taken alternately, so each half spans the whole range with twice the step.
This is the paper's "interleaved subsets"; the paper also recommends a split by
frames where the frames allow it, which the pipeline does not make.

- **Same geometry as the full tomogram.** Each half is IMOD `tilt` on the same
  aligned stack, with the full `.tlt` and `-INCLUDE` for its views, and the
  thickness, x-axis tilt, z shift and radial filter recorded on the full
  tomogram. The halves can be made after the full tomogram, without
  reconstructing it again. They are refused if the stack no longer holds the
  views the tomogram was made from.
- **Same scale.** IMOD weights by the number of views, so even + odd ≈ 2 ×
  full (measured: correlation 0.9997). Each half is √2 noisier.
- **Measured against a sub-stack.** A half equals `tilt` on a stack holding
  only its views, to 1e-4 of the standard deviation, once the images are
  zero-mean. With nonzero means, `tilt` fills rays that leave the images with
  the stack's mean, which differs between the stack and the sub-stack.
  `tests/test_reconstruction_halves.py` repeats this when IMOD is installed.
- **Where they go.** Beside the full tomogram, as `<stem>_even.zarr` and
  `<stem>_odd.zarr` with each half's own `.tlt` and `tilt` log. They are
  registered as tomograms with branch `even` and `odd`, which every step that
  takes a tomogram passes over: they are only read by name.
- **Stale halves.** Training and prediction refuse halves older than their full
  tomogram (it was reconstructed again after them); `reconstruct-halves
  --overwrite` makes them again.

## Commands

```bash
tomobear train-restoration \
  --manifest outputs/chlamy/manifests/A.json --manifest outputs/chlamy/manifests/B.json \
  --registry outputs/chlamy/artifacts.json --out outputs/chlamy \
  --name trial --variant bin4 --epochs 10 --save-interval 10 --isonet2-gpu-id 0

# Noise2Noise on the halves: make them for each series, then train with the method.
tomobear reconstruct-halves \
  --manifest outputs/chlamy/manifests/A.json --registry outputs/chlamy/artifacts.json \
  --variant bin4
tomobear train-restoration ... --method isonet2-n2n --mw-weight 20

tomobear restore-tomogram \
  --manifest outputs/chlamy/manifests/A.json \
  --registry outputs/chlamy/artifacts.json --out outputs/chlamy \
  --variant bin4 --isonet2-gpu-id 0
```

- **Training rounds.** IsoNet2 trains in rounds of `--save-interval` epochs,
  so `--epochs` must be a multiple of it. With fewer epochs than one round,
  refine trains nothing.
- **Subtomograms.** `--subtomos-per-tomogram` defaults to 3000 over the number
  of tomograms, as `prepare_star` does.
- **Where the model goes.** The model and its record go to
  `<out>/restoration_models/<name>/`:
  - `tomograms.star`;
  - the reversed input volumes;
  - `refine/` with the networks;
  - `refine.log`;
  - `training.json`.

  A failed refine keeps its log in `<name>.failed/`.
- **Choosing the model.** `restore-tomogram` takes `--model` (an id such as
  `isonet2_model:trial`), or the one model that covers the series. An
  `isonet2-n2n` model is given the series' halves.
- **`--mw-weight`.** Passed to IsoNet2 as is. Above 0, the n2n loss weighs the
  missing-wedge part by it; 0 or below is IsoNet2's default plain loss.
- **Finding IsoNet2.** Both commands find `isonet.py` on PATH (on max:
  `module load envs/isonet/v2.0-cu12.1`, IsoNet2 2.0.0-beta) or take
  `--isonet2-executable`.

## Order of work (Anna, 2026-12-15)

1. **A short trial of the step itself, on full tomograms.** One or two
   tomograms and a few epochs. It checks the orientation on real data, the
   CTF settings and the registration. It is not a control against the paper.
2. **A tilt split in reconstruction.** Even and odd views give two half
   tomograms. Built: `reconstruct-halves`.
3. **The paper's recipe on EMPIAR-11830, in `isonet2-n2n` on the halves.** This
   is the control against the paper. The recipe is mw_weight 20, cube 96, 1500
   subtomograms, then a mask, then mw_weight 200, cube 128, 100 epochs. The
   paper names neither its 15 tomograms nor whether they were halves;
   mw_weight acts only in `isonet2-n2n`.

The full-tomogram mode stays as the permanent path for data without halves.

## Float16 training and the cube size

IsoNet2 trains in float16 by default (`--mixed_precision True`). In method
`isonet2` its refine applies the CTF filter (CTF_mode network or wiener) to
the network's float16 output before casting it to float32 (`models/train.py`,
2.0.0b and 2.1.0 alike). torch's cuFFT takes float16 only on edges that are
powers of two, so the default cube 96 crashed in the first epoch (max, job
4188267: "cuFFT only supports dimensions whose sizes are powers of two when
computing in half precision"). `isonet2-n2n` casts to float32 first and is not
affected. So refine is always given `--mixed_precision`, False only for method
`isonet2` with that CTF mode and a cube that is not a power of two, and the
model records the value. The float32 run's memory and time on an A40 have not
been measured; cube 64 or 128 keeps float16.

## Not done

- Extraction and averaging should refuse a `denoised_tomogram`, since a
  wedge-filled volume must not be wedge-compensated. They do not refuse it yet;
  today they take a denoised volume only when it is passed explicitly.
- Masks (`make_mask`) are not wired yet, so the paper's second refine (mask,
  mw_weight 200, cube 128) cannot be run as published.
- `isonet2-n2n` has not run on max yet.

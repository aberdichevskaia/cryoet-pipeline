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

Only full tomograms (IsoNet2's `isonet2` method) are wired so far. The paper's
recipe trains on half tomograms (`isonet2-n2n`), which needs a tilt split that
reconstruction does not make yet (see "Order of work").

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

## Commands

```bash
tomobear train-restoration \
  --manifest outputs/chlamy/manifests/A.json --manifest outputs/chlamy/manifests/B.json \
  --registry outputs/chlamy/artifacts.json --out outputs/chlamy \
  --name trial --variant bin4 --epochs 10 --save-interval 10 --isonet2-gpu-id 0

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
  `isonet2_model:trial`), or the one model that covers the series.
- **Finding IsoNet2.** Both commands find `isonet.py` on PATH (on max:
  `module load envs/isonet/v2.0-cu12.1`, IsoNet2 2.0.0-beta) or take
  `--isonet2-executable`.

## Order of work (Anna, 2026-12-15)

1. **A short trial of the step itself, on full tomograms.** One or two
   tomograms and a few epochs. It checks the orientation on real data, the
   CTF settings and the registration. It is not a control against the paper.
2. **A tilt split in reconstruction.** Even and odd views give two half
   tomograms.
3. **The paper's recipe on EMPIAR-11830, in `isonet2-n2n` on the halves.** This
   is the control against the paper. The recipe is mw_weight 20, cube 96, 1500
   subtomograms, then a mask, then mw_weight 200, cube 128, 100 epochs. The
   paper names neither its 15 tomograms nor whether they were halves;
   mw_weight acts only in `isonet2-n2n`.

The full-tomogram mode stays as the permanent path for data without halves.

## Not done

- Extraction and averaging should refuse a `denoised_tomogram`, since a
  wedge-filled volume must not be wedge-compensated. They do not refuse it yet;
  today they take a denoised volume only when it is passed explicitly.
- Masks (`make_mask`), half tomograms and `isonet2-n2n` are not wired yet.

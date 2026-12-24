# How the Crab Nebula scene was made

These scripts turned the measured gas positions and a Hubble photo into the files in [`docs/data/crab`](../docs/data/crab). They are shared under [GPL-3.0](LICENSE.txt), like the measurements they build on.

They were written for one-off runs, so expect to adjust paths. From this folder:

1. Clone https://github.com/thomasorb/m1_paper into `m1_paper/`.
2. Save the full-size [Hubble photo](https://science.nasa.gov/asset/hubble/crab-nebula-2024/) as `img/hst.jpg`, and the version with background stars as `img/hst_stars.jpg`.
3. Copy `photo-alignment.npy` to `w/M.npy`. It lines the measured points up with the photo; `reg1.py` and `reg5.py` are the scripts that found it.
4. Run `python build.py OUT`, then `python vol.py OUT`. This gives the untrained scene.
5. `splat_train.py` refines the side views on an NVIDIA GPU, and `pack.py` writes the result as `splats.png`. The published file is that image saved as lossless WebP.

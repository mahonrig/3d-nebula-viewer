# 3D nebula viewer

Orbit nebulae and the heart of the Milky Way in 3D, in your browser. The scenes are built from Roman, Hubble and Webb photos.

**[Open the viewer](https://mahonrig.github.io/3d-nebula-viewer/)**

![The Crab Nebula in the viewer](docs/preview.jpg)

| Scene | Link | Download |
|---|---|---|
| Orion Nebula | [open](https://mahonrig.github.io/3d-nebula-viewer/?scene=orion) | 50 MB |
| Carina Nebula | [open](https://mahonrig.github.io/3d-nebula-viewer/?scene=carina) | 61 MB |
| Crab Nebula | [open](https://mahonrig.github.io/3d-nebula-viewer/?scene=crab) | 13 MB |
| NGC 1514 (Crystal Ball) | [open](https://mahonrig.github.io/3d-nebula-viewer/?scene=ngc1514) | 23 MB |
| Milky Way: galactic centre | [open](https://mahonrig.github.io/3d-nebula-viewer/?scene=mw_core) | 33 MB |
| Milky Way: wide view | [open](https://mahonrig.github.io/3d-nebula-viewer/?scene=mw_wide) | 28 MB |
| Milky Way: branching dust clouds | [open](https://mahonrig.github.io/3d-nebula-viewer/?scene=mw_tree) | 28 MB |

These are simulations and reconstructions, not observations. Each scene's caption says what is measured and what is modelled.

## Render a video

**Render video** in the side panel makes an MP4 in your browser, in widescreen or portrait. Move the view, add keyframes, set the seconds between them, and the camera glides from one to the next. Rendering uses your own graphics card, and nothing is uploaded.

## Change the viewer

The code is in `viewer/`. The site that GitHub Pages serves is in `docs/`, including the scene data in `docs/data/`.

```sh
cd viewer
npm install
npm run dev      # try it locally
npm run build    # write the site to docs/
```

## Credits and licenses

Photos: NASA, ESA, CSA, STScI, Caltech/IPAC. The viewer code is MIT licensed, and the Crab scene data is GPL-3.0. See [CREDITS.md](CREDITS.md) for everyone's credits and the details.

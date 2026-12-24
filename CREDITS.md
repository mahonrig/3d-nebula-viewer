# Credits and licenses

The 3D scenes are interpretations made for this viewer, partly with AI tools. They are not NASA, ESA or STScI products, and none of the people or organizations below endorse them. Each scene's caption says which parts are measured and which are modelled.

## Photos

| Scene | Credit |
|---|---|
| [Orion Nebula](https://science.nasa.gov/asset/roman/orion-nebula/) (Roman) | NASA, STScI, Caltech/IPAC; image processing: Joseph DePasquale, Alyssa Pagan, Dario Fadda (STScI), Robert Hurt (Caltech/IPAC), Maxime Rizzo (NASA-GSFC) |
| [Carina Nebula](https://science.nasa.gov/asset/roman/carina-nebula-complex/) (Roman) | NASA, STScI, Caltech/IPAC; image processing: Joseph DePasquale, Alyssa Pagan, Dario Fadda (STScI), Robert Hurt (Caltech/IPAC), Maxime Rizzo (NASA-GSFC) |
| [Milky Way, three scenes](https://science.nasa.gov/asset/roman/galactic-center/) (Roman) | NASA, STScI, Caltech/IPAC; image processing: Alyssa Pagan, Joseph DePasquale, Dario Fadda (STScI), Robert Hurt (Caltech/IPAC), Maxime Rizzo (NASA-GSFC) |
| [Crab Nebula](https://science.nasa.gov/asset/hubble/crab-nebula-2024/) (Hubble) | NASA, ESA, STScI, William Blair (JHU); image processing: Joseph DePasquale (STScI) |
| [NGC 1514](https://science.nasa.gov/asset/webb/planetary-nebula-ngc-1514-miri-image/) (Webb) | NASA, ESA, CSA, STScI, Michael Ressler (NASA-JPL), David Jones (IAC); image processing: Alyssa Pagan (STScI) |
| [Background sky](https://svs.gsfc.nasa.gov/4851) (Deep Star Maps 2020) | NASA/Goddard Space Flight Center Scientific Visualization Studio; Gaia DR2: ESA/Gaia/DPAC |

See the [NASA](https://www.nasa.gov/nasa-brand-center/images-and-media/) and [STScI](https://www.stsci.edu/copyright) image use policies.

## Science behind the 3D shapes

- **Crab Nebula:** filament positions measured by T. Martin, D. Milisavljevic and L. Drissen (2021), [3D mapping of the Crab Nebula with SITELLE](https://arxiv.org/abs/2101.02709); data from [thomasorb/m1_paper](https://github.com/thomasorb/m1_paper).
- **NGC 1514:** rings after [M. Ressler et al. (2025)](https://arxiv.org/abs/2502.21281); inner shell and lobes after [A. Aller et al. (2021)](https://arxiv.org/abs/2105.01495).

## Licenses

| What | License |
|---|---|
| Viewer code (`viewer/`, and its build in `docs/`) | [MIT](LICENSE) |
| Crab scene data (`docs/data/crab/`) and the scripts that made it (`crab-source/`) | [GPL-3.0](docs/data/crab/LICENSE.txt), because the measurements they build on are GPL-3.0. See the [notice](docs/data/crab/NOTICE.txt) |
| Other scene data (`docs/data/`) | Made from the photos above. The MIT license doesn't cover the photos: follow the image use policies and keep the credits |
| [three.js](https://github.com/mrdoob/three.js) and [mp4-muxer](https://github.com/Vanilagy/mp4-muxer), bundled in the build | MIT, see [third-party licenses](docs/third-party-licenses.txt) |

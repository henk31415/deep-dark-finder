# Giant deep darks and cherry groves

Searches Minecraft seeds for giant connected biomes, on an NVIDIA graphics card. Most of the maths, code and testing was done by Claude, an AI made by Anthropic.

There are three searches, each with its own page, pictures and finds:

| Search | Biggest find so far | Seed |
|---|---:|---|
| **Deep dark, Large Biomes** (this page) | 1,566,993,200 blocks | `76471596834345` |
| **[Deep dark beyond the world border](beyond-border)**, Large Biomes | 1,658,012,176 blocks | `197937585203152` |
| **[Cherry groves](cherry-groves)**, Large Biomes | 9,317,808 blocks | `3141608412558749404` |
| **[Cherry groves](cherry-groves)**, normal worlds | 2,682,768 blocks | `3141597519492388481` |

They are separate programs, and each folder has its own `build.sh`. The rest of this page is about the first one.

# Deep dark finder for Large Biomes

Searches **Large Biomes** worlds for giant connected deep darks inside the world border.

## Biggest find inside the border

**1,566,993,200 blocks** of connected deep dark

- Seed: `76471596834345`
- World type: Large Biomes, Java 1.19 or later
- A spot inside it: x `-12415936`, y `-64`, z `-16155428`
- It spans 67,548 x 90,780 blocks
- Found on 24 December 2026 by Henk31415, counted with [MC-Measure](https://github.com/ImAchievers/MC-Measure)

![The connected deep dark, on black](images/76471596834345-shape.png)

[The same area with all biomes](images/76471596834345-map.jpg)

An earlier version of this program found it. This version finds it too, see the quick test below.

## Which cards work

The program needs an **NVIDIA** card. AMD and Intel cards don't work.

It is made for the RTX 30 series. For other cards, change one setting when you build:

- RTX 20 series: `ARCH=sm_75 ./build.sh`
- RTX 30 series: `./build.sh`
- RTX 40 series: `ARCH=sm_89 ./build.sh`
- RTX 50 series: `ARCH=sm_120 ./build.sh` (CUDA 12.8 or newer)

Tested on an RTX 3080. Other cards are untested.

It takes about 3.3 GB of card memory. `-workers 1` brings that down to about 1.4 GB.

## Build

You need Linux, or Windows with WSL 2, and:

- the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads)
- g++ and git (on Ubuntu: `sudo apt install g++ git`)

Download this page's code and run this in its folder:

```
./build.sh
```

If it says that nvcc is not found, tell it where nvcc is, usually here:

```
NVCC=/usr/local/cuda/bin/nvcc ./build.sh
```

The build also downloads [cubiomes](https://github.com/Cubitect/cubiomes), which the program needs.

## Quick test

First, check the seed filter on your card. It must say `0 differences`:

```
./deepdark -ftest -seeds 1e10
```

Then search the 10 million seeds around the find above:

```
./deepdark -start 76471590000000 -seeds 1e7 -out test.txt
cat test.txt
```

You should get one line, close to this one:

```
76471596834345 -12388726 -16155872 1655.51 fine 604.6 coarse 1763.0
```

That is the seed, x, z and the size in million blocks. The size is the card's estimate, the exact count is 1,566.99. The spot is a different one than above, but in the same deep dark.

## Search

```
./deepdark -start 123456789000000 -seeds 1e12
```

- Pick your own `-start`, so that people don't search the same seeds twice. Write it out in digits.
- Every 30 seconds it prints how far it is. Use the number after `next start` to go on later.
- An RTX 3080 checked 1.1 trillion seeds in 65 seconds. That gave 131 places that the card measured at 1.1 billion blocks or more. About two in three of those turn out smaller than 1.1 billion when counted.
- `./deepdark -help` lists all settings.
- Optional: `export OMP_WAIT_POLICY=passive` before you start saves some processor power. The 65 seconds were measured with it.

## Read the results

Finds are added to `found.txt`, one per line:

```
seed  x  z  size  fine ...  coarse ...
```

- **x and z** are a spot inside the deep dark, at y -64.
- **size** is in million blocks. It is an estimate and almost always too high, often by 5 to 50%, sometimes by more than double.
- **fine** and **coarse** are rougher estimates from earlier steps.

So always count a find exactly before you post it. Download [MC-Measure](https://github.com/ImAchievers/MC-Measure), run `make` in its folder, and give it the seed, x and z of your find, followed by `LB -64 img`:

```
./measure 76471596834345 -12388726 -16155872 LB -64 img
```

The answer must say "Deep Dark LB". It prints the exact size and makes two pictures. A big one can take several minutes.

## How it works

Biomes come from a few noise maps. Deep dark needs low erosion and high continentalness.

Each noise map is two copies added together, and each copy is a sum of layers. A layer is a flat slice through 3D noise. The height of that slice is a number from 0 to 1. Near 1/2 the layer is strong, and big connected areas become more likely.

1. **Seed filter.** Adds up (slice height - 1/2)² for the strongest layers. Erosion counts most, then continentalness, then a little weirdness. About 1 in 4,400 seeds passes.
2. **Windows.** Looks for spots in the largest layer where erosion is low and continentalness is high.
3. **Repeats.** The largest layer repeats every 2 million blocks or so. This step looks for repeats where both copies fit together.
4. **Rough maps.** Draws a quick map, then a coarse map, and drops places that are too small.
5. **Fine map.** Pixels of 512 blocks, and a check that rivers don't cut the area apart.
6. **Count.** Pixels of 32 blocks with nearly all noise layers, joined into one connected area.

The code for these steps is in [`src`](src). Start reading at [`deepdark.cu`](src/deepdark.cu).

## Good to know

- It is built for speed and misses many giants on purpose. A range that has been searched can still hold bigger ones.
- It only looks at y -64.
- If a seed has too many candidates, it is skipped and written to `overflow.txt`.

## Mostly written by AI

The idea behind the score of the seed filter is Henk31415's. Claude did most of the maths, the code and the testing.

## Credits and licence

- [COMMISSION](https://github.com/MinecraftAtHome/COMMISSION) by Minecraft@Home, the search for giant mushroom islands. It already filtered seeds by slice heights near 1/2 ("crunchiness"), and then looked at the largest layer and its repeats. This program follows the same plan. It adds the squared score, its own layer weights, and the steps for deep dark.
- Sightem, whose record deep dark in a normal world showed how much the slice heights of erosion matter.
- [cubiomes](https://github.com/Cubitect/cubiomes) by Cubitect. The noise and the deep dark rule follow it. Its licence is in [`LICENSE-cubiomes`](LICENSE-cubiomes).
- [MC-Measure](https://github.com/ImAchievers/MC-Measure) by ImAchievers, for the exact counts and the pictures.

This code has the [MIT licence](LICENSE): use it, change it and share it, as long as you keep the licence text.

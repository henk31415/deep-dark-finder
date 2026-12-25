# Deep dark finder beyond the world border

Searches Minecraft seeds for giant connected deep darks in **Large Biomes** worlds, as if there was no world border, on an NVIDIA graphics card. Most of the maths, code and testing was done by Claude, an AI made by Anthropic.

It grew out of the [deep dark finder](../README.md), which stays inside the border.

**You can't walk to these places.** The world border is at 29,999,984 blocks, and the game can't store block positions past 33,554,431. The biome formula just goes on out there, and this program follows it.

## Biggest find so far

**1,658,012,176 blocks** of connected deep dark

- Seed: `197937585203152`
- World type: Large Biomes, Java 1.19 or later
- A spot inside it: x `342638882`, y `-64`, z `-242993566`
- It spans 78,532 x 97,528 blocks
- Found on 25 December 2026 by Henk31415, counted with [MC-Measure](https://github.com/ImAchievers/MC-Measure)

![The connected deep dark, on black](images/197937585203152.png)

Picture made with MC-Measure. The biggest one inside the border so far has 1,566,993,200 blocks, see the [deep dark finder](../README.md).

The number two has 1,625,515,712 blocks, seed `60793378914002`:

![The second biggest connected deep dark, on black](images/60793378914002.png)

## More big finds

| Blocks | Seed | x | z |
|---:|---|---:|---:|
| 1,658,012,176 | `197937585203152` | 342638882 | -242993566 |
| 1,625,515,712 | `60793378914002` | -161278062 | -45884946 |
| 1,598,696,400 | `95692594161465` | -189122842 | 313038314 |
| 1,584,981,024 | `70158258190287` | 143387250 | 9757718 |
| 1,564,522,240 | `50943094447681` | -79954394 | -167423958 |
| 1,515,037,152 | `31034668640554` | -50416048 | -280457696 |
| 1,497,485,808 | `20484327902032` | 167685924 | -9613472 |
| 1,490,191,312 | `11654485839890` | 192939432 | -116189148 |
| 1,485,570,352 | `78085298490149` | -181269452 | -254531820 |
| 1,463,635,888 | `92966984626185` | 33177680 | -305597544 |
| 1,455,887,968 | `42349141287051` | 268444736 | 220631340 |
| 1,445,997,680 | `19203249203024` | -205835748 | -264638992 |
| 1,442,581,680 | `74279892239540` | 160807604 | 235202276 |
| 1,416,465,168 | `43576088324945` | -191892244 | 176557352 |
| 1,402,196,464 | `64136408139669` | -17288368 | -257315440 |

All in Large Biomes worlds at y -64. The x and z are a spot well inside the deep dark. The first five were counted with MC-Measure, the others with a counter of our own. We checked the fifth one with both, and they gave the same number.

There are more that nobody has counted exactly yet, so this list is not complete.

## Which cards work

The program needs an **NVIDIA** card. AMD and Intel cards don't work.

It is made for the RTX 30 series. For other cards, change one setting when you build:

- RTX 20 series: `ARCH=sm_75 ./build.sh`
- RTX 30 series: `./build.sh`
- RTX 40 series: `ARCH=sm_89 ./build.sh`
- RTX 50 series: `ARCH=sm_120 ./build.sh` (CUDA 12.8 or newer)

Tested on an RTX 3080. Other cards are untested.

It takes about 3.6 GB of card memory. With less, use `-workers 1`.

## Build

You need Linux, or Windows with WSL 2, and:

- the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads)
- g++ and git (on Ubuntu: `sudo apt install g++ git`)

Download this repository and run this in the `beyond-border` folder:

```
./build.sh
```

If it says that nvcc is not found, tell it where nvcc is, usually here:

```
NVCC=/usr/local/cuda/bin/nvcc ./build.sh
```

The build also downloads [cubiomes](https://github.com/Cubitect/cubiomes), which the program needs.

## Quick test

```
./test.sh
```

This checks the seed filter on your card, and then looks for 40 known deep darks in a list of seeds. It must end with `ALL OK`.

Then search the 10 million seeds around the number two:

```
./deepdark -start 60793370000000 -seeds 1e7 -out test.txt
cat test.txt
```

You should get one line, close to this one:

```
60793378914002 -161287406 -45910823 1689.36 fine 1003.0 coarse 3275.9
```

That is the seed, x, z and the size in million blocks. The size is the card's estimate, the exact count is 1,625.52. The spot is a different one than above, but in the same deep dark.

## Search

```
./deepdark -start 123456789000000 -seeds 1e12
```

- Pick your own `-start`, so that people don't search the same seeds twice. Write it out in digits.
- Every 30 seconds it prints how far it is. Use the number after `next start` to go on later.
- An RTX 3080 checked 550 billion seeds in 27 seconds.
- It writes out finds that the card measures at 1.3 billion blocks or more. `-t6 1100` lowers that to 1.1 billion.
- `./deepdark -help` lists all settings.
- Optional: `export OMP_WAIT_POLICY=passive` before you start saves some processor power. The 27 seconds were measured with it.

## Read the results

Finds are added to `found.txt`, one per line:

```
seed  x  z  size  fine ...  coarse ...
```

- **x and z** are a spot inside the deep dark, at y -64.
- **size** is in million blocks. It is an estimate and almost always too high. The real size is often 80 to 95% of it, sometimes only half.
- **fine** and **coarse** are rougher estimates from earlier steps.

So always count a find exactly before you post it. Download [MC-Measure](https://github.com/ImAchievers/MC-Measure), run `make` in its folder, and give it the seed, x and z of your find, followed by `LB -64 img`:

```
./measure 197937585203152 342638882 -242993566 LB -64 img
```

The answer must say "Deep Dark LB". It prints the exact size and makes two pictures. A big one can take several minutes.

## How it works

Biomes come from a few noise maps. Deep dark needs low erosion and high continentalness.

Each noise map is two copies added together, and each copy is a sum of layers. All of them repeat, like wallpaper. Copy A repeats every 2,097,152 blocks. Copy B is a little smaller and repeats a little sooner. So at every repeat, the two copies lie on each other in a new way, and somewhere a good place of A meets a good place of B.

After 331 repeats of A, copy B has repeated exactly 337 times, and everything that matters for deep dark starts over. That is after 694,157,312 blocks. Up to there the copies meet in 331 x 331 = 109,561 different ways. Inside the border there are only 819. So one seed has 134 times more places to look at.

Walking through all of them would be slow, so the program does it the other way round:

1. **Seed filter.** Keeps seeds whose strongest noise layers are strong. This is the same filter as inside the border.
2. **Windows.** Lists the spots in copy A where erosion is low and continentalness is high, and the same for copy B.
3. **Pairs.** For a good spot of A and a good spot of B, it works out directly where they meet.
4. **Rough maps.** A first look, a quick map, a coarse map, and a map of how well the parts hang together. Each one drops places that are too small.
5. **Fine map.** Pixels of 512 blocks, and a check that rivers don't cut the area apart.
6. **Count.** Pixels of 32 blocks with nearly all noise layers, joined into one connected area.

With the same card and the same time, it finds about 20 times more deep darks of 1.1 billion blocks or more than the search inside the border.

The code for these steps is in [`src`](src). Start reading at [`deepdark.cu`](src/deepdark.cu).

## Good to know

- It is built for speed and misses many giants on purpose. Seeds that have been searched can still hold bigger ones.
- It only looks at y -64, and only at Large Biomes.
- Every find is there again 694,157,312 blocks further, in every direction.
- Nobody has seen these places in the game. The sizes come from the biome formula.
- If a seed has too many candidates, it is skipped and written to `overflow.txt`.

## Mostly written by AI

The idea of searching past the border is Henk31415's. Claude did most of the maths, the code and the testing.

## Credits and licence

- [COMMISSION](https://github.com/MinecraftAtHome/COMMISSION) by Minecraft@Home, the search for giant mushroom islands. It already filtered seeds by the height at which the noise layers are cut ("crunchiness"), and then looked at the largest layer and its repeats.
- Sightem, whose record deep dark in a normal world showed how much the slice heights of erosion matter.
- [cubiomes](https://github.com/Cubitect/cubiomes) by Cubitect. The noise and the deep dark rule follow it. Its licence is in [`LICENSE-cubiomes`](../LICENSE-cubiomes).
- [MC-Measure](https://github.com/ImAchievers/MC-Measure) by ImAchievers, for the exact counts and the picture.

This code has the [MIT licence](../LICENSE): use it, change it and share it, as long as you keep the licence text.

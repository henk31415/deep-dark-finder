# Cherry grove finder

Searches Minecraft seeds for giant connected cherry groves in normal and in **Large Biomes** worlds, on an NVIDIA graphics card. Most of the maths, code and testing was done by Claude, an AI made by Anthropic.

## Biggest finds so far

### Large Biomes: 9,317,808 blocks

- Seed: `3141608412558749404`
- World type: Large Biomes, Java 1.20 or later
- A spot inside it: x `-13017646`, z `-20052130`
- It spans 6,252 x 5,632 blocks

![The connected cherry grove, on black](images/3141608412558749404.png)

### Normal world: 2,682,768 blocks

- Seed: `3141597519492388481`
- World type: normal, Java 1.20 or later
- A spot inside it: x `-10078222`, z `26793006`
- It spans 2,936 x 3,244 blocks

![The connected cherry grove, on black](images/3141597519492388481.png)

Both were found on 24 December 2026 by Henk31415 and counted with [MC-Measure](https://github.com/ImAchievers/MC-Measure). The pictures are cut out of maps made with MC-Measure.

## More big finds

| World | Blocks | Seed | x | z |
|---|---:|---|---:|---:|
| Large Biomes | 9,317,808 | `3141608412558749404` | -13017646 | -20052130 |
| Large Biomes | 9,098,512 | `3141706023901064111` | -8604170 | -29673698 |
| Large Biomes | 8,910,864 | `3141723698064297897` | -26646186 | -19637098 |
| Large Biomes | 8,661,232 | `3141617893358258235` | -11574882 | -9053590 |
| Large Biomes | 8,566,192 | `3141606562240558878` | 2991434 | -12124462 |
| Large Biomes | 8,548,096 | `3141728221507811299` | 20519990 | 2533190 |
| Large Biomes | 8,521,120 | `3141731321434489922` | -9847526 | -24860402 |
| Large Biomes | 8,506,496 | `3141757442360173196` | 29751342 | -12006122 |
| Large Biomes | 8,505,856 | `3141635966111632324` | -16550386 | 13637874 |
| Large Biomes | 8,501,872 | `3141737406436806702` | 11876138 | 28307130 |
| Normal | 2,682,768 | `3141597519492388481` | -10078222 | 26793006 |
| Normal | 2,515,456 | `3141603676402933175` | -17787106 | -21500478 |
| Normal | 2,440,336 | `3141595511374055795` | 5049298 | 10850298 |
| Normal | 2,342,560 | `3141593853661184244` | 10872770 | 25523990 |
| Normal | 2,310,256 | `3141599054746005823` | 5448410 | 16221450 |

All sizes were checked with MC-Measure. All finds, 296 in Large Biomes and 138 in normal worlds, are in [`finds`](finds). They come from 10 hours of searching on an RTX 3080: 9 hours of Large Biomes and 1 hour of normal worlds.

The seeds are long, so copy all digits. They all start with 3141 because the search started there.

## Which cards work

The program needs an **NVIDIA** card. AMD and Intel cards don't work.

It is made for the RTX 30 series. For other cards, change one setting when you build:

- RTX 20 series: `ARCH=sm_75 ./build.sh`
- RTX 30 series: `./build.sh`
- RTX 40 series: `ARCH=sm_89 ./build.sh`
- RTX 50 series: `ARCH=sm_120 ./build.sh` (CUDA 12.8 or newer)

Tested on an RTX 3080. Other cards are untested.

It takes about 2.3 GB of card memory. With less, use `-workers 1`.

## Build

You need Linux, or Windows with WSL 2, and:

- the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads)
- g++ and git (on Ubuntu: `sudo apt install g++ git`)

Download this repository and run this in the `cherry-groves` folder:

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

This counts four known groves, checks the seed filter on your card, and searches two short ranges with known finds. It must end with `ALL OK`.

You can also look at one seed only:

```
./cherry -lb -seed 3141608412558749404 -out test.txt
cat test.txt
```

You should get this line, with the exact size:

```
9317808 blocks seed 3141608412558749404 at -13018440 -20051276 large
```

## Search

Large Biomes:

```
./cherry -lb -start 1234567890123456789 -state state.txt
```

Normal worlds are the same without `-lb`. It runs until you stop it with Ctrl+C.

- Pick your own `-start`, so that people don't search the same seeds twice. Write it out in digits.
- To go on later, start it with the number that is in `state.txt` then.
- An RTX 3080 checked about 5.3 billion seeds per second in Large Biomes, and about 4.2 billion in normal worlds.
- Once there are 40 finds, it only writes out groves that beat the 40th best. `-top 1000` changes that number.
- `./cherry -help` lists all settings.
- Optional: `export OMP_WAIT_POLICY=passive` before you start saves some processor power. The speeds were measured with it.

## Read the results

Finds are added to `finds-large.txt` or `finds-normal.txt`, one per line:

```
(size) blocks seed (seed) at (x) (z) large
```

The number of blocks is an exact count at y 256, block for block on Minecraft's own biome grid. The place can lie right at the edge of the grove. `grove` counts it again and gives you a better spot:

```
./grove 3141608412558749404 -13018440 -20051276 LB
```

Leave out `LB` for a normal world. Before you post a find, count it with [MC-Measure](https://github.com/ImAchievers/MC-Measure) too, because that is what others use:

```
./measure 3141608412558749404 -13017646 -20052130 LB img
```

## How it works

Biomes come from a few noise maps. A cherry grove needs several things at once: high weirdness, land that is far enough from the sea, the right erosion, and a cool, dry climate. High weirdness is the hardest one, so the search starts there.

Each noise map is two copies added together, and each copy is a sum of layers. A layer is a flat slice through 3D noise. The height of that slice is a number from 0 to 1. Near 1/2 the layer is strong, and big connected areas become more likely.

1. **Seed filter.** Adds up (slice height - 1/2)² for the strongest layers. Weirdness counts most, then humidity, and in normal worlds continentalness too. About 1 in 6,000 seeds passes.
2. **Noise layers.** Builds the layers of those seeds.
3. **Windows.** Looks for spots with high weirdness in each of the two copies, and pairs up the good ones.
4. **Places.** The copies repeat like wallpaper, every 131,072 blocks or so. This step finds every place in the world where the two spots of a pair lie on each other, and gives it a score for its climate.
5. **Points.** Checks 8 x 8 points around the place with the full rule for cherry groves.
6. **Map.** Draws a map of 128 x 128 pixels and measures the largest connected patch.
7. **Count.** The processor walks through the grove and counts it, first roughly, then exactly.

Weirdness is not stretched in Large Biomes. That is why a cherry grove there is only about three times bigger than in a normal world, and not sixteen times.

The code for these steps is in [`src`](src). Start reading at [`cherry.cu`](src/cherry.cu).

## Good to know

- It is built for speed and misses many big groves on purpose. A range that has been searched can still hold bigger ones.
- Three small gaps are known and not repaired yet. In the very best seeds, the list of windows can get full. The map in step 6 is only 6,144 blocks wide in Large Biomes and 4,096 in normal worlds, so a wider grove can look smaller than it is. And the count in step 7 can miss the end of a grove that is about 10,000 blocks wide.
- It counts at y 256.

## Mostly written by AI

The hunt is Henk31415's idea. Claude did most of the maths, the code and the testing.

## Credits and licence

- [COMMISSION](https://github.com/MinecraftAtHome/COMMISSION) by Minecraft@Home, the search for giant mushroom islands. It already filtered seeds by slice heights near 1/2 ("crunchiness"), and then looked at the largest layer and its repeats. This program follows the same plan.
- [cubiomes](https://github.com/Cubitect/cubiomes) by Cubitect. The noise and the cherry grove rule follow it, and it does the exact count. Its licence is in [`LICENSE-cubiomes`](../LICENSE-cubiomes).
- [MC-Measure](https://github.com/ImAchievers/MC-Measure) by ImAchievers, for checking the counts and for the maps.

This code has the [MIT licence](../LICENSE): use it, change it and share it, as long as you keep the licence text.

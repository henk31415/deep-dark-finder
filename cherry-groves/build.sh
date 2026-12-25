#!/bin/bash
# Builds ./cherry and ./grove. Needs git, g++ and the NVIDIA CUDA toolkit (nvcc).
# Another card or another nvcc:   ARCH=sm_89 NVCC=/usr/local/cuda/bin/nvcc ./build.sh
set -e
cd "$(dirname "$0")"
ARCH=${ARCH:-sm_86}      # RTX 30 series. For other cards see README.md
NVCC=${NVCC:-nvcc}
COMMIT=e61f90580cbdd883214a8054670dacae655e59c0

for p in git gcc g++ "$NVCC"; do
    command -v "$p" > /dev/null || { echo "$p not found, see 'Build' in README.md"; exit 1; }
done

[ -d cubiomes ] || git clone https://github.com/Cubitect/cubiomes
git -C cubiomes checkout --quiet $COMMIT

mkdir -p obj
for f in noise biomes layers biomenoise generator finders util quadbase; do
    gcc -O3 -march=native -fwrapv -w -c cubiomes/$f.c -o obj/$f.o
done
gcc -O3 -march=native -Icubiomes -c src/count.c -o obj/count.o

"$NVCC" -O3 -std=c++17 --extended-lambda -default-stream per-thread -arch="$ARCH" \
    -Xcompiler -fopenmp,-march=native,-pthread src/cherry.cu obj/*.o -lgomp -lm -o cherry
gcc -O2 src/grove.c obj/*.o -lm -o grove
echo "Built ./cherry and ./grove for $ARCH"

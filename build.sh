#!/bin/bash
# Builds ./deepdark. Needs git, g++ and the NVIDIA CUDA toolkit (nvcc).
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
gcc -O2 -Icubiomes -c src/deep_dark_rule.c -o obj/deep_dark_rule.o

"$NVCC" -O3 -std=c++17 --extended-lambda -default-stream per-thread -arch="$ARCH" \
    -Xcompiler -fopenmp,-march=native,-pthread src/deepdark.cu obj/*.o -lgomp -lm -o deepdark
echo "Built ./deepdark for $ARCH"

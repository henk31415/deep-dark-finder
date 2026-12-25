#!/bin/bash
# Checks the build on your card: the seed filter, then a short list of seeds with known deep darks.
cd "$(dirname "$0")"
[ -x ./deepdark ] || { echo "run ./build.sh first"; exit 1; }
ok=1

echo "== 1. fast seed filter against the plain formula, must say 0 differences"
./deepdark -ftest -seeds 1e10 || ok=0

echo "== 2. 1,527 seeds with 40 known deep darks"
rm -f test/found.txt
./deepdark -list test/seeds.txt -batch 256 -t2 1450 -t3 3000 -tp 4750 -t6 850 \
    -out test/found.txt 2> test/test.log || ok=0
# same seed, within 2,000 blocks, same size within 1 million blocks
awk 'NR == FNR { n++; s[n] = $1; x[n] = $2; z[n] = $3; a[n] = $4; next }
     { extra = 1
       for (i = 1; i <= n; i++)
           if (!(i in hit) && s[i] == $1 && (x[i] - $2) ^ 2 < 4e6 && (z[i] - $3) ^ 2 < 4e6 &&
               (a[i] - $4) ^ 2 <= 1) { hit[i] = 1; extra = 0; break }
       more += extra }
     END { for (i = 1; i <= n; i++) if (!(i in hit)) { miss++; print "missing: " s[i], x[i], z[i], a[i] }
           printf "%d of %d found, %d others\n", n - miss, n, more
           exit miss + more > 0 }' test/expected.txt test/found.txt || ok=0

[ $ok = 1 ] && echo "ALL OK" || echo "SOMETHING IS WRONG, see test/test.log"
[ $ok = 1 ]

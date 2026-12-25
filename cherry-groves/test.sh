#!/bin/bash
# Checks the build on your card: exact counts, the seed filter, then two short searches with known
# finds. Takes a few minutes.
cd "$(dirname "$0")"
[ -x ./cherry ] && [ -x ./grove ] || { echo "run ./build.sh first"; exit 1; }
ok=1

echo "== 1. exact counts of four groves (processor only)"
count() { # expected size, then the seed and the place
    local got
    got=$(./grove "${@:2}" | awk '{print $1}')
    echo "seed $2: $got blocks, expected $1"
    [ "$got" = "$1" ] || ok=0
}
count 9317808 3141608412558749404 -13017646 -20052130 LB
count 2682768 3141597519492388481 -10078222 26793006
count 6918944 1106011368338148897 9407310 16266379 LB
count 2171488 -6099366571985140800 -20491171 -19811469

echo "== 2. fast seed filter against the plain formula, must say 0 differences"
./cherry -ftest -seeds 8589934592 || ok=0
./cherry -lb -ftest -seeds 8589934592 || ok=0

echo "== 3. two short searches, compared with the finds in test/"
search() { # name, then the options
    local out=test/found-$1.txt
    rm -f "$out"
    ./cherry "${@:2}" -chunk 5e7 -batch 4096 -top 100000 -out "$out" 2> "test/$1.log" || ok=0
    # same seed and same size. Rounding differs a little between cards, so a few places at a limit
    # can fall on the other side: up to 1 in 10 may differ
    awk -v name="$1" 'NR == FNR { n++; k[$4 " " $1] = 1; next }
         { if (($4 " " $1) in k) hit[$4 " " $1] = 1; else more++ }
         END { for (i in k) if (!(i in hit)) miss++
               printf "%s: %d of %d found, %d others\n", name, n - miss, n, more
               exit miss + more > n / 10 }' "test/expected-$1.txt" "$out" || ok=0
}
search normal -seeds 3e8 -t5 1 -t6 1.1 -tq 1
search large -lb -seeds 1.5e8 -t5 3.4 -t6 3.8 -tq 3.5

[ $ok = 1 ] && echo "ALL OK" || echo "SOMETHING IS WRONG, see the .log files in test/"
[ $ok = 1 ]

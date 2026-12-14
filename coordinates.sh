#!/bin/bash
set -euo pipefail
export TRACK=1
for j in 0 1 2 3; do
 b=(0 180 372 612);e=(203 395 634 863)
 ./render.sh $j $(seq ${b[$j]} ${e[$j]}) |grep ^TRACK|cut -c7- > position$j.txt
done

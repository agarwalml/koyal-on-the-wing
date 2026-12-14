#!/bin/bash
set -eu
case "$1" in
0) ./render.sh 0 $(seq 0 203) > shadow.log 2>&1 ;;
1) python ink.py > anime.log 2>&1 ;;
2) ./render.sh 2 $(seq 372 2 634) > clay.log 2>&1 ;;
3) ./render.sh 3 $(seq 612 863) > wild.log 2>&1 ;;
4) OUT=plus DT=.182 SAMPLES=20 ./render.sh 3 $(seq 612 752) > plus.log 2>&1 ;;
5) OUT=minus DT=-.182 SAMPLES=20 ./render.sh 3 $(seq 612 752) > minus.log 2>&1 ;;
esac

#!/usr/bin/env bash
cd /home/luqie/projects/mmd
RUN=full1-rpsb ARM=rpsb EPOCHS=1 research/rpsb/launch_train.sh
RUN=full1-rgb ARM=rgb EPOCHS=1 research/rpsb/launch_train.sh

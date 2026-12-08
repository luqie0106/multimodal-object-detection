#!/usr/bin/env bash
# RPSB 60 -> post -> RGB-only 60 -> post, serial. A failed training stops the chain; a failed post step does not block the next training.
cd /home/luqie/projects/mmd
B=/home/luqie/projects/mmd/runs/ops/rpsb-train-20261208
post() { # arm
  for i in $(seq 1 600); do [ -f /home/luqie/projects/mmd/research/rpsb/post_train.sh ] && break; sleep 60; done
  if [ -f /home/luqie/projects/mmd/research/rpsb/post_train.sh ]; then
    ARM=$1 bash /home/luqie/projects/mmd/research/rpsb/post_train.sh > $B/post-$1.stdout.log 2> $B/post-$1.stderr.log; echo $? > $B/post-$1.exit_code.txt
  else echo missing > $B/post-$1.exit_code.txt; fi
}
RUN=rpsb-60 ARM=rpsb EPOCHS=60 research/rpsb/launch_train.sh; c=$?
[ $c = 0 ] || { echo "rpsb-60 exit $c; chain stopped" > $B/chain_stopped.txt; exit $c; }
post rpsb
RUN=rgb-60 ARM=rgb EPOCHS=60 research/rpsb/launch_train.sh; c=$?
[ $c = 0 ] || { echo "rgb-60 exit $c; chain stopped" >> $B/chain_stopped.txt; exit $c; }
post rgb
echo done > $B/chain_complete.txt

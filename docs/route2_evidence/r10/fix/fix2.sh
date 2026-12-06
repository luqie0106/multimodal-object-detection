cd /root/autodl-tmp/mmd
export PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/mmd/tools/teammate CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
/root/miniconda3/bin/python -B -m unittest discover -s tools/teammate -p "test_t*.py" > runs/route2_r10/logs/fix_unit.log 2>&1
/root/miniconda3/bin/python -B -u tools/teammate/r10_fix.py --dataset datasets/Train2000 --val-list .e02-split/multimodal_val_30.txt --scene-file runs/route2_v06/in/scene.json --a-1 runs/route2_f1/candidates/route2-dfine-l8_s0-last.json.gz --a0 runs/route2_r10/candidates/route2-r10-a0-whole768.json.gz --a1 runs/route2_r10/candidates/route2-r10-a1-tile768.json.gz --a1-raw runs/route2_r10/candidates/route2-r10-a1-tile768.raw.json.gz --out runs/route2_r10/fix2 > runs/route2_r10/logs/fix2.stdout.log 2> runs/route2_r10/logs/fix2.stderr.log
echo \0 > runs/route2_r10/fix2.exit

cd /root/autodl-tmp/mmd
export PYTHONPATH=/root/autodl-tmp/mmd:/root/autodl-tmp/mmd/tools/teammate CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
P=/root/miniconda3/bin/python
D=runs/route2_l1024_eval
$P -B -u tools/teammate/ab_single.py --dataset datasets/Train2000 --val-list .e02-split/multimodal_val_30.txt --scene-file runs/route2_v06/in/scene.json --system L640last=runs/route2_f1/candidates/route2-dfine-l8_s0-last.json.gz --system L640best=runs/route2_f1/candidates/route2-dfine-l8_s0-bestAP.json.gz --system L1024last=runs/route2_f1/candidates/route2-dfine-l1024_b2_s0-last.json.gz --system L1024best=runs/route2_f1/candidates/route2-dfine-l1024_b2_s0-bestAP.json.gz --pair L1024last-L640last --pair L1024best-L640best --out $D/single.json > $D/single.stdout.log 2> $D/single.stderr.log
echo $? > $D/single.exit
$P -B -u tools/teammate/route2_v10_proxy.py --output $D/adds_best --rf runs/route2_v10/in/rf_final.json.gz --deim runs/route2_v10/in/deim_native.json.gz --deimv2 runs/route2_v10/in/deimv2_best.json.gz --add L1024best=runs/route2_f1/candidates/route2-dfine-l1024_b2_s0-bestAP.json.gz --add L640best=runs/route2_f1/candidates/route2-dfine-l8_s0-bestAP.json.gz > $D/adds.stdout.log 2> $D/adds.stderr.log
echo $? > $D/adds.exit

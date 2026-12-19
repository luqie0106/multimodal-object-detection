"""Pure cold ready/spec stager: never changes native queue or starts a unit."""
import argparse
import re
from checkpoint import publish,sha
from export_native import IMAGES,IMAGES_SHA
from preflight import ANN,ANN_SHA,H600,H600_SHA,SCENE,SCENE_SHA
from runtime import (ROOT,OUT,SOURCE,AUTH,LIMIT,checked,checked_ready,rd,spec,parent_verified)
from revised_budget import DEBIT,PRIOR_TERMINAL,previous

CODE=('carry_preflight.py','checkpoint.py','context.py','export_native.py','fit.py','predeploy.py','preflight.py',
      'project_candidates.py','revised_budget.py','runtime.py','score.py','seal_deploy.py','train_contract.json')
P='runs/research/ecdet_x_migration_20261209/'
R='runs/research/astra-codetr-l6-b10-append-dual-20261218a/'
A={ANN:ANN_SHA,H600:H600_SHA,SCENE:SCENE_SHA,IMAGES:IMAGES_SHA,
   'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
   P+'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml':'463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0',
   P+'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd.yml':'6fd6834a9d330a7d378bd016388061b51782cffa6430842edd18ec30adba77e0',
   P+'config-overlay-03/ecdet/ecdet.yml':'cade384d0222c52fb7efdd66122c471edbca3f36e8845292fd9098bb0dc2e038',
   P+'config-overlay-03/dataset/coco.yml':'24f2223471325157f4e8aa3e8b1d99a93b6cae214228725fa23a9aa6b7d9f542',
   P+'source-guarded-04/prepare_source_receipt.json':'7502874fd49bea93b42f8009d149262ecb978bd2ff12f07a31c08279dcbab6fb',
   P+'source-guarded-04/ecdetseg/engine/solver/ec_engine.py':'0ddbdd5032433e79867c3eddcc945177a56ad79f8d4b351bf3be21b9908b60c4',
   P+'formal-scripts-07/ecdet_adapter.py':'3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7',
   P+'formal-scripts-07/train_formal.py':'03cbaa881dbc9fda6d8981138d1e25bbf33b488fb1548234713e7dfbffa9d7b2',
   P+'formal-scripts-07/formal_loop.py':'c3e048cc26ce48f28e717a610ba6921ac86a6ea41aa090b438632e80d579e316',
   P+'formal-scripts-07/pretrained_init.py':'76a5ed5c1052f70a7872c742cd9908f7d56db9509deab17218001cf542fc7d0d',
   'runs/research/mature-replay-20261217a/joint/core.py':'59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea',
   'runs/ops/recovery-memory-v1-20261218a/admission.py':'8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042',
   }

def seal(revision):
    assert re.fullmatch(r'[0-9a-f]{40}',revision) and SOURCE==OUT/'source'
    assert not (OUT/'gpu-terminal.json').exists() and not (OUT/'fifo').exists()
    h=parent_verified(ROOT,OUT)
    old,r=previous(ROOT)
    rs={k:rd(old/k) for k in ('predeploy-parent.json','predeploy-shape.json')}
    carry=rd(OUT/'predeploy-carry.json')
    assert carry['old_terminal_sha256']==PRIOR_TERMINAL and carry['debit']==DEBIT
    for n in ('initialization-check.json',*rs):
        assert sha(OUT/n)==sha(old/n)==carry['retained'][n]
    for z in rs.values():
        assert z['initialization']==h and z['initialized_tensors']==775 and z['epoch']==50
        assert z['cuda_initialized'] is False and not z['real_forward'] and z['optimizer_updates']==0
    assert rs['predeploy-shape.json']['model_created'] and len(rs['predeploy-shape.json']['real_native_train_samples'])==2
    for p,d in A.items():checked(ROOT/p,d)
    z=dict(approval=AUTH,source=revision,budget=LIMIT,files={n:sha(SOURCE/n) for n in CODE},
           previous_terminal_sha256=PRIOR_TERMINAL,previous_debit=DEBIT,
           asset_checks=A,cold_receipts={n:sha(OUT/n) for n in ('initialization-check.json','predeploy-carry.json',*rs)})
    publish(OUT/'ready.json',z)
    tag=sha(OUT/'ready.json');checked_ready(tag)
    publish(OUT/'fifo-spec.json',spec(tag))
    print(tag,sha(OUT/'fifo-spec.json'),revision,sep='\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('revision');a=p.parse_args();seal(a.revision)

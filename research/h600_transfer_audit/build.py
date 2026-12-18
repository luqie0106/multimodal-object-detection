"""Rebuild the two small historical metadata ledgers; no model or prediction access."""
import csv
import json
import re
from pathlib import Path
from decimal import Decimal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LINK = 'https://github.com/luqie0106/multimodal-object-detection/blob/'
BASE = 'd71d35ccc2566ce99ccbbb99c60767f54e99e549'
ANCHOR = '4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a'
A = 'IRX1400-RealHS-61.7'
rows, obs = {}, []
def pct(x): return Decimal(str(x))*100
def repo(path, rev=BASE): return LINK+rev+'/'+path
def dat(path): return json.loads((ROOT/path).read_text())
def put(id,era,typ,parent,y0,y,sha,proof,src,lineage,status='scored',parent_sha=''):
    assert id not in rows
    assert not sha or re.fullmatch('[0-9a-f]{64}',sha), (id,sha)
    if parent == A: parent_sha = ANCHOR
    rows[id] = dict(package=id,era=era,type=typ,online_parent=parent,parent_zip_sha256=parent_sha,
                    parent_display_pct=y0,display_pct=y,zip_sha256=sha,online_evidence=proof,
                    package_manifest=src,lineage=lineage,status=status)
    return id
def measure(id,series,stage,grade,x0,x,src,gap,dx=None):
    if dx is None:
        dx=Decimal(str(x))-Decimal(str(x0))
    obs.append(dict(package=id,series=series,stage=stage,fidelity=grade,local_ref_pct=x0,
                    local_arm_pct=x,local_delta_pp=dx,local_evidence=src,known_gap=gap))
def evidence(mid): return 'owner:Sentinel_'+mid
def make(path,items):
    with (HERE/path).open('w', newline='') as f:
        columns=list(items[0])
        w=csv.DictWriter(f, fieldnames=columns, lineterminator='\n');w.writeheader();w.writerows(items)

# Archived, owner-scored submissions, never use the then-current overall record as all parents.
d32='docs/MMD_R31_R32_final_report.md'
for id,x,y,sha,typ in [
 ('V14',58.862027,58.4,'a42faf6a3c2240269628847dd8b00ca1bcba73aa6f265ee6203bbecc30c53c94','members+credit'),
 ('V15',58.820731,58.3,'0fa55482ad2276d77a5e69b2acd8dc6cad08582e67592eb9308080e0fdf2bc5c','members'),
 ('V16',59.432479,59.1,'c7edb120b20e073ddf711beb821fddd668fde24b49a666bc78e212123120160d','members+credit'),
 ('V17',59.316770,58.7,'a885ac24aaabf4043709a42a32040f5a0d089780120b1b285630fdc04db3be6f','members+credit')]:
    src=repo(d32)
    put(id,'R31-R32',typ,'V12',57.7,y,sha,src,src,'Frozen common V12 comparison; package may also have a nearer parent.')
    grade='bound_recipe_same_stage' if id!='V15' else 'matched_historical_preSAM'
    measure(id,'H600 historical V12','historical final (preSAM)',grade,58.550738,x,src,
            'Head arms: H600 folds vs full-data deployment head; common V12 contrast, not single-module effect.'
            if id!='V15' else 'Frozen WBF add4, same historical completion point; independent split not established.')

d44='docs/evidence/r44_production'
r44=dat(d44+'/mac-delivery-receipt.json')['versions']
y44={'V34':60.,'V35':60.1,'V36':60.,'V37':60.,'V38':59.9,'V39':59.9}
refs_r44={p:(r44.get(p,{}) or {}).get('results_sha256','') for p in y44}
for id,parent,y0,x,dx,mid in [
 ('V34','V30',59.9,59.924294,'.157311','06149a4680c48191b51aad30ec9ea02c'),
 ('V35','V30',59.9,59.807044,'.040061','b3246a95ee0c8191816278be6988a537'),
 ('V36','V32',59.9,59.983360,'.147188','fed2fdba15fc819184bc340b7ce34645'),
 ('V37','V32',59.9,59.947048,'.110877','fed2fdba15fc819184bc340b7ce34645'),
 ('V38','V28',59.7,60.025514,'.224457','fed2fdba15fc819184bc340b7ce34645'),
 ('V39','V28',59.7,60.042256,'.241199','fed2fdba15fc819184bc340b7ce34645')]:
    src=repo('docs/MMD_R44_production.md')
    put(id,'R44','postprocess',parent,y0,y44[id],r44[id]['results_sha256'],evidence(mid)+'; '+evidence('a37eb35afc2c8191a91948fd517d11b8'),repo(d44+'/mac-delivery-receipt.json'),
        'Frozen Transfer/Expanded and named historical parent; exact deployment manifest in R44 archive.')
    measure(id,'H600 historical R44','historical final (preSAM)','bound_recipe_same_stage',Decimal(str(x))-Decimal(dx),x,src,
            'NoFull OOF research head versus all-H600 deployment head and production Full assets.')

d45='docs/evidence/r45_production_20261207'
rr=dat(d45+'/registry.json')
h45={'V35':59.807044,'V36':59.983360,'V37':59.947048,'V38':60.025514}
for v in dat(d45+'/online-scores.json')['recipes']:
    id=v['id']; p=v['base']; r=rr[id]
    assert v['results_sha256']==r['results_sha256'] and p==r['base_version'] and v['arm']==r['arm'] and v['adds']==r['recipe']['adds'] and v['tau']==r['recipe']['tau'] and v['head_sha256']==r['head']['sha256']
    put(id,'R45','members',p,y44[p],pct(v['online']),v['results_sha256'],repo(d45+'/online-scores.json'),repo(d45+'/registry.json'),
        'Exact archive recipe, parent, ZIP, and deployment head: '+json.dumps(r['recipe'],ensure_ascii=False,separators=(',',':')),
        parent_sha=refs_r44[p])
    measure(id,'H600 historical R45','historical final (preSAM)','bound_recipe_same_stage',
            h45[p],pct(v['h600_mAP50_95']),repo('docs/MMD_R45_production_delivery.md')+'; '+repo('docs/MMD_R44_production.md'),
            'Same added endpoint/weight and parent version, not same head fit and Full asset set. Stable archived evaluator; historical numerical environment not byte-claimed.')

# Large recent production tranche. S0 statistics exclude end-score-only arms and different-parent matches.
p2='60.37646952860621'; p13='60.46407914011249'
def s0(id,dx2,dx13,src,gap='',series='H600 IRX S0',grade='bound_recipe_stage'):
    for pool,x0,d in [('P2E2',p2,dx2),('P13E2',p13,dx13)]:
        if d != '':
            measure(id,series+' '+pool,'S0 pre-SAM/Agree20/HS',grade,x0,Decimal(x0)+Decimal(d),src,
                    '25-stream noFull OOF versus 26-stream 46.5 Full deploy/frozen head; final stages absent.'+(' '+gap if gap else ''),d)
rpt=repo('research/mature_replay/README.md','14e1e07')
recent=[
 ('W-only','decoder',61.7,'4e9c5a8c91d612c64dd7bfa2edce0bf365b32480115a7f89759b5ac30808921f','76ddebbe189c819196c09c68e5f31997','w-only-top200-realhs-20261217a','+.179786','+.218550',rpt,'Top200 WBF-only candidates, same exact dynamic 10-threshold matching mechanism and weights by original lineage.'),
 ('Hybrid X','decoder',61.5,'08b54c2d8eab1deb4bd13be1a28210b3e058d34144dc8614a03f5acaa148dfc8','9f5efd0761c08191ab51d7ce0ff60d6a','hx-top200-realhs-20261217a','+.301724','+.191822',rpt,'Top200 WBF plus original geometric candidates; dynamic ten thresholds then original credit.'),
 ('H4-X','decoder',61.5,'c663906839ab3226f3726611ba6e5e0ead65489c96de8c273a3729db865a96cb','0e9756a9b2ec8191ba97673ea38a52bd','h4x-realhs-repair-20261217a','+.073661','+.007718',repo('research/hierarchy_mature/README.md','6516838'),'Seven fixed lineage families; cluster centroid/flat candidates compete in family-aware H4-X.'),
 ('1280 XFinal','highres',61.3,'affce7827dac889472b44c018b0c53dad180ee20bf85408bcce28f2c2c17e3ce','7adf201a02cc8191af83981b0c1aa925','highres1280-xfinal4-realhs-20261218a','+.23516','+.16848',repo('research/production_opportunity_pinned/full_h600/RESULT.md','64198a8'),'Dense1400 1280-clock fixed 7569-update EMA a55e9624…, new independent ×4.'),
 ('1280 + B2','highres',61.3,'bb949a6070f4dfe512b5ff481da2772b7c76a965acd60dc5da419d9d56df9192','0306cacc30c48191bb86cd7a1cf8c9eb','complement-1280-b2-realhs-20261218a','+.33630','+.18828',repo('research/production_opportunity_pinned/full_h600/RESULT.md','64198a8'),'Same XFinal ×4 plus fixed strict-novel B2 reserve ×2; full-H600 result, not earlier H371.'),
 ('IRX+K','local_visual',61.7,'95765b1fdf91ed3042cc9e3c8257a9382c67b7a128278c9d1db044f0b063b2f5','a8284ef916208191a6d5a45ab493405f','k-irx-realhs-20261217a','-.02876','-.01114',rpt,'Same Train1400 Real checkpoint fixed-window K, not older RGB K or A700 option.'),
 ('IR-Bag T','native_model',61.7,'1f890d0b97992b26349de5dbb9277f064cc1872ac473b03993d20971bdc2c886','283e03c287248191988fb31274f919c0','irbag-t-realhs-20261217a-recovery','+.04211583785','+.00633961147','TX:runs/research/ir-bag-20261217a/report.json#results.pools','Train1400 C3 frozen arm T, same C3 slot; endpoint/cache hashes in pinned branch 9629b37.'),
 ('Swin L E6 +2','native_model',61.7,'ba6ef1086ccc473f6e75a2bb3fae1b66783e23c7c5266287dbbacf54139255d6','d1acb237a55c8191890ac9f17d831b71','swin-l-e6-add2-realhs-20261218a','+.1285501','+.04928265',repo('research/codino_swinl_tx_20261217/formal_transfer/LB_E6_E10_RESULT.md'),'Swin-L frozen sixth epoch, SoftNMS then fixed ingress, independent +2; retain C3. Online update during audit.'),
]
for id,typ,y,sha,mid,job,x2,x13,src,note in recent:
    manifest='TX:runs/production/'+job+'/complete.json'
    if id.startswith('Swin'): manifest='TX:runs/production/'+job+'-after-sidecar/package.json'
    put(id,'2026-12-17/18',typ,A,61.7,y,sha,evidence(mid),manifest,note)
    s0(id,x2,x13,src)

put('A-raw','2026-12-17/18','score_only',A,61.7,61.7,'1f92b505d9753513ee65ad605585fdd4270aa1f8cc8bbac56dde41c7a74f16c1',evidence('7691ec4c25e88191a88178353e92aeaf'),'TX:runs/production/araw-realhs-20261217a/delivery/results.zip','Same folded-parameter means, fixed seats and original RC; deployed score rewrite is post-HS.')
s0('A-raw','+.05693','+.04905',rpt,'Fixed-score production after HS, not fixed S0.', 'H600 IRX S0 score_only','bound_operator_stage')
measure('A-raw','B700 legacy OOF','3-source W0','bound_operator_stage','','',rpt,'B700 OOF same baseline features; production mean heads and frozen final scoring differ.',dx='.09894')
put('V-only','2026-12-17/18','score_only',A,61.7,61.4,'ca85cdc1b210d62da28ea078c1452fa77252c63ab0457cb7576331bc180d9689',evidence('0ca5ac9d255c8191b5529883efce5b16'),'TX:runs/production/b1t-vonly-realhs-20261217a/delivery/results.zip','Frozen V-only 24 native support feature head, final fixed-seat rewrite after RC/HS.')
put('B1-T M','2026-12-16','score_only',A,61.7,61.4,'',evidence('dc8315010e748191a8b5f8c3e5cf5e9a'),'TX: archived B1-T production package','Full B1-T frozen E(Th)×Q(T) geometric credit; no score-family substitution.')
back=repo('research/mature_backend_20261217/ADDENDUM.md','ce885ac')
s0('V-only','+.138956','-.003667',back,'Fixed-seat output after HS in production.', 'H600 IRX S0 score_only','bound_operator_stage')
for id,dx,xx in [('V-only','.135561',60.769413),('B1-T M','.007117','')]:
    measure(id,'H600 RGB P13 fixed-HS score_only','fixed-HS actual SAM hints','bound_old_RGB_parent',60.633852,xx,back,
            'Different parent: RGB noFull and fixed old HS hints, production IRX Full hints and rows.',dx=dx)

put('W-LT','2026-12-18','members',A,61.7,61.6,'e7f291f4357655ef767d627f2c3e3e1d96b18a24e1ab25bca1bf74102fcc2f5e',evidence('74e3c14376048191902ab0563f7950a8'),'TX:runs/production/w-lt-realhs-20261218a/package.json','W/LT joint frozen one-swap/weight rules; 275 holdout is not all H600.')
for pool,x0,x,dx in [('P2E2','61.92840694191993','61.92200086548122','-.006406076438707942'),('P13E2','62.44675073913363','62.624094637492895','+.17734389835926834')]:
    measure('W-LT','H275 IRX held-out '+pool,'S0 pre-SAM/Agree20/HS','bound_subset_stage',x0,x,'TX:runs/research/joint-family-h600-20261218c/RESULT.json#holdout_exploratory',
            'Fixed 275-image panel after searched pool family; disjointness and estimate apply to panel, not 600.',dx=dx)

# Pending distinct packages and archived intervention mismatches remain visible, but never enter statistics.
for id,dx2,dx13,sha,job in [
 ('IR-Bag R','+.03469901695','+.01015046654','3590dad269ef735e1d060712acc885bc7f28db7f8bc9be206f3fe38431243be8','irbag-r-realhs-20261217a-recovery'),
 ('Swin B E10 +2','+.07157216','-.01567316','','swin-b-e10-add2-realhs-20261218a'),
 ('Swin LB +2/+2','+.15765973','+.05965732','','swin-lb-add2-realhs-20261218a')]:
    put(id,'2026-12-17/18','native_model',A,61.7,'',sha,'','TX:runs/production/'+job+'/complete.json',
        'No attributable online score verified by snapshot; never imputes zero.',status='not_paired_score_missing')
    s0(id,dx2,dx13,repo('research/codino_swinl_tx_20261217/formal_transfer/LB_E6_E10_RESULT.md')
       if id.startswith('Swin') else 'TX:runs/research/ir-bag-20261217a/report.json#results.pools')

# Prior end-process regular/HS contracts and verified unit interventions.
for id,d,y0,y,typ,parent,x2,x13,d2,d13,sha in [
 ('HG1 HE','kiro-round10-hg1',61.2,61.3,'hedge','original SAM33+Agree20','60.5080','60.6437','.1572','.1319','9e1cffda5d6017c2dc042333e7e1d9a418679d4b7a6e905512cdc46e7c9be16a'),
 ('HG1 HS','kiro-round10-hg1',61.2,61.6,'hedge','original SAM33+Agree20','60.4871','60.6339','.1363','.1221','ddd8b273b3ff76f8f998a9e189de15573fba55bca66bb7937d7aa146cda0dcda'),
 ('SW1','kiro-round11-sw1',61.2,61.1,'geometry','original SAM33+Agree20','','','-.2139','-.2108','efef4c0d0bba2bfff13c6c15a002e1982ca0ffbc5fda1e13ccf1c95be239647c'),
 ('SW1 HS','kiro-round11-sw1',61.6,61.6,'geometry','original HS','','','-.2266','-.1964','427570efe6845df0c3c6eb5e4620ee44c1c63507c8c17243515a6956a69545ea'),
 ('M1 MG','kiro-round13-m1',61.2,61.0,'geometry','original SAM33+Agree20','60.45680','60.61529','.10600','.10350','14bf859427cfac0364d7c5156db6e41d43c5534da56bb8dc252aa40bc4478da0'),
 ('M1 MG HS','kiro-round13-m1',61.6,61.5,'geometry','original HS','60.59861','60.73971','.11153','.10585','a79ade7b81dde459b74bba386697ba2cf43e058f618884477e3a1b119481e0c7')]:
    p='docs/evidence/'+d+'-20261213/'
    src=repo(p+'production/online.json')
    put(id,'2026-12-13',typ,parent,y0,y,sha,src,repo(p+'production/README.md'),'Frozen exact operator at final historical stage; noFull OOF versus Full deployment.')
    for pool,dx,x in [('P2E2',d2,x2),('P13E2',d13,x13)]:
        measure(id,'H600 backend 2026-12-13 '+pool,'historical final stage with correct own anchor','bound_recipe_final_stage',
                Decimal(x)-Decimal(dx) if x else '',x,repo(p+'README.md'),'NoFull research OOF and pool vs production Full, despite same operator and endpoint.',
                dx=dx)

for id,x,y,sha in [('V12',58.550738,57.7,'cdf5d1b93a2e141134ff28cdbef601186dd9fd74a19eec98453250b248b79ba6'),
                    ('V13',58.572860,57.6,'c8e880012d961780c222a5a0217354488fac5b7669e79914119a8f9812161c1e')]:
    src=repo('docs/MMD_R29_production_delivery.md')
    put(id,'R29','local_visual','V10',57.5,y,sha,src,src,'Frozen four-window V12/V13 versus the same original V10 on both domains.')
    measure(id,'H600 historical R29','historical final (preSAM)','matched_historical_preSAM',58.462119,x,src,
            'End-to-end recipe at older evaluation stage; not evidence for current RealHS transfer.')

for id,x,y,mid in [('VP12 V0','+.6636',61.7,'0b171a4b6b50819180aea7ad6de86e2d'),('VP12 V1','+.3742',61.7,'ecba6db7d0988191bb15ad04aaa3e9d4')]:
    src=repo('research/vp12_result_audit/README.md','b6518a8')
    put(id,'2026-12-17/18','native_model',A,61.7,y,{'VP12 V0':'8629e1a62bb1b1617abbb2b63ff6672dd54e72bf3d1161022f905f7f6d759484','VP12 V1':'0404324148248c3204c237f0407f37a4eeb892c36b68d54971adf565f61fa624'}[id],evidence(mid),'TX:runs/production/vp12-'+id.split()[-1].lower()+'-realhs-20261217a/package.json','Frozen actual V0/V1 model with independent +2, no H600 binding.')
    measure(id,'B700 VP12 W0','B700 three-source W0','bound_recipe_stage',43.3013,Decimal('43.3013')+Decimal(x),src,
            'Same trained arm/append role, strongly different candidates, credits, seats and final stages.',dx=x)

put('SAM .27','2026-12-18','score_only',A,61.7,61.6,'',evidence('0663bf2fe3448191a239df518391f407'),'TX: frozen SAM .27 package','Fixed alpha 0.33→0.27, same action; prior RGB noFull pool distinct anchor.')
for p,r,x,d in [('P2E2',60.487080,60.522179,'.035099'),('P13E2',60.633852,60.545791,'-.088061')]:
    measure('SAM .27','H600 RGB fixed-alpha '+p,'historical final HS','bound_old_RGB_parent',r,x,repo('research/sam_weight/RESULT.md','026ac66'),'RGB ECDet noFull anchor and fixed cached hints differ from production IRX Full hints.',dx=d)

for name,y,mid,sha,why in [
 ('G05',61.3,'d769e5efd29c81918e2f30936c9273fb','','No valid common unseen local 26-stream joint weight experiment; no pair.'),
 ('C22-noR1','','','','No attributable online score/local matching evaluation confirmed.'),
 ('E-SIDE',61.7,'2ad5a56d8f288191a44a2ec204650693','','E1400 local replaces with Train1400, production ECDet Full50; different source.'),
 ('HSE',61.7,'3c0bef3030f081919033a1ed012ca581','','H600 HSE used old RGB parent and Train1400 ECDet donor; online uses IRX and ECDet Full50.'),
 ('IRX Real same-slot 1400+2000',61.6,'f637f015cfbc8191b269aa30d7e2a46e','','S-PAIR is a different lightweight parent/seed comparison; invalid local pairing.'),
 ('D',61.6,'df55f0f71530819183fc7b7ec4549a47','','Historical Dense-A700 local ≠ Dense1400 Final production.'),
 ('DR',61.6,'df55f0f71530819183fc7b7ec4549a47','','Historical Dense-A700 and RF-A700 local ≠ Dense1400 Final and RF Full production.'),
 ('DRK',61.6,'df55f0f71530819183fc7b7ec4549a47','','Old local crop/parent and mature detector combination do not bind this production arm.'),
 ('RF Full seed1',61.6,'e99c5023a63881919c98e778c136e60b','','A700 second seed is an independently trained checkpoint, not Train2000 production.'),
 ('FamilyCap',61.7,'b4abbd176b788191b0a7e7d7c5b2e18f','','No verified matched local pool/head in bounded archive.'),
 ('TransferCalibratedVote',60.8,'0976d15fda388191a46fa10df69d64bf','634d8b7d22302b680067ed7c864591e0f2346a861a417e7a0ceef4c195025361','Historical OOF calibration and observed fields are not the exact deployed 22-stream fold-means mapping.'),
 ]:
    put(name,'2026-12-16/18','unpaired',A,61.7,y,sha,evidence(mid) if mid else '',
        repo('research/production_opportunities_20261216/README.md','524e75e') if name=='HSE' else '',
        why,'not_paired_different_recipe_or_missing')

h3=repo('research/r22_kiro/h3_realhs/RESULT.md','7788fc0ea4f34291d451f988242d392c4bca64a0')
h3lab=repo('research/r22_kiro/h3_screen/RESULT.md','2beed001400ae1dc727f8642da54aa8626f23aef')
put('R22 H3 parallel','2026-12-15','score_only',A,61.7,61.5,'3f18d8a0bca436f10e7c3ffb3a3b3611356eb3ca9076be6bc7f37c9559e28fec',
    evidence('c00a323d3e48819191667ad466fef3e3'),h3,'Equal 49-column H1 frozen heads; independent fixed final seats after production HS.')
measure('R22 H3 parallel','H600 H3 original mature noFull','H600 score screening, no production HS','bound_operator_stage','60.633852','60.678094',h3lab,
        'Historical noFull P13E2 screen, not current production scores. Different score support and stage.')
measure('R22 H3 parallel','H600 H3 IRX stress only','IRX fixed no-SAM stress','bound_operator_stage','','',h3lab+'; '+h3,
        'Prespecified IRX pressure test had no SAM; different than actual final HS package.',dx='.072595')

for dataset,era,parent_key in [('r12-irx-20261213','2026-12-14','reference_displayed_score'),
                               ('irx-full50-20261214','2026-12-14','train1400_reference_displayed_score')]:
    path='docs/evidence/'+dataset+'/production/online.json'
    for entry in dat(path)['results']:
        id=entry['recipe']; y=entry['displayed_score']
        parent=('IRX1400 own matching mod/HS' if 'Full50' in id else 'P13 ECDet/HS original')
        put(id,era,'IRX parent', parent,pct(entry[parent_key]),pct(y) if y is not None else '',
            entry['sha256'],repo(path),repo(path),
            'No exact remaining H600 analogue: original outgoing production incumbent was not identical to proxy; Full exposure prevents treating H600 itself as OOS.',
            'not_paired_different_recipe_or_missing')
make('submissions.csv',list(rows.values()))
make('measurements.csv',obs)

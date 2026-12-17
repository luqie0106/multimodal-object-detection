# Geometry overlap only. No new scorer or intervention.
if time.process_time() < float(os.environ["CPU_LIMIT"])-22:
    for name in ('P13E2','P2E2'):
        tag=name+'-HX'
        if (rankdir/(tag+'.json')).exists():
            bank=load_bound(rankdir/(tag+'.pkl'),P.read(rankdir/(tag+'.json'))['seal'])
            sub={key:overlap(refs[name],row) for key,row in bank.items()}
            publish(name+'-HX-geometry.json',sub)
            note('GEOMETRY',name,sub)
            del bank


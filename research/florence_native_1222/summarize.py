from blind import *
import sys,statistics
K=int(sys.argv[1]);s=read(D/f'before-labels-{K}.json');c=read(D/f'coverage-{K}.json');a=read(D/f'audit-{K}.json');r=read(D/f'position-readback-{K}.json')
rows=[read(D/'progress'/(k+'.json.gz')) for k in s['B_shards']];u=[z['sec'] for z in rows];ns=[len(z['tokens'])-1 for z in rows];good=[len(z['T']) for z in rows];p90=lambda v:sorted(v)[max(0,int(.9*len(v))-1)]
pubc={k:v for k,v in c.items() if k not in ('raw_noun_counts','mapped_noun_counts','unmapped_noun_counts')};pubc['exact_mapped_dictionary_counts']=c['mapped_noun_counts'];pubc['unknown_count']=sum(c['unmapped_noun_counts'].values());pubc['distinct_unknown_labels']=len(c['unmapped_noun_counts'])
pubc['cost']={'total_native_forward_cpu_single_thread_wall_s':sum(u),'median_s':statistics.median(u),'p90_s':p90(u),'max_s':max(u),'median_output_tokens':statistics.median(ns),'p90_output_tokens':p90(ns),'max_output_tokens':max(ns),'output_capped_images':sum(x==1024 for x in ns),'frames_with_no_legal_native_rows':sum(v==0 for v in good),'process_peak_RSS_KiB':s['rss_KiB'],'GPU_minutes':0}
emit(D/f'public-coverage-{K}.json',pubc)

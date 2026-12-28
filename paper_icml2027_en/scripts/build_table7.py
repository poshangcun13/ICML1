"""Audit and rebuild ICML Table 7 from local frozen gallery and BEE records.

Run at the project root with Python 3.11+, NumPy and SciPy:
    python paper_icml2027_en/scripts/build_table7.py --out OUTPUT_DIR

OUTPUT_DIR contains the LaTeX rows, per-fold and per-model records, evidence
locators and a summary. No scoring model is trained or selected by this code.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

PROJ = Path.cwd()
BENCH = PROJ / 'research/rsvp_benchmark'
ROOT = BENCH / 'results'
sys.path.insert(0, str(BENCH))
from data import visuals

STUDIES = {'things':'THINGS-EEG2', 'alljoined':'Alljoined-1.6M', 'orha':'ORHA'}
SPACES = ('DreamSim', 'DINO-base', 'CLIP')
UNI, TH, CM = 'Uniform N-way', 'Target-Hard', 'Coverage + ETG'
METHODS = {UNI:'Uniform $N$-way', TH:TH, CM:'Coverage-maximin'}
FILES = {}


def source(path):
    p = ROOT / path
    key = p.resolve().relative_to(PROJ).as_posix()
    if key not in FILES:
        FILES[key] = {'id':f'E{len(FILES)+1:03d}', 'path':key,
                      'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    return FILES[key]


def read(path):
    source(path)
    return json.loads((ROOT / path).read_text(encoding='utf-8-sig'))


def load(path, key=None):
    source(path)
    if key is None:
        return np.load(ROOT/path, allow_pickle=False)
    with np.load(ROOT/path, allow_pickle=False) as z:
        return z[key]


def features(pool):
    # Same visual features and candidate order as verify_gallery_panel.study_design.
    if pool=='orha':
        a = 'orha_photo_gallery_replay_v1/'
        splits = read(a+'design.json')['splits']
        ids = {f'fold-{i}':np.array(f['fine']) for i,f in enumerate(splits,1)}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(ids.values()))), np.arange(64))
        file = 'gallery_external_views_orha_v2/views.npz'
        np.testing.assert_array_equal(load(file,'photo_ids'),np.arange(64))
        feats = (load(a+'dreamsim.npy'),load('orha_dino_base_features_v1/dino_base.npy'),load(file,'clip'))
    else:
        ids = {'official':np.arange(200)}
        a = 'neurodisc_dreamsim_features_v1/'
        source(PROJ/'experiments/visual_eeg_pilot/assets/ViT-H-14_features_test.pt')
        feats = (load(a+'dreamsim/gallery.npz','test'),load(a+'dreamsim_base/gallery.npz','test'),visuals()['test'])
    return ids, feats


def geometry(features, ids):
    # gallery_frontier.percentile_geometry. Percentile over unique image pairs.
    cos, ranks = [], []
    upper = np.triu_indices(len(ids), 1)
    for feat in features:
        v = np.asarray(feat[ids],dtype=np.float64)
        v /= np.linalg.norm(v,axis=1,keepdims=True).clip(1e-9)
        c = v @ v.T
        a = np.zeros_like(c)
        a[upper] = (rankdata(c[upper])-1)/(len(upper[0])-1)
        cos.append(c)
        ranks.append(a+a.T)
    return cos[0], np.stack(ranks)


def gallery(folder,case,ids,prefix=''):
    path = folder+'/'+case['file']
    meta = source(path)
    if meta['sha256']!=case['sha256']:
        raise ValueError('Gallery failed checksum: '+path)
    with np.load(ROOT/path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['candidate_ids'], ids)
        mix = 0. if prefix else float(z['uniform_mass'])
        return (z[prefix+'groups'], z[prefix+'probabilities'], z[prefix+'target_weights'], mix, meta['id'])


def check(a,b):
    np.testing.assert_allclose(a,b,atol=2e-10,rtol=0)


def replay(k,ids,cos,ranks,gallery_data,metrics,policy):
    """Replay centrality and all three difficulty vectors for one fixed pool/fold."""
    g,p,a,u,ident = gallery_data
    n = len(cos)
    assert g.shape == a.shape == (len(p), k) and np.all(np.diff(g,axis=1)>0)
    assert np.all(p>=0) and np.all(a>=0) and 0<=u<=1
    check(p.sum()+u, 1.)
    check(a.sum(axis=1), 1.)
    if policy == TH:
        s = cos.copy()
        np.fill_diagonal(s,-np.inf)
        nn = np.argsort(-s,axis=1,kind='stable')[:,:k-1]
        np.testing.assert_array_equal(g, np.sort(np.c_[np.arange(n),nn],axis=1))
        np.testing.assert_array_equal(a, g==np.arange(n)[:,None])
        check(p,1/n)
    else:
        check(a, 1/k)
    # Fractional credit for exact ties, as in gallery_protocols.score_protocol.
    # For a purely uniform component the target is conditionally uniform;
    # every gallery-only rule scores exactly 1/k on this mass.
    sub = cos[g[:,:,None],g[:,None,:]]
    scores = (sub.sum(axis=2)-np.diagonal(sub,axis1=1,axis2=2))/(k-1)
    win = scores == scores.max(axis=1,keepdims=True)
    pc = float(p @ ((win*a).sum(axis=1)/win.sum(axis=1)) + u/k)
    if policy != TH:
        check(pc,1/k)
    # Target and distractor role mass, including analytic uniform galleries.
    joint = u*(k-1)/(n*(n-1))*(1-np.eye(n))
    for i in range(k):
        for j in range(k):
            if i!=j:
                np.add.at(joint,(g[:,i],g[:,j]),p*a[:,i])
    target = joint.sum(axis=1)/(k-1)
    check(target,1/n)
    exposure = joint / target[:,None]
    h = (exposure[None]*ranks).sum(axis=2)/(k-1)
    for j,space in enumerate(SPACES):
        check(h[j], metrics['target_hardness_by_space'][space])
    check(h.min(),metrics['worst_target_hardness'])
    check(np.ptp(h,axis=1).max(),metrics['difficulty_gap'])
    tail = .1*n
    etg = (h.mean(axis=1) - np.sort(h,axis=1) @ np.clip(tail-np.arange(n),0,1)/tail).max()
    # Reconstruct mean within-gallery similarity, including the uniform part.
    sim = min(p @ (r[g[:,:,None],g[:,None,:]].sum(axis=(1,2))/(k*(k-1))) + .5*u for r in ranks)
    check(sim,metrics['robust_mean_similarity'])
    # Prior after merging identical galleries. Conditional balance is exact
    # under both balanced designs, including mixtures with uniform N-way.
    if policy==TH:
        mat, inv = np.unique(g,axis=0,return_inverse=True)
        masses = np.zeros(mat.shape)
        np.add.at(masses, inv.reshape(-1), p[:,None]*a)
        bayes = masses.max(axis=1).sum()
    else:
        bayes = 1/k
    check(bayes-1/k, metrics['leakage'])
    assert pc<=bayes+1e-10
    j,i = np.unravel_index(h.argmin(),h.shape)
    return dict(centrality_pct=100*pc,h_min=float(h.min()),ETG=float(etg),
                limiting_space=SPACES[j],local_index=int(i),candidate=int(ids[i]),uniform_mass=u,gallery_source=ident)


def cases(pool,k):
    if k==4:
        chosen = 'gallery_four_spread_orha_v1' if pool=='orha' else 'gallery_four_spread_v1'
    else:
        chosen = 'gallery_tail_external_'+pool+'_8'
    th_dir = 'gallery_frontier_orha_v2' if pool=='orha' else 'gallery_frontier_things_v5'
    th_geo = ('gallery_coverage_orha_v1' if pool=='orha' else
              ('gallery_coverage_things_priced_4' if k==4 else 'gallery_coverage_shared_8_v2'))
    th_case = {c['task']:c for c in read(th_dir+'/design.json')['cases'].values() if c['width']==k}
    cm_case = {c['task']:c for c in read(chosen+'/design.json')['cases'] if c['width']==k}
    th_metric = {c['task']:c['metrics'][TH] for c in read(th_geo+'/design.json')['cases'] if c['width']==k}
    return chosen,th_dir,th_geo,cm_case,th_case,th_metric


def get_budget(study,k,method,trace):
    f4=f'gallery_four_budget_final_v1/{study}.json'
    f8=f'gallery_tail_budget_{study}_v2/results.json'
    four,eight=read(f4),read(f8)
    count=41 if study=='orha' else 10
    assert four['study']==eight['study']==study
    assert four['budget']==[4,8] and four['participants']==count and eight['primary_budget']=='4x8'
    assert eight['packets']==2*count*(4 if study=='orha' else 1)
    a4=four['scores'][method]
    a8=eight['scores']['8'][method]
    assert set(a4['models'])==set(a8['models']) and len(a4['models'])==8
    # The four-way CM gallery in the older combined file is superseded.
    # Compare both baseline archives and only use the final four-way record.
    if method!=CM:
        check(a4['full']['ordinary'],eight['comparison']['4'][method]['bee'])
    data={}
    for model in a8['models']:
        s4,s8=a4['models'][model],a8['models'][model]
        assert s8['clean']['participants']==count
        check(np.sqrt(sum(s4['ordinary_variance'])),s4['ordinary'])
        if method!=CM:
            check(s4['ordinary'],eight['scores']['4'][method]['models'][model]['bee']['4x8'])
        data[model]=s4['ordinary'] if k==4 else s8['bee']['4x8']
    avg=float(np.mean(list(data.values())))
    check(avg,a4['full']['ordinary'] if k==4 else a8['bee']['4x8'])
    if k==8:
        check(avg,eight['comparison']['8'][method]['bee'])
    largest=max(data,key=data.get)
    for model,err in data.items():
        trace.append(dict(cohort=STUDIES[study],K=k,protocol=METHODS[method],participants=count,model=model,
                          BEE_pp=100*err,is_max=(err==data[largest]),source=source(f4 if k==4 else f8)['id']))
    return 100*avg,100*data[largest],largest


def write_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    rows,folds,models,latex=[],[],[],[]
    bank={pool:features(pool) for pool in ('things','orha')}
    for k in (4,8):
        for study,cohort in STUDIES.items():
            pool='orha' if study=='orha' else 'things'
            candidates,feats=bank[pool]
            chosen,td,tg,cm,th,tm=cases(pool,k)
            uni_file=f'gallery_external_uniform_v1/{study}.json'
            uni=read(uni_file)['geometry']
            assert set(candidates)==set(cm)==set(th)==set(uni)==set(tm)
            details={m:[] for m in METHODS}
            for task,ids in candidates.items():
                cos,ranks=geometry(feats,ids)
                assert len(ids)==(16 if pool=='orha' else 200)
                inputs={
                    UNI:(uni[task][str(k)], (np.empty((0,k),int),np.empty(0),np.empty((0,k)),1.,'analytic'),uni_file),
                    TH:(tm[task], gallery(td,th[task],ids,'Target-Hard_'),tg+'/design.json'),
                    CM:(cm[task]['metrics'],gallery(chosen,cm[task],ids),chosen+'/design.json')
                }
                for method,(geom,draw,locator) in inputs.items():
                    calc=replay(k,ids,cos,ranks,draw,geom,method)
                    folds.append(dict(cohort=cohort,K=k,protocol=METHODS[method],task=task,
                                      geometry_source=source(locator)['id'],**calc))
                    details[method].append({**geom,**calc})
            for method,label in METHODS.items():
                # First compute minima and accuracies within the pool, then average folds.
                ds=details[method]
                def avg(key):
                    return float(np.mean([d[key] for d in ds]))
                b,bmax,which=get_budget(study,k,method,models)
                r=dict(K=k,cohort=cohort,protocol=label.replace('$',''),L_pp=100*avg('leakage'),
                       centrality_pct=avg('centrality_pct'),bias_pct=100*avg('frequency_bias'),
                       coverage_pct=100*avg('hard_coverage'),S=avg('robust_mean_similarity'),
                       D=avg('difficulty_gap'),ETG=avg('ETG'),Hmin=avg('h_min'),BEE_pp=b,
                       Bmax_pp=bmax,max_model=which)
                rows.append(r)
                cells=[str(k),cohort,label]+[f'{r[key]:.{nd}f}' for key,nd in (
                    ('L_pp',2),('centrality_pct',2),('bias_pct',2),('coverage_pct',2),
                    ('S',5),('D',5),('ETG',5),('Hmin',4),('BEE_pp',3),('Bmax_pp',3))]
                if latex and method==UNI:
                    latex.append(r'\midrule' if study=='things' else r'\addlinespace[2pt]')
                latex.append(' & '.join(cells)+r' \\')
    assert len(rows)==18 and len(folds)==36 and len(models)==144
    for key in ('L_pp','centrality_pct','bias_pct','coverage_pct','S','D','ETG','Hmin'):
        for a,b in [(0,3),(9,12)]:
            check([x[key] for x in rows[a:a+3]],[x[key] for x in rows[b:b+3]])
    write_csv(out/'table7.csv',rows)
    write_csv(out/'folds.csv',folds)
    write_csv(out/'model_errors.csv',models)
    (out/'framework.tex').write_text('\n'.join(latex+[r'\bottomrule','']),encoding='utf8')
    (out/'sources.json').write_text(json.dumps(list(FILES.values()),indent=2)+'\n',encoding='utf8')
    print('Checked all 18 settings, 36 fold rows, 144 model-level errors.')
    print('\n'.join(latex))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    main(ap.parse_args().out)

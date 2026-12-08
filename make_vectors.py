"""Offline HW4. Run python make_vectors.py [--validate]."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'
import argparse,re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent
C=pd.read_csv(ROOT/'data/companies.csv'); M=pd.read_csv(ROOT/'data/manager_info.csv'); H=pd.read_csv(ROOT/'data/holdings.csv'); F=pd.read_csv(ROOT/'data/filings.csv')
PATTERNS=[r'pharm|therapeut|medic|bioscien|biomed|health|dental|imaging|biotech',r'bank|banc|financ|insurance|wealth|capital',r'energy|oil|gas|mining|metal|silver|earths',r'aerospace|defense|space|aviation',r'technolog|software|systems|micro|semiconductor|mobile|blockchain',r'logistic|transport|infrastructure|industrial',r'coffee|food|retail|restaurant|consumer']
NAMES=C.company_name.str.lower().map(lambda s:re.sub(r'\b(inc|corp|corporation|company|co|limited|ltd|plc|llc|holdings|holding|group|partners|nv)\b',' ',s).strip() or 'unknown').tolist()
GROUPS=np.array([[bool(re.search(p,t)) for p in PATTERNS] for t in NAMES],float)
BASELINE=(.6,.35,15,.85,2.,'ipo',0.)
# Adaptive prior: concentration before observed IPOs, observed IPO appetite thereafter.
PARAMS=(.6,0.,15,3.,2.,'adaptive',0.)
def matrix(h):
    return h.pivot_table(index='manager_id',columns='stock_id',values='value_usd',aggfunc='sum',fill_value=0).reindex(index=M.manager_id,columns=C.stock_id,fill_value=0).to_numpy(float)
def build(cutoff,params=PARAMS):
    decay,damp,k,alpha,shrink,prior_mode,ridge=params[:7]
    stock_alpha=params[7] if len(params)>7 else alpha
    h=H[H.filing_date<=cutoff]; f=F[F.filing_date<=cutoff]; qs=sorted(f.quarter_end.unique())
    recent=np.zeros((len(M),len(C))); exp=np.zeros((len(M),1)); latest=np.zeros_like(recent)
    for t,q in enumerate(qs):
        a=matrix(h[h.quarter_end==q]); active=M.manager_id.isin(f.loc[f.quarter_end==q,'manager_id']).to_numpy(); w=decay**(len(qs)-1-t)
        share=a/np.maximum(a.sum(axis=1,keepdims=True),1)
        recent+=w*((a>0)*(.8+.2*np.sqrt(share/np.maximum(share.max(axis=1,keepdims=True),1e-12))))
        exp+=w*active[:,None]; latest[active]=a[active]
    recent/=np.maximum(exp,1e-12); known=recent.sum(0)>0
    A=normalize(recent[:,known]/np.maximum((recent[:,known]>0).sum(0),1)**damp)
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    signs=np.sign(vt[np.arange(len(vt)),np.abs(vt).argmax(1)]); signs[signs==0]=1
    u*=signs; vt*=signs[:,None]
    U=normalize(u[:,:k]*np.sqrt(s[:k])); V=normalize(vt[:k].T*np.sqrt(s[:k]))
    ipo=C.listing_date.notna().to_numpy()&known
    breadth=np.log1p((recent>0).sum(1)); breadth/=max(breadth.max(),1e-12)
    p=np.log1p(recent[:,ipo].sum(1)); p/=max(p.max(),1e-12)
    concentration=((latest/np.maximum(latest.sum(1,keepdims=True),1))**2).sum(1)
    concentration=pd.Series(concentration).rank(pct=True).to_numpy()
    if prior_mode=='concentration': p=concentration
    elif prior_mode=='adaptive': p=.8*p+.2*concentration if ipo.any() else concentration
    elif prior_mode=='inverse': p=1-breadth
    elif prior_mode=='breadth' or not ipo.any(): p=breadth
    elif prior_mode=='mix': p=.5*p+.5*breadth
    X=TfidfVectorizer(analyzer='char',ngram_range=(2,4),sublinear_tf=True).fit([NAMES[i] for i in np.where(known)[0]])
    Z=X.transform(NAMES); sim=(Z@Z[known].T).toarray()+.8*(GROUPS@GROUPS[known].T)
    base=V[ipo[known]].mean(0) if ipo.any() else V.mean(0)
    stocks=np.zeros((len(C),k)); stocks[known]=V
    if ridge:
        K=sim[known]**2; coef=np.linalg.solve(K+ridge*np.eye(len(K)),V-base)
    for i in np.where(~known)[0]:
        weights=sim[i]**2
        pred=base+weights@coef if ridge else (weights@V+shrink*base)/max(weights.sum()+shrink,1e-12)
        stocks[i]=normalize(pred.reshape(1,-1))[0] if np.linalg.norm(pred)>1e-12 else base
    if k==16: return normalize(stocks),normalize(U),latest
    # Any unused dimensions are zero padded; k=15 and k=16 use all dimensions.
    stocks=np.column_stack([stocks,np.where(C.listing_date.notna(),stock_alpha,.08),np.zeros((len(C),15-k))]); managers=np.column_stack([U,alpha*p,np.zeros((len(M),15-k))])
    return normalize(stocks),normalize(managers),latest

def evaluate(cutoff,outcome,params):
    stocks,managers,latest=build(cutoff,params); scores=managers@stocks.T
    actual=matrix(H[H.quarter_end==outcome])>0; active=M.manager_id.isin(F.loc[F.quarter_end==outcome,'manager_id']).to_numpy()
    candidates=(C.listing_date>cutoff)&(C.listing_date<=outcome)
    auc=[]; eligible=[]; pair=[]; vals=[]
    for j in np.where(candidates)[0]:
        y=actual[active,j]
        if 3<=y.sum()<len(y): eligible.append(j); auc.append(roc_auc_score(y,scores[active,j]))
    for k,a in enumerate(eligible):
        for b in eligible[k+1:]:
            i=active&actual[:,a]&~actual[:,b]; j=active&actual[:,b]&~actual[:,a]
            if i.any() and j.any():
                d=scores[:,a]-scores[:,b]; diff=d[i,None]-d[None,j]; pair.append(np.mean(diff>0)+.5*np.mean(diff==0))
    tradable=(C.listing_date.isna()|(C.listing_date<=cutoff)).to_numpy(); pop=(latest>0).sum(0); new=(actual&~(latest>0)).sum(0); valid=tradable&(new>=3)
    bins=pd.Series(pop[valid]).rank(method='first',pct=True).to_numpy(); idx=np.where(valid)[0]
    for i in np.where(active)[0]:
        per=[]
        for g in range(4):
            js=idx[(bins>g/4)&(bins<=(g+1)/4)]; js=js[latest[i,js]==0]; y=actual[i,js]
            if len(js)>=3 and 0<y.sum()<len(js): per.append(roc_auc_score(y,scores[i,js]))
        if per: vals.append(np.mean(per))
    return [float(np.mean(x)) if x else float('nan') for x in (auc,pair,vals)],[len(auc),len(pair),len(vals)]
SPLITS=[('2025-08-20','2025-09-30'),('2025-09-01','2025-09-30'),('2025-10-01','2025-12-31'),('2025-11-20','2025-12-31')]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--validate',action='store_true'); args=p.parse_args()
    if args.validate:
        for name, config in [('baseline', BASELINE), ('final', PARAMS), ('16 SVD / weighted neighbors', (.6,0.,16,0.,2.,'adaptive',0.)), ('16 SVD / kernel ridge', (.6,0.,16,0.,2.,'adaptive',1.)), ('kernel ridge', (.6,0.,15,3.,2.,'adaptive',1.)), ('less shrinkage', (.6,0.,15,3.,.15,'adaptive',0.)), ('concentration only', (.6,0.,15,3.,2.,'concentration',1.))]:
            for c,q in SPLITS: print(name,c,evaluate(c,q,config))
    stocks,managers,_=build('2026-03-02')
    for arr,ids,col,file in [(stocks,C.stock_id,'stock_id','stocks.csv'),(managers,M.manager_id,'manager_id','managers.csv')]:
        df=pd.DataFrame(arr,columns=[f'd{i}' for i in range(1,17)]); df.insert(0,col,ids); df.to_csv(ROOT/file,index=False,float_format='%.10f')
if __name__=='__main__': main()

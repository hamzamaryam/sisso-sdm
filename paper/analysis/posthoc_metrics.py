"""Post-hoc metrics used in tab:tech and tab:diagnostics.
Run from the repository root after the full run:  python paper/analysis/posthoc_metrics.py
Needs runs/<target>/models/*.dat and runs/<target>/data.csv (data.csv is written by run_sisso_sdm_v2.py)."""
import pandas as pd, numpy as np, re
T={'IL':('I_L_ref',False),'Io':('I_o_ref',True),'n':('n',False),'Rs':('R_s',False),'Rsh':('R_sh_ref',True)}
def rd(t,s,k):
    x=pd.read_csv(f'runs/{t}/models/{s}_dim_{k}_model_0.dat',comment='#',header=None,skipinitialspace=True)
    return pd.DataFrame({'y':x[1].values,'e':x[2].values},index=x[0].astype(str).str.strip())
def r2(y,e): return 1-((y-e)**2).sum()/((y-y.mean())**2).sum()
for t in T:
    dc=pd.read_csv(f'runs/{t}/data.csv',index_col=0); dc.index=dc.index.astype(str)
    tech=dc[['Technology_Mono_c_Si','Technology_Multi_c_Si','Technology_Thin_Film']].idxmax(axis=1).str.replace('Technology_','')
    for k in [1,2,3]:
        te=rd(t,'test',k); tr=rd(t,'train',k)
        hdr=open(f'runs/{t}/models/test_dim_{k}_model_0.dat').readline()
        maxae=abs(te.y-te.e).max()
        line=f'{t} d{k} R2={r2(te.y,te.e):.4f} gap(trR2-teR2)={r2(tr.y,tr.e)-r2(te.y,te.e):+.4f} maxAE={maxae:.4g}'
        if k==3:
            if t in('IL','n','Rs'):
                mape=np.mean(abs(te.y-te.e)/abs(te.y))*100; line+=f' MAPE={mape:.2f}%'
            else:
                fac=10**abs(te.y-te.e); line+=f' median factor err={np.median(fac):.3f} p90={np.quantile(fac,.9):.3f} within2x={np.mean(fac<2)*100:.1f}%'
            g=tech.reindex(te.index)
            line+=' | '+' '.join(f'{c}:n={int((g==c).sum())},R2={r2(te.y[g==c],te.e[g==c]):.3f}' for c in ['Mono_c_Si','Multi_c_Si','Thin_Film'] if (g==c).sum()>2)
        print(line)
print(tech.value_counts())

# ---- diagnostics (tab:diagnostics)
def rd(t,s,k):
    x=pd.read_csv(f'runs/{t}/models/{s}_dim_{k}_model_0.dat',comment='#',header=None,skipinitialspace=True)
    return pd.DataFrame({'y':x[1].values,'e':x[2].values},index=x[0].astype(str).str.strip())
def cod(y,e): return 1-((y-e)**2).sum()/((y-y.mean())**2).sum()
D={t:pd.read_csv(f'runs/{t}/data.csv',index_col=0) for t in ['IL','Io','n','Rs','Rsh']}
for t in D: D[t].index=D[t].index.astype(str)
X=D['IL']; te=rd('IL','test',3); x=X.loc[te.index]
print('IL=Isc baseline: R2',cod(te.y,x.I_sc_ref),'RMSE',np.sqrt(((te.y-x.I_sc_ref)**2).mean()),'MAPE',np.mean(abs(te.y-x.I_sc_ref)/te.y)*100)
print('IL/Isc stats', (te.y/x.I_sc_ref).describe()[['mean','min','max']].to_dict())
# n constant baseline & std
te=rd('n','test',3); print('n test std',te.y.std(),'mean',te.y.mean(), 'n<0.8 or >2 count',((te.y<0.8)|(te.y>2)).sum())
big=abs(te.y-te.e).sort_values(ascending=False).head(5); print('n largest errs', [(i[:35],round(te.y[i],3),round(te.e[i],3)) for i in big.index])
# Rs
te=rd('Rs','test',3); x=D['Rs'].loc[te.index]
tech=x[['Technology_Mono_c_Si','Technology_Multi_c_Si','Technology_Thin_Film']].idxmax(axis=1)
for c in tech.unique():
    m=tech==c; print('Rs',c,'MAPE',np.mean(abs(te.y[m]-te.e[m])/te.y[m])*100,'RMSE',np.sqrt(((te.y[m]-te.e[m])**2).mean()),'median Rs',te.y[m].median(),'std',te.y[m].std())
print('Rs neg predictions',(te.e<=0).sum(), 'Rs test range',te.y.min(),te.y.max())
print('Rs 1D R2 within', {c:round(cod(rd('Rs','test',1).y[tech==c],rd('Rs','test',1).e[tech==c]),3) for c in tech.unique()})
# Rsh error vs magnitude
te=rd('Rsh','test',3); r=te.e-te.y
q=pd.qcut(te.y,4,labels=False)
print('Rsh mean residual by target quartile',r.groupby(q).mean().round(3).to_dict(),'| std by q',r.groupby(q).std().round(3).to_dict())
print('Rsh pred std / true std',te.e.std()/te.y.std())
x=D['Rsh'].loc[te.index]; print('corr y vs Lambda',np.corrcoef(te.y,x.log10_one_m_Imp_Isc)[0,1],'corr y vs log10 Rsh_proxy', np.corrcoef(te.y,np.log10(x.Rsh_proxy*x.I_sc_ref/x.V_oc_ref))[0,1])
# Io
te=rd('Io','test',3); x=D['Io'].loc[te.index]; tech=x[['Technology_Mono_c_Si','Technology_Multi_c_Si','Technology_Thin_Film']].idxmax(axis=1)
for c in tech.unique():
    m=tech==c; print('Io',c,'RMSE',np.sqrt(((te.y[m]-te.e[m])**2).mean()),'median factor',np.median(10**abs(te.y[m]-te.e[m])),'std y',te.y[m].std(), 'mean y', te.y[m].mean())
print('Io range test',te.y.min(),te.y.max())
# n vs Io error correlation (compensation)
ten=rd('n','test',3); teo=rd('Io','test',3); i=ten.index.intersection(teo.index)
print('corr(n err, log Io err)',np.corrcoef((ten.e-ten.y)[i],(teo.e-teo.y)[i])[0,1], 'corr true n vs logIo',np.corrcoef(ten.y[i],teo.y[i])[0,1])

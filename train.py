# %% [markdown]
# # FurFund: which pets are likely to still be waiting after 100 days?
# Shelters can use this to decide which profiles to put in front of sponsors first.
# The data records adoption speed, **not donations**. Nothing here predicts money raised.
# Add the *PetFinder.my Adoption Prediction* data to the notebook, then Run All.

# %%
import glob, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

found = [p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'adoption' in p.lower()]
SYNTHETIC = not found
if SYNTHETIC:
    print('WARNING: real data not found. Using random practice data; results mean nothing.')
    r = np.random.default_rng(0); n = 3000
    pick = lambda *v: r.choice(v, n)
    df = pd.DataFrame(dict(Type=pick(1,2), Age=r.integers(1,120,n), Breed1=pick(307,265,109), Breed2=pick(0,0,307),
        Gender=pick(1,2,3), MaturitySize=pick(1,2,3,4), FurLength=pick(1,2,3), Vaccinated=pick(1,2,3),
        Dewormed=pick(1,2,3), Sterilized=pick(1,2,3), Health=pick(1,1,1,2,3), Quantity=r.integers(1,6,n),
        Fee=pick(0,0,50,100), PhotoAmt=r.integers(0,10,n), VideoAmt=pick(0,0,1), Name=pick('Milo',''),
        Description=['x'*int(k) for k in r.integers(0,900,n)], RescuerID=r.integers(0,500,n).astype(str)))
    z = .02*df.Age - .2*df.PhotoAmt + .4*(df.Sterilized==2) - .5
    df['AdoptionSpeed'] = np.where(r.random(n) < 1/(1+np.exp(-z)), 4, 2)
else:
    df = pd.read_csv(found[0])

# %% [markdown]
# ## Features
# Only things a rescuer can type into a form. The website computes exactly the same ones.

# %%
def features(d):
    name = d.Name.fillna('').str.strip().str.lower()
    return pd.DataFrame(dict(
        dog=(d.Type==1), log_age=np.log1p(d.Age), mixed=(d.Breed1==307)|(d.Breed2>0),
        female=(d.Gender==2), group=(d.Gender==3), size=d.MaturitySize, fur=d.FurLength,
        vaccinated=(d.Vaccinated==1), dewormed=(d.Dewormed==1), sterilized=(d.Sterilized==1),
        health=d.Health, log_quantity=np.log1p(d.Quantity), free=(d.Fee==0),
        photos=d.PhotoAmt.clip(0,10), video=(d.VideoAmt>0),
        named=~name.isin(['','no name','unnamed']),
        log_desc=np.log1p(d.Description.fillna('').str.strip().str.len()))).astype(float)

X, y = features(df), (df.AdoptionSpeed==4).astype(int).to_numpy()
print(len(X), 'pets; share still waiting after 100 days:', round(y.mean(),3))

# %% [markdown]
# ## Validation
# Folds are grouped by rescuer, so the model is always scored on rescuers it has never seen.

# %%
oof = {k: np.zeros(len(X)) for k in ['base rate','logistic (shipped)','gradient boosting']}
for tr, te in GroupKFold(5).split(X, y, df.RescuerID):
    oof['base rate'][te] = y[tr].mean()
    s = StandardScaler().fit(X.iloc[tr])
    m = LogisticRegression(max_iter=2000).fit(s.transform(X.iloc[tr]), y[tr])
    oof['logistic (shipped)'][te] = m.predict_proba(s.transform(X.iloc[te]))[:,1]
    g = HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, random_state=0).fit(X.iloc[tr], y[tr])
    oof['gradient boosting'][te] = g.predict_proba(X.iloc[te])[:,1]
results = pd.DataFrame({k: dict(AUC=roc_auc_score(y,p), Brier=brier_score_loss(y,p)) for k,p in oof.items()}).T
print(results.round(4))

# %% [markdown]
# ## Error analysis
# Calibration, then performance for dogs and cats separately.
# The top fifth matters most: those are the pets the site would feature.

# %%
p = oof['logistic (shipped)']
bins = pd.qcut(p, 5, labels=False, duplicates='drop')
print(pd.DataFrame(dict(bin=bins, predicted=p, actual=y)).groupby('bin').mean().round(3))
for label, v in [('dogs',1),('cats',0)]:
    k = X.dog.to_numpy()==v
    print(label, 'AUC', round(roc_auc_score(y[k],p[k]),3))
top = p >= np.quantile(p,.8)
print('Top fifth: still waiting', round(y[top].mean(),3), 'vs overall', round(y.mean(),3))

# %% [markdown]
# ## Export for the website
# Download `model.json` from the notebook output and replace the one in `site/`.
# Coefficients are associations, not causes.

# %%
s = StandardScaler().fit(X); m = LogisticRegression(max_iter=2000).fit(s.transform(X), y)
sample = X.sample(20, random_state=1)
model = dict(synthetic=bool(SYNTHETIC), n=len(X), base_rate=float(y.mean()),
    auc=float(results.loc['logistic (shipped)','AUC']), features=list(X.columns),
    mean=s.mean_.tolist(), scale=s.scale_.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]),
    threshold=float(np.quantile(p,.8)),
    checks=[dict(x=row.tolist(), p=float(q)) for row,q in zip(sample.to_numpy(), m.predict_proba(s.transform(sample))[:,1])])
json.dump(model, open('model.json','w'))
print('saved model.json')


import pandas as pd
from models import (load_data, train_xgb, predict_xgb, train_mlp, predict_mlp, score, SHOW)

data = load_data()
rows = []
for src, tgt in [('ToN', 'UNSW'), ('UNSW', 'ToN')]:
    Xs, ys = data[src]         
    Xt, yt = data[tgt]        
    setting = f'{src} -> {tgt}'

    rows.append(dict(setting=setting, model='XGBoost', **score(yt, predict_xgb(train_xgb(Xs, ys), Xt))))
    rows.append(dict(setting=setting, model='MLP', **score(yt, predict_mlp(train_mlp(Xs, ys), Xt))))
    print(setting, 'done')

df = pd.DataFrame(rows)
print(df[SHOW].to_string(index=False))
df.to_csv('cross_dataset_results.csv', index=False)

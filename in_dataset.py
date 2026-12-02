import pandas as pd
from sklearn.model_selection import train_test_split
from models import (load_data, train_xgb, predict_xgb, train_mlp, predict_mlp, score, SHOW)

data = load_data()
rows = []
for name, (X, y) in data.items():

    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    setting = f'{name} -> {name}'

    rows.append(dict(setting=setting, model='XGBoost', **score(yb, predict_xgb(train_xgb(Xa, ya), Xb))))
    rows.append(dict(setting=setting, model='MLP', **score(yb, predict_mlp(train_mlp(Xa, ya), Xb))))
    print(setting, 'done')

df = pd.DataFrame(rows)
print(df[SHOW].to_string(index=False))
df.to_csv('in_dataset_results.csv', index=False)

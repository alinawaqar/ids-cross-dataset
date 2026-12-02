
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

NUM = ['duration', 'src_bytes', 'dst_bytes', 'src_pkts', 'dst_pkts']
PROTOS = ['tcp', 'udp', 'icmp', 'other']
SERVICES = ['none', 'dns', 'http', 'ftp', 'ssl', 'other']

# 1) load 
df = pd.concat([pd.read_csv('UNSW_NB15_training-set.csv'),
                pd.read_csv('UNSW_NB15_testing-set.csv')], ignore_index=True)
df = df.rename(columns={'dur': 'duration', 'sbytes': 'src_bytes', 'dbytes': 'dst_bytes',
                        'spkts': 'src_pkts', 'dpkts': 'dst_pkts'})
print('loaded', df.shape)

# 2) build shared features
X = df[NUM].copy().clip(lower=0)
X['bytes_per_pkt'] = (X.src_bytes + X.dst_bytes) / (X.src_pkts + X.dst_pkts).clip(lower=1)
proto = df['proto'].str.lower()
proto = proto.where(proto.isin(PROTOS[:3]), 'other')
svc = df['service'].str.lower().replace({'-': 'none', 'ftp-data': 'ftp'})
svc = svc.where(svc.isin(SERVICES[:-1]), 'other')
for v in PROTOS:   X['proto_' + v] = (proto == v).astype('float32')
for v in SERVICES: X['svc_' + v] = (svc == v).astype('float32')
y = df['label'].values.astype('float32')          # 0 = normal, 1 = attack

# 3) remove duplicate
keep = ~X.duplicated().values
X, y = X[keep], y[keep]
print('after removing duplicates', X.shape)

# 4) log-transform big-number columns, then standardise 
big = NUM + ['bytes_per_pkt']
X = X.copy(); X[big] = np.log1p(X[big])
feature_names = list(X.columns)
X = StandardScaler().fit_transform(X).astype('float32')

np.savez_compressed('unsw_partition.npz', X=X, y=y, features=np.array(feature_names))
print('saved unsw_partition.npz  X', X.shape, ' attack rate', round(float(y.mean()), 3))

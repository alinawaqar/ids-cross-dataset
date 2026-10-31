import glob, os, zipfile, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))   
N_MAX = 200_000                                     
NUM = ['duration', 'src_bytes', 'dst_bytes', 'src_pkts', 'dst_pkts']
PROTOS = ['tcp', 'udp', 'icmp', 'other']
SERVICES = ['none', 'dns', 'http', 'ftp', 'ssl', 'other']

csvs = [f for f in glob.glob(os.path.join(HERE, '*.csv'))
        if 'train_test_network' in os.path.basename(f).lower()]
zips = glob.glob(os.path.join(HERE, '*[Tt]rain_[Tt]est_[Nn]etwork*.zip'))
if csvs:
    print('reading', csvs[0])
    df = pd.read_csv(csvs[0], low_memory=False)
elif zips:
    print('reading', zips[0])
    with zipfile.ZipFile(zips[0]) as z:
        member = [n for n in z.namelist() if n.lower().endswith('train_test_network.csv')][0]
        df = pd.read_csv(z.open(member), low_memory=False)
else:
    raise SystemExit('Could not find train_test_network.csv (or its zip) next to clean_toniot.py')
print('loaded', df.shape)

X = df[NUM].copy().clip(lower=0)
X['bytes_per_pkt'] = (X.src_bytes + X.dst_bytes) / (X.src_pkts + X.dst_pkts).clip(lower=1)
proto = df['proto'].str.lower()
proto = proto.where(proto.isin(PROTOS[:3]), 'other')
svc = df['service'].str.lower().replace({'-': 'none', 'ftp-data': 'ftp'})
svc = svc.where(svc.isin(SERVICES[:-1]), 'other')
for v in PROTOS:   X['proto_' + v] = (proto == v).astype('float32')
for v in SERVICES: X['svc_' + v] = (svc == v).astype('float32')
y = df['label'].values.astype('float32')          

keep = ~X.duplicated().values
X, y = X[keep], y[keep]
print('after removing duplicates', X.shape)

if len(X) > N_MAX:
    idx = np.random.RandomState(0).choice(len(X), N_MAX, replace=False)
    X, y = X.iloc[idx], y[idx]

big = NUM + ['bytes_per_pkt']
X = X.copy(); X[big] = np.log1p(X[big])
feature_names = list(X.columns)
X = StandardScaler().fit_transform(X).astype('float32')

np.savez_compressed(os.path.join(HERE, 'toniot.npz'), X=X, y=y, features=np.array(feature_names))
print('saved toniot.npz  X', X.shape, ' attack rate', round(float(y.mean()), 3))
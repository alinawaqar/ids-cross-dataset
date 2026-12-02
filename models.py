import numpy as np, torch, torch.nn as nn
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    average_precision_score, roc_auc_score, confusion_matrix
)
from xgboost import XGBClassifier
bce = nn.functional.binary_cross_entropy_with_logits   
def set_seed(seed=0):
    """Make runs repeatable. Same seed -> same results."""
    torch.manual_seed(seed); np.random.seed(seed)

def load_data(ton='toniot.npz', unsw='unsw.npz'):
    """Load the two cleaned datasets. Returns {'ToN': (X, y), 'UNSW': (X, y)}."""
    a, b = np.load(ton), np.load(unsw)
    return {'ToN': (a['X'], a['y']), 'UNSW': (b['X'], b['y'])}

#BASELINE 1: XGBoost 
def train_xgb(Xs, ys, seed=0):
    """XGBoost builds many small decision trees. No neural network involved."""
    return XGBClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xs, ys)

def predict_xgb(m, X):
    """Returns the attack probability (0 to 1) for every row."""
    return m.predict_proba(X)[:, 1]

#  MODEL 2: MLP 
class MLP(nn.Module):
    """Multi-layer perceptron: 16 features -> 64 -> 32 -> 1 attack score.
    Every layer is 'fully connected': each number is multiplied by weights and ReLU keeps positives."""
    def __init__(s, d, h=64):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                              nn.Linear(h, h // 2), nn.ReLU(),
                              nn.Linear(h // 2, 1))
    def forward(s, x):
        return s.net(x).squeeze(1)          

def train_mlp(Xs, ys, epochs=5, bs=1024, seed=0):
    """Training loop: guess -> measure error -> nudge weights -> repeat."""
    set_seed(seed)
    m = MLP(Xs.shape[1]); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xs, ys = torch.tensor(Xs), torch.tensor(ys)
    for _ in range(epochs):                          
        perm = torch.randperm(len(Xs))               
        for i in range(0, len(Xs), bs):             
            idx = perm[i:i + bs]
            loss = bce(m(Xs[idx]), ys[idx])          
            opt.zero_grad(); loss.backward(); opt.step()  
    return m

def predict_mlp(m, X):
    """Returns the attack probability (0 to 1) for every row."""
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(X))).numpy()


def score(y, p, threshold=0.5):
    """y = true labels (0/1), p = predicted attack probability.
    'Positive' means attack. FPR = share of normal flows wrongly flagged as attacks."""
    y = np.asarray(y).astype(int); pred = (np.asarray(p) > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(macroF1=round(f1_score(y, pred, average='macro'), 3),
                precision=round(precision_score(y, pred, zero_division=0), 3),
                recall=round(recall_score(y, pred, zero_division=0), 3),
                FPR=round(fp / max(fp + tn, 1), 3),
                accuracy=round(accuracy_score(y, pred), 3),
                ROC_AUC=round(roc_auc_score(y, p), 3),
                PR_AUC=round(average_precision_score(y, p), 3),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))

SHOW = [
    'setting', 'model', 'accuracy', 'macroF1',
    'precision', 'recall', 'FPR', 'ROC_AUC', 'PR_AUC'
]
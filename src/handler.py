# src/handler.py ---------------------------------------------------------
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from sklearn import preprocessing

# ----------------------------------------------------------------------
# Helper: train / val split (shuffles must be done outside if you need reproducibility)
def split_data(data, storm_list, train_percent=0.6,
               val_percent=0.2, test_percent=0.2):
    n = len(storm_list)
    n_train = int(n * train_percent)
    n_val   = int(n * val_percent)

    train_ids = storm_list[:n_train]
    val_ids   = storm_list[n_train:n_train + n_val]
    test_ids  = storm_list[n_train + n_val:]

    train_df = data.loc[data['ID'].isin(train_ids)]
    val_df   = data.loc[data['ID'].isin(val_ids)]
    test_df  = data.loc[data['ID'].isin(test_ids)]

    return train_df, val_df, test_df, list(train_ids), list(val_ids), list(test_ids)


# ----------------------------------------------------------------------
# Normalisation helper – **drop‑and‑join** version (no pandas FutureWarning)
class Norm:
    def __init__(self):
        self.scaler = preprocessing.MinMaxScaler()

    def normalize_data(self, df_train, df_val, df_test, fields):
        """
        AI version
        """
        tr = df_train.copy(deep=True)
        va = df_val.copy(deep=True)
        te = df_test.copy(deep=True)

        a = tr[fields].values.astype(np.float32)
        b = va[fields].values.astype(np.float32)
        c = te[fields].values.astype(np.float32)

        a = self.scaler.fit_transform(a)  # find (fit) scaler parameters with the train data
        b = self.scaler.transform(b)      # apply train's parameters to the validation data
        c = self.scaler.transform(c)      # apply train's parameters to the test data 

        # rebuild the predictor block as fresh DataFrames (float32)
        tr_scaled = pd.DataFrame(a, columns=fields, index=tr.index)
        va_scaled = pd.DataFrame(b, columns=fields, index=va.index)
        te_scaled = pd.DataFrame(c, columns=fields, index=te.index)

        tr = tr.drop(columns=fields).join(tr_scaled)
        va = va.drop(columns=fields).join(va_scaled)
        te = te.drop(columns=fields).join(te_scaled)

        # force dtype (purely cosmetic – everything is already float32)
        tr[fields] = tr[fields].astype(np.float32)
        va[fields] = va[fields].astype(np.float32)
        te[fields] = te[fields].astype(np.float32)

        return tr, va, te
    
    def normalize_data_Author(self, df_train, df_val, df_test, fields):
        """
        Author's version
        """
        tr = df_train.copy(deep=True)
        va = df_val.copy(deep=True)
        te = df_test.copy(deep=True)
        
        # # ----- 1) force every predictor column to float32 -------------------------
        # # This explicit castling prevents warnings after filling back to the pandas DataFrame
        # # scaled values that have type of float32.
        # for DF in (tr, va, te):
        #     DF.loc[:, fields] = DF.loc[:, fields].astype(np.float32)

        # a = train_data[fields].values
        # b = val_data[fields].values
        # c = test_data[fields].values
        a = tr[fields].values
        b = va[fields].values
        c = te[fields].values

        a = self.scaler.fit_transform(a)
        b = self.scaler.transform(b)
        c = self.scaler.transform(c)
        
        tr.loc[:, fields] = a
        va.loc[:, fields] = b
        te.loc[:, fields] = c
        return tr, va, te

    def unnormalize(self, data):
        inv = preprocessing.MinMaxScaler()
        inv.min_, inv.scale_ = self.scaler.min_[8:10], self.scaler.scale_[8:10]
        return inv.inverse_transform(data)


# ----------------------------------------------------------------------
# Build the (samples, seq_len, n_features) tensors + target matrices
def get_model_data(storm_ids, data, fields, seq_len=89):
    X_list = []
    Y_list = []

    for sid in storm_ids:
        df_tmp = data.loc[data['ID'] == sid].sort_values('DATETIME')
        df_tmp = df_tmp.reset_index(drop=True)

        # predictor matrix
        X = df_tmp[fields].values.astype(np.float32)   # (timesteps, n_features)
        feature_dim = X.shape[1]

        # target matrix – forward‑shifted LAT/LON
        Y = df_tmp[['LAT', 'LON']].values.astype(np.float32)
        Y_fwd = np.empty_like(Y)
        Y_fwd[:-1] = Y[1:]
        Y_fwd[-1] = [0., 0.]

        # pad / truncate to the fixed length
        if X.shape[0] < seq_len:
            pad_len = seq_len - X.shape[0]
            X = np.vstack([X, np.zeros((pad_len, feature_dim), dtype=np.float32)])
            Y_fwd = np.vstack([Y_fwd, np.zeros((pad_len, 2), dtype=np.float32)])
        else:
            X = X[:seq_len]
            Y_fwd = Y_fwd[:seq_len]

        X_list.append(X)
        Y_list.append(Y_fwd)

    return np.asarray(X_list), np.asarray(Y_list)


# ----------------------------------------------------------------------
# # List of predictor columns (exactly the 55 you used originally)
# fields = [
#     'VMAX','MSLP','TYPE','CD20','COHC','DTL','OAGE','RSST',
#     'U200','U20C','V20C','E000','RHLO','RHMD','RHHI',
#     'PSLV','PSLV1','PSLV2','Z850','D200','REFC','PEFC',
#     'T000','R000','TLAT','TLON','TWAC','G150','G200','G250',
#     'V000','V850','V500','V300','TGRD','TADV','PENC',
#     'SHDC','SDDC','SHGC','DIVC','T150','T200','T250',
#     'SHRD','SHTD','SHRS','SHTS','SHRG','PENV','VMPI',
#     'VMFX','HE05','O500','O700','CFLX'
# ]   # 55 columns (or more if you add one‑hots later) -- AZ: in fact we have 56 features in the list

# Table A.7: Selected Features for Cyclone Track Prediction
fields = [
    'VMAX','MSLP','COHC','OAGE','RSST',
    'U200','U20C','V20C','RHLO','RHMD','RHHI',
    'PSLV','PSLV1','PSLV2','Z850','D200',
    'V850','V500','V300','TGRD','TADV','PENC',
    'SHTD','SHRS','SHTS','SHRG','VMPI',
    'T000','T150','T200','T250',
    'HE05','O500','O700','CFLX'
]   # 35 columns


# ----------------------------------------------------------------------
# LSTM model – many‑to‑one, returns the last hidden state
class LSTM_Model(nn.Module):
    def __init__(self, input_dim: int,
                 hidden_dim: int = 64,
                 num_layers: int = 1,
                 output_dim: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim,
                            num_layers=num_layers,
                            batch_first=True)
        self.fc   = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape → (batch, seq_len, input_dim)
        out, _ = self.lstm(x)          # out: (B, T, hidden)
        last = out[:, -1, :]           # representation at final time step
        return self.fc(last)           # → (B, 2)


# ----------------------------------------------------------------------
# Training / validation / evaluation wrapper
class LSTM_Handler:
    def __init__(self, model: nn.Module,
                 loss_fn,
                 optimizer,
                 scheduler=None,
                 device="cpu"):
        self.model      = model.to(device)
        self.loss_fn    = loss_fn
        self.optimizer  = optimizer
        self.scheduler  = scheduler
        self.device     = device
        self.train_losses = []
        self.val_losses   = []

    # -----------------------------------------------------------------
    def train(self, train_loader, val_loader=None,
              n_epochs: int = 30, print_step: int = 5):
        self.model.train()
        for epoch in range(1, n_epochs + 1):
            epoch_train_loss = 0.0
            batches = 0
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb[:, -1, :].to(self.device)   # target = next lat/lon

                self.optimizer.zero_grad()
                pred = self.model(xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optimizer.step()

                epoch_train_loss += loss.item()
                batches += 1
            epoch_train_loss /= max(batches, 1)
            self.train_losses.append(epoch_train_loss)

            # ----- validation -------------------------------------------------
            if val_loader is not None:
                self.model.eval()
                with torch.no_grad():
                    epoch_val_loss = 0.0
                    val_batches = 0
                    for xb, yb in val_loader:
                        xb = xb.to(self.device)
                        yb = yb[:, -1, :].to(self.device)
                        pred = self.model(xb)
                        loss = self.loss_fn(pred, yb)
                        epoch_val_loss += loss.item()
                        val_batches += 1
                    epoch_val_loss /= max(val_batches, 1)
                    self.val_losses.append(epoch_val_loss)

                if self.scheduler is not None:
                    try:
                        self.scheduler.step(epoch_val_loss)   # Plateau schedulers expect a metric
                    except TypeError:                       # Step‑based schedulers ignore args
                        self.scheduler.step()
                self.model.train()

            if epoch % print_step == 0:
                msg = f"Epoch {epoch:03d} | Train loss: {epoch_train_loss:.5f}"
                if val_loader is not None:
                    msg += f" | Val loss: {self.val_losses[-1]:.5f}"
                print(msg)

    # -----------------------------------------------------------------
    def evaluate(self, test_loader, feed_forward=False):
        self.model.eval()
        all_true, all_pred = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(self.device)
                if not feed_forward:
                    pred = self.model(xb)               # (B, 2)
                    all_pred.append(pred.cpu().numpy())
                    all_true.append(yb[:, -1, :].cpu().numpy())
                else:
                    B, T, _ = xb.shape
                    preds_seq = []
                    for t in range(T):
                        out = self.model(xb[:, :t+1, :])
                        preds_seq.append(out)
                    preds_seq = torch.stack(preds_seq, dim=1)   # (B,T,2)
                    all_pred.append(preds_seq.cpu().numpy())
                    all_true.append(yb.cpu().numpy())

        return np.concatenate(all_true, axis=0), np.concatenate(all_pred, axis=0)

    # -----------------------------------------------------------------
    def plot_losses(self):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        plt.plot(self.train_losses, label="train")
        if self.val_losses:
            plt.plot(self.val_losses, label="val")
        plt.xlabel("epoch")
        plt.ylabel("MSE loss")
        plt.legend()
        plt.title("Training / Validation Loss")

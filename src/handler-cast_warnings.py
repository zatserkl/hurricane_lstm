# ------------------------------------------------------------
# 0️⃣ Imports – you may add more if you need them later
# ------------------------------------------------------------
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn import preprocessing
import matplotlib.pyplot as plt
from geopy.distance import distance, lonlat

#---------------------------------------------------------------

# ------------------------------------------------------------
# 1️⃣ Helper to split the DataFrame by storm ID
# ------------------------------------------------------------
def split_data(data, storm_list, train_percent=0.6,
               val_percent=0.2, test_percent=0.2):
    """Return train/val/test DataFrames *and* the ID lists.
       `storm_list` must already be shuffled if you want a random split.
    """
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

#----------------------------------------------------------------

# # ------------------------------------------------------------
# # 2️⃣ Normalisation helper (keeps the same scaling you used before)
# # ------------------------------------------------------------
# class Norm:
#     """Wraps a sklearn MinMaxScaler so that we can fit on train
#        and transform val / test with *exactly* the same parameters.
#     """
# 
#     def __init__(self):
#         self.scaler = preprocessing.MinMaxScaler()
# 
#     # --------------------------------------------------------
#     #def normalize_data(self, df_train, df_val, df_test, fields):
#     #    """Return three DataFrames where `fields` have been min‑max scaled.
#     #       All other columns (IDs, timestamps, etc.) are left untouched.
#     #    """
#     #    tr = df_train.copy(deep=True)
#     #    va = df_val.copy(deep=True)
#     #    te = df_test.copy(deep=True)
# 
#     #    a = tr[fields].values.astype(np.float32)
#     #    b = va[fields].values.astype(np.float32)
#     #    c = te[fields].values.astype(np.float32)
# 
#     #    # Fit on train, transform the others
#     #    a = self.scaler.fit_transform(a)
#     #    b = self.scaler.transform(b)
#     #    c = self.scaler.transform(c)
# 
#     #    # Write back – force float32 to avoid pandas dtype‑mismatch warnings
#     #    tr.loc[:, fields] = a.astype(np.float32)
#     #    va.loc[:, fields] = b.astype(np.float32)
#     #    te.loc[:, fields] = c.astype(np.float32)
# 
#     #    return tr, va, te
# 
#     # def normalize_data(self, df_train, df_val, df_test, fields):
#     #     """
#     #     Scale only the columns listed in `fields`.  All of those
#     #     columns are explicitly cast to float32 **before** scaling,
#     #     which eliminates the pandas FutureWarning.
#     #     """
#     #     # ----- make shallow copies -------------------------------------------------
#     #     tr = df_train.copy(deep=True)
#     #     va = df_val.copy(deep=True)
#     #     te = df_test.copy(deep=True)
# 
#     #     # ----- 1) force every predictor column to float32 -------------------------
#     #     # This explicit castling prevents warnings after filling back to the pandas DataFrame
#     #     # scaled values that have type of float32.
#     #     for DF in (tr, va, te):
#     #         DF.loc[:, fields] = DF.loc[:, fields].astype(np.float32)
# 
#     #     # ----- 2) pull the raw numpy arrays ---------------------------------------
#     #     a = tr[fields].values          # already float32
#     #     b = va[fields].values
#     #     c = te[fields].values
# 
#     #     # ----- 3) fit / transform -------------------------------------------------
#     #     a = self.scaler.fit_transform(a)
#     #     b = self.scaler.transform(b)
#     #     c = self.scaler.transform(c)
# 
#     #     # ----- 4) write back (still float32, no warning) -------------------------
#     #     tr.loc[:, fields] = a.astype(np.float32)
#     #     va.loc[:, fields] = b.astype(np.float32)
#     #     te.loc[:, fields] = c.astype(np.float32)
# 
#     #     return tr, va, te
# 
#     def normalize_data(self, df_train, df_val, df_test, fields):
#         tr = df_train.copy(deep=True)
#         va = df_val.copy(deep=True)
#         te = df_test.copy(deep=True)
# 
#         a = tr[fields].values.astype(np.float32)
#         b = va[fields].values.astype(np.float32)
#         c = te[fields].values.astype(np.float32)
# 
#         a = self.scaler.fit_transform(a)
#         b = self.scaler.transform(b)
#         c = self.scaler.transform(c)
# 
#         # Replace the original integer columns with the scaled float version
#         tr = tr.drop(columns=fields).join(pd.DataFrame(a, columns=fields))
#         va = va.drop(columns=fields).join(pd.DataFrame(b, columns=fields))
#         te = te.drop(columns=fields).join(pd.DataFrame(c, columns=fields))
# 
#         # Ensure dtype is float32 (optional but tidy)
#         tr[fields] = tr[fields].astype(np.float32)
#         va[fields] = va[fields].astype(np.float32)
#         te[fields] = te[fields].astype(np.float32)
# 
#         return tr, va, te   
# 
#     # --------------------------------------------------------
#     def unnormalize(self, data):
#         """Inverse-transform ONLY the latitude/longitude columns (indices 8 & 9).
#            This mirrors the original code where a second scaler was built
#            just for those two dimensions.
#         """
#         inv = preprocessing.MinMaxScaler()
#         # `self.scaler.min_` / `.scale_` are 1‑D arrays of length = n_features
#         inv.min_, inv.scale_ = self.scaler.min_[8:10], self.scaler.scale_[8:10]
#         return inv.inverse_transform(data)
# 

#-------------------------------------------------

# # import pandas as pd
# # import numpy as np
# # from sklearn import preprocessing
# 
# 
# class Norm:
#     """
#     Wraps a sklearn MinMaxScaler.  The key difference from the earlier version
#     is that after scaling we **replace** the original integer columns with a fresh
#     DataFrame that already contains float32 values.  Because pandas never tries to
#     coerce a float into an int column, the “Setting an item of incompatible dtype”
#     FutureWarning is eliminated.
#     """
# 
#     def __init__(self):
#         self.scaler = preprocessing.MinMaxScaler()
# 
#     # --------------------------------------------------------
#     def normalize_data(self, df_train, df_val, df_test, fields):
#         """
#         Parameters
#         ----------
#         df_train / df_val / df_test : pandas.DataFrame
#             The three splits (already filtered to the columns you want).
#         fields : list[str]
#             Column names that should be scaled (your 55/56 predictor columns).
# 
#         Returns
#         -------
#         tr, va, te : DataFrames where `fields` have been min‑max scaled
#                      and are stored as **float32**.
#         """
#         # ----- make copies -------------------------------------------------
#         tr = df_train.copy(deep=True)
#         va = df_val.copy(deep=True)
#         te = df_test.copy(deep=True)
# 
#         # ----- extract the predictor matrix as float32 --------------------
#         a = tr[fields].values.astype(np.float32)   # (n_samples, n_features)
#         b = va[fields].values.astype(np.float32)
#         c = te[fields].values.astype(np.float32)
# 
#         # ----- fit / transform --------------------------------------------
#         a = self.scaler.fit_transform(a)
#         b = self.scaler.transform(b)
#         c = self.scaler.transform(c)
# 
#         # ----- **Replace** the old integer columns with the new float ones --
#         #   1) drop the original predictor columns
#         tr = tr.drop(columns=fields)
#         va = va.drop(columns=fields)
#         te = te.drop(columns=fields)
# 
#         #   2) create fresh DataFrames that hold the scaled values (float64 by default)
#         tr_scaled = pd.DataFrame(a, columns=fields)
#         va_scaled = pd.DataFrame(b, columns=fields)
#         te_scaled = pd.DataFrame(c, columns=fields)
# 
#         #   3) concatenate back together – order of columns is unchanged
#         tr = pd.concat([tr, tr_scaled], axis=1)
#         va = pd.concat([va, va_scaled], axis=1)
#         te = pd.concat([te, te_scaled], axis=1)
# 
#         # ----- force float32 dtype (optional but tidy) --------------------
#         tr[fields] = tr[fields].astype(np.float32)
#         va[fields] = va[fields].astype(np.float32)
#         te[fields] = te[fields].astype(np.float32)
# 
#         return tr, va, te
# 
#     # --------------------------------------------------------
#     def unnormalize(self, data):
#         """
#         Inverse‑transform ONLY the latitude/longitude columns (indices 8 & 9).
#         Mirrors what you had before.
#         """
#         inv = preprocessing.MinMaxScaler()
#         inv.min_, inv.scale_ = self.scaler.min_[8:10], self.scaler.scale_[8:10]
#         return inv.inverse_transform(data)
# 

#-----------------------------------------------------------

# import pandas as pd
# import numpy as np
# from sklearn import preprocessing


class Norm:
    """
    Scales only the columns listed in `fields` with a MinMaxScaler.
    The implementation completely avoids writing floats into integer‑typed
    DataFrame slots, so the pandas FutureWarning disappears.
    """

    def __init__(self):
        self.scaler = preprocessing.MinMaxScaler()

    # --------------------------------------------------------
    def normalize_data(self, df_train, df_val, df_test, fields):
        """
        Parameters
        ----------
        df_train, df_val, df_test : pd.DataFrame
            The three splits of your data.
        fields : list[str]
            Column names that should be normalised (your predictor columns).

        Returns
        -------
        tr, va, te : DataFrames where `fields` have been min‑max scaled
                     and are stored as **float32**.
        """
        # ----- 1) work on copies -------------------------------------------------
        tr = df_train.copy(deep=True)
        va = df_val.copy(deep=True)
        te = df_test.copy(deep=True)

        # ----- 2) extract predictor matrices as float32 -------------------------
        a = tr[fields].values.astype(np.float32)   # (n_samples, n_features)
        b = va[fields].values.astype(np.float32)
        c = te[fields].values.astype(np.float32)

        # ----- 3) fit / transform ------------------------------------------------
        a = self.scaler.fit_transform(a)          # fit on train only
        b = self.scaler.transform(b)
        c = self.scaler.transform(c)

        # ----- 4) build fresh DataFrames that contain ONLY the scaled values -----
        tr_scaled = pd.DataFrame(a, columns=fields, index=tr.index)
        va_scaled = pd.DataFrame(b, columns=fields, index=va.index)
        te_scaled = pd.DataFrame(c, columns=fields, index=te.index)

        # ----- 5) drop the original (integer‑typed) predictor columns -----------
        tr = tr.drop(columns=fields).join(tr_scaled)
        va = va.drop(columns=fields).join(va_scaled)
        te = te.drop(columns=fields).join(te_scaled)

        # ----- 6) make sure they are float32 (optional but tidy) ----------------
        tr[fields] = tr[fields].astype(np.float32)
        va[fields] = va[fields].astype(np.float32)
        te[fields] = te[fields].astype(np.float32)

        return tr, va, te

    # --------------------------------------------------------
    def unnormalize(self, data):
        """
        Inverse‑transform ONLY the latitude/longitude columns (indices 8 & 9).
        Mirrors the original code you had.
        """
        inv = preprocessing.MinMaxScaler()
        inv.min_, inv.scale_ = self.scaler.min_[8:10], self.scaler.scale_[8:10]
        return inv.inverse_transform(data)

#-----------------------------------------------------------------------

# ------------------------------------------------------------
# 3️⃣ Build the (samples, seq_len, n_features) tensors + targets
# ------------------------------------------------------------
def get_model_data(storm_ids, data, fields,
                   seq_len=89):
    """Return two ndarrays:
       * X - shape (n_cases, seq_len, n_features)
       * Y - shape (n_cases, seq_len, 2)   # LAT & LON (still in the original 10×degree units)
    """

    X_list = []
    Y_list = []

    for sid in storm_ids:
        df_tmp = data.loc[data['ID'] == sid].sort_values('DATETIME')
        df_tmp = df_tmp.reset_index(drop=True)

        # ---- INPUT matrix -------------------------------------------------
        X = df_tmp[fields].values.astype(np.float32)   # (timesteps, n_features)
        feature_dim = X.shape[1]                       # <-- dynamic!

        # ---- TARGET matrix – forward‑shifted LAT/LON --------------------
        Y = df_tmp[['LAT', 'LON']].values.astype(np.float32)
        Y_fwd = np.empty_like(Y)
        Y_fwd[:-1] = Y[1:]          # position at t+1 becomes label for time t
        Y_fwd[-1] = [0., 0.]       # last step has no future position → pad with zeros

        # ---- Pad / truncate to fixed length ------------------------------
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

#--------------------------------------------------------------------------

# ------------------------------------------------------------
# 4️⃣ List of predictor columns (exactly the 55 you used before)
# ------------------------------------------------------------
fields = ['VMAX','MSLP','TYPE','CD20','COHC','DTL','OAGE','RSST',
          'U200','U20C','V20C','E000','RHLO','RHMD','RHHI',
          'PSLV','PSLV1','PSLV2','Z850','D200','REFC','PEFC',
          'T000','R000','TLAT','TLON','TWAC','G150','G200','G250',
          'V000','V850','V500','V300','TGRD','TADV','PENC',
          'SHDC','SDDC','SHGC','DIVC','T150','T200','T250',
          'SHRD','SHTD','SHRS','SHTS','SHRG','PENV','VMPI',
          'VMFX','HE05','O500','O700','CFLX']   # 55 columns total

#--------------------------------------------------------------------------

# ------------------------------------------------------------
# 5️⃣ Optional one‑hot encoding for TYPE / CATEGORY (comment out if you don't want it)
# ------------------------------------------------------------
# type_onehot = pd.get_dummies(df_data['TYPE'], prefix='TYPE')
# cat_onehot  = pd.get_dummies(df_data['CATEGORY'], prefix='CAT')
# df_data     = pd.concat([df_data, type_onehot, cat_onehot], axis=1)
# fields.extend(list(type_onehot.columns) + list(cat_onehot.columns))

#--------------------------------------------------------------------------

# ------------------------------------------------------------
# 6️⃣ LSTM model definition
# ------------------------------------------------------------
class LSTM_Model(nn.Module):
    """Many-to-one LSTM that returns the last hidden state and maps it to (lat,lon)."""

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 num_layers: int = 1, output_dim: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True)
        self.fc   = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        out, _ = self.lstm(x)          # out → (B, T, hidden)
        last = out[:, -1, :]           # take the representation at final time step
        return self.fc(last)           # (B, 2)

#-----------------------------------------------------------------------------

# ------------------------------------------------------------
# 7️⃣ Handler – training / validation / evaluation utilities
# ------------------------------------------------------------
class LSTM_Handler:
    """Thin wrapper around a PyTorch model.
       It stores loss histories, runs an optional LR scheduler and can
       evaluate the network on a test set (with or without teacher‑forcing).
    """

    def __init__(self, model: nn.Module, loss_fn,
                 optimizer, scheduler=None, device="cpu"):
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
        """Standard epoch-wise training loop.
           * `train_loader` / `val_loader` yield (X, Y) where
             X.shape = (B, T, F) and Y.shape = (B, T, 2).
           * Only the **last** time-step of each sequence is used as target.
        """
        self.model.train()

        for epoch in range(1, n_epochs + 1):
            epoch_train_loss = 0.0
            batches = 0

            for xb, yb in train_loader:
                xb = xb.to(self.device)
                # target = lat/lon at the *next* time step (last column of each sequence)
                yb = yb[:, -1, :].to(self.device)   # shape → (B, 2)

                self.optimizer.zero_grad()
                pred = self.model(xb)               # (B, 2)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                self.optimizer.step()

                epoch_train_loss += loss.item()
                batches += 1

            epoch_train_loss /= max(batches, 1)
            self.train_losses.append(epoch_train_loss)

            # ------------------- validation (if supplied) -------------------
            if val_loader is not None:
                self.model.eval()
                epoch_val_loss = 0.0
                val_batches = 0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(self.device)
                        yb = yb[:, -1, :].to(self.device)
                        pred = self.model(xb)
                        loss = self.loss_fn(pred, yb)
                        epoch_val_loss += loss.item()
                        val_batches += 1
                epoch_val_loss /= max(val_batches, 1)
                self.val_losses.append(epoch_val_loss)

                # optional LR scheduler – works for ReduceLROnPlateau *and* StepLR etc.
                if self.scheduler is not None:
                    try:
                        self.scheduler.step(epoch_val_loss)   # Plateau schedulers expect a metric
                    except TypeError:
                        self.scheduler.step()               # Step‑based schedulers ignore args

                self.model.train()

            if epoch % print_step == 0:
                msg = f"Epoch {epoch:03d} | Train loss: {epoch_train_loss:.5f}"
                if val_loader is not None:
                    msg += f" | Val loss: {self.val_losses[-1]:.5f}"
                print(msg)

    # -----------------------------------------------------------------
    def evaluate(self, test_loader, feed_forward=False):
        """Run the model on `test_loader`.
           *If* `feed_forward=True`, the network is called repeatedly so that
           each predicted position becomes part of the next input sequence.
           Returns two ndarrays: (true, pred) with shape (N_cases, seq_len, 2).
        """
        self.model.eval()
        all_true = []
        all_pred = []

        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(self.device)
                if not feed_forward:
                    pred = self.model(xb)               # (B, 2)
                    all_pred.append(pred.cpu().numpy())
                    all_true.append(yb[:, -1, :].cpu().numpy())
                else:
                    B, T, F = xb.shape
                    preds_seq = []
                    for t in range(T):
                        out = self.model(xb[:, :t+1, :])   # (B, 2)
                        preds_seq.append(out)
                    preds_seq = torch.stack(preds_seq, dim=1)   # (B, T, 2)
                    all_pred.append(preds_seq.cpu().numpy())
                    all_true.append(yb.cpu().numpy())

        true_arr = np.concatenate(all_true, axis=0)
        pred_arr = np.concatenate(all_pred, axis=0)
        return true_arr, pred_arr

    # -----------------------------------------------------------------
    def plot_losses(self):
        plt.figure(figsize=(8,4))
        plt.plot(self.train_losses, label='train')
        if self.val_losses:
            plt.plot(self.val_losses, label='val')
        plt.xlabel('epoch')
        plt.ylabel('MSE loss')
        plt.legend()
        plt.title('Training / Validation Loss')

    # -----------------------------------------------------------------
    def save_model(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load_model(self, path: str):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)


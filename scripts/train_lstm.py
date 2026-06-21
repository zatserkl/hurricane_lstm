# scripts/train_lstm.py ----------------------------------------------------
import argparse
from src.handler import (
    split_data,
    Norm,
    get_model_data,
    LSTM_Model,
    LSTM_Handler,
    fields,
)
import pandas as pd
import numpy as np
import torch

def main(args):
    # 1️⃣ Load data
    df = pd.read_csv(args.csv_path)

    # 2️⃣ Shuffle / split
    np.random.seed(0)
    ids = df['ID'].unique()
    np.random.shuffle(ids)
    train_df, val_df, test_df, train_ids, val_ids, test_ids = split_data(
        df, ids, 0.6, 0.2, 0.2)

    # 3️⃣ Normalise
    scaler = Norm()
    tr_n, va_n, te_n = scaler.normalize_data(train_df, val_df, test_df, fields)

    # 4️⃣ Build tensors
    train_X, train_y = get_model_data(train_ids, tr_n, fields)
    val_X,   val_y   = get_model_data(val_ids,   va_n, fields)
    test_X,  test_y  = get_model_data(test_ids,  te_n, fields)

    # 5️⃣ DataLoaders
    batch_size = args.batch_size
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(train_X),
                                      torch.from_numpy(train_y)),
        batch_size=batch_size,
        shuffle=True)
    val_loader   = torch.utils.data.DataLoader(...)
    test_loader  = torch.utils.data.DataLoader(...)

    # 6️⃣ Model / optimiser / scheduler
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTM_Model(input_dim=train_X.shape[2],
                       hidden_dim=args.hidden,
                       num_layers=args.layers).to(device)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, verbose=False)

    # 7️⃣ Handler & training
    handler = LSTM_Handler(model, criterion, optimizer,
                          scheduler=scheduler, device=device)
    handler.train(train_loader, val_loader,
                  n_epochs=args.epochs, print_step=5)

    # 8️⃣ Test evaluation
    true_test, pred_test = handler.evaluate(test_loader, feed_forward=False)
    mse = np.mean((true_test - pred_test) ** 2)
    print(f"Test MSE (10*degree units): {mse:.6f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM cyclone‑track model")
    parser.add_argument("--csv_path", default="data/IO_out.csv")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    main(args)


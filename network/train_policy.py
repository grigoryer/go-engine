from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__:
    from .clean_data import DEFAULT_TEST_BIN_PATH, DEFAULT_TRAIN_BIN_PATH, GoDataset
    from .models.policy import GoNetwork
else:
    from clean_data import DEFAULT_TEST_BIN_PATH, DEFAULT_TRAIN_BIN_PATH, GoDataset
    from models.policy import GoNetwork


BATCH_SIZE = 256
VALUE_LOSS_WEIGHT = 1.5
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "12-10-150%"

# single epoch
def train_loop(dataloader: DataLoader, model: GoNetwork, optimizer, policy_loss_fn, value_loss_fn):
    size = len(dataloader.dataset)
    device = next(model.parameters()).device
    current = 0

    model.train()

    for batch, (X, moves, outcomes) in enumerate(dataloader):
        X, moves, outcomes = X.to(device), moves.to(device), outcomes.to(device)

        optimizer.zero_grad()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            values, policy_logits = model(X)
            policy_loss = policy_loss_fn(policy_logits, moves)
            value_loss = value_loss_fn(values, outcomes)
            loss = policy_loss + VALUE_LOSS_WEIGHT * value_loss

        loss.backward()
        optimizer.step()

        current += len(X)

        if batch % 300 == 0:
            print(
                f"loss: {loss.item():>7f}, policy: {policy_loss.item():>7f}, "
                f"value MSE: {value_loss.item():>7f}  [{current:>5d}/{size:>5d}]"
            )
    


def test_loop(dataloader, model, policy_loss_fn, value_loss_fn):
    model.eval()
    device = next(model.parameters()).device
    size = len(dataloader.dataset)
    policy_loss, value_loss, correct = 0, 0, 0

    with torch.no_grad():
        for X, moves, outcomes in dataloader:
            X, moves, outcomes = X.to(device), moves.to(device), outcomes.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                values, policy_logits = model(X)
                batch_policy_loss = policy_loss_fn(policy_logits, moves)
                batch_value_loss = value_loss_fn(values, outcomes)

            policy_loss += batch_policy_loss.item() * len(X)
            value_loss += batch_value_loss.item() * len(X)
            correct += (policy_logits.argmax(1) == moves).sum().item()

    policy_loss /= size
    value_loss /= size
    test_loss = policy_loss + VALUE_LOSS_WEIGHT * value_loss
    correct /= size
    print(
        f"Test accuracy: {100 * correct:>0.1f}%, Avg loss: {test_loss:>8f}, "
        f"Policy loss: {policy_loss:>8f}, Value MSE: {value_loss:>8f}\n"
    )



def main():
    learning_rate = 1e-3
    epochs = 50

    train_dataset = GoDataset(DEFAULT_TRAIN_BIN_PATH)
    test_dataset = GoDataset(DEFAULT_TEST_BIN_PATH)

    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    device = torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")

    print(device)
    model = GoNetwork(device=device)
    model = torch.compile(model)
    torch.backends.cudnn.benchmark = True
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    policy_loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()

    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_dataloader, model, optimizer, policy_loss_fn, value_loss_fn)
        test_loop(test_dataloader, model, policy_loss_fn, value_loss_fn)
        if (t + 1) % 10 == 0 or t + 1 == epochs:
            WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model, WEIGHTS_PATH)

    print("Done!")




if __name__ == "__main__":
    main()

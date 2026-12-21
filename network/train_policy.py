from time import perf_counter

import torch
from torch import nn

if __package__:
    from .clean_data import DEFAULT_TEST_BIN_PATH, DEFAULT_TRAIN_BIN_PATH, GoDataset
    from .constants import BATCH_SIZE, BOARD_SIZE, LEARNING_RATE, WEIGHT_DECAY, WEIGHTS_PATH, EPOCHS
    from .models.policy import GoNetwork
else:
    from clean_data import DEFAULT_TEST_BIN_PATH, DEFAULT_TRAIN_BIN_PATH, GoDataset
    from constants import BATCH_SIZE, BOARD_SIZE, LEARNING_RATE, WEIGHT_DECAY, WEIGHTS_PATH, EPOCHS
    from models.policy import GoNetwork


VALUE_LOSS_WEIGHT = 1.5


def symmetry_maps(device):
    """Map board cells and move labels for four rotations of each mirror image."""
    grid = torch.arange(BOARD_SIZE ** 2).reshape(BOARD_SIZE, BOARD_SIZE)
    sources = torch.stack([
        view.rot90(k, (0, 1)).flatten()
        for view in (grid, grid.flip(1))
        for k in range(4)
    ])
    # Boards read from the old square. Move labels need the inverse mapping.
    # The final move index is pass, which maps to itself in every orientation.
    targets = nn.functional.pad(sources.argsort(dim=1), (0, 1), value=grid.numel())
    return sources.to(device), targets.to(device)


def augment_batch(boards, moves, sources, targets):
    symmetry = torch.randint(len(sources), moves.shape, device=boards.device)
    cells = boards.flatten(2)
    indices = sources[symmetry].unsqueeze(1).expand_as(cells)
    boards = cells.gather(2, indices).reshape_as(boards)
    return boards, targets[symmetry, moves]


# single epoch
def train_loop(data, model: nn.Module, optimizer, policy_loss_fn, value_loss_fn):
    start = perf_counter()
    size = len(data[0])
    device = data[0].device
    sources, targets = symmetry_maps(device)
    value_sum = torch.zeros((), device=device)
    current = 0

    model.train()

    order = torch.randperm(size, device=device)
    for batch, indices in enumerate(order.split(BATCH_SIZE)):
        X, moves, outcomes = (tensor.index_select(0, indices) for tensor in data)
        X, moves = augment_batch(X, moves, sources, targets)

        optimizer.zero_grad()

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            values, policy_logits = model(X)
            policy_loss = policy_loss_fn(policy_logits, moves)
            value_loss = value_loss_fn(values, outcomes)
            loss = policy_loss + VALUE_LOSS_WEIGHT * value_loss

        loss.backward()
        optimizer.step()

        current += len(X)
        value_sum += value_loss.detach() * len(X)

        if batch % 300 == 0:
            print(
                f"loss: {loss.item():>7f}, policy: {policy_loss.item():>7f}, "
                f"value MSE: {value_loss.item():>7f}  [{current:>5d}/{size:>5d}]"
            )
    print(f"Training value MSE: {value_sum.item() / current:.6f}")
    elapsed = perf_counter() - start
    print(f"Training: {current / elapsed:,.0f} positions/s in {elapsed:.2f}s")


def validation_loop(data, model, policy_loss_fn, value_loss_fn):
    model.eval()
    device = data[0].device
    size = len(data[0])
    totals = torch.zeros(3, device=device)

    with torch.no_grad():
        for X, moves, outcomes in zip(*(tensor.split(BATCH_SIZE) for tensor in data)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                values, policy_logits = model(X)
                batch_policy_loss = policy_loss_fn(policy_logits, moves)
                batch_value_loss = value_loss_fn(values, outcomes)

            totals[0] += batch_policy_loss * len(X)
            totals[1] += batch_value_loss * len(X)
            totals[2] += (policy_logits.argmax(1) == moves).sum()

    policy_loss, value_loss, correct = (totals / size).tolist()
    validation_loss = policy_loss + VALUE_LOSS_WEIGHT * value_loss
    print(
        f"Validation accuracy: {100 * correct:>0.1f}%, Avg loss: {validation_loss:>8f}, "
        f"Policy loss: {policy_loss:>8f}, Value MSE: {value_loss:>8f}\n"
    )
    return validation_loss


def make_optimizer(model, learning_rate):
    # Decay convolution and linear weights. Leave biases and BatchNorm alone.
    groups = [
        {"params": [p for p in model.parameters() if p.ndim >= 2]},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate, weight_decay=WEIGHT_DECAY,
                             fused=next(model.parameters()).is_cuda)


def main():
    device = torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")
    print(f"Training on {device}, batch size {BATCH_SIZE}")
    train_data = GoDataset(DEFAULT_TRAIN_BIN_PATH).tensors(device)
    validation_data = GoDataset(DEFAULT_TEST_BIN_PATH).tensors(device)
    model = GoNetwork(device=device)
    compiled_model = torch.compile(model, mode="reduce-overhead")
    torch.backends.cudnn.benchmark = True
    optimizer = make_optimizer(model, LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, threshold=0.001, min_lr=1e-5
    )
    policy_loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_epoch = 0
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch} | LR {optimizer.param_groups[0]['lr']:.6g}\n-------------------------------")
        train_loop(train_data, compiled_model, optimizer, policy_loss_fn, value_loss_fn)
        loss = validation_loop(validation_data, compiled_model, policy_loss_fn, value_loss_fn)
        scheduler.step(loss)
        if loss < best_loss:
            torch.save(model.state_dict(), WEIGHTS_PATH)
            best_loss = loss
            best_epoch = epoch
            print(f"Saved best model to {WEIGHTS_PATH}")

    print(f"Best epoch: {best_epoch}, validation loss: {best_loss:.6f}")

if __name__ == "__main__":
    main()

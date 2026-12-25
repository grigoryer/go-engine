"""Compare one real test batch with the production CUDA engine."""
import argparse
import inspect
import random
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "engine" / "src"
sys.path.insert(0, str(ROOT))
from network import constants as C
from network.clean_data import DEFAULT_TEST_BIN_PATH, GoDataset
from network.models.policy import GoNetwork
from network.serialize_model import serialize_model

SEED = 42
ATOL = 1e-3
COLS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def sample(dataset, batch, seed):
    indices = random.Random(seed).sample(range(len(dataset)), batch)
    return indices, torch.stack([dataset[i][0] for i in indices])


@torch.inference_mode()
def reference(weights, boards, temp, binary):
    model = GoNetwork(device="cpu").eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    if inspect.signature(serialize_model).parameters:
        binary.write_bytes(serialize_model(weights))
    else:
        with patch.object(C, "WEIGHTS_PATH", weights):
            binary.write_bytes(serialize_model())
    values, logits = model(boards)
    return values.flatten(), (logits / temp).softmax(dim=1)


def coordinate(i, n):
    return "pass" if i == n*n else f"{COLS[i % n]}{n - i // n}"


def print_board(board):
    n = board.shape[-1]
    black = bool(board[2, 0, 0])
    own, other = ("X", "O") if black else ("O", "X")
    print("To move:", "Black" if black else "White", "(X Black, O White)")
    for row in range(n):
        cells = [own if a else other if b else "."
                 for a, b in zip(board[0, row], board[1, row])]
        print(f"{n-row:2} |", " ".join(cells))
    print("   |" + "__" * n)
    print("    ", " ".join(COLS[:n]))


def compare(indices, boards, expected, actual, atol):
    values, policies = expected
    gpu_values, gpu_policies = actual
    dv = (values - gpu_values).abs()
    dp = (policies - gpu_policies).abs()
    dv[~dv.isfinite()] = torch.inf
    dp[~dp.isfinite()] = torch.inf
    failures = 0
    n = boards.shape[-1]
    for i, record in enumerate(indices):
        p, q = policies[i], gpu_policies[i]
        worst = int(dp[i].argmax())
        if (dv[i] <= atol and dp[i, worst] <= atol
                and abs(q.sum().item() - 1) <= 1e-5 and (q >= 0).all()):
            print(f"Board {i+1} matches")
            continue
        failures += 1
        print(f"Board {i+1} MISMATCH (dataset index {record})")
        print_board(boards[i])
        print(f"Value PyTorch={values[i]:.8g} CUDA={gpu_values[i]:.8g} error={dv[i]:.3g}")
        print(f"Worst move {coordinate(worst, n)} PyTorch={p[worst]:.8g} "
              f"CUDA={q[worst]:.8g} error={dp[i, worst]:.3g}")
        for name, probs in [("PyTorch", p), ("CUDA", q)]:
            best = int(probs.argmax())
            print(f"{name} best={coordinate(best, n)} ({probs[best]:.3%}) "
                  f"sum={probs.sum():.8g} min={probs.min():.8g}")
    print(f"Tested {len(indices)} | Passed {len(indices)-failures} | Failed {failures}")
    print(f"Max absolute error: value={dv.max():.4g} policy={dp.max():.4g}")
    print("RESULT:", "FAIL" if failures else "PASS")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-w", required=True, type=Path, metavar="CHECKPOINT")
    weights = parser.parse_args().w
    if not weights.is_file():
        weights = C.WEIGHTS_DIR / "pt" / weights

    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        exe = tmp / "inference_sanity"
        subprocess.run([
            "nvcc", "-std=c++17", "-arch=native", "-DUSE_CUDA", "-x", "cu",
            "-I", SRC, HERE / "inference_sanity.cu", SRC / "loader.cpp",
            SRC / "inference.cu", "-o", exe,
        ], check=True)
        batch_size, temperature = subprocess.check_output([exe], text=True).split()
        batch, temp = int(batch_size), float(temperature)
        indices, boards = sample(GoDataset(DEFAULT_TEST_BIN_PATH), batch, SEED)
        print(f"Batch={batch} seed={SEED} temperature={temp} atol={ATOL}")

        binary = tmp / "weights.bin"
        expected = reference(weights.resolve(), boards, temp, binary)
        inputs, outputs = tmp / "boards.bin", tmp / "outputs.bin"
        boards.numpy().tofile(inputs)
        subprocess.run([exe, binary, inputs, outputs], check=True)
        count = batch * (C.BOARD_SIZE**2 + 2)
        result = torch.from_file(str(outputs), size=count, dtype=torch.float32)
        actual = result[:batch], result[batch:].reshape(batch, -1)
        return compare(indices, boards, expected, actual, ATOL)


if __name__ == "__main__":
    sys.exit(main())

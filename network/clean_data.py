import argparse
import re
from random import Random
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import torch
from torch.utils.data import Dataset


if __package__:
    from .constants import BOARD_SIZE
else:
    from constants import BOARD_SIZE

PASS_INDEX = BOARD_SIZE * BOARD_SIZE
_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_SGF_DIR = _DATA_DIR / "raw"
DEFAULT_TRAIN_BIN_PATH = _DATA_DIR / f"go_{BOARD_SIZE}x{BOARD_SIZE}_train.bin"
DEFAULT_TEST_BIN_PATH = _DATA_DIR / f"go_{BOARD_SIZE}x{BOARD_SIZE}_test.bin"
TEST_FRACTION = 0.02
SPLIT_SEED = 42
_STONE_BYTES = 2 * PASS_INDEX
_BOARD_BYTES = _STONE_BYTES + 1  # Black to move
_TARGET_BYTES = 2
_RECORD_SIZE = _BOARD_BYTES + _TARGET_BYTES + 1
_BIN_HEADER = f"GO{BOARD_SIZE}PV02\n".encode()
_START_TURN = re.compile(rb"(?:^|,)\s*startTurnIdx=(\d+)(?:,|$)")
_ZERO_WEIGHT = re.compile(rb"(?:^|\s)weight=0(?:\.0+)?(?=\s|$)")
_GAME_HASH = re.compile(rb"(?:^|,)\s*gameHash=([^,\s]+)")
_BOARD_SIZE_PATTERN = re.compile(rb"SZ\[\s*\+?0*" + str(BOARD_SIZE).encode() + rb"\s*\]")


def _point_index(row: int, col: int) -> int:
    # sgfmill counts rows from the bottom. Tensor row zero is the top row.
    return (BOARD_SIZE - 1 - row) * BOARD_SIZE + col


def _write_game(game, board, output: BinaryIO, limit: int | None = None) -> int:
    root = game.get_root()
    winner = game.get_winner()
    result = root.get("RE").strip().lower() if root.has_property("RE") else ""
    if winner is None and result not in ("0", "draw"):
        return 0

    root_comment = root.get_raw("C") if root.has_property("C") else b""
    start = _START_TURN.search(root_comment)
    start_turn = int(start[1]) if start else 0
    turn = 0
    count = 0

    for node in game.main_sequence_iter():
        if node.has_setup_stones() and not board.apply_setup(*node.get_setup_stones()):
            raise ValueError("Illegal SGF board setup")

        colour, move = node.get_move()
        if colour is None:
            continue

        if turn >= start_turn and not (
            node.has_property("C") and _ZERO_WEIGHT.search(node.get_raw("C"))
        ):
            record = bytearray(_RECORD_SIZE)
            for stone, (row, col) in board.list_occupied_points():
                offset = 0 if stone == colour else PASS_INDEX
                record[offset + _point_index(row, col)] = 1

            record[_STONE_BYTES] = int(colour == "b")
            target = PASS_INDEX if move is None else _point_index(*move)
            record[_BOARD_BYTES:-1] = target.to_bytes(_TARGET_BYTES, "little")
            outcome = 0
            if winner is not None:
                outcome = 1 if colour == winner else -1
            record[-1:] = outcome.to_bytes(1, "little", signed=True)
            output.write(record)
            count += 1
            if count == limit:
                break

        # Skipped moves still determine the board for later training examples.
        if move is not None:
            board.play(*move, colour)
        turn += 1

    return count


def build_policy_bins(
    sgf_dir: str | Path = DEFAULT_SGF_DIR,
    output_dir: str | Path = DEFAULT_TRAIN_BIN_PATH.parent,
    max_positions: int | None = None,
) -> tuple[int, int]:
    """Write a deterministic 90/10 game split and return the position counts."""
    from sgfmill import boards, sgf, sgf_grammar

    sgf_dir = Path(sgf_dir)
    output_dir = Path(output_dir)
    if not sgf_dir.is_dir():
        raise NotADirectoryError(f"SGF directory does not exist: {sgf_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if max_positions is not None and max_positions < 2:
        raise ValueError("Need at least two positions for train and test")
    paths = sorted(sgf_dir.rglob("*.sgf", case_sensitive=False))
    limits = None
    if max_positions is not None:
        Random(SPLIT_SEED).shuffle(paths)
        test_limit = max(1, round(max_positions * TEST_FRACTION))
        limits = [max_positions - test_limit, test_limit]
    counts = [0, 0]
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        train_temp_path = Path(temp_dir) / DEFAULT_TRAIN_BIN_PATH.name
        test_temp_path = Path(temp_dir) / DEFAULT_TEST_BIN_PATH.name
        with train_temp_path.open("wb") as train_output, test_temp_path.open("wb") as test_output:
            train_output.write(_BIN_HEADER)
            test_output.write(_BIN_HEADER)
            outputs = (train_output, test_output)
            for file_count, path in enumerate(paths, 1):
                if file_count % 10_000 == 0:
                    print(f"Scanned {file_count:,} files; training/test positions: {counts}", flush=True)
                data = path.read_bytes()
                # Check the entire file so collections can still contain mixed board sizes.
                if not _BOARD_SIZE_PATTERN.search(data):
                    continue
                for tree in sgf_grammar.parse_sgf_collection(data):
                    size = tree.sequence[0].get("SZ", [b"19"])[0]
                    if b":" in size or int(size) != BOARD_SIZE:
                        continue
                    game = sgf.Sgf_game.from_coarse_game_tree(tree)
                    root = game.get_root()
                    comment = root.get_raw("C") if root.has_property("C") else b""
                    game_hash = _GAME_HASH.search(comment)
                    identity = (
                        game_hash[1].lower() if game_hash else sgf_grammar.serialise_game_tree(tree)
                    )
                    digest = sha256(str(SPLIT_SEED).encode() + b"\0" + identity).digest()
                    split = int(int.from_bytes(digest[:8], "big") / 2**64 < TEST_FRACTION)
                    remaining = None if limits is None else limits[split] - counts[split]
                    if remaining == 0:
                        continue
                    counts[split] += _write_game(game, boards.Board(BOARD_SIZE), outputs[split], remaining)
                    if counts == limits:
                        break
                if counts == limits:
                    break

        if not all(counts):
            raise ValueError(f"Both splits need eligible games. Position counts: {counts}")
        train_temp_path.replace(output_dir / train_temp_path.name)
        test_temp_path.replace(output_dir / test_temp_path.name)

    return counts[0], counts[1]


class GoDataset(Dataset):
    """Read a (3, 9, 9) board, move index, and (1,) outcome per record.

    Records contain 81 bytes each for own and opponent stones, a byte for Black
    to move (1 for Black, 0 for White), a uint16 move (81 for
    pass), and an int8 outcome (-1/0/+1 for the moving player), after the header.
    """

    def __init__(self, bin_path: str | Path = DEFAULT_TRAIN_BIN_PATH):
        bin_path = Path(bin_path)
        with bin_path.open("rb") as source:
            if source.read(len(_BIN_HEADER)) != _BIN_HEADER:
                raise ValueError(f"Rebuild {bin_path} with python -m network.clean_data --build-bin")
        size = bin_path.stat().st_size
        if size <= len(_BIN_HEADER) or (size - len(_BIN_HEADER)) % _RECORD_SIZE:
            raise ValueError(f"Incomplete training records in {bin_path}")
        data = torch.from_file(str(bin_path), size=size, dtype=torch.uint8)
        self._records = data[len(_BIN_HEADER):].reshape(-1, _RECORD_SIZE)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._decode(self._records[index])

    def tensors(self, device):
        """Transfer the compact records once and decode the entire split."""
        return self._decode(self._records.to(device))

    @staticmethod
    def _decode(record):
        stones = record[..., :_STONE_BYTES].unflatten(-1, (2, BOARD_SIZE, BOARD_SIZE))
        colour = record[..., _STONE_BYTES, None, None, None].expand_as(stones[..., :1, :, :])
        board = torch.cat((stones, colour), dim=-3).float()
        move_bytes = record[..., _BOARD_BYTES:-1].long()
        move = move_bytes[..., 0] | (move_bytes[..., 1] << 8)
        outcome = record[..., -1:].view(torch.int8).float()
        return board, move, outcome


def main():
    parser = argparse.ArgumentParser(description="Build Go training/test binaries from SGFs.")
    parser.add_argument("--build-bin", action="store_true")
    parser.add_argument("--sgf-dir", type=Path, default=DEFAULT_SGF_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TRAIN_BIN_PATH.parent)
    parser.add_argument("--max-positions", type=int,
                        help="Cap positions across train and test (90/10), shuffling files with a fixed seed.")
    args = parser.parse_args()

    if args.build_bin:
        train_count, test_count = build_policy_bins(args.sgf_dir, args.output_dir, args.max_positions)
        print(f"Wrote {train_count:,} training and {test_count:,} test positions to {args.output_dir}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

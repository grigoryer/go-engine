import argparse
import struct
from pathlib import Path

import torch

if __package__:
    from . import constants as C
    from .models.policy import GoNetwork
else:
    import constants as C
    from models.policy import GoNetwork


# The last six header bytes hold the section count and table offset.
HEADER_FORMAT = "<4s6I3I?BHI"
# Absolute byte offset and byte size, in stem, body, value, policy order.
SECTION_ENTRY = struct.Struct("<QQ")


@torch.no_grad()
def serialize_model(weights_path: str | Path = C.WEIGHTS_PATH) -> bytearray:
    weights_path = Path(weights_path).expanduser()

    # Resolve checkpoint names against the default weights directory.
    if not weights_path.is_file() and weights_path.parent == Path("."):
        weights_path = Path(C.WEIGHTS_PATH).parent / weights_path

    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    print(f"Loading checkpoint: {weights_path}")
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = GoNetwork(device="cpu")
    model.load_state_dict(weights)
    model.eval()

    dtype = {0: "<f4", 1: "<f2"}[C.DTYPE]
    sections = {name: bytearray() for name in ("stem", "body", "value_head", "policy_head")}
    table_offset = struct.calcsize(HEADER_FORMAT)

    print(f"Loaded {C.BOARD_SIZE}x{C.BOARD_SIZE} model with {C.HIDDEN_CHANNELS} hidden channels")
    print(f"Exporting GONN v{C.FORMAT_VERSION} in {('FP32', 'FP16')[C.DTYPE]}")

    header = struct.pack(
        HEADER_FORMAT,
        C.MAGIC,
        C.FORMAT_VERSION,
        C.BOARD_SIZE,
        C.INPUT_CHANNELS,
        C.HIDDEN_CHANNELS,
        C.DEPTH,
        C.STEM_KERNEL_SIZE,
        *C.BODY_KERNEL_SIZES,
        C.CONV_BIAS,
        C.DTYPE,
        len(sections),
        table_offset,
    )

    def append(section, *tensors):
        for tensor in tensors:
            sections[section].extend(tensor.detach().numpy().astype(dtype, copy=False).tobytes())

    def append_conv_bn(section, conv, bn):
        # Convert batch norm to scale and shift
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        shift = bn.bias - bn.running_mean * scale

        if conv.bias is not None:
            shift = shift + conv.bias * scale

        # Serialize
        append(section, conv.weight, scale, shift)

    # Stem
    append_conv_bn("stem", model.stem[0], model.stem[1])

    # Each block
    for block in model.body:
        append_conv_bn("body", block.conv1, block.bn1)
        append_conv_bn("body", block.conv2, block.bn2)
        append("body", *block.conv3.parameters())

    # Serialize the two heads, first the value then the policy

    # Value head
    append("value_head", model.value_head[1].weight, model.value_head[1].bias)

    # Policy head
    append_conv_bn("policy_head", model.policy_head[0], model.policy_head[1])
    append("policy_head", model.policy_head[4].weight, model.policy_head[4].bias)

    # Reserve the table, then record each section's location as we write it.
    table_size = len(sections) * SECTION_ENTRY.size
    data = bytearray(header)
    data.extend(bytes(table_size))

    print(f"{'Header':<22} {len(header):>10,} bytes   offset {0:>10,}")
    print(f"{'Section table':<22} {table_size:>10,} bytes   offset {table_offset:>10,}")

    for name, payload in sections.items():
        offset = len(data)
        SECTION_ENTRY.pack_into(data, table_offset, offset, len(payload))
        table_offset += SECTION_ENTRY.size
        data.extend(payload)
        print(f"{name:<22} {len(payload):>10,} bytes   offset {offset:>10,}")

    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-w", "--weights",
        type=Path,
        default=C.WEIGHTS_PATH,
        help="Checkpoint filename or path (default: %(default)s)",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=C.EXPORT_OUTPUT,
        help="Output GONN file path (default: %(default)s)",
    )
    args = parser.parse_args()

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    written = output.write_bytes(serialize_model(args.weights))
    print(f"Wrote {written:,} bytes ({written / 1024:.1f} KiB) to {output.resolve()}")

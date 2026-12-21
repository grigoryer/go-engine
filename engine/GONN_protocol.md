# GONN binary weight format

A GONN `.bin` file stores a Go network’s architecture and trained parameters. The current C++ loader expects FP32 weights. All multibyte numbers use little-endian byte order.

## File layout

The first 112 bytes contain two levels of metadata. The header describes the network, and the section table tells the loader where to find each group of weights. Both have fixed sizes in the current format. The weight sections vary with the architecture.

| File bytes | Contents | Size |
|---|---|---|
| 0–47 | Model header | 48 bytes |
| 48–111 | Section table | 64 bytes |
| 112 onward | Stem, body, value head, then policy head | Variable |

## Model header

The serializer packs the header with Python’s `<4s6I3I?BHI` format. Fields appear in the order shown, with no padding.

| File bytes | Type | Fields |
|---|---|---|
| 0–3 | 4 ASCII characters | File identifier `GONN` |
| 4–27 | 6 × `uint32_t` | Format version, board size, input channels, hidden channels, network depth, stem kernel size |
| 28–39 | 3 × `uint32_t` | Kernel sizes for the three convolutions in each residual block |
| 40 | 1-byte flag | Convolution bias (disabled) |
| 41 | `uint8_t` | Weight data type (`0` for FP32) |
| 42–43 | `uint16_t` | Section count (`4`) |
| 44–47 | `uint32_t` | Byte offset of the section table (`48`) |

## Section table

Each 16-byte entry contains two `uint64_t` values, packed as `<QQ`, the offset and size of the section in the file. The entry order identifies each section, so the file omits section names.

| Section | Offset field | Size field |
|---|---|---|
| Stem | Bytes 48–55 | Bytes 56–63 |
| Body | Bytes 64–71 | Bytes 72–79 |
| Value head | Bytes 80–87 | Bytes 88–95 |
| Policy head | Bytes 96–103 | Bytes 104–111 |


## Inside a weight section

Tensors are stored back to back. The loader uses the model architecture and tensor order to determine where each tensor ends.

For each convolution followed by BatchNorm, the serializer writes the convolution weights, then the precomputed scale and shift array for the batchnorm. 

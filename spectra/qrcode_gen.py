"""Zero-dependency ISO/IEC 18004 QR Code (Byte mode, Versions 1..15) generator."""

from __future__ import annotations

from io import BytesIO
from typing import Literal

from PIL import Image

ECCLevel = Literal["L", "M"]

_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x = (_x << 1) ^ (0x11D if _x & 0x80 else 0)
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def gf_mul(a: int, b: int) -> int:
    """Multiply two elements in GF(256) modulo 0x11D."""
    return 0 if (a == 0 or b == 0) else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def rs_encode_block(data: bytes, ec_len: int) -> bytes:
    """Compute ``ec_len`` Reed-Solomon parity bytes for ``data`` over GF(256)."""
    gen = [1]
    for i in range(ec_len):
        root = _GF_EXP[i]
        nxt = [0] * (len(gen) + 1)
        for j, c in enumerate(gen):
            nxt[j] ^= c
            nxt[j + 1] ^= gf_mul(c, root)
        gen = nxt
    rem = [0] * ec_len
    for byte in data:
        factor = byte ^ rem[0]
        rem = rem[1:] + [0]
        if factor:
            for i in range(ec_len):
                rem[i] ^= gf_mul(gen[i + 1], factor)
    return bytes(rem)


def rs_syndromes(codeword: bytes, ec_len: int) -> list[int]:
    """Evaluate Reed-Solomon syndromes at alpha^0 .. alpha^(ec_len-1)."""
    out: list[int] = []
    for i in range(ec_len):
        root, acc = _GF_EXP[i], 0
        for byte in codeword:
            acc = gf_mul(acc, root) ^ byte
        out.append(acc)
    return out


# (ec_per_block, g1_blocks, g1_data_cw, g2_blocks, g2_data_cw) for Versions 1..15
_RS_RAW: dict[ECCLevel, str] = {
    "L": (
        "7,1,19,0,0;10,1,34,0,0;15,1,55,0,0;20,1,80,0,0;26,1,108,0,0;"
        "18,2,68,0,0;20,2,78,0,0;24,2,97,0,0;30,2,116,0,0;18,2,68,2,69;"
        "20,4,81,0,0;24,2,92,2,93;26,4,107,0,0;30,3,115,1,116;22,5,87,1,88"
    ),
    "M": (
        "10,1,16,0,0;16,1,28,0,0;26,1,44,0,0;18,2,32,0,0;24,2,43,0,0;"
        "16,4,27,0,0;18,4,31,0,0;22,2,38,2,39;22,3,36,2,37;26,4,43,1,44;"
        "30,1,50,4,51;22,6,36,2,37;22,8,37,1,38;24,4,40,5,41;24,5,41,5,42"
    ),
}
_RS_SPEC: dict[ECCLevel, dict[int, tuple[int, int, int, int, int]]] = {
    lvl: {
        i + 1: tuple(int(x) for x in row.split(","))  # type: ignore[misc]
        for i, row in enumerate(raw.split(";"))
    }
    for lvl, raw in _RS_RAW.items()
}
_ALIGN_RAW = (
    ";6,18;6,22;6,26;6,30;6,34;6,22,38;6,24,42;6,26,46;"
    "6,28,50;6,30,54;6,32,58;6,34,62;6,26,46,66;6,26,48,70"
)
_ALIGNMENT_CENTERS: dict[int, tuple[int, ...]] = {
    i + 1: tuple(int(x) for x in row.split(",") if x)
    for i, row in enumerate(_ALIGN_RAW.split(";"))
}
_ECC_BITS: dict[ECCLevel, int] = {"M": 0b00, "L": 0b01}
_MASK_FNS = (
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: ((r // 2) + (c // 3)) % 2 == 0,
    lambda r, c: ((r * c) % 2) + ((r * c) % 3) == 0,
    lambda r, c: (((r * c) % 2) + ((r * c) % 3)) % 2 == 0,
    lambda r, c: (((r + c) % 2) + ((r * c) % 3)) % 2 == 0,
)


def build_qr_blocks(
    payload: bytes,
    *,
    ecc: ECCLevel = "M",
) -> tuple[int, list[tuple[bytes, bytes]]]:
    """Encode ``payload`` in Byte mode and return ``(version, [(data, ec), ...])``."""
    version = 0
    for v in range(1, 16):
        _, g1c, g1w, g2c, g2w = _RS_SPEC[ecc][v]
        if 4 + (8 if v <= 9 else 16) + len(payload) * 8 <= (g1c * g1w + g2c * g2w) * 8:
            version = v
            break
    if not version:
        raise ValueError(f"QR payload too long ({len(payload)} bytes) for v1..15-{ecc}")

    ec_len, g1c, g1w, g2c, g2w = _RS_SPEC[ecc][version]
    total_data_cw = g1c * g1w + g2c * g2w
    bits: list[int] = []

    def _put(val: int, n: int) -> None:
        bits.extend((val >> s) & 1 for s in range(n - 1, -1, -1))

    _put(0b0100, 4)
    _put(len(payload), 8 if version <= 9 else 16)
    for b in payload:
        _put(b, 8)
    bits.extend([0] * min(4, total_data_cw * 8 - len(bits)))
    if len(bits) % 8:
        bits.extend([0] * (8 - len(bits) % 8))

    cw = bytearray(
        int("".join(str(b) for b in bits[i : i + 8]), 2) for i in range(0, len(bits), 8)
    )
    pad = (0xEC, 0x11)
    while len(cw) < total_data_cw:
        cw.append(pad[(len(cw) - len(bits) // 8) & 1])

    blocks: list[tuple[bytes, bytes]] = []
    off = 0
    for cnt, dlen in ((g1c, g1w), (g2c, g2w)):
        for _ in range(cnt):
            chunk = bytes(cw[off : off + dlen])
            off += dlen
            blocks.append((chunk, rs_encode_block(chunk, ec_len)))
    return version, blocks


def _bch(val: int, data_bits: int, total_bits: int, poly: int) -> int:
    rem = val << (total_bits - data_bits)
    for bit in range(total_bits - 1, total_bits - data_bits - 1, -1):
        if rem & (1 << bit):
            rem ^= poly << (bit - (total_bits - data_bits))
    return (val << (total_bits - data_bits)) | rem


def _build_base_matrix(version: int) -> tuple[list[list[bool]], list[list[bool]]]:
    size = 21 + 4 * (version - 1)
    m = [[False] * size for _ in range(size)]
    fn = [[False] * size for _ in range(size)]

    def _set(r: int, c: int, dark: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            m[r][c], fn[r][c] = dark, True

    for top, left in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                ok = 0 <= dr <= 6 and 0 <= dc <= 6
                dark = ok and (
                    dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4)
                )
                _set(top + dr, left + dc, dark)
    for cy in _ALIGNMENT_CENTERS[version]:
        for cx in _ALIGNMENT_CENTERS[version]:
            if not fn[cy][cx]:
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        _set(cy + dr, cx + dc, max(abs(dr), abs(dc)) != 1)
    for i in range(8, size - 8):
        _set(6, i, i % 2 == 0)
        _set(i, 6, i % 2 == 0)
    for i in range(9):
        if i != 6:
            _set(8, i, False)
            _set(i, 8, False)
    for i in range(8):
        _set(8, size - 1 - i, False)
        _set(size - 1 - i, 8, False)
    _set(4 * version + 9, 8, True)
    if version >= 7:
        vbits = _bch(version, 6, 18, 0x1F25)
        for i in range(18):
            dark, a, b = bool((vbits >> i) & 1), size - 11 + (i % 3), i // 3
            _set(a, b, dark)
            _set(b, a, dark)
    return m, fn


def _write_format_info(m: list[list[bool]], ecc: ECCLevel, mask: int) -> None:
    size = len(m)
    fbits = _bch((_ECC_BITS[ecc] << 3) | (mask & 7), 5, 15, 0x537) ^ 0x5412
    c1 = (
        (8, 0),
        (8, 1),
        (8, 2),
        (8, 3),
        (8, 4),
        (8, 5),
        (8, 7),
        (8, 8),
        (7, 8),
        (5, 8),
        (4, 8),
        (3, 8),
        (2, 8),
        (1, 8),
        (0, 8),
    )
    for i, (r, c) in enumerate(c1):
        m[r][c] = bool((fbits >> (14 - i)) & 1)
    for i in range(7):
        m[size - 1 - i][8] = bool((fbits >> (14 - i)) & 1)
    for i in range(8):
        m[8][size - 8 + i] = bool((fbits >> (7 - i)) & 1)


def _penalty(m: list[list[bool]]) -> int:
    size, score = len(m), 0
    p1 = (True, False, True, True, True, False, True, False, False, False, False)
    p2 = (False, False, False, False, True, False, True, True, True, False, True)
    for lines in (m, [[m[r][c] for r in range(size)] for c in range(size)]):
        for line in lines:
            run = 1
            for i in range(1, size):
                if line[i] == line[i - 1]:
                    run += 1
                else:
                    if run >= 5:
                        score += run - 2
                    run = 1
            if run >= 5:
                score += run - 2
            for i in range(size - 10):
                seg = tuple(line[i : i + 11])
                if seg == p1 or seg == p2:
                    score += 40
    for r in range(size - 1):
        for c in range(size - 1):
            v = m[r][c]
            if m[r][c + 1] == v and m[r + 1][c] == v and m[r + 1][c + 1] == v:
                score += 3
    dark = sum(cell for row in m for cell in row)
    return score + (abs(dark * 20 - size * size * 10) // (size * size)) * 10


def encode_qr_matrix(data: str, *, ecc: ECCLevel = "M") -> list[list[bool]]:
    """Encode ``data`` (UTF-8) into a square boolean QR Code matrix."""
    if not isinstance(data, str) or not data:
        raise ValueError("QR data must be a non-empty string")
    version, blocks = build_qr_blocks(data.encode("utf-8"), ecc=ecc)
    inter = bytearray()
    for i in range(max(len(d) for d, _ in blocks)):
        for d, _ in blocks:
            if i < len(d):
                inter.append(d[i])
    for i in range(len(blocks[0][1])):
        for _, ec in blocks:
            inter.append(ec[i])
    bits = [(b >> s) & 1 for b in inter for s in range(7, -1, -1)]

    base, is_fn = _build_base_matrix(version)
    size, idx, up, col = len(base), 0, True, len(base) - 1
    while col > 0:
        if col == 6:
            col -= 1
        for r in range(size - 1, -1, -1) if up else range(size):
            for dc in (0, -1):
                if not is_fn[r][col + dc]:
                    base[r][col + dc] = bool(bits[idx]) if idx < len(bits) else False
                    idx += 1
        up, col = not up, col - 2

    best, best_score = None, 1 << 60
    for mask, mfn in enumerate(_MASK_FNS):
        cand = [
            [
                (not base[r][c]) if (not is_fn[r][c] and mfn(r, c)) else base[r][c]
                for c in range(size)
            ]
            for r in range(size)
        ]
        _write_format_info(cand, ecc, mask)
        sc = _penalty(cand)
        if sc < best_score:
            best, best_score = cand, sc
    assert best is not None
    return best


def render_qr_png(
    data: str,
    *,
    scale: int = 8,
    border: int = 4,
    ecc: ECCLevel = "M",
) -> bytes:
    """Render ``data`` as a crisp monochrome PNG QR code image."""
    if scale < 1 or border < 0:
        raise ValueError("scale must be >= 1 and border must be >= 0")
    matrix = encode_qr_matrix(data, ecc=ecc)
    dim = len(matrix) + 2 * border
    img = Image.new("1", (dim, dim), 1)
    px = img.load()
    assert px is not None
    for r, row in enumerate(matrix):
        for c, dark in enumerate(row):
            if dark:
                px[c + border, r + border] = 0
    if scale > 1:
        img = img.resize((dim * scale, dim * scale), Image.Resampling.NEAREST)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

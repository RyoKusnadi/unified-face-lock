"""The keyed-cloak key tree and wave layout, in plain Python.

Byte-for-byte the same as the Rust crate (keyed-cloak/src/keys.rs and
cloak.rs), so that kill_test.py trains and tests on exactly the layouts the
deployed tool would draw:

  user key  = HKDF-SHA256(salt "keyed-cloak/v1/user", root, len(uid)|uid|version)
  photo key = HMAC-SHA256(user key, "keyed-cloak/v1/photo" | len(pid)|pid)
  cell key  = HMAC-SHA256(photo key, "keyed-cloak/v1/cell" | len|cx | len|cy)
  stream    = ChaCha20 (RFC 8439) keystream under the cell key, zero nonce,
              counter from 0, read as little-endian u32
  below(n)  = rejection sampling, accept v < 2^32-1 - (2^32-1) mod n
  per cell  : PER_CELL times (row, column, kind)

Lengths are u32 little-endian. No third-party packages are needed.
"""
import hashlib, hmac, struct

USER_SALT = b"keyed-cloak/v1/user"
PHOTO_LABEL = b"keyed-cloak/v1/photo"
CELL_LABEL = b"keyed-cloak/v1/cell"
M32 = 0xFFFFFFFF


def _lp(b):
    return struct.pack("<I", len(b)) + b


def user_key(root, user_id, version=1):
    uid = user_id.encode()
    info = struct.pack("<I", len(uid)) + uid + struct.pack("<I", version)
    prk = hmac.new(USER_SALT, root, hashlib.sha256).digest()          # HKDF extract
    return hmac.new(prk, info + b"\x01", hashlib.sha256).digest()      # HKDF expand, 32 bytes


def photo_key(ukey, photo_id):
    return hmac.new(ukey, PHOTO_LABEL + _lp(photo_id.encode()), hashlib.sha256).digest()


def cell_key(pkey, cx, cy):
    return hmac.new(pkey, CELL_LABEL + _lp(struct.pack("<I", cx)) + _lp(struct.pack("<I", cy)),
                    hashlib.sha256).digest()


def _rotl(v, c):
    return ((v << c) & M32) | (v >> (32 - c))


def _qr(s, a, b, c, d):
    s[a] = (s[a] + s[b]) & M32; s[d] = _rotl(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & M32; s[b] = _rotl(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b]) & M32; s[d] = _rotl(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & M32; s[b] = _rotl(s[b] ^ s[c], 7)


def chacha20_block(key, counter, nonce=b"\x00" * 12):
    st = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574]
    st += list(struct.unpack("<8I", key)) + [counter & M32] + list(struct.unpack("<3I", nonce))
    w = st[:]
    for _ in range(10):
        _qr(w, 0, 4, 8, 12); _qr(w, 1, 5, 9, 13); _qr(w, 2, 6, 10, 14); _qr(w, 3, 7, 11, 15)
        _qr(w, 0, 5, 10, 15); _qr(w, 1, 6, 11, 12); _qr(w, 2, 7, 8, 13); _qr(w, 3, 4, 9, 14)
    return struct.pack("<16I", *[(w[i] + st[i]) & M32 for i in range(16)])


class CellStream:
    def __init__(self, key):
        self.key, self.ctr, self.buf, self.pos = key, 0, b"", 0

    def next_u32(self):
        if self.pos + 4 > len(self.buf):
            self.buf, self.pos = chacha20_block(self.key, self.ctr), 0
            self.ctr += 1
        v = struct.unpack_from("<I", self.buf, self.pos)[0]
        self.pos += 4
        return v

    def below(self, n):
        zone = M32 - (M32 % n)
        while True:
            v = self.next_u32()
            if v < zone:
                return v % n


def layout_from_photo_key(pkey, width, height, cell=24, per_cell=6, kinds=192):
    """All wave centres and kinds for a width x height image, as (row, col, kind)."""
    out = []
    for cy in range(-(-height // cell)):
        for cx in range(-(-width // cell)):
            s = CellStream(cell_key(pkey, cx, cy))
            for _ in range(per_cell):
                y = cy * cell + s.below(cell)
                x = cx * cell + s.below(cell)
                out.append((y, x, s.below(kinds)))
    return out


if __name__ == "__main__":
    # RFC 8439 section 2.3.2 test vector for the block function.
    k = bytes(range(32)); n = bytes.fromhex("000000090000004a00000000")
    want = bytes.fromhex("10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e"
                         "d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e")
    assert chacha20_block(k, 1, n) == want, "ChaCha20 block test vector failed"
    print("ChaCha20 RFC 8439 test vector: ok")

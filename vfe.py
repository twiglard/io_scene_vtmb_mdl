#!/usr/bin/env python3
"""Reads `expressions/*.vfe`, source-2003's `flexsettinghdr_t` (public/studio.h), for the keys
the game maps to flex controllers by name. No bpy."""

import string
import struct

FS_MARKOV = 1
# vampire.dll compares names with _stricmp `1043e780`, which folds A-Z only.
_STRICMP_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def _cstr(b, o):
    return b[o:b.index(b"\0", o)].decode("latin1")


def read_flex_settings(b):
    """(key names, [(setting name, [(key index, weight)])]) off one `.vfe`, the list None for a
    markov setting. Raises ValueError on a malformed file."""
    try:
        if b[:4] != b"EFV\0":
            raise ValueError("starts %r, not EFV" % bytes(b[:4]))
        # Troika's header holds name[128], source-2003's name[64].
        for base in (0x8c, 0x4c):
            if struct.unpack_from("<i", b, base - 4)[0] == len(b):
                break
        else:
            raise ValueError("neither length field holds the file size %d" % len(b))
        nset, setidx = struct.unpack_from("<2i", b, base)
        nkeys, keyname = struct.unpack_from("<2i", b, base + 0x14)
        keys = [_cstr(b, struct.unpack_from("<i", b, keyname + 4 * i)[0])
                for i in range(nkeys)]
        settings = []
        for s in range(nset):
            so = setidx + 24 * s
            nameidx, kind, nweights, _index, _current, weightidx = \
                struct.unpack_from("<6i", b, so)
            weights = None
            if kind != FS_MARKOV:
                weights = [struct.unpack_from("<if", b, so + weightidx + 12 * k)
                           for k in range(nweights)]
                if any(not 0 <= key < nkeys for key, _w in weights):
                    raise ValueError("setting %d names a key outside the %d keys" % (s, nkeys))
            settings.append((_cstr(b, so + nameidx), weights))
        return keys, settings
    except (struct.error, IndexError) as e:
        raise ValueError("a record runs past the end of the file: %s" % e)


def keys_naming_no_controller(controllers, files):
    """{key: [setting names]} for each key weighted above 0 that names none of `controllers`.
    vampire.dll `100b5d10` sends such a key to controller 0. `files` is in load order."""
    names = {c.translate(_STRICMP_FOLD) for c in controllers}
    kept = set()
    out = {}
    for keys, settings in files:
        for name, weights in settings:
            folded = name.strip().translate(_STRICMP_FOLD)
            if weights is None or folded in kept:
                continue
            kept.add(folded)
            for key, w in weights:
                if w > 0.0 and keys[key].translate(_STRICMP_FOLD) not in names:
                    users = out.setdefault(keys[key], [])
                    if name not in users:
                        users.append(name)
    return out

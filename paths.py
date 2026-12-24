#!/usr/bin/env python3
"""Resolving a v2531 relative path against content roots, and putting files there. No bpy.

Search order comes from the engine's -game argument and is recorded nowhere on disk, so
the roots list is the caller's to state; only the candidates can be discovered.
"""

import contextlib
import errno
import os
import re

_VMT_TOKEN = re.compile(r'"([^"]*)"|(\S+)')

MODELS_DIR = "models"
MATERIALS_DIR = "materials"


class FileNotWritten(Exception):
    """`path` is the file `write_files` could not write and `reason` why. `not_restored` lists
    the files it could not give their old bytes back."""

    def __init__(self, path, reason, not_restored):
        Exception.__init__(self, "%s: %s" % (path, reason))
        self.path, self.reason, self.not_restored = path, reason, not_restored


def _file_bytes(path):
    """The bytes of the file at `path`, or None where there is none."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def _put_in_place(path, temp, data):
    """Gives `path` the bytes `data`, which the file `temp` beside it holds."""
    # Replacing one of several hard links would leave the others with the old bytes.
    if not (os.path.exists(path) and os.stat(path).st_nlink > 1):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            # Windows replaces no file that a program has open, and may still let it be written.
            pass
    _write_in_place(path, data)


def _write_in_place(path, data):
    """Gives the file at `path` the bytes `data` without replacing it."""
    with open(path, "r+b" if os.path.exists(path) else "wb") as f:
        # Before the write: Windows shortens no file that a program has mapped into memory.
        f.truncate(len(data))
        f.write(data)


def write_files(files):
    """Writes each (path, bytes) of `files`, or none of them, a symlink's target in its place.

    All of them are written whole under temporary names first, then put in place in the order
    given. Raises `FileNotWritten` where one cannot be, with every file as it was.
    """
    rows, temps, replaced, path = [], [], [], None
    try:
        for path, data in files:
            real = os.path.realpath(path)
            if os.path.exists(real) and not os.access(real, os.W_OK):
                raise PermissionError(errno.EACCES, "it is read-only")
            old = _file_bytes(real)
            temp = os.path.join(os.path.dirname(real), "%s.tmp" % os.urandom(4).hex())
            with open(temp, "xb") as f:
                temps.append(temp)
                f.write(data)
            rows.append((path, real, temp, data, old))
        for path, real, temp, data, old in rows:
            replaced.append((path, real, old))
            _put_in_place(real, temp, data)
    except OSError as exc:
        raise FileNotWritten(path, exc.strerror or str(exc), _restore(replaced)) from exc
    finally:
        for temp in temps:
            with contextlib.suppress(OSError):
                if os.path.exists(temp):
                    os.remove(temp)


def _restore(replaced):
    """Gives each (path, file, its old bytes or None for no file) back what it was. Answers the
    paths where that failed."""
    failed = []
    for path, real, old in reversed(replaced):
        try:
            now = _file_bytes(real)
            if old is None and now is not None:
                os.remove(real)
            elif now != old:
                _write_in_place(real, old)
        except OSError:
            failed.append(path)
    return failed


def root_of(path):
    """The dir that a 'models/...' path is relative to, given a file inside that tree."""
    d = os.path.dirname(os.path.abspath(path))
    while True:
        parent, base = os.path.split(d)
        if base.lower() == MODELS_DIR:
            return parent
        if parent == d:
            return None
        d = parent


def content_root(path):
    """Fallback for a file outside a models/ tree: the nearest ancestor holding one."""
    r = root_of(path)
    if r is not None:
        return r
    d = os.path.dirname(os.path.abspath(path))
    while True:
        for sub in (MODELS_DIR, MATERIALS_DIR):
            if os.path.isdir(os.path.join(d, sub)):
                return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def content_relative(path, name):
    """What follows the last `name/` component of `path`, forward-slashed, or None.

    A picked file can sit in the install, in an extraction or in a loose tree of the user's
    own, and none of those roots is knowable from the path alone; the marker component is,
    so it is what the engine-relative part gets cut from.
    """
    parts = os.path.abspath(path).replace("\\", "/").rstrip("/").split("/")
    low = [p.lower() for p in parts]
    if name.lower() not in low:
        return None
    return "/".join(parts[len(low) - low[::-1].index(name.lower()):])


def engine_paths(seq):
    """Separators normalised, blanks dropped, repeats dropped in first-seen order."""
    out = []
    for p in (seq or ()):
        p = str(p).replace("\\", "/").strip()
        if p and p not in out:
            out.append(p)
    return out


def is_same_chain(a, b):
    """Whether the engine, which ignores case, opens the same files in the same order."""
    a, b = (list(dict.fromkeys(p.lower() for p in engine_paths(x))) for x in (a, b))
    return a == b


def cdtexture_list(value, default=MODELS_DIR + "/"):
    """A `;`-separated field or a sequence, as the list the file stores.

    Never empty: a model with no directory at all resolves no material, so the default
    stands in for a field the user cleared. Each ends with a slash, since the engine puts
    the material name right after it.
    """
    out = engine_paths(value.split(";") if isinstance(value, str) else value)
    return engine_paths(p if p.endswith("/") else p + "/" for p in out or [default])


def split_list(text):
    return [p.strip() for p in str(text or "").replace(",", ";").split(";") if p.strip()]


def roots(mdl_path, game_root="", mods=(), extra=()):
    """Ordered content roots: the opened file's own tree, then the configured mods."""
    out = []
    own = content_root(mdl_path) if mdl_path else None
    # Without a game root the mod names are not paths: os.path.join("", "Vampire") is
    # relative, and abspath would then resolve it against Blender's cwd.
    mod_dirs = [os.path.join(game_root, m) for m in mods] if game_root else []
    for cand in [own] + mod_dirs + list(extra):
        if not cand:
            continue
        cand = os.path.abspath(cand)
        if os.path.isdir(cand) and cand not in out:
            out.append(cand)
    return out


def resolve(rel, roots_):
    rel = rel.replace("/", os.sep).replace("\\", os.sep).lstrip(os.sep)
    for r in roots_:
        p = os.path.join(r, rel)
        if os.path.isfile(p):
            return p
    return None


def relative(path, roots_):
    p = os.path.abspath(path)
    for r in roots_:
        if p.lower().startswith(r.lower() + os.sep):
            return p[len(r) + 1:].replace(os.sep, "/")
    return None


def companions(mdl_path, roots_, suffixes):
    """Companion candidates beside the .mdl first, then the same relative path under
    each root -- the Unofficial Patch ships .mdl without .vtx and relies on that."""
    stem = mdl_path[:-4] if mdl_path.lower().endswith(".mdl") else mdl_path
    out = [stem + s for s in suffixes]
    rel = relative(mdl_path, roots_)
    if rel:
        rel = rel[:-4] if rel.lower().endswith(".mdl") else rel
        for r in roots_:
            for s in suffixes:
                p = os.path.join(r, rel.replace("/", os.sep) + s)
                if p not in out:
                    out.append(p)
    return out


def material_stems(name, search_paths=()):
    """Extensionless material paths to try, cdtexture search paths first."""
    out = [MATERIALS_DIR + "/" + p.replace("\\", "/").strip("/") + "/" + name
           for p in (search_paths or [])]
    out.append(MATERIALS_DIR + "/" + name)
    return out


def _vmt_tokens(blob):
    """Every token of a .vmt, braces included, with // comments cut off."""
    toks = []
    for line in blob.decode("latin1").splitlines():
        q = False
        for i, ch in enumerate(line):
            if ch == '"':
                q = not q
            elif ch == "/" and not q and line[i:i + 2] == "//":
                line = line[:i]
                break
        for m in _VMT_TOKEN.finditer(line):
            toks.append(m.group(1) if m.group(1) is not None else m.group(2))
    return toks


def vmt_pairs(blob):
    """(shader, [(key, value), ...]) off a .vmt that is one flat block, else None.

    All 406 shipped `Eyes` files are: a shader name, `{`, the pairs, `}`. A nested block
    such as `Proxies` is not taken apart here.
    """
    toks = _vmt_tokens(blob)
    if len(toks) < 3 or toks[1] != "{" or toks[-1] != "}":
        return None
    body = toks[2:-1]
    if "{" in body or "}" in body or len(body) % 2:
        return None
    return toks[0].strip(), [(body[i].strip(), body[i + 1].strip())
                             for i in range(0, len(body), 2)]


def vmt_with_basetexture(blob, base):
    """The text of a .vmt, its $basetexture set to `base` unless that is None."""
    lines = blob.decode("latin1").splitlines()
    for i, line in enumerate(lines):
        toks = _vmt_tokens(line.encode("latin1"))
        if base is not None and toks and toks[0].strip().lower() == "$basetexture":
            lines[i] = '    "$basetexture" "%s"' % base
    return "\n".join(lines) + "\n"


def vmt_value(blob, *keys):
    """The value a .vmt assigns to the first of `keys` it carries, or None.

    A // outside a quoted string ends the line. Four shipped files comment one
    "$basetexture" out above the live one, so scanning the quoted tokens alone returns the
    dead value -- gio_spirit.mdl draws gio_spirit.tth where its .vmt says giospiritbody.
    The key is not always quoted: every $dudvmap in the corpus is bare, and that same scan
    sees the values and none of the names.
    """
    toks = [t for t in _vmt_tokens(blob) if t not in ("{", "}")]
    for key in keys:
        k = key.lower()
        for i in range(len(toks) - 1):
            if toks[i].strip().lower() == k:
                return toks[i + 1].strip()
    return None

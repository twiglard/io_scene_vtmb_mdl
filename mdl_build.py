"""Author a v2531 .mdl from a description of its records.  No bpy.

The rebuilder (`mdl_rebuild.py`) moves spans of a donor file: it can relocate anything it
can attribute, but it cannot add a bone, drop a sequence or change a vertex count, because
every count in the output is the count the donor already had.  This takes a list of records
per array instead, sizes each array from `len()`, and derives every count and every offset
from the layout it chose.  A description assembled from nothing emits a file that had no
donor.

Each record carries its scalar bytes with every pointer zeroed, plus its decoded children.
Authoring from nothing means supplying `DEFAULTS` for the scalars nothing has named;
re-authoring a shipped model means supplying that model's own.  The two paths differ in
where the scalars come from and nowhere else, which is what lets the corpus check a writer
whose real input is a Blender scene.

Sections whose internal structure is unimplemented are *carried*, not dropped: cloth moves
as one rigid region with its pointers recomputed (`_cloth_region`), and a cloth-bound mesh
whose vertex count changed has its three per-vertex arrays rebuilt for that count
(`_regrow_cloth`) -- or, where the edit deleted a vertex, the whole object regenerated for
the surviving particles (`_rebuild_cloth`).  `_drop_stale_cloth` is the backstop for a count
that moved without saying so.  `Desc.dropped` counts everything not carried, and `emit`
refuses unless the caller passes `drop=True`; over `gamedata\\models` nothing populates it, all 3263
procedural bones being proctype 1.

`replace_model` is the third entry point, between the two: it rewrites one existing model's
geometry mesh by mesh and keeps everything else those records hold, including per vertex the
donor's own `bonecountcode` high bits and tangent (`_carry_vertex_fields`, `_skin_key`),
which nothing in a scene supplies.  It is what an exporter calls for a mesh whose vertex
count or UV seams moved.
"""

import bisect
import math
import operator
import os
import struct
import sys

try:
    from . import cloth as cloth_mod
    from . import mdl as M
    from . import mdl_write as W
    from . import normal_table as NT
    from . import relocs as R
    from . import sections as S
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cloth as cloth_mod
    import mdl as M
    import mdl_write as W
    import normal_table as NT
    import relocs as R
    import sections as S

HDR_SIZE = 424
ALIGN = 4

# 20000, not the SDK header's 25000: CCachedRenderData's four arrays are MAXSTUDIOVERTS+1
# and all four spans agree on 20001.  SetupComputation accumulates mstudiomesh_t.numvertices
# between two StartModel calls, so the cap is per mstudiomodel_t, and a model past it passes
# every offline check and then draws nothing.  Recon §35.1.
MAXSTUDIOVERTS = 20000

# 350, not the SDK header's 1024 nor Valve's 128.  Nothing in the game validates numbones
# against it, so an over-cap file indexes client.dll's per-bone arrays out of range rather than
# being refused.  Corpus max is 343.  Measured four ways in recon §45.3.
MAXSTUDIOBONES = 350

# 20, and in no header at all.  All three vampire.dll melee walkers clamp the count
# themselves -- `if (numknockbacks >= 0x14) numknockbacks = 0x14` in
# CBaseCombatCharacter__MeleeSwingStep_vtmb 0x10343020, ..IsMeleeSwingActive_vtmb 0x103451d0
# and ..IsMeleeSwingOver_vtmb 0x10345330 -- and the two per-record entity arrays behind them
# are sized for 20: six floats at entity[i*6 + 0x2b0] and five dwords at entity[i*5 + 0x32b].
# Record 21 and up are written, pass every offline reader, and never run.  Corpus maximum is
# 17 over 1587 records, so nothing shipped reaches it.  Recon §54.1.
MAXSTUDIOKNOCKBACKS = 20

# Cloth collide StudioRender 0x2c0031a0 copies both into 16-record stack arrays and checks
# neither count, and client.dll 0x10092cfa adds up to one capsule per draw.  Shipped maximum
# is 9 capsules and 2 spheres.
CLOTH_CAPSULES_MAX = 15
CLOTH_SPHERES_MAX = 16

# A bone carrying no bit of the 0xfffc used-by mask gets no bone matrix, so anything skinned
# to it draws nothing.  0x10 is the corpus norm: 62439 of 62702 bones carry it.
BONE_USED = 0x10
# Shipped: 14147 of 14151 box bones and all 1334 attachment bones, with every ancestor. A box
# bone without 0x4 crashes vampire.dll's ComputeHitboxSurroundingBox at a prop_ragdoll spawn.
BONE_USED_BY_HITBOX = 0x4
BONE_USED_BY_ATTACHMENT = 0x8

# Every record ships as this, on all 32742 blocks of all 311 corpus models that carry an
# include -- one distinct value, no exceptions.  Nothing in the file reads it and the engine
# fills it at load, but the span has to be there: removing it crashed from a site with both
# __strcmpi operands wild.  Anomalies §L.
BONEMAP_RECORD = struct.pack("<ii", 0x0000FFFF, -1) + b"\0" * 48

# 24, not Valve's 56: Studio_FindBoneControllerByInput (client.dll:0x1008b360) matches on
# +0x14 and advances by 0x18, and its unrolled lookahead reads [EAX+0x2c] == 0x18 + 0x14,
# which closes at no other stride.  Zero of the 4464 corpus models carry a record, so only a
# writer is affected.
BONECONTROLLER_STRIDE = 24

# An added vertex sharing a triangle with one cloth object's particles becomes a particle and
# the object is regenerated, the user's decision 16. False draws every added vertex rigidly.
CLOTH_ADD_PARTICLES = True

# The hull @180/@192 `new` writes until a caller sets one; 37 of 4445 shipped models carry it.
HULL_DEFAULT = ((-16.0, -16.0, 0.0), (16.0, 16.0, 72.0))

# The scalars nothing has named, as the corpus states them.  A from-scratch caller starts
# from these; a caller re-authoring a shipped model overwrites them with that model's own.
DEFAULTS = {
    "hdr.unk144": (0.5, 0.5, 0.5),      # on 4438 of 4445 models
    # Lipsync blend-width clamp in seconds, @232 min and @236 max.  client.dll 0x100c3be0
    # clamps a phoneme's own duration into this pair whenever either phonemefilter ConVar
    # reads 0.0, so zero here shuts the window rather than meaning unset.  Four values over
    # the corpus -- (0,0) x3787, this x525, (0.08,0.10) x150, (0.08,0.105) x2.
    "hdr.phonemefilter": (0.065, 0.100),
    "hdr.unhz": (0, 0, 1),              # ints, not floats; on 4438 of 4445 models
    "seqgroup": ("default", ""),        # on every model
}


class Refused(Exception):
    """The description holds something this cannot emit.  Never degrade to a copy."""


# How many entries a message names before it counts the rest.
MAX_LISTED = 6


def listed(texts, sep=", ", limit=MAX_LISTED):
    """`texts` as "a", "a and b" or "a, b and c", the ones past `limit` as a count."""
    texts = list(texts)
    if len(texts) > limit:
        texts[limit:] = ["%d more" % (len(texts) - limit)]
    last = " and " if sep == ", " else sep + "and "
    return last.join([sep.join(texts[:-1])] * (len(texts) > 1) + texts[-1:])


def listed_by_reason(rows):
    """[(name, reason)] as text giving each reason once, after the names it holds for. The
    reason is a singular verb phrase, such as "is not parented to a bone"."""
    names = {}
    for name, why in rows:
        names.setdefault(why, {})[name] = None
    return listed(("%s%s %s" % ("" if len(got) == 1 else "each of ", listed(got), why)
                   for why, got in names.items()), "; ")


class _ClothStop(Refused):
    """A `Refused` of `_rebuild_cloth`, carrying the keyword the export asks under."""

    def __init__(self, site, text):
        Refused.__init__(self, text)
        self.site = site



def file_text(text, what="the text"):
    """`text` in Latin-1, as the file holds it."""
    try:
        return text.encode("latin1")
    except UnicodeEncodeError as e:
        raise Refused("%s %r: the file can't hold the letter %r"
                      % (what, text, text[e.start])) from None


class Out(object):
    """Chunks in emission order, plus the fixups whose values layout decides.

    A target is `(key, delta)` rather than a bare key so a fixup can name a record inside an
    array without every record needing a chunk of its own.
    """

    def __init__(self):
        self.keys = []
        self.data = {}
        self.align = {}
        self.fix = []
        self.pool = bytearray()
        self.poolat = {}
        self.pos = {}

    def add(self, key, data, align=ALIGN):
        if key in self.data:
            raise Refused("duplicate chunk %r" % key)
        self.keys.append(key)
        self.data[key] = bytearray(data)
        self.align[key] = align
        return key

    def patch(self, at, target, base=None):
        """at = (key, off).  Writes (target - base), or target itself when base is None."""
        self.fix.append((at, target, base))

    def string(self, text):
        """(key, delta) for one interned C string.  The pool is emitted last, which is also
        what satisfies relocs.POSITIVE_ONLY: those four seqdesc fields may not go negative,
        so their strings have to land after the seqdesc, and everything does."""
        if text not in self.poolat:
            self.poolat[text] = len(self.pool)
            self.pool += file_text(text) + b"\0"
        return ("strings", self.poolat[text])

    def build(self):
        self.add("strings", self.pool, 1)
        at = 0
        for k in self.keys:
            n = self.align[k]
            at += (-at) % n
            self.pos[k] = at
            at += len(self.data[k])
        buf = bytearray(at)
        for k in self.keys:
            p = self.pos[k]
            buf[p:p + len(self.data[k])] = self.data[k]
        for (ak, ao), (tk, td), base in self.fix:
            v = self.pos[tk] + td
            if base is not None:
                v -= self.pos[base[0]] + base[1]
            struct.pack_into("<i", buf, self.pos[ak] + ao, v)
        return bytes(buf)



class Rec(object):
    """Scalar bytes with every pointer field zeroed, plus whatever hangs off them."""

    __slots__ = ("raw", "name", "kids", "extra")

    def __init__(self, raw, name=None, kids=None, extra=None):
        self.raw = bytearray(raw)
        self.name = name
        self.kids = kids if kids is not None else []
        self.extra = extra if extra is not None else {}


class Desc(object):
    def __init__(self):
        self.hdr = bytearray(HDR_SIZE)
        self.name = ""
        self.checksum = 0
        self.surfaceprop = None
        self.bones = []
        self.bonecontrollers = []
        self.hitboxsets = []
        self.attachments = []
        self.includes = []
        # `emit` re-sweeps every sequence box rather than only the zero ones. Off by
        # default so a file read out of bytes keeps the boxes it shipped.
        self.refit_boxes = False
        self.refit_count = 0
        # Whether sequences have the boxes of the imported file, which only a vertex past
        # one widens.
        self.has_imported_boxes = False
        # Written over the centre of sequence 0's box where it is not None.
        self.illumposition = None
        # What `quantise` had to do, stamped the way `refit_count` is: the bones whose
        # scales it widened, by file name, and the animations already in the file that it
        # re-encoded because of them.
        self.requant_bones = []
        self.requant_carried = 0
        self.anims = []
        self.seqs = []
        self.seqgroups = []
        self.flexdescs = []
        # The flexdescs the file held when read: a slot past them was appended by the export.
        self.file_flexdesc_count = 0
        self.flexcontrollers = []
        self.flexrules = []
        self.ikchains = []
        self.mouths = []
        self.poseparams = []
        self.springbones = []
        self.bodyparts = []
        self.textures = []
        self.cdtextures = []
        self.skin = []
        # The .mdl holds no triangle list; this is carried so a scratch model can emit the
        # .vtx that does.
        self.faces = []
        self.dropped = {}

    def drop(self, what, n=1):
        if n:
            self.dropped[what] = self.dropped.get(what, 0) + n


def _cloth_region(b, mo):
    """One model's cloth as a single blob plus the offsets into it to re-aim at, or None.

    Rigid by construction: the table stores no count, so its length is how far the first
    object sits past it and that divided by `cols` is the row count every per-mesh array is
    sized by, and each object's nine payload offsets are object-relative (anomalies §B10,
    §M).  Carried whole -- holes and alignment pads included -- because nothing inside may
    move relative to anything else.
    """
    m = S.Map(b)
    tbl, rows, objs = S.cloth_objects(m, mo)
    if not objs:
        return None
    # The table's own entries are model-relative, so they are the one thing inside the
    # region that a move invalidates. Recorded per slot and recomputed at layout.
    nslot = (min(objs) - tbl) // 4
    slots = [(k, mo + m.i(tbl + k * 4)) for k in range(nslot) if m.i(tbl + k * 4)]
    lo, hi = tbl, tbl + nslot * 4
    for at in objs:
        lo, hi = min(lo, at), max(hi, at + 0x5c)
        h = {o: m.i(at + o) for o in range(0, 0x5c, 4)}
        for off, cnts, w, _what in S.CLOTH_BLOCKS:
            if h[off]:
                lo = min(lo, at + h[off])
                hi = max(hi, at + h[off] + sum(h[c] for c in cnts) * w)
    binds = {}
    mesh = mo + m.i(mo + 0x8c)
    for k in range(m.i(mo + 0x88)):
        s = mesh + k * 60
        if not m.i(s + 0x30):
            continue
        nv = m.i(s + 8) * rows
        spans = []
        for f, n in ((0x30, (nv + 3) // 4 * 4), (0x34, nv * 2), (0x38, nv * 2)):
            at = s + m.i(s + f)
            lo, hi = min(lo, at), max(hi, at + n)
            spans.append(at)
        binds[k] = (spans, m.i(s + 8))
    if lo % ALIGN:
        raise Refused("cloth region starts at %d, not %d-aligned" % (lo, ALIGN))
    return {"data": bytes(b[lo:hi]), "cols": m.i(mo + 0xc8), "table": tbl - lo,
            "rows": rows,
            "slots": [(k, at - lo) for k, at in slots],
            "meshes": dict((k, ([x - lo for x in v], n)) for k, (v, n) in binds.items())}


def _drop_stale_cloth(d):
    """Cloth on a mesh whose vertex count moved is dropped, and the drop is reported.

    `mstudiomesh_t+0x30/+0x34/+0x38` are per-vertex arrays of `rows * numvertices` entries
    and the engine reads that many whatever the array's real length is, so a carried array
    against a changed count is read past its end -- anomalies §M, where a mis-sized region
    faulted in `Cloth_BuildSpringBatches_vtmb` on render rather than on load.

    This is the backstop, not the answer: `_regrow_cloth` rebuilds the arrays for the new
    count and `replace_model` calls it, so a path that reaches here changed a count without
    saying so.
    """
    for bp in d.bodyparts:
        for mr in bp.kids:
            cl = mr.extra.get("cloth")
            if not cl:
                continue
            for k, (_spans, was) in cl["meshes"].items():
                if k < len(mr.kids) and \
                        struct.unpack_from("<i", mr.kids[k].raw, 8)[0] == was:
                    continue
                # The collision volumes stay: they name bones and no vertex, and the gather
                # at 0x2c014a00 collides them with every cloth object of the model.
                mr.extra["cloth"] = None
                d.drop("cloth on a mesh whose vertex count changed")
                break


def _regrow_cloth(mr, k, new_n):
    """Mesh `k`'s three per-vertex cloth arrays, rebuilt for a new vertex count.

    Row-major -- row r's slice starts at `numvertices * r`, recon 29.3 -- so a count change
    moves every row and the arrays cannot be carried as they stand. Each row keeps its own
    entries and a vertex the edit added takes the format's own "none": 0xff on +0x30, 0 on
    +0x34 and +0x38. Nothing in these three needs remapping, because +0x34 holds a particle
    index and +0x38 a cloth-normal index, neither of them a vertex -- but the object's own
    `vertindex` does, and `_renumber_cloth_pv` is what moves it.

    Grown arrays are appended and the three mesh fields re-aimed. Nothing inside the region
    moves: the table stores no count and every object payload offset is object-relative, so
    only the mesh pointers change, which `_emit_model` patches anyway.
    """
    cl = mr.extra.get("cloth")
    if not cl or k not in cl["meshes"]:
        return False
    spans, old_n = cl["meshes"][k]
    if old_n == new_n:
        return False
    rows, data, out = cl["rows"], bytearray(cl["data"]), []
    for at, width, none in zip(spans, (1, 2, 2), (bytes((0xff,)), bytes(2), bytes(2))):
        buf = bytearray()
        for r in range(rows):
            src = at + old_n * r * width
            buf += data[src:src + min(old_n, new_n) * width]
            buf += none * max(0, new_n - old_n)
        while len(data) % ALIGN:
            data += bytes(1)
        out.append(len(data))
        data += buf
    cl["data"] = bytes(data)
    cl["meshes"][k] = (out, new_n)
    return True


def _cloth_vertex_map(was, carry, meshes):
    """({donor model-local vertex: written model-local vertex}, every written position,
    {mesh: its written vertexoffset}).

    `carry[k]` is mesh k's donor-local index per written vertex, None where the edit added
    one, or None for the whole mesh where the partition was positional.
    """
    newof, pos_all, new_off, newoff_of = {}, [], 0, {}
    for k, (_material, verts, _tris) in enumerate(meshes):
        cmap = None if carry is None else carry[k]
        old_off = was[k][1]
        newoff_of[k] = new_off
        for j in range(len(verts)):
            o = j if cmap is None else cmap[j]
            if o is not None:
                newof[old_off + o] = new_off + j
            pos_all.append(verts[j][0])
        new_off += len(verts)
    return newof, pos_all, newoff_of


def _anchor_on_copies(cl, was, newof):
    """`newof` with a deleted vertex a row-0 particle anchors on mapped to where a surviving
    vertex of the same particle went. One side of a two-sided sheet holds every anchor, so
    deleting it would otherwise leave the other side in no cloth."""
    data, survivor = cl["data"], {}
    for k, ((own_at, p34_at, _p38_at), n) in sorted(cl["meshes"].items()):
        for j in range(n):
            w = newof.get(was[k][1] + j)
            if data[own_at + j] != 0xff and w is not None:
                p = struct.unpack_from("<H", data, p34_at + 2 * j)[0] & 0x7fff
                survivor.setdefault((data[own_at + j], p), w)
    out = dict(newof)
    for c, at in cl["slots"]:
        npart, pvoff = struct.unpack_from("<i", data, at + 0x04)[0], \
            struct.unpack_from("<i", data, at + 0x10)[0]
        if c < cl["cols"] and pvoff and npart > 0:
            for p, v in enumerate(struct.unpack_from("<%dH" % npart, data, at + pvoff)):
                if newof.get(v) is None and (c, p) in survivor:
                    out[v] = survivor[(c, p)]
    return out


def _renumber_cloth_pv(cl, newof):
    """Every cloth object's `vertindex` moved through `newof`, and how many entries moved.

    `mstudiocloth_t +0x10` is one ushort per particle naming a model-local vertex, and it is
    the only cloth field that names one -- springs, edges, faces, blends and seams all hold
    particle or edge indices. A vertex added to an earlier mesh moves every later mesh's
    `vertexoffset`, so each entry past it names a vertex shifted by the count added, and
    `ProcessMesh1_Cloth_000H` (`StudioRender 0x2c023590`) anchors the particle on whatever
    vertex that is, every frame. All rows move, one vertex list serving every LOD.

    An entry naming a vertex the edit did not keep is refused, where a positional carry
    would name a different vertex in silence; 0 of the 28 035 shipped entries over every row
    name one past their model's `numvertices`. An identity map writes nothing.
    """
    data, moved = bytearray(cl["data"]), 0
    for at in sorted(set(at for _k, at in cl["slots"])):
        npart, pvoff = struct.unpack_from("<i", data, at + 0x04)[0], \
            struct.unpack_from("<i", data, at + 0x10)[0]
        if not pvoff or npart <= 0:
            continue
        for p in range(npart):
            o = at + pvoff + 2 * p
            v = struct.unpack_from("<H", data, o)[0]
            w = newof.get(v)
            if w is None:
                raise _ClothStop(
                    "cloth_anchor_vertex_not_kept",
                    "cloth particle %d anchors on model vertex %d, which the edit did not "
                    "keep, and nothing was deleted to regenerate the object around" % (p, v))
            if w > 0xffff:
                raise _ClothStop("cloth_anchor_vertex_past_16_bits",
                                 "cloth particle %d would anchor on model vertex %d, past "
                                 "the format's 16-bit vertex index" % (p, w))
            if w != v:
                struct.pack_into("<H", data, o, w)
                moved += 1
    if moved:
        cl["data"] = bytes(data)
    return moved


def _object_end(data, at):
    """Where one cloth object's bytes end if its two seam blocks are left behind, or None.

    Over the 150 shipped objects no block overlaps another object's and the 0x58 seam block
    is the last block of all 20 row-0 objects carrying one, 0 carrying 0x54 -- so the
    object up to its last other block is one contiguous span, alignment pads included.
    """
    h = dict((o, struct.unpack_from("<i", data, at + o)[0]) for o in range(0, 0x5c, 4))
    end, seams = at + 0x5c, []
    for off, cnts, w, _what in S.CLOTH_BLOCKS:
        if h[off]:
            span = (at + h[off], at + h[off] + sum(h[c] for c in cnts) * w)
            if off in (0x54, 0x58):
                seams.append(span)
            else:
                end = max(end, span[1])
    if any(lo < end for lo, _hi in seams):
        return None
    return end


def _carry_cloth(cl, carry, meshes, newof):
    """(region, outcome) with the donor's row-0 objects carried through a delete, or None.

    Taken where every row-0 `vertindex` entry survives and no deleted vertex is bound in row
    0, so the particle set, the springs and the mass split are all still the file's own and a
    regeneration would only restate them less exactly: one with the donor's own particle set
    reproduces 4036 of `lantern`'s 6908 cloth bytes. Each object is copied as it stands with
    its `vertindex` renumbered and the two seam offsets zeroed -- a seam binds onto the
    object one row away -- and each bound mesh keeps row 0 of its three arrays, a deleted
    vertex's entry dropped and an added one drawn rigidly. Rows past 0 go: a delete forces
    the .vtx to one LOD and a row is a LOD. Every column is carried, so the one two-column
    model carries where a regeneration stops.
    """
    data, cols = cl["data"], cl["cols"]
    row0 = sorted((k, at) for k, at in cl["slots"] if k < cols)
    if not row0 or carry is None:
        return None
    ends = []
    for _k, at in row0:
        npart, pvoff = struct.unpack_from("<i", data, at + 0x04)[0], \
            struct.unpack_from("<i", data, at + 0x10)[0]
        pv = struct.unpack_from("<%dH" % npart, data, at + pvoff) \
            if pvoff and npart > 0 else ()
        if any(newof.get(v) is None for v in pv):
            return None
        ends.append(_object_end(data, at))
    if None in ends:
        return None
    rows0 = {}
    for k, ((own_at, p34_at, p38_at), old_n) in cl["meshes"].items():
        if k >= len(meshes):
            return None
        new_n = len(meshes[k][1])
        cm = carry[k] if carry[k] is not None else \
            [j if j < old_n else None for j in range(new_n)]
        gone = set(range(old_n)) - set(o for o in cm if o is not None)
        if any(data[own_at + o] != 0xff for o in gone):
            return None
        rows0[k] = [None if o is None else
                    (data[own_at + o], data[p34_at + 2 * o:p34_at + 2 * o + 2],
                     data[p38_at + 2 * o:p38_at + 2 * o + 2]) for o in cm]
    out, slots, seams = bytearray(4 * cols), [], 0
    for (k, at), end in zip(row0, ends):
        blob = bytearray(data[at:end])
        seams += bool(struct.unpack_from("<i", blob, 0x54)[0]
                      or struct.unpack_from("<i", blob, 0x58)[0])
        struct.pack_into("<2i", blob, 0x54, 0, 0)
        out += bytes(-len(out) % ALIGN)
        slots.append((k, len(out)))
        out += blob
    spans = {}
    for k, ent in sorted(rows0.items()):
        arrays = (b"".join(bytes((0xff,)) if e is None else bytes((e[0],)) for e in ent),
                  b"".join(bytes(2) if e is None else e[1] for e in ent),
                  b"".join(bytes(2) if e is None else e[2] for e in ent))
        spans[k] = []
        for arr in arrays:
            out += bytes(-len(out) % ALIGN)
            spans[k].append(len(out))
            out += arr
        spans[k] = (spans[k], len(ent))
    out += bytes(-len(out) % ALIGN)
    region = {"data": bytes(out), "cols": cols, "rows": 1, "table": 0, "slots": slots,
              "meshes": spans}
    moved = _renumber_cloth_pv(region, newof)
    return region, {"carried": True, "renumbered": moved, "rows": cl["rows"] - 1,
                    "seams": seams}


def _bound_tris(cl, meshes):
    """[(mesh, ((mesh, vertex),) * 3)] for every drawn triangle of a mesh the cloth binds,
    its corners distinct, in mesh-then-triangle order."""
    out = []
    for k in sorted(cl["meshes"]):
        if k >= len(meshes):
            continue
        for t in meshes[k][2]:
            if len(set(t)) == 3:
                out.append((k, tuple((k, v) for v in t)))
    return out


def _row0_particles(cl, carry, meshes, at_particles):
    """{(mesh, vertex): (column, particle, the file's flip bit)} of each written vertex row 0
    binds, those of `_added_at_particles` included."""
    data, out = cl["data"], {}
    for k, ((own_at, p34_at, _p38_at), old_n) in sorted(cl["meshes"].items()):
        for j in range(len(meshes[k][1]) if k < len(meshes) else 0):
            o = j if carry is None or carry[k] is None else carry[k][j]
            if (k, j) in at_particles:
                c, p34, _p38 = at_particles[(k, j)]
            elif o is None or o >= old_n or data[own_at + o] == 0xff:
                continue
            else:
                c, p34 = data[own_at + o], struct.unpack_from("<H", data, p34_at + 2 * o)[0]
            out[(k, j)] = c, p34 & 0x7fff, bool(p34 & 0x8000)
    return out


def _wind_faces_as_drawn(cl, bound, meshes, newof, pos_all):
    """The faces of each cloth object turned over where most vertices of row 0 need the other
    flip bit than the file has for them, as in a mirrored mesh. `bound` is `_row0_particles`',
    `newof` and `pos_all` are `_cloth_vertex_map`'s."""
    data, rows = bytearray(cl["data"]), {}
    for slot, at in cl["slots"]:
        rows.setdefault(slot % cl["cols"], {})[slot // cl["cols"]] = at
    for c, objects in rows.items():
        if 0 not in objects:
            continue
        obj = cloth_mod.unpack_object(data, objects[0])
        places = [None if newof.get(v) is None else pos_all[newof[v]] for v in obj["pv"]]
        normals = cloth_mod.face_normals(places, [
            f[2:5] for f in obj["faces"] if all(places[p] is not None for p in f[2:5])])
        votes = sum(1 if has_flip_bit == cloth_mod.needs_flip_bit(
                        normals[p], meshes[k][1][j][1]) else -1
                    for (k, j), (column, p, has_flip_bit) in bound.items()
                    if column == c and any(normals[p]))
        for at in set(objects.values()) if votes < 0 else ():
            num_faces, first = struct.unpack_from("<2i", data, at + 0x44)
            for q in range(at + first, at + first + 10 * num_faces, 10):
                e0, e1, p0, p1, p2 = struct.unpack_from("<5H", data, q)
                struct.pack_into("<5H", data, q, e1, e0, p0, p2, p1)
    cl["data"] = bytes(data)


def _row0_faces(cl):
    """The faces of row 0's objects, each a set of three (column, particle)."""
    return {frozenset((c, p) for p in f[2:5]) for c, at in cl["slots"] if c < cl["cols"]
            for f in cloth_mod.unpack_object(cl["data"], at)["faces"]}


def _added_at_particles(cl, carry, meshes, newof, newoff_of, sources):
    """{(mesh, vertex): (column, +0x34 entry, cloth-normal index)} of each added vertex that is
    a copy of a vertex row 0 binds: one from the same entry of `sources`, else one at the same
    place. A UV seam or a hard edge drawn through the cloth adds such copies, and each belongs
    on the particle its original is on.
    """
    if carry is None or all(None not in cm for cm in carry if cm is not None):
        return {}
    data, cols, alive = cl["data"], cl["cols"], {}
    for c, at in cl["slots"]:
        if c < cols:
            npart, pvoff = struct.unpack_from("<i", data, at + 0x04)[0], \
                struct.unpack_from("<i", data, at + 0x10)[0]
            pv = struct.unpack_from("<%dH" % npart, data, at + pvoff) \
                if pvoff and npart > 0 else ()
            alive[c] = {p for p, v in enumerate(pv) if newof.get(v) is not None}
    of_source, at_place, added = {}, {}, []
    for k in sorted(cl["meshes"]):
        if k >= len(meshes):
            continue
        (own_at, p34_at, p38_at), old_n = cl["meshes"][k]
        for j, vert in enumerate(meshes[k][1]):
            o = carry[k][j] if carry[k] is not None else j if j < old_n else None
            source = None if sources is None else sources[newoff_of[k] + j]
            if o is None:
                added.append(((k, j), source, tuple(vert[0])))
                continue
            c = data[own_at + o] if o < old_n else 0xff
            p34 = struct.unpack_from("<H", data, p34_at + 2 * o)[0] if o < old_n else 0
            if p34 & 0x7fff in alive.get(c, ()):
                entry = c, p34, struct.unpack_from("<H", data, p38_at + 2 * o)[0]
                if source is not None:
                    of_source.setdefault(source, entry)
                at_place.setdefault(tuple(vert[0]), entry)
    found = {a: of_source.get(source, at_place.get(place)) for a, source, place in added}
    return {a: entry for a, entry in found.items() if entry is not None}


def _bind_added(cl, entries):
    """Row 0's three per-vertex arrays of `cl` with `_added_at_particles`' `entries` in them."""
    data = bytearray(cl["data"])
    for (k, j), (c, p34, p38) in entries.items():
        own_at, p34_at, p38_at = cl["meshes"][k][0]
        data[own_at + j] = c
        struct.pack_into("<H", data, p34_at + 2 * j, p34)
        struct.pack_into("<H", data, p38_at + 2 * j, p38)
    cl["data"] = bytes(data)


def _promote_added(cl, carry, meshes, newof, at_particles, on_rigid=()):
    """([(mesh, vertex)] of the added vertices that become particles, {why: count} of those
    that touch cloth and stay rigid) -- the user's decision 16.

    Added vertices joined through shared triangles form one group. A group touching the
    surviving particles of exactly one cloth object is promoted; one touching none stays
    rigid unreported, which is any addition outside the cloth. A promoted vertex has to sit
    in a triangle whose every corner is cloth or promoted, or it would be a particle in no
    face and nothing would tie it to the sheet. The added vertices in `at_particles`, which
    `_added_at_particles` made, are cloth already, and those in `on_rigid` stay rigid unreported.
    """
    if carry is None:
        return [], {}
    data, cols, slots = cl["data"], cl["cols"], dict(cl["slots"])
    alive = {}
    for c in range(cols):
        at = slots.get(c)
        if at is None:
            continue
        npart = struct.unpack_from("<i", data, at + 0x04)[0]
        pvoff = struct.unpack_from("<i", data, at + 0x10)[0]
        pv = struct.unpack_from("<%dH" % npart, data, at + pvoff) \
            if pvoff and npart > 0 else ()
        alive[c] = set(p for p in range(len(pv)) if newof.get(pv[p]) is not None)
    col_of, added = {}, []
    for k in sorted(cl["meshes"]):
        if k >= len(meshes):
            continue
        (own_at, p34_at, _p38_at), old_n = cl["meshes"][k]
        cm = carry[k] if carry[k] is not None else \
            [j if j < old_n else None for j in range(len(meshes[k][1]))]
        for j, o in enumerate(cm):
            if (k, j) in at_particles:
                col_of[(k, j)] = at_particles[(k, j)][0]
                continue
            if o is None:
                if (k, j) not in on_rigid:
                    added.append((k, j))
                continue
            c = data[own_at + o] if o < old_n else 0xff
            if c in alive and \
                    struct.unpack_from("<H", data, p34_at + 2 * o)[0] & 0x7fff in alive[c]:
                col_of[(k, j)] = c
    if not added:
        return [], {}
    tris, parent = _bound_tris(cl, meshes), dict((a, a) for a in added)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for _k, vs in tris:
        new = [v for v in vs if v in parent]
        for a in new[1:]:
            ra, rb = find(new[0]), find(a)
            if ra != rb:
                parent[ra] = rb
    groups, touched = {}, {}
    for a in added:
        groups.setdefault(find(a), []).append(a)
    for _k, vs in tris:
        new = [v for v in vs if v in parent]
        if new:
            touched.setdefault(find(new[0]), set()).update(
                col_of[v] for v in vs if v in col_of)
    rigid, cand = {}, set()
    for r, members in groups.items():
        cs = touched.get(r)
        if not cs:
            continue
        if not CLOTH_ADD_PARTICLES:
            why = "CLOTH_ADD_PARTICLES is off"
        elif len(cs) > 1:
            why = "shares triangles with more than one cloth object"
        elif cols != 1:
            why = ("this model's cloth table is %d columns wide and a regeneration emits one"
                   % cols)
        else:
            cand.update(members)
            continue
        rigid[why] = rigid.get(why, 0) + len(members)
    while cand:
        held = set()
        for _k, vs in tris:
            if all(v in col_of or v in cand for v in vs):
                held.update(v for v in vs if v in cand)
        drop = cand - held
        if not drop:
            break
        why = "in no triangle whose every corner is cloth"
        rigid[why] = rigid.get(why, 0) + len(drop)
        cand = held
    return sorted(cand), rigid


def _with_rigid(outcome, rigid):
    """`outcome` with the count of added vertices drawn rigidly beside it, and why."""
    if not rigid:
        return outcome
    out = dict(outcome or {"renumbered": 0})
    out["rigid"] = sum(rigid.values())
    out["why"] = sorted(rigid.items())
    return out


def _promoted_bind(cl, meshes, promote, bound, keep, pos, newoff_of, flips, file_faces,
                   sources=None):
    """The `added` argument `cloth.rebuild` takes for the promoted vertices.

    A promoted vertex at the position of a particle binds to it, the way a seam's
    duplicates share one: 18 998 of the 25 564 named shipped particles are named by
    vertices disagreeing about the flip bit. The face set is the particle image of the
    drawn triangles whose corners are all bound, each in the drawn copy with the most flip
    bits, the first on a tie -- which gives the winding of 20 430 of 20 430 shipped faces. A
    copy whose corners have none is the back of the sheet, so a face drawn from the back
    alone is listed the other way round, as its neighbours are.

    The bit of a promoted vertex follows from those faces and the normals of its copies,
    `file_faces` being the file's, over indices into `keep`, and `sources` `_rebuild_cloth`'s.
    Where one bool covers the model it is that.
    """
    whole = isinstance(flips, bool)
    pmap = dict((p, i) for i, p in enumerate(keep))
    part_of, flip_of = {}, {}
    for k, j, p, flip, _n38 in bound:
        part_of[(k, j)] = pmap[p]
        flip_of[(k, j)] = flip
    at_pos, apv, apos, new = {}, [], [], set()
    places = cloth_mod.joined_places([tuple(p) for p in pos] + [
        tuple(meshes[k][1][j][0]) for k, j in promote])
    for i, xyz in enumerate(places[:len(pos)]):
        at_pos.setdefault(xyz, i)
    for (k, j), xyz in zip(promote, places[len(pos):]):
        i = at_pos.get(xyz)
        if i is None:
            w = newoff_of[k] + j
            if w > 0xffff:
                raise _ClothStop("new_cloth_anchor_vertex_past_16_bits",
                                 "a new cloth particle would anchor on model vertex %d, "
                                 "past the format's 16-bit vertex index" % w)
            i = len(keep) + len(apv)
            apv.append(w)
            apos.append(xyz)
            at_pos[xyz] = i
            new.add(i)
        part_of[(k, j)] = i
    tris = _bound_tris(cl, meshes)
    if flips is not None:
        for k, j in promote:
            flip = flips if whole else flips[newoff_of[k] + j]
            if flip is not None:
                flip_of[(k, j)] = flip
    left = set(promote) - set(flip_of)
    while left:
        votes = {}
        for _k, vs in tris:
            for v in vs:
                if v in left:
                    votes.setdefault(v, []).extend(flip_of[u] for u in vs if u in flip_of)
        votes = dict((v, b) for v, b in votes.items() if b)
        if not votes:
            break
        for v, b in votes.items():
            yes = sum(b)
            flip_of[v] = b[0] if 2 * yes == len(b) else 2 * yes > len(b)
            left.discard(v)
    for v in left:
        flip_of[v] = False
    copies, order = {}, []
    for _k, vs in tris:
        if not all(v in part_of for v in vs):
            continue
        ps = tuple(part_of[v] for v in vs)
        if len(set(ps)) < 3:
            continue
        key, nf = frozenset(ps), sum(flip_of[v] for v in vs)
        if nf < 2 and not whole:
            nf, ps = 3 - nf, (ps[0], ps[2], ps[1])
        if key not in copies:
            order.append(key)
            copies[key] = (nf, ps)
        elif nf > copies[key][0]:
            copies[key] = (nf, ps)
    faces = [copies[key][1] for key in order]
    stray = new - set(i for f in faces for i in f)
    if stray:
        raise _ClothStop("new_cloth_particles_in_no_cloth_triangle",
                         "%d new cloth particles sit in no triangle whose corners are all "
                         "cloth" % len(stray))
    if not whole:
        in_file = {frozenset(f): f for f in file_faces}
        normals = cloth_mod.face_normals([*pos, *apos],
                                         [in_file.get(frozenset(f), f) for f in faces])
        copy_of = {(k, j): newoff_of[k] + j if sources is None else sources[newoff_of[k] + j]
                   for k, (_material, verts, _tris) in enumerate(meshes)
                   for j in range(len(verts))}
        drawn_with = cloth_mod.summed_normals(
            copy_of.values(), [v[1] for _material, verts, _tris in meshes for v in verts])
        for k, j in promote:
            flip_of[(k, j)] = cloth_mod.needs_flip_bit(normals[part_of[(k, j)]],
                                                       drawn_with[copy_of[(k, j)]])
    return {"pv": apv, "pos": apos, "faces": faces,
            "bound": [(k, j, part_of[(k, j)], flip_of[(k, j)]) for k, j in promote]}


def _rebuild_cloth(mr, was, carry, meshes, flips=None, sources=None, cloth_tris=None,
                   old_vb=None, rigid_sources=()):
    """The model's row-0 cloth object regenerated for the survivors of a geometry edit.

    Where nothing was deleted and the drawn triangles are still the faces, the per-vertex arrays
    are regrown for the new counts, `_added_at_particles` bound and every object's `vertindex`
    renumbered through the edit, which is the whole of it: returns None where no entry
    moved and {"renumbered": entries moved} where one did. Where a delete took no particle's
    anchor, no vertex row 0 binds and no face, `_carry_cloth` keeps the row-0 objects and says
    so with {"carried": True, ...}.
    Otherwise a dict of what the regeneration dropped and, under "promoted", how many added
    vertices `_promote_added` made particles, with the number of cloth faces that have one of
    them under "promoted_faces". Added vertices touching cloth and drawn rigidly come back as
    "rigid" and "why" on any of the three. The faces of a mirrored mesh are turned over first.

    Which vertices simulate is a per-vertex authored fact with no scene representation, so
    the particle set comes from the file's own binding and never from the mesh: the 84
    shipped binding blocks sit on meshes holding 170 190 vertices between them and 31 008,
    18.2%, are row-0 particles.  A row is a LOD and a rebuild already cuts the written .vtx
    to one, so one row is emitted -- which loses an upper seam on the 20 of 61 row-0 objects
    that carry one, 0 carrying a lower one.

    `flips` is the scene's normal flip per WRITTEN model-local vertex, a bool covering every
    one of them, or None to keep the bit the file carries, in the list too.  Bit 15 of
    +0x34 is a per-vertex authored fact the scene holds as an attribute, so a rebuild reading
    the donor's would discard an edit made in the same session as the geometry one.  `sources` is
    the scene vertex each written one comes from, in the same order, or None.  `cloth_tris` is
    each mesh's triangles for the face list, where they differ from the drawn ones. An added
    vertex that comes from one of `rigid_sources` stays rigid.
    `old_vb` is the file's vertices, or None.  With it, a bit the file's vertex had is changed
    where the written normal is on the other side of the cloth.
    """
    cl = mr.extra.get("cloth")
    if not cl:
        return None
    lost = [k for k in range(len(meshes))
            if carry is not None and carry[k] is not None
            and was[k][0] > sum(1 for o in carry[k] if o is not None)]
    newof, pos_all, newoff_of = _cloth_vertex_map(was, carry, meshes)
    newof = _anchor_on_copies(cl, was, newof)
    at_particles = _added_at_particles(cl, carry, meshes, newof, newoff_of, sources)
    on_rigid = {(k, j) for k in range(len(meshes)) for j in range(len(meshes[k][1]))
                if sources[newoff_of[k] + j] in rigid_sources} if sources else ()
    promote, rigid = _promote_added(cl, carry, meshes, newof, at_particles, on_rigid)
    for_faces = meshes if cloth_tris is None else [
        (material, verts, tris) for (material, verts, _drawn), tris in zip(meshes, cloth_tris)]
    in_row0, file_data = _row0_particles(cl, carry, meshes, at_particles), cl["data"]
    _wind_faces_as_drawn(cl, in_row0, meshes, newof, pos_all)
    stands_on = {**{at: x[:2] for at, x in in_row0.items()}, **{at: (0, at) for at in promote}}
    drawn, beside_rigid = set(), set()
    for _k, t in _bound_tris(cl, for_faces):
        f = frozenset(stands_on[v] for v in t if v in stands_on)
        if len(f) == 3 and len({c for c, _p in f}) == 1:
            drawn.add(f)
        elif any(v not in stands_on and carry and carry[v[0]] and carry[v[0]][v[1]] is None
                 for v in t):
            beside_rigid.update(f)
    # A face that an added rigid vertex splits still holds its particles together.
    split = {f for f in _row0_faces(cl) - drawn if f <= beside_rigid}
    is_redrawn = drawn | split != _row0_faces(cl)
    if not lost and not is_redrawn:
        for k, (_material, verts, _tris) in enumerate(meshes):
            _regrow_cloth(mr, k, len(verts))
        _bind_added(cl, at_particles)
        moved = _renumber_cloth_pv(cl, newof)
        return _with_rigid({"renumbered": moved} if moved else None, rigid)
    carried = None if is_redrawn else _carry_cloth(cl, carry, meshes, newof)
    if carried is not None:
        mr.extra["cloth"], outcome = carried
        _bind_added(mr.extra["cloth"], at_particles)
        return _with_rigid(outcome, rigid)
    if cl["cols"] != 1:
        raise _ClothStop(
            "cloth_table_wider_than_one_column",
            "this model has %d cloths, and an export can fit the file's cloth to a mesh whose "
            "cloth was edited only where the model has one" % cl["cols"])
    at = dict(cl["slots"]).get(0)
    if at is None:
        raise _ClothStop("cloth_table_without_row_0_object",
                         "this model's cloth table has no row-0 object, and row 0 is the "
                         "row the scene holds")
    data = cl["data"]
    obj = cloth_mod.unpack_object(data, at)
    npart = obj[0x04]
    alive, bound = set(p for p in range(npart) if newof.get(obj["pv"][p]) is not None), []
    if old_vb:
        old = [struct.unpack_from("<6f", old_vb, i + 12) for i in range(0, len(old_vb), 44)]
        in_file = cloth_mod.face_normals([old[v][:3] for v in obj["pv"]], [
            f[2:5] for f in cloth_mod.unpack_object(file_data, at)["faces"]])
        normals = cloth_mod.face_normals(
            [None if newof.get(v) is None else pos_all[newof[v]] for v in obj["pv"]],
            [f[2:5] for f in obj["faces"] if alive.issuperset(f[2:5])])
    for k in sorted(cl["meshes"]):
        (own_at, p34_at, p38_at), old_n = cl["meshes"][k]
        cmap = None if carry is None else carry[k]
        for j in range(len(meshes[k][1])):
            o = j if cmap is None else cmap[j]
            if (k, j) in at_particles:
                _c, raw, n38 = at_particles[(k, j)]
            elif o is None or o >= old_n or data[own_at + o] == 0xff:
                continue
            else:
                raw = struct.unpack_from("<H", data, p34_at + o * 2)[0]
                n38 = struct.unpack_from("<H", data, p38_at + o * 2)[0]
            if raw & 0x7fff not in alive:
                continue
            flip = flips[newoff_of[k] + j] if isinstance(flips, list) else flips
            if flip is None:
                flip = bool(raw & 0x8000)
                p = raw & 0x7fff
                if old_vb and o is not None and any(normals[p]):
                    flip ^= (cloth_mod.needs_flip_bit(normals[p], meshes[k][1][j][1])
                             != cloth_mod.needs_flip_bit(in_file[p], old[was[k][1] + o][3:]))
            bound.append((k, j, raw & 0x7fff, flip, n38))
    alive -= {p for f in obj["faces"] for p in f[2:5]
              if p >= obj[0x08]} - {p for f in drawn | split for _c, p in f}
    bound = [b for b in bound if b[2] in alive]
    keep = sorted(alive)
    pv_new = [newof[obj["pv"][p]] for p in keep]
    pos = [pos_all[v] for v in pv_new]
    index = {p: i for i, p in enumerate(keep)}
    added = _promoted_bind(cl, for_faces, promote, bound, keep, pos, newoff_of, flips,
                           [[index[p] for p in f[2:5]] for f in obj["faces"]
                            if index.keys() >= set(f[2:5])], sources) if is_redrawn else None
    if added:
        added["faces"] += [tuple(index[p] for p in f[2:5]) for f in obj["faces"]
                           if frozenset((0, p) for p in f[2:5]) in split]
    try:
        c, bind, counts = cloth_mod.rebuild(obj, keep, pv_new, pos, bound, added=added)
    except cloth_mod.Refused as e:
        # Its one raise is the face list emptied by the edit.
        raise _ClothStop("every_cloth_face_lost_a_corner", str(e))
    full = {}
    for k in sorted(cl["meshes"]):
        if counts["unpinned"] and k not in bind:
            continue
        ent = [None] * len(meshes[k][1])
        for v, e in bind.get(k, {}).items():
            ent[v] = e
        full[k] = ent
    mr.extra["cloth"] = cloth_mod.region(cloth_mod.pack(c), c.numparticles, full)
    counts["rows"] = cl["rows"] - 1
    if promote:
        promoted = {p for _k, _v, p, _flip in added["bound"]}
        counts["promoted"] = len(promote)
        counts["promoted_faces"] = sum(not promoted.isdisjoint(f) for f in added["faces"])
    return _with_rigid(counts, rigid)


def _sized(b, base, cnt_off, idx_off, stride):
    """A model-relative array carried verbatim: its bytes, or b'' when the count is 0."""
    n, at = struct.unpack_from("<i", b, base + cnt_off)[0], \
        struct.unpack_from("<i", b, base + idx_off)[0]
    if n <= 0 or not at:
        return b""
    return bytes(b[base + at:base + at + n * stride])


def _z(raw, *offs):
    """Zero the pointer fields: a scalar template must carry no stale offset."""
    b = bytearray(raw)
    for o in offs:
        struct.pack_into("<i", b, o, 0)
    return b



def from_bytes(b):
    """A Desc holding everything this can author, and a count of everything it cannot."""
    if b[:4] != b"IDST":
        raise Refused("not IDST")

    def i(o):
        return struct.unpack_from("<i", b, o)[0]

    def s(o):
        if o <= 0 or o >= len(b):
            return None
        e = b.find(b"\0", o)
        return b[o:e if e >= 0 else len(b)].decode("latin1")

    d = Desc()
    d.hdr = bytearray(b[:HDR_SIZE])
    d.checksum = i(8)
    e = b.find(b"\0", 12)
    d.name = b[12:e if 0 <= e < 140 else 140].decode("latin1")
    d.surfaceprop = s(i(392))

    nb, bi = i(240), i(244)
    for k in range(nb):
        o = bi + k * 160
        r = Rec(_z(b[o:o + 160], 0x00, 0x90, 0x98), s(o + i(o)))
        r.extra["surfaceprop"] = s(o + i(o + 0x98)) if i(o + 0x98) else None
        if i(o + 0x8c) == 1:
            at = o + i(o + 0x90)
            r.extra["proc"] = bytes(b[at:at + 176])
        elif i(o + 0x8c):
            # Only proctype 1 has a measured record; another value sizes nothing, so the
            # helper goes and the bone stays.
            struct.pack_into("<i", r.raw, 0x8c, 0)
            d.drop("procedural bone, proctype %d" % i(o + 0x8c))
        d.bones.append(r)

    for k in range(i(248)):
        bc = i(252) + k * BONECONTROLLER_STRIDE
        d.bonecontrollers.append(Rec(b[bc:bc + BONECONTROLLER_STRIDE]))

    for k in range(i(256)):
        o = i(260) + k * 12
        boxes = [Rec(b[o + i(o + 8) + j * 32:o + i(o + 8) + (j + 1) * 32])
                 for j in range(i(o + 4))]
        d.hitboxsets.append(Rec(_z(b[o:o + 12], 0x00, 0x08), s(o + i(o)), boxes))

    for k in range(i(328)):
        o = i(332) + k * 60
        d.attachments.append(Rec(_z(b[o:o + 60], 0x00), s(o + i(o))))

    for k in range(i(404)):
        o = i(408) + k * 116
        d.includes.append(Rec(_z(b[o:o + 116], 0x00, 0x10), s(o + i(o))))

    for k in range(i(264)):
        o = i(268) + k * 72
        r = Rec(_z(b[o:o + 72], 0x00, 0x14, 0x30, 0x38), s(o + i(o)))
        mv = o + i(o + 0x14)
        r.extra["movements"] = [bytes(b[mv + j * 44:mv + (j + 1) * 44])
                                for j in range(i(o + 0x10))]
        nf, blk = i(o + 0x0c), o + i(o + 0x30)
        r.extra["block"] = bytes(b[blk:blk + _block_len(b, blk, nb, nf)]) if nf > 0 else b""
        r.extra["block_bones"] = nb
        if i(o + 0x38):
            # mstudioikrule_t has no measured stride, so the payload cannot be sized and
            # carried. No shipped file reaches this: all 4464 read ikruleindex 0.
            raise Refused("%s: animation %d has %d IK rules, which this addon cannot carry over"
                          % (d.name, k, i(o + 0x34)))
        d.anims.append(r)

    for k in range(i(272)):
        o = i(276) + k * 764
        has_knockbacks = i(o + 0x2c4) > 0
        r = Rec(_z(b[o:o + 764], 0x000, 0x004, 0x018, 0x298, 0x2c8, 0x2dc, 0x2e4, 0x2e8, 0x2ec,
                   *((0x2bc, 0x2c0) if has_knockbacks else ())), s(o + i(o)))
        r.extra["activity"] = s(o + i(o + 4)) if i(o + 4) else None
        ev = o + i(o + 0x18)
        r.extra["events"] = [bytes(b[ev + j * 76:ev + (j + 1) * 76])
                             for j in range(i(o + 0x14))]
        na = i(o + 0x294)
        r.extra["autolayers"] = ([i(o + i(o + 0x298) + j * 4) for j in range(na)]
                                 if 0 < na < 64 else [])
        # vampire.dll 103ea982 skips a sequence with no knockbacks. Its two words hold no table
        # but studiomdl's write cursor, and stay as they are in `raw`.
        r.extra["hitvolumes"] = _sized(b, o, 0x2bc, 0x2c0, 24) if has_knockbacks else b""
        kbs = []
        kb = o + i(o + 0x2c8)
        for j in range(max(0, i(o + 0x2c4))):
            rec = kb + j * 188
            names = []
            for g in range(4):
                for t in range(4):
                    v = i(rec + 0x78 + (g * 4 + t) * 4)
                    names.append(s(rec + v) if t < min(abs(i(rec + 0x28 + g * 4)), 4) else None)
            kbs.append(Rec(_z(b[rec:rec + 188], *[0x78 + t * 4 for t in range(16)]),
                           None, None, {"names": names}))
        r.extra["knockbacks"] = kbs
        for f, nm in ((0x2dc, "dodge"), (0x2e4, "block"),
                      (0x2e8, "seq2e8"), (0x2ec, "seq2ec")):
            r.extra[nm] = s(o + i(o + f)) if i(o + f) > 0 else None
        d.seqs.append(r)

    for k in range(i(284)):
        o = i(288) + k * 16
        d.seqgroups.append(Rec(_z(b[o:o + 16], 0x00, 0x04),
                               s(o + i(o)) or "", None, {"name": s(o + i(o + 4)) or ""}))

    for k in range(i(344)):
        o = i(348) + k * 4
        d.flexdescs.append(Rec(_z(b[o:o + 4], 0x00), s(o + i(o))))
    d.file_flexdesc_count = len(d.flexdescs)
    for k in range(i(352)):
        o = i(356) + k * 20
        # +0x00 is sztypeindex and +0x04 sznameindex, not the other way round.
        d.flexcontrollers.append(Rec(_z(b[o:o + 20], 0x00, 0x04), s(o + i(o + 4)),
                                     None, {"type": s(o + i(o))}))
    for k in range(i(360)):
        o = i(364) + k * 12
        ops = o + i(o + 8)
        d.flexrules.append(Rec(_z(b[o:o + 12], 0x08), None, None,
                               {"ops": bytes(b[ops:ops + i(o + 4) * 8])}))
    for k in range(i(368)):
        o = i(372) + k * 16
        li = o + i(o + 0x0c)
        d.ikchains.append(Rec(_z(b[o:o + 16], 0x00, 0x0c), s(o + i(o)), None,
                              {"links": bytes(b[li:li + i(o + 8) * 28])}))
    for k in range(i(376)):
        d.mouths.append(Rec(b[i(380) + k * 20:i(380) + (k + 1) * 20]))
    for k in range(i(384)):
        o = i(388) + k * 20
        d.poseparams.append(Rec(_z(b[o:o + 20], 0x00), s(o + i(o))))
    for k in range(i(396)):
        d.springbones.append(Rec(b[i(400) + k * 28:i(400) + (k + 1) * 28]))

    for bp in range(i(320)):
        p = i(324) + bp * 16
        models = []
        mi = p + i(p + 0xc)
        for md in range(i(p + 4)):
            mo = mi + md * 224
            nv, nmesh, ft = i(mo + 0x90), i(mo + 0x88), i(mo + 0x9c)
            stride = R.VERTEX_STRIDE.get(ft)
            if nv and stride is None:
                raise Refused("model filetype %d has no vertex stride" % ft)
            meshes = []
            mesh = mo + i(mo + 0x8c)
            for k in range(nmesh):
                so = mesh + k * 60
                flexes = []
                fx = so + i(so + 0x14)
                for r in range(i(so + 0x10)):
                    f = fx + r * 32
                    n, at = i(f + 0x14), f + i(f + 0x18)
                    w = 8 if i(f + 0x1c) else 20
                    flexes.append(Rec(_z(b[f:f + 32], 0x18), None, None,
                                      {"payload": bytes(b[at:at + n * w])}))
                meshes.append(Rec(_z(b[so:so + 60], 0x04, 0x14, 0x30, 0x34, 0x38),
                                  None, flexes))
            eyes = []
            for k in range(i(mo + 0xc0)):
                eo = mo + i(mo + 0xc4) + k * 140
                eyes.append(Rec(b[eo:eo + 140]))
            vi, ti = mo + i(mo + 0x94), mo + i(mo + 0x98)
            r = Rec(_z(b[mo:mo + 224], 0x8c, 0x94, 0x98, 0xc4, 0xcc, 0xd4, 0xdc),
                    None, meshes,
                    {"verts": bytes(b[vi:vi + nv * (stride or 0)]),
                     "tangents": bytes(b[ti:ti + nv * 16]), "eyes": eyes,
                     "cloth": _cloth_region(b, mo),
                     "clothcollide": _sized(b, mo, 0xd0, 0xd4, 36),
                     "clothsphere": _sized(b, mo, 0xd8, 0xdc, 20)})
            models.append(r)
        d.bodyparts.append(Rec(_z(b[p:p + 16], 0x00, 0x0c), s(p + i(p)), models))

    for k in range(i(292)):
        o = i(296) + k * 20
        d.textures.append(Rec(_z(b[o:o + 20], 0x00), s(o + i(o))))
    d.cdtextures = [s(i(i(304) + k * 4)) for k in range(i(300))]
    nref, nfam = i(308), i(312)
    d.skin = [[struct.unpack_from("<h", b, i(316) + (f * nref + r) * 2)[0]
               for r in range(nref)] for f in range(nfam)]
    return d


def _block_len(b, blk, numbones, numframes):
    """How far one animation's mstudioanim_t array plus its RLE streams reaches.

    The array has no length field; its extent is the furthest byte any of its channels
    reaches, which is what studiomdl's own packing makes contiguous.
    """
    end = blk + numbones * 32
    for j in range(numbones):
        e = blk + j * 32
        for c in range(7):
            off = struct.unpack_from("<i", b, e + 4 + c * 4)[0]
            if not off:
                continue
            at = e + off
            n = 0
            while n < numframes:
                valid, total = b[at], b[at + 1]
                at += 2 + valid * 2
                if total <= 0:
                    break
                n += total
            end = max(end, at)
    return end - blk



def model_vertex_counts(d):
    """(bodypart index, model name, numvertices) per mstudiomodel_t, in emission order.

    The count is the one `_emit_model` writes at +0x90, so a guard on it and the field
    cannot disagree.
    """
    out = []
    for i, bp in enumerate(d.bodyparts):
        for mr in bp.kids:
            name = bytes(mr.raw[0:128]).split(b"\0")[0].decode("latin1", "replace")
            out.append((i, name, len(mr.extra.get("tangents") or b"") // 16))
    return out


def cloth_volume_counts(d):
    """(bodypart name, capsules, spheres) per bodypart: the most any one of its submodels
    carries, since the engine draws one submodel per bodypart and gathers all of their volumes
    into one list.  Summed, these are the most collide is ever handed."""
    out = []
    for i, bp in enumerate(d.bodyparts):
        caps = max((len(mr.extra.get("clothcollide") or b"") // 36 for mr in bp.kids), default=0)
        sphs = max((len(mr.extra.get("clothsphere") or b"") // 20 for mr in bp.kids), default=0)
        out.append((bp.name if bp.name else str(i), caps, sphs))
    return out


def cloth_volumes_past_limit(d):
    """[(kind, limit, text)] for "capsule" and "sphere" where a model with cloth draws more
    of them at once than the game's stack array holds."""
    if not any(mr.extra.get("cloth") for r in d.bodyparts for mr in r.kids):
        return []
    counts = cloth_volume_counts(d)
    out = []
    for k, what, limit in ((1, "capsule", CLOTH_CAPSULES_MAX), (2, "sphere", CLOTH_SPHERES_MAX)):
        n = sum(c[k] for c in counts)
        if n <= limit:
            continue
        split = [c for c in counts if c[k]]
        out.append((what, limit,
                    "the model draws up to %d cloth %ss at once against %d the game has room "
                    "for. It never checks the count%s, so the ones past it overwrite other "
                    "memory of the game%s. Delete %s, or put them on models of one bodypart, of "
                    "which the game draws one at a time"
                    % (n, what, limit,
                       ", and the game adds one capsule of its own" if k == 1 else "",
                       "" if len(split) < 2 else " (%s)" % listed(
                           "%s %d" % (c[0], c[k]) for c in split),
                       "one" if n - limit == 1 else "%d of them" % (n - limit))))
    return out


def _check_cloth_volumes(d):
    over = cloth_volumes_past_limit(d)
    if over:
        raise Refused(over[0][2])


STUDIOHDR_FLAGS_CLOTH = 0x0400


def _stamp_cloth_flag(d):
    """`studiohdr_t.flags` bit 0x400 is what gets the model a StudioRender instance handle.

    `engine.dll 0x200a7d35` tests it on the header and only then calls `IStudioRender`
    vtable slot 38 to allocate a handle, storing it at `ModelInstance_t +0x0a`.  Without
    one the handle stays 0xffff, and the mesh-draw dispatcher `StudioRender.dll
    0x2c01aaf0` compares exactly that at `0x2c01ab39` and takes the Plain half of
    `g_SoftwareProcessFunc` whatever the `.vtx` cloth bit says -- so the cloth object is
    built and stepped and nothing on screen moves.  Over the 4445-model corpus the bit and
    a cloth object are the same set with no exceptions: 60 of 60 models that bind a mesh to
    cloth carry it, and 4385 of 4385 that do not, leave it clear.

    Derived rather than authored, so a writer cannot forget it.  Cleared as well as set:
    dropping the last cloth region has to clear the bit or the engine hands out a handle
    for a model with nothing to put in it.
    """
    fl = struct.unpack_from("<i", d.hdr, 228)[0]
    has = any(mr.extra.get("cloth") for r in d.bodyparts for mr in r.kids)
    fl = (fl | STUDIOHDR_FLAGS_CLOTH) if has else (fl & ~STUDIOHDR_FLAGS_CLOTH)
    struct.pack_into("<i", d.hdr, 228, fl)


def emit(d, checksum=None, drop=False):
    """Bytes for the description.  Every count comes from a len() and every offset from
    where its target landed, so a description with a record added emits a valid file.

    `drop` is the caller stating it accepts losing whatever `Desc.dropped` names.  Without
    it a description carrying cloth is refused rather than quietly emitted without it.
    """
    _drop_stale_cloth(d)
    if d.dropped and not drop:
        raise Refused("description drops %s"
                      % ", ".join("%s x%d" % (k, v) for k, v in sorted(d.dropped.items())))
    _check_blocks(d)
    if len(d.bones) > MAXSTUDIOBONES:
        raise Refused("the model would have %d bones, and the game has room for %d "
                      "(MAXSTUDIOBONES)" % (len(d.bones), MAXSTUDIOBONES))
    over_kb = [(k, r) for k, r in enumerate(d.seqs)
               if len(r.extra.get("knockbacks") or []) > MAXSTUDIOKNOCKBACKS]
    if over_kb:
        k, r = over_kb[0]
        raise Refused("sequence %r carries %d knockback records against "
                      "MAXSTUDIOKNOCKBACKS %d, and every melee walk clamps at that, so the "
                      "records past it are written and never run"
                      % (r.name if r.name else k,
                         len(r.extra["knockbacks"]), MAXSTUDIOKNOCKBACKS))
    counts = model_vertex_counts(d)
    over = [c for c in counts if c[2] > MAXSTUDIOVERTS]
    if over:
        raise Refused("model %r carries %d vertices against MAXSTUDIOVERTS %d, so the "
                      "renderer draws nothing%s"
                      % (over[0][1], over[0][2], MAXSTUDIOVERTS,
                         "" if len(counts) == 1 else
                         " (%s)" % listed("%s %d" % (n, c) for _, n, c in counts)))
    _check_cloth_volumes(d)
    d.refit_count = stamp_sequence_boxes(d, bool(d.refit_boxes), d.has_imported_boxes)
    if d.illumposition is not None:
        struct.pack_into("<3f", d.hdr, M.HDR_ILLUMPOSITION, *d.illumposition)
    _stamp_cloth_flag(d)
    quantise(d)
    o = Out()
    nb = len(d.bones)
    hdr = bytearray(d.hdr)
    struct.pack_into("<i", hdr, 0, 0x54534449)          # 'IDST'
    struct.pack_into("<i", hdr, 4, M.VERSION)
    hdr[12:140] = file_text(d.name, "the name in the file")[:127].ljust(128, b"\0")
    o.add("hdr", hdr)

    def count(off, n):
        struct.pack_into("<i", hdr, off, n)

    def hdrptr(off, key, when):
        """A studiohdr_t index is FILE-relative, and stays 0 when its count is 0."""
        if when:
            o.patch(("hdr", off), (key, 0))

    bones = bytearray()
    for r in d.bones:
        bones += r.raw
    o.add("bones", bones)
    for k, r in enumerate(d.bones):
        base = ("bones", k * 160)
        o.patch(base, o.string(r.name or ""), base)
        sp = r.extra.get("surfaceprop")
        if sp is not None:
            o.patch(("bones", k * 160 + 0x98), o.string(sp), base)
        if r.extra.get("proc"):
            o.add("proc%d" % k, r.extra["proc"])
            o.patch(("bones", k * 160 + 0x90), ("proc%d" % k, 0), base)
    count(240, nb)
    hdrptr(244, "bones", nb)

    _simple(o, hdr, d.bonecontrollers, "bonecontrollers",
            BONECONTROLLER_STRIDE, 248, 252)

    if d.hitboxsets:
        raw = bytearray()
        for r in d.hitboxsets:
            raw += r.raw
        o.add("hitboxsets", raw)
        for k, r in enumerate(d.hitboxsets):
            base = ("hitboxsets", k * 12)
            o.patch(("hitboxsets", k * 12), o.string(r.name or ""), base)
            struct.pack_into("<i", o.data["hitboxsets"], k * 12 + 4, len(r.kids))
            if r.kids:
                boxes = bytearray()
                for x in r.kids:
                    boxes += x.raw
                o.add("hbox%d" % k, boxes)
                o.patch(("hitboxsets", k * 12 + 8), ("hbox%d" % k, 0), base)
    count(256, len(d.hitboxsets))
    hdrptr(260, "hitboxsets", len(d.hitboxsets))

    _named(o, hdr, d.attachments, "attachments", 60, 328, 332)

    if d.includes:
        raw = bytearray()
        for r in d.includes:
            raw += r.raw
        o.add("includes", raw)
        for k, r in enumerate(d.includes):
            base = ("includes", k * 116)
            o.patch(("includes", k * 116), o.string(r.name or ""), base)
            o.add("bonemap%d" % k, BONEMAP_RECORD * nb)
            o.patch(("includes", k * 116 + 0x10), ("bonemap%d" % k, 0), base)
    count(404, len(d.includes))
    hdrptr(408, "includes", len(d.includes))

    if d.anims:
        raw = bytearray()
        for r in d.anims:
            raw += r.raw
        o.add("animdescs", raw)
        for k, r in enumerate(d.anims):
            base = ("animdescs", k * 72)
            o.patch(("animdescs", k * 72), o.string(r.name or ""), base)
            mv = r.extra.get("movements") or []
            struct.pack_into("<i", o.data["animdescs"], k * 72 + 0x10, len(mv))
            if mv:
                o.add("mv%d" % k, b"".join(mv))
                o.patch(("animdescs", k * 72 + 0x14), ("mv%d" % k, 0), base)
            blk = r.extra.get("block") or b""
            if blk:
                o.add("anim%d" % k, blk)
                o.patch(("animdescs", k * 72 + 0x30), ("anim%d" % k, 0), base)
    count(264, len(d.anims))
    hdrptr(268, "animdescs", len(d.anims))

    if d.seqs:
        raw = bytearray()
        for r in d.seqs:
            raw += r.raw
        o.add("seqdescs", raw)
        for k, r in enumerate(d.seqs):
            base = ("seqdescs", k * 764)
            buf = o.data["seqdescs"]
            o.patch(("seqdescs", k * 764), o.string(r.name or ""), base)
            if r.extra.get("activity") is not None:
                o.patch(("seqdescs", k * 764 + 4), o.string(r.extra["activity"]), base)
            ev = r.extra.get("events") or []
            struct.pack_into("<i", buf, k * 764 + 0x14, len(ev))
            if ev:
                o.add("ev%d" % k, b"".join(ev))
                o.patch(("seqdescs", k * 764 + 0x18), ("ev%d" % k, 0), base)
            al = r.extra.get("autolayers") or []
            struct.pack_into("<i", buf, k * 764 + 0x294, len(al))
            if al:
                o.add("al%d" % k, struct.pack("<%di" % len(al), *al))
                o.patch(("seqdescs", k * 764 + 0x298), ("al%d" % k, 0), base)
            hv = r.extra.get("hitvolumes") or b""
            kbs = r.extra.get("knockbacks") or []
            if hv or kbs:
                struct.pack_into("<2i", buf, k * 764 + 0x2bc, len(hv) // 24, 0)
            if hv:
                o.add("hv%d" % k, hv)
                o.patch(("seqdescs", k * 764 + 0x2c0), ("hv%d" % k, 0), base)
            struct.pack_into("<i", buf, k * 764 + 0x2c4, len(kbs))
            if kbs:
                o.add("kb%d" % k, b"".join(bytes(x.raw) for x in kbs))
                o.patch(("seqdescs", k * 764 + 0x2c8), ("kb%d" % k, 0), base)
                for j, x in enumerate(kbs):
                    for t, nm in enumerate(x.extra.get("names") or []):
                        if nm is None:
                            continue
                        at = j * 188 + 0x78 + t * 4
                        o.patch(("kb%d" % k, at), o.string(nm), ("kb%d" % k, j * 188))
            for f, nm in ((0x2dc, "dodge"), (0x2e4, "block"),
                          (0x2e8, "seq2e8"), (0x2ec, "seq2ec")):
                v = r.extra.get(nm)
                # -1, not 0: the engine reads these with `-1 < value`, so 0 would pass the
                # test and dereference the seqdesc's own first byte.  relocs.POSITIVE_ONLY.
                struct.pack_into("<i", buf, k * 764 + f, -1)
                if v is not None:
                    o.patch(("seqdescs", k * 764 + f), o.string(v), base)
    count(272, len(d.seqs))
    hdrptr(276, "seqdescs", len(d.seqs))

    if d.seqgroups:
        raw = bytearray()
        for r in d.seqgroups:
            raw += r.raw
        o.add("seqgroups", raw)
        for k, r in enumerate(d.seqgroups):
            base = ("seqgroups", k * 16)
            o.patch(("seqgroups", k * 16), o.string(r.name or ""), base)
            o.patch(("seqgroups", k * 16 + 4), o.string(r.extra.get("name") or ""), base)
    count(284, len(d.seqgroups))
    hdrptr(288, "seqgroups", len(d.seqgroups))

    _named(o, hdr, d.flexdescs, "flexdescs", 4, 344, 348)
    if d.flexcontrollers:
        raw = bytearray()
        for r in d.flexcontrollers:
            raw += r.raw
        o.add("flexcontrollers", raw)
        for k, r in enumerate(d.flexcontrollers):
            base = ("flexcontrollers", k * 20)
            o.patch(("flexcontrollers", k * 20), o.string(r.extra.get("type") or ""), base)
            o.patch(("flexcontrollers", k * 20 + 4), o.string(r.name or ""), base)
    count(352, len(d.flexcontrollers))
    hdrptr(356, "flexcontrollers", len(d.flexcontrollers))

    if d.flexrules:
        raw = bytearray()
        for r in d.flexrules:
            raw += r.raw
        o.add("flexrules", raw)
        for k, r in enumerate(d.flexrules):
            ops = r.extra.get("ops") or b""
            struct.pack_into("<i", o.data["flexrules"], k * 12 + 4, len(ops) // 8)
            if ops:
                o.add("flexops%d" % k, ops)
                o.patch(("flexrules", k * 12 + 8), ("flexops%d" % k, 0),
                        ("flexrules", k * 12))
    count(360, len(d.flexrules))
    hdrptr(364, "flexrules", len(d.flexrules))

    if d.ikchains:
        raw = bytearray()
        for r in d.ikchains:
            raw += r.raw
        o.add("ikchains", raw)
        for k, r in enumerate(d.ikchains):
            base = ("ikchains", k * 16)
            o.patch(("ikchains", k * 16), o.string(r.name or ""), base)
            links = r.extra.get("links") or b""
            struct.pack_into("<i", o.data["ikchains"], k * 16 + 8, len(links) // 28)
            if links:
                o.add("iklinks%d" % k, links)
                o.patch(("ikchains", k * 16 + 0x0c), ("iklinks%d" % k, 0), base)
    count(368, len(d.ikchains))
    hdrptr(372, "ikchains", len(d.ikchains))

    _simple(o, hdr, d.mouths, "mouths", 20, 376, 380)
    _named(o, hdr, d.poseparams, "poseparams", 20, 384, 388)
    _simple(o, hdr, d.springbones, "springbones", 28, 396, 400)

    if d.bodyparts:
        raw = bytearray()
        for r in d.bodyparts:
            raw += r.raw
        o.add("bodyparts", raw)
        for bp, r in enumerate(d.bodyparts):
            base = ("bodyparts", bp * 16)
            o.patch(("bodyparts", bp * 16), o.string(r.name or ""), base)
            struct.pack_into("<i", o.data["bodyparts"], bp * 16 + 4, len(r.kids))
            mk = "models%d" % bp
            o.add(mk, b"".join(bytes(x.raw) for x in r.kids))
            o.patch(("bodyparts", bp * 16 + 0x0c), (mk, 0), base)
            for md, mr in enumerate(r.kids):
                _emit_model(o, bp, md, mk, mr)
    count(320, len(d.bodyparts))
    hdrptr(324, "bodyparts", len(d.bodyparts))

    _named(o, hdr, d.textures, "textures", 20, 292, 296)
    if d.cdtextures:
        o.add("cdtextures", b"\0" * (4 * len(d.cdtextures)))
        for k, t in enumerate(d.cdtextures):
            o.patch(("cdtextures", k * 4), o.string(t or ""))
    count(300, len(d.cdtextures))
    hdrptr(304, "cdtextures", len(d.cdtextures))

    nfam = len(d.skin)
    nref = len(d.skin[0]) if nfam else 0
    if nfam:
        o.add("skin", b"".join(struct.pack("<%dh" % nref, *row) for row in d.skin), 2)
    count(308, nref)
    count(312, nfam)
    hdrptr(316, "skin", nfam)

    if d.surfaceprop is not None:
        o.patch(("hdr", 392), o.string(d.surfaceprop))
    else:
        struct.pack_into("<i", hdr, 392, 0)

    # Nothing in the corpus carries one, so there is nothing to emit and nothing to guess.
    count(336, 0)
    struct.pack_into("<i", hdr, 340, 0)

    o.data["hdr"][:] = hdr
    buf = bytearray(o.build())
    struct.pack_into("<i", buf, 140, len(buf))
    struct.pack_into("<i", buf, 8, d.checksum if checksum is None else checksum)
    return bytes(buf)


def _simple(o, hdr, recs, key, stride, cnt_off, idx_off):
    """An array with no pointer inside it."""
    if recs:
        o.add(key, b"".join(bytes(r.raw) for r in recs))
        o.patch(("hdr", idx_off), (key, 0))
    struct.pack_into("<i", hdr, cnt_off, len(recs))
    return stride


def _named(o, hdr, recs, key, stride, cnt_off, idx_off):
    """An array whose only pointer is a struct-relative name at +0x00."""
    if recs:
        o.add(key, b"".join(bytes(r.raw) for r in recs))
        for k, r in enumerate(recs):
            o.patch((key, k * stride), o.string(r.name or ""), (key, k * stride))
        o.patch(("hdr", idx_off), (key, 0))
    struct.pack_into("<i", hdr, cnt_off, len(recs))


def _emit_model(o, bp, md, mk, mr):
    tag = "%d_%d" % (bp, md)
    base = (mk, md * 224)
    buf = o.data[mk]
    meshes, verts = mr.kids, mr.extra.get("verts") or b""
    tangents = mr.extra.get("tangents") or b""
    eyes = mr.extra.get("eyes") or []
    struct.pack_into("<i", buf, md * 224 + 0x88, len(meshes))
    nv = len(tangents) // 16
    struct.pack_into("<i", buf, md * 224 + 0x90, nv)
    sk = "meshes%s" % tag
    if meshes:
        o.add(sk, b"".join(bytes(x.raw) for x in meshes))
        o.patch((mk, md * 224 + 0x8c), (sk, 0), base)
        for k, x in enumerate(meshes):
            o.patch((sk, k * 60 + 4), base, (sk, k * 60))
            struct.pack_into("<i", o.data[sk], k * 60 + 0x10, len(x.kids))
            if x.kids:
                fk = "flex%s_%d" % (tag, k)
                o.add(fk, b"".join(bytes(f.raw) for f in x.kids))
                o.patch((sk, k * 60 + 0x14), (fk, 0), (sk, k * 60))
                for r, f in enumerate(x.kids):
                    pay = f.extra.get("payload") or b""
                    if not pay:
                        continue
                    pk = "vertanim%s_%d_%d" % (tag, k, r)
                    o.add(pk, pay)
                    o.patch((fk, r * 32 + 0x18), (pk, 0), (fk, r * 32))
    if nv:
        o.add("verts%s" % tag, verts)
        o.patch((mk, md * 224 + 0x94), ("verts%s" % tag, 0), base)
        o.add("tang%s" % tag, tangents)
        o.patch((mk, md * 224 + 0x98), ("tang%s" % tag, 0), base)
    struct.pack_into("<i", buf, md * 224 + 0xc0, len(eyes))
    if eyes:
        o.add("eyes%s" % tag, b"".join(bytes(x.raw) for x in eyes))
        o.patch((mk, md * 224 + 0xc4), ("eyes%s" % tag, 0), base)
    for off in (0xc8, 0xcc, 0xd0, 0xd4, 0xd8, 0xdc):
        struct.pack_into("<i", buf, md * 224 + off, 0)
    for key, cnt_off, idx_off, stride in (("clothcollide", 0xd0, 0xd4, 36),
                                          ("clothsphere", 0xd8, 0xdc, 20)):
        blob = mr.extra.get(key) or b""
        if not blob:
            continue
        kk = "%s%s" % (key, tag)
        o.add(kk, blob)
        struct.pack_into("<i", buf, md * 224 + cnt_off, len(blob) // stride)
        o.patch((mk, md * 224 + idx_off), (kk, 0), base)
    cl = mr.extra.get("cloth")
    if cl:
        ck = "cloth%s" % tag
        o.add(ck, cl["data"])
        struct.pack_into("<i", buf, md * 224 + 0xc8, cl["cols"])
        o.patch((mk, md * 224 + 0xcc), (ck, cl["table"]), base)
        for slot, rel in cl["slots"]:
            o.patch((ck, cl["table"] + slot * 4), (ck, rel), base)
        for k, (spans, _was) in sorted(cl["meshes"].items()):
            for f, rel in zip((0x30, 0x34, 0x38), spans):
                o.patch((sk, k * 60 + f), (ck, rel), (sk, k * 60))


def build(b, checksum=None, drop=False):
    """(bytes, dropped) -- read a shipped file into a description and author it again."""
    d = from_bytes(b)
    return emit(d, checksum, drop), dict(d.dropped)


def apply_anims(d, edits, path=""):
    """Put authored poses into `d`: {animation index: {poses, fps, flags, movements,
    is_edited}}, any but the first optional.  The poses are held, not encoded -- one scale
    set serves the whole file, so the channel a value needs is not decided until `emit`."""
    for i, e in sorted(edits.items()):
        if not 0 <= i < len(d.anims):
            raise ValueError("no animation %d in %s" % (i, path))
        r = d.anims[i]
        if r.extra.get("block") and r.extra.get("block_bones") == len(d.bones):
            r.extra["donor"] = (r.extra["block"], _AnimHdr(r), _skeleton(d).bones)
        r.extra["poses"] = e["poses"]
        r.extra["is_edited"] = e.get("is_edited", False)
        r.extra["block"] = b""
        struct.pack_into("<i", r.raw, 0x0c, len(e["poses"]))
        if e.get("movements") is not None:
            r.extra["movements"] = [W.movement_bytes(x) for x in e["movements"]]
        if e.get("fps") is not None:
            struct.pack_into("<f", r.raw, 0x04, float(e["fps"]))
        if e.get("flags") is not None:
            struct.pack_into("<i", r.raw, 0x08, int(e["flags"]))
    return d


def write_many(m, edits, checksum=None):
    """`m` authored again with `edits` applied, as bytes.

    The donor's checksum is kept by default: the `.vtx` beside the file carries it and the
    engine draws nothing at all when the two disagree.
    """
    d = apply_anims(from_bytes(bytes(m.d)), edits, m.path)
    return emit(d, checksum=m.checksum if checksum is None else checksum)


# Radians. Object > Apply > Scale leaves the bind of a parentless bone up to 1.3e-6 off.
BIND_TURN_TOL = 1e-5
FLT_MIN = 1.17549435e-38
FLT_MAX = 3.40282347e+38


def set_surfaceprop(d, name):
    """Give the model, and every bone that had the model's, the surface property `name`.
    Returns (the old one, `name`)."""
    old = d.surfaceprop or ""
    for r in d.bones:
        if (r.extra.get("surfaceprop") or "") == old:
            r.extra["surfaceprop"] = name
    d.surfaceprop = name
    return old, name


def new(name, surfaceprop="flesh"):
    """An empty description: header scalars, one sequence group, no records.

    The unnamed scalars take their corpus value rather than zero -- `unk144` is
    (0.5, 0.5, 0.5) on 4438 of 4445 models and `unhz` is (0, 0, 1) on the same 4438. The
    phoneme filter is written for the same reason and a stronger one: it is a clamp, so
    leaving it zero does not mean "unset", it means every lipsync blend collapses to zero
    width.
    """
    d = Desc()
    d.name = name
    h = d.hdr
    struct.pack_into("<i", h, 0, 0x54534449)
    struct.pack_into("<i", h, 4, M.VERSION)
    struct.pack_into("<3f", h, 144, *DEFAULTS["hdr.unk144"])
    struct.pack_into("<2f", h, 232, *DEFAULTS["hdr.phonemefilter"])
    struct.pack_into("<3f", h, 180, *HULL_DEFAULT[0])
    struct.pack_into("<3f", h, 192, *HULL_DEFAULT[1])
    struct.pack_into("<3i", h, 412, *DEFAULTS["hdr.unhz"])
    d.surfaceprop = surfaceprop
    lab, nm = DEFAULTS["seqgroup"]
    d.seqgroups.append(Rec(bytearray(16), lab, None, {"name": nm}))
    d.faces = []
    return d


def _block_bones(blk):
    """The bone count a carried block was encoded for, or None if it has no live channel.

    Where the first RLE stream starts: every offset is struct-relative, so the lowest
    `bone * 32 + offset` is where the `mstudioanim_t` array ends.  Over the 4445-model
    corpus all 10989 animations carrying a live channel put it at exactly `numbones * 32`
    bar 39, all in `move_and_ranged.mdl`, which sit 4 bytes past -- so this rounds down and
    is a lower bound rather than the count itself.
    """
    n = len(blk) // M.ANIM_STRIDE
    lo = None
    for j in range(n):
        o = j * M.ANIM_STRIDE
        for x in struct.unpack_from("<7i", blk, o + 4):
            if x and (lo is None or o + x < lo):
                lo = o + x
    return None if lo is None else lo // M.ANIM_STRIDE


def _check_blocks(d):
    """A carried animation block must describe the bone list it is about to be written
    against.  `mstudioanim_t[numbones]` is sized off the header, so a block encoded for
    fewer bones hands the engine records read out of the RLE stream that follows -- six
    struct-relative offsets made of animation data, not a wrong bone.

    Every site that writes `extra["block"]` stamps `extra["block_bones"]` beside it, so
    this is one integer comparison per animation.  Deriving it from the offsets instead
    costs 47% of a whole `emit`, and it only sees the block growing SHORT of the bone list:
    a shrunk one still puts its stream past the end of the shorter array, and nothing in
    the bytes says how many records were meant.  The scan is the fallback for a block some
    caller assembled without the stamp.
    """
    nb = len(d.bones)
    for k, r in enumerate(d.anims):
        blk = r.extra.get("block") or b""
        if not blk:
            continue
        was = r.extra.get("block_bones")
        if was is None:
            was = _block_bones(blk)
            if was is None or was >= nb:
                continue
        if was != nb:
            raise Refused("animation %d %r was encoded for %d bones and is being written "
                          "against %d, so the engine reads %s"
                          % (k, r.name, was, nb,
                             "its last %d mstudioanim_t out of the RLE stream"
                             % (nb - was) if nb > was else
                             "%d records fewer than the block holds" % (was - nb)))


def set_physicsbones(d, solids):
    """Every bone's physicsbone +0x94 from the `.phy`'s solid names, in solid order, by
    studiomdl's rule (`FixCollisionHierarchy`, collisionmodel.cpp:1910): the ordinal of the
    solid named for it, else its nearest ancestor's, else 0. The engine finds a solid's
    bone with `stricmp`, first match winning. Every shipped bone but the 545 of nine files
    that carry 0 throughout follows it (plans/phy-corpus-measure.py)."""
    first = {}
    for k, r in enumerate(d.bones):
        first.setdefault(r.name.lower(), k)
    own = {}
    for i, name in enumerate(solids):
        k = first.get(name.lower())
        if k is not None:
            own[k] = i
    for k, r in enumerate(d.bones):
        p, got = k, 0
        while p >= 0:
            if p in own:
                got = own[p]
                break
            p = struct.unpack_from("<i", d.bones[p].raw, 0x04)[0]
        struct.pack_into("<i", r.raw, 0x94, got)


def add_bone(d, name, parent=-1, pos=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, 1.0),
             flags=BONE_USED, surfaceprop="flesh"):
    """Append one bone, return its index.  A parent must already be in `d.bones`: the
    engine walks the array once in order, so a child emitted first reads a world matrix
    that has not been computed.

    Every animation already in the file grows an entry for it, holding the bind pose.
    `mstudioanim_t[numbones]` is sized off the header, so a block left at the old count
    hands the engine a record read out of the RLE stream that follows: on andrei that is
    seven offsets of 63822..64775 against the 0 a still bone carries, each one taken from
    the record and landing about 66 KB past the end of the block.  The weight is 1.0
    rather than `_anim_block`'s 0.0 default, which is what 54320 of 56376 shipped
    channel-less records carry, and what all 158530 with a channel do.
    """
    if parent >= len(d.bones):
        raise Refused("bone %r cites parent %d, not emitted yet" % (name, parent))
    old = _skeleton(d)
    tracks = []
    for r in d.anims:
        blk = r.extra.get("block")
        tracks.append(W.read_tracks(_Block(blk, old.bones), _AnimHdr(r)) if blk else None)
    raw = bytearray(160)
    struct.pack_into("<i", raw, 0x04, parent)
    struct.pack_into("<6i", raw, 0x08, *([-1] * 6))
    struct.pack_into("<3f", raw, 0x20, *pos)
    struct.pack_into("<4f", raw, 0x2c, *quat)
    struct.pack_into("<3f", raw, 0x3c, 1.0 / 256, 1.0 / 256, 1.0 / 256)
    struct.pack_into("<4f", raw, 0x48, 1e-5, 1e-5, 1e-5, 1.0 / 32768)
    struct.pack_into("<i", raw, 0x88, flags)
    # physicsbone +0x94 indexes the sibling .phy's solid list.  A bone owning no solid
    # takes its nearest ancestor's, else 0, which is what studiomdl does
    # (collisionmodel.cpp:1955-1976); -1 is a value 0 of 61925 shipped bones carry.
    struct.pack_into("<i", raw, 0x94,
                     struct.unpack_from("<i", d.bones[parent].raw, 0x94)[0]
                     if parent >= 0 else 0)
    d.bones.append(Rec(raw, name, None, {"surfaceprop": surfaceprop}))
    _stamp_posetobone(d)
    i = len(d.bones) - 1
    new = _skeleton(d)
    for r, t in zip(d.anims, tracks):
        if t is None:
            for f in r.extra.get("poses") or ():
                f.append(None)
            continue
        t.weights[i] = 1.0
        r.extra["block"] = W._anim_block(new, t)
        r.extra["block_bones"] = len(d.bones)
    return i


def _stamp_posetobone(d):
    """The inverse of the bone's world bind matrix, recomputed whenever the chain changes
    rather than asked of the caller."""
    world = []
    for r in d.bones:
        pos = struct.unpack_from("<3f", r.raw, 0x20)
        quat = struct.unpack_from("<4f", r.raw, 0x2c)
        parent = struct.unpack_from("<i", r.raw, 0x04)[0]
        m = M.mat_from_quat_pos(quat, pos)
        world.append(M.mat_mul(world[parent], m) if parent >= 0 else m)
    for r, w in zip(d.bones, world):
        inv = M.mat_inverse(w)
        struct.pack_into("<12f", r.raw, 0x58, *[x for row in inv for x in row])


def set_bone_poses(d, poses):
    """Overwrite the bind pose of bones already in `d`.  `poses` is
    {index: (pos, quat, flags, parent)}; `flags` may be None to keep the record's own and
    `parent` is None on all but a reparented bone.

    A reparent is carried by `rebase_carried` for nothing extra: it re-encodes against the
    bind each record now holds, and a bone whose parent changed has a different
    parent-relative bind by construction, so it is in `moved` already.  Every channel is
    parent-local, so `A_new = B_new . B_old^-1 . A_old` preserves the animation's offset
    from the bind whichever parent each side is relative to.

    The rest of each record stays: the quantisation scales an existing animation is
    already encoded against, surfaceprop, and the procedural helper.  `poseToBone` is
    restamped for every bone, not only the named ones, because a moved parent changes its
    children's world matrices too.

    Returns `rebase_carried`'s report.  A rotation channel is `int16 * rotscale` with no
    bind base, so an animation nobody re-exported would otherwise keep pointing where the
    old bind put it while the rest pose moved out from under it; re-basing is unconditional
    and there is no option for it, because one file answering the same edit two ways -- the
    re-exported animations following it and the carried ones not -- is the defect.
    """
    old = _skeleton(d)
    for k, (pos, quat, flags, parent) in poses.items():
        raw = d.bones[k].raw
        struct.pack_into("<3f", raw, 0x20, *pos)
        struct.pack_into("<4f", raw, 0x2c, *quat)
        if flags is not None:
            struct.pack_into("<i", raw, 0x88, flags)
        if parent is not None:
            struct.pack_into("<i", raw, 0x04, parent)
    _stamp_posetobone(d)
    return rebase_carried(d, old)


def _is_turned(quat, other):
    """Whether two unit quaternions are rotations more than `BIND_TURN_TOL` apart."""
    sign = math.copysign(1.0, sum(a * b for a, b in zip(quat, other)))
    return 2 * math.dist(quat, [sign * b for b in other]) > BIND_TURN_TOL


def rebase_carried(d, old):
    """Re-encode every carried animation against the bind `set_bone_poses` just wrote.

    `old` is the skeleton as it was, which is the only thing that can still say what the
    blocks were encoded against -- the records themselves have already been overwritten.

    Only a bone whose bind actually moved is re-based.  A record written for a flags-only
    edit carries Blender's own `matrix_local` rather than the file's, which is ~1.3e-4
    away, and re-basing on that would requantise the file for storage noise.

    An edited animation is left alone: it holds `extra["poses"]` in float and has not been
    quantised yet, so `quantise` will encode it against the new bind anyway.
    """
    new = _skeleton(d)
    moved = [k for k in range(len(d.bones))
             if list(old.bones[k].pos) != list(new.bones[k].pos)
             or list(old.bones[k].quat) != list(new.bones[k].quat)]
    turned = [k for k in moved if list(old.bones[k].quat) != list(new.bones[k].quat)]
    report = {"moved": moved, "turned": turned, "anims": 0, "widened": [],
              "root_turned": []}
    if not moved:
        return report
    # A movement block is an offset on the entity transform, above the whole skeleton, so
    # no bind edit invalidates one.  Turning a parentless bone's bind does rotate every
    # frame under a travel direction the block still states unrotated, and that is a
    # consequence to name rather than a value to derive.
    # A bone that lost its parent in this export turns nothing but its own chain.
    if any(r.extra.get("movements") for r in d.anims):
        report["root_turned"] = [k for k in turned
                                 if old.bones[k].parent < 0 and new.bones[k].parent < 0
                                 and _is_turned(old.bones[k].quat, new.bones[k].quat)]
    carried = [r for r in d.anims if r.extra.get("block")]
    if not carried:
        return report
    for r in carried:
        r.extra["is_rebased"] = True
    tracks = [W.read_tracks(_Block(r.extra["block"], new.bones), _AnimHdr(r))
              for r in carried]
    chans = [W.rebased_channels(t, old, new, moved) for t in tracks]
    scales, widened = W.fit_rebase_scales(new, chans)
    for k, br in enumerate(d.bones):
        struct.pack_into("<3f", br.raw, 0x3c, *scales[k][:3])
        struct.pack_into("<4f", br.raw, 0x48, *scales[k][3:])
        new.bones[k].posscale = scales[k][:3]
        new.bones[k].rotscale = scales[k][3:]
    for r, t, ch in zip(carried, tracks, chans):
        if not ch:
            continue
        W.apply_rebase(t, new, ch, scales)
        r.extra["block"] = W._anim_block(new, t)
        r.extra["block_bones"] = len(d.bones)
        report["anims"] += 1
    report["widened"] = sorted(d.bones[k].name for k in widened)
    return report


def _renumber_verts(mr, i, parent):
    """Drop bone `i` from every vertex of one model and renumber the slots above it.

    A slot that named `i` goes and the surviving weights rescale to 255, which is what
    Blender's armature modifier draws once the group matches no bone. A vertex bound to `i`
    alone passes to `parent` at full weight, as the hitboxes and children do. Under a root,
    where `parent` is -1, it becomes `numbones` 0 and rides bone 0 -- the skinning block
    transforms by `bone[0]` before it reads the count at all, StudioRender 0x2c0172b9.

    Returns (vertices whose other bones took its weight, vertices bound to it alone).
    """
    if struct.unpack_from("<i", mr.raw, 0x9c)[0] != 0:
        return 0, 0                     # filetype 1 and 2 carry no bone field at all
    vb = bytearray(mr.extra.get("verts") or b"")
    reweighted = alone = 0
    for o in range(0, len(vb) - 43, 44):
        n = vb[o + 3] % 5
        if not n:
            continue
        w = [vb[o], vb[o + 1], vb[o + 2]]
        w.append(255 - sum(w))
        bones = list(struct.unpack_from("<4h", vb, o + 4))
        keep = [(b - 1 if b > i else b, w[k]) for k, b in enumerate(bones[:n])
                if b != i]
        if len(keep) == n:
            if max(bones[:n]) <= i:
                continue
            struct.pack_into("<4h", vb, o + 4,
                             *([b for b, _x in keep] + [0] * (4 - len(keep))))
            continue
        if not keep:
            alone += 1
            vb[o] = 0 if parent < 0 else 255
            vb[o + 1] = vb[o + 2] = 0
            vb[o + 3] -= n if parent < 0 else n - 1
            struct.pack_into("<4h", vb, o + 4, max(parent, 0), 0, 0, 0)
            continue
        reweighted += 1
        tot = sum(x for _b, x in keep) or 1
        q = [int(round(255.0 * x / tot)) for _b, x in keep]
        while len(q) < 3:
            q.append(0)
        # The three stored bytes sum to 255 and the engine derives the fourth from them,
        # so a vertex short of four bones puts the rounding shortfall on its first slot --
        # `_pack_verts` does the same and the two have to agree.
        if len(keep) < 4:
            q[0] += 255 - sum(q[:3])
        vb[o], vb[o + 1], vb[o + 2] = (max(0, min(255, x)) for x in q[:3])
        vb[o + 3] -= n - len(keep)
        struct.pack_into("<4h", vb, o + 4,
                         *([b for b, _x in keep] + [0] * (4 - len(keep))))
    mr.extra["verts"] = bytes(vb)
    return reweighted, alone


def _model_label(bi, mi, mr):
    """How to name a model in a message. Every model carrying a cloth volume has an empty
    name, so the indices are the only thing that identifies one to the user."""
    return ("model %r" % mr.name) if mr.name else ("model %d.%d" % (bi, mi))


def _slerp(p, q, t):
    dot = sum(a * b for a, b in zip(p, q))
    if dot < 0.0:
        q, dot = [-x for x in q], -dot
    if dot > 0.999999:
        out = [a + (b - a) * t for a, b in zip(p, q)]
    else:
        w = math.acos(dot)
        out = [(a * math.sin((1.0 - t) * w) + b * math.sin(t * w)) / math.sin(w)
               for a, b in zip(p, q)]
    n = math.sqrt(sum(x * x for x in out)) or 1.0
    return [x / n for x in out]


def _axis_interp(proc, c):
    """The local 3x4 the engine gives a procedural bone whose control axis points along `c`
    in the control's parent's space (`DoAxisInterpBone`, source-2003 `bone_setup.cpp:2126`,
    client.dll 0x1008abc0)."""
    at = [2 * k + (x < 0.0) for k, x in enumerate(c)]
    pos = [struct.unpack_from("<3f", proc, 0x08 + 12 * k) for k in at]
    quat = [struct.unpack_from("<4f", proc, 0x50 + 16 * k) for k in at]
    a, b, z = (abs(x) for x in c)
    if a + b <= 0.0:
        return M.mat_from_quat_pos(quat[2], pos[2])
    q = _slerp(_slerp(quat[1], quat[0], a / (a + b)), quat[2], z / (a + b + z))
    return M.mat_from_quat_pos(q, [(a * p[0] + b * p[1] + z * p[2]) / (a + b + z)
                                   for p in zip(*pos)])


def _proc_without_bone(proc, rest, child, control, control_child):
    """A procedural bone's 176 bytes for the skeleton without a bone at `rest` in its parent:
    its six poses in that parent's space where the bone was the removed one's `child`. With
    the `control` removed all six are the pose at the control's rest, and with the control a
    child of the removed bone each is the old pose at the direction it now stands for, exact
    at those six and blended between them."""
    axis = struct.unpack_from("<i", proc, 0x04)[0]
    back = M.mat_inverse(rest)
    out = bytearray(proc)
    for k in range(6):
        if control:
            c = [r[axis] for r in rest]
        else:
            c = [0.0, 0.0, 0.0]
            c[k // 2] = -1.0 if k % 2 else 1.0
            if control_child:
                c = [sum(r[j] * c[j] for j in range(3)) for r in back]
        m = _axis_interp(proc, [0.0 if abs(x) < 1e-6 else x for x in c])
        if child:
            m = M.mat_mul(rest, m)
        struct.pack_into("<3f", out, 0x08 + 12 * k, *[r[3] for r in m])
        struct.pack_into("<4f", out, 0x50 + 16 * k, *M.quat_from_mat(m))
    return out


def box_in_space(m, lo, hi):
    """(lo, hi) of the smallest box along the axes of the space the 3x4 `m` goes to that
    holds the box `lo`..`hi` of the space it comes from."""
    mid = [(a + b) / 2.0 for a, b in zip(lo, hi)]
    half = [(b - a) / 2.0 for a, b in zip(lo, hi)]
    at = [sum(r[c] * mid[c] for c in range(3)) + r[3] for r in m]
    ext = [sum(abs(r[c]) * half[c] for c in range(3)) for r in m]
    return tuple(a - b for a, b in zip(at, ext)), tuple(a + b for a, b in zip(at, ext))


def _into_parent(raw, rest, points=(), directions=()):
    """The vectors at those offsets of `raw` taken from a bone's space to its parent's, by
    the bone's `rest`, its 3x4 there."""
    for o in tuple(points) + tuple(directions):
        v = struct.unpack_from("<3f", raw, o)
        struct.pack_into("<3f", raw, o, *[
            sum(r[c] * v[c] for c in range(3)) + (r[3] if o in points else 0.0)
            for r in rest])


def remove_bone(d, i):
    """Drop bone `i` and renumber every index that named a bone above it.

    A record that named it passes to its parent, with what it holds in the bone's space
    converted by the bone's rest: exactly, but a hitbox, which has no rotation, becomes the
    smallest box in the parent's space holding it. Its `extra["box"]` keeps (the 3x4 from
    the file's bone, the file's corners, that bone's name), so that a second removal takes
    the file's box and not the enclosing one, and the caller can say which boxes grew.

    Children reparent onto the removed bone's own parent and keep their world position,
    which is what Blender's `armature.delete` does -- measured on 5.2, deleting the middle
    of a three-bone chain leaves the child's armature-space head and tail unchanged and
    clears its connection. Composing the removed bone's local transform into each child's
    is that same operation in a format whose bind pose is parent-relative.

    Nothing renumbers on its own: `emit` writes each `Rec.raw` verbatim, so an index left
    alone names a different bone and the file still writes. `physicsbone` is the one
    field naming something outside the bone array deliberately untouched -- it indexes the
    sibling `.phy`'s solid list, not a bone, reaching 26 at most over 61 925 corpus bones
    in files whose `numbones` runs to 343, and 0 of them are negative.

    Returns (name, [child names], vertices whose other bones took its weight, vertices bound
    to it alone, records rebound onto the parent).
    """
    if not 0 <= i < len(d.bones):
        raise Refused("no bone %d to remove: the file has %d" % (i, len(d.bones)))
    stop = bone_removal_stop(d, i)
    if stop is not None:
        raise Refused(stop[1])
    name = d.bones[i].name
    parent = struct.unpack_from("<i", d.bones[i].raw, 0x04)[0]

    old = _skeleton(d)
    tracks = []
    for r in d.anims:
        blk = r.extra.get("block")
        tracks.append(W.read_tracks(_Block(blk, old.bones), _AnimHdr(r)) if blk else None)
    kid_idx = [k for k, r in enumerate(d.bones)
               if struct.unpack_from("<i", r.raw, 0x04)[0] == i]
    held = [_hold_removed(t, old, i, kid_idx) if t is not None else None for t in tracks]

    gone = M.mat_from_quat_pos(struct.unpack_from("<4f", d.bones[i].raw, 0x2c),
                               struct.unpack_from("<3f", d.bones[i].raw, 0x20))
    kids = []
    for r in d.bones:
        if struct.unpack_from("<i", r.raw, 0x04)[0] != i:
            continue
        kids.append(r.name)
        w = M.mat_mul(gone, M.mat_from_quat_pos(
            struct.unpack_from("<4f", r.raw, 0x2c),
            struct.unpack_from("<3f", r.raw, 0x20)))
        struct.pack_into("<3f", r.raw, 0x20, w[0][3], w[1][3], w[2][3])
        struct.pack_into("<4f", r.raw, 0x2c, *M.quat_from_mat(w))
        struct.pack_into("<i", r.raw, 0x04, parent)

    def ren(x):
        return x - 1 if x > i else x

    rebound = []

    def patch(buf, at, what, signed=False):
        """A record that named the removed bone passes to its parent rather than keeping
        an index that now names a different bone. Parents always precede their children,
        so the parent's own index never renumbers.

        `signed` is the spring bone's -1-bone form: decode, renumber, re-encode."""
        v = struct.unpack_from("<i", buf, at)[0]
        neg = signed and v < 0
        if neg:
            v = -1 - v
        if v > i:
            struct.pack_into("<i", buf, at, -v if neg else v - 1)
        elif v == i:
            if parent < 0:
                raise Refused("%s is bound to bone %r, which is a root: there is no "
                              "parent to pass it to" % (what, name))
            struct.pack_into("<i", buf, at, -1 - parent if neg else parent)
            rebound.append(what)
        return v == i

    for k, r in enumerate(d.bones):
        patch(r.raw, 0x04, "bone %r" % r.name)
        # mstudioaxisinterpbone_t.control @+0x00. Carried as one 176-byte blob, so it is
        # the one bone index in the file no other loop here reaches.
        if r.extra.get("proc"):
            buf = bytearray(r.extra["proc"])
            control = struct.unpack_from("<i", buf, 0x00)[0]
            if k != i and (k in kid_idx or control == i or control in kid_idx):
                buf = _proc_without_bone(buf, gone, k in kid_idx, control == i,
                                         control in kid_idx)
            patch(buf, 0x00, "procedural bone %r" % r.name)
            r.extra["proc"] = bytes(buf)
    for k, r in enumerate(d.bonecontrollers):
        patch(r.raw, 0x00, "bone controller %d" % k)
    for k, r in enumerate(d.hitboxsets):
        for j, x in enumerate(r.kids):
            if patch(x.raw, 0x00, "hitbox %d.%d" % (k, j)):
                v = struct.unpack_from("<6f", x.raw, 0x08)
                m, lo, hi, first = x.extra.get("box") or (M.mat_identity(), v[:3], v[3:], name)
                m = M.mat_mul(gone, m)
                x.extra["box"] = (m, lo, hi, first)
                lo, hi = box_in_space(m, lo, hi)
                struct.pack_into("<6f", x.raw, 0x08, *(lo + hi))
    for r in d.attachments:
        if patch(r.raw, 0x08, "attachment %r" % r.name):
            v = struct.unpack_from("<12f", r.raw, 12)
            m = M.mat_mul(gone, (v[0:4], v[4:8], v[8:12]))
            struct.pack_into("<12f", r.raw, 12, *(m[0] + m[1] + m[2]))
    for k, r in enumerate(d.mouths):
        if patch(r.raw, 0x00, "mouth %d" % k):
            _into_parent(r.raw, gone, directions=(0x04,))
    for k, r in enumerate(d.springbones):
        patch(r.raw, 0x00, "spring bone chain %d" % k, signed=True)
        patch(r.raw, 0x04, "spring bone chain %d end" % k)
    for r in d.ikchains:
        links = bytearray(r.extra.get("links") or b"")
        for j in range(len(links) // 28):
            patch(links, j * 28, "IK chain %r link %d" % (r.name, j))
        r.extra["links"] = bytes(links)
    # mstudioknockback_t +0x08. The trail is drawn off this bone's world matrix, and
    # Studio_ChainedBoneToLocal_vtmb (client.dll 0x1008dc70) hands the index back unchanged
    # when the sequence is below hdr->numseq -- which every record reached through this
    # file's own seqdesc array is -- so the number is this file's own numbering and
    # renumbers with it. A record reached through an include belongs to the include's
    # removal instead.
    for k, r in enumerate(d.seqs):
        for j, x in enumerate(r.extra.get("knockbacks") or []):
            if patch(x.raw, 0x08,
                     "knockback %d of sequence %r" % (j, r.name if r.name else k)):
                _into_parent(x.raw, gone, points=(0x0c, 0x18))

    reweighted = alone = 0
    for bi, bp in enumerate(d.bodyparts):
        for mi, mr in enumerate(bp.kids):
            where = _model_label(bi, mi, mr)
            for j, x in enumerate(mr.extra.get("eyes") or []):
                if patch(x.raw, 0x04, "eyeball %d of %s" % (j, where)):
                    _into_parent(x.raw, gone, points=(0x08,), directions=(0x1c, 0x28))
            for key, stride, fields in (("clothcollide", 36, (0x00, 0x04)),
                                        ("clothsphere", 20, (0x00,))):
                buf = bytearray(mr.extra.get(key) or b"")
                for j in range(len(buf) // stride):
                    for f in fields:
                        patch(buf, j * stride + f, "%s %d of %s" % (key, j, where))
                mr.extra[key] = bytes(buf)
            a, b = _renumber_verts(mr, i, parent)
            reweighted += a
            alone += b

    del d.bones[i]
    _stamp_posetobone(d)

    new = _skeleton(d)
    held = [dict((ren(k), v) for k, v in h.items()) if h else None for h in held]
    scales, _ = W.fit_rebase_scales(new, [h for h in held if h])
    for k, br in enumerate(d.bones):
        struct.pack_into("<3f", br.raw, 0x3c, *scales[k][:3])
        struct.pack_into("<4f", br.raw, 0x48, *scales[k][3:])
        new.bones[k].posscale = scales[k][:3]
        new.bones[k].rotscale = scales[k][3:]
    for r, t, h in zip(d.anims, tracks, held):
        if t is None:
            poses = r.extra.get("poses")
            if poses:
                for f in poses:
                    del f[i]
            continue
        t.chan = dict(((ren(b), c), v) for (b, c), v in t.chan.items() if b != i)
        t.weights = dict((ren(b), x) for b, x in t.weights.items() if b != i)
        if h:
            W.apply_rebase(t, new, h, scales)
        r.extra["block"] = W._anim_block(new, t)
        r.extra["block_bones"] = len(d.bones)
    return name, kids, reweighted, alone, rebound


def bone_removal_stop(d, i):
    """(site, text) for the first record that stops `remove_bone(d, i)`, or None. Every one
    is found before the removal writes anything, so a caller can keep the bone instead."""
    if len(d.bones) == 1:
        return "only_bone_deleted", "bone %r is the file's only one" % d.bones[i].name
    name = d.bones[i].name
    for k, r in enumerate(d.bonecontrollers):
        if struct.unpack_from("<i", r.raw, 0x00)[0] == i:
            return ("deleted_bone_has_controller",
                    "bone controller %d drives bone %r, and has no other bone to drive"
                    % (k, name))
    for r in d.ikchains:
        links = r.extra.get("links") or b""
        for j in range(len(links) // 28):
            if struct.unpack_from("<i", links, j * 28)[0] == i:
                return ("deleted_bone_in_ik_chain",
                        "IK chain %r has bone %r as its link %d, and a chain is not written "
                        "with a link missing" % (r.name, name, j))
    anchored = []
    for k, r in enumerate(d.springbones):
        # +0x00 is -1-bone when the sign is set (client.dll:0x100ac115); +0x04's -1 is the
        # walk-to-the-leaf sentinel, not an encoded index, so it is compared raw.
        v, e = struct.unpack_from("<2i", r.raw, 0x00)
        if (v if v >= 0 else -1 - v) == i or e == i:
            anchored.append(str(k))
    if anchored:
        return ("deleted_bone_anchors_spring_chain",
                "spring bone chain%s anchored to bone %r"
                % (" %s is" % anchored[0] if len(anchored) == 1
                   else "s %s are" % listed(anchored), name))
    if struct.unpack_from("<i", d.bones[i].raw, 0x04)[0] >= 0:
        return None
    # Every record kind the patch in `remove_bone` passes to the parent, less those checked above.
    bound = ["procedural bone %r" % r.name for r in d.bones
             if r.extra.get("proc") and struct.unpack_from("<i", r.extra["proc"], 0x00)[0] == i]
    for k, r in enumerate(d.hitboxsets):
        bound += ["hitbox %d of set %d" % (j, k) for j, x in enumerate(r.kids)
                  if struct.unpack_from("<i", x.raw, 0x00)[0] == i]
    bound += ["attachment %r" % r.name for r in d.attachments
              if struct.unpack_from("<i", r.raw, 0x08)[0] == i]
    bound += ["mouth %d" % k for k, r in enumerate(d.mouths)
              if struct.unpack_from("<i", r.raw, 0x00)[0] == i]
    for k, r in enumerate(d.seqs):
        bound += ["knockback %d of sequence %r" % (j, r.name if r.name else k)
                  for j, x in enumerate(r.extra.get("knockbacks") or [])
                  if struct.unpack_from("<i", x.raw, 0x08)[0] == i]
    for bi, bp in enumerate(d.bodyparts):
        for mi, mr in enumerate(bp.kids):
            where = _model_label(bi, mi, mr)
            bound += ["eyeball %d of %s" % (j, where)
                      for j, x in enumerate(mr.extra.get("eyes") or [])
                      if struct.unpack_from("<i", x.raw, 0x04)[0] == i]
            for key, what, stride, fields in (
                    ("clothcollide", "cloth capsule", 36, (0x00, 0x04)),
                    ("clothsphere", "cloth sphere", 20, (0x00,))):
                buf = mr.extra.get(key) or b""
                bound += ["%s %d of %s" % (what, j, where)
                          for j in range(len(buf) // stride) for f in fields
                          if struct.unpack_from("<i", buf, j * stride + f)[0] == i]
    if bound:
        return ("deleted_root_bone_has_records",
                "bone %r is a root, so there is no parent for what the file puts on it to move "
                "to: %s" % (name, listed(bound)))
    return None


def _hold_removed(t, old, i, kids):
    """What each child of bone `i` has to carry, per frame, for its world pose to stay
    where the animation put it with `i` still there: {child: (pos per frame, quat per
    frame)}, either side None where the bind `remove_bone` writes already decodes to it.

    A rotation channel has no bind base, so channels left as they are lose `i`'s rotation
    (BUGS 185). Blender's delete holds `i` at its bind instead, so an animation re-exported
    off the pose loses `i`'s motion where a carried one keeps it.

    A BONE_ROTATION_FROM_ROOT child's world rotation is its local one, so only its
    translation follows `i`. When `i` carries the flag, a child is taken against its
    grandparent's world matrix at each frame.
    """
    nf = t.numframes
    if nf <= 0 or not kids:
        return {}
    bones = old.bones

    def has(k, lo, hi):
        return any(t.chan.get((k, c)) for c in range(lo, hi))

    def local(b, f):
        k = b.index
        return ([b.pos[c] + t.chan[(k, c)][f] * b.posscale[c] if t.chan.get((k, c))
                 else b.pos[c] for c in range(3)],
                [t.chan[(k, 3 + c)][f] * b.rotscale[c] if t.chan.get((k, 3 + c))
                 else b.quat[c] for c in range(4)])

    p = bones[i]
    p_root = p.flags & M.BONE_ROTATION_FROM_ROOT
    gp = p.parent
    out = {}
    for k in kids:
        b = bones[k]
        k_root = b.flags & M.BONE_ROTATION_FROM_ROOT
        if p_root:
            need_p = need_q = True
        else:
            need_p = has(k, 0, 3) or has(i, 0, 7)
            # A flagged child keeps its own rotation, but the bind it falls back on for
            # an absent component is now the composed one.
            need_q = k_root or has(k, 3, 7) or has(i, 3, 7)
        if not need_p and not need_q:
            continue
        pos_f, quat_f, prev = [], [], None
        for f in range(nf):
            pos_c, q_c = local(b, f)
            if not p_root:
                pos_p, q_p = local(p, f)
                m = M.mat_from_quat_pos(q_p, pos_p)
                pos_f.append([sum(m[r][x] * pos_c[x] for x in range(3)) + m[r][3]
                              for r in range(3)])
                quat_f.append(list(q_c) if k_root else W.qmul(q_p, q_c))
                continue
            world = M.Mdl.world_matrices(_Block(b"", bones), [local(x, f) for x in bones])
            wk = world[k]
            wg = world[gp] if gp >= 0 else M.mat_identity()
            ginv = M.mat_inverse(wg)
            dt = [wk[r][3] - wg[r][3] for r in range(3)]
            pos_f.append([sum(ginv[r][x] * dt[x] for x in range(3)) for r in range(3)])
            if k_root:
                quat_f.append(list(q_c))
                continue
            q = M.quat_from_mat(M.mat_mul(ginv, wk))
            if prev is not None and sum(x * y for x, y in zip(q, prev)) < 0:
                q = [-x for x in q]
            prev = q
            quat_f.append(q)
        out[k] = (pos_f if need_p else None, quat_f if need_q else None)
    return out


def add_hitbox(d, boxes, name="default", at=None):
    """Append or extend a hitbox set from [(bone, group, bbmin, bbmax), ...].

    `at` extends an existing set rather than adding another; `emit` takes the count from
    `len(kids)`, so nothing here writes +0x04 or either pointer.
    """
    if at is None:
        d.hitboxsets.append(Rec(bytearray(12), name))
        at = len(d.hitboxsets) - 1
    rec = d.hitboxsets[at]
    for bone, group, lo, hi in boxes:
        if not 0 <= bone < len(d.bones):
            raise Refused("hitbox cites bone %d of %d" % (bone, len(d.bones)))
        if any(a > c for a, c in zip(lo, hi)):
            raise Refused("hitbox on bone %d has bbmin past bbmax: %s past %s"
                          % (bone, tuple(lo), tuple(hi)))
        raw = bytearray(32)
        struct.pack_into("<ii", raw, 0, bone, group)
        struct.pack_into("<3f", raw, 8, *lo)
        struct.pack_into("<3f", raw, 20, *hi)
        rec.kids.append(Rec(raw))
        _mark_up(d, bone, BONE_USED_BY_HITBOX)
    return at


def _mark_up(d, bone, bit):
    """OR `bit` into the flags of `bone` and every ancestor of it."""
    for _ in range(len(d.bones)):
        if not 0 <= bone < len(d.bones):
            return
        raw = d.bones[bone].raw
        struct.pack_into("<i", raw, 0x88, struct.unpack_from("<i", raw, 0x88)[0] | bit)
        bone = struct.unpack_from("<i", raw, 0x04)[0]


def mark_bones_used(d):
    """OR BONE_USED_BY_HITBOX into each hitbox's bone and its ancestors, and
    BONE_USED_BY_ATTACHMENT into each attachment's; the number of bone records changed."""
    want = [0] * len(d.bones)
    cites = [(struct.unpack_from("<i", k.raw, 0)[0], BONE_USED_BY_HITBOX)
             for s in d.hitboxsets for k in s.kids]
    cites += [(struct.unpack_from("<i", a.raw, 8)[0], BONE_USED_BY_ATTACHMENT)
              for a in d.attachments]
    for bone, bit in cites:
        while 0 <= bone < len(d.bones) and not want[bone] & bit:
            want[bone] |= bit
            bone = struct.unpack_from("<i", d.bones[bone].raw, 0x04)[0]
    changed = 0
    for b, bits in zip(d.bones, want):
        flags = struct.unpack_from("<i", b.raw, 0x88)[0]
        if flags | bits != flags:
            struct.pack_into("<i", b.raw, 0x88, flags | bits)
            changed += 1
    return changed


def add_attachment(d, name, bone, local=None, type=0):
    """Append one mount point, return its index.

    `local` is the 3x4 rotation-translation the mount sits at in the bone's own space, as
    three rows of four; None is the identity, which is what 1306 of the 1334 shipped records
    carry -- the 28 that do not are all view-model weapons.  `type` is 0 on all 1334, so
    nothing here derives it and the default is the only value the corpus has.
    """
    if not 0 <= bone < len(d.bones):
        raise Refused("attachment %r cites bone %d of %d" % (name, bone, len(d.bones)))
    raw = bytearray(60)
    struct.pack_into("<ii", raw, 4, type, bone)
    rows = local or ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0))
    struct.pack_into("<12f", raw, 12, *[f for row in rows for f in row])
    d.attachments.append(Rec(raw, name))
    _mark_up(d, bone, BONE_USED_BY_ATTACHMENT)
    return len(d.attachments) - 1


# CBaseAnimating::SetModel (vampire.dll 0x10095166) ORs `1 << ordinal` into
# m_nPhysicsChainDisableMask for every record whose bone is negative, and client.dll
# 0x100967e0 reads the bit back the same way. Both shifts are `shl`/`shr %cl`, which mask the
# count to 5 bits in hardware with no explicit AND on either side, so ordinal 32 addresses
# chain 0's bit. Nothing in any of the four modules bounds numspringbones; the largest
# shipped count is 25 (manbat).
SPRING_MASK_BITS = 32


# Each is the most common value the corpus carries for that field, over all 600 records in
# 107 of the 4445 shipped files -- unk08 60.0 on 539 of them, gravity 3.0 on 202, damping 0.9
# on 351, springexp 0.3 on 326, maxangledeg 30.0 on 259. Nothing in any of the four modules
# bounds any of the five, so these are what Troika wrote rather than a legal range.
SPRING_DEFAULTS = (("unk08", 60.0), ("gravity", 3.0), ("damping", 0.9),
                   ("springexp", 0.3), ("maxangledeg", 30.0))


def add_springbone(d, bone, endbone=-1, disabled=False, **fields):
    """Append one spring bone chain, return its ordinal.

    The five floats are `SPRING_DEFAULTS` unless named; there is no other spelling of them
    in the addon, the panel's Add button reading the same table through
    `blender_export.spring_defaults`.

    `endbone` -1 runs the chain first-child to the leaf, which 600 of 600 shipped records
    do. Anything else has to be the start bone or below it: SpringBoneChain_Construct
    (client.dll 0x100ac1dd) walks UP from the end bone and ends at `candidate < startbone`
    with no test that the start bone was ever reached, so a sideways end bone builds a
    chain the start bone is not in, silently.

    `disabled` writes the -1-bone form. On top of encoding the bone it makes SetModel set
    the chain's mask bit, and it makes CBaseAnimating::LookupPhysicsChain -- which compares
    the raw field -- never match, so nothing in the game switches the chain back on.
    """
    if not 0 <= bone < len(d.bones):
        raise Refused("spring bone chain cites bone %d of %d" % (bone, len(d.bones)))
    k = len(d.springbones)
    if disabled and k >= SPRING_MASK_BITS:
        raise Refused("spring bone chain %d cannot start switched off: the engine sets bit "
                      "%d of a 32-bit mask for it, which belongs to chain %d"
                      % (k, k % SPRING_MASK_BITS, k % SPRING_MASK_BITS))
    if endbone != -1:
        if not 0 <= endbone < len(d.bones):
            raise Refused("spring bone chain %d ends at bone %d of %d, which is neither -1 "
                          "nor a bone" % (k, endbone, len(d.bones)))
        up, steps = endbone, 0
        while up >= 0 and up != bone and steps <= len(d.bones):
            up = struct.unpack_from("<i", d.bones[up].raw, 0x04)[0]
            steps += 1
        if up != bone:
            raise Refused("spring bone chain %d starts at %r and ends at %r, which is not "
                          "below it" % (k, d.bones[bone].name, d.bones[endbone].name))
    vals = dict(SPRING_DEFAULTS)
    for key in fields:
        if key not in vals:
            raise TypeError("add_springbone got no field called %r" % key)
    vals.update(fields)
    raw = bytearray(28)
    struct.pack_into("<2i5f", raw, 0, -1 - bone if disabled else bone, endbone,
                     *[vals[f] for f, _ in SPRING_DEFAULTS])
    d.springbones.append(Rec(raw))
    return k


def remove_springbone(d, k):
    """Drop one spring bone chain, return the record.

    Nothing in the file names a chain by its ordinal -- the disable mask is runtime state
    and animation events 2070 and 2071 carry a bone NAME through LookupPhysicsChain -- so
    the records after it renumber with nothing to patch anywhere.
    """
    if not 0 <= k < len(d.springbones):
        raise Refused("no spring bone chain %d to remove: the file has %d"
                      % (k, len(d.springbones)))
    return d.springbones.pop(k)


def add_include(d, name):
    """Append one chained model, return its index.  `name` is the path the engine resolves,
    'models/character/pc/male/pcidles_allsequences.mdl'.

    All 116 bytes go out zero. `emit` patches the only two the file supplies -- the name at
    +0x00 and the bone map at +0x10 -- and every other field is runtime scratch that
    engine.dll `Studio_BuildChainedModelBoneMaps` @2000ce40 initialises before it reads any
    of them, so the zeros are correct by construction rather than merely tolerated.
    """
    d.includes.append(Rec(bytearray(116), name))
    return len(d.includes) - 1


def set_includes(d, paths):
    """The chained models, in the order the engine looks through them. A path the file has
    already keeps its record and its spelling."""
    def key(p):
        return str(p or "").replace("\\", "/").strip().lower()

    had, d.includes = d.includes, []
    for p in paths:
        if key(p) in {key(r.name) for r in d.includes}:
            continue
        rec = next((r for r in had if key(r.name) == key(p)), None)
        if rec is None:
            add_include(d, str(p).replace("\\", "/").strip())
        else:
            d.includes.append(rec)
    return [r.name for r in d.includes]


def set_cdtextures(d, paths):
    """The directories under `materials/` a name is tried against, in order.

    A list and not a string: the lookup is a cross product, each of `numtextures` names
    against each of these until one resolves, and nothing binds a prefix to a particular
    material -- `toreador_female_armor_0` carries 11 for 10 materials. No separator is
    inserted at the join, so an entry naming a directory ends in a slash. Normalising
    separators and dropping repeats differs from the shipped bytes on 106 of 4445 models,
    which resolve the same either way.
    """
    out = []
    for p in ([paths] if isinstance(paths, str) else paths):
        p = _norm_cdtexture(p)
        if p not in out:
            out.append(p)
    d.cdtextures = out
    return out


def _norm_cdtexture(p):
    return str(p).replace("\\", "/").strip()


def add_cdtexture(d, path):
    """Append a directory the list does not already carry. True if it was new.

    Resolution is a cross product -- every material name against every directory until one
    resolves -- so a new entry at the end cannot change what already resolved, and order
    decides only which of two candidates wins. Normalising here is what lets a repeat
    compare equal to an entry `set_cdtextures` wrote.
    """
    p = _norm_cdtexture(path)
    if p in d.cdtextures:
        return False
    d.cdtextures.append(p)
    return True


def add_texture(d, name):
    """One `mstudiotexture_t` and no skinref: a record only a skin family's row names.

    648 shipped models carry a record no strip group reaches, so one no mesh draws in the
    first family is legal. Returns its index.
    """
    if not d.cdtextures:
        set_cdtextures(d, "models/")
    d.textures.append(Rec(bytearray(20), name))
    return len(d.textures) - 1


def add_material(d, name, cdtexture=None):
    """One `mstudiotexture_t`, with the one-family skin table rebuilt around it.

    `cdtexture` is the directory this material's `.vmt` lives in and is appended when the
    file does not already carry it. The list is the file's and not this material's, so an
    existing entry is never replaced and never reordered. `None` leaves a populated list
    alone and seeds an empty one with `models/`, which only `new()` can produce -- 4442 of
    the 4445 shipped models are not `models/`, so that default is a marker and not a guess.

    The new texture is appended to every skin family rather than the table being rebuilt as
    one. 201 shipped models carry more than one family, and each is a whole row of
    `numskinref` shorts, so rebuilding would drop every family but the first. Rebuilding is
    only correct where there is nothing to lose, which is a table with no rows at all.
    """
    if cdtexture is not None:
        add_cdtexture(d, cdtexture)
    elif not d.cdtextures:
        set_cdtextures(d, "models/")
    d.textures.append(Rec(bytearray(20), name))
    ref = len(d.textures) - 1
    if d.skin:
        for row in d.skin:
            row.append(ref)
    else:
        d.skin = [list(range(len(d.textures)))]
    return ref


# The largest position delta the 8-byte record can spell: 255/255 * g_flexPositionDeltaScale.
MAX_VERTANIM1_DELTA = M.FLEX_POSITION_DELTA_SCALE
# 32767, from the signed short the reader sign-extends at 0x2c0509a8 and 0x2c050af0.
MAXSTUDIOFLEXVERTS = 32767
# studiomdl.cpp:2649-2652, on 13 551 of 16 408 shipped rule-driven flexes. R_StudioFlexVerts
# 0x2c050860 skips a flex unless target0 < w < target3, so all-zero is never drawn.
FLEX_TARGET = (0.0, 1.0, 10.0, 11.0)


def _flex_records(records, vertanimtype):
    """[(mesh-local index, delta, ndelta)] as the payload bytes of `vertanimtype`.

    The direction of each delta goes to the nearest `g_normalOffsetTable` entry and its
    length to a byte -- x8.0 for the position in the 8-byte form, x2.0 for the normal in
    both, which is the FADD ST0,ST0 the reader does. The 20-byte form keeps the position
    delta as raw floats and is the only way past 8.0 units.
    """
    out = bytearray()
    for index, delta, ndelta in records:
        nl = (ndelta[0] ** 2 + ndelta[1] ** 2 + ndelta[2] ** 2) ** 0.5
        if nl > 0.0:
            no = NT.encode(1, ndelta)
            ns = min(255, int(round(nl / M.FLEX_NORMAL_DELTA_SCALE * 255.0)))
        else:
            no, ns = 0, 0
        if vertanimtype:
            dl = (delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2) ** 0.5
            if dl > 0.0:
                do = NT.encode(1, delta)
                ds = min(255, int(round(dl / M.FLEX_POSITION_DELTA_SCALE * 255.0)))
            else:
                do, ds = 0, 0
            out += M._VERTANIM1.pack(index, do, no, ds, ns)
        else:
            out += M._VERTANIM0.pack(index, 0, delta[0], delta[1], delta[2], no, ns, 0)
    return bytes(out)


def flexdesc_index(d, name):
    """The `mstudioflexdesc_t` slot holding `name`, appended if the file has none."""
    for i, r in enumerate(d.flexdescs):
        if r.name == name:
            return i
    d.flexdescs.append(Rec(bytearray(4), name))
    return len(d.flexdescs) - 1


def drop_flexdescs(d, gone):
    """Take the flexdesc slots `gone`, which nothing names, out of `d`, and renumber each
    later slot a flex rule, a flex record, an eyeball or the mouth names."""
    dropped = set(gone)
    gone = sorted(dropped)
    if not gone:
        return

    def moved(i):
        return i - bisect.bisect_left(gone, i)

    def renumber(raw, off):
        struct.pack_into("<i", raw, off, moved(struct.unpack_from("<i", raw, off)[0]))

    d.flexdescs = [r for i, r in enumerate(d.flexdescs) if i not in dropped]
    for r in d.flexrules:
        renumber(r.raw, 0)
        ops = bytearray(r.extra.get("ops") or b"")
        for at in range(0, len(ops), 8):
            if struct.unpack_from("<i", ops, at)[0] == M.STUDIO_FETCH2:
                renumber(ops, at + 4)
        r.extra["ops"] = bytes(ops)
    for bp in d.bodyparts:
        for mr in bp.kids:
            for mesh in mr.kids:
                for f in mesh.kids:
                    renumber(f.raw, 0)
            for e in (mr.extra or {}).get("eyes") or ():
                offs = [0x44 + 4 * k for k in range(6)] + [0x74, 0x78]
                # All eight at zero is an eyeball with no lid flexes, which names no slot.
                if any(struct.unpack_from("<i", e.raw, o)[0] for o in offs):
                    for o in offs:
                        renumber(e.raw, o)
    for r in d.mouths:
        renumber(r.raw, 16)


def add_flex(d, bi, mi, k, name, records, target=None):
    """One `mstudioflex_t` on mesh `k`, its payload encoded from `records`.

    `target` is the four ramp points; None is `FLEX_TARGET`.

    `records` is [(mesh-local index, position delta, normal delta), ...], the deltas at
    flex weight 1 in the file's own units. The form is chosen by what the deltas need:
    the 8-byte one unless some position delta is longer than 8.0 units, which only
    mingxiao_transformation reaches among the shipped models.

    A key must lie in [0, mesh->numvertices) -- the reader adds it to the mesh's first
    vertex with nothing bounding it -- so a caller that renumbered the mesh must rebuild
    these rather than carry them.
    """
    mr = d.bodyparts[bi].kids[mi]
    if not 0 <= k < len(mr.kids):
        raise Refused("bodypart %d model %d has no mesh %d" % (bi, mi, k))
    mesh = mr.kids[k]
    numvertices = struct.unpack_from("<i", mesh.raw, 0x08)[0]
    if len(records) > MAXSTUDIOFLEXVERTS:
        raise Refused("flex %r moves %d vertices, and the game reads the count as a signed "
                      "16-bit number, so %d is the most a flex can move"
                      % (name, len(records), MAXSTUDIOFLEXVERTS))
    for index, _delta, _ndelta in records:
        if not 0 <= index < numvertices:
            raise Refused("flex %r names mesh-local vertex %d, outside [0, %d)"
                          % (name, index, numvertices))
    vertanimtype = 1
    for _index, delta, _ndelta in records:
        if (max(abs(c) for c in delta) > MAX_VERTANIM1_DELTA
                or ((delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2) ** 0.5
                    > MAX_VERTANIM1_DELTA)):
            vertanimtype = 0
            break
    raw = bytearray(32)
    struct.pack_into("<i", raw, 0x00, flexdesc_index(d, name))
    struct.pack_into("<4f", raw, 0x04, *(FLEX_TARGET if target is None else target))
    struct.pack_into("<i", raw, 0x14, len(records))
    struct.pack_into("<i", raw, 0x1c, vertanimtype)
    mesh.kids.append(Rec(raw, None, None,
                         {"payload": _flex_records(records, vertanimtype)}))
    return len(mesh.kids) - 1


def driven_flexdescs(d):
    """The flexdesc slots something weights: a flex rule's target, or an eyeball's eight.

    16 408 shipped flexes sit on a rule's slot, 1 652 on an eyeball's, none elsewhere. All
    eight at zero is an eyeball with no lid flexes, so it names no slot.
    """
    out = {struct.unpack_from("<i", r.raw, 0)[0] for r in d.flexrules}
    for bp in d.bodyparts:
        for mr in bp.kids:
            for e in (mr.extra or {}).get("eyes") or ():
                ids = (struct.unpack_from("<6i", e.raw, 0x44)
                       + struct.unpack_from("<2i", e.raw, 0x74))
                if any(ids):
                    out.update(ids)
    return out


def undriven_flexes(d):
    """The names of the flexes nothing weights, sorted, each once."""
    driven = driven_flexdescs(d)
    out = set()
    for bp in d.bodyparts:
        for mr in bp.kids:
            for mesh in mr.kids:
                for f in mesh.kids:
                    fd = struct.unpack_from("<i", f.raw, 0)[0]
                    if fd not in driven:
                        out.add(d.flexdescs[fd].name if 0 <= fd < len(d.flexdescs)
                                else "#%d" % fd)
    return sorted(out)


def flex_record_deltas(rec):
    """[(mesh-local index, position delta or None, normal delta or None)] off one
    `mstudioflex_t` of the tree."""
    n = struct.unpack_from("<i", rec.raw, 0x14)[0] & 0xFFFF
    vt = 1 if struct.unpack_from("<i", rec.raw, 0x1c)[0] & 0xFFFF else 0
    blob = rec.extra["payload"]
    out = []
    for k in range(n):
        v = M.VertAnim()
        if vt:
            (v.index, v.delta_offset, v.ndelta_offset,
             v.delta_scale, v.ndelta_scale) = M._VERTANIM1.unpack_from(blob, k * 8)
            v.delta = None
        else:
            (v.index, _pad, dx, dy, dz, v.ndelta_offset,
             v.ndelta_scale, _pad2) = M._VERTANIM0.unpack_from(blob, k * 20)
            v.delta = (dx, dy, dz)
        dd = M.flex_delta(v, vt)
        out.append((v.index,) + (dd or (None, None)))
    return out


def flex_target_key(t):
    """Four targets as the file stores them, float32, so a stamp compares exactly."""
    return struct.unpack("<4f", struct.pack("<4f", *t))


def flex_groups(d, bi, mi, others=()):
    """{(flexdesc name, target): (records, summed deltas)} over one model's flexes, grouped
    the way the import makes shape keys of them.

    `records` is [(mesh, Rec)] in file order and the sum is {(mesh, mesh-local index):
    delta}, what the import puts in the one key. `others` holds lists of records counted as
    those of further meshes.
    """
    groups = {}
    for k, recs in enumerate([*(x.kids for x in d.bodyparts[bi].kids[mi].kids), *others]):
        for rec in recs:
            fd = struct.unpack_from("<i", rec.raw, 0)[0]
            if not 0 <= fd < len(d.flexdescs):
                continue
            t = struct.unpack_from("<4f", rec.raw, 4)
            groups.setdefault((d.flexdescs[fd].name, t), []).append((k, rec))
    out = {}
    for key, recs in groups.items():
        total = {}
        for k, rec in recs:
            for j, delta, _ndelta in flex_record_deltas(rec):
                if delta is None:
                    continue
                t = total.setdefault((k, j), [0.0, 0.0, 0.0])
                for c in range(3):
                    t[c] += delta[c]
        out[key] = (recs, total)
    return out


def clear_flexes(d, bi, mi):
    """Drop every flex of one model. Returns how many went."""
    n = 0
    for mesh in d.bodyparts[bi].kids[mi].kids:
        n += len(mesh.kids)
        mesh.kids = []
    return n


def _tangent_basis(verts, tris):
    """One (x, y, z, w) per vertex, None where no triangle gave a usable UV basis.

    The array is read: `R_AddVertexToMesh` StudioRender.dll:0x2c013ca3 copies all sixteen
    bytes into the hardware vertex buffer for every vertex of every model, outside every
    filetype and material branch. `w` is the bitangent handedness, which the corpus carries
    negative on 3 814 304 of 5 815 551 records, so a constant 1.0 is wrong on two thirds of
    them.
    """
    acc = [[0.0] * 6 for _ in verts]
    for tri in tris:
        try:
            a, b, c = (verts[i] for i in tri)
        except IndexError:
            continue
        e1 = [b[0][k] - a[0][k] for k in range(3)]
        e2 = [c[0][k] - a[0][k] for k in range(3)]
        du1, dv1 = b[2][0] - a[2][0], b[2][1] - a[2][1]
        du2, dv2 = c[2][0] - a[2][0], c[2][1] - a[2][1]
        det = du1 * dv2 - du2 * dv1
        if not det:
            continue
        pu = [(e1[k] * dv2 - e2[k] * dv1) / det for k in range(3)]
        pv = [(e2[k] * du1 - e1[k] * du2) / det for k in range(3)]
        for i in tri:
            if 0 <= i < len(acc):
                r = acc[i]
                for k in range(3):
                    r[k] += pu[k]
                    r[3 + k] += pv[k]
    out = []
    for v, r in zip(verts, acc):
        n = _unit(v[1]) or (0.0, 0.0, 1.0)
        d = n[0] * r[0] + n[1] * r[1] + n[2] * r[2]
        t = _unit((r[0] - n[0] * d, r[1] - n[1] * d, r[2] - n[2] * d))
        if t is None:
            out.append(None)
            continue
        cx = (n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2],
              n[0] * t[1] - n[1] * t[0])
        h = cx[0] * r[3] + cx[1] * r[4] + cx[2] * r[5]
        out.append(t + (-1.0 if h < 0.0 else 1.0,))
    return out


def _tangents(verts, tris):
    """One `mstudiotangent_t` per vertex, off the mesh's own triangles.

    The array is read: `R_AddVertexToMesh` StudioRender.dll:0x2c013ca3 copies all sixteen
    bytes into the hardware vertex buffer for every vertex of every model, outside every
    filetype and material branch. `w` is the bitangent handedness, which the corpus carries
    negative on 3 814 304 of 5 815 551 records, so a constant 1.0 is wrong on two thirds of
    them.

    A vertex no triangle with a usable UV determinant reaches gets an arbitrary
    perpendicular, which is all a from-scratch write has to give it. A rewrite of an
    existing file keeps the file's own vector there instead -- `retangent_block`.
    """
    return [b if b is not None else _perp(_unit(v[1]) or (0.0, 0.0, 1.0)) + (1.0,)
            for v, b in zip(verts, _tangent_basis(verts, tris))]


def corner_handedness(verts, tris):
    """{(triangle, corner): True where left-handed}, by studiomdl's per-vertex rule
    `dot(cross(s, t), n) < 0` applied to one triangle's s and t; a zero UV area gives none."""
    out = {}
    for ti, tri in enumerate(tris):
        a, b, c = (verts[i] for i in tri)
        e1 = [b[0][k] - a[0][k] for k in range(3)]
        e2 = [c[0][k] - a[0][k] for k in range(3)]
        du1, dv1 = b[2][0] - a[2][0], b[2][1] - a[2][1]
        du2, dv2 = c[2][0] - a[2][0], c[2][1] - a[2][1]
        det = du1 * dv2 - du2 * dv1
        if not det:
            continue
        s = [(e1[k] * dv2 - e2[k] * dv1) / det for k in range(3)]
        t = [(e2[k] * du1 - e1[k] * du2) / det for k in range(3)]
        st = (s[1] * t[2] - s[2] * t[1], s[2] * t[0] - s[0] * t[2], s[0] * t[1] - s[1] * t[0])
        for corner, i in enumerate(tri):
            n = verts[i][1]
            out[(ti, corner)] = st[0] * n[0] + st[1] * n[1] + st[2] * n[2] < 0.0
    return out


def split_handedness(verts, tris):
    """(verts, tris, sources): each vertex whose triangles disagree in handedness gains a
    copy holding its left-handed triangles; `sources[k]` is the vertex copy k came from.

    One `w` per vertex draws one side of a UV mirror seam with its bump lighting inverted.
    Troika's files split such a vertex at 11 539 points over 519 of 3027 filetype-0 models.
    """
    sides = corner_handedness(verts, tris)
    seen = {}
    for (ti, corner), left in sides.items():
        seen.setdefault(tris[ti][corner], set()).add(left)
    copy, sources = {}, []
    for i in sorted(i for i, got in seen.items() if len(got) == 2):
        copy[i] = len(verts) + len(sources)
        sources.append(i)
    out = []
    for ti, tri in enumerate(tris):
        out.append(tuple(copy[i] if i in copy and sides.get((ti, corner)) else i
                         for corner, i in enumerate(tri)))
    return list(verts) + [verts[i] for i in sources], out, sources


# Which bytes of a vertex record a tangent is computed from. filetype 0 keeps its skinning
# in the first twelve; 1 and 2 carry nothing but position, normal and UV.
_GEOM_SPAN = {0: (12, 44), 1: (0, 12), 2: (0, 8)}


def moved_vertices(filetype, donor, new, n, carry=None):
    """Which of `n` written vertices differ from the donor in position, normal or UV.

    The written bytes and not the scene values, so a move the model's own quantisation
    cannot express does not count, and neither does a field the export was not asked for.
    A vertex the donor block is too short to hold counts as moved.

    `carry` names the donor index each written vertex came from, None for one the edit
    added. Without it written index i is compared against donor index i, which is the
    contract an append satisfies and a delete does not.
    """
    lo, hi = _GEOM_SPAN[filetype]
    stride = M.VERTEX_STRIDE[filetype]
    out = set()
    for i in range(n):
        j = i if carry is None else (carry[i] if i < len(carry) else None)
        if j is None:
            out.add(i)
            continue
        o, p = i * stride, j * stride
        if p + hi > len(donor) or new[o + lo:o + hi] != donor[p + lo:p + hi]:
            out.add(i)
    return out


# How far a written vertex may stand off the donor's own carried through `place` and read
# as unedited. A quantised normal snaps to a table 2.0 or 10.5 degrees apart.
PLACED_POSITION_TOL = 1e-3
_PLACED_NRM = {0: 1e-4, 1: 0.035, 2: 0.19}


def _cofactor(L):
    """det(L) times L's inverse transpose, which is what carries a normal, and defined
    where L is singular."""
    (a, b, c), (d, e, f), (g, h, i) = L
    return [[e * i - f * h, f * g - d * i, d * h - e * g],
            [c * h - b * i, a * i - c * g, b * g - a * h],
            [b * f - c * e, c * d - a * f, a * e - b * d]]


def _det(place):
    """The determinant of `place`'s 3x3."""
    L = [row[:3] for row in place[:3]]
    return sum(x * y for x, y in zip(L[0], _cofactor(L)[0]))


def turn_tangents(tb, place):
    """`tb` with each record's direction carried through `place`'s 3x3 and made unit again.
    `w` changes sign where `place` mirrors, as the cross product it scales turns around."""
    L = [row[:3] for row in place[:3]]
    side = -1.0 if _det(L) < 0.0 else 1.0
    out = bytearray(tb)
    for o in range(0, len(tb) - 15, 16):
        x, y, z, w = struct.unpack_from("<4f", tb, o)
        t = _unit([L[r][0] * x + L[r][1] * y + L[r][2] * z for r in range(3)])
        if t is not None:
            struct.pack_into("<4f", out, o, t[0], t[1], t[2], w * side)
    return bytes(out)


def turn_flexes(mr, place):
    """Every flex record of the model `mr` with its deltas carried through `place`'s 3x3, as
    the vertices they move are. Call it before the model's vertices are written.

    A turned record takes the 20-byte form, whose position deltas are floats: a byte of
    length would read back as an edit of the shape key on the next export."""
    L = [row[:3] for row in place[:3]]
    if (all(abs(L[r][c] - (r == c)) <= 1e-6 for r in range(3) for c in range(3))
            or not any(mesh.kids for mesh in mr.kids)):
        return
    side = -1.0 if _det(L) < 0.0 else 1.0
    C = [[x * side for x in row] for row in _cofactor(L)]

    def turned(v):
        q = [sum(C[r][c] * v[c] for c in range(3)) for r in range(3)]
        now, was = (sum(x * x for x in u) ** 0.5 for u in (q, v))
        return [x * was / now for x in q] if now else q

    filetype = struct.unpack_from("<i", mr.raw, 0x9c)[0]
    vb = mr.extra["verts"]
    vs = M.decode_vertices(filetype, vb, 0, len(vb) // M.VERTEX_STRIDE[filetype],
                           struct.unpack_from("<3f", mr.raw, 0xa0),
                           struct.unpack_from("<3f", mr.raw, 0xac))
    for mesh in mr.kids:
        first = struct.unpack_from("<i", mesh.raw, 0x0c)[0]
        for rec in mesh.kids:
            deltas = flex_record_deltas(rec)
            if any(delta is None for _j, delta, _nd in deltas):
                continue
            records = []
            for j, delta, ndelta in deltas:
                n = vs[first + j].normal
                a, b = turned(n), turned([n[c] + ndelta[c] for c in range(3)])
                records.append((j, [sum(L[r][c] * delta[c] for c in range(3))
                                    for r in range(3)], [b[c] - a[c] for c in range(3)]))
            rec.extra["payload"] = _flex_records(records, 0)
            struct.pack_into("<H", rec.raw, 0x1c, 0)


def _placed_moved(filetype, donor, new, n, place, carry, quant_offset, quant_scale):
    """`moved_vertices` for a model `placed` moved: an unedited vertex reads back as the
    donor's own carried through `place`, which float rounding keeps from matching bytes."""
    stride = M.VERTEX_STRIDE[filetype]
    dv = M.decode_vertices(filetype, donor, 0, len(donor) // stride, quant_offset,
                           quant_scale)
    nv = M.decode_vertices(filetype, new, 0, n, quant_offset, quant_scale)
    L = [row[:3] for row in place[:3]]
    side = -1.0 if _det(L) < 0.0 else 1.0
    C = [[x * side for x in row] for row in _cofactor(L)]
    tol = _PLACED_NRM.get(filetype, _PLACED_NRM[0])
    out = set()
    for i in range(n):
        j = i if carry is None else (carry[i] if i < len(carry) else None)
        if j is None or not 0 <= j < len(dv):
            out.add(i)
            continue
        a, b = nv[i], dv[j]
        p = [sum(L[r][c] * b.pos[c] for c in range(3)) + place[r][3] for r in range(3)]
        q = [sum(C[r][c] * b.normal[c] for c in range(3)) for r in range(3)]
        lq = sum(x * x for x in q) ** 0.5
        ln = sum(x * x for x in b.normal) ** 0.5
        q = [x * ln / lq for x in q] if lq else q
        if (max(abs(a.pos[c] - p[c]) for c in range(3)) > PLACED_POSITION_TOL
                or max(abs(a.normal[c] - q[c]) for c in range(3)) > tol
                or max(abs(a.uv[c] - b.uv[c]) for c in range(2)) > 1e-6):
            out.add(i)
    return out


def _ring(moved, tris, n):
    """`moved` plus every vertex sharing a triangle with one of them."""
    out = set(moved)
    for t in tris:
        if any(x in moved for x in t):
            out.update(x for x in t if 0 <= x < n)
    return out


def retangent_block(filetype, donor_vb, new_vb, donor_tb, tris,
                    quant_offset=None, quant_scale=None, also=(), carry=None, place=None):
    """(the model's tangent block, how many records it rewrote).

    A tangent is a function of the geometry, so an edit stales it -- and not only on the
    vertex that moved. `dP/du` is accumulated over the triangles a vertex belongs to, so
    every corner of a triangle one end of which moved is stale too, which is what `_ring`
    adds.

    Every other vertex keeps the file's own vector, and a wholesale rewrite is not
    available: the shipped array reproduces from the UVs on some models and not on others
    -- dot above 0.99 on 95.9% of `andrei`'s 2477 vertices, 50.8% of
    `blueblood_female`'s 9129 and 0.0% of `tray`'s 142 -- so rewriting an untouched
    vertex replaces a shipped vector with a different one for no reason.
    `plans/tangent-basis.py` has the corpus measurement.

    `also` is the vertices a changed triangle set stales, which moves no vertex byte. They
    are not `_ring`-expanded: dropping a triangle changes the accumulation of its own three
    corners and of nothing else.

    `place` is the 4x4 `placed` baked into the model's object, with `donor_tb` already put
    through `turn_tangents`. A tangent is carried by the transform as the geometry is, so a
    vertex counts as moved only where it stands off the donor's own carried through it.
    """
    stride = M.VERTEX_STRIDE.get(filetype)
    n = len(new_vb) // stride if stride else 0
    tris = list(tris)
    if not n or len(donor_tb) < n * 16 or not tris:
        return donor_tb, 0
    moved = (moved_vertices(filetype, donor_vb, new_vb, n, carry) if place is None
             else _placed_moved(filetype, donor_vb, new_vb, n, place, carry, quant_offset,
                                quant_scale))
    want = _ring(moved, tris, n) | {x for x in also if 0 <= x < n}
    if not want:
        return donor_tb, 0
    vs = M.decode_vertices(filetype, new_vb, 0, n, quant_offset, quant_scale)
    got = _tangent_basis([(v.pos, v.normal, v.uv, ()) for v in vs], tris)
    out, done = bytearray(donor_tb), 0
    for i in sorted(want):
        # None is a vertex every triangle of which has a zero UV determinant, or which no
        # triangle reaches at all. The file's vector stands rather than an invented one.
        if got[i] is None:
            continue
        b = struct.pack("<4f", *got[i])
        if bytes(out[i * 16:i * 16 + 16]) != b:
            out[i * 16:i * 16 + 16] = b
            done += 1
    return bytes(out), done


def _canon3(t):
    """A triangle rotated to start at its lowest corner: rotation-blind, winding-keeping."""
    t = tuple(t)
    i = t.index(min(t))
    return t[i:] + t[:i]


def _face_moved(old_tris, tris, was, new_n, carry=None):
    """Corners of every triangle this mesh gained or lost, in the new numbering.

    `old_tris` is model-local, so a triangle is this mesh's when all three corners fall in
    its donor run, and re-bases on it. Multiplicity counts -- 11 shipped models carry a
    repeated triangle.

    `carry` renumbers the donor's corners onto the written vertices, since a delete shifts
    every survivor after the hole. A triangle one corner of which was deleted has no
    counterpart at all, so it counts as lost and its surviving corners are stale.
    """
    old_n, old_off = was
    new_of = None if carry is None else {o: j for j, o in enumerate(carry)
                                         if o is not None}
    a, b = {}, {}
    for t in old_tris:
        if all(old_off <= x < old_off + old_n for x in t):
            local = [x - old_off for x in t]
            if new_of is not None:
                local = [new_of.get(x) for x in local]
                if any(x is None for x in local):
                    a[("lost",) + tuple(sorted(
                        x for x in local if x is not None))] = 1
                    continue
            k = _canon3(tuple(local))
            a[k] = a.get(k, 0) + 1
    for t in tris:
        k = _canon3(t)
        b[k] = b.get(k, 0) + 1
    out = set()
    for k in set(a) | set(b):
        if a.get(k, 0) != b.get(k, 0):
            out.update(x for x in k
                       if isinstance(x, int) and 0 <= x < new_n)
    return out


def _retangent_run(ptb, pvb, old_vb, old_tb, was, new_n, tris, old_tris=None,
                   carry=None, place=None):
    """Rewrite one mesh run's tangents: the donor's, patched where the edit reached.

    `_pack_verts` has already put a fresh accumulation in `ptb`, which is right for a
    from-scratch write and wrong here -- it disagrees with the shipped vector on most
    models, and where the UV basis is degenerate it is an arbitrary perpendicular. So the
    donor's run goes back underneath and `retangent_block` patches over it.

    `carry` names the donor vertex each written one came from, so a delete puts each
    survivor's own vector back under its new index rather than the vector of whatever
    donor vertex now shares that number.
    """
    old_n, old_off = was
    avail = max(0, len(old_tb) // 16 - old_off)
    base = bytearray(ptb)
    if carry is None:
        keep = max(0, min(old_n, new_n, avail))
        base[:keep * 16] = old_tb[old_off * 16:(old_off + keep) * 16]
    else:
        for j in range(min(new_n, len(carry))):
            o = carry[j]
            if o is None or not 0 <= o < min(old_n, avail):
                continue
            src = (old_off + o) * 16
            base[j * 16:j * 16 + 16] = old_tb[src:src + 16]
    out, n = retangent_block(0, old_vb[old_off * 44:(old_off + old_n) * 44],
                             bytes(pvb), bytes(base), tris,
                             also=() if old_tris is None
                             else _face_moved(old_tris, tris, was, new_n, carry),
                             carry=carry, place=place)
    ptb[:] = out
    return n


def _pack_verts(verts, tris=()):
    """`mstudiovertex0_t[]` and its tangent array for one run of vertices."""
    vb, tb = bytearray(), bytearray()
    tang = _tangents(verts, tris)
    for i, (pos, nrm, uv, binding) in enumerate(verts):
        b = sorted(binding, key=lambda x: -x[1])[:4]
        tot = sum(w for _i, w in b) or 1.0
        q = [int(round(255 * w / tot)) for _i, w in b]
        while len(q) < 3:
            q.append(0)
        # The three bytes sum to 255 exactly; a fourth bone keeps its index and the engine
        # derives its weight as the remainder.
        if len(b) < 4:
            q[0] += 255 - sum(q[:3])
        vb += bytes(max(0, min(255, x)) for x in q[:3]) + bytes((len(b),))
        vb += struct.pack("<4h", *([i for i, _w in b] + [0] * (4 - len(b))))
        vb += struct.pack("<3f", *pos) + struct.pack("<3f", *nrm)
        vb += struct.pack("<2f", *uv)
        tb += struct.pack("<4f", *tang[i])
    return vb, tb


def _mesh_record(material, verts, faces, offset):
    """One new mesh as (vertex bytes, tangent bytes, Rec), its vertices at `offset`."""
    pvb, ptb = _pack_verts(verts, faces)
    raw = bytearray(60)
    struct.pack_into("<i", raw, 0x00, material)
    struct.pack_into("<2i", raw, 0x08, len(verts), offset)
    struct.pack_into("<3f", raw, 0x24, *[sum(v[0][k] for v in verts) / max(1, len(verts))
                                         for k in range(3)])
    return pvb, ptb, Rec(raw)


def add_mesh_to_model(d, bi, mi, material, verts, faces):
    """One new mesh after the last one of a filetype-0 model, with no flex and no cloth.
    `verts` and `faces` are `add_model`'s. Returns its index."""
    mr = d.bodyparts[bi].kids[mi]
    pvb, ptb, rec = _mesh_record(material, verts, faces, len(mr.extra["tangents"]) // 16)
    mr.extra["verts"] += bytes(pvb)
    mr.extra["tangents"] += bytes(ptb)
    mr.kids.append(rec)
    return len(mr.kids) - 1


def add_model(d, meshes, bodypart="studio", model="model", is_new_bodypart=True):
    """One bodypart holding one model whose meshes share a vertex array, or without
    `is_new_bodypart` one more model of the last bodypart. Returns the bodypart's index.

    `meshes` is [(material, verts, faces), ...]; `verts` is
    [(pos, normal, uv, [(bone, weight), ...]), ...] and `faces` triples of indices into
    that mesh's own `verts`.  A mesh owns a contiguous run of the model's array, which is
    what `mstudiomesh_t.vertexoffset` addresses, so the runs concatenate in order.

    Only filetype 0 is emitted: 1 and 2 quantise through the model's
    quant_offset/quant_scale, which a from-scratch caller would have to fit.
    """
    vb, tb, recs, face_lists, offset, radius = \
        bytearray(), bytearray(), [], [], 0, 0.0
    for material, verts, faces in meshes:
        pvb, ptb, rec = _mesh_record(material, verts, faces, offset)
        vb += pvb
        tb += ptb
        recs.append(rec)
        face_lists.append(list(faces))
        offset += len(verts)
        radius = max([radius] + [sum(x * x for x in v[0]) ** 0.5 for v in verts])

    moraw = bytearray(224)
    moraw[0:128] = file_text(model, "model")[:127].ljust(128, b"\0")
    struct.pack_into("<f", moraw, 0x84, radius)

    mo = Rec(moraw, None, recs,
             {"verts": bytes(vb), "tangents": bytes(tb), "eyes": []})
    if not is_new_bodypart:
        d.bodyparts[-1].kids.append(mo)
        d.faces[-1].append(face_lists)
        return len(d.bodyparts) - 1
    bp = Rec(bytearray(16), bodypart, [mo])
    # The product of the earlier bodyparts' model counts, as on 4540 of 4540 shipped ones.
    base = 1
    for was in d.bodyparts:
        base *= max(1, len(was.kids))
    struct.pack_into("<i", bp.raw, 0x08, base)
    d.bodyparts.append(bp)
    d.faces.append([face_lists])
    return len(d.bodyparts) - 1


def add_mesh(d, verts, faces, material=0, bodypart="studio", model="model"):
    """One bodypart holding one model holding one mesh."""
    return add_model(d, [(material, verts, faces)], bodypart, model)


def _skin_key(rec, at):
    """What a filetype-0 record's skin block says, without its slot order.

    `_pack_verts` sorts by descending weight, so a vertex whose two bones differ by 1/255
    comes back with its slots swapped -- the same skinning, different bytes. The file's
    order is not derivable from anything, which is why it is kept rather than reproduced.
    """
    w = list(rec[at:at + 3])
    w.append(255 - sum(w))
    n = rec[at + 3] % 5
    return sorted(zip(struct.unpack_from("<4h", rec, at + 4)[:n], w[:n]))


def _carry_vertex_fields(pvb, old_vb, was, verts, carry=None):
    """Give each vertex an edit did not add its donor `bonecountcode` and tangent back, and
    its normal where the scene's is the same but for rounding.

    Only `code % 5` is read, and the high bits are never zero for a given count and mean
    something unread, so `mesh_write.count_code` keeps them and `_pack_verts` cannot --
    it has no donor to keep them from. The tangent is `_retangent_run`'s, which needs the
    fresh accumulation this leaves alone.

    `carry` names the donor vertex each written one came from; without it written index j
    is donor index j, which a delete breaks.

    `verts` holds the scene's weights as they are. `_pack_verts` divides them by their total,
    so the donor's bytes also stay where their own total falls short and nobody edited them.
    """
    old_n, old_off = was
    for j, (_pos, _nrm, _uv, binding) in enumerate(verts):
        o = j if carry is None else (carry[j] if j < len(carry) else None)
        if o is None or not 0 <= o < old_n:
            continue
        src, at = (old_off + o) * 44, j * 44
        if src + 44 > len(old_vb):
            continue
        donor, ours = _skin_key(old_vb, src), _skin_key(pvb, at)
        # A rigid vertex is `numbones == 0`, which the skinning block draws as bone 0 at
        # full weight, and all 5716 shipped ones name bone 0 with weight bytes (255, 0, 0).
        # Nothing in a Blender scene spells the count-0 form -- `split_mesh` gives a vertex
        # in no group `[(0, 1.0)]` -- so the donor's reading is kept where the two only
        # differ that way. 1453 of 4423 shipped models are rigid.
        if (donor == ours or (not donor and ours == [(0, 255)])
                or [x for x in donor if x[1]] == sorted((b, round(255 * w)) for b, w in binding)):
            pvb[at:at + 12] = old_vb[src:src + 12]
        else:
            pvb[at + 3] = (old_vb[src + 3] - old_vb[src + 3] % 5) + pvb[at + 3] % 5
        if M.is_same_normal(struct.unpack_from("<3f", old_vb, src + 24),
                            struct.unpack_from("<3f", pvb, at + 24)):
            pvb[at + 24:at + 36] = old_vb[src + 24:src + 36]


def _remap_flexes(mesh, carry, new_n):
    """One mesh's flex payloads renumbered onto the written vertices. (dropped, emptied).

    `mstudioflex_t`'s vertanim index is mesh-local and signed, and the reader adds it to
    the mesh's own first vertex with nothing bounding it -- so a record naming a vertex the
    edit deleted has no legal value and is dropped. 0 of the corpus's 3 325 923 records
    names an index outside its mesh, so an untouched re-export drops none and moves no
    flex byte.

    A flex left holding no record is reported: `numverts` 0 is a no-op, the reader looping
    on it, and 0 of 18 060 shipped flexes is 0, so the form is legal and unshipped.
    """
    dropped = emptied = 0
    new_of = {o: j for j, o in enumerate(carry) if o is not None}
    for fx in mesh.kids:
        w = 8 if struct.unpack_from("<i", fx.raw, 0x1c)[0] & 0xFFFF else 20
        pay = fx.extra.get("payload") or b""
        out = bytearray()
        for at in range(0, len(pay) - w + 1, w):
            j = new_of.get(struct.unpack_from("<h", pay, at)[0])
            if j is None or not 0 <= j < new_n:
                dropped += 1
                continue
            rec = bytearray(pay[at:at + w])
            struct.pack_into("<h", rec, 0, j)
            out += rec
        fx.extra["payload"] = bytes(out)
        struct.pack_into("<i", fx.raw, 0x14, len(out) // w)
        if pay and not out:
            emptied += 1
    return dropped, emptied


def flexed_cloth_vertices(d, vtx):
    """[(model name, flexed vertices `vtx` draws in a cloth strip group (0x04), all its flexed
    vertices)] for each model with one. A cloth group's flexes never show: no shipped one is
    flagged for both or draws a flexed vertex."""
    models = [mr for bp in d.bodyparts for mr in bp.kids]
    drawn = {}
    for sg in vtx.groups:
        if (sg.lod == 0 and sg.flags & 0x04 and sg.model < len(models)
                and models[sg.model].extra.get("cloth")):
            ids = vtx.orig_vert_ids(sg)
            drawn.setdefault((sg.model, sg.mesh), set()).update(
                ids[x] for t in vtx.triangles(sg) for x in t)
    out = []
    for gi in sorted({gi for gi, _k in drawn}):
        flexed = [{v for fx in mesh.kids for v in flex_entries(fx)} for mesh in models[gi].kids]
        stuck = sum(len(vs & drawn.get((gi, k), set())) for k, vs in enumerate(flexed))
        if stuck:
            out.append((bytes(models[gi].raw[:128]).split(b"\0")[0].decode("latin1"), stuck,
                        sum(map(len, flexed))))
    return out


def mesh_flexes(mr, ks, place=None):
    """[(vertex offset, copies of the flex records)] of the meshes `ks` of the model `mr`,
    turned by `place` as `replace_model` turns them, for `copy_flexes` after that wrote
    those meshes with no vertex."""
    kept = Rec(mr.raw, None, [
        Rec(mr.kids[k].raw, None, [Rec(fx.raw, None, None, dict(fx.extra))
                                   for fx in mr.kids[k].kids]) for k in sorted(ks)], mr.extra)
    if place is not None:
        turn_flexes(kept, place)
    return [(struct.unpack_from("<i", x.raw, 0x0c)[0], x.kids) for x in kept.kids]


def flex_entries(fx):
    """{mesh-local index: its bytes} of one flex record's payload."""
    w = 8 if struct.unpack_from("<i", fx.raw, 0x1c)[0] & 0xFFFF else 20
    pay = fx.extra.get("payload") or b""
    return {struct.unpack_from("<h", pay, at)[0]: bytes(pay[at:at + w])
            for at in range(0, len(pay) - w + 1, w)}


def extend_flex(d, bi, mi, k, name, records, target, heads):
    """`records`, as `add_flex` takes them, put into mesh `k`'s flex record whose first 20
    bytes are in `heads`, or into a new one where there is none or its form cannot hold one
    of the deltas. A vertex such a record names already gets none."""
    kids = d.bodyparts[bi].kids[mi].kids[k].kids
    has = {j for rec in kids if bytes(rec.raw[:0x14]) in heads for j in flex_entries(rec)}
    records = [x for x in records if x[0] not in has]
    if not records:
        return
    for rec in kids:
        form = struct.unpack_from("<i", rec.raw, 0x1c)[0] & 0xFFFF
        if bytes(rec.raw[:0x14]) in heads and (not form or all(
                sum(c * c for c in delta) ** 0.5 <= MAX_VERTANIM1_DELTA
                for _j, delta, _ndelta in records)):
            rec.extra["payload"] += _flex_records(records, form)
            struct.pack_into("<i", rec.raw, 0x14,
                             len(rec.extra["payload"]) // (8 if form else 20))
            return
    add_flex(d, bi, mi, k, name, records, target)


def copy_flexes(d, bi, mi, origins, carry, copied=None, emptied=(), heads=None, skip=()):
    """Every flex record of an original given to the vertices the edit copied from it, those
    with None in `carry` whose entry in `origins` is the original's, or is a key of `copied`
    naming it. `origins` and `carry` are one list per mesh of the model as written, `carry`
    None for a mesh numbered afresh, whose records are left alone. `emptied` holds (flex
    records, {the mesh-local index they name: the `origins` entry}) for each mesh written
    with no vertex, whose vertices other meshes can draw. `heads`, where given, holds the
    first 20 bytes of the records to copy, and an `origins` entry in `skip` gets none. Nor
    does a vertex that a record with the same first 20 bytes named before, in either form: the
    engine adds up every record, and a second one would move it twice as far.

    Returns how many vertices got one, and the `origins` entries of those with no original in
    the file, empty for a model with no flex record."""
    meshes, copied = d.bodyparts[bi].kids[mi].kids, copied or {}
    copies, got, new = {}, set(), []
    for k, run in enumerate(origins):
        for j, vi in enumerate(run if carry[k] is not None else ()):
            if carry[k][j] is None and vi not in skip:
                copies.setdefault(copied.get(vi, vi), []).append((k, j))
    if not any(mesh.kids for mesh in meshes) and not any(kids for kids, _at in emptied):
        return 0, []
    originals = {vi for run, was in zip(origins, carry) if was is not None
                 for vi, j in zip(run, was) if j is not None}
    originals.update(vi for _kids, at in emptied for vi in at.values())
    unmatched = [vi for vi, at in copies.items() if vi not in originals for _at in at]

    def entries(fx):
        return flex_entries(fx) if heads is None or bytes(fx.raw[:0x14]) in heads else {}

    # Read whole first: a copy's own record would otherwise be copied again.
    for k, mesh in enumerate(meshes):
        for fx in mesh.kids if carry[k] is not None else ():
            for j, rec in entries(fx).items():
                new += [(at, fx, rec) for at in copies.get(origins[k][j], ()) if at != (k, j)]
    for kids, vertex in emptied:
        for fx in kids:
            for j, rec in entries(fx).items():
                new += [(at, fx, rec) for at in copies.get(vertex.get(j), ())]
    added, named = {}, {}
    for (k, j), fx, rec in new:
        head = bytes(fx.raw[:0x14])
        if (k, head) not in named:
            named[k, head] = {v for x in meshes[k].kids if bytes(x.raw[:0x14]) == head
                              for v in flex_entries(x)}
        if j in named[k, head]:
            continue
        key = (k, head, bytes(fx.raw[0x1c:0x20]))
        if key not in added:
            to = next((x for x in meshes[k].kids if (bytes(x.raw[:0x14]), bytes(
                x.raw[0x1c:0x20])) == key[1:]), None)
            if to is None:
                to = Rec(bytearray(fx.raw), None, None, {"payload": b""})
                meshes[k].kids.append(to)
            added[key] = (to, set(flex_entries(to)))
        to, has = added[key]
        if j not in has:
            to.extra["payload"] += struct.pack("<h", j) + rec[2:]
            struct.pack_into("<i", to.raw, 0x14, len(to.extra["payload"]) // len(rec))
            has.add(j)
            got.add((k, j))
    return len(got), unmatched


def set_model_name(d, bi, mi, name):
    """`mstudiomodel_t.name`, `char name[128]` inline at +0x00 of the 224-byte record.

    Inline and not a string-table offset, so this moves nothing: the same class of edit as
    `studiohdr_t.name`. 128 bytes is not a limit in practice -- the longest of the corpus's
    4567 model names is 69.
    """
    r = d.bodyparts[bi].kids[mi]
    b = file_text(name, "model")
    if len(b) > 127:
        raise Refused("model name %r is %d bytes, and the field holds 127 plus a "
                      "terminator" % (name, len(b)))
    r.raw[0:128] = b + b"\x00" * (128 - len(b))


def cloth_rebuild_stop(d, bi, mi, meshes, carry=None, flips=None, sources=None,
                       cloth_tris=None, rigid_sources=()):
    """(site, text) for what stops `replace_model`'s cloth rebuild with these arguments, or
    None. The rebuild runs on a copy of the binding, so a caller can keep the file's mesh."""
    mr = d.bodyparts[bi].kids[mi]
    cl = mr.extra.get("cloth")
    if not cl:
        return None
    if len(meshes) != len(mr.kids):
        return None
    probe = Rec(b"", extra={"cloth": dict(cl, meshes=dict(cl["meshes"]),
                                          slots=list(cl["slots"]))})
    was = [struct.unpack_from("<2i", x.raw, 0x08) for x in mr.kids]
    try:
        _rebuild_cloth(probe, was, carry, meshes, flips, sources, cloth_tris,
                       rigid_sources=rigid_sources)
    except _ClothStop as e:
        return e.site, str(e)
    return None


def replace_model(d, bi, mi, meshes, keep_center=True, donor_tris=None,
                  carry=None, flips=None, place=None, sources=None, cloth_tris=None,
                  rigid_sources=()):
    """Rewrite one existing model's geometry, keeping everything else its records carry.

    `meshes` is `add_model`'s -- [(material, verts, faces), ...] -- one entry per mesh the
    model already holds, in that order. The partition is what `mstudiomesh_t.vertexoffset`
    addresses and what the .vtx indexes, so a caller that cannot preserve it has renumbered
    every vertex and must say so rather than call this.

    Eyeballs, materialtype, meshid and the mesh centre stay with the record they were read
    from. `mstudiomesh_t.center` is not the centroid over the corpus, and `boundingradius`
    is 0.0 on every shipped record, so neither is refitted.

    `carry` is one list per mesh naming the donor vertex each written one came from, None
    for one the edit added, and None altogether for the positional contract -- written
    local index j is donor local index j, which an append satisfies and a delete does not.
    With it the donor's per-vertex fields, its tangents and its flex payloads all resolve
    through the map, so a delete keeps the file's own numbering for every survivor.

    `flips` is the scene's cloth normal flip per written model-local vertex, passed through
    to the cloth rebuild, as `sources`, `cloth_tris` and `rigid_sources` are; None keeps the bit
    the file carries.

    `place` is the 4x4 `placed` baked into the object, which turns the donor's tangents
    under the ones the edit did not reach -- see `retangent_block` -- and its flex records.

    Returns the per-mesh face lists, how many tangents were rewritten,
    (flex records dropped, flexes left holding none), and the cloth outcome: what a
    regeneration dropped where the edit deleted a vertex, {"renumbered": n} where it
    only added and n `vertindex` entries moved, None where nothing moved.
    """
    mr = d.bodyparts[bi].kids[mi]
    if len(meshes) != len(mr.kids):
        raise Refused("%d meshes in the scene against %d in bodypart %d model %d; the "
                      "file's mesh partition is what the .vtx indexes"
                      % (len(meshes), len(mr.kids), bi, mi))
    # Read before the loop overwrites them: under the preserved-numbering contract new
    # local index j < the mesh's old count is old index j, which is what lets the two
    # fields below come back rather than be re-derived.
    was = [struct.unpack_from("<2i", x.raw, 0x08) for x in mr.kids]
    old_ft = struct.unpack_from("<i", mr.raw, 0x9c)[0]
    old_vb = mr.extra.get("verts") or b""
    old_tb = mr.extra.get("tangents") or b""
    if place is not None:
        turn_flexes(mr, place)
    if place is not None and old_ft == 0:
        old_tb = turn_tangents(old_tb, place)
        if donor_tris is not None and _det(place) < 0.0:
            # The scene's faces come wound the other way, which edits none of them.
            donor_tris = [tuple(reversed(t)) for t in donor_tris]
    vb, tb, offset, faces, retang = bytearray(), bytearray(), 0, [], 0
    flexdrop = flexempty = 0
    for k, (material, verts, tris) in enumerate(meshes):
        cmap = None if carry is None else carry[k]
        pvb, ptb = _pack_verts(verts, tris)
        if old_ft == 0:
            _carry_vertex_fields(pvb, old_vb, was[k], verts, cmap)
            retang += _retangent_run(ptb, pvb, old_vb, old_tb, was[k], len(verts),
                                     tris, donor_tris, cmap, place)
        vb += pvb
        tb += ptb
        raw = mr.kids[k].raw
        # None keeps the donor's: the material a mesh draws with is the file's own index
        # into mstudiotexture_t[], and a Blender material slot number is not that.
        if material is not None:
            struct.pack_into("<i", raw, 0x00, material)
        struct.pack_into("<i", raw, 0x08, len(verts))
        struct.pack_into("<i", raw, 0x0c, offset)
        if not keep_center:
            struct.pack_into("<3f", raw, 0x24,
                             *[sum(v[0][c] for v in verts) / max(1, len(verts))
                               for c in range(3)])
        if cmap is not None:
            a, b = _remap_flexes(mr.kids[k], cmap, len(verts))
            flexdrop += a
            flexempty += b
        offset += len(verts)
        faces.append(list(tris))
    cloth = _rebuild_cloth(mr, was, carry, meshes, flips, sources, cloth_tris,
                           old_vb if old_ft == 0 else None, rigid_sources)
    mr.extra["verts"] = bytes(vb)
    mr.extra["tangents"] = bytes(tb)
    # 44-byte records are filetype 0 whatever the donor was: 1 and 2 carry no weight or
    # bone field at all, so a quantised donor gains skinning here rather than losing it.
    struct.pack_into("<i", mr.raw, 0x9c, 0)
    return faces, retang, (flexdrop, flexempty), cloth


def drop_meshes(d, bi, mi, ks):
    """Take file meshes `ks` out of one model, with their vertices and flex records.

    A mesh after a dropped one moves down by the vertices dropped ahead of it. A cloth
    binding names model vertices, so dropping vertices under one is refused unless the
    whole model goes, which takes the binding with it; `replace_model` with an empty run
    is how a caller drops a mesh's vertices under cloth first. Every model of no vertex
    in the corpus, 97 of them, also has no mesh, so a model left with none is that form.
    """
    mr = d.bodyparts[bi].kids[mi]
    ks = set(ks)
    whole = ks >= set(range(len(mr.kids)))
    verts, tang = mr.extra.get("verts") or b"", mr.extra.get("tangents") or b""
    nv = len(tang) // 16
    vs = len(verts) // nv if nv else 0
    gone = sum(struct.unpack_from("<i", mr.kids[k].raw, 0x08)[0] for k in ks
               if k < len(mr.kids))
    if gone and mr.extra.get("cloth") and not whole:
        raise Refused("bodypart %d model %d: dropping %d vertices of meshes %s would "
                      "renumber its cloth binding" % (bi, mi, gone, sorted(ks)))
    vb, tb, kids, at = bytearray(), bytearray(), [], 0
    for k, x in enumerate(mr.kids):
        if k in ks:
            continue
        n, off = struct.unpack_from("<2i", x.raw, 0x08)
        vb += verts[off * vs:(off + n) * vs]
        tb += tang[off * 16:(off + n) * 16]
        struct.pack_into("<i", x.raw, 0x0c, at)
        at += n
        kids.append(x)
    cl = mr.extra.get("cloth")
    if cl:
        cl["meshes"] = {k - sum(j < k for j in ks): x for k, x in cl["meshes"].items()
                        if k not in ks}
    mr.kids[:] = kids
    mr.extra["verts"], mr.extra["tangents"] = bytes(vb), bytes(tb)
    if whole:
        mr.extra.pop("cloth", None)
        struct.pack_into("<i", mr.raw, 0x9c, 0)


def _unit(v):
    L = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5
    return (v[0] / L, v[1] / L, v[2] / L) if L > 1e-12 else None


def _perp(n):
    a = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
    t = (n[1] * a[2] - n[2] * a[1], n[2] * a[0] - n[0] * a[2], n[0] * a[1] - n[1] * a[0])
    L = sum(x * x for x in t) ** 0.5 or 1.0
    return (t[0] / L, t[1] / L, t[2] / L)


class _Bones(object):
    """What `mdl_write` reads of a model: the bone list and nothing else."""

    def __init__(self, bones):
        self.bones = bones


class _Block(object):
    """A carried animation block addressed on its own, so `read_tracks` can decode one
    without the file it came out of.  `base` is 0 because the block starts at byte 0, which
    is also why the borrowed decode cache is good for one block only: reuse a `_Block` and
    every block after the first would read the first one's channels."""

    extract = M.Mdl.extract
    channel = M.Mdl.channel
    anim_channels = M.Mdl.anim_channels
    local_pose = M.Mdl.local_pose
    path = "<animation block>"

    def __init__(self, data, bones):
        self.d = data
        self.bones = bones
        self._chan, self._chan_base, self._chan_table = {}, None, []


class _AnimHdr(object):
    """The `mstudioanimdesc_t` fields `read_tracks` reads, off a Rec's scalar bytes."""

    def __init__(self, r):
        self.base = 0
        self.name = r.name
        self.fps, self.flags, self.numframes = struct.unpack_from("<fii", r.raw, 0x04)
        self.movements = []


def add_animation(d, name, poses, fps=30.0, flags=0, movements=()):
    """`poses[frame][bone]` is (pos, quat) in parent-local space, or None to hold the bind
    pose.  The poses are kept, not encoded: `mstudiobone_t`'s scales are file-wide, so the
    channel a value needs cannot be chosen until every animation in the file is known.

    `movements` is `mstudiomovement_t` records, which the engine applies to the entity
    rather than to the skeleton.  Empty means the animation plays where it stands: leave
    the motion in the poses instead and the skeleton itself walks away from the origin, and
    snaps back when the sequence loops.
    """
    nb = len(d.bones)
    for f, frame in enumerate(poses):
        if len(frame) != nb:
            raise Refused("animation %r frame %d carries %d pose%s against the file's %d "
                          "bone%s; `quantise` indexes it per bone, so a short frame raises "
                          "an IndexError naming nothing and a long one is dropped without "
                          "a word"
                          % (name, f, len(frame), "" if len(frame) == 1 else "s",
                             nb, "" if nb == 1 else "s"))
    raw = bytearray(72)
    struct.pack_into("<f", raw, 0x04, fps)
    struct.pack_into("<i", raw, 0x08, flags)
    struct.pack_into("<i", raw, 0x0c, len(poses))
    d.anims.append(Rec(raw, name, None,
                       {"movements": [W.movement_bytes(x) for x in movements],
                        "block": b"", "poses": [list(f) for f in poses]}))
    return len(d.anims) - 1


def _skeleton(d):
    """The bone list `mdl_write` reads: index, bind pose and the two scales.

    Translation decodes additively over `pos` and rotation as a bare product, so the two
    conventions differ and `mdl_write.quantise` is the one place that knows it.
    """
    bones = []
    for k, r in enumerate(d.bones):
        b = M.Bone()
        b.index, b.name = k, r.name
        b.parent = struct.unpack_from("<i", r.raw, 0x04)[0]
        b.pos = list(struct.unpack_from("<3f", r.raw, 0x20))
        b.quat = list(struct.unpack_from("<4f", r.raw, 0x2c))
        b.posscale = list(struct.unpack_from("<3f", r.raw, 0x3c))
        b.rotscale = list(struct.unpack_from("<4f", r.raw, 0x48))
        b.posetobone = None
        b.flags = struct.unpack_from("<i", r.raw, 0x88)[0]
        bones.append(b)
    return _Bones(bones)


def quantise(d):
    """Fit every bone's scales to the widest authored pose, then encode.

    One scale per bone serves every animation in the file, so a per-animation fit would
    silently requantise the others -- which is why the poses are held until here.
    """
    d.requant_bones, d.requant_carried = [], 0
    pending = [r for r in d.anims if r.extra.get("poses")]
    if not pending:
        return 0
    m = _skeleton(d)
    old = W.file_scales(m)
    filled, keep = [], []
    for r in pending:
        out = []
        for f in r.extra["poses"]:
            out.append([f[b.index] if f[b.index] is not None else (b.pos, b.quat)
                        for b in m.bones])
        donor, kept = r.extra.pop("donor", None), ()
        if donor:
            block, hdr, bones = donor
            # A donor channel under half a step off the bind would be dropped, so a second
            # export of the same scene would not write the first one's bytes.
            kept = W.keep_donor_values(out, W.read_tracks(_Block(block, bones), hdr), bones,
                                       m.bones) or ()
        filled.append(out)
        keep.append(kept)
    scales = W.fit_scales(m, filled)
    for k, br in enumerate(d.bones):
        struct.pack_into("<3f", br.raw, 0x3c, *scales[k][:3])
        struct.pack_into("<4f", br.raw, 0x48, *scales[k][3:])
        m.bones[k].posscale = scales[k][:3]
        m.bones[k].rotscale = scales[k][3:]
    for r, poses, kept in zip(pending, filled, keep):
        t = W.Tracks()
        t.name, t.numframes = r.name, len(poses)
        t.fps = struct.unpack_from("<f", r.raw, 0x04)[0]
        t.flags = struct.unpack_from("<i", r.raw, 0x08)[0]
        t.weights = dict((b.index, 1.0) for b in m.bones)
        t.chan = W.quantise(m, poses, scales, keep=kept)
        r.extra["block"] = W._anim_block(m, t)
        r.extra["block_bones"] = len(d.bones)
        r.extra["poses"] = None
    # One scale set serves the whole file, so widening it for a new pose leaves every
    # animation already in it decoding against scales it was not encoded for.
    if old != scales:
        d.requant_bones = [b.name for k, b in enumerate(m.bones) if old[k] != scales[k]]
        fresh = set(id(r) for r in pending)
        for r in d.anims:
            if id(r) in fresh or not r.extra.get("block"):
                continue
            t = W.read_tracks(_Block(r.extra["block"], m.bones), _AnimHdr(r))
            W.rescale(t, old, scales)
            r.extra["block"] = W._anim_block(m, t)
            r.extra["block_bones"] = len(d.bones)
            d.requant_carried += 1
    return len(pending)


def _bone_vertex_boxes(d):
    """Per bone, the box of the vertices it carries, in that bone's own space.

    `posetobone` puts a bind-pose vertex where its bone can carry it, so the box is rigid:
    a frame moves it without changing its extents, and the sweep costs one 3x4 per bone per
    frame instead of one per vertex. It contains the skinned point set rather than equalling
    it -- a blended vertex is a convex combination of its bones' placements, so it stays
    inside their union. Measured against the per-vertex sweep on 108 frames of the andrei
    scratch model: conservative on every axis, widest by 3.15 units.
    """
    lo, hi = {}, {}
    stride = M.VERTEX_STRIDE[0]
    p2b = [struct.unpack_from("<12f", r.raw, 0x58) for r in d.bones]
    for bp in d.bodyparts:
        for mo in bp.kids:
            if struct.unpack_from("<i", mo.raw, 156)[0] != 0:
                continue
            vb = mo.extra.get("verts") or b""
            for o in range(0, len(vb) - stride + 1, stride):
                w = vb[o:o + 3]
                weights = (w[0], w[1], w[2], 255 - w[0] - w[1] - w[2])
                bones = struct.unpack_from("<4h", vb, o + 4)
                x, y, z = struct.unpack_from("<3f", vb, o + 12)
                # An unskinned vertex writes numbones 0 and rides bone 0 at full weight.
                for k in range(vb[o + 3] % 5 or 1):
                    if weights[k] <= 0 or not 0 <= bones[k] < len(p2b):
                        continue
                    t = p2b[bones[k]]
                    q = (t[0] * x + t[1] * y + t[2] * z + t[3],
                         t[4] * x + t[5] * y + t[6] * z + t[7],
                         t[8] * x + t[9] * y + t[10] * z + t[11])
                    b = bones[k]
                    if b not in lo:
                        lo[b], hi[b] = list(q), list(q)
                        continue
                    for c in range(3):
                        if q[c] < lo[b][c]:
                            lo[b][c] = q[c]
                        if q[c] > hi[b][c]:
                            hi[b][c] = q[c]
    return [(b, [(lo[b][c] + hi[b][c]) * 0.5 for c in range(3)],
             [(hi[b][c] - lo[b][c]) * 0.5 for c in range(3)]) for b in sorted(lo)]


def _vertices_by_bone(d):
    """{bone: [[(bone, weight, position in its space), ...] of each vertex it carries]}."""
    out = {}
    p2b = [struct.unpack_from("<12f", r.raw, 0x58) for r in d.bones]
    for mo in (mo for bp in d.bodyparts for mo in bp.kids):
        vb = mo.extra.get("verts") or b""
        if struct.unpack_from("<i", mo.raw, 156)[0] != 0:
            continue
        for o in range(0, len(vb) - 43, 44):
            weights = (*vb[o:o + 3], 255 - sum(vb[o:o + 3]))
            v = (*struct.unpack_from("<3f", vb, o + 12), 1.0)
            vertex = [(b, w / 255, [sum(map(operator.mul, p2b[b][c:c + 4], v)) for c in (0, 4, 8)])
                      for b, w in zip(struct.unpack_from("<4h", vb, o + 4),
                                      weights[:vb[o + 3] % 5 or 1]) if w > 0 and 0 <= b < len(p2b)]
            for b, _w, _q in vertex:
                out.setdefault(b, []).append(vertex)
    return out


def _pose_frames(r, m):
    """Parent-local poses per frame: the ones this pass authored, else the donor's own
    block decoded back.  It decodes through a `_Block` and not through the `Mdl` the export
    opened, because that one is wrapped by `_EditedBones` and would hand back the file's
    original bone list.  One `_Block` per animation -- the cache keys on `base`, 0 for every
    block."""
    poses = r.extra.get("poses")
    if poses:
        for f in poses:
            yield [f[b.index] if f[b.index] is not None else (b.pos, b.quat)
                   for b in m.bones]
        return
    blk = r.extra.get("block") or b""
    if not blk:
        return
    hdr = _AnimHdr(r)
    sh = _Block(blk, m.bones)
    for k in range(max(1, hdr.numframes)):
        yield sh.local_pose(hdr, k)


def _has_new_poses(r):
    """Whether an export gave the animation other poses than the file's, as an edited rest does
    too. Where the bone list changed, `is_edited` of `apply_anims` says it."""
    if r.extra.get("is_rebased"):
        return True
    poses, donor = r.extra.get("poses"), r.extra.get("donor")
    if not poses or not donor:
        return bool(poses and r.extra.get("is_edited"))
    block, hdr, bones = donor
    if len(poses) != max(1, hdr.numframes):
        return True
    was = _Block(block, bones)
    for k, f in enumerate(poses):
        for new, (pos, quat) in zip(f, was.local_pose(hdr, k)):
            if new is None:
                continue
            sign = -1.0 if sum(map(operator.mul, new[1], quat)) < 0.0 else 1.0
            if (max(abs(a - b) for a, b in zip(new[0], pos)) > 1e-3
                    or max(abs(a - sign * b) for a, b in zip(new[1], quat)) > 1e-3):
                return True
    return False


# A pose that went through Blender puts an unedited vertex up to 0.005 units past its box.
BOX_ROUNDING = 0.01


def _anim_boxes(d, carried, want=None, within=None):
    """{animation index: (min, max)} over every frame of every animation, authored this
    pass or decoded out of the donor.  `want` limits it to the animations some sequence is
    about to be stamped from, so an export with nothing to stamp decodes nothing.

    Root motion is not applied: `movements` carries the model away from the origin and the
    engine offsets the whole entity, so a sequence box that already included that offset
    would be counted twice.  `_AnimHdr` carries no movements, so a decoded animation gets
    that for free.  studiomdl does the same -- `extractLinearMotion` runs long before the
    sweep at `utils/studiomdl/simplify.cpp:5278`.

    `within` is {animation index: (min, max)}, a box that grows only by the vertices past it:
    one of `carried` reaches past them where its bone is turned."""
    m = _skeleton(d)
    out, vertices = {}, None
    for i, r in enumerate(d.anims):
        if want is not None and i not in want:
            continue
        lo, hi = [float("inf")] * 3, [float("-inf")] * 3
        if i in (within or ()):
            lo, hi = map(list, within[i])
            vertices = vertices or _vertices_by_bone(d)
        for local in _pose_frames(r, m):
            world = M.Mdl.world_matrices(m, local)
            for b, ctr, half in carried:
                t = world[b]
                points = ()
                for c in range(3):
                    row = t[c]
                    mid = (row[0] * ctr[0] + row[1] * ctr[1] + row[2] * ctr[2] + row[3])
                    ext = (abs(row[0]) * half[0] + abs(row[1]) * half[1]
                           + abs(row[2]) * half[2])
                    if i in (within or ()) and (mid - ext < lo[c] or mid + ext > hi[c]):
                        points = points or [
                            [sum(w * (sum(map(operator.mul, world[k][a], q)) + world[k][a][3])
                                 for k, w, q in v) for a in range(3)] for v in vertices[b]]
                        lo[c] = min(lo[c], min(p[c] for p in points))
                        hi[c] = max(hi[c], max(p[c] for p in points))
                        continue
                    if mid - ext < lo[c]:
                        lo[c] = mid - ext
                    if mid + ext > hi[c]:
                        hi[c] = mid + ext
        if lo[0] <= hi[0]:
            out[i] = (lo, hi)
    return out


def _seq_anims(raw):
    """The blend table: `groupsize[0]*groupsize[1]` animation indices from +0x38, rows of
    0x20 bytes. A sequence built here is 1x1, a donor's can be a blend grid."""
    gx, gy = struct.unpack_from("<2i", raw, 0x23c)
    return [struct.unpack_from("<h", raw, 0x38 + x * 0x20 + y * 2)[0]
            for x in range(max(1, gx)) for y in range(max(1, gy))]


def stamp_sequence_boxes(d, force=False, are_imported=False):
    """`mstudioseqdesc_t.bbmin`/`bbmax` @+0x1c/+0x28 -- the volume the engine widens the
    model's own bounds with, which `GetRenderBounds` returns on its own, and which an
    entity's collision radius is taken off, so zero there costs the radius and leaves the
    model drawn only while its origin is on screen. The union over the sequence's blend
    animations of the skinned vertex sweep over every frame
    (`utils/studiomdl/simplify.cpp:5276` and `:5349`).

    A zero or inverted box is replaced by the sweep.  `force` takes the valid ones too, for
    a donor whose geometry moved, but there it UNIONS rather than replaces: a shipped box
    is not reproducible from a shipped file -- `simplify.cpp:5314` sweeps source meshes
    with uncompressed poses, and only compiled LOD meshes and RLE blocks ship -- so it runs
    tens of units wide of this sweep, and replacing one would shrink the render bounds and
    the collision radius against geometry nothing here can see.  A zero box is replaced and
    not unioned, since unioning with an empty box at the origin would reach back to it.

    With `are_imported`, a valid box is widened to the vertices past it, and an unedited
    model keeps its own.

    A sequence that got an animation it didn't blend has `has_old_cell` in its `extra`. Its box
    is widened the same way where a cell still plays an animation of before, and measured
    where none does. One that plays an animation with new poses is widened too.

    Returns how many sequences the bytes actually moved for.
    """
    if not d.seqs:
        return 0
    # Decided first, so an export with nothing to stamp pays for no sweep at all.
    pending, keeps_center = {}, False
    new_poses = (() if force or are_imported
                 else {i for i, r in enumerate(d.anims) if _has_new_poses(r)})
    for k, r in enumerate(d.seqs):
        box = struct.unpack_from("<6f", r.raw, 0x1c)
        valid = any(box) and all(box[c] <= box[c + 3] for c in range(3))
        has_old_cell = r.extra.get("has_old_cell")
        if valid and has_old_cell is None and any(i in new_poses for i in _seq_anims(r.raw)):
            has_old_cell = True
        if valid and not force and not are_imported and has_old_cell is None:
            continue
        pending[k] = valid and has_old_cell is not False
        if k == 0:
            keeps_center = valid and has_old_cell is not None and not force
    if not pending:
        return 0
    want = set()
    for k in pending:
        want.update(_seq_anims(d.seqs[k].raw))
    within = {}
    if not force:
        for k, valid in pending.items():
            box = struct.unpack_from("<6f", d.seqs[k].raw, 0x1c)
            for i in _seq_anims(d.seqs[k].raw) if valid else ():
                was = within.get(i, (box[:3], box[3:]))
                within[i] = (tuple(map(max, was[0], box)), tuple(map(min, was[1], box[3:])))
    carried = _bone_vertex_boxes(d)
    boxes = _anim_boxes(d, carried, want, within)
    # A sequence with no box yet can play an animation of one that has.
    shared = {i for k, valid in pending.items() if not valid
              for i in _seq_anims(d.seqs[k].raw) if i in within}
    unboxed = {**boxes, **_anim_boxes(d, carried, shared)}
    if not boxes:
        return 0
    n, first = 0, False
    for k, valid in sorted(pending.items()):
        r = d.seqs[k]
        want = _seq_anims(r.raw)
        cited = [(boxes if valid else unboxed)[i] for i in want if i in boxes]
        if len(cited) != len(want):
            continue
        lo = [min(b[0][c] for b in cited) for c in range(3)]
        hi = [max(b[1][c] for b in cited) for c in range(3)]
        if valid:
            was = struct.unpack_from("<6f", r.raw, 0x1c)
            lo = [a if a < b - BOX_ROUNDING else b for a, b in zip(lo, was)]
            hi = [a if a > b + BOX_ROUNDING else b for a, b in zip(hi, was[3:])]
        # bbmax at +0x28 follows bbmin, so the pair is one compare -- on the bytes, which
        # keeps a difference below float32 out of the count.
        new = struct.pack("<6f", *(lo + hi))
        if new == bytes(r.raw[0x1c:0x34]):
            continue
        r.raw[0x1c:0x34] = new
        n += 1
        first = first or k == 0
    # A cell edit leaves the center that the file has.
    if first and not keeps_center:
        # studiomdl's default when the .qc has no $illumposition: the centre of sequence 0's
        # box, "Only use the 0th sequence; that should be the idle sequence"
        # (simplify.cpp:5379). It is the centre of hull_min/hull_max on 3845 of 4423 shipped
        # models only because the hull defaults to that same box.
        lo = struct.unpack_from("<3f", d.seqs[0].raw, 0x1c)
        hi = struct.unpack_from("<3f", d.seqs[0].raw, 0x28)
        struct.pack_into("<3f", d.hdr, 168, *[(a + b) * 0.5 for a, b in zip(lo, hi)])
    return n


# What 13594 of the 14012 shipped sequences hold.
FADEOUTTIME = (0.2, 0.2, 0.2)


def add_sequence(d, label, anim, activity=None, flags=0):
    raw = bytearray(764)
    struct.pack_into("<i", raw, 0x008, int(flags))
    struct.pack_into("<i", raw, 0x00c, -1)
    struct.pack_into("<i", raw, 0x010, 1)
    struct.pack_into("<i", raw, 0x034, 1)
    struct.pack_into("<h", raw, 0x038, anim)
    struct.pack_into("<2i", raw, 0x23c, 1, 1)
    struct.pack_into("<2i", raw, 0x244, -1, -1)
    struct.pack_into("<3f", raw, 0x264, *FADEOUTTIME)
    struct.pack_into("<i", raw, 0x2b8, -1)
    struct.pack_into("<f", raw, 0x2cc, FLT_MIN)
    struct.pack_into("<f", raw, 0x2d0, FLT_MAX)
    struct.pack_into("<3i", raw, 0x2d4, -1, -1, -1)
    struct.pack_into("<i", raw, 0x2e0, -1)
    struct.pack_into("<3f", raw, 0x2f0, 0.0, 1.0, 1.0)
    d.seqs.append(Rec(raw, label, None,
                      {"activity": activity, "events": [], "autolayers": [],
                       "knockbacks": [], "dodge": None, "block": None,
                       "seq2e8": None, "seq2ec": None}))
    return len(d.seqs) - 1


# The 16 activity-name pointers of an mstudioknockback_t, the only struct-relative words in
# it -- the ones `from_bytes` zeroes.
_KNOCKBACK_NAMES = tuple(0x78 + t * 4 for t in range(16))


def knockback_record(raw):
    """The record of a knockback off the hex text of its 188 bytes, with no activity named."""
    return Rec(_z(bytes.fromhex(str(raw)), *_KNOCKBACK_NAMES), None, None,
               {"names": [None] * 16})


def add_poseparam(d, name, flags, start, end, loop):
    """One `mstudioposeparamdesc_t`, the 20 bytes `from_bytes` reads: name@0, flags@4,
    start, end and loop@8. Returns its index, which is what a sequence's paramindex names."""
    d.poseparams.append(Rec(struct.pack("<2i3f", 0, int(flags), float(start), float(end),
                                        float(loop)), name))
    return len(d.poseparams) - 1


def encode_params(params, names, where=""):
    """[{name, start, end}] x2 -> (paramindex, paramstart, paramend) for one seqdesc.

    -1 is what 13724 of the 14012 shipped sequences carry at paramindex and the only
    value Studio_LocalPoseParameter short-circuits on, so an axis naming nothing gets
    it. A name the file does not carry is refused rather than written as -1: that
    function compares no index against numposeparameters in any of the three modules
    that carry it, so a wrong index reads past the array -- and 0 of 14012 shipped
    sequences name a pose parameter their model does not have.

    The array itself is carried, through the rebuild or by `add_poseparam` off what an
    import stamped, and is not authored from a scene: what reads `move_yaw` and `hit_yaw`
    at runtime is not located, so an invented name would drive nothing.
    """
    idx, start, end = [-1, -1], [0.0, 0.0], [0.0, 0.0]
    for k, p in enumerate(list(params or ())[:2]):
        name = str(p.get("name") or "")
        if not name:
            continue
        if name not in names:
            raise Refused("%spose parameter %r on axis %d is not one the file carries -- "
                          "it has %s"
                          % (where, name, k, listed(n for n in names if n) or "none"))
        idx[k] = names.index(name)
        start[k] = float(p.get("start") or 0.0)
        end[k] = float(p.get("end") or 0.0)
    return idx, start, end


def encode_events(events, where=""):
    """[{cycle, event, type, options}] -> the 76-byte mstudioevent_t records.

    Re-encoding the whole record is byte-safe and measured, not assumed: the four fields
    cover all 76 bytes, and of the 1872 event records in the 4445-model corpus 0 carry a
    byte after options' terminating NUL and 0 fill all 64 without one, so the zero
    padding reproduces every shipped record.

    Options past 63 bytes is refused rather than trimmed. The field has to hold a NUL for
    the engine to stop reading -- CBaseAnimating::HandleAnimEvent takes ids 2070 and 2071
    through LookupPhysicsChain and the rest through atoi -- and a silent trim is the kind
    of narrowing roadmap 4c rates worse than a refusal.
    """
    out = []
    for e in events or []:
        opt = file_text(str(e.get("options") or ""),
                        "%sevent %d's options" % (where, int(e.get("event") or 0)))
        if len(opt) > M.EVENT_OPTIONS_LEN - 1:
            raise Refused("%sevent %d options is %d bytes and the field holds %d plus a "
                          "terminator" % (where, int(e.get("event") or 0), len(opt),
                                          M.EVENT_OPTIONS_LEN - 1))
        out.append(struct.pack("<fii", float(e.get("cycle") or 0.0),
                               int(e.get("event") or 0), int(e.get("type") or 0))
                   + opt.ljust(M.EVENT_OPTIONS_LEN, bytes([0])))
    return out


def animation_removal_stop(d, i):
    """The text naming the first sequence that blends animation `i` beside others, which
    `remove_animation(d, i)` cannot leave with a hole, or None."""
    for r in d.seqs:
        cites = _seq_anims(r.raw)
        others = sorted(set(cites) - {i})
        if i in cites and others:
            return ("sequence %r blends animation %r with %d other%s, so removing it would "
                    "leave a hole in the blend grid"
                    % (r.name, d.anims[i].name, len(others), "" if len(others) == 1 else "s"))
    return None


def remove_animation(d, i):
    """Drop animation `i` and every sequence left with nothing to play.

    A sequence's blend grid is the only thing in the file that names an animation, so a
    delete costs that table and whatever the sequences it empties are themselves named by:
    autolayers are sequence indices and renumber behind them. A grid citing the dropped
    animation *beside* others is refused -- one corner of a blend needs a replacement this
    cannot invent -- and so is the last animation of a sequence group the file still has to
    have. Every count is a `len()` at emit, so nothing else moves.

    Returns (removed sequence indices, remaining animation count).
    """
    if not 0 <= i < len(d.anims):
        raise Refused("no animation %d to remove: the file has %d" % (i, len(d.anims)))
    stop = animation_removal_stop(d, i)
    if stop is not None:
        raise Refused(stop)
    doomed = [k for k, r in enumerate(d.seqs) if i in _seq_anims(r.raw)]
    gone = set(doomed)

    for k in reversed(doomed):
        del d.seqs[k]
    for r in d.seqs:
        gx, gy = struct.unpack_from("<2i", r.raw, 0x23c)
        for x in range(max(1, gx)):
            for y in range(max(1, gy)):
                at = 0x38 + x * 0x20 + y * 2
                a = struct.unpack_from("<h", r.raw, at)[0]
                if a > i:
                    struct.pack_into("<h", r.raw, at, a - 1)
        al = r.extra.get("autolayers") or []
        if al:
            r.extra["autolayers"] = [x - sum(1 for g in gone if g < x)
                                     for x in al if x not in gone]
    del d.anims[i]
    return doomed, len(d.anims)


def rename_animation(d, i, name):
    """Give animation `i` a new label, and answer what it was called.

    `mstudioanimdesc_t.sznameindex` is a struct-relative string offset, so the length is
    free and `emit` rebuilds the table.  Nothing in the game reads the field: `animmap`
    reaches animdesc +0x04, +0x08, +0x0c, +0x10, +0x14 and +0x30 across engine, client and
    vampire and nothing else, and StudioRender carries no animdesc at all.  So the name is
    for hlmv, for this addon's round trip, and for a blend grid, which is the only table in
    the file that names an animation -- and it names it by index, so a rename costs nothing
    there either.

    A name another animation already carries is refused.  The file would still be legal --
    3 of the 4445 shipped models ship one, 9 surplus records between them -- but every
    route back into a scene resolves an animation by name, and Blender deduplicates an
    action name, so authoring a second `walk` produces a scene that cannot say which record
    it means.
    """
    if not 0 <= i < len(d.anims):
        raise Refused("no animation %d to rename: the file has %d" % (i, len(d.anims)))
    name = str(name)
    if not name:
        raise Refused("animation %d cannot be renamed to the empty string: 0 of the 14315 "
                      "shipped animations carry one" % i)
    for k, r in enumerate(d.anims):
        if k != i and r.name == name:
            raise Refused("animation %d is already called %r, and a scene cannot name two"
                          % (k, name))
    was, d.anims[i].name = d.anims[i].name, name
    return was


def remove_sequence(d, i):
    """Drop sequence `i`, and answer what the file lost with it.

    Autolayers are sequence INDICES in the record -- `+0x294` the count, `+0x298` the array
    -- so every surviving list renumbers behind the hole and a list naming the dropped
    sequence loses that entry: there is no replacement to invent and the engine walks
    `numautolayers` unconditionally.  One model ships a list `mdl.py`'s reader accepts,
    `move_and_ranged.mdl` in two copies -- 340 entries over 229 of its 564 sequences and 345
    over 232 of 602, 0 of them naming a sequence the file has not got.  The other eight
    files with a non-zero count carry 764 in the count and in the index both, which is the
    seqdesc stride and `anomalies` B1's write cursor, and the `0 < n < 64` guard drops them.

    The four sequence-NAME fields -- `dodge`, `block`, `+0x2e8` and `+0x2ec` -- are strings
    the engine resolves at load time, so one naming the dropped label is left standing and
    reported instead: an unresolvable name is what the file already carries wherever a
    sequence is absent, and rewriting it would be choosing a different sequence.

    The last sequence is not refused.  `numseq` 0 ships on 10 of the 4445 models, every one
    an `*allsequences.mdl` include stub carrying `numanim` 0 as well.

    An animation no surviving sequence plays is reported and not refused.  19 of the 4445
    models ship 242 of them, all under `character/shared/` bar `wolf_form` and
    `wolf_form_2`, and 39 ship 403 animations two or more sequences play.

    Returns (label, [(label, entries lost)], [orphaned animation names],
             [(label, which name field)]).
    """
    if not 0 <= i < len(d.seqs):
        raise Refused("no sequence %d to remove: the file has %d" % (i, len(d.seqs)))
    label = d.seqs[i].name or ""
    del d.seqs[i]
    lost, naming = [], []
    for r in d.seqs:
        al = list(r.extra.get("autolayers") or [])
        if al:
            kept = [x - 1 if x > i else x for x in al if x != i]
            if len(kept) != len(al):
                lost.append((r.name or "", len(al) - len(kept)))
            if kept != al:
                r.extra["autolayers"] = kept
        for key in ("dodge", "block", "seq2e8", "seq2ec"):
            if label and r.extra.get(key) == label:
                naming.append((r.name or "", key))
    played = set()
    for r in d.seqs:
        played.update(_seq_anims(r.raw))
    orphans = [a.name for k, a in enumerate(d.anims) if k not in played]
    return label, lost, orphans, naming


def reorder_sequences(d, order):
    """Permute `d.seqs` into `order`, a list of current indices, and answer how many moved.

    A record's blend grid names animations and not sequences, so it travels with the record
    untouched, and the four tail fields name a sequence by string.  The autolayer array is
    the one thing that has to follow the permutation, and does.

    `order` names every index once.  A partial order would leave the records it omits where
    they are, and an autolayer pointing into the part that moved could then be renumbered
    two ways.
    """
    order = [int(x) for x in order]
    if sorted(order) != list(range(len(d.seqs))):
        raise Refused("reordering %d sequences wants each index exactly once, got %s"
                      % (len(d.seqs), order if len(order) < 12 else
                         "%d value(s)" % len(order)))
    at = [0] * len(order)
    for new, old in enumerate(order):
        at[old] = new
    d.seqs[:] = [d.seqs[k] for k in order]
    for r in d.seqs:
        al = list(r.extra.get("autolayers") or [])
        if al:
            r.extra["autolayers"] = [at[x] if 0 <= x < len(at) else x for x in al]
    return sum(1 for new, old in enumerate(order) if new != old)

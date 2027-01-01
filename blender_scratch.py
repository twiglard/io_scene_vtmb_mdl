"""Author a .mdl, its .dx80.vtx and .dx7_2bone.vtx from a Blender scene, with no donor file.

`blender_export` rewrites a file that already exists: it opens with `Mdl(source)` and
carries every record the scene does not supply. This does not open anything. The armature
becomes `mstudiobone_t[]`, the mesh objects become bodyparts, the actions become animations.
The sequences are the imported list where the armature carries one, `vtmb_sequences` with its
pose parameters, and one per action for every action that list does not cite. Attachments,
hitboxes, the include chain, cloth, spring bone chains, shape keys as flexes with the flex
controllers and rules, eyeballs and the mouth are written from the scene too, and the
collision hull objects as a `.phy` beside the model.
Everything else is emitted with a count of zero, and `SCRATCH_DROPS` in `__init__` is the list
of it the export dialog prints.

The rest pose is re-derived from the armature rather than carried. That costs `2.198e-04`
units of bone translation and `6.386e-04` units of vertex displacement at r=8 worst over
2140 bone comparisons (`plans/rest-fidelity.py`), against a `posscale` step of 1/256, and
it converges rather than accumulating.
"""

import collections
import functools
import itertools
import math
import operator
import os
import re
import struct
import types

import bmesh
import bpy  # noqa: F401
import mathutils

# Package-only, like blender_export, which it reuses: both are bpy-side and neither is
# imported flat by a check script.
from . import blender_export as export_mod
from . import cloth as cloth_mod
from . import mdl as mdl_mod
from . import mdl_build as build_mod
from . import mdl_write as write_mod
from . import paths as paths_mod
from . import phy as phy_mod
from . import vtx_rebuild as vtxr_mod

# A bone needs at least one bit of the 0xFFFC used-by mask or it gets no bone matrix and
# everything weighted to it renders nowhere.
BONE_FLAGS = build_mod.BONE_USED

# Two loops of one vertex whose UVs agree to this are one file vertex, normals aside.
UV_Q = 1e-6

# `blind` is the edited normals between NORMAL_NOISE and NORMAL_EPS off the import's: written
# from the file, so the edit is lost. Same band the in-place path reports.
# "added_in_scene" counts those of "added" that are vertices the file never had, each once.
NO_EDITS = (("uvs", 0), ("normals", 0), ("blind", 0), ("added", 0), ("added_in_scene", 0),
            ("deleted", 0))
# An original that has not been moved sits exactly on its imported position -- float32 both
# sides -- so this is slack, not licence to have moved.
HOME_TOL = 1e-3
# In the shipped files the vertices of a pin lie up to this far apart, and no two particles nearer.
PIN_VERTEX_DISTANCE = 0.1


class Refused(Exception):
    pass


def bone_order(arm_obj):
    """Armature bones with every parent ahead of its children.

    `add_bone` refuses a forward parent reference, and the engine walks the array once in
    order, so a child emitted first reads a world matrix that has not been computed.
    """
    out, seen = [], set()

    def visit(b):
        if b.name in seen:
            return
        if b.parent is not None:
            visit(b.parent)
        seen.add(b.name)
        out.append(b)

    for b in arm_obj.data.bones:
        visit(b)
    return out


_to_file = export_mod.to_file


def _rest_local(db, parent_db):
    if parent_db is None:
        return db.matrix_local.copy()
    return parent_db.matrix_local.inverted() @ db.matrix_local


def _flags_of(arm_obj, name):
    """`vtmb_bone_flags` if the importer stashed it, and never a zero used-by mask: a bone
    with no bit of 0xFFFC gets no bone matrix and draws nothing weighted to it."""
    pb = arm_obj.pose.bones.get(name)
    f = int(pb.get("vtmb_bone_flags", 0)) if pb is not None else 0
    return f if f & 0xFFFC else f | BONE_FLAGS


def add_bones(d, arm_obj, scale=1.0, surfaceprop="flesh"):
    """Every armature bone as an `mstudiobone_t`. Returns {name: index}.

    `surfaceprop` goes on every bone the import stamped no other one on."""
    index = {}
    for db in bone_order(arm_obj):
        parent = -1 if db.parent is None else index[db.parent.name]
        pos, quat = _to_file(_rest_local(db, db.parent), scale)
        index[db.name] = build_mod.add_bone(d, db.name, parent, pos, quat,
                                            flags=_flags_of(arm_obj, db.name),
                                            surfaceprop=str(arm_obj.pose.bones[db.name].get(
                                                "vtmb_surfaceprop", surfaceprop)))
    return index


def _skin(v, groups, bone_index, parent=None):
    """The four heaviest bone bindings of one Blender vertex, as [(bone, weight), ...], or
    `parent`, the bone its object is parented to, where no group binds it."""
    pairs = [(w, b) for b, w in export_mod.bone_weights(v, groups, bone_index).items()
             if w > 0.0]
    pairs.sort(key=lambda x: (-x[0], x[1]))
    if not pairs and parent is not None:
        return [(parent, 1.0)]
    return [(b, w) for w, b in pairs[:4]]


def _point_vectors(me, name, width):
    """A POINT attribute as one tuple per vertex, or None if the mesh has no such layer."""
    att = me.attributes.get(name)
    if att is None or len(att.data) != len(me.vertices):
        return None
    field = "color" if width == 4 else "vector"
    buf = [0.0] * (width * len(me.vertices))
    att.data.foreach_get(field, buf)
    return [tuple(buf[i * width:(i + 1) * width]) for i in range(len(me.vertices))]


def _point_ints(me, name):
    att = me.attributes.get(name)
    if att is None or len(att.data) != len(me.vertices):
        return None
    buf = [0] * len(me.vertices)
    att.data.foreach_get("value", buf)
    return buf


def kdtree_of(points):
    tree = mathutils.kdtree.KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    return tree


def unstamped_vertices(me):
    """The vertices the import stamped nothing on, as those of an object joined to this one.
    Blender gives them 0 in every attribute, and 0 is file vertex 0's tag. A zero normal alone
    tells nothing, since 3021 vertices of the shipped files have one."""
    normals = _point_vectors(me, "vtmb_normal", 3)
    out = {vi for vi, n in enumerate(normals or ()) if n == (0.0, 0.0, 0.0)}
    if not out:
        return out
    tags = _point_ints(me, "vtmb_orig")
    uvs = _point_vectors(me, "vtmb_uv", 2)
    nums = _point_ints(me, export_mod.COUNT_ATTR)
    return {vi for vi in out if (tags is None or tags[vi] <= 0)
            and (uvs is None or uvs[vi] == (0.0, 0.0)) and not (nums and nums[vi])}


def vertices_of_other_models(me):
    """The vertices whose stamps number another model than the one `me` was imported as, as those
    of an object joined to this one. None is known on a mesh no import numbered."""
    models, own = _point_ints(me, export_mod.MODEL_ATTR), me.get(export_mod.MODEL_ATTR)
    # A join to a mesh imported before the attribute leaves 0 on that one's own vertices.
    if models is None or own is None and 0 not in models:
        return set()
    return {vi for vi, x in enumerate(models) if x != (own or 0)}


def vertices_with_averaged_tags(me):
    """{vertex: the first file vertex at its place} for the vertices whose tag, and every other
    stamp with it, an edit averaged from those of several vertices: None where these stood at
    several places, as the ends of a subdivided edge do. A mesh imported before
    `TAG_CHECK_ATTR` tells none, nor does a vertex joined from one."""
    tags, checks = _point_ints(me, "vtmb_orig"), _point_vectors(me, export_mod.TAG_CHECK_ATTR, 3)
    if tags is None or checks is None:
        return {}
    return {vi: round(first) if export_mod.tag_check(round(first)) == round(first_check) else None
            for vi, (tag, (check, first, first_check)) in enumerate(zip(tags, checks))
            if check and round(check) != export_mod.tag_check(tag)}


def file_vertices_merged(obj, me):
    """{vertex: the file vertices that a merge made it from}, for each vertex merged from
    several at one place: those there that no vertex still has the tag of. One still at that
    place has those of copies moved elsewhere too, and a copy merged there has none."""
    home, others = list(obj.get("vtmb_orig_co") or ()), vertices_of_other_models(me)
    home = [mathutils.Vector(home[i:i + 3]) for i in range(0, len(home), 3)]
    firsts = {vi: j for vi, j in vertices_with_averaged_tags(me).items()
              if j is not None and j < len(home) and vi not in others}
    if not firsts:
        return {}

    def is_at_home(vi, j):
        return (me.vertices[vi].co - home[j]).length <= HOME_TOL

    tree, num_merged, out = kdtree_of(home), collections.Counter(firsts.values()), {}
    tagged = [(vi, j) for vi, j in enumerate(stamped_tags(me)) if 0 <= j < len(home)]
    claimed, claimed_at_home = {j for _vi, j in tagged}, {
        j for vi, j in tagged if is_at_home(vi, j)}
    for vi, j in firsts.items():
        at_home = is_at_home(vi, j)
        if at_home or num_merged[j] == 1:
            out[vi] = sorted(k for _co, k, _d in tree.find_range(home[j], HOME_TOL)
                             if k not in (claimed_at_home if at_home else claimed))
    return {vi: js for vi, js in out.items() if js}


def file_vertices_of_added(obj, me):
    """{vertex: [its file vertex, the others at that one's place that no vertex has the tag of]}
    for each vertex with a file number that a merge or an earlier export marked as added. The
    others are those merged into it, or its own copies at a seam."""
    home = list(obj.get("vtmb_orig_co") or ())
    added = _marked_added(me) | vertices_with_averaged_tags(me).keys()
    own = {vi: j for j, vi in (identity_map(obj, me) or {}).items()
           if vi in added and j * 3 + 3 <= len(home)}
    if not own:
        return {}
    home = [home[i:i + 3] for i in range(0, len(home), 3)]
    tree, claimed = kdtree_of(home), set(stamped_tags(me))
    return {vi: [j] + [k for _co, k, _d in tree.find_range(home[j], HOME_TOL)
                       if k != j and k not in claimed] for vi, j in own.items()}


def stamped_tags(me):
    """The file vertex each vertex is tagged with, -1 for one the import stamped nothing on,
    whose tag numbers another model or is averaged. None for a mesh without tags."""
    tags = _point_ints(me, "vtmb_orig")
    if tags is None:
        return tags
    untagged = vertices_of_other_models(me) | vertices_with_averaged_tags(me).keys()
    if 0 in tags:
        untagged |= unstamped_vertices(me)
    if not untagged:
        return tags
    return [-1 if vi in untagged else o for vi, o in enumerate(tags)]


def _first_of_exact_copies(vs, home_uv, uvs, normals):
    """The lowest of the vertices `vs`, which have one tag, that hold the UV the file gives that
    vertex, `home_uv`. None where these differ in their stamped UV or normal, so that nothing
    says which is the original. A subdivided vertex's stamps are interpolated."""
    if uvs is None or normals is None:
        return None
    if home_uv is not None:
        vs = [vi for vi in vs if all(abs(a - b) <= export_mod.UV_TOL * max(1.0, abs(b))
                                     for a, b in zip(uvs[vi], home_uv))]
    return min(vs) if len({(uvs[vi], normals[vi]) for vi in vs}) == 1 else None


def identity_map(obj, me):
    """{original file vertex -> Blender vertex} for the tags that survived editing.

    A tag only one vertex claims is trusted however far it has been moved. A tag several
    claim goes to the one claimant still standing where the file put that original, read
    from `obj["vtmb_orig_co"]`, which is keyed by file vertex so no edit rewrites it.

    The ceiling is what stops a subdivided vertex taking the slot of an original dragged
    further from home than the new vertex sits: distance cannot tell those two apart, and
    the wrong one would then be written as the original. Where none stands there, or several
    equally near, `_first_of_exact_copies` answers. A tag it can't settle stays unresolved.
    A vertex merged from several, on a mesh `number_joined_vertices` can't stamp, is the first
    of them.
    """
    orig = stamped_tags(me)
    home = obj.get("vtmb_orig_co")
    if orig is None or home is None:
        return None
    claims = {}
    for vi, o in enumerate(orig):
        claims.setdefault(o, []).append(vi)
    uvs = normals = home_uvs = None
    if len(claims) < len(orig):
        uvs = _point_vectors(me, "vtmb_uv", 2)
        normals = _point_vectors(me, "vtmb_normal", 3)
        home_uvs = list(obj.get(export_mod.HOME_UV_KEY) or ())
    out = {}
    for o, vs in claims.items():
        if o < 0:
            continue
        if len(vs) == 1:
            out[o] = vs[0]
            continue
        if (o + 1) * 3 > len(home):
            continue
        h = home[o * 3:o * 3 + 3]
        near = sorted((sum((me.vertices[vi].co[c] - h[c]) ** 2
                           for c in range(3)), vi) for vi in vs)
        if near[0][0] <= HOME_TOL * HOME_TOL:
            vs = [vi for d, vi in near if d == near[0][0]]
        first = vs[0] if len(vs) == 1 else _first_of_exact_copies(
            vs, home_uvs[o * 2:o * 2 + 2] or None, uvs, normals)
        if first is not None:
            out[o] = first
    for vi, js in file_vertices_merged(obj, me).items():
        num = min(set(js).difference(out), default=None)
        if num is not None:
            out[num] = vi
    return out


def copied_vertices(obj, me):
    """{Blender vertex: the original it is a copy of}, for the copies a split, an extrusion or a
    duplicate left, whose tags name the original as well."""
    tags, ident = stamped_tags(me), identity_map(obj, me)
    if ident is None:
        return {}
    stashes = [s for s in (_point_vectors(me, "vtmb_normal", 3), _point_vectors(me, "vtmb_uv", 2))
               if s is not None]
    # A subdivided edge's new vertex has one end's tag too, but its stash is interpolated.
    return {vi: ident[o] for vi, o in enumerate(tags)
            if ident.get(o, vi) != vi and all(s[vi] == s[ident[o]] for s in stashes)}


def original_runs(obj, me, why=None, carry=None, empty=(), place_by_slot=True):
    """The file's mesh partition as [(material slot, [Blender vertex, ...]), ...].

    A vertex the edit deleted is left out of its run, so the survivors stay in file order
    and their new local index is their position in `members`. `carry` collects
    `(the mesh's old vertex count, [the old local index of each survivor])` per run, which
    is what lets a caller resolve the new numbering back onto the old -- a flex payload is
    keyed by mesh-local index and cannot be carried positionally across a delete.

    Only an original no vertex of the scene claims at all counts as deleted. One a vertex
    still claims that `identity_map` could not resolve is unrecoverable instead: dropping
    it would take a flex delta off geometry the scene still has, since the claimants are
    then written as added vertices.

    None where the partition itself is unrecoverable: that; a slot naming two runs, since a
    vertex the edit added is placed by slot and there would be no saying which of them it
    belongs to; or a mesh every vertex of which has gone, `numvertices` 0 being a form 0 of
    9741 shipped meshes has. Each of those appends to `why`, which the caller reports and
    cannot work out for itself.

    A mesh whose slot left the scene comes back under a negative slot, which no face is on.

    `empty` names file meshes, by position, to come back with no vertex whatever the scene
    still holds of them: the eye mesh of a removed eyeball, which the export then drops.
    `place_by_slot`, `split_mesh`'s, lets a mesh lose every vertex while a face is on its slot.
    """
    if why is None:
        why = []
    spec = obj.get("vtmb_meshes")
    if not spec:
        why.append("the object came from no .mdl import" if spec is None
                   else "the file's model has no mesh")
        return None
    ident = identity_map(obj, me)
    if ident is None:
        why.append("the mesh has lost the numbers the import stored on its vertices, so none "
                   "can be matched to one of the file's")
        return None
    # The stamped slot resolved to where that material sits now, because the run is
    # matched against a polygon's live `material_index` below and Blender renumbers slots
    # on a reorder or a delete.
    moves = export_mod.slot_moves(obj)[0]
    claimed = set(stamped_tags(me) or ())
    runs, at, slots = [], 0, set()
    for fi, (slot, n) in enumerate(spec):
        members, kept_at = [], []
        for k in range(0 if fi in empty else int(n)):
            vi = ident.get(at + k)
            if vi is not None:
                members.append(vi)
                kept_at.append(k)
            elif at + k in claimed:
                why.append("file vertex %d is claimed by %d vertices of the scene that "
                           "cannot be resolved to it -- not exactly one of them stands where "
                           "the file put it, and the normals and UVs stored at import do not "
                           "say which one it is"
                           % (at + k, stamped_tags(me).count(at + k)))
                return None
        here = int(slot) if moves is None else moves.get(int(slot))
        # A mesh an export made of faces sharing every vertex with another mesh claims none.
        if (int(n) and not members and fi not in empty
                and not (place_by_slot and any(p.material_index == here for p in me.polygons))):
            why.append("every vertex of one of the file's meshes is claimed by no vertex "
                       "of the scene, and a mesh with numvertices 0 is a form 0 of 9741 "
                       "shipped meshes has")
            return None
        if here is None:
            # No face can be on it, so what its vertices draw goes to the slots they are on.
            here = -1 - fi
        if here in slots:
            why.append("material slot %d names two of the file's meshes" % here)
            return None
        slots.add(here)
        runs.append((here, members))
        if carry is not None:
            carry.append((int(n), kept_at))
        at += int(n)
    return runs


def wound(corners):
    """`corners` in the order the format wants, which is the reverse of Blender's.

    Blender winds a triangle with its outward normal and the format winds it against, so
    the conversion is unconditional in both directions -- `blender_import` reverses on the
    way in and this reverses on the way out, and a round trip writes the file's own order
    back. Nothing here reads a normal to decide it: the winding is the format's own
    convention and holds whether or not a mesh has a normal to compare against.
    """
    return tuple(reversed(corners))


def _mean_normal(vectors):
    acc = [0.0, 0.0, 0.0]
    for v in vectors:
        for c in range(3):
            acc[c] += v[c]
    length = (acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2) ** 0.5 or 1.0
    return tuple(x / length for x in acc)


def _settled_normal(stashed, vectors):
    """(the normal every quiet corner of a vertex resolves to, how far it moved), for the
    scene's normals at its corners on faces with an area and the one stashed at import.

    Averaged rather than read per corner, which is what the in-place path does and for the
    same reason: a custom split normal round-trips through two 16-bit angles and comes back
    up to 1.25e-02 out, differing between loops of one vertex, so reading the corners raw
    would split every edited vertex into one copy per corner. BUGS 39 is what averaging the
    corners on a face with no area costs.

    An exactly-zero stash is kept whatever the corners say: Blender hands back (0, 0, 1) for
    one and no average can be near it, which is BUGS 35 on this path. So is one a corner
    still has, or an unedited hard edge would move at each export.
    """
    unit = mdl_mod.unit_normal(stashed)
    if not vectors or stashed == (0.0, 0.0, 0.0) or any(
            max(abs(v[c] - unit[c]) for c in range(3)) <= export_mod.NORMAL_NOISE
            for v in vectors):
        return stashed, 0.0
    avg = _mean_normal(vectors)
    dev = max(abs(a - b) for a, b in zip(avg, unit))
    return (stashed if dev <= export_mod.NORMAL_EPS else avg), dev


def _marked_added(me):
    """The vertices an earlier export in place marked as ones an edit added, and those whose
    stamps an edit averaged, whose corners can have several UVs and normals as well."""
    return {vi for vi, on in enumerate(_point_ints(me, export_mod.ADDED_ATTR) or ())
            if on} | vertices_with_averaged_tags(me).keys()


def mark_vertices_with_cancelled_normals(obj):
    """Puts in `ADDED_ATTR` the vertices whose stamped normal is zero because a merge averaged
    opposite ones, on a mesh imported before `TAG_CHECK_ATTR`, so that Blender's normals are
    written. The 115 shipped zero normals on faces with an area stand where the file has them,
    beside no file vertex that the mesh lacks."""
    me, home = obj.data, list(obj.get("vtmb_orig_co") or ())
    tags = _point_ints(me, "vtmb_orig")
    normals = _point_vectors(me, export_mod.NORMAL_ATTR, 3)
    checks = _point_vectors(me, export_mod.TAG_CHECK_ATTR, 3)
    if not (tags and normals and home) or me.library is not None:
        return
    dead = export_mod._dead_loops(me)
    zero = {loop.vertex_index for loop in me.loops if loop.index not in dead
            and normals[loop.vertex_index] == (0.0, 0.0, 0.0)
            and not (checks and checks[loop.vertex_index][0])} - unstamped_vertices(me)
    if not zero:
        return
    tree, claimed = kdtree_of([home[i:i + 3] for i in range(0, len(home), 3)]), set(tags)
    merged = []
    for vi in zero:
        here = {j for _co, j, _d in tree.find_range(me.vertices[vi].co, HOME_TOL)}
        if tags[vi] not in here or here - claimed:
            merged.append(vi)
    if merged and export_mod.ADDED_ATTR not in me.attributes:
        me.attributes.new(export_mod.ADDED_ATTR, "INT", "POINT")
    for vi in merged:
        me.attributes[export_mod.ADDED_ATTR].data[vi].value = 1


def settled_normals(me, stash, take_normal=True):
    """The normal each vertex of `me` settles on where the file's vertex order is lost:
    `_settled_normal`'s of the `stash`, and the mean of the scene's for one an edit added."""
    added = unstamped_vertices(me) | _marked_added(me)
    normals, dead = me.corner_normals, export_mod._dead_loops(me)
    live, every = {}, {}
    for loop in me.loops:
        for at in (every,) if loop.index in dead else (every, live):
            at.setdefault(loop.vertex_index, []).append(normals[loop.index].vector)
    return [_mean_normal(live.get(vi) or every.get(vi) or ()) if vi in added
            else _settled_normal(n, live.get(vi))[0] if take_normal else n
            for vi, n in enumerate(stash)]


def _vertex_of_corner(written, n):
    """The index in `written`, the [(normal, index)] made so far of one vertex at one UV, whose
    normal is nearest `n`, or None where none is within `NORMAL_NOISE`: a custom normal comes
    back that far out, and differs between loops of one vertex."""
    unit, best = mdl_mod.unit_normal(n), None
    for normal, at in written:
        dn = max(abs(a - b) for a, b in zip(unit, mdl_mod.unit_normal(normal)))
        if dn <= export_mod.NORMAL_NOISE and (best is None or dn < best[0]):
            best = dn, at
    return best and best[1]


def split_mesh(obj, bone_index, scale=1.0, fields=("uvs", "normals"), carry=None,
               empty=(), place_by_slot=False, missing_uv=None, merged_from=None):
    """([(material slot, verts, faces), ...], unskinned, kept, why, edits, origins).

    The format stores one normal, one UV and one skin per vertex, so a seam or a hard edge
    is spelled by duplicating the vertex. `kept` counts the originals written back into
    their own mesh in file order; it is 0 when the partition had to be rebuilt from the
    material slots instead, which puts every vertex in triangle-visit order. `why` names
    the one condition that forced that, and is None where it did not happen -- ten
    separate ones reach it and the caller refuses on the wrong one otherwise. `edits` is
    what the scene moved on the originals, in the keys of NO_EDITS, and is all zero on the
    rebuilt partition, which has no original to compare against.

    `fields` is the export's own, so an original keeps what was imported for any field the
    scene was not asked to supply. A vertex that has no original takes Blender's whatever
    is asked, there being nothing else to take.

    `origins` runs parallel to the runs and names the Blender vertex each output vertex
    came from, several of them naming one where a seam split it apart. Anything the scene
    holds per Blender vertex needs it to reach a written vertex: two vertices a seam
    duplicated share a position, so a position cannot tell them apart, and 18 998 of the
    25 564 named cloth particles are named by vertices that disagree about the flip bit.

    `carry` is an out-parameter and collects one list per run, the old local index of each
    output vertex and None for one the edit added. `mdl_build.replace_model` resolves the
    donor's per-vertex fields through it instead of by position, which is what lets a
    delete keep the file's own numbering for every vertex that survived. It is None per run
    on the rebuilt partition, where no output vertex has an original.

    `empty` is `original_runs`'s. `missing_uv` is the UV of every corner of a mesh with no UV
    layer, which is refused without it.

    `place_by_slot` writes each triangle in the run of its material slot, copying in any
    corner whose original sits in another run, where two of the reasons `why` names would
    give up the partition. A slot naming no file mesh gets a run after the file's. A vertex
    with no original goes right after a run's originals and settles its normal as they do,
    so the export after it is stamped writes the same bytes. Without it a mesh no face is on
    is left out of the runs, `origins` and `carry`.

    `merged_from` has the (normal, u, w) of the file's vertices that each one of
    `file_vertices_of_added` stands for, that of its own number first. A field not in `fields`
    is written from these.
    """
    me = obj.data
    if not me.polygons:
        raise Refused("%s has no faces" % obj.name)
    uv_layer = export_mod.uv_layer_of(obj)[0]
    if uv_layer is None and missing_uv is None:
        raise Refused("%s has no UV layer" % obj.name)
    if uv_layer is None:
        corner_uv = types.SimpleNamespace(uv=missing_uv)
        uv_layer = types.SimpleNamespace(data=[corner_uv] * len(me.loops))
    me.calc_loop_triangles()
    normals = me.corner_normals
    # Custom split normals round-trip through two 16-bit angles, come back up to 1.25e-02
    # out and differ between loops of one vertex, which would split every vertex there is.
    stash = _point_vectors(me, "vtmb_normal", 3)
    uvs = _point_vectors(me, "vtmb_uv", 2)
    parent = export_mod.parent_bone_index(obj, bone_index)
    near = export_mod.stray_bindings(obj, bone_index)[1]
    skins = [_skin(v, obj.vertex_groups, bone_index, near.get(v.index, parent))
             for v in me.vertices]
    unskinned = (sum(1 for s in skins if not s)
                 + (sum(1 for b in near.values() if b is not None) if parent is None else 0))

    def rec(vi, n, u, w):
        co = me.vertices[vi].co
        return ((co.x / scale, co.y / scale, co.z / scale), tuple(n),
                (u, 1.0 - w), skins[vi] or [(0, 1.0)])

    def key_of(vi, u, w):
        return vi, round(u / UV_Q), round(w / UV_Q)

    why = []
    if stash is None:
        why.append("the mesh does not hold the file's own normals -- it was built by hand, "
                   "or imported by an addon that did not keep them")
    elif uvs is None:
        why.append("the mesh does not hold the file's own UVs")
    else:
        spans = []
        runs = original_runs(obj, me, why, spans, empty, place_by_slot)
        if runs is not None:
            out = _split_preserved(me, runs, stash, uvs, normals, uv_layer,
                                   rec, key_of, why, fields, place_by_slot,
                                   set(identity_map(obj, me).values()), merged_from or {})
            if out is not None:
                out[2]["deleted"] = sum(n - len(k) for n, k in spans)
                spans.extend((0, []) for _run in out[0][len(spans):])
                if carry is not None:
                    carry.extend(
                        kept_at + [None] * (len(out[0][ri][1]) - len(kept_at))
                        for ri, (_n, kept_at) in enumerate(spans))
                # None of the 9705 shipped meshes with a .dx80.vtx is without a triangle.
                undrawn = [i for i, run in enumerate(out[0]) if not run[2]]
                for i in reversed(() if place_by_slot else undrawn):
                    del out[0][i], out[3][i]
                    if carry is not None:
                        del carry[i]
                return out[0], unskinned, out[1], None, out[2], out[3]

    take_normal = "normals" in fields
    added = unstamped_vertices(me) | _marked_added(me)
    settled = stash
    if stash and (take_normal or added):
        dead = export_mod._dead_loops(me)
        settled = settled_normals(me, stash, take_normal)

    def normal_at(vi, li):
        """What `_split_preserved` writes at a corner: its own normal where it is a hard edge."""
        if not stash:
            return normals[li].vector
        n = settled[vi]
        if vi not in added and (not take_normal or n == (0.0, 0.0, 0.0)):
            return n
        if li in dead or max(abs(a - b) for a, b in zip(
                normals[li].vector, mdl_mod.unit_normal(n))) <= export_mod.NORMAL_EPS:
            return n
        return normals[li].vector

    per_slot = {}
    for tri in me.loop_triangles:
        verts, faces, seen, orig = per_slot.setdefault(tri.material_index,
                                                       ([], [], {}, []))
        corners = []
        for li in tri.loops:
            vi = me.loops[li].vertex_index
            n = normal_at(vi, li)
            u, w = uv_layer.data[li].uv
            written = seen.setdefault(key_of(vi, u, w), [])
            at = _vertex_of_corner(written, n)
            if at is None:
                at = len(verts)
                written.append((n, at))
                verts.append(rec(vi, n, u, w))
                orig.append(vi)
            corners.append(at)
        faces.append(wound(corners))
    if carry is not None:
        carry.extend([None] * len(per_slot))
    return ([(k, per_slot[k][0], per_slot[k][1]) for k in sorted(per_slot)],
            unskinned, 0, why[0] if why else "the file's partition was not recoverable",
            dict(NO_EDITS), [per_slot[k][3] for k in sorted(per_slot)])


def split_within_vertex_limit(obj, bone_index, scale=1.0, fields=("uvs", "normals"), carry=None,
                              is_handedness_split=False, **options):
    """(`split_mesh`'s tuple, None), or where the scene's normals take the model past
    MAXSTUDIOVERTS and the imported ones don't, (the tuple with these, the vertex count with
    the scene's). `is_handedness_split` is whether the caller calls `split_handedness` too."""
    def count(runs):
        num = sum(len(verts) for _slot, verts, _faces in runs)
        # It writes a vertex twice at most.
        if not is_handedness_split or 2 * num <= build_mod.MAXSTUDIOVERTS:
            return num
        return sum(len(build_mod.split_handedness(verts, faces)[0])
                   for _slot, verts, faces in runs)

    out = split_mesh(obj, bone_index, scale, fields, carry, **options)
    num = count(out[0])
    if num <= build_mod.MAXSTUDIOVERTS or "normals" not in fields:
        return out, None
    own_carry = []
    with_imported = split_mesh(obj, bone_index, scale, [f for f in fields if f != "normals"],
                               own_carry, **options)
    if count(with_imported[0]) > build_mod.MAXSTUDIOVERTS:
        return out, None
    if carry is not None:
        carry[:] = own_carry
    return with_imported, num


def _split_preserved(me, runs, stash, uvs, normals, uv_layer, rec, key_of, why, fields,
                     place_by_slot=False, originals=(), merged_from=types.MappingProxyType({})):
    """Every original vertex back in its own slot, then whatever an edit added after it.

    A vertex with no original of its own is placed in the run its triangle's material slot
    names, and takes Blender's own normal: `stash` and `uvs` are indexed by Blender vertex
    and an edit copies or interpolates them, so they belong to nobody but the original.
    None when a triangle straddles two runs, unless `place_by_slot`, which is `split_mesh`'s.

    An original carries what the scene says about it for the fields the export asked for,
    and both halves of that had to be read the same way in the two passes: writing the
    stash into the file's own vertex and then keying the triangle off Blender's corner put
    a moved UV on a key no slot held, so the edit arrived as a second vertex appended
    behind the first and the file's own one was left drawn by nothing.

    An original that `ADDED_ATTR` marks takes Blender's normal and UV too, as when it was
    added, or the hard edges and seams it had then would go at the next export. `originals`
    holds every original, those of a mesh written with no vertex included: one that another
    mesh draws is placed as an added vertex and keeps the file's normal and UV.
    """
    take_uv, take_normal = "uvs" in fields, "normals" in fields
    dead = export_mod._dead_loops(me)
    corners_of = {}
    for loop in me.loops:
        corners_of.setdefault(loop.vertex_index, []).append(loop.index)

    in_file = set(originals) or {vi for _slot, members in runs for vi in members}
    fresh = {}
    if place_by_slot:
        slots = [slot for slot, _members in runs]
        runs = runs + [(slot, []) for slot in sorted({t.material_index for t in me.loop_triangles}
                                                     - set(slots))]
        at_slot = {slot: ri for ri, (slot, _members) in enumerate(runs)}
        in_runs = {vi for _slot, members in runs for vi in members}
        # Keyed for order: a run's added vertices come as its triangles visit them.
        visited = dict.fromkeys((at_slot[t.material_index], vi) for t in me.loop_triangles
                                for vi in t.vertices if vi not in in_runs)
        for ri, vi in visited:
            fresh[vi] = min(ri, fresh.get(vi, ri))
        runs = [(slot, members + [vi for ri, vi in visited if ri == at == fresh[vi]])
                for at, (slot, members) in enumerate(runs)]
    new = {vi for vi in fresh if vi not in originals}
    mixed = vertices_with_averaged_tags(me).keys()
    added = new | {vi for vi in _marked_added(me) if vi in corners_of}
    unmoved, live_unmoved, rounded = export_mod._normals_before_move.get(
        me.as_pointer(), (stash, None, None))

    face_normal = {li: p.normal for p in me.polygons for li in p.loop_indices
                   } if merged_from else {}

    def averaged(vi):
        """`_settled_normal` of an original, and an added vertex's own average, or the normal
        stored on it where no face there has an area, as on a mesh joined from another model."""
        if vi in merged_from and not take_normal:
            return merged_from[vi][0][0], 0.0
        live = [li for li in corners_of.get(vi, ()) if li not in dead]
        if vi in added:
            if not live and any(stash[vi]) and vi not in mixed:
                return stash[vi], 0.0
            return _mean_normal([normals[li].vector for li in live or corners_of[vi]]), 0.0
        if not take_normal:
            return stash[vi], 0.0
        now = [normals[li].vector for li in live]
        if not (live_unmoved and live and live_unmoved[vi]):
            return _settled_normal(stash[vi], now)
        dev = _settled_normal(unmoved[vi], live_unmoved[vi])[1]
        return (stash[vi] if dev <= export_mod.NORMAL_EPS else _mean_normal(now)), dev

    decided, moved = {}, {}
    for _slot, members in runs:
        for vi in members:
            decided[vi], moved[vi] = averaged(vi)

    def corner(vi, li):
        """(normal, u, w) for one corner of an original.

        A corner further than NORMAL_EPS from what the vertex settled on is a hard edge
        the scene put there and still splits; the rest resolve to the one value, so an
        edit moves the vertex instead of duplicating it. A corner on a face with no area
        reads no normal at all and resolves too -- BUGS 158. A UV is float32 on both sides
        and needs none of that.

        A vertex merged from several of the file's takes a field that isn't written from the
        one of these nearest in UV, and where a hard edge parts two, facing as the face does:
        Blender turns the custom normals of the corners a merge joins.
        """
        u, w = uv_layer.data[li].uv if take_uv or vi in added else uvs[vi]
        if vi in merged_from and not (take_uv and take_normal):
            own = min(merged_from[vi], key=lambda x: (
                round(max(abs(x[1] - u), abs(x[2] - w)), 6),
                -sum(a * b for a, b in zip(x[0], face_normal[li]))))
            u, w = (u, w) if take_uv else own[1:]
            if not take_normal:
                return own[0], u, w
        base = decided[vi]
        n = (base if li in dead or not (take_normal or vi in added)
             else tuple(normals[li].vector))
        if (base == (0.0, 0.0, 0.0) and vi not in added) or max(
                abs(a - b) for a, b in zip(n, mdl_mod.unit_normal(base))) <= export_mod.NORMAL_EPS:
            n = base
        return n, u, w

    def home(vi):
        """The corner an original keeps, and how far its UV moved.

        The file keeps this vertex's number and a flex key or a cloth row names it by
        that, so of the corners a seam split apart the original takes the one whose UV is
        nearest the import's, then whose normal is nearest what the vertex settled on, which
        the next export settles on too. Untouched, the first wins.

        No corner at all is a vertex only a stripped lower LOD drew -- 3716 of
        blueblood_female's 9129 -- and it is written anyway, the .vtx still naming it.
        """
        su, sw = (uv_layer.data[corners_of[vi][0]].uv if vi in new
                  else merged_from[vi][0][1:] if vi in merged_from else uvs[vi])
        best = None
        for li in corners_of.get(vi, ()):
            n, u, w = corner(vi, li)
            duv = max(abs(u - su), abs(w - sw))
            dn = max(abs(a - b) for a, b in zip(mdl_mod.unit_normal(n),
                                                mdl_mod.unit_normal(decided[vi])))
            if best is None or (duv, dn) < best[:2]:
                best = (duv, dn, n, u, w)
        if best is None:
            return decided[vi], su, sw, 0.0
        return best[2], best[3], best[4], best[0]

    edits = dict(NO_EDITS)
    where, run_of_slot, out, seen, kept, near = {}, {}, [], [], 0, []
    origins = []
    for ri, (slot, members) in enumerate(runs):
        run_of_slot[slot] = ri
        verts, keys, orig = [], {}, []
        for vi in members:
            where[vi] = ri
            n, u, w, duv = home(vi)
            if vi in fresh:
                edits["added"] += 1
            elif duv > UV_Q:
                edits["uvs"] += 1
            if moved[vi] > export_mod.NORMAL_EPS:
                edits["normals"] += 1
            elif moved[vi] > export_mod.NORMAL_NOISE:
                near.append(vi)
            keys[key_of(vi, u, w)] = [(n, len(verts))]
            verts.append(rec(vi, n, u, w))
            orig.append(vi)
            kept += vi not in fresh
        out.append((verts, []))
        origins.append(orig)
        seen.append(keys)
    if near and rounded is None:
        rounded = export_mod._vertices_off_by_rounding(me, stash, export_mod._live_normals(me))
    edits["blind"] = sum(vi not in rounded for vi in near)

    for tri in me.loop_triangles:
        # A triangle whose originals all sit in one run but whose slot names another was
        # moved there: it goes to that slot's run and its corners are copied in.
        target = run_of_slot.get(tri.material_index)
        homes = {where[me.loops[li].vertex_index] for li in tri.loops
                 if me.loops[li].vertex_index in where}
        if len(homes) == 1 and target is None:
            why.append("a triangle of the file's was moved onto material slot %d, which names "
                       "no mesh of the file" % tri.material_index)
            return None
        moved = place_by_slot or (len(homes) == 1 and target not in homes)
        corners = []
        for li in tri.loops:
            vi = me.loops[li].vertex_index
            ri = where.get(vi)
            if ri is None:
                ri = target
                if ri is None:
                    why.append("a triangle sits on material slot %d, which names no mesh "
                               "of the file" % tri.material_index)
                    return None
                n = tuple(normals[li].vector)
                u, w = uv_layer.data[li].uv
            else:
                n, u, w = corner(vi, li)
                if moved:
                    ri = target
            written = seen[ri].setdefault(key_of(vi, u, w), [])
            at = _vertex_of_corner(written, n)
            if at is None:
                at = len(out[ri][0])
                written.append((n, at))
                out[ri][0].append(rec(vi, n, u, w))
                origins[ri].append(vi)
                edits["added"] += 1
            corners.append((ri, at))
        if corners[0][0] != corners[1][0] or corners[1][0] != corners[2][0]:
            why.append("a triangle spans two of the file's meshes")
            return None
        out[corners[0][0]][1].append(wound([c[1] for c in corners]))
    edits["added_in_scene"] = len({vi for orig in origins for vi in orig} - in_file)
    return [(runs[ri][0], out[ri][0], out[ri][1])
            for ri in range(len(runs))], kept, edits, origins


PIN_GROUP = "vtmb_pinned"


def cloth_params(obj, nth=0):
    """(preset, sigma, slack, scale, pin group) for a mesh marked as cloth, else None. `nth` is
    `cloth.nth_cloth_name`'s.

    A preset that is none of the 17 asks whether to write the mesh as an ordinary one,
    which answers None, or as cloth with no preset.
    """
    if not obj.get("vtmb_cloth"):
        return None
    preset, sigma, slack, scale, group = [
        obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_" + key, nth))
        for key in ("preset", "sigma", "slack", "scale", "pin_group")]
    preset = str(preset or "") or None
    if preset is not None and preset not in cloth_mod.PRESETS:
        got = export_mod.ask("cloth_preset_not_known", obj.name,
                             "%s names cloth preset %r, which is not one of the 17"
                             % (obj.name, preset),
                             [_ordinary_mesh_choice(obj),
                              ("no_preset", "Write it as cloth with no preset",
                               "%s is written as cloth with the numbers that Preset set to "
                               "None gives, and the rest as the scene has it" % obj.name)])
        if got == "ordinary":
            return None
        preset = None
    return preset, sigma, slack, scale, str(group or cloth_mod.nth_cloth_name(PIN_GROUP, nth))


def ask_about_pinned_cloth(obj, group, npart, has_other=False):
    """Asks about a cloth whose pin group holds all `npart` particles. `has_other` says that the
    mesh carries another cloth, which the answer keeps."""
    if not has_other:
        export_mod.ask("cloth_pins_every_particle", obj.name,
                       "%s pins every one of its %d particles, so nothing would move"
                       % (obj.name, npart), [_ordinary_mesh_choice(obj)])
        return
    export_mod.ask("one_cloth_pins_every_particle", "%s/%s" % (obj.name, group),
                   "%s carries several cloths, and vertex group %r pins every one of the %d "
                   "particles of one of them, so nothing of that one would move"
                   % (obj.name, group, npart),
                   [("ordinary", "Write that part as ordinary mesh",
                     "the vertices of that cloth follow their bones as the rest of %s does, "
                     "its other cloth is written as cloth, and the rest as the scene has it"
                     % obj.name)])


def pin_first(obj, verts, faces, group, scale=1.0):
    """(verts, faces, npin, order) reordered so the pinned particles come first, or None
    where the pins cannot be read and the user answered to write an ordinary mesh.

    cloth_mod.generate takes the pin set as a count and nothing else marks a pin, so the
    order is the only channel a mesh has into it.  Membership is carried by position,
    which two vertices a seam duplicated share; `order` is the permutation itself, so
    anything the caller holds per output vertex follows the reorder rather than being
    re-derived from a position that cannot tell those two apart.
    """
    vg = obj.vertex_groups.get(group)
    if vg is None:
        export_mod.ask("cloth_without_pin_group", obj.name,
                       "%s has its Cloth box ticked and carries no vertex group %r, which "
                       "holds the pinned vertices" % (obj.name, group),
                       [_ordinary_mesh_choice(obj)])
        return None
    pinned = set()
    for v in obj.data.vertices:
        if any(g.group == vg.index for g in v.groups):
            pinned.add((round(v.co.x / scale, 5), round(v.co.y / scale, 5),
                        round(v.co.z / scale, 5)))
    if not pinned:
        export_mod.ask("cloth_pin_group_empty", obj.name,
                       "%s's vertex group %r is empty, so every particle would be free and "
                       "the object would fall away" % (obj.name, group),
                       [_ordinary_mesh_choice(obj)])
        return None
    key = [tuple(round(c, 5) for c in v[0]) in pinned for v in verts]
    order = ([i for i in range(len(verts)) if key[i]]
             + [i for i in range(len(verts)) if not key[i]])
    npin = sum(key)
    if not npin:
        export_mod.ask("cloth_pin_group_empty", obj.name,
                       "%s's vertex group %r holds no vertex a triangle draws, so every "
                       "particle would be free and the object would fall away"
                       % (obj.name, group), [_ordinary_mesh_choice(obj)])
        return None
    if npin == len(verts):
        ask_about_pinned_cloth(obj, group, npin)
        return None
    at = {o: i for i, o in enumerate(order)}
    return ([verts[o] for o in order],
            [tuple(at[c] for c in f) for f in faces], npin, order)


def is_flip_normals_on(obj, nth=0):
    """Whether the Flip normals box is on. With no key nobody has set it, and it is on:
    4558 of the 4681 vertices of the 20 shipped one-sided sheets carry the bit."""
    return bool(obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_flip", nth),
                        obj.get("vtmb_cloth_flip", True)))


def vertices_on_any_cloth(obj):
    """The vertices the import stamped with a particle of any cloth object of the model."""
    out, nth = set(), 0
    while True:
        stamps = stamped_particles(obj, nth)
        if stamps is None:
            return out
        out.update(vi for vi, s in enumerate(stamps) if s != 0)
        nth += 1


def flip_flags(obj, origins, nth=0):
    """One flip bit per output vertex, from the mesh attribute or from the object key.

    Bit 15 of `mstudiomesh_t +0x34` negates that vertex's normal and 63 of the 84 shipped
    meshes set it on some vertices and not others, so the import stamps it per vertex.
    The object key is what an authored sheet and a `.blend` saved before the attribute
    shipped have, and it covers every vertex.
    """
    per_vertex = _point_ints(obj.data, cloth_mod.nth_cloth_name("vtmb_cloth_flip", nth))
    if per_vertex is None:
        return is_flip_normals_on(obj, nth)
    return [bool(per_vertex[vi]) for vi in origins]


def vertices_on_rigid_faces(me):
    """The vertices whose every face is, or was cut from, one that the file draws rigidly."""
    att = me.attributes.get(export_mod.FACE_ATTR)
    if att is None or att.domain != "FACE":
        return set()
    rigid, others = set(), set()
    for p, x in zip(me.polygons, att.data):
        (rigid if x.value < 0 else others).update(p.vertices)
    return rigid - others


def _pin_group(obj, nth):
    """The vertex group with the pins of the `nth` cloth of `obj`, or None."""
    return obj.vertex_groups.get(str(
        obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_pin_group", nth))
        or cloth_mod.nth_cloth_name(PIN_GROUP, nth)))


def _pinned_vertices(obj, nth=0):
    """The vertices in the pin group of the `nth` cloth of `obj`. A particle is pinned when any
    of its vertices is one of them."""
    vg = _pin_group(obj, nth)
    if vg is None:
        return set()
    index, groups = vg.index, map(operator.attrgetter("groups"), obj.data.vertices)
    return {vi for vi, gs in enumerate(groups) for g in gs if g.group == index}


def stamped_particles(obj, nth=0):
    """`_stamps_of_file_vertices` with None for `vertices_on_unstamped_cloth` too, since the 0
    that a join leaves on the user's own vertices says nothing about them."""
    stamps = _stamps_of_file_vertices(obj, nth)
    unstamped = vertices_on_unstamped_cloth(obj, nth) if stamps else ()
    return [None if vi in unstamped else s for vi, s in enumerate(stamps)] if unstamped else stamps


def _connected_parts(me, vertices, is_by_place):
    """The sets of `vertices` that the faces of `me` join, each those of its corners that are
    among them, and where `is_by_place` one position too."""
    parent, at = {vi: vi for vi in vertices}, {}

    def root(vi):
        while parent[vi] != vi:
            parent[vi] = vi = parent[parent[vi]]
        return vi

    for vi in parent if is_by_place else ():
        parent[root(vi)] = root(at.setdefault(tuple(round(c, 4) for c in me.vertices[vi].co), vi))
    for p in me.polygons:
        corners = [vi for vi in p.vertices if vi in parent]
        for vi in corners[1:]:
            parent[root(vi)] = root(corners[0])
    parts = {}
    for vi in parent:
        parts.setdefault(root(vi), set()).add(vi)
    return list(parts.values())


def _vertices_off_file_cloth(me, unstamped):
    """The vertices of each connected part made only of those in `unstamped` and those an export
    marked with 1 in `ADDED_ATTR`, with none on the file's cloth. All of them on a mesh that has
    no vertex of that cloth, as one separated from it."""
    on_cloth, nth = set(), 0
    while (stamps := _point_ints(
            me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))) is not None:
        on_cloth.update(vi for vi, s in enumerate(stamps) if s)
        nth += 1
    if not on_cloth:
        return set(range(len(me.vertices)))
    marked = {vi for vi, x in enumerate(_point_ints(me, export_mod.ADDED_ATTR) or ()) if x == 1}
    added = (unstamped | marked) - on_cloth
    if not added:
        return added
    return set().union(*(part for part in _connected_parts(me, range(len(me.vertices)), False)
                         if part <= added))


def vertices_on_unstamped_cloth(obj, nth=0):
    """The vertices with no particle in the file, as those of a cloth made in Blender and joined
    with an imported one, on each part of the `nth` cloth that has both a pin and a free
    particle. They are in a part with the file's cloth where a face joins them, and lying at the
    place of one of its vertices doesn't. One that an export stamped needs a pin in its own part.
    A part that no pin holds is an ordinary mesh, and one on an earlier cloth isn't on this one."""
    me = obj.data
    if _point_ints(me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth)) is None:
        return set()
    models, unstamped, found = _point_ints(me, export_mod.MODEL_ATTR), set(), set()
    if not models or 0 in models:
        unstamped = {vi for vi in unstamped_vertices(me) if not (models and models[vi])}
    off_cloth = _vertices_off_file_cloth(me, unstamped)
    for number in range(nth + 1) if unstamped or off_cloth else ():
        unstamped, off_cloth = unstamped - found, off_cloth - found
        found, pinned = set(), _pinned_vertices(obj, number)
        if not pinned:
            continue
        stamps = _stamps_of_file_vertices(obj, number) if unstamped else ()
        stamps = [None if vi in unstamped else s for vi, s in enumerate(stamps or ())]
        for part in cloth_parts(obj, stamps, unstamped) if stamps else ():
            vs = {v for particle in part for v in particle}
            if not vs.isdisjoint(pinned) and not vs <= pinned:
                found |= vs & unstamped
        for vs in _connected_parts(me, off_cloth, True):
            if not vs.isdisjoint(pinned) and not vs <= pinned:
                found |= vs
    return found


def unpinned_vertices_joined_by_face(obj, nth=0):
    """Those of `vertices_on_unstamped_cloth` in a part of the user's that has no pin of its own,
    and is on the cloth only because a face joins it to the file's."""
    pinned = _pinned_vertices(obj, nth)
    return set().union(*(part for part in _connected_parts(
        obj.data, vertices_on_unstamped_cloth(obj, nth), True) if pinned.isdisjoint(part)))


def vertices_joined_with_flip_bits(me, nth):
    """The vertices that a join brought from the `nth` cloth of another model with the flip bits
    they had there. None is one that an edit added or copied to another place."""
    others, averaged = vertices_of_other_models(me), vertices_with_averaged_tags(me)
    stamps, sides, models, tags = (_point_ints(me, name) for name in (
        cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth),
        cloth_mod.nth_cloth_name("vtmb_cloth_side", nth), export_mod.MODEL_ATTR, "vtmb_orig"))
    if None in (stamps, sides, models, tags):
        return set()
    copies = {}
    for vi in others - averaged.keys():
        if stamps[vi] and sides[vi]:
            copies.setdefault((models[vi], tags[vi]), []).append(vi)
    return {vi for vs in copies.values() for vi in vs if all(
        (me.vertices[x].co - me.vertices[vs[0]].co).length <= HOME_TOL for x in vs)}


def _stamps_of_file_vertices(obj, nth):
    """Per vertex, the 1 + particle the import stamped, 0 for a vertex the cloth does not move
    or an edit added among `vertices_on_rigid_faces`, and None for another one it added. A
    vertex merged from several at one place of the file has the particle there. On a mesh without
    the file's positions, as an exported piece, a stamp stands except on a vertex a subdivision
    added, on each copy of one after the first and, where a join brought the stamps of several
    models, on those of another model. None for a mesh no import with cloth made."""
    stamps = _point_ints(obj.data, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
    tags, home = stamped_tags(obj.data), obj.get("vtmb_orig_co")
    if stamps is None or tags is None:
        return stamps
    # An added vertex has the mean of its neighbours' numbers, which names another particle.
    rigid, others = vertices_on_rigid_faces(obj.data), vertices_of_other_models(obj.data)
    if home is None:
        models = _point_ints(obj.data, export_mod.MODEL_ATTR) or [0] * len(stamps)
        if len({number for number, s in zip(models, stamps) if s}) < 2:
            others = set()
        averaged, first_at = vertices_with_averaged_tags(obj.data), {}
        others = others | {vi for vi, at in averaged.items() if at is None}
        # `tags` has -1 for each vertex a join brought.
        for vi, tag in enumerate(_point_ints(obj.data, "vtmb_orig")):
            if stamps[vi] and tag >= 0 and vi not in averaged:
                co = obj.data.vertices[vi].co
                at = first_at.setdefault((models[vi], tag), co)
                if max(abs(a - b) for a, b in zip(at, co)) > HOME_TOL:
                    others.add(vi)
        return [s if not s or vi not in others else 0 if vi in rigid else None
                for vi, s in enumerate(stamps)]
    claims = collections.Counter(tags)
    # Copies the edit moved along with their original leave none at the file's place.
    ident = identity_map(obj, obj.data) if len(claims) < len(tags) else {}
    merged = file_vertices_merged(obj, obj.data)
    not_original = {-1}.union(*merged.values())

    def is_original(v, o):
        return o not in not_original and (
            claims[o] == 1 or ident.get(o) == v.index or (o + 1) * 3 <= len(home) and max(
                abs(a - b) for a, b in zip(v.co, home[o * 3:o * 3 + 3])) <= HOME_TOL)

    # A piece can lack tags, and joining an object with tags to it leaves 0 on its own.
    raw = _point_ints(obj.data, "vtmb_orig")
    own = set(range(len(tags))) - others if others else set()
    if any(raw[vi] for vi in own):
        own = set()
    out = [s if not s or v.index in own or is_original(v, o) else 0 if v.index in rigid else None
           for v, o, s in zip(obj.data.vertices, tags, stamps)]
    in_file = obj.get(cloth_mod.nth_cloth_name(export_mod.HOME_PARTICLE_KEY, nth)) or ()
    if len(in_file) * 3 == len(home):
        for vi, js in merged.items():
            out[vi] = max(in_file[j] for j in js)
    return out


def numbers_of_file_cloths(obj, num, joined=None):
    """The `nth` of `cloth.nth_cloth_name` under which `obj` has each of the `num` cloth objects
    in row 0 of its file's model, in the file's order. A piece separated from a mesh with two
    cloths has its only one under the second's names. `joined`, where given, holds the vertices
    that a join brought from another object, and the model is that one's."""
    rigid = vertices_on_rigid_faces(obj.data)
    every = [nth for nth in range(1 + sum(a.name.startswith("vtmb_cloth_particle_")
                                          for a in obj.data.attributes))]
    for has in (lambda nth: joined is None and cloth_mod.nth_cloth_name(
                    export_mod.HOME_PARTICLE_KEY, nth) in obj,
                lambda nth: any(s and vi not in rigid and (joined is None or vi in joined)
                                for vi, s in enumerate(_point_ints(
                                    obj.data, cloth_mod.nth_cloth_name(
                                        "vtmb_cloth_particle", nth)) or ()))):
        found = [nth for nth in every if has(nth)]
        if len(found) == num:
            return found
    return list(range(num))


def numbers_of_cloths(obj):
    """The `nth` of `cloth.nth_cloth_name` of each cloth of `obj`, [0] where it has none. One made
    in Blender has pins and no vertex that the import numbered."""
    me = obj.data
    if cloth_mod.nth_cloth_name("vtmb_cloth_particle", 1) not in me.attributes:
        return [0]
    names = itertools.takewhile(me.attributes.__contains__, (
        cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth) for nth in itertools.count()))
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(me)
        layers, weights = map(bm.verts.layers.int.get, names), bm.verts.layers.deform.active
        stamps = [[v[layer] for v in bm.verts] if layer is not None else () for layer in layers]
        groups = (v[weights].keys() for v in bm.verts) if weights is not None else ()
    else:
        stamps = [_point_ints(me, name) or () for name in names]
        groups = ([g.group for g in v.groups] for v in me.vertices)
    if all(map(any, stamps)):
        return list(range(len(stamps)))
    in_groups = {index for vi, indices in enumerate(groups)
                 if not any(row[vi] for row in stamps if row) for index in indices}
    pins = [_pin_group(obj, nth) for nth in range(len(stamps))]
    return [nth for nth, row in enumerate(stamps) if any(row) or (
        pins[nth] is not None and pins[nth].index in in_groups)] or [0]


def pins_and_vertices_they_join(obj, nth, left_out=()):
    """(the pins of the `nth` cloth of `obj` that aren't in `left_out`, those and the vertices that
    edges join to them), in any mode."""
    me, pins = obj.data, _pin_group(obj, nth)
    bm = bmesh.from_edit_mesh(me) if me.is_editmode else bmesh.new()
    if not me.is_editmode:
        bm.from_mesh(me)
    weights = bm.verts.layers.deform.active
    left = [v for v in bm.verts if weights is not None and pins is not None
            and pins.index in v[weights] and v.index not in left_out]
    found = {v.index for v in left}
    pinned = set(found)
    while left:
        v = left.pop()
        for other in [e.other_vert(v) for e in v.link_edges]:
            if other.index not in found:
                found.add(other.index)
                left.append(other)
    if not me.is_editmode:
        bm.free()
    return pinned, found


def cloth_parts(obj, stamps, unstamped=()):
    """The vertices of the cloth that `stamps`, `stamped_particles`', describe: a list per part
    joined by faces, of the vertices on each particle of it. Vertices at one place share a
    particle, except one in `unstamped` with one that isn't."""
    me, att = obj.data, obj.data.attributes.get(export_mod.FACE_ATTR)
    at, parent = {}, list(range(len(me.vertices)))

    def root(i):
        while parent[i] != i:
            parent[i] = i = parent[parent[i]]
        return i

    for v, s in zip(me.vertices, stamps):
        place = v.index in unstamped, *(round(c, 4) for c in v.co)
        for key in (s, place) if s != 0 else ():
            if key is not None:
                parent[root(v.index)] = root(at.setdefault(key, v.index))
    particles = {}
    for vi, s in enumerate(stamps):
        if s != 0:
            particles.setdefault(root(vi), []).append(vi)
    is_rigid = [False] * len(me.polygons) if att is None else [x.value < 0 for x in att.data]
    for p in me.polygons:
        if not is_rigid[p.index] and all(stamps[v] != 0 for v in p.vertices):
            for v in p.vertices[1:]:
                parent[root(v)] = root(p.vertices[0])
    out = {}
    for vs in particles.values():
        out.setdefault(root(vs[0]), []).append(vs)
    return list(out.values())


def particles_of_joined_pins(obj, nth, stamps, pinned, place):
    """{vertex: its particle's stamp, or its position without one} for the vertices in `place`,
    {vertex: position}, of each pin that a join brought with the numbers of another model. An
    export in place renumbers a piece, which then lacks the stamps of the pins it shares."""
    me, first_at, out = obj.data, {}, {}
    joined = vertices_of_other_models(me) - vertices_with_averaged_tags(me).keys()
    if not stamps or not joined:
        return out
    models = _point_ints(me, export_mod.MODEL_ATTR)
    own = _point_ints(me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
    marks = _point_ints(me, cloth_mod.nth_cloth_name(export_mod.CLOTH_PIN_ATTR, nth))
    pins = pinned | {vi for vi, mark in enumerate(marks or ()) if mark}
    for vi in sorted(joined.intersection(place), key=lambda vi: (vi not in pins, vi)):
        if not stamps[vi] and own[vi]:
            at = first_at.get((models[vi], own[vi]))
            if at is None and vi in pins:
                at = first_at[models[vi], own[vi]] = place[vi]
            if at and math.dist(at, place[vi]) <= PIN_VERTEX_DISTANCE:
                out[vi] = at
    in_file = [vi for vi in sorted(pins.intersection(place)) if stamps[vi]]
    if not out or not in_file:
        return out
    tree, stamp_of = kdtree_of([place[vi] for vi in in_file]), {}
    nearest = [(at, *tree.find(place[vi])[1:]) for vi, at in out.items()]
    for d, at, stamp in sorted((d, at, stamps[in_file[i]]) for at, i, d in nearest):
        if d <= PIN_VERTEX_DISTANCE and at not in stamp_of and stamp not in stamp_of.values():
            stamp_of[at] = stamp
    return {vi: stamp_of.get(at, at) for vi, at in out.items()}


def num_pinned_particles(obj, nth, pinned, left_out=()):
    """(how many particles of the `nth` cloth its pin group's vertices `pinned` without `left_out`
    are on, how many of those have another vertex that was in the group at the import or the last
    export in place and no longer is). Vertices at one place are on one particle, and so are those
    the file has on one. Those a join brought from another model go by
    `particles_of_joined_pins`."""
    own, stamps = cloth_mod.nth_cloth_name(PIN_GROUP, nth), _stamps_of_file_vertices(obj, nth)
    # The marks say nothing of a group chosen after they were made.
    marked, group = (str(obj.get(cloth_mod.nth_cloth_name(key, nth)) or own)
                     for key in (export_mod.MARKED_GROUP_KEY, "vtmb_cloth_pin_group"))
    marks = _point_ints(obj.data, cloth_mod.nth_cloth_name(export_mod.CLOTH_PIN_ATTR, nth))
    marks = marks if marked == group else None
    taken_out = {vi for vi, mark in enumerate(marks or ()) if mark} - pinned
    vs = sorted(pinned | taken_out, key=lambda vi: not (stamps and stamps[vi]))
    places = dict(zip(vs, cloth_mod.joined_places([tuple(obj.data.vertices[vi].co)
                                                   for vi in vs])))
    joined = particles_of_joined_pins(obj, nth, stamps, pinned, places)
    particle_at, of = {}, {}
    for vi, place in places.items():
        of[vi] = particle_at.setdefault(
            place, joined.get(vi) or stamps and stamps[vi] or place)
    particles = {of[vi] for vi in pinned.difference(left_out)}
    return len(particles), len(particles & {of[vi] for vi in taken_out})


def pins_with_vertex_taken_out(objs):
    """[(object name, `num_pinned_particles`' second number over its cloths)] of those of `objs`
    that have such pins, the Cloth box on and a free particle."""
    out = []
    for obj in objs:
        num, nth = 0, 0
        while (obj.get("vtmb_cloth") and cloth_mod.nth_cloth_name(
                export_mod.CLOTH_PIN_ATTR, nth) in obj.data.attributes):
            num += num_pinned_particles(obj, nth, _pinned_vertices(obj, nth))[1]
            nth += 1
        if num and vertices_on_pinned_cloth(obj):
            out.append((obj.name, num))
    return out


def vertices_on_pinned_cloth(obj, left_out=()):
    """The vertices of each part of the imported cloths, and of those joined with them, that has
    both a pin and a free particle. `left_out` holds the numbers of cloths not to look at."""
    out, nth = set(), 0
    while True:
        stamps = stamped_particles(obj, nth)
        if stamps is None:
            return out
        pinned = _pinned_vertices(obj, nth)
        if nth not in left_out:
            out |= vertices_on_unstamped_cloth(obj, nth)
        for part in (cloth_parts(obj, stamps)
                     if pinned and any(s != 0 for s in stamps) and nth not in left_out
                     else ()):
            if len({pinned.isdisjoint(vs) for vs in part}) == 2:
                out.update(v for vs in part for v in vs)
        nth += 1


def has_cloth_with_box_off(obj):
    """Whether the mesh has a cloth an import stamped, pins included, and the Cloth box is
    unticked."""
    return not obj.get("vtmb_cloth") and bool(vertices_on_pinned_cloth(obj))


def has_pinned_part_file_lacks(obj, counts):
    """Whether a part of the imported cloth that an export wrote rigidly, for want of a pin, is
    joined to a pinned one again or has a pin, or a whole pinned cloth isn't in the file, one
    made in Blender included. Also whether vertices that an edit added are the only pins of a
    part, as on one torn off along its pins, since `mdl_build` adds no pin. `counts` is the
    number of particles of each cloth object of the file."""
    numbers = numbers_of_file_cloths(obj, len(counts))
    if (vertices_on_pinned_cloth(obj, numbers)
            or any(vertices_on_unstamped_cloth(obj, nth) for nth in numbers)):
        return True
    for nth, num in zip(numbers, counts):
        stamps, pinned = stamped_particles(obj, nth), _pinned_vertices(obj, nth)
        if not stamps or (max((s for s in stamps if s), default=0) <= num
                          and all(stamps[v] is not None for v in pinned)):
            continue
        for part in cloth_parts(obj, stamps):
            vs = [v for particle in part for v in particle]
            if any((stamps[v] or 0) > num for v in vs) and any(
                    0 < (stamps[v] or 0) <= num or v in pinned for v in vs):
                return True
            held = [v for v in vs if v in pinned]
            if held and any(stamps[v] for v in vs) and all(stamps[v] is None for v in held):
                return True
    return False


def cloth_sides(obj, nth=0):
    """What `blender_import.cloth_side_stamps` put on each vertex, or None on a mesh without it."""
    return _point_ints(obj.data, cloth_mod.nth_cloth_name("vtmb_cloth_side", nth))


def sigma_edges(obj, origins, faces, nth=0):
    """{ascending output particle pair: the sigma its Blender edge holds}, or None.

    28 of the 59 shipped row-0 objects give each group-0 spring its own sigma, and group 0
    is the face list's edge set, so a float per mesh edge is what an authored one carries.
    `origins` names the Blender vertex each output vertex came from, so a pair a seam split
    reads the edge it was split from.
    """
    me = obj.data
    att = me.attributes.get(cloth_mod.nth_cloth_name("vtmb_cloth_sigma", nth))
    if att is None or att.domain != "EDGE" or len(att.data) != len(me.edges):
        return None
    buf = [0.0] * len(me.edges)
    att.data.foreach_get("value", buf)
    at = {cloth_mod.pair(*tuple(e.vertices)): e.index for e in me.edges}
    out = {}
    for f in faces:
        for i in range(3):
            a, b = cloth_mod.pair(f[i], f[(i + 1) % 3])
            if a >= len(origins) or b >= len(origins):
                continue
            j = at.get(cloth_mod.pair(origins[a], origins[b]))
            if j is not None and buf[j] != cloth_mod.SIGMA_UNSET:
                out[(a, b)] = buf[j]
    return out


def add_cloth(d, obj, verts, faces, npin, flip=False, origins=None):
    """Generate this model's cloth object and hang it off the model's one mesh."""
    preset, sigma, slack, cscale, _g = cloth_params(obj)
    c = cloth_mod.generate([v[0] for v in verts], faces, npin,
                           pv=list(range(len(verts))), preset=preset,
                           sigma=sigma, slack=slack, scale=cscale,
                           sigma0=None if origins is None or sigma is not None
                           else sigma_edges(obj, origins, faces))
    blob = cloth_mod.pack(c)
    mr = d.bodyparts[-1].kids[-1]
    mr.extra["cloth"] = cloth_mod.region(
        blob, c.numparticles,
        cloth_mod.one_to_one(len(verts), c.numparticles, flip))
    return c, blob


def meshless_model(d, allowed):
    """Where the scene wrote no bodypart, one holding one model of no mesh, as `null.mdl`
    and 11 more shipped files carry, which asks first unless `allowed`. True when it wrote
    one.

    0 of the 4445 shipped models carry `numbodyparts` 0, and zero bodyparts reach
    `vtx_write.to_bytes` and die on `at["bodyparts"]`, which is BUGS 135.
    """
    if d.bodyparts:
        return False
    if not allowed:
        export_mod.ask("armature_owns_no_mesh", None,
                       "the armature owns no mesh. Parent a mesh to it or bind one with "
                       "an Armature modifier naming it, or tick Skeleton without mesh for "
                       "an animation-only file",
                       [("skeleton", "Write a skeleton with no mesh",
                         "The file holds one bodypart of one model with no mesh, as ticking "
                         "Skeleton without mesh does, so the game draws nothing of the "
                         "model")])
    build_mod.add_model(d, [], model="null")
    return True


def add_mesh_flexes(d, obj, bi, origins, scale=1.0, mi=0, given=()):
    """One mstudioflex_t per shape key per mesh of model `mi` it moves. (keys, records, [the
    keys written as the file's records], [the other keys written]).

    `given` is `flexes_of_other_models`'s. A key that moves each of its vertices as their
    records say is written as those, normal deltas included, and any other key is encoded
    whole. A vertex a seam split takes the key's delta on every copy. An object imported
    before `vtmb_flex_descs` asks whether to write no flexes, since some of its keys sum two
    steps.
    """
    me = obj.data
    keys = me.shape_keys
    if keys is None or len(keys.key_blocks) < 2:
        return 0, 0, [], []
    if export_mod.prestamp_flexes(obj):
        export_mod.ask("shape_keys_summed_by_old_import_without_donor", obj.name,
                       export_mod._summed_keys(obj.name),
                       [("none", "Write it with no flexes",
                         "%s is written with no flex records, so the file lacks its morphs, "
                         "and the rest as the scene has it" % obj.name)])
        return 0, 0, [], []
    copies = {}
    for k, run in enumerate(origins):
        for j, vi in enumerate(run):
            copies.setdefault(vi, []).append((k, j))
    me.calc_loop_triangles()
    blocks = list(keys.key_blocks)
    base = [tuple(v.co) for v in blocks[0].data]
    weld = export_mod._seam_weld_map(me, base)
    base_n = export_mod._vertex_normals(me, base, weld)
    names = list(obj.get("vtmb_flex_names") or [])
    descs = obj.get("vtmb_flex_descs")
    targets = obj.get("vtmb_flex_targets") or []
    meshes = d.bodyparts[bi].kids[mi].kids
    held = build_mod.flex_groups(d, bi, mi, [kids for kids, _at in given])
    of_file = {vi: (len(meshes) + i, j) for i, (_kids, at) in enumerate(given)
               for j, vi in at.items()}
    nkeys = nrec = 0
    carried, encoded = [], []
    for kb in blocks[1:]:
        co = export_mod.key_coordinates(obj, kb, base)
        moved = export_mod.moved_vertices(co, base)
        fd, t = export_mod.key_flex(kb.name, names, descs, targets)
        # A key with no stamp is one the user made, whatever its name.
        recs, total = held.get(t and (fd, build_mod.flex_target_key(t)), ((), {}))
        off = export_mod._vertices_off_sum(co, base, of_file, total, scale)
        deltas = export_mod.key_deltas(me, co, base, base_n, moved, scale, weld)
        is_unedited = bool(recs) and (
            not off or export_mod._is_written_key(recs, off, deltas, of_file))
        per_mesh = {}
        for vi, delta, ndelta in deltas:
            for k, j in () if is_unedited and vi in of_file else copies.get(vi, ()):
                per_mesh.setdefault(k, []).append((j, delta, ndelta))
        if is_unedited:
            heads = {bytes(rec.raw[:0x14]) for _k, rec in recs}
            build_mod.copy_flexes(d, bi, mi, origins, [[None] * len(run) for run in origins],
                                  emptied=given, heads=heads)
            for k in sorted(per_mesh):
                build_mod.extend_flex(d, bi, mi, k, fd, sorted(per_mesh[k]), t, heads)
            n = sum(struct.unpack_from("<i", rec.raw, 0x14)[0] & 0xFFFF
                    for mesh in meshes for rec in mesh.kids if bytes(rec.raw[:0x14]) in heads)
            if n:
                nkeys += 1
                nrec += n
                carried.append(kb.name)
            continue
        if not per_mesh:
            continue
        nkeys += 1
        encoded.append(kb.name)
        for k in sorted(per_mesh):
            recs = sorted(per_mesh[k])
            build_mod.add_flex(d, bi, mi, k, fd, recs, t)
            nrec += len(recs)
    return nkeys, nrec, carried, encoded


def eye_slots(obj, bi, mi, slots):
    """[((bodypart, model), mesh, eyeball index, object, material)] per slot the import stamped
    as an eye and the export wrote. `slots` is the material slot of each written mesh, in order."""
    moves = export_mod.slot_moves(obj)[0]
    mats = obj.data.materials
    out = []
    for slot, param in obj.get("vtmb_eye_slots") or ():
        here = int(slot) if moves is None else moves.get(int(slot))
        if here in slots:
            mat = mats[here].name if here < len(mats) and mats[here] else obj.name
            out.append(((bi, mi), slots.index(here), int(param), obj.name, mat))
    return out


def _imported_model_names(arm_obj):
    """[[model name, ...] per bodypart] of the file the armature was imported from, or None.
    An import by an older addon version stamped none, and its file is read again."""
    stamp = arm_obj.get("vtmb_bodyparts")
    if stamp is not None:
        return [[str(n) for n in row["models"]] for row in stamp]
    try:
        return [[mo.name for mo in bp.models]
                for bp in mdl_mod.Mdl(arm_obj["vtmb_source"]).bodyparts]
    except (KeyError, IndexError, OSError, TypeError, ValueError, struct.error):
        return None


def scene_bodyparts(arm_obj, mesh_objs):
    """[[(model name, object or None, number), ...] per bodypart to write]: the imported file's
    in its order, None for a model the scene has no object of, then one per other object. The
    number is the model's in that file, None for another object's.

    The engine draws one model of each bodypart, so two models of one bodypart written as two
    bodyparts would both be drawn. A copy of an imported object gets a bodypart of its own.
    Where the file's models are not known, objects of one file whose bodyparts have the same
    name share one.
    """
    claims, out = {}, []
    for obj in mesh_objs:
        if obj.get("vtmb_index") is not None:
            claims.setdefault(int(obj["vtmb_index"]), []).append(obj)
    for gi, objs in claims.items():
        claims[gi] = [o for o in objs if not export_mod.is_of_other_import(o, arm_obj)] or objs
    owner = {gi: export_mod._one_model(objs) or objs[0] for gi, objs in claims.items()}
    names = _imported_model_names(arm_obj)
    if names is not None:
        gi = 0
        for row in names:
            models = []
            for name in row:
                obj = owner.get(gi)
                # A mesh of another file moved onto this armature has that file's number.
                if obj is not None and obj.get("vtmb_model") != name:
                    obj = None
                models.append((name, obj, gi))
                gi += 1
            out.append(models)
    elif arm_obj.get("vtmb_source") is not None:
        groups = {}
        for gi, obj in sorted(owner.items()):
            key = (obj.get("vtmb_bodypart"), obj.get(export_mod.DIGEST_KEY))
            groups.setdefault(key, []).append((obj.get("vtmb_model"), obj, gi))
        out = list(groups.values())
    out = [models for models in out if any(obj is not None for _n, obj, _gi in models)]
    taken = {obj for models in out for _n, obj, _gi in models}
    return out + [[(obj.get("vtmb_model"), obj, None)] for obj in mesh_objs if obj not in taken]


def add_meshes(d, arm_obj, mesh_objs, bone_index, scale=1.0, owners=None, face=None):
    """One model per object, whose meshes are its material slots, in the bodyparts
    `scene_bodyparts` gives. A model with no mesh to write is written with none where its
    bodypart has another, so the ones after it keep their numbers.

    A bodypart is a variant selector -- the engine draws one of its models, chosen by
    `m_nBody` -- so a bodypart per material would declare that many bodygroups. 4381 of
    the 4464 shipped files carry exactly one bodypart; the material unit is the mesh.

    `face`, where given, collects `flexes` and `flex_records` from the shape keys and
    `eye_meshes` from `eye_slots`, for `scene_face` to point at its records, `old_model_names`
    as {(bodypart, model): name} of the models a renamed mesh datablock renames,
    `models_without_mesh`, the (bodypart, model) names written with none, and
    `models_by_number`, {number in the imported file: (bodypart, model)}. It gets
    `all_meshes_left_out` where an answer that says so left out the last mesh to write.
    """
    rows = [(i, *model) for i, models in enumerate(scene_bodyparts(arm_obj, mesh_objs))
            for model in models]
    bodypart_names, written, meshless = {}, set(), []
    for i, _name, obj, _number in rows:
        if obj is not None:
            bodypart_names.setdefault(i, obj.get("vtmb_bodypart") or obj.name)

    def add_model(i, model, meshes, number):
        """The (bodypart, model) index in `d` of `model`, of bodypart `i` of `rows`."""
        bi = build_mod.add_model(d, meshes, bodypart_names[i], model, i not in written)
        written.add(i)
        mi = len(d.bodyparts[bi].kids) - 1
        if number is not None and face is not None:
            face["models_by_number"][number] = bi, mi
        return bi, mi

    def add_meshless(i):
        for model, number in meshless:
            add_model(i, model, [], number)
            if model and face is not None:
                face.setdefault("models_without_mesh", []).append((bodypart_names[i], model))
        meshless.clear()

    slot_of = {}
    total_unskinned = total_kept = 0
    crowded, cloths, stray, seams = [], [], [], []
    for at, (part, stamped_name, obj, number) in enumerate(rows):
        if at and rows[at - 1][0] != part:
            if rows[at - 1][0] in written:
                add_meshless(rows[at - 1][0])
            meshless.clear()
        if obj is None:
            meshless.append((stamped_name, number))
            continue
        is_only = not d.bodyparts and not any(o is not None and o.data.polygons
                                              for _i, _n, o, _gi in rows[at + 1:])
        left_out = False
        if not obj.data.polygons:
            export_mod.ask("mesh_without_faces", obj.name, "%s has no faces" % obj.name,
                           [_leave_mesh_out_choice(obj, is_only)])
            left_out = True
        elif export_mod.uv_layer_of(obj)[0] is None:
            left_out = export_mod.ask(
                "mesh_without_uv_layer", obj.name, "%s has no UV layer" % obj.name,
                [_leave_mesh_out_choice(obj, is_only), zero_uvs_choice(obj)]) == "leave"
        if left_out:
            if is_only and face is not None:
                face["all_meshes_left_out"] = True
            meshless.append((stamped_name, number))
            continue
        split, num_past_limit = split_within_vertex_limit(
            obj, bone_index, scale, is_handedness_split=True, missing_uv=(0.0, 0.0))
        runs, unskinned, kept, _why, _edits, origins = split
        if num_past_limit and face is not None:
            face.setdefault("normals_past_limit", []).append((obj.name, num_past_limit))
        total_unskinned += unskinned
        total_kept += kept
        over = export_mod.crowded_vertices(obj, bone_index)
        if over:
            crowded.append((obj.name, over))
        odd = export_mod.stray_groups(obj, bone_index)
        if odd:
            stray.append((obj.name, odd))
        mats = obj.data.materials
        meshes = []
        for slot, verts, faces in runs:
            name = mats[slot].name if slot < len(mats) and mats[slot] else obj.name
            if name not in slot_of:
                slot_of[name] = build_mod.add_material(d, name)
            meshes.append((slot_of[name], verts, faces))
        cloth = cloth_params(obj)
        is_stamped = obj.data.attributes.get("vtmb_cloth_particle") is not None
        # Only an import stamps the flips, bar the export that generated the cloth.
        if (cloth is not None and len(meshes) != 1 and not is_stamped
                and obj.data.attributes.get("vtmb_cloth_flip") is not None
                and not obj.get("vtmb_cloth_generated")
                and export_mod.ask(
                    "cloth_with_several_materials", obj.name,
                    "%s uses %d materials and was imported with cloth by an older version of "
                    "the addon, which did not record which vertices the cloth moves. Importing "
                    "the model again records them" % (obj.name, len(meshes)),
                    [_ordinary_mesh_choice(obj),
                     ("connected", "Write every part joined to a pin as cloth",
                      "every face of %s that other faces join to a pinned vertex is written as "
                      "cloth, which on a character can be the whole body, and the rest as the "
                      "scene has it" % obj.name)]) == "ordinary"):
            cloth = None
        has_shared_particles = cloth is not None and (len(meshes) != 1 or is_stamped)
        if cloth is not None and not has_shared_particles:
            pinned = pin_first(obj, meshes[0][1], meshes[0][2], cloth[4], scale)
            if pinned is None:
                cloth = None
        # Only a bump map shows the split, and no shipped cloth mesh carries one.
        if cloth is None or has_shared_particles:
            copies = 0
            for k, (mi, verts, faces) in enumerate(meshes):
                verts, faces, src = build_mod.split_handedness(verts, faces)
                meshes[k] = (mi, verts, faces)
                origins[k].extend(origins[k][i] for i in src)
                copies += len(src)
            if copies:
                seams.append((obj.name, copies))
        if cloth is not None and not has_shared_particles:
            slot = meshes[0][0]
            cverts, cfaces, npin, order = pinned
            corig = [origins[0][o] for o in order]
            cflip = flip_flags(obj, corig)
            meshes = [(slot, cverts, cfaces)]
        if meshes:
            old_name = obj.get("vtmb_model") or obj.name + ".smd"
            new_name = export_mod.renamed_model(obj, mesh_objs)
            model = (export_mod.model_name_in_file_letters(old_name) if new_name is None
                     else export_mod._model_name_within_field(new_name))
            nv = sum(len(v) for _m, v, _f in meshes)
            # Asked before the flexes, since add_flex stops first on a mesh past 32767 vertices.
            empty = nv > build_mod.MAXSTUDIOVERTS
            if empty:
                export_mod.ask_to_empty_model(model, nv)
            add_meshless(part)
            bi, mi = add_model(part, model, [] if empty else meshes, number)
            if owners is not None:
                owners.append((bi, mi, obj))
            if model != old_name and face is not None:
                face["old_model_names"][bi, mi] = old_name
            if empty:
                if face is not None:
                    face["emptied_models"].add((bi, mi))
                continue
            if face is not None:
                nk, nr, *_ = add_mesh_flexes(d, obj, bi, origins if cloth is None
                                             or has_shared_particles else [corig], scale, mi)
                face["flexes"] += nk
                face["flex_records"] += nr
                face["eye_meshes"] += eye_slots(obj, bi, mi, [s for s, _v, _f in runs])
            if has_shared_particles:
                got = export_mod.author_cloth(d, bi, mi, obj, origins,
                                              [faces for _m, _v, faces in meshes], scale)
                if got is not None:
                    cloths.append((obj.name, got["pinned"], got["particles"], got["rigid"]))
                    if face is not None:
                        for key in ("ignored_pins", "joined_by_face"):
                            face.setdefault(key, []).append((obj.name, got[key]))
                        face.setdefault("joined_garments", []).extend(
                            (obj.name, *row) for row in export_mod.garments_with_other_settings(
                                obj, got["models"]))
            elif cloth is not None:
                places = set(cloth_mod.joined_places([tuple(v[0]) for v in cverts]))
                # A pin beside no free particle is unbound on all 1496 shipped ones.
                moved = set(p for f in cfaces if max(f) >= npin for p in f)
                reached = cloth_mod.bfs(cloth_mod.adjacency(cloth_mod.tri_edges(cfaces),
                                                            len(cverts)), range(npin))
                rings = [reached.get(p, 0) for p in range(len(cverts))]
                # `add_cloth` can't share a particle between a seam's copies, leave a vertex
                # unbound or order the particles by distance from the pins.
                if (len(places) < len(cverts) or len(reached) < len(cverts)
                        or rings != sorted(rings) or len(moved) < len(cverts)):
                    got = export_mod.author_cloth(d, bi, mi, obj, [corig], [cfaces], scale)
                    if got is not None:
                        cloths.append((obj.name, got["pinned"], got["particles"],
                                       got["rigid"]))
                else:
                    add_cloth(d, obj, cverts, cfaces, npin, cflip, corig)
                    cloths.append((obj.name, npin, len(cverts), 0))
    if rows and rows[-1][0] in written:
        add_meshless(rows[-1][0])
    return list(d.faces), total_unskinned, total_kept, crowded, cloths, stray, seams


def _leave_mesh_out_choice(obj, is_only=False):
    if is_only:
        return ("leave", "Leave it out",
                "%s is not written, and no other mesh is left to write. The file holds one "
                "bodypart of one model with no mesh, as ticking Skeleton without mesh does, so "
                "the game draws nothing of the model" % obj.name)
    return ("leave", "Leave it out",
            "%s is not written, and the rest is written as the scene has it" % obj.name)


def zero_uvs_choice(obj, has_uvs_ticked=True):
    if not has_uvs_ticked:
        return ("zero", "Write it with new UVs at 0, 0",
                "%s is written whole. A vertex of the file keeps the file's UV, or gets 0, 0 "
                "where the file's vertex numbering is lost, as each new vertex does. The rest "
                "is written as the scene has it" % obj.name)
    return ("zero", "Write it with every UV at 0, 0",
            "%s is written whole, each corner of its faces at the image's bottom left corner, "
            "so the game draws it in one color of its texture, and the rest as the scene has "
            "it" % obj.name)


def _ordinary_mesh_choice(obj):
    return ("ordinary", "Write it as an ordinary mesh",
            "%s is written as a mesh with no cloth, as unticking its Cloth box would, and "
            "the rest as the scene has it" % obj.name)


_ARM = ("upperarm", "forearm", "hand", "finger", "thumb")
_LEG = ("thigh", "calf", "foot", "toe")


def _hitgroup_of(name):
    """The hit group a bone falls in: 1 head, 2 chest, 3 stomach, 4/5 arms, 6/7 legs, 0
    generic. Not derivable from a file, so this is the corpus convention over 14333
    shipped boxes -- pelvis 0 on 372 of 372, bare Spine 3 on 512 of 514, Spine1 2 on 501
    of 508, neck and head 1, the limbs 4/5 and 6/7 on 98.9%. A `vtmb_hitgroup` on the
    pose bone wins over it."""
    n = " %s " % name.lower().replace("_", " ")
    if "pelvis" in n:
        return 0
    if "head" in n or "neck" in n or "jaw" in n:
        return 1
    right = " r " in n or "right" in n
    if any(k in n for k in _ARM):
        return 5 if right else 4
    if any(k in n for k in _LEG):
        return 7 if right else 6
    if "spine" in n:
        return 2 if n.rstrip()[-1].isdigit() else 3
    if "clavicle" in n:
        return 2
    return 0


def _hitgroup_prop(arm_obj, bname):
    """The explicit hit group stamped on a bone, or None to let the name decide.

    `Bone` and `PoseBone` are separate ID-property containers, so which one is read
    decides whether a stamp reaches the file at all. Every other `vtmb_*` bone key lives
    on the pose bone -- the flags, the scales, the rotation limit, the rest matrix and the
    seven spring fields -- and that is where `blender_templates.apply_skeleton` writes
    this one too.
    """
    pb = arm_obj.pose.bones.get(bname)
    return None if pb is None else pb.get("vtmb_hitgroup")


def _imported_name(arm_obj, bname):
    """The name bone `bname` was imported by, whatever it has been called since."""
    pb = arm_obj.pose.bones.get(bname)
    if pb is None:
        return bname
    return str([*(pb.get("vtmb_bone_names_earlier") or ()),
                pb.get("vtmb_bone_name") or bname][0])


def fit_hitboxes(d, mesh_objs, bone_index, arm_obj, scale=1.0, floor=0.05,
                 name="default"):
    """One box per bone that owns geometry, in that bone's own space. Returns the count.

    A vertex counts for every bone binding it at `floor` or more, so a joint's box covers
    the flesh on both sides of it. At 0.50 only 3 of `security_guard`'s 20 shipped boxes
    come out enclosed and at 0.05 it is 18, the two others being a degenerate pair Troika
    shipped on `Bip01 Spine2` (item 41). The bindings are the ones being written, not the
    raw vertex groups, so the box cannot enclose flesh the file does not give that bone.
    """
    inv = [[list(f[0:4]), list(f[4:8]), list(f[8:12])]
           for f in (struct.unpack_from("<12f", r.raw, 0x58) for r in d.bones)]
    lo, hi = {}, {}
    for obj in mesh_objs:
        parent = export_mod.parent_bone_index(obj, bone_index)
        near = export_mod.stray_bindings(obj, bone_index)[1]
        for v in obj.data.vertices:
            p = (v.co[0] / scale, v.co[1] / scale, v.co[2] / scale)
            for bi, w in _skin(v, obj.vertex_groups, bone_index, near.get(v.index, parent)):
                if w < floor:
                    continue
                m = inv[bi]
                q = [m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3]
                     for r in range(3)]
                if bi not in lo:
                    lo[bi], hi[bi] = list(q), list(q)
                    continue
                for c in range(3):
                    lo[bi][c] = min(lo[bi][c], q[c])
                    hi[bi][c] = max(hi[bi][c], q[c])
    boxes = []
    for bi in sorted(lo):
        bname = d.bones[bi].name or ""
        g = _hitgroup_prop(arm_obj, bname)
        if g is None:
            g = _hitgroup_of(_imported_name(arm_obj, bname))
        boxes.append((bi, int(g), tuple(lo[bi]), tuple(hi[bi])))
    if boxes:
        build_mod.add_hitbox(d, boxes, name)
    return len(boxes)


class _FileBones(object):
    """The import's file as `blender_export.record_space` reads it for a deleted bone.
    `survivors` is `stash_bones`, `gone` {deleted bone: its parent} and `gone_rests` {deleted
    bone: its rest there, a 3x4}, all by the file's names. `springs` is each spring bone
    chain as (its start bone, `blender_export.spring_record_keys`). `unread` is why the file
    could not be read, "" where it was. `deleted_names` and `deleted_unnamed` are what
    `blender_export.deleted_bone_names` answers."""

    def __init__(self, arm_obj, bone_index):
        self.survivors = stash_bones(arm_obj, bone_index)
        self.gone, self.gone_rests, self.springs, self.unread = {}, {}, [], ""
        source = str(arm_obj.get("vtmb_source") or "")
        try:
            m = mdl_mod.Mdl(source) if source else None
        except (OSError, ValueError, struct.error) as exc:
            self.unread = "%s: %s" % (source, getattr(exc, "reason", exc))
            m = None
        bones = m.bones if m is not None else []
        if m is not None:
            # An export from another donor over the import leaves the stamps as they were.
            stamps = export_mod.imported_bone_names(m, arm_obj)
            for b in bones:
                b.name = stamps[b.name] or b.name
        # A bone renamed to what the file calls another, deleted one is not that one.
        in_file, claims = {b.name for b in bones}, export_mod._stash_claims(arm_obj)
        for was in in_file & set(claims):
            for name in set(claims[was]) & in_file - set(claims):
                self.survivors.pop(name)
        if m is not None:
            self.springs = [(bones[s.bone].name, export_mod.spring_record_keys(m, s))
                            for s in m.springbones]
        for b in bones:
            if b.name not in self.survivors:
                self.gone[b.name] = bones[b.parent].name if b.parent >= 0 else None
                self.gone_rests[b.name] = mdl_mod.mat_from_quat_pos(b.quat, b.pos)
        self.deleted_names, self.deleted_unnamed = export_mod.deleted_bone_names(
            m, arm_obj, self.gone)
        self.file = m

    def settled(self, obj, values, bone):
        """`values` of the empty `obj` on the written `bone`, or its imported record's where
        that holds them but for the rounding of an object's matrix. An empty an export in
        place moved to another bone would otherwise write other bytes the next time."""
        rec = export_mod.imported_record(self.file, obj) if self.file is not None else None
        if (rec is None or self.survivors.get(rec[0]) != bone or len(rec[1]) != len(values)
                or any(abs(a - b) > max(export_mod.DIR_EPS, export_mod.ACC_EPS * abs(b))
                       for a, b in zip(values, rec[1]))):
            return tuple(values)
        return rec[1]

    def passed_to(self, name):
        """(the first bone above the deleted `name` that is written, by the file's name, its
        index, the 3x4 from `name`'s space to its), or None."""
        name = self.deleted_names.get(name, name)
        if name not in self.gone:
            return None
        top, at = export_mod._passed_to(self, self.survivors, name)
        return None if top is None else (top, self.survivors[top], at)

    def skin_index(self, bone_index):
        """The `BoneIndices` of `bone_index` and the deleted bones."""
        left = export_mod.bones_left_for_deleted(self, self.survivors)
        out = export_mod.BoneIndices(
            {name: self.survivors[was] for name, was in left.items()}, **bone_index)
        out.deleted = frozenset(set(left) - set(bone_index))
        return out


def follow_written_file(d, arm_obj, scale):
    """After an export over the armature's own file, what the scene keeps from that file set
    to what was just written, as the donor export does."""
    claimed = export_mod._stash_claims(arm_obj)
    names = {}
    for name, k in d.file_bones.survivors.items():
        names.setdefault(k, name)
    m = types.SimpleNamespace(
        bones=[types.SimpleNamespace(name=names.get(k, b.name))
               for k, b in enumerate(d.bones)],
        added={n for n in names.values() if n not in claimed}, gone=d.file_bones.gone)
    d.volume_centres.place_unstamped()
    export_mod.follow_deleted_bones(d.file_bones, arm_obj, scale, {
        name: d.bones[k].name for name, k in d.file_bones.survivors.items()})
    export_mod.restamp_bones(d, m, arm_obj, d.springs_written, False)


def restamp_volume_models(d, arm_obj, face):
    """Each cloth volume left out because its mesh was not written names that mesh object, or
    none where it is deleted: the mesh's number is another model's in the file written, or that
    of `null`. A volume written with an imported mesh has the mesh's number again."""
    key = export_mod.VOLUME_MESH_KEY
    written = {obj for _bi, _mi, obj in face["owners"] if obj.get("vtmb_index") is not None}
    for vol in arm_obj.children_recursive:
        if vol.get(key) in written:
            vol["vtmb_cloth_volume_model"] = vol[key]["vtmb_index"]
            del vol[key]
    numbered = export_mod.volume_model_meshes(arm_obj)[0]
    for vol in d.volumes_left_out:
        if key not in vol:
            vol[key] = numbered.get(vol["vtmb_cloth_volume_model"])


def renumber_models(d, arm_obj, face):
    """Each mesh object and cloth volume given the number its model has in the file written, and
    `vtmb_bodyparts` that file's names. A mesh of the armature's import that was not written gets
    its model's too, or a number past the file's models where the file has not got that one."""
    from . import blender_import, blender_panel
    starts = [0, *itertools.accumulate(len(bp.kids) for bp in d.bodyparts)]
    import_id = arm_obj.get(blender_import.IMPORT)
    own_numbers = {old: starts[bi] + mi for old, (bi, mi) in face["models_by_number"].items()}
    numbers, volume_numbers, volume_meshes = {}, {}, {}
    for bi, mi, obj in face["owners"]:
        if obj.get("vtmb_index") is None:
            continue
        old, numbers[obj] = int(obj["vtmb_index"]), starts[bi] + mi
        # `add_cloth_volumes` puts a volume on the first mesh that has its number.
        volume_numbers.setdefault(old, numbers[obj])
        volume_meshes.setdefault(old, obj)
        if not export_mod.is_of_other_import(obj, arm_obj):
            own_numbers.setdefault(old, numbers[obj])
    for obj in bpy.data.objects:
        if (obj.type == "MESH" and obj not in numbers and obj.get("vtmb_index") is not None
                and import_id is not None and obj.get(blender_import.IMPORT) == import_id
                and blender_panel.owning_armature(obj) in (arm_obj, None)):
            numbers[obj] = own_numbers.setdefault(int(obj["vtmb_index"]),
                                                  starts[-1] + len(own_numbers))
    volumes = [o for o in arm_obj.children_recursive if export_mod.VOLUME_MESH_KEY not in o
               and o.get("vtmb_cloth_volume_model") in volume_numbers]
    vertices = {o: export_mod.numbered_vertices(o.data) for o in numbers} if volumes else {}
    of_mesh = {old: min(vertices[mesh].difference(*(x for o, x in vertices.items() if o != mesh)),
                        default=None)
               for old, mesh in volume_meshes.items() if volumes}
    for vol in volumes:
        old = vol["vtmb_cloth_volume_model"]
        vol["vtmb_cloth_volume_model"] = volume_numbers[old]
        vol.pop(export_mod.VOLUME_VERTEX_KEY, None)
        if of_mesh[old] is not None:
            vol[export_mod.VOLUME_VERTEX_KEY] = of_mesh[old]
    for obj, number in numbers.items():
        obj["vtmb_index"] = number
    if arm_obj.get("vtmb_bodyparts") is not None:
        arm_obj["vtmb_bodyparts"] = [
            {"name": bp.name, "models": [_model_name(x) for x in bp.kids]} for bp in d.bodyparts]


def restamp_models_and_eyeballs(d, arm_obj, face):
    """Each eyeball empty and `vtmb_eye_slots` entry given the index and the model name its
    record has in the file written, and each renamed model its name now. An entry whose
    eyeball is gone was answered to draw as an ordinary mesh, and goes."""
    eyes, extra = export_mod.eyeball_objects(arm_obj), {x[0] for x in face["eye_empties"]}
    moved = face["eyes_moved"]
    for bi, mi, obj in face["owners"]:
        now = _model_name(d.bodyparts[bi].kids[mi])
        was = face["old_model_names"].get((bi, mi), now)
        at = dict(face["eye_at"].get((bi, mi), {}))
        added = eyes.get("", []) if (bi, mi) == (0, 0) else []
        # `scene_face` gives the eyeballs to the first model that had the name.
        mine = [o for o in eyes.pop(was, []) if o.name not in moved]
        mine += [bpy.data.objects[name] for name, key in moved.items() if key == (bi, mi)]
        for empty in mine + [o for o in added if o.name not in extra]:
            i = int(empty["vtmb_eyeball"])
            empty["vtmb_eyeball"] = at.setdefault(i, len(at))
            empty["vtmb_eyeball_model"] = now
        slots = [[int(s), at[int(i)]] for s, i in obj.get("vtmb_eye_slots") or ()
                 if int(i) in at]
        if slots:
            obj["vtmb_eye_slots"] = slots
        else:
            obj.pop("vtmb_eye_slots", None)
        if now == was:
            continue
        me = export_mod._scene_mesh(obj)
        me["vtmb_model_name"], me["vtmb_model_label"] = now, me.name
        obj["vtmb_model"] = now


def restamp_actions(d, arm_obj, path, data):
    """Each action of the armature's own file given the index and the name its animation has
    in `data`, the file written to `path`, one made in the scene included, and the sequence
    stash set to its sequences. Of those the file has not got, only one added in the scene
    whose action is still there stays in the stash, as after a donor export."""
    from . import blender_import
    renamed = {}
    for (was, _i), a in sorted(
            export_mod.imported_anims_written(arm_obj, d.actions_written).items()):
        renamed.setdefault(was, []).append(d.anims[a].name)
    export_mod.rename_anims_in_copies(arm_obj, renamed)
    arm_obj[export_mod.OTHER_FILES_ANIMS_KEY] = [
        {"anim": d.anims[a].name, "action": act} for act, a in d.actions_written
        if act.get("vtmb_source") and not export_mod.same_file(act["vtmb_source"], path)]
    for act, a in d.actions_written:
        if not act.get("vtmb_source"):
            act["vtmb_source"] = path
            if arm_obj.get(blender_import.IMPORT):
                act[blender_import.IMPORT] = arm_obj[blender_import.IMPORT]
            # Its movement blocks were fitted from its keys, and are again at the next export.
            if (d.anims[a].extra["movements"]
                    and act.get(export_mod.MODE_ATTR, "keep") == "keep"):
                act[export_mod.MODE_ATTR] = "extract"
        if export_mod.same_file(act.get("vtmb_source"), path):
            act["vtmb_anim_index"], act["vtmb_anim_name"] = a, d.anims[a].name
            export_mod.stamp_own_uid(act)
    m = mdl_mod.Mdl(path, data)
    export_mod.stash_sequences(arm_obj, m, d.seq_srcs, [
        s.to_dict() for s in arm_obj.get("vtmb_sequences") or ()
        if s.get("new") and s["src"] not in d.seq_srcs and s.get("action", s) is not None])


def _written_bone(d, bone_index, name):
    """The written index of the bone a record on `name` goes to: its own, or the one a
    deleted bone's records pass to. None where there is neither."""
    if name in bone_index:
        return bone_index[name]
    file_bones = getattr(d, "file_bones", None)
    got = file_bones.passed_to(name) if file_bones is not None else None
    return None if got is None else got[1]


def _stashed_bone_index(d, arm_obj, bone_index, name, stamp, record_bone):
    """(the written index of the bone `blender_export.stashed_bone` finds, or None, the 3x4 to
    that bone's space where a deleted bone's record passed to it, else None, the name of the
    bone found)."""
    pb, was = export_mod.stashed_bone(arm_obj, name, stamp, record_bone)
    if pb is not None:
        return bone_index.get(pb.name), None, pb.name
    file_bones = getattr(d, "file_bones", None)
    left = file_bones.survivors if file_bones is not None else stash_bones(arm_obj, bone_index)
    if was in left:
        return left[was], None, was
    got = file_bones.passed_to(was) if file_bones is not None else None
    return (None, None, was) if got is None else (got[1], got[2], was)


def _unwritten_text(d, arm_obj, name):
    """Why `_written_bone` has none for the bone `name`, to follow "is on "."""
    if not name or name in arm_obj.data.bones:
        return "bone %r, which is not being written" % (name or "<none>")
    file_bones = getattr(d, "file_bones", None)
    if file_bones is None:
        return "bone %r, which the armature has not got" % name
    if file_bones.deleted_names.get(name, name) in file_bones.gone:
        why = "and so was every bone above it that could take its records"
    elif file_bones.unread:
        why = "and its place is only in the imported file, which cannot be read (%s)" % (
            file_bones.unread)
    else:
        return ("bone %r, which is not being written: neither the armature nor the imported "
                "file has a bone of that name.%s"
                % (name, export_mod.renamed_and_deleted_text(file_bones))).rstrip(".")
    return "bone %r, which was deleted in the scene, %s" % (name, why)


def scene_hitboxes(d, arm_obj, bone_index, scale=1.0):
    """Every hitbox set and box the scene carries, verbatim. Returns (boxes, sets).

    The scene's boxes are the model's, so nothing here refits and nothing merges with a
    refit: `build` runs `fit_hitboxes` only where this returns no set at all.  A set empty
    with no box under it is still a set -- 358 of the 4445 shipped models carry exactly
    that -- so the ordinals come from `set(boxes) | set(names)` and not from the boxes.
    Set names are the scene's, `default` being what 4444 of 4445 shipped models call theirs
    and `mingxiao.mdl` the one with seven.

    A box on a deleted bone passes to the bone above it as `mdl_build.remove_bone` has it,
    and `d.boxes_grown` names each that takes more room there, `(name, bone, times the
    volume)`. A bone neither written nor passed on is asked about by name, the rule
    `add_attachments` already follows, because silently dropping a box the user placed is the
    narrowing this replaces.
    """
    _attach, boxes, names = export_mod.accessory_objects(arm_obj)
    file_bones = getattr(d, "file_bones", None)
    d.boxes_grown = []
    ords = sorted(set(boxes) | set(names))
    nbox, written = 0, []
    for k in ords:
        recs = []
        written.append((k, []))
        for obj in boxes.get(k, ()):
            want = obj.parent_bone if obj.parent_type == "BONE" else ""
            bone = _written_bone(d, bone_index, want)
            if bone is None:
                export_mod.ask("accessory_bone_not_written", obj.name,
                               "hitbox %r is on %s"
                               % (obj.name, _unwritten_text(d, arm_obj, want)),
                               [_leave_out_choice(obj)])
                continue
            lo, hi = export_mod.hitbox_extent(obj, scale, file_bones)
            if want not in bone_index:
                local = export_mod.bone_space(obj)
                was = math.prod(2.0 * local.col[c].to_3d().length / scale for c in range(3))
                times = math.prod(b - a for a, b in zip(lo, hi)) / (was or 1.0)
                if times > 1.001:
                    d.boxes_grown.append((obj.name, want, times))
            if file_bones is not None:
                box = file_bones.settled(obj, tuple(lo) + tuple(hi), bone)
                lo, hi = box[:3], box[3:]
            recs.append((bone, int(obj.get("vtmb_hitbox_group") or 0), lo, hi))
            written[-1][1].append(obj)
        build_mod.add_hitbox(d, recs, names.get(k, "default"))
        nbox += len(recs)
    d.hitboxsets_written = written
    return nbox, len(ords)


def _leave_out_choice(obj):
    return ("leave", "Leave it out", "%s is left out of the file, and the rest is written as "
            "the scene has it" % obj.name)


def add_cloth_volumes(d, arm_obj, owners, bone_index, scale=1.0):
    """Every cloth capsule and sphere empty, on the model its object came from. Returns
    (records, volumes left out because this export writes no model of theirs, capsules with
    their ends on two bones as `apply_cloth_volumes` names them). In a scene with no
    imported object, a volume's model number is the written file's.

    Where one lands decides nothing the engine does: the gather at 0x2c014a00 collects the
    selected submodel of every bodypart into one list.
    """
    at = {}
    models = [mr for bp in d.bodyparts for mr in bp.kids]
    written = [(sum(len(bp.kids) for bp in d.bodyparts[:bi]) + mi, obj)
               for bi, mi, obj in owners]
    for gi, obj in written:
        if obj.get("vtmb_index") is not None:
            at.setdefault(int(obj["vtmb_index"]), gi)
    if not at:
        at = {gi: gi for gi, _obj in written}
    past = 1 + max([int(o.get("vtmb_cloth_volume_model") or 0)
                    for o in arm_obj.children_recursive] + list(at), default=0)
    unnumbered = {obj.name: past + gi for gi, obj in written if obj.get("vtmb_index") is None}
    at.update((n, n - past) for n in unnumbered.values())
    caps, sphs = export_mod.cloth_volume_objects(arm_obj, {
        obj.name: unnumbered.get(obj.name, obj.get("vtmb_index")) for _gi, obj in written},
        deleted=export_mod.volume_model_meshes(arm_obj)[1] - set(at))
    export_mod.ask_to_leave_out_volumes(caps, sphs, at.__contains__,
                                        ", which this export does not write")

    def bone(obj, what):
        """The written index of the empty's bone, or None where the user answered to leave
        `what`, the volume it belongs to, out."""
        want = obj.parent_bone if obj.parent_type == "BONE" else ""
        got = _written_bone(d, bone_index, want)
        if got is None:
            export_mod.ask("cloth_volume_bone_not_written", obj.name,
                           "cloth volume %r is on %s"
                           % (obj.name, _unwritten_text(d, arm_obj, want)),
                           [("leave", "Leave it out",
                             "%s is left out of the file, and the rest is written as the "
                             "scene has it" % what)])
        return got

    names = {}
    for name, k in d.file_bones.survivors.items():
        names.setdefault(k, name)
    d.volume_centres = export_mod.VolumeCentres(
        d, d.file_bones, d.file_bones.file, names, scale, d.file_bones.unread)
    centre = d.volume_centres.centre
    left = sum(k[0] not in at for k in list(caps) + list(sphs))
    d.volumes_left_out = [o for k, ends in caps.items() if k[0] not in at for o in ends.values()]
    d.volumes_left_out += [o for k, o in sphs.items() if k[0] not in at]
    blobs, n, two = {}, 0, []
    ordinals = collections.defaultdict(list)
    for key in sorted(k for k in caps if k[0] in at):
        ends = caps[key]
        if set(ends) != {0, 1}:
            export_mod._capsule_end_gone(ends, key[0], key[1], donor=False)
            continue
        ends = (ends[0], ends[1])
        what = "cloth capsule %d on model %d, both ends," % (key[1], key[0])
        b0 = bone(ends[0], what)
        b1 = None if b0 is None else bone(ends[1], what)
        if b1 is None:
            continue
        radius = export_mod._capsule_radius(ends, key[0], key[1], scale, donor=False)
        if radius is None:
            continue
        if b0 != b1:
            two.append((key[0], key[1], ends[0].parent_bone, ends[1].parent_bone))
        rec = struct.pack("<2i7f", b0, b1, radius, *centre(ends[0], b0), *centre(ends[1], b1))
        blobs.setdefault((at[key[0]], "clothcollide"), []).append(rec)
        ordinals[key[0], "vtmb_cloth_capsule"].append(key[1])
        n += 1
    for key in sorted(k for k in sphs if k[0] in at):
        obj = sphs[key]
        b = bone(obj, obj.name)
        if b is None:
            continue
        radius = export_mod.cloth_volume_radius(obj, scale, donor=False)
        if radius is None:
            continue
        rec = struct.pack("<if3f", b, radius, *centre(obj, b))
        blobs.setdefault((at[key[0]], "clothsphere"), []).append(rec)
        ordinals[key[0], "vtmb_cloth_sphere"].append(key[1])
        n += 1
    for (gi, k), recs in blobs.items():
        models[gi].extra[k] = b"".join(recs)
    d.volumes_written = [(*row, ks) for row, ks in ordinals.items()]
    return n, left, two


def add_attachments(d, arm_obj, bone_index, scale=1.0):
    """Every attachment empty in the scene, on the bone it is parented to. Returns the count.

    One on a deleted bone passes to the bone above it, where it was. Silently skipping one
    whose bone the authored skeleton does not carry would lose a mount point the user placed,
    so any other unresolvable bone is asked about.
    """
    written = d.attachments_written = []
    for obj in export_mod.accessory_objects(arm_obj)[0]:
        want = obj.parent_bone if obj.parent_type == "BONE" else ""
        bone = _written_bone(d, bone_index, want)
        if bone is None:
            export_mod.ask("accessory_bone_not_written", obj.name,
                           "attachment %r is on %s"
                           % (obj.name, _unwritten_text(d, arm_obj, want)),
                           [_leave_out_choice(obj)])
            continue
        local = export_mod.record_space(obj, getattr(d, "file_bones", None), scale)
        flat = [local[r][c] / (scale if c == 3 else 1.0) for r in range(3) for c in range(4)]
        if getattr(d, "file_bones", None) is not None:
            flat = d.file_bones.settled(obj, flat, bone)
        rows = [flat[0:4], flat[4:8], flat[8:12]]
        build_mod.add_attachment(d, str(obj.get("vtmb_attachment") or obj.name),
                                 bone, rows,
                                 int(obj.get("vtmb_attachment_type") or 0))
        written.append(obj)
    return len(written)


def _model_name(mr):
    return bytes(mr.raw[:128]).split(b"\0")[0].decode("latin1")


def eyes_on_other_objects(arm_obj, eye_meshes, models):
    """{eyeball empty's name: (bodypart, model)} for each whose model draws the eye no more and
    one other object from that model does, as after its faces were separated. `models` is
    {name: (bodypart, model)}."""
    drawn, out = {}, {}
    for key, _k, i, name, _mat in eye_meshes:
        was = str(bpy.data.objects[name].get("vtmb_model") or "")
        drawn.setdefault((was, i), set()).add(key)
    for model, objs in export_mod.eyeball_objects(arm_obj).items():
        for obj in objs if model else ():
            keys = drawn.get((model, int(obj["vtmb_eyeball"])), ())
            if len(keys) == 1 and models.get(model) not in keys:
                out[obj.name], = keys
    return out


def scene_face(d, arm_obj, eye_meshes, bone_index, scale=1.0, emptied_models=(),
               old_model_names=None):
    """The eyeball records and the mouth, written from the scene onto the models written.
    No eyeball goes onto one of `emptied_models`, which have no vertex. The empties name a
    model in `old_model_names` as that has it.

    Answers `apply_face`'s keys, its `eye_empties` naming an empty no record took -- a
    copy sharing an index, or one whose model is not written -- plus `eyeballs`, `mouth`,
    and `unmeshed`, the (model, record) no mesh is the eye of, which walkie_talki1 and
    sabbat_hand ship. Records go in index order, the first empty by name taking an index;
    a record's written position is what an eye mesh's `materialparam` names.
    """
    out = {"changed": 0, "materials": [], "radius_keys": [], "lid_targets": [],
           "eye_empties": [], "eye_records": [], "lid_past_radius": [],
           "eyeballs": 0, "unmeshed": [], "mouth": 0,
           "model": getattr(d, "file_bones", None)}
    models = {}
    for bi, bp in enumerate(d.bodyparts):
        for mi, mr in enumerate(bp.kids):
            models.setdefault((old_model_names or {}).get((bi, mi), _model_name(mr)), (bi, mi))
    moved = out["eyes_moved"] = eyes_on_other_objects(arm_obj, eye_meshes, models)
    per = {}
    for model, objs in export_mod.eyeball_objects(arm_obj).items():
        for o in objs:
            key = moved.get(o.name, models.get(model) if model else (0, 0))
            if key is None:
                out["eye_empties"].append((o.name, model, int(o["vtmb_eyeball"])))
            elif key not in emptied_models:
                per.setdefault(key, []).append((int(o["vtmb_eyeball"]), not model, o.name, o))
    at, left_out = {}, set()
    for key in sorted(per):
        mr = d.bodyparts[key[0]].kids[key[1]]
        pos = at[key] = {}
        for i, _added, _name, obj in sorted(per[key], key=lambda x: x[:3]):
            if i in pos:
                out["eye_empties"].append((obj.name, _model_name(mr), i))
                continue
            want = obj.parent_bone if obj.parent_type == "BONE" else ""
            bone = _written_bone(d, bone_index, want)
            if bone is None:
                export_mod.ask("eyeball_bone_not_written", obj.name,
                               "eyeball %r is on %s -- parent it to a bone of the armature"
                               % (obj.name, _unwritten_text(d, arm_obj, want)),
                               [("leave", "Leave the eyeball out",
                                 "%s is not written, each mesh drawn as its eye is written "
                                 "as an ordinary mesh, and the rest as the scene has it"
                                 % obj.name)])
                left_out.add((key, i))
                continue
            rec = build_mod.Rec(bytearray(140))
            struct.pack_into("<i", rec.raw, 0x04, bone)
            settle = (functools.partial(out["model"].settled, bone=bone)
                      if out["model"] is not None else None)
            export_mod._apply_eyeball(d, rec, obj, scale, out, settle=settle)
            pos[i] = len(mr.extra["eyes"])
            mr.extra["eyes"].append(rec)
            out["eyeballs"] += 1
    export_mod._lid_targets_refused(out["lid_past_radius"])
    eyed = set()
    for key, k, param, name, mat in eye_meshes:
        j = at.get(key, {}).get(param)
        if j is None and (key, param) in left_out:
            continue
        if j is None:
            export_mod.ask_about_eye_without_empty(name, mat, param)
            continue
        struct.pack_into("<2i", d.bodyparts[key[0]].kids[key[1]].kids[k].raw, 0x18, 1, j)
        eyed.add((key, j))
    out["eye_at"] = at
    out["unmeshed"] = [(_model_name(d.bodyparts[bi].kids[mi]), j) for bi, mi in sorted(at)
                       for j in range(len(at[bi, mi])) if ((bi, mi), j) not in eyed]
    out["mouth"] = scene_mouth(d, arm_obj, bone_index)
    return out


def eye_mesh_materials(d):
    """The texture name of each mesh drawn as an eyeball, once each."""
    out = []
    for bp in d.bodyparts:
        for mr in bp.kids:
            for mesh in mr.kids:
                if struct.unpack_from("<i", mesh.raw, 0x18)[0]:
                    name = d.textures[struct.unpack_from("<i", mesh.raw, 0)[0]].name
                    if name not in out:
                        out.append(name)
    return out


def eye_materials(d, appended):
    """The texture names an eyeball appended, then each eye mesh's own, once each."""
    return list(dict.fromkeys(list(appended) + eye_mesh_materials(d)))


def scene_mouth(d, arm_obj, bone_index):
    """The one mstudiomouth_t off `vtmb_mouth`, or nothing where the armature has none.

    On a deleted bone it passes to the bone above, its direction with it. With no file to
    keep a value from, a field the stash lacks asks rather than being guessed.
    """
    mouth = arm_obj.get("vtmb_mouth")
    if not mouth:
        return 0
    bone = str(mouth.get("bone") or "")
    flex = str(mouth.get("flex") or "")
    fwd = mouth.get("forward")
    lack = [k for k, v in (("bone", bone), ("forward", fwd), ("flex", flex))
            if v is None or v == ""]
    if lack:
        export_mod.ask("mouth_field_unset", None,
                       "the armature's mouth carries no %s, and with no donor there is no "
                       "value to keep -- set it in the armature's VTMB eyeballs and mouth "
                       "panel" % " and no ".join(lack), [export_mod.leave_mouth_out_choice()])
        return 0
    m = getattr(getattr(d, "file_bones", None), "file", None)
    rec = m.mouth if m is not None else None
    bi, moved, found = _stashed_bone_index(
        d, arm_obj, bone_index, bone, mouth.get("bone_stamp"),
        m.bones[rec.bone].name if rec is not None and 0 <= rec.bone < len(m.bones) else None)
    if bi is None:
        export_mod.ask("mouth_bone_not_written", None,
                       "the mouth is on %s" % _unwritten_text(d, arm_obj, found),
                       [export_mod.leave_mouth_out_choice()])
        return 0
    if moved is not None:
        fwd = [sum(r[c] * float(fwd[c]) for c in range(3)) for r in moved]
    raw = bytearray(20)
    struct.pack_into("<i3fi", raw, 0, bi, *[float(c) for c in fwd],
                     build_mod.flexdesc_index(d, flex))
    d.mouths.append(build_mod.Rec(raw))
    return 1


def _leaf_choice(name):
    return ("leaf", "Run the chain to the leaf",
            "Chain %s is written with no end bone, as with Ends at left empty, so it runs "
            "from its start bone's first child to the leaf, and the rest as the scene has it"
            % name)


class _FileChain(dict):
    """A chain of the imported file, read as a `blender_export.SpringChain` is."""

    def __init__(self, name, keys):
        super().__init__(keys)
        self.name, self.text = name, repr(name)


def _file_chains(d, bone_index, known):
    """The imported file's spring bone chains that `known`, the scene's by ordinal, lacks:
    ({ordinal: `_FileChain`}, [(ordinal, start bone)]). The first are the second chain of a
    bone, which an earlier version of this addon did not import, the second those whose start
    bone was deleted."""
    file_bones = getattr(d, "file_bones", None)
    first, unread, gone = {}, {}, []
    for name, keys in (file_bones.springs if file_bones is not None else ()):
        k = keys["vtmb_spring_index"]
        chain = known.get(first.setdefault(name, k))
        if k in known:
            continue
        if name in file_bones.gone:
            gone.append((k, name))
        elif chain is not None and bone_index.get(chain.name) == file_bones.survivors[name]:
            unread[k] = _FileChain(chain.name, keys)
    return unread, gone


def add_springbones(d, arm_obj, bone_index):
    """Every spring bone chain the scene authors, on the bone it starts at. Returns the keys
    `__init__._restamp_springbones` reads, "bones_gone" [(ordinal, deleted start bone)],
    "ends_gone" [(chain, deleted end bone, the bone it ends at now or "")] and "not_in_scene",
    where the imported file cannot be read the ordinals below the last that no bone carries.

    The donor path matches a chain to a record by the ordinal the import stamped; there is
    no file to match against here, so the chains an import stamped keep their order and the
    ones this scene authored follow in bone order. A tombstoned chain is one the scene has
    taken away and no record is written for it.

    An unresolvable start bone is refused rather than skipped, the way an attachment on a
    bone that is not being written is: a chain silently dropped is a garment that goes stiff
    with nothing said. An end bone not written or not below the start asks whether to run
    the chain to the leaf, and chain 32 or later switched off whether to switch it on. A
    deleted end bone passes to the bone above it, and to none where that is the start.
    """
    claimed, add, drop = export_mod.spring_chains(arm_obj)
    known = {**claimed, **drop}
    unread, gone = _file_chains(d, bone_index, known)
    claimed.update(unread)
    file_bones = getattr(d, "file_bones", None)
    lost = (sorted(set(range(max(known, default=0))) - set(known))
            if file_bones is not None and file_bones.file is None else [])
    file_ends = {keys["vtmb_spring_index"]: keys["vtmb_spring_end"]
                 for _name, keys in (file_bones.springs if file_bones is not None else ())}
    out = {"spring_added": [], "spring_stamps": {}, "bones_gone": gone, "ends_gone": [],
           "not_in_scene": lost,
           "spring_removed": [(k, c.name) for k, c in drop.items()] + gone,
           "spring_gone": [(c.name, c.nth) for c in drop.values()]}
    for chain in [x for _k, x in sorted(claimed.items())] + list(add):
        if chain.name not in bone_index:
            raise Refused("spring bone chain %s starts at a bone that is not being written"
                          % chain.text)
        start = bone_index[chain.name]
        end = chain.get("vtmb_spring_end")
        endbone, at = -1, None
        if end:
            at, moved, found = _stashed_bone_index(
                d, arm_obj, bone_index, str(end), chain.get("vtmb_spring_end_stamp"),
                file_ends.get(chain.get("vtmb_spring_index")))
        if end and at is None:
            export_mod.ask("spring_end_not_written", chain.text.replace("'", ""),
                           "spring bone chain %s ends at %s"
                           % (chain.text, _unwritten_text(d, arm_obj, found)),
                           [_leaf_choice(chain.text)])
        elif end:
            up, steps = at, 0
            while up >= 0 and up != start and steps <= len(d.bones):
                up = struct.unpack_from("<i", d.bones[up].raw, 0x04)[0]
                steps += 1
            if up == start:
                endbone = at if at != start or moved is None else -1
                if moved is not None:
                    now = d.bones[at].name if endbone >= 0 else ""
                    out["ends_gone"].append((chain.text, end, now))
            else:
                export_mod.ask("spring_end_bone_not_below_start_without_donor",
                               chain.text.replace("'", ""),
                               "spring bone chain %s ends at %r, which is not below its "
                               "start bone. The engine walks up from the end bone and stops "
                               "at the start bone's index, so the chain it builds would not "
                               "contain %r" % (chain.text, end, chain.name),
                               [_leaf_choice(chain.text)])
        disabled = bool(chain.get("vtmb_spring_disabled"))
        k = len(d.springbones)
        if disabled and k >= build_mod.SPRING_MASK_BITS:
            export_mod._ask_to_switch_spring_on(k)
            disabled = False
        fields = dict((field, float(chain[key]))
                      for _at, key, field in export_mod.SPRING_KEYS if key in chain)
        build_mod.add_springbone(d, start, endbone, disabled, **fields)
        if chain in add:
            out["spring_added"].append((k, chain.name))
        if not isinstance(chain, _FileChain):
            out["spring_stamps"][chain.name, chain.nth] = k
    return out


def sample_action(context, arm_obj, action, d, sampler, scale=1.0, use_range=False):
    """`poses[frame][bone]` of local (pos, quat), in the bone order already authored.

    Goes through `blender_export.read_poses` rather than composing parent-relative
    matrices here: a BONE_ROTATION_FROM_ROOT bone's local rotation is its *world* one, so
    the naive chain is wrong for it, and that inverse is already written and checked.
    None where the action goes into no animation.
    """
    if not sampler.assign(action):
        return None
    if use_range:
        first, last = context.scene.frame_start, context.scene.frame_end
    else:
        first, last = export_mod.action_frames(action)
    m = build_mod._skeleton(d)
    # After two bones swap names, `bone_map` would take each name for the other bone's.
    return export_mod.read_poses(context, arm_obj, m, range(first, last + 1), scale,
                                 object_motion=sampler.object_motion,
                                 bmap={b.name: b.name for b in m.bones})


def _ordered(actions):
    """The file's animation order, not Blender's.

    `bpy.data.actions` is sorted by name, while every sequence's blend table cites an
    animation by index, so authoring in collection order renumbers all of them.
    """
    idx = [a.get("vtmb_anim_index") for a in actions]
    if any(i is None for i in idx):
        return list(actions)
    return [a for _i, a in sorted(zip(idx, actions), key=lambda p: p[0])]


def add_actions(context, arm_obj, d, actions, scale=1.0, use_range=False,
                activity="ACT_IDLE", root_motion="extract", bone_index=None):
    """`root_motion` is what becomes of the root bone's path. "extract" takes its net
    ground displacement into one `mstudiomovement_t` and leaves the rest -- the sway and
    rise -- in the keys, which is how a walk cycle is stored: the engine carries the
    entity, the skeleton stays put and still bobs. "none" leaves the whole path in the
    poses, which is right only for an animation that really does translate in model
    space. "in_place" takes the same net displacement out and writes no block, so nothing
    travels on either side. "per_action" reads each action's own stamp instead, where a
    stored "keep" becomes "extract" -- there is no donor file here to keep blocks from.

    Every action becomes an animation; the sequences come after, out of
    `scene_sequences`, and an action no written sequence cites gets one of its own, unless
    `has_sequence_removed` or `_has_no_sequence_in_scene`."""
    moved, unfitted, unkeepable, written, spans = 0, [], [], [], {}
    names = export_mod.written_names(actions)
    with export_mod.ActionSampler(context, arm_obj) as sampler:
        for act in _ordered(actions):
            mode = export_mod.root_motion_mode(act, root_motion, donor=False,
                                               default="extract")
            if mode is None:
                continue
            poses = sample_action(context, arm_obj, act, d, sampler, scale, use_range)
            if poses is None:
                continue
            if not poses:
                raise Refused("action %r has no frames" % act.name)
            movements = ()
            if mode in ("extract", "in_place"):
                mvs, poses = write_mod.extract_root_motion(build_mod._skeleton(d), poses)
                if mode == "extract":
                    movements = mvs
                    moved += bool(mvs)
                    if export_mod.lost_travel(act, mvs):
                        unfitted.append(act.name)
            elif mode == "keep" and act.get("vtmb_movements"):
                # Only a forced "keep" reaches this: a stamped one became "extract" above.
                unkeepable.append(act.name)
            fps = export_mod.stored_rate(act) or export_mod.scene_rate(context.scene)
            flags = int(act.get("vtmb_flags", 0))
            a = build_mod.add_animation(d, names[act], poses, fps, flags, movements)
            written.append((act, a))
            first = context.scene.frame_start if use_range else export_mod.action_frames(act)[0]
            spans[a] = (first, first + len(poses) - 1)
    d.unkeyed_pose, d.moving_object = sampler.unkeyed_pose, sampler.moving_object
    d.scaling_object, d.unwritable = sampler.scaling_object, sampler.unwritable
    d.scaled_motion = sampler.scaled_motion
    d.lost_curves, d.unsure_curves = sampler.lost_curves, sampler.unsure_curves
    d.actions_written = written
    seqs = scene_sequences(d, arm_obj, written, bone_index or {}, spans, activity)
    src_of = [(r, "" if src is None else str(src)) for r, src in zip(d.seqs, seqs["srcs"])]
    cited = set()
    for rec in d.seqs:
        cited.update(build_mod._seq_anims(rec.raw))
    for act, a in written:
        if (a in cited or export_mod.has_sequence_removed(arm_obj, act)
                or _has_no_sequence_in_scene(arm_obj, act, seqs["skipped"])):
            continue
        # `get(key, default)` and not `or`: an imported action carries "" where its
        # sequence claimed no activity, and that is a value, not a gap for the
        # dialog to fill.
        label = act.name if any(r.name == names[act] for r in d.seqs) else names[act]
        k = build_mod.add_sequence(d, label, a, act.get("vtmb_activity", activity),
                                   int(act.get("vtmb_seq_flags", 0)))
        src_of.append((d.seqs[k], export_mod.src_of_new_sequence(arm_obj, act)))
    # Sequence 0 is the one a prop plays by itself. Only Move sequence may change it, and an
    # added event must not.
    if (seqs["added"] and seqs["added"] == seqs["written"]
            and not any(s.get("moved") for s in arm_obj["vtmb_sequences"])):
        build_mod.reorder_sequences(d, sorted(
            range(len(d.seqs)), key=lambda k: build_mod._seq_anims(d.seqs[k].raw)[0]))
    d.seq_srcs = [next((src for rec, src in src_of if rec is r), "") for r in d.seqs]
    return len(written), moved, unfitted, unkeepable, seqs


def _has_no_sequence_in_scene(arm_obj, act, labels_left_out):
    """True when the action is an animation of the armature's own file that no sequence of the
    scene plays: the file had none, or Remove sequence took it. False for a new action, a copy,
    one that a sequence of `labels_left_out` plays, and where the import kept no sequences."""
    name = export_mod.name_in_own_file(arm_obj, act)
    if name is None or arm_obj.get("vtmb_sequences") is None:
        return False
    alike = [a for a in bpy.data.actions if a == act or export_mod.is_copy_of(a, act)]
    if export_mod.first_of_copies(alike, str(name)) != act:
        return False
    return not any({act.name, str(name)} & {str(v) for col in s.get("blends") or () for v in col}
                   for s in arm_obj["vtmb_sequences"]
                   if str(s.get("label") or "") in labels_left_out)


def add_poseparams(d, arm_obj):
    """`mstudioposeparamdesc_t[]` off `vtmb_poseparams`, which an import stamps from the
    file. Carried rather than authored: a blend grid names its axis by one of these, and
    what reads `move_yaw` and `hit_yaw` at runtime is not located."""
    for p in arm_obj.get("vtmb_poseparams") or ():
        build_mod.add_poseparam(d, str(p.get("name") or ""), int(p.get("flags") or 0),
                                float(p.get("start") or 0.0), float(p.get("end") or 0.0),
                                float(p.get("loop") or 0.0))
    return len(d.poseparams)


def stash_bones(arm_obj, bone_index):
    """{the name the file gave a bone: its index in the file being written}, plus the Blender
    name of each bone where the file gave that name to none.

    A knockback in the stash names its bone by the file's name, and `add_bones` keys by
    Blender's, which a rename moves; `vtmb_bone_name` on the pose bone is the bridge.
    """
    out = {}
    for was, names in export_mod._stash_claims(arm_obj).items():
        name = export_mod._one_claimant(was, names) or names[0]
        if name in bone_index:
            out[was] = bone_index[name]
    for name, k in bone_index.items():
        out.setdefault(name, k)
    return out


class _Cells(object):
    """Which written animation a stash cell names, decided once per export.

    The name decides, as `match_indices` has it on the donor path: an action called what
    the cell says, from this file or from none. Failing that, the one action this file
    stamped with that animation name, which is a rename. A name the file carried twice
    is matched by `blend_index`, the file's own index, since the name cannot say which. Of
    an action and copies made of it, which share both stamps, `first_of_copies` answers.
    Last comes an action of another file by `name_in_own_file`, or an include's by its own name.
    """

    def __init__(self, arm_obj, written):
        source = arm_obj.get("vtmb_source")
        self.by_name, self.stamped, self.of_other_files = {}, {}, {}
        for act, a in written:
            mine = export_mod.same_file(act.get("vtmb_source"), source)
            if mine or not act.get("vtmb_source"):
                self.by_name[act.name] = a
            if mine and act.get("vtmb_anim_name") is not None:
                self.stamped.setdefault(str(act["vtmb_anim_name"]), []).append(
                    (act.get("vtmb_anim_index"), act, a))
            elif not mine:
                name = export_mod.name_in_own_file(arm_obj, act)
                if name is not None or export_mod.is_included(act, arm_obj):
                    self.of_other_files[str(name or act.name)] = a

    def find(self, name, hint):
        """(animation index, None), or (None, why). `why` is None as well where no action
        being written is a candidate at all, which is what leaves a sequence out."""
        got = self.stamped.get(name) or []
        if len(got) > 1:
            hit = [x for x in got if hint is None or x[0] is None or int(x[0]) == int(hint)]
            if hit and hit[0][0] is not None and len({x[0] for x in hit}) == 1:
                first = export_mod.first_of_copies([x[1] for x in hit], name)
                return next(a for _i, act, a in hit if act == first), None
            return None, ("animation %r, which the file holds %d times as actions %s, and the "
                          "sequence does not say which"
                          % (name, len(got),
                             export_mod.listed(sorted(act.name for _i, act, _a in got))))
        if name in self.by_name:
            return self.by_name[name], None
        if got:
            return got[0][2], None
        return self.of_other_files.get(name), None


def _leave_sequence_out_choice(label):
    return ("leave", "Leave this sequence out",
            "Sequence %r is left out, and each action it plays that no other sequence plays "
            "gets a sequence of its own" % label)


def plan_sequences(arm_obj, written, stash=None):
    """([(stash entry, grid of animation indices)], [labels left out]) for `stash`, or for the
    armature's own where it is None.

    An entry with a cell naming an animation no action being written carries is left out
    and named -- an export handed no actions, or the first few of a file's, writes only the
    sequences whose every cell it has, since writing one short of a cell would play another
    animation in its place -- and an action it cited gets one of its own. A name two actions
    could be, a cell the stash holds as "" (the file's own index named nothing), and a grid
    that is ragged or over 16 by 16 each ask, and an entry left out is listed the same way.
    """
    cells, played = _Cells(arm_obj, written), dict(written)
    out, skipped = [], []
    for k, s in enumerate(arm_obj.get("vtmb_sequences") or () if stash is None else stash):
        label = str(s.get("label") or "")
        blends = [[str(v) for v in col] for col in s.get("blends") or ()]
        hint = [list(col) for col in s.get("blend_index") or ()]
        gx = len(blends)
        gy = max((len(col) for col in blends), default=0)
        if not gx or not gy or any(len(col) != gy for col in blends):
            export_mod.ask("blend_cells_not_a_grid", label,
                           "sequence %d, %r, has a blend grid of %s cells, which is not a "
                           "grid" % (k, label, [len(col) for col in blends]),
                           [_leave_sequence_out_choice(label)])
            skipped.append(label)
            continue
        if gx > 16 or gy > 16:
            export_mod.ask("blend_grid_over_16", label,
                           "sequence %d, %r, has a %d x %d blend grid; the record holds 16 x "
                           "16" % (k, label, gx, gy), [_leave_sequence_out_choice(label)])
            skipped.append(label)
            continue
        grid, why, missing = [], collections.defaultdict(list), False
        for x, col in enumerate(blends):
            row = []
            for y, name in enumerate(col):
                h = hint[x][y] if x < len(hint) and y < len(hint[x]) else None
                a, bad = cells.find(name, h) if name else (None, None)
                if s.get("action") in played and name == blends[0][0]:
                    a, bad = played[s["action"]], None
                if bad is not None:
                    why[bad].append("%d, %d" % (x, y))
                missing |= a is None and bool(name)
                row.append(a)
            grid.append(row)
        if why:
            export_mod.ask("blend_cell_ambiguous", label,
                           "sequence %r: %s"
                           % (label, export_mod.listed(
                               ("blend cell%s %s" % (" %s names" % at[0] if len(at) == 1 else
                                                     "s %s name" % export_mod.listed(at, "; "),
                                                     bad)
                                for bad, at in why.items()), "; ")),
                           [_leave_sequence_out_choice(label)])
            skipped.append(label)
            continue
        if missing or all(a is None for row in grid for a in row):
            skipped.append(label)
            continue
        empty = [(x, y) for x, row in enumerate(grid) for y, a in enumerate(row)
                 if a is None and not blends[x][y]]
        if empty:
            export_mod.ask("blend_cell_names_no_animation", label,
                           "sequence %r has blend cell%s %s naming no animation -- the "
                           "file's own index there named none. Pick one with the cell's "
                           "button, drawn (kept), in the Dope Sheet's VTMB sequence panel"
                           % (label, "" if len(empty) == 1 else "s",
                              export_mod.listed(("%d, %d" % c for c in empty), "; ")),
                           [_leave_sequence_out_choice(label)])
            skipped.append(label)
            continue
        out.append((s, grid))
    return out, skipped


def _is_file_of_scene(m, arm_obj):
    """Whether `m`, read from the armature's own file, is the file that the scene was imported
    from or that an export recorded: each imported mesh has the file's SHA-256."""
    digest = export_mod.mdl_digest(m.d)
    return (export_mod._row_of_copy(m, arm_obj, export_mod.COPY_SEQS_KEY) is not None
            or arm_obj.get(export_mod.WRITTEN_ANEW_KEY) == digest
            or any(o.get(export_mod.DIGEST_KEY) == digest
                   and not export_mod.is_of_other_import(o, arm_obj)
                   for o in arm_obj.children_recursive))


def _sequences_in_own_file(arm_obj, stash):
    """The `mdl` sequence in the armature's own file for each entry of `stash`, or None. All
    None where the file can't be read or isn't `_is_file_of_scene`."""
    try:
        m = mdl_mod.Mdl(str(arm_obj.get("vtmb_source") or ""))
    except (OSError, ValueError, struct.error):
        return [None] * len(stash)
    if not _is_file_of_scene(m, arm_obj):
        return [None] * len(stash)
    d, at = build_mod.Desc(), struct.unpack_from("<i", m.d, 276)[0]
    d.seqs = [build_mod.Rec(m.d[at + k * mdl_mod.SEQDESC_STRIDE:][:mdl_mod.SEQDESC_STRIDE], s.label)
              for k, s in enumerate(m.seqs)]
    of_rec = {id(rec): s for rec, s in zip(d.seqs, m.seqs)}
    m.exported_armature = arm_obj
    recs = export_mod.match_sequences(d, m, arm_obj, stash, export_mod.seq_tombstones(arm_obj),
                                      export_mod.imported_anim_names(m), {}, {})[0]
    return [of_rec.get(id(rec)) for rec in recs]


def scene_sequences(d, arm_obj, written, bone_index, spans=None, new_activity=""):
    """`arm["vtmb_sequences"]` written as the file's own sequences, in the stash's order.

    `written` is [(action, animation index)]. The label, activity, blend grid, events,
    pose parameters, autolayers, tail fields and knockbacks come off the stash through the
    donor path's own writers, and then each action's Loops and Activity off the action,
    as `apply_sequences` has it. A knockback is rebuilt from the raw record the import
    stashed. A record with none is one an import before 2026-10-15 stashed, and raises
    Refused: its 170 bytes with no scene field are not in the scene.

    `spans` is {animation index: (first, last)}, the frames of its action each holds.
    `new_activity` is that of a sequence the scene added with none of its own.

    An import before 2026-12-24 stashed no activity weight and no box. They come from the
    imported file, and "no_weight" has the labels of the sequences not found there.

    Returns {"imported", "written", "added", "skipped", "events_outside", "no_weight", "srcs"},
    the last the "src" of the entry behind each sequence.
    """
    export_mod.stamp_added_sequences(arm_obj)
    stash = list(arm_obj.get("vtmb_sequences") or ())
    plan, skipped = plan_sequences(arm_obj, written, stash)
    out = {"imported": len(stash), "written": len(plan), "skipped": skipped,
           "added": sum(bool(s.get("new")) for s, _grid in plan), "events_outside": [],
           "no_weight": [], "srcs": [s.get("src") for s, _grid in plan]}
    if not plan:
        return out

    def lacks_values(s):
        return not s.get("new") and (s.get("weight") is None or s.get("box") is None)

    in_file = {id(s): seq for s, seq in zip(stash, _sequences_in_own_file(arm_obj, stash))
               } if any(lacks_values(s) for s, _grid in plan) else {}
    for s, grid in plan:
        rec = d.seqs[build_mod.add_sequence(d, str(s.get("label") or ""), grid[0][0])]
        struct.pack_into("<ii", rec.raw, mdl_mod.SEQ_GROUPSIZE, len(grid), len(grid[0]))
        struct.pack_into("<i", rec.raw, mdl_mod.SEQ_NUMBLENDS, len(grid) * len(grid[0]))
        weight, box = s.get("weight"), s.get("box")
        if lacks_values(s):
            was = in_file.get(id(s))
            if was is None:
                out["no_weight"].append(rec.name)
            else:
                weight = was.weight if weight is None else weight
                box = [*was.bbmin, *was.bbmax] if box is None else box
        struct.pack_into("<i", rec.raw, mdl_mod.SEQ_ACTWEIGHT, 1 if weight is None else int(weight))
        if box:
            box = [float(x) for x in box]
            struct.pack_into("<6f", rec.raw, mdl_mod.SEQ_BBMIN, *box)
            d.has_imported_boxes = True
            if rec is d.seqs[0]:
                struct.pack_into("<3f", d.hdr, mdl_mod.HDR_ILLUMPOSITION,
                                 *[(a + b) * 0.5 for a, b in zip(box[:3], box[3:])])
        for x, row in enumerate(grid):
            for y, a in enumerate(row):
                struct.pack_into("<h", rec.raw, mdl_mod.SEQ_ANIM + x * 0x20 + y * 2, a)
        activity = s.get("activity", new_activity if s.get("new") else None)
        rec.extra["activity"] = None if activity is None else str(activity)
    first = len(d.seqs) - len(plan)
    # Off the plan and not the stash: an autolayer names a sequence by label, and one the
    # export left out is not in the file to be named.
    labels = {}
    for k, (s, _grid) in enumerate(plan):
        labels.setdefault(str(s.get("label") or ""), first + k)
    bones = stash_bones(arm_obj, bone_index)
    pp = [r.name or "" for r in d.poseparams]
    actions = {a: act for act, a in written}
    for k, (s, grid) in enumerate(plan):
        rec = d.seqs[first + k]
        tail = {key: s[key] for key in s.keys()}
        kbs = list(s.get("knockbacks") or ())
        if not all(kb.get("raw") for kb in kbs):
            raise Refused("the knockbacks of sequence %r on %s came from an import by an addon "
                          "older than 2026-10-15, which kept too little of them to write. "
                          "Re-import the model"
                          % (rec.name, arm_obj.name))
        kbs = [_knockback_passed_on(d, kb) for kb in kbs]
        if kbs:
            tail["knockbacks"] = kbs
        unwritable = _unwritable_knockback(kbs, rec.name, bones)
        if unwritable is not None:
            site, text = unwritable
            export_mod.ask(site, rec.name, text,
                           [("none", "Write the sequence with no knockbacks",
                             "Sequence %r is written with no knockback record, so it has no "
                             "melee reaction, and the rest as the scene has it" % rec.name)])
            kbs = tail["knockbacks"] = []
        if kbs:
            rec.extra["knockbacks"] = [build_mod.knockback_record(kb["raw"]) for kb in kbs]
        events, a = s.get("events"), grid[0][0]
        if events and a in actions and spans:
            events, outside = export_mod.events_over(actions[a], events, *spans[a])
            out["events_outside"] += export_mod.outside_event_names(rec, actions[a], outside)
        export_mod._apply_events(rec, events)
        export_mod._apply_params(rec, s.get("params"), pp, rec.name)
        export_mod._apply_seq_tail(rec, tail, labels, bones)
    for k, acts in export_mod._first_citers(d, actions).items():
        export_mod._apply_seq_action(arm_obj, d.seqs[k], acts)
    return out


def _knockback_passed_on(d, kb):
    """A stashed knockback as it is, or on a deleted bone a copy on the bone above it, its
    trail's two points in that bone's space."""
    file_bones = getattr(d, "file_bones", None)
    name = str(kb.get("bone") or "")
    got = (file_bones.passed_to(name)
           if file_bones is not None and name not in file_bones.survivors else None)
    raw = bytearray(bytes.fromhex(str(kb.get("raw"))))
    if got is None or len(raw) != mdl_mod.KNOCKBACK_STRIDE:
        return kb
    build_mod._into_parent(raw, got[2], points=(0x0c, 0x18))
    out = {key: kb[key] for key in kb.keys()}
    out["bone"], out["raw"] = got[0], raw.hex()
    return out


def _unwritable_knockback(kbs, seq, bones):
    """(site, text) for the first stashed knockback of sequence `seq` that cannot be written,
    else None. Each carries its raw record."""
    for j, kb in enumerate(kbs):
        if str(kb.get("bone") or "") not in bones:
            return ("knockback_bone_not_imported",
                    "knockback %d of sequence %r drives bone %r, which the armature has no "
                    "bone imported as" % (j, seq, str(kb.get("bone") or "")))
    for j, kb in enumerate(kbs):
        size = len(bytes.fromhex(str(kb.get("raw"))))
        if size != mdl_mod.KNOCKBACK_STRIDE:
            return ("knockback_record_wrong_size",
                    "knockback %d of sequence %r holds %d bytes; the record is %d"
                    % (j, seq, size, mdl_mod.KNOCKBACK_STRIDE))
    return None


def scene_cdtextures(arm_obj):
    """The material directories an import stamped.

    Empty is not the same as `models/`: 4442 of the 4445 shipped models are not `models/`,
    so a caller with nothing here picks its own default rather than being handed one.
    """
    return paths_mod.engine_paths(arm_obj.get("vtmb_cdtexture"))


def scene_includes(arm_obj):
    """The chain an import stamped, or a template wrote, as a list of engine paths.

    An import stores it verbatim; a bone-set template writes the same key, which is where
    a generated skeleton gets its animations from. Duplicates are dropped -- the engine
    walks the array and a repeat costs a whole second bone map.
    """
    return paths_mod.engine_paths(arm_obj.get("vtmb_includes"))


def build(context, arm_obj, mesh_objs, actions, name, scale=1.0, surfaceprop=None,
          cdtexture="models/", hull=None, use_range=False, activity="ACT_IDLE",
          hitboxes=False, root_motion="extract", includes=(), no_mesh=False):
    """(Desc, faces, ..., face) for the scene. `hull` is (min, max) and stays the caller's:
    @180/@192 are the movement hull the .qc's $bbox sets, not the mesh's bounds. Without
    one the armature's is written, and without that `new`'s."""
    if surfaceprop is None:
        surfaceprop = str(arm_obj.get("vtmb_surfaceprop", "flesh"))
    d = build_mod.new(name, surfaceprop)
    if hull is None:
        hull = scene_hull(arm_obj, scale)
    if hull is not None:
        lo, hi = hull
        _set_hull(d, lo, hi)
    eye = scene_eyeposition(arm_obj, scale)
    if eye is not None:
        struct.pack_into("<3f", d.hdr, mdl_mod.HDR_EYEPOSITION, *eye)
    _set_imported_header(d, arm_obj, scale)
    for p in includes:
        build_mod.add_include(d, p)
    build_mod.set_cdtextures(d, paths_mod.cdtexture_list(cdtexture))
    stray = export_mod.stray_accessories(arm_obj, eyes=True)
    if stray:
        export_mod.ask("stray_accessories_without_donor", None, export_mod.stray_text(stray),
                       [export_mod.LEAVE_STRAY_OBJECTS_CHOICE])
    ownerless = [] if no_mesh else export_mod.ownerless_meshes(arm_obj, mesh_objs)
    if ownerless:
        export_mod.ask("mesh_under_no_armature", None,
                       export_mod.stray_text([("mesh", n) for n in ownerless]),
                       [export_mod.LEAVE_STRAY_OBJECTS_CHOICE])
    bone_index = add_bones(d, arm_obj, scale, surfaceprop)
    if not bone_index:
        raise Refused("the armature has no bones")
    d.file_bones = _FileBones(arm_obj, bone_index)
    skin_index = d.file_bones.skin_index(bone_index)
    owners = []
    face = {"flexes": 0, "flex_records": 0, "eye_meshes": [], "emptied_models": set(),
            "old_model_names": {}, "models_by_number": {}}
    for obj in mesh_objs:
        mark_vertices_with_cancelled_normals(obj)
    export_mod.attach_joined_volumes(arm_obj, mesh_objs)
    export_mod.attach_joined_eyes(arm_obj, {
        o: str(o.get("vtmb_model") or o.name + ".smd") for o in mesh_objs})
    faces, unskinned, kept, crowded, cloths, stray, face["seams"] = add_meshes(
        d, arm_obj, mesh_objs, skin_index, scale, owners, face)
    face["pins_with_vertex_taken_out"] = pins_with_vertex_taken_out(mesh_objs)
    odd_groups = [(dict(stray)[o.name], o) for o in mesh_objs if o.name in dict(stray)]
    face["stray_text"] = [export_mod.stray_groups_text(o.name, odd, o, skin_index)
                          for odd, o in odd_groups]
    face["bound_to_neighbours"] = sum(export_mod.num_bound_to_neighbours(o, skin_index)
                                      for _odd, o in odd_groups)
    face["meshless"] = meshless_model(d, no_mesh or face.pop("all_meshes_left_out", False))
    if face["meshless"]:
        faces = list(d.faces)
    # Before the eyeballs, whose iris records append a column to every row.
    if len(export_mod.skin_table(arm_obj)[0]) > 1:
        export_mod.sync_skin_table(arm_obj, mesh_objs, bpy.data.materials)
    face["skin_families"] = export_mod.scratch_skin_rows(d, arm_obj, mesh_objs)
    # Keys first, then rules, then lids and the mouth: each appends the flexdescs it names
    # and the file lacks, and a lid or mouth flex no key or rule made is refused.
    face["controllers"], face["rules"], face["rule_flexdescs"] = export_mod.apply_flex(
        d, None, arm_obj)
    face.update(scene_face(d, arm_obj, face.pop("eye_meshes"), bone_index, scale,
                           face.pop("emptied_models"), face["old_model_names"]))
    export_mod.face_flexes_refused(d)
    # The scene is the authority: a box or a set the user placed is written whatever the
    # option says, and the refit fills in only a scene that carries neither.
    nbox, nset = scene_hitboxes(d, arm_obj, bone_index, scale)
    nfit = fit_hitboxes(d, mesh_objs, skin_index, arm_obj, scale) if (
        hitboxes and not nset) else 0
    add_attachments(d, arm_obj, bone_index, scale)
    face["owners"] = owners
    build_mod.mark_bones_used(d)
    nvol, vleft, d.cloth_two_bone = add_cloth_volumes(d, arm_obj, owners, bone_index, scale)
    d.cloth_volumes = (nvol, vleft)
    d.springs_written = add_springbones(d, arm_obj, bone_index)
    add_poseparams(d, arm_obj)
    _n, moved, unfitted, unkeepable, seqs = add_actions(
        context, arm_obj, d, actions, scale, use_range, activity, root_motion, bone_index)
    return (d, faces, unskinned, kept, moved, crowded, unfitted, unkeepable, cloths,
            stray, (nbox, nset, nfit), seqs, face)


# studiohdr_t.flags: shadow levels of detail, which are not written, and cloth, which `emit` sets.
_FLAGS_NOT_FROM_IMPORT = 0x40 | 0x100 | build_mod.STUDIOHDR_FLAGS_CLOTH
_FLAG_STATIC_PROP = 0x10


def _set_imported_header(d, arm_obj, scale):
    """The header flags, phoneme filter and light sample point the import stamped. A scene
    imported before it did keeps `new`'s."""
    flags = int(arm_obj.get("vtmb_header_flags", 0)) & ~_FLAGS_NOT_FROM_IMPORT
    if len(arm_obj.data.bones) > 1:
        flags &= ~_FLAG_STATIC_PROP
    struct.pack_into("<i", d.hdr, mdl_mod.HDR_FLAGS, flags)
    # (0, 0) on a model with a face would leave each phoneme no width.
    if any(arm_obj.get("vtmb_phonemefilter") or ()):
        struct.pack_into("<2f", d.hdr, mdl_mod.HDR_PHONEMEFILTER, *arm_obj["vtmb_phonemefilter"])
    if arm_obj.get("vtmb_illumposition") is not None:
        d.illumposition = [c / scale for c in arm_obj["vtmb_illumposition"]]


def _set_hull(d, lo, hi):
    struct.pack_into("<3f", d.hdr, 180, *lo)
    struct.pack_into("<3f", d.hdr, 192, *hi)
    # Only reached by a model with no sequence at all: mdl_build.stamp_sequence_boxes
    # rewrites @168 as the centre of sequence 0's box, which is studiomdl's own rule.
    struct.pack_into("<3f", d.hdr, 168, *[(a + b) * 0.5 for a, b in zip(lo, hi)])


HULL_DEFAULT = build_mod.HULL_DEFAULT


def scene_eyeposition(arm_obj, scale=1.0, can_ask=True):
    """@156 off the armature in file units, or None when it carries no key."""
    return export_mod.header_vectors(arm_obj, scale, can_ask).get(mdl_mod.HDR_EYEPOSITION)


def scene_hull(arm_obj, scale=1.0, can_ask=True):
    """The hull the armature carries, in file units, or None when it carries neither key.
    One key alone takes the other from `mdl_build.HULL_DEFAULT`, which is what the panel
    shows for an absent one."""
    typed = export_mod.header_vectors(arm_obj, scale, can_ask)
    if mdl_mod.HDR_HULL_MIN not in typed and mdl_mod.HDR_HULL_MAX not in typed:
        return None
    return (typed.get(mdl_mod.HDR_HULL_MIN, HULL_DEFAULT[0]),
            typed.get(mdl_mod.HDR_HULL_MAX, HULL_DEFAULT[1]))


def fit_hull(mesh_objs, scale=1.0, arm_obj=None, in_file=()):
    """(min, max) over every vertex handed in, in file units, or None when there are none.

    A starting point and not a truth: @180/@192 is the movement hull the .qc's `$bbox`
    sets, which is why `build` takes it from the caller rather than deriving it. Without
    one `mdl_build.new` leaves (-16,-16,0)..(16,16,72), so a bat claims a humanoid volume.
    Mesh-local like `split_mesh`: both operators call it inside `placed`, which bakes the
    object transform in first. A dialog's `draw` may not write a mesh, so it passes the
    armature instead and each `co` goes through the matrix `placed` would apply.
    `in_file` holds the objects that `placed` left in file units.
    """
    lo = hi = None
    for obj in mesh_objs:
        rel = None if arm_obj is None else export_mod.placement_on(arm_obj, obj)
        for v in obj.data.vertices:
            co = v.co if rel is None else rel @ v.co
            p = [co[c] / (1.0 if obj in in_file else scale) for c in range(3)]
            if lo is None:
                lo, hi = list(p), list(p)
                continue
            for c in range(3):
                lo[c] = min(lo[c], p[c])
                hi[c] = max(hi[c], p[c])
    return None if lo is None else (tuple(lo), tuple(hi))


def embedded_name(path):
    """What goes in `studiohdr_t.name[128]`: the path BELOW `models/`, forward-slashed.

    Measured over the 4445-model corpus: the field is the file's own path relative to the
    models directory on 4383 of them, and **no `models/` prefix** -- 0 of 4445 carry one.
    Separators are forward slashes on every file that has one (4443; the two without are
    top-level) and no name anywhere contains a backslash. Case comes off the source .qc
    and is not the on-disk case on 1281 of the 4383, so nothing here folds it.
    """
    stem = path[:-4] if path.lower().endswith(".mdl") else path
    slash = stem.replace("\\", "/")
    cut = slash.lower().rfind("/models/")
    base = slash[cut + len("/models/"):] if cut >= 0 else os.path.basename(stem)
    return base + ".mdl"


def write(d, faces, path, checksum, phy=None):
    """Emit the three files, and `phy`, the bytes of a `.phy`, beside them. Returns (mdl
    bytes, .dx80.vtx bytes, its stats), with the `.dx7_2bone.vtx`'s size and stats under
    `st["dx7_2bone"]`.

    The engine opens `.dx7_2bone.vtx` alone under `-dxlevel 70`, with no fallback, so a
    model written without one loads nothing there; and one left beside the path from an
    earlier file would describe that file's geometry.
    """
    export_mod.leave_out_knockbacks_past_limit(d)
    drop = export_mod.leave_out_parts_not_carried(d)
    export_mod.leave_out_cloth_volumes_past_limit(d)
    data = build_mod.emit(d, checksum, drop=drop)
    m = mdl_mod.Mdl("<scene>", data=data)
    vtx, st = vtxr_mod.scratch(m, faces, checksum)
    two, st2 = vtxr_mod.scratch(m, faces, checksum, flavour="dx7_2bone")
    # Read rather than restated: vtx_rebuild.seed writes numLODs at 0x14 and the dialog
    # claims the file is single-LOD, so the claim is graded against the bytes.
    st["lods"] = struct.unpack_from("<i", vtx, 0x14)[0]
    st2["bytes"] = len(two)
    st["dx7_2bone"] = st2
    stem = path[:-4] if path.lower().endswith(".mdl") else path
    export_mod.write_files([(stem + ".dx80.vtx", vtx), (stem + ".dx7_2bone.vtx", two)]
                           + ([(stem + ".phy", phy)] if phy is not None else [])
                           + [(stem + ".mdl", data)])
    return data, vtx, st


def export_scene(context, arm_obj, mesh_objs, actions, path, checksum, before_write=None,
                 **kw):
    """`before_write(d, added)` runs on the built model before any file is written, so a
    caller that refuses over what the build produced leaves nothing on disk. `added` is
    every texture name, since with no donor every material is one the export added.

    The collision hulls are read before it too, so a dent stops the export with nothing
    written; with none, or an answer that leaves them out, no `.phy` is, and one already
    beside `path` is left as it is. "phy" is then {"stale": that file's path or None,
    "left_out": how many hull objects the scene has}."""
    (d, faces, unskinned, kept, moved, crowded, unfitted, unkeepable, cloths,
     stray, hbox, seqs, face) = build(context, arm_obj, mesh_objs, actions,
                                      embedded_name(path), **kw)
    export_mod.put_in_file_letters(d)
    stem = path[:-4] if path.lower().endswith(".mdl") else path
    export_mod._hulls_left_out.clear()
    export_mod._hull_pieces.clear()
    phy = export_mod.hulls_phy(arm_obj, d, kw.get("scale", 1.0), os.path.basename(stem),
                               bones_gone=d.file_bones.gone)
    if phy is not None:
        build_mod.set_physicsbones(d, phy["solids"])
    if before_write is not None:
        before_write(d, [r.name for r in d.textures])
    phy_data = None if phy is None else phy_mod.phy_file(checksum, phy["surfaces"], phy["text"])
    replaced = export_mod.replaced_own_file(arm_obj, path)
    data, vtx, st = write(d, faces, path, checksum, phy_data)
    export_mod.stamp_replaced_anims(arm_obj, replaced, data)
    deleted_groups = export_mod.groups_of_deleted_bones(mesh_objs, d.file_bones, {
        name: d.bones[k].name for name, k in d.file_bones.survivors.items()})
    hull_names = () if phy is None else phy["objects"]
    if phy is not None:
        phy = {k: phy[k] for k in ("solids", "joints", "totalmass", "parts", "breaks",
                                   "joined")}
        phy["geometry"] = (
            any(export_mod.has_moved_geometry(arm_obj, o) for o in mesh_objs)
            and all(export_mod.is_hull_as_stamped(o) for o in export_mod.hull_objects(arm_obj)
                    if o.name not in export_mod._hulls_left_out))
        phy["hulls_left_out"] = sorted(export_mod._hulls_left_out)
        phy["hull_pieces"] = sorted(export_mod._hull_pieces)
    else:
        phy = {"stale": stem + ".phy" if os.path.exists(stem + ".phy") else None,
               "left_out": len(export_mod.hull_objects(arm_obj))}
    is_over_import = export_mod.same_file(arm_obj.get("vtmb_source"), path)
    if is_over_import:
        if phy_data is not None:
            export_mod.restamp_hulls(arm_obj, phy_data,
                                     ({}, {name: k for k, name in enumerate(hull_names)}))
            arm_obj["vtmb_phy_solids"] = 1
            export_mod.stamp_answered_hulls(arm_obj)
        follow_written_file(d, arm_obj, kw.get("scale", 1.0))
        restamp_volume_models(d, arm_obj, face)
        export_mod.restamp_accessories(arm_obj, {
            "attachments": d.attachments_written, "hitboxsets": d.hitboxsets_written},
            d.volumes_written)
        restamp_models_and_eyeballs(d, arm_obj, face)
        if face["owners"]:
            renumber_models(d, arm_obj, face)
        for _bi, _mi, obj in face["owners"]:
            export_mod.stamp_exported_sigma(obj)
            export_mod.stamp_settings_without_cloth(obj)
        export_mod.stamp_numbers_without_donor(d, export_mod.mdl_digest(data), face["owners"])
        restamp_actions(d, arm_obj, path, data)
        export_mod.adopt_objects(arm_obj, [obj for _bi, _mi, obj in face["owners"]])
        export_mod.forget_copies(arm_obj)
        arm_obj[export_mod.FILE_CHAIN] = [r.name for r in d.includes]
        if mesh_objs:
            arm_obj[export_mod.WRITTEN_ANEW_KEY] = export_mod.mdl_digest(data)
    else:
        export_mod.stamp_copy_bones(d, None, arm_obj, data)
        if arm_obj.get("vtmb_source"):
            names = [""] * len(d.anims)
            for (name, _i), a in export_mod.imported_anims_written(
                    arm_obj, d.actions_written).items():
                names[a] = name
            export_mod.stamp_copy_anims(arm_obj, data, names,
                                        {a: act for act, a in d.actions_written})
            export_mod._stamp_names_in_copy(arm_obj, export_mod.COPY_SEQS_KEY, data, d.seq_srcs)
    return {"bytes": len(data), "vtx_bytes": len(vtx),
            "renumbered": is_over_import and bool(mesh_objs),
            "deleted_names": d.file_bones.deleted_names, "deleted_groups": deleted_groups,
            "vtx2_bytes": st["dx7_2bone"]["bytes"], "vtx2_groups": st["dx7_2bone"]["groups"],
            "bones": len(d.bones), "phy": phy,
            "hull_inverted": export_mod.inverted_axes(d),
            "with_root_motion": moved, "unfitted": unfitted,
            "unkeepable": unkeepable, "unkeyed_pose": d.unkeyed_pose,
            "moving_object": d.moving_object, "unwritable": d.unwritable,
            "scaling_object": d.scaling_object, "scaled_motion": d.scaled_motion,
            "lost_curves": d.lost_curves, "unsure_curves": d.unsure_curves,
            "bodyparts": len(d.bodyparts), "materials": len(d.textures),
            "remodelled": [(_model_name(d.bodyparts[bi].kids[mi]), (bi, mi))
                           for bi, mi in sorted(face["old_model_names"])],
            # Every material here is one this export added -- there is no donor to have
            # carried a texture record -- so the caller writing .vmt files needs the names
            # and not only the count, and taking them off d.textures is what stops the
            # list drifting from what add_material actually put in the file.
            "material_names": [r.name for r in d.textures],
            # `$iris` is not derivable from the record, so an eye mesh's `.vmt` is copied
            # from its import's and a name only an eyeball record carries gets none.
            "eye_materials": eye_materials(d, face["materials"]),
            "eye_mesh_materials": eye_mesh_materials(d),
            "flexes": face["flexes"], "flex_records": face["flex_records"],
            "flex_undriven": build_mod.undriven_flexes(d),
            "flex_controllers": face["controllers"], "flex_rules": face["rules"],
            "eyeballs": face["eyeballs"], "mouths": face["mouth"],
            "eye_unmeshed": face["unmeshed"], "eye_empties": face["eye_empties"],
            "eye_radius_keys": face["radius_keys"], "eye_lid_targets": face["lid_targets"],
            "anims": len(d.anims), "seqs": len(d.seqs),
            # Skipped: labels no written action reaches.
            "seqs_imported": seqs["imported"], "seqs_from_stash": seqs["written"],
            "seqs_skipped": seqs["skipped"], "seqs_no_weight": seqs["no_weight"],
            "events_outside": seqs["events_outside"],
            "poseparams": len(d.poseparams),
            "includes": len(d.includes),
            "springs": len(d.springbones), "springs_written": d.springs_written,
            "cloth_volumes": d.cloth_volumes,
            "cloth_volumes_of_older_version": d.volume_centres.report(is_over_import),
            "cloth_two_bone": d.cloth_two_bone, "boxes_grown": d.boxes_grown,
            "hitboxes": sum(len(r.kids) for r in d.hitboxsets),
            "faces": st["tris_out"], "verts": st["verts_out"],
            "model_verts": sum(len(x.extra.get("tangents") or b"") // 16
                               for bp in d.bodyparts for x in bp.kids),
            "kept": kept, "crowded": crowded,
            "unskinned": unskinned, "dropped": dict(d.dropped),
            "cloths": cloths, "cloth_box_off": [
                o.name for o in mesh_objs if has_cloth_with_box_off(o)],
            "joined_garments": face.get("joined_garments") or [],
            "ignored_pins": face.get("ignored_pins") or [],
            "joined_by_face": face.get("joined_by_face") or [],
            "pins_with_vertex_taken_out": face["pins_with_vertex_taken_out"],
            "cloth_flexed": build_mod.flexed_cloth_vertices(
                d, export_mod.vtx_mod.Vtx(path, vtx)),
            "stray_groups": stray, "stray_text": face["stray_text"],
            "bound_to_neighbours": face["bound_to_neighbours"],
            "scene_hitboxes": hbox[0:2], "refit_hitboxes": hbox[2],
            "lods": st["lods"], "meshless": face["meshless"],
            "models_without_mesh": face.get("models_without_mesh") or [],
            "seams": face["seams"], "normals_past_limit": face.get("normals_past_limit") or [],
            "skin_families": face["skin_families"]}

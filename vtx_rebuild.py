#!/usr/bin/env python3
"""Re-emit a .vtx from its own geometry, taking bone bindings from the paired .mdl. No bpy.

`rebuild` discards the donor's strips and vertex records and builds new ones, so it
exercises everything `vtx_write` decides -- the strip partition, the hardware bone slots and
the bone state changes that name them, where `vtx_write` alone only relays out what it
parsed. That makes it the corpus comparison; it is not what an exporter calls.

`revise` is, and does the opposite: it keeps every strip group the edit did not touch, byte
for byte as the compiler emitted it, and re-emits only the cells named. LOD 0 only. A named
mesh is dealt out again by the rule the shipped files follow -- a triangle with a corner in
the mesh's cloth binding to the cloth group, the rest by `vtx_write.assign_groups`,
studiomdl's four passes -- and its groups follow, growing or shrinking in number.

`seed` and `scratch` write a .vtx for a model that never had one, in either flavour.
"""

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mdl as M
    import vtx as R
    import vtx_write as W
else:
    from . import mdl as M
    from . import vtx as R
    from . import vtx_write as W

FLEXED_HW = W.SG_IS_FLEXED | W.SG_IS_HW_SKINNED


def vertex_bones(mesh, orig_ids, verts):
    """Group-local vertex -> its .mdl bones, in the .mdl's own order.

    The table at StudioRender.dll+0x6ce30 pairs hardware slot i with weight i, so sorting
    or deduplicating here binds a bone to another bone's weight.
    """
    out = {}
    for v, orig in enumerate(orig_ids):
        i = mesh.vertexoffset + orig
        if not 0 <= i < len(verts):
            raise ValueError("origMeshVertID %d is outside the mesh" % orig)
        vert = verts[i]
        # numbones 0 stays 0: a rigid prop's records bind nothing and its strip carries
        # no bone state changes. Forcing a bone here gains one the donor never had.
        n = min(4, vert.numbones)
        out[v] = list(vert.bones[:n])
    return out


def rebuild(mdl_path, vtx_path, keep=None):
    """Rebuild every strip group of one .vtx. `keep(triangles)` may drop faces.

    Returns (new bytes, stats). Raises if the .mdl and .vtx disagree about a mesh.
    """
    m = M.Mdl(mdl_path)
    reader = R.Vtx(vtx_path)
    v = W.VtxFile(vtx_path)
    fixed = os.path.basename(vtx_path).endswith(".dx7_2bone.vtx")
    if len(reader.groups) != sum(len(mesh.groups)
                                 for bp in v.bodyparts for mo in bp.models
                                 for lod in mo.lods for mesh in lod.meshes):
        raise ValueError("%s: reader and writer disagree on strip group count"
                         % os.path.basename(vtx_path))
    cache = {}
    st = dict(groups=0, tris_in=0, tris_out=0, verts_in=0, verts_out=0, strips=0)
    ri = 0
    for i, bp in enumerate(v.bodyparts):
        if i >= len(m.bodyparts):
            raise ValueError("%s has more bodyparts than the .mdl" % vtx_path)
        for j, model in enumerate(bp.models):
            src_model = m.bodyparts[i].models[j]
            # Keyed by both indices: Model.index counts within its bodypart, so a file
            # with two bodyparts would otherwise read the wrong one's vertices.
            if (i, j) not in cache:
                cache[i, j] = m.vertices(src_model)
            verts = cache[i, j]
            for lod in model.lods:
                for k, mesh in enumerate(lod.meshes):
                    if k >= len(src_model.meshes):
                        raise ValueError("%s has more meshes than the .mdl" % vtx_path)
                    src_mesh = src_model.meshes[k]
                    for grp in mesh.groups:
                        sg = reader.groups[ri]
                        ri += 1
                        if not grp.numverts:
                            continue
                        orig_ids = grp.orig_vert_ids()
                        tris = [tuple(t) for t in reader.triangles(sg)]
                        st["tris_in"] += len(tris)
                        st["verts_in"] += grp.numverts
                        if keep is not None:
                            tris = keep(tris)
                        vb = vertex_bones(src_mesh, orig_ids, verts) \
                            if grp.flags & W.SG_VERTS_ARE_BONED else None
                        W.rebuild_group(grp, orig_ids, tris, vb,
                                        max_bones=v.maxbones_strip,
                                        max_per_vert=v.maxbones_vert,
                                        fixed_function=fixed)
                        st["tris_out"] += len(grp.indices) // 3
                        st["verts_out"] += grp.numverts
                        st["strips"] += len(grp.strips)
                        st["groups"] += 1
    return v.to_bytes(), st


def _canon(tri):
    """One triangle as a rotation starting at its lowest corner, so two spellings of the
    same face compare equal while a reversed winding still does not."""
    t = tuple(tri)
    i = t.index(min(t))
    return t[i:] + t[:i]


def _same_faces(a, b):
    return sorted(_canon(t) for t in a) == sorted(_canon(t) for t in b)


def _kind(g):
    return (bool(g.flags & W.SG_IS_HW_SKINNED), bool(g.flags & W.SG_IS_FLEXED),
            bool(g.flags & W.SG_IS_CLOTH))


def _format_bits(v, mesh, lod):
    """The vertex-format bit a new group of this mesh takes, and the file's `+0x07` byte.

    The format bit is one value per mesh in every shipped file, and `+0x07` is padding
    constant within a file, so any group supplies it. A file with no group, which an emptied
    model leaves, takes `seed`'s.
    """
    fmt = W.SG_VERTS_ARE_BONED | W.SG_VERTS_ARE_PLAIN
    near = list(mesh.groups) + [g for e in lod.meshes for g in e.groups]
    every = [g for bp in v.bodyparts for mo in bp.models for lo in mo.lods
             for e in lo.meshes for g in e.groups]
    for g in near + every:
        if g.flags & fmt:
            return g.flags & fmt, g.unk07
    return W.SG_VERTS_ARE_BONED, 0


def _cloth_row(src_mesh, li):
    """The written mesh's cloth binding for LOD `li`, {} where it binds nothing there.

    Row `li` of the binding belongs to LOD `li` of the .vtx: every shipped cloth-flagged
    strip group, 183 over both flavours, sits in a LOD whose row is non-empty.
    """
    rows = src_mesh.clothbind or []
    return rows[li] if li < len(rows) else {}


def _donor_groups(reader, mesh, ri):
    """Each strip group of `mesh` as (group, mesh-local vertex ids, group-local triangles),
    `ri` being the reader's index of the mesh's first group."""
    out = []
    for n, grp in enumerate(mesh.groups):
        if not grp.numverts:
            out.append((grp, [], []))
            continue
        out.append((grp, grp.orig_vert_ids(),
                    [tuple(t) for t in reader.triangles(reader.groups[ri + n])]))
    return out


def _unflexed_flex_verts(src_mesh, donor):
    """The vertices a flex record of the written mesh names that a donor group without
    SG_IS_FLEXED draws. An eyeball mesh, which the engine morphs whole, has none."""
    if src_mesh.materialtype == 1 or not src_mesh.flexes:
        return set()
    plain = set(ids[x] for g, ids, tris in donor if not g.flags & W.SG_IS_FLEXED
                for t in tris for x in t)
    return set(va.index for f in src_mesh.flexes for va in f.verts) & plain


def _multibone_flexed_hw(src_mesh, donor, verts, max_per_vert):
    """Whether a donor group flagged flexed and hardware-skinned has a triangle whose
    corners, as the written model binds them, name more than one bone, which
    `rebuild_group` cannot build there."""
    for g, ids, tris in donor:
        if g.flags & FLEXED_HW != FLEXED_HW or not tris:
            continue
        vb = vertex_bones(src_mesh, ids, verts)
        if any(len(set(b for x in t for b in vb[x][:max_per_vert])) > 1 for t in tris):
            return True
    return False


def unflexed_meshes(mdl, vtx_path, drop=None):
    """The LOD-0 cells (bodypart, model, donor mesh index) that `revise` deals out again
    for `_unflexed_flex_verts`, in a LOD with a flagged group. `drop` is as `revise` takes."""
    reader = R.Vtx(vtx_path)
    v = W.VtxFile(vtx_path)
    out, ri = [], 0
    for i, bp in enumerate(v.bodyparts):
        for j, model in enumerate(bp.models):
            src_model = mdl.bodyparts[i].models[j]
            gone = (drop or {}).get((i, j)) or set()
            for li, lod in enumerate(model.lods):
                flagged = any(g.flags & W.SG_IS_FLEXED for e in lod.meshes for g in e.groups)
                for k, mesh in enumerate(lod.meshes):
                    if li == 0 and flagged and k not in gone:
                        src_mesh = src_model.meshes[k - sum(1 for g in gone if g < k)]
                        if _unflexed_flex_verts(src_mesh, _donor_groups(reader, mesh, ri)):
                            out.append((i, j, k))
                    ri += len(mesh.groups)
    return out


def _repartition(mesh, src_mesh, new, verts, v, lod, fixed_function, force_no_flex,
                 i, j, k, li=0):
    """New triangles dealt out over one mesh's strip groups, as [(group, triangles)].

    A triangle with a corner in LOD `li`'s cloth binding goes to the cloth group, placed
    ahead of the software unflexed pass or last; the rest go through `assign_groups`.
    A pass the donor lacks gets a new group, and a donor group no pass needs is dropped.
    """
    n = src_mesh.numvertices
    for t in new:
        for x in t:
            if not 0 <= x < n:
                raise ValueError("origMeshVertID %d is outside bodypart %d model %d mesh "
                                 "%d, which has %d vertices" % (x, i, j, k, n))
    row = _cloth_row(src_mesh, li)
    drape = [t for t in new if any(x in row for x in t)]
    rest = [t for t in new if not any(x in row for x in t)]
    flexed = set()
    for f in src_mesh.flexes:
        for va in f.verts:
            flexed.add(va.index)
    vb, vw = {}, {}
    for t in rest:
        for x in t:
            if x in vb:
                continue
            vert = verts[src_mesh.vertexoffset + x]
            vb[x] = list(vert.bones[:min(4, vert.numbones)])
            vw[x] = list(vert.weights)
    passes = [(hw, fx, False, t) for hw, fx, t in
              W.assign_groups(rest, flexed, vb, vw, v.maxbones_tri, v.maxbones_vert,
                              fixed_function, force_no_flex)]
    if drape:
        at = next((q for q, p in enumerate(passes) if not p[0] and not p[1]),
                  len(passes))
        passes.insert(at, (False, False, True, drape))
    spare = list(mesh.groups)
    out = []
    for hw, fx, cloth, tris in passes:
        g = next((g for g in spare if _kind(g) == (hw, fx, cloth)), None)
        if g is not None:
            spare.remove(g)
        else:
            fmt, pad = _format_bits(v, mesh, lod)
            g = W.Group(fmt | (W.SG_IS_HW_SKINNED if hw else 0)
                        | (W.SG_IS_FLEXED if fx else 0)
                        | (W.SG_IS_CLOTH if cloth else 0), pad)
        out.append((g, tris))
    return out


def _added_mesh(v, lod, src_mesh, verts, tris, st, fixed_function, force_no_flex, i, j, k):
    """A mesh the donor's .vtx has not got, its triangles dealt out over new groups."""
    mesh = W.Mesh(0)
    dealt = _repartition(mesh, src_mesh, tris, verts, v, lod, fixed_function, force_no_flex,
                         i, j, k)
    mesh.groups[:] = [g for g, _t in dealt]
    cells = []
    for g, mine in dealt:
        st["revised"] += 1
        orig = sorted(set(x for t in mine for x in t))
        local = dict((o, n) for n, o in enumerate(orig))
        cells.append((g, orig, [tuple(local[x] for x in t) for t in mine]))
    _fill(v, mesh, src_mesh, verts, cells, st, fixed_function)
    return mesh


def revise(mdl, vtx_path, faces, fixed_function=None, lod0_only=False, drop=None,
           meshes_to_redeal=None):
    """One .vtx re-emitted with new triangles for the cells named and the rest untouched.

    `mdl` is the model as it will be written, since a changed mesh's bone bindings come out
    of it; `faces` is {(bodypart, model, mesh): [(a, b, c), ...]} into that mesh's own
    vertices. A cell not named keeps the donor's own triangles, which `rebuild` reproduces
    byte for byte, so editing one mesh leaves every other alone.

    Only LOD 0 is revised from `faces`; the lower LODs keep their own triangles, which
    stay valid because an addition never moves an original vertex id. A mesh whose donor
    groups include a cloth-flagged one while the written model binds none of its vertices
    in that LOD's row is dealt out again in every LOD, keeping its triangles. So is a mesh
    a flex record of which names a vertex that a donor group without SG_IS_FLEXED draws, in
    a LOD with a flagged group, since the engine morphs only those (`st["redealt_unflexed"]`),
    and one whose flexed hardware-skinned group has a triangle the written model binds to
    more than one bone, which such a strip cannot draw (`st["redealt_multibone"]`), and
    every mesh `meshes_to_redeal` names, {(bodypart, model, mesh)} by the donor's numbering,
    whose vertices the written model weights to other bones
    (`st["redealt_changed_binding"]`).

    `lod0_only` is for an export that cuts the file to one LOD next, which a renumbering rebuild
    forces: there the lower LODs name vertices by the donor's numbering, so they are left
    as read and not rebuilt against the written model, whose vertex at the same index is
    another one.

    A named mesh whose triangles differ from the donor's is dealt out by `_repartition`,
    and its strip groups become the passes that rule asks for, so their number and kind
    can change.

    `drop` is {(bodypart, model): {donor mesh index}} for meshes `mdl_build.drop_meshes`
    took out of the .mdl; they leave every LOD here too. `faces` stays keyed by the donor's
    mesh index, and the written model's mesh is the donor's less those dropped ahead of it.
    A mesh past the donor's is one `mdl_build.add_mesh_to_model` added. LOD 0 draws it.

    The .mdl's checksum is written through unchanged: the pair only has to agree with each
    other, and both files are written together.
    """
    reader = R.Vtx(vtx_path)
    v = W.VtxFile(vtx_path)
    if lod0_only:
        v.unshare_lod0()
    if fixed_function is None:
        fixed_function = os.path.basename(vtx_path).endswith(".dx7_2bone.vtx")
    st = dict(groups=0, revised=0, tris_out=0, verts_out=0, strips=0, boned=0,
              redealt_unflexed=0, redealt_multibone=0,
              redealt_changed_binding=0)
    ri = 0
    for i, bp in enumerate(v.bodyparts):
        for j, model in enumerate(bp.models):
            src_model = mdl.bodyparts[i].models[j]
            verts = mdl.vertices(src_model)
            gone = (drop or {}).get((i, j)) or set()
            for li, lod in enumerate(model.lods):
                new_ks = [k for k in range(len(lod.meshes), len(src_model.meshes) + len(gone))
                          if k not in gone]
                if li and lod0_only:
                    ri += sum(len(e.groups) for e in lod.meshes)
                    lod.meshes[:] = [e for k, e in enumerate(lod.meshes) if k not in gone]
                    lod.meshes.extend(W.Mesh(0) for _k in new_ks)
                    continue
                # Read off the donor before any mesh of this LOD is re-dealt: a mesh gaining
                # a flexed group would otherwise change it for the meshes after.
                force_no_flex = not any(g.flags & W.SG_IS_FLEXED
                                        for e in lod.meshes for g in e.groups)
                for k, mesh in enumerate(lod.meshes):
                    if k in gone:
                        ri += len(mesh.groups)
                        continue
                    src_mesh = src_model.meshes[k - sum(1 for g in gone if g < k)]
                    # LOD 0 only. A lower LOD draws a subset of the same mesh vertices by
                    # their original ids, so an edit that adds vertices leaves its
                    # triangles valid, and handing it LOD 0's would replace it with them.
                    new = faces.get((i, j, k)) if li == 0 else None
                    donor = _donor_groups(reader, mesh, ri)
                    ri += len(mesh.groups)
                    # The comparison is in mesh-local indices, which is what the caller
                    # speaks; `rebuild_group` wants the group-local ones kept above.
                    flat = [tuple(ids[x] for x in t) for _g, ids, ts in donor for t in ts]
                    if new is not None and _same_faces(flat, new):
                        new = None
                    if new is None and not _cloth_row(src_mesh, li) and any(
                            g.flags & W.SG_IS_CLOTH for g, _i, _t in donor):
                        # The model as written binds no vertex of this mesh in this LOD's
                        # row -- its cloth object was removed -- so the cloth group's
                        # triangles are dealt out again over the plain passes.
                        new = flat
                    if (new is None and not force_no_flex
                            and _unflexed_flex_verts(src_mesh, donor)):
                        new = flat
                        st["redealt_unflexed"] += 1
                    if new is None and _multibone_flexed_hw(src_mesh, donor, verts,
                                                            v.maxbones_vert):
                        new = flat
                        st["redealt_multibone"] += 1
                    if new is None and (i, j, k) in (meshes_to_redeal or ()):
                        new = flat
                        st["redealt_changed_binding"] += 1
                    if new is None:
                        cells = [(g, ids, tris) for g, ids, tris in donor if g.numverts]
                    else:
                        dealt = _repartition(mesh, src_mesh, new, verts, v, lod,
                                             fixed_function, force_no_flex, i, j, k,
                                             li=li)
                        if not dealt and mesh.groups:
                            # Every triangle deleted leaves one empty group.
                            dealt = [(mesh.groups[0], [])]
                        mesh.groups[:] = [g for g, _t in dealt]
                        cells = []
                        for g, mine in dealt:
                            st["revised"] += 1
                            orig = sorted(set(x for t in mine for x in t))
                            local = dict((o, m) for m, o in enumerate(orig))
                            cells.append((g, orig, [tuple(local[x] for x in t)
                                                    for t in mine]))
                    _fill(v, mesh, src_mesh, verts, cells, st, fixed_function)
                added = [_added_mesh(v, lod, src_model.meshes[k - sum(1 for g in gone if g < k)],
                                     verts, (faces.get((i, j, k)) or []) if li == 0 else [],
                                     st, fixed_function, force_no_flex, i, j, k)
                         for k in new_ks]
                lod.meshes[:] = [e for k, e in enumerate(lod.meshes) if k not in gone] + added
    # A bodypart past the donor's is one `mdl_build.add_model` appended, given one LOD.
    for i in range(len(v.bodyparts), len(mdl.bodyparts)):
        bp = W.BodyPart()
        for j, src_model in enumerate(mdl.bodyparts[i].models):
            verts = mdl.vertices(src_model)
            lod = W.Lod(0.0)
            for k, src_mesh in enumerate(src_model.meshes):
                lod.meshes.append(_added_mesh(
                    v, lod, src_mesh, verts, faces.get((i, j, k)) or [], st, fixed_function,
                    False, i, j, k))
            bp.models.append(W.Model([lod]))
        v.bodyparts.append(bp)
    return v.to_bytes(), st


def _binds_off_bone0(src_mesh, orig_ids, verts):
    """Whether a vertex of these binds a bone other than 0 at a weight above zero."""
    for orig in orig_ids:
        i = src_mesh.vertexoffset + orig
        if not 0 <= i < len(verts):
            continue
        vert = verts[i]
        if any(vert.bones[q] != 0 and vert.weights[q] > 0.0
               for q in range(min(4, vert.numbones))):
            return True
    return False


def _fill(v, mesh, src_mesh, verts, cells, st, fixed_function=False):
    """Each strip group of `cells`, which `mesh` holds, rebuilt from its (group, vertex ids,
    triangles).

    A 2-byte group's strips carry no bone state change, and every shipped one binds bone 0
    alone -- 6503 groups over the `.dx80.vtx` files, none binding another bone -- so a group
    whose vertices now bind another bone becomes 12-byte boned, as all 773 shipped
    multi-bone filetype-0 models store theirs. `st["boned"]` counts them.

    A group past `W.MAX_TRIANGLES_PER_STRIP_GROUP` triangles becomes several of its flags,
    inserted after it in `mesh`. StudioRender draws each alone (2003 `r_studio.cpp:455`).
    """
    for grp, orig, tris in cells:
        if (not grp.flags & W.SG_VERTS_ARE_BONED
                and _binds_off_bone0(src_mesh, orig, verts)):
            grp.flags = (grp.flags & ~W.SG_VERTS_ARE_PLAIN) | W.SG_VERTS_ARE_BONED
            st["boned"] += 1
        parts = [(grp, orig, tris)]
        if len(tris) > W.MAX_TRIANGLES_PER_STRIP_GROUP:
            parts = []
            for s in range(0, len(tris), W.MAX_TRIANGLES_PER_STRIP_GROUP):
                run = tris[s:s + W.MAX_TRIANGLES_PER_STRIP_GROUP]
                ids = sorted(set(x for t in run for x in t))
                local = dict((o, n) for n, o in enumerate(ids))
                g = W.Group(grp.flags, grp.unk07) if parts else grp
                parts.append((g, [orig[x] for x in ids],
                              [tuple(local[x] for x in t) for t in run]))
            at = mesh.groups.index(grp) + 1
            mesh.groups[at:at] = [g for g, _ids, _t in parts[1:]]
        for g, ids, run in parts:
            vb = (vertex_bones(src_mesh, ids, verts)
                  if g.flags & W.SG_VERTS_ARE_BONED else None)
            W.rebuild_group(g, ids, run, vb, max_bones=v.maxbones_strip,
                            max_per_vert=v.maxbones_vert, fixed_function=fixed_function)
            st["tris_out"] += len(g.indices) // 3
            st["verts_out"] += g.numverts
            st["strips"] += len(g.strips)
            st["groups"] += 1


# The header's (vertCacheSize, maxBonesPerStrip, maxBonesPerTri, maxBonesPerVert) per
# flavour, the arguments `optimize.cpp WriteOptimizedFiles` hands `OptimizeFromStudioHdr`
# (vtx-format.md section 6b). The shipped headers carry 16/2/2/2 on 4443 of 4444
# `.dx7_2bone.vtx` at version 107; `apple_monitor_screen`'s carries the `.dx80.vtx` one.
FLAVOUR_LIMITS = {"dx80": (24, 16, 9, 3), "dx7_2bone": (16, 2, 2, 2)}
# The flavour studiomdl writes with usesFixedFunction set: no bone influence reduced, and
# a triangle over the two-bone budget goes to a software group (`optimize.cpp:1093`).
FIXED_FUNCTION = ("dx7_2bone",)


def seed(mdl, checksum, boned=True, flavour="dx80"):
    """A structurally valid .vtx for `mdl` with every strip group empty.

    `VtxFile` only ever parses, so a model that never had a .vtx has nothing to hand it.
    This is the smallest file with the right tree: one LOD, one group per mesh, all counts
    zero.  `_layout` treats a zero-count array as fresh and appends it, so filling the
    groups afterwards with `rebuild_group` grows the file rather than colliding with it.
    The header's four limits are `FLAVOUR_LIMITS[flavour]`.
    """
    import struct as _s
    parts = []
    for bp in mdl.bodyparts:
        parts.append([[(getattr(e, "cloth", False), getattr(e, "materialtype", 0))
                       for e in m.meshes] for m in bp.models])

    out = bytearray()
    flags = W.SG_VERTS_ARE_BONED if boned else W.SG_VERTS_ARE_PLAIN
    if boned:
        flags |= W.SG_IS_HW_SKINNED
    out += _s.pack("<iiHHiiiiii", W.VTX_VERSION, *FLAVOUR_LIMITS[flavour], checksum, 1, 0,
                   len(parts), W.HEADER_SIZE)
    bpo = W.HEADER_SIZE
    out += b"\0" * (len(parts) * W.BODYPART_STRIDE)
    for i, models in enumerate(parts):
        mo = len(out)
        _s.pack_into("<2i", out, bpo + i * W.BODYPART_STRIDE,
                     len(models), mo - (bpo + i * W.BODYPART_STRIDE))
        out += b"\0" * (len(models) * W.MODEL_STRIDE)
        for j, kinds in enumerate(models):
            nmesh = len(kinds)
            lo = len(out)
            _s.pack_into("<2i", out, mo + j * W.MODEL_STRIDE, 1,
                         lo - (mo + j * W.MODEL_STRIDE))
            out += b"\0" * W.LOD_STRIDE
            eo = len(out)
            _s.pack_into("<2if", out, lo, nmesh, eo - lo, 0.0)
            out += b"\0" * (nmesh * W.MESH_STRIDE)
            for k in range(nmesh):
                go = len(out)
                # Every shipped materialtype-1 mesh carries 2, every LOD, both flavours.
                # TEETH is unreachable: no texture written without a donor has flags.
                _s.pack_into("<hhi", out, eo + k * W.MESH_STRIDE, 1,
                             W.MESH_IS_EYES if kinds[k][1] else 0,
                             go - (eo + k * W.MESH_STRIDE))
                # A cloth mesh is drawn by the ProcessMesh*_Cloth_* half of
                # g_SoftwareProcessFunc, and StudioRender picks that half only when bit
                # 0x04 has reached the runtime mesh's +0x0c: 0x2c01ab31 tests the byte and
                # 0x2c01ab40 adds 24 to the table index.  Without it the mesh draws from
                # the skinned vertices and the simulated particles never reach the screen.
                # It also cannot be hardware-skinned -- no shipped group carries 0x02 and
                # 0x04 together, over 38 707 groups.
                f = flags
                if kinds[k][0]:
                    f = (f | W.SG_IS_CLOTH) & ~W.SG_IS_HW_SKINNED
                out += _s.pack("<3hBB3i", 0, 0, 0, f, 0,
                               W.GROUP_STRIDE, W.GROUP_STRIDE, W.GROUP_STRIDE)
    # materialReplacementListOffset is indexed unconditionally, so 0 is not "absent": the
    # engine reads the version field as numReplacements and walks off the file.
    _s.pack_into("<i", out, 0x18, len(out))
    out += b"\0" * W.MATREPL_STRIDE
    return W.VtxFile(path="<seed>", data=bytes(out))


def scratch(mdl, faces, checksum=None, flavour="dx80"):
    """Emit a .vtx from nothing for a model that has none.

    `faces[bodypart][model][mesh]` is triangles as indices into that mesh's own vertices.
    In `.dx80.vtx` a mesh no flex moves keeps the one group `seed` gave it; a mesh a flex
    moves is dealt out by `_repartition`, since the engine morphs only a group flagged
    `SG_IS_FLEXED` (`r_studiodraw.cpp:1437`). `st["flexed"]` counts those groups. A cloth
    mesh with a triangle the cloth binds no corner of is dealt out too.

    In `.dx7_2bone.vtx` every mesh but a cloth one is dealt out, fixed-function: a
    triangle whose corners bind more than two bones, or a vertex more than two, cannot be
    hardware-skinned under its header and goes to a software group, as studiomdl puts it
    (`vtx-format.md` section 6b, `pisha.mdl`'s third group). A cloth mesh keeps its one
    cloth group, as in `.dx80.vtx`.
    """
    fixed = flavour in FIXED_FUNCTION
    v = seed(mdl, mdl.checksum if checksum is None else checksum, flavour=flavour)
    st = dict(groups=0, tris_out=0, verts_out=0, strips=0, boned=0, flexed=0)
    for i, bp in enumerate(v.bodyparts):
        for j, model in enumerate(bp.models):
            src_model = mdl.bodyparts[i].models[j]
            verts = mdl.vertices(src_model)
            for lod in model.lods:
                for k, mesh in enumerate(lod.meshes):
                    src_mesh = src_model.meshes[k]
                    tris = [tuple(t) for t in faces[i][j][k]]
                    dealt = [(mesh.groups[0], tris)]
                    cloth = bool(mesh.groups[0].flags & W.SG_IS_CLOTH)
                    row = _cloth_row(src_mesh, 0) if cloth else ()
                    unbound = cloth and any(not any(x in row for x in t) for t in tris)
                    if tris and (src_mesh.flexes or (fixed and not cloth) or unbound):
                        dealt = _repartition(mesh, src_mesh, tris, verts, v, lod, fixed,
                                             False, i, j, k)
                        mesh.groups[:] = [g for g, _t in dealt]
                        st["flexed"] += sum(1 for g, _t in dealt
                                            if g.flags & W.SG_IS_FLEXED)
                    cells = []
                    for g, mine in dealt:
                        orig = sorted(set(x for t in mine for x in t))
                        local = dict((o, n) for n, o in enumerate(orig))
                        cells.append((g, orig, [tuple(local[x] for x in t) for t in mine]))
                    _fill(v, mesh, src_mesh, verts, cells, st, fixed)
    return v.to_bytes(), st


def is_current(mdl, vtx_path, faces):
    """Whether the `.vtx` at `vtx_path`, of one LOD, draws `faces`, `revise`'s, in strip groups
    and over bones that `revise` would leave as they are for `mdl`."""
    if W.vtx_fault(mdl, mdl.path, vtx_path) is not None:
        return False
    try:
        data, st = revise(mdl, vtx_path, faces)
    except ValueError:  # a limit of the format that only the new strips pass
        return False

    def bones(vtxfile):
        """`resolved_skin` without the order of a record's bones, which differs in 1 shipped
        .dx7_2bone.vtx of 8 from the one `revise` writes."""
        return {k: {frozenset(ids) for ids in v} for k, v in resolved_skin(vtxfile).items()}
    return not (st["revised"] or st["boned"]) and (
        bones(W.VtxFile(vtx_path)) == bones(W.VtxFile(data=data)))


def resolved_skin(vtxfile):
    """origMeshVertID -> the set of real bone tuples its records resolve to.

    Under SG_IS_HW_SKINNED a record names hardware slots and only the strip's bone state
    changes say which bone a slot holds; without it the record names .mdl bones outright.
    Two files that disagree on slot numbering but agree here bind the same bones.
    """
    import struct
    out = {}
    gi = 0
    for bp in vtxfile.bodyparts:
        for mo in bp.models:
            for lod in mo.lods:
                for mesh in lod.meshes:
                    for g in mesh.groups:
                        gi += 1
                        if not (g.flags & W.SG_VERTS_ARE_BONED):
                            continue
                        hw = bool(g.flags & W.SG_IS_HW_SKINNED)
                        for s in g.strips:
                            slot = dict(s.bone_state)
                            for x in range(s.first_vert,
                                           min(s.first_vert + s.num_verts, g.numverts)):
                                r = struct.unpack_from("<6h", g.verts, x * 12)
                                n = W.bone_map_numbones(r[0])
                                ids = [slot.get(b) for b in r[1:1 + n]] if hw \
                                    else list(r[1:1 + n])
                                out.setdefault((gi, r[5]), set()).add(tuple(ids))
    return out


def face_multiset(reader):
    """Triangles as sorted origMeshVertID triples, per strip group."""
    import collections
    out = collections.Counter()
    for gi, sg in enumerate(reader.groups):
        ids = reader.orig_vert_ids(sg)
        for t in reader.triangles(sg):
            out[(gi, tuple(sorted(ids[x] for x in t)))] += 1
    return out

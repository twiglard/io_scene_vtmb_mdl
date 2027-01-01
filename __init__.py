"""Blender addon: import Vampire: The Masquerade - Bloodlines models (MDL v2531).

Run selfcheck.py under plain Python for the format check; it needs no Blender.
"""

bl_info = {
    "name": "VTMB Model (MDL v2531)",
    "author": "Claude Opus 5 xhigh / Twiglard",
    "blender": (3, 0, 0),
    "location": "File > Import > VTMB Model (.mdl), File > Export > VTMB Model (.mdl), "
                "File > Export > VTMB Model, no donor (.mdl), Add > VTMB > Bone set",
    # bl_info has no "website"; doc_url is the key that becomes a button.
    "doc_url": "https://rpgcodex.net/",
    "description": "Imports Bloodlines models: skeletons, meshes, materials, animations "
                   "with their included models, flexes, eyeballs, hitboxes, spring bones, "
                   "cloth, collision and ragdolls. Exporting onto the imported file "
                   "writes what changed in the scene and carries the rest of the file "
                   "over. Exporting without a donor writes the .mdl, both .vtx and the "
                   ".phy from the scene alone",
    "version": (0, 2, 52),
    "warning": "Prerelease: no build is released, and 0.2.52 has not had its major test "
               "in Blender yet",
    "category": "Import-Export",
}

from . import (checksum, cloth, mdl, mdl_build, mdl_rebuild, mdl_write, mesh_write,
               normal_table, paths, phy,
               relocs, sections, tth, vfe, vmt_write, vpk, vtx, vtx_rebuild, vtx_write,
               bone_templates, blender_dialogs,
               blender_import, blender_export, blender_flex_preview, blender_scratch,
               blender_templates,
               blender_panel)

import contextlib
import functools
import hashlib
import importlib
import json
import os
import struct
import tempfile
import traceback
import zlib

import bpy
from bpy_extras.io_utils import ExportHelper, ImportHelper

# In the operator title, because the File menu entries pass their own text and a stale
# addon is otherwise indistinguishable from a bug.
VERSION = ".".join(str(x) for x in bl_info["version"])

ACTIVE, ALL, NONE = "~active", "~all", "~none"
SPLIT = 0.34
ROOT_MOTION_LABELS = {"keep": "the file's own blocks",
                      "extract": "the engine carries it",
                      "none": "the skeleton moves",
                      "in_place": "nothing moves"}


def _pair(box, key, value, icon="NONE"):
    row = box.split(factor=SPLIT)
    row.label(text=key)
    row.label(text=value, icon=icon)


def _report_inverted(op, axes):
    if axes:
        op.report({"WARNING"}, "the hull's min is above its max on %s, which 0 of 4445 "
                               "shipped models do; it is written as set" % ", ".join(axes))


def _two_bone_capsule(gi, k, bone0, bone1):
    """The warning for a capsule written with its ends on two bones."""
    return ("cloth capsule %d on model %d has end 0 on %r and end 1 on %r: written, and the "
            "engine moves each end with its own bone, but no shipped capsule spans two bones "
            "-- all 227 hang both ends on one -- so spawn it before trusting it"
            % (k, gi, bone0, bone1))


def _report_older_volumes(op, older):
    """Says what an export did with the cloth volumes an older version of the addon placed."""
    kept, moved = older["kept"], older["moved"]
    if kept:
        is_one = len(kept) == 1
        them = "it" if is_one else "them"
        op.report({"WARNING"},
                  "an older version of this addon drew %d cloth volume empt%s in the wrong "
                  "place. %s written as the imported file has %s, and the scene %s"
                  % (len(kept), "y" if is_one else "ies", "It is" if is_one else "They are",
                     them,
                     "now shows %s where the game does. Move any you had placed by hand back "
                     "onto the body and export again" % them if older["is_in_place"] else
                     "still shows %s in the wrong place. Import the file again to edit %s"
                     % (them, them)))
    if moved:
        is_one = len(moved) == 1
        them = "it" if is_one else "them"
        op.report({"WARNING"},
                  "cloth volume empt%s %s moved after an older version of this addon had drawn "
                  "%s in the wrong place. Written where the scene shows %s, so check %s against "
                  "the body" % ("y" if is_one else "ies",
                                blender_export.listed(map(repr, moved)), them, them, them))


def _cloth_lost(c):
    """What a cloth regeneration dropped, for its report line. Rows and seams are in the
    list because a regeneration emits one row -- mdl_build._rebuild_cloth says why."""
    lost = ", ".join(
        "%d %s" % (c[k], w) for k, w in
        (("particles", "particles"), ("springs", "springs"), ("faces", "faces"),
         ("blends", "blend normals"), ("rows", "further cloth rows"),
         ("seams", "upper seams")) if c.get(k))
    return lost or "nothing"


def _mode_tally(actions):
    """`(label, count)` per root-motion mode present, in `ROOT_MOTION_MODES` order.

    Three or more counts stop reading as a sentence, so the caller joins a short split and
    draws a row each above that.
    """
    got = {}
    for act in actions:
        mode = blender_export.root_motion_mode(
            act, blender_export.PER_ACTION, donor=False, default="extract")
        got[mode] = got.get(mode, 0) + 1
    return [(ROOT_MOTION_LABELS[k], got[k])
            for k in blender_export.ROOT_MOTION_MODES if k in got]


def _normal_path(path):
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _bytes_at(path):
    """What the file at `path` holds, or None."""
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _stamp_vmt(mat, path):
    """Keeps in `mat` that an export wrote its `.vmt` at `path`, and the MD5 of what it wrote:
    `vtmb_written_vmt` is a list of path, MD5, path, MD5 and so on."""
    if mat is None:
        return
    had, now = list(mat.get("vtmb_written_vmt") or ()), _normal_path(path)
    others = [x for k in range(0, len(had), 2) if had[k] != now for x in had[k:k + 2]]
    mat["vtmb_written_vmt"] = others + [now, hashlib.md5(_bytes_at(path)).hexdigest()]


def _write_vmts(context, dirs, dest, names, enabled, texts=None):
    """The `.vmt` for each material the export just added, and what to say about it.

    `texts` is {name: text} for a material whose file is a copy of the one it was imported
    with, from `_copied_vmts` or an eye mesh's from `_eye_vmts`. A text of None writes no
    `.vmt`. For any other name, a new material's, this composes a `VertexLitGeneric` one.

    The directory is the first of `dirs`, because a name resolves against the whole list
    as a cross product and the first is the only one a writer can pick without guessing.
    With no directory at all there is nowhere to put the file and the operator says so
    instead of inventing `models/`.

    `dirs` is passed rather than read off the armature because the two export paths
    disagree about where it comes from: a donor carries its own list and the import stamps
    it, while the no-donor dialog writes whatever its Material dirs field says into the
    file, which is the list the `.vmt` has to sit under.
    """
    where = os.path.join(paths.content_root(dest) or os.path.dirname(dest),
                         paths.MATERIALS_DIR)
    rel = [os.path.join(dirs[0] if dirs else "", n + ".vmt") for n in names]
    if not dirs:
        return "; no material directory, so nothing says where their .vmt go"
    if not enabled:
        return "; write %s to finish them" % ", ".join(
            (paths.MATERIALS_DIR + "/" + r).replace("\\", "/") for r in rel)
    wrote, kept, left, odd = [], [], [], []
    for name, r in zip(names, rel):
        if name in (texts or {}) and texts[name] is None:
            left.append((paths.MATERIALS_DIR + "/" + r).replace("\\", "/"))
            continue
        path = os.path.join(where, r)
        text = ((texts or {}).get(name)
                or vmt_write.vmt_text(vmt_write.texture_path(dirs[0], name)))
        try:
            if vmt_write.write_vmt(path, text):
                wrote.append(r)
                _stamp_vmt(bpy.data.materials.get(name), path)
            else:
                kept.append(r)
        except UnicodeEncodeError as exc:
            odd.append("%s, for the letter %r" % (name, text[exc.start]))
    out = ""
    if odd:
        out += "; no .vmt written with a letter that it can't hold: " + ", ".join(odd)
    if wrote:
        out += "; wrote %d .vmt under %s" % (len(wrote), where)
    if kept:
        out += "; %d .vmt already existed and were left alone" % len(kept)
    if left:
        out += "; no .vmt written for %d eye material%s, as answered: write %s by hand" % (
            len(left), "" if len(left) == 1 else "s", ", ".join(left))
    return out


def _roots(context, arm_obj, filepath):
    """The written file's own tree, then the armature's source, each with the preferences'
    mods: a `.vmt` the export reads may sit in either."""
    game_root, mods, extract = _prefs(context)
    roots = []
    for anchor in (filepath, arm_obj.get("vtmb_source") or ""):
        for r in paths.roots(anchor, game_root, mods, extract):
            if r not in roots:
                roots.append(r)
    return roots


def _lid_targets_text(name, has_lids):
    if has_lids:
        return ("%r has lid flexes and no aim points. All 602 shipped records carry both or "
                "neither, so this one is written as the scene has it and no shipped file "
                "looks like it" % name)
    return ("%r has aim points and no lid flexes, so they were written as zero, as on the "
            "210 shipped records with no lid flexes" % name)


def _report_lid_targets_of_joined_head(op, rows):
    for name, model, is_found in rows:
        if model is not None:
            op.report({"INFO"}, "%s: its eyelids are those of model %r now, so that model's Upper "
                                "aim and Lower aim are written" % (name, model))
        elif is_found:
            op.report({"INFO"}, "%s: its eyelids are those of a joined mesh now, so the Upper aim "
                                "and Lower aim are written that the windows of their shape keys "
                                "give" % name)
        else:
            op.report({"WARNING"}, "%s: its eyelids are those of a joined mesh now, and neither a "
                                   "file nor a shape key here says where that model's lids meet. "
                                   "The Upper aim and Lower aim written are still those of the "
                                   "old head. To change them, type others in the VTMB eyeball "
                                   "panel" % name)


def _record_only_text(names):
    return ("no .vmt or .tth written for %d name%s only an eyeball record carries: %s. "
            "StudioRender reads neither the iris nor the glint index, and 552 of the 594 "
            "shipped glint records name a texture with no .vmt either"
            % (len(names), "" if len(names) == 1 else "s", blender_export.listed(names)))


def _vmt_names(context, arm_obj, mat, name, old=None):
    """The names the `.vmt` of `mat`, written as `name`, may be found under, best first. `old` is
    the name its texture record had. An older import stamped no `vtmb_vmt_name`, so an export
    stamps the first of the other names, for a later one."""
    if mat is None:
        return [name] + ([old] if old and old not in bpy.data.materials else [])
    was, numbered = [old] if old else [], None
    if mat.get("vtmb_search_paths"):
        numbered = blender_export.unnumbered_name(mat.name)
        was = ([numbered] if numbered else []) + was + blender_export.slot_names_at_import(
            blender_export.armature_meshes(context.scene, arm_obj), mat)

    def is_own_name(n):
        """With a material of that name still in the scene, the slot may show another one."""
        other = bpy.data.materials.get(n)
        return (other is None or n == numbered or bool(mat.get("vtmb_texture"))
                and mat["vtmb_texture"] == other.get("vtmb_texture"))

    was = [n for n in was if n not in (name, mat.name) and is_own_name(n)]
    if was and "vtmb_vmt_name" not in mat:
        mat["vtmb_vmt_name"] = [was[0]]
    return [name] + blender_export.vmt_names(mat) + was


def _follow_vmts(op, context, arm_obj, dirs, names):
    """After an export, puts each imported material's name first in its `vtmb_vmt_name` where a
    `.vmt` of that name is there now, so that its next copy is made from that one."""
    content = None
    for name in names if dirs else ():
        mat = bpy.data.materials.get(name)
        if mat is None or not mat.get("vtmb_search_paths"):
            continue
        had = blender_export.vmt_names(mat)
        if had[:1] == [name]:
            continue
        content = content or blender_import.Content(_roots(context, arm_obj, op.filepath))
        if any(content.where(s + ".vmt") for s in paths.material_stems(name, dirs)):
            mat["vtmb_vmt_name"] = [name] + [x for x in had if x != name]


def _vmt_to_copy(context, content, arm_obj, mat, name, dirs, old=None):
    """The bytes of the `.vmt` that `mat`, written as `name`, has under an earlier name, or was
    imported with, or None. An export with other directories than its own wrote it in `dirs`."""
    search = ((list(mat.get("vtmb_search_paths") or ()) if mat is not None else [])
              or blender_scratch.scene_cdtextures(arm_obj))
    search += [x for x in dirs or () if x not in search]
    return next((b for b in (content.read(s + ".vmt")
                             for n in _vmt_names(context, arm_obj, mat, name, old)
                             for s in paths.material_stems(n, search))
                 if b is not None), None)


def _is_repainted(img):
    """Whether the import packed `img`, and the file packed in it or saved from it since holds
    something else."""
    if "vtmb_packed_md5" not in img:
        return False
    if img.packed_file:
        data = img.packed_file.data
    else:
        try:
            with open(bpy.path.abspath(img.filepath), "rb") as f:
                data = f.read()
        except OSError:
            return False
    return hashlib.md5(data).hexdigest() != img["vtmb_packed_md5"]


def _has_new_image(mat, img):
    """Whether `img`, the base image of the imported material `mat`, is another one than the
    import put there, or was painted on."""
    if img is None or not mat.get("vtmb_search_paths"):
        return False

    def key(path):
        return os.path.normcase(os.path.normpath(bpy.path.abspath(path)))

    now = img.get("vtmb_source") or img.filepath or img.name
    return (img.is_dirty or key(now) != key(mat.get("vtmb_texture") or "")
            or _is_repainted(img))


def _copied_vmt_text(op, dirs, mat, name, blob):
    """The text of the `.vmt` `blob`, `$basetexture` pointed at the image Write .tth writes, or
    at where a new image has to go."""
    img = _base_image(mat) if mat is not None else None
    is_own_image = img is not None and (
        op.write_tth and _image_rgba(img) is not None or _has_new_image(mat, img)
        or not mat.get("vtmb_search_paths"))
    return paths.vmt_with_basetexture(
        blob, vmt_write.texture_path(dirs[0], name) if is_own_image else None)


def _texture_md5(*halves):
    """The MD5 of the bytes of a `.tth` and its `.ttz`, None for a missing one, or "" with
    both missing."""
    return hashlib.md5(b"".join(x or b"" for x in halves)).hexdigest() if any(halves) else ""


def _is_as_new_as(path, img):
    """Whether the file at `path` is known to be at least as new as `img`, which is so for no
    image that has unsaved painting or is packed."""
    try:
        return not img.is_dirty and not img.packed_file and (
            os.path.getmtime(path) >= os.path.getmtime(bpy.path.abspath(img.filepath)))
    except OSError:
        return False


def _point_vmt_at_image(op, mat, vmt, base):
    """Sets the $basetexture of `vmt`, which an export of this scene wrote, to `base`, or
    reports it where the file was edited since."""
    blob = _bytes_at(vmt)
    now = paths.vmt_value(blob, "$basetexture")
    if now is None or now.replace("/", vmt_write.SEP).strip(vmt_write.SEP).lower() == base.lower():
        return
    had = list(mat["vtmb_written_vmt"])
    if had[had.index(_normal_path(vmt)) + 1] == hashlib.md5(blob).hexdigest():
        vmt_write.write_vmt(vmt, paths.vmt_with_basetexture(blob, base), overwrite=True)
        _stamp_vmt(mat, vmt)
    else:
        op.report({"WARNING"}, "%s was edited after the export that wrote it, so it still names "
                               "the texture %r: set its $basetexture to %r for the game to draw "
                               "the image of material %r" % (vmt, now, base, mat.name))


def _write_changed_images(op, context, arm_obj, dirs, names, told):
    """Writes the `.tth` of each material of `names` that has another image than the import or
    the last export gave it, where Write .tth is ticked, this scene wrote the `.vmt`, and no
    `.tth` of the game or the user is in the way. Names each other one that is not in `told`.
    Returns what to say of those written."""
    content = blender_import.Content(_roots(context, arm_obj, op.filepath))
    said = ""
    for name in names if dirs else ():
        mat = bpy.data.materials.get(name)
        img = _base_image(mat) if mat is not None else None
        if img is None:
            continue
        stems = paths.material_stems(name, dirs)
        vmt = next((x for x in (content.where(s + ".vmt") for s in stems) if x), None)
        has_own_vmt = vmt is not None and _normal_path(vmt) in list(
            mat.get("vtmb_written_vmt") or ())[::2]
        written = list(mat.get("vtmb_written_image") or ())
        was_written = len(written) == 3 and written[0] == name
        is_imported = bool(mat.get("vtmb_search_paths"))
        px = (_image_rgba(img, content) if was_written or _has_new_image(mat, img)
              or has_own_vmt and not is_imported else None)
        if px is None:
            continue
        now, at = hashlib.md5(px[2]).hexdigest(), content.where(stems[0] + ".tth")
        there = _texture_md5(*(content.read(stems[0] + end) for end in (".tth", ".ttz")))
        is_same = was_written and written[1] == now
        is_own_texture = was_written and written[2] == there
        # The name, the image and the texture there when an export first left the image out.
        left_out = list(mat.get("vtmb_unwritten_image") or ())
        if there and (is_same or left_out[:2] == [name, now] and left_out[2] != there
                      or has_own_vmt and not is_own_texture and at and _is_as_new_as(at, img)):
            continue
        is_free, is_usable = not there or is_own_texture, _has_usable_sides(*px[:2])
        if op.write_tth and has_own_vmt and is_free and is_usable:
            _point_vmt_at_image(op, mat, vmt, vmt_write.texture_path(dirs[0], name))
            said += _write_tths(context, dirs, op.filepath, [name], True, op.tth_format,
                                content=content)
            continue
        if left_out[:2] != [name, now]:
            mat["vtmb_unwritten_image"] = [name, now, there]
        if name in told:
            continue
        ticks = "Write .tth/.ttz" if has_own_vmt else "Write .vmt and Write .tth/.ttz"
        rename = ("rename the material to a name that no .vmt has, and export with Write .vmt "
                  "and Write .tth/.ttz ticked")
        outcome = ", so the game does not draw it"
        if has_own_vmt and not is_free and at and "!" not in at:
            outcome = ""
            advice = ("%s is there, which no export of this scene wrote, and nothing says "
                      "whether it shows this image. If it does not, delete it and its .ttz, and "
                      "export with Write .tth/.ttz ticked" % at)
        elif not (is_free and (has_own_vmt or vmt is None)):
            advice = "An export writes images of new material names alone: " + (
                "" if is_usable else "resize the image, ") + rename
        elif not is_usable:
            advice = "Resize the image, and export with %s ticked" % ticks
        else:
            advice = "Tick %s, or put the image at %s.tth" % (ticks, stems[0])
        if not is_usable:
            advice = ("The game loads no texture whose sides are not powers of two, and these "
                      "are %d and %d. %s" % (*px[:2], advice))
        op.report({"WARNING"}, "material %r shows %s, and this export did not write it%s. %s"
                  % (name, "an image whose .tth is gone" if is_same else
                     "another image than the one written for it" if was_written else
                     "another image than the one it was imported with" if is_imported else
                     "an image that no export wrote", outcome, advice))
    return said


def _report_object_slots(op, meshes):
    """Names each material that a slot linked to the object shows, which no export reads."""
    for obj in meshes:
        for slot, own in zip(obj.material_slots, obj.data.materials):
            if slot.link == "OBJECT" and slot.material not in (None, own):
                op.report({"WARNING"}, "%s: material %r is not written, since its slot is linked "
                                       "to the object and an export reads the mesh's own "
                                       "materials: set the slot's Link to Data and put the "
                                       "material there" % (obj.name, slot.material.name))


def _copied_vmts(op, context, arm_obj, dirs, names):
    """{name: text} for each imported material in `names` whose `.vmt` a content root has and
    that has none where this export writes it."""
    if not (op.write_vmt and dirs):
        return {}
    content, out = blender_import.Content(_roots(context, arm_obj, op.filepath)), {}
    where = os.path.join(paths.content_root(op.filepath) or os.path.dirname(op.filepath),
                         paths.MATERIALS_DIR, dirs[0])
    for name in names:
        mat = bpy.data.materials.get(name)
        if (mat is not None and mat.get("vtmb_search_paths")
                and not os.path.exists(os.path.join(where, name + ".vmt"))):
            blob = _vmt_to_copy(context, content, arm_obj, mat, name, dirs)
            if blob is not None:
                out[name] = _copied_vmt_text(op, dirs, mat, name, blob)
    return out


def _eye_vmts(context, arm_obj, dirs, dest, names, enabled, tth=False):
    """{name: text} for each eye mesh material in `names` whose `.vmt` is to be written.

    `Eyes` takes `$iris` from the `.vmt` alone, so the text is the `.vmt` the material was
    imported with, `$basetexture` pointed at the image written beside it where `tth` writes
    one. With nothing to copy the export asks, and a material left out maps to None: no
    `$iris` is invented, and that file is the user's to write.
    """
    if not (enabled and dirs and names):
        return {}
    where = os.path.join(paths.content_root(dest) or os.path.dirname(dest),
                         paths.MATERIALS_DIR)
    content = blender_import.Content(_roots(context, arm_obj, dest))
    out, bad = {}, []
    for name in names:
        rel = os.path.join(dirs[0], name + ".vmt")
        if os.path.exists(os.path.join(where, rel)):
            continue
        mat = bpy.data.materials.get(name)
        blob = _vmt_to_copy(context, content, arm_obj, mat, name, dirs)
        if blob is None:
            bad.append((name, (paths.MATERIALS_DIR + "/" + rel).replace("\\", "/")))
            continue
        got = paths.vmt_pairs(blob)
        if got is None:
            at = (paths.MATERIALS_DIR + "/" + rel).replace("\\", "/")
            blender_export.ask(
                "eye_vmt_not_one_block_of_keys", name,
                "the .vmt %r was imported with is not one flat block of keys, so it is not "
                "copied: write %s by hand, or untick Write .vmt" % (name, at),
                [("leave", "Write no .vmt for it",
                  "The rest is written, and no .vmt for %s, as unticking Write .vmt would "
                  "for it alone. The game has no .vmt for that eye until %s is written by "
                  "hand" % (name, at))])
            out[name] = None
            continue
        shader, pairs = got
        base = next((v for k, v in pairs if k.lower() == "$basetexture"), None)
        img = _base_image(mat) if tth and mat is not None else None
        if base is None or (img is not None and _image_rgba(img) is not None):
            base = vmt_write.texture_path(dirs[0], name)
        out[name] = vmt_write.vmt_text(
            base, shader=shader,
            extra=[(k, v) for k, v in pairs if k.lower() != "$basetexture"])
    if bad:
        one = len(bad) == 1
        blender_export.ask(
            "no_eye_vmt_to_copy", None,
            "no .vmt to copy for the eye material%s %s, so nothing says what $iris %s: "
            "write %s by hand (Eyes, with $basetexture and $iris), or untick Write .vmt"
            % ("" if one else "s", blender_export.listed(repr(n) for n, _p in bad),
               "is" if one else "they take", blender_export.listed(p for _n, p in bad)),
            [("leave", "Write no .vmt for %s" % ("it" if one else "them"),
              "The rest is written, and no .vmt for %s, as unticking Write .vmt would for "
              "%s alone. The game has no .vmt for %s until one is written by hand"
              % (blender_export.listed(n for n, _p in bad), "it" if one else "them",
                 "that eye" if one else "those eyes"))])
        out.update((n, None) for n, _p in bad)
    return out


def _write_missing_vmts(op, context, arm_obj, dirs, renamed, drawn, eyes, told):
    """The `.vmt` for each (old, new) material name of `renamed`, and for each name in `drawn`,
    that no content root has one for, where Write .vmt is ticked, else a warning for each
    renamed one. Returns what to say of those written.

    The text is the `.vmt` the material was imported with, `$basetexture` pointed at the image
    where Write .tth writes one. A material in `eyes` with nothing to copy gets none, since
    only that file could say its $iris. `told` is `_write_tths`'.
    """
    content = blender_import.Content(_roots(context, arm_obj, op.filepath))
    texts, old_names = {}, {new: old for old, new in renamed}
    is_ticked = bool(op.write_vmt and dirs)
    for new in list(old_names) + sorted(set(drawn) - set(old_names) if is_ticked else ()):
        if any(content.where(s + ".vmt") for s in paths.material_stems(new, dirs)):
            continue
        looks_for = ", then ".join(s + ".vmt" for s in paths.material_stems(new, dirs)[:-1])
        old, mat = old_names.get(new), bpy.data.materials.get(new)
        said = ("no .vmt of material %r is found" % new if old is None else
                "material %r is named %r in the file now, and no .vmt of that name is found"
                % (old, new))
        # A material put in place of another has none to copy, but an eye's holds its $iris.
        # Read with the option off too, which leaves `vtmb_vmt_name` for a later export.
        blob = _vmt_to_copy(context, content, arm_obj, mat, new, dirs,
                            old if mat is None or new in eyes or mat.get("vtmb_search_paths")
                            else None)
        if not is_ticked:
            op.report({"WARNING"}, "%s, so the game draws the purple checkerboard. It looks for "
                                   "%s: write that, or tick Write .vmt for new materials"
                      % (said, looks_for or "none, the file naming no material directory"))
            continue
        if blob is None and new in eyes:
            op.report({"WARNING"}, "%s, and there is no .vmt to copy for this eye: write %s by "
                                   "hand (Eyes, with $basetexture and $iris)" % (said, looks_for))
            continue
        texts[new] = (vmt_write.vmt_text(vmt_write.texture_path(dirs[0], new)) if blob is None
                      else _copied_vmt_text(op, dirs, mat, new, blob))
    if not texts:
        return ""
    names = sorted(texts)
    renamed_names = [n for n in names if n in old_names]
    others = [n for n in names if n not in old_names]
    # With Write .tth off, the copied .vmt still names the texture of an unchanged image.
    with_image = [n for n in names if op.write_tth or not (
        (mat := bpy.data.materials.get(n)) and mat.get("vtmb_search_paths")
        and not _has_new_image(mat, _base_image(mat)))]
    return (("; renamed %s" % blender_export.listed(renamed_names) if renamed_names else "")
            + ("; found no .vmt of %s" % blender_export.listed(others) if others else "")
            + _write_vmts(context, dirs, op.filepath, names, True, texts)
            + _write_tths(context, dirs, op.filepath, with_image, op.write_tth, op.tth_format,
                          told, content))


def _base_image(mat):
    """The image a `$basetexture` means: the one feeding Base Color, else the only one.

    Two image textures with neither wired to Base Color are not ranked -- a `.vmt` names
    one basetexture and nothing in the material says which of them it is.
    """
    tree = getattr(mat, "node_tree", None)
    if tree is None:
        return None
    have = [n for n in tree.nodes if n.type == "TEX_IMAGE" and n.image]
    if not have:
        return None
    for node in tree.nodes:
        sock = node.inputs.get("Base Color") if hasattr(node, "inputs") else None
        for link in (sock.links if sock is not None else ()):
            if link.from_node in have:
                return link.from_node.image
    return have[0].image if len(have) == 1 else None


def _alpha_in_file(img):
    """(w, h, the alpha channel bottom-up) of the file of an image the import had ignore it.
    Blender reads 1 for every pixel of such an image."""
    import numpy as np

    same = img.copy()
    try:
        same.alpha_mode = "STRAIGHT"
        a = np.empty(len(same.pixels), dtype=np.float32)
        same.pixels.foreach_get(a)
        return (*same.size, a.reshape(-1, max(same.channels, 1))[:, -1])
    finally:
        bpy.data.images.remove(same)


def _alpha_of_tga(data):
    """`_alpha_in_file` of the `.tga` whose bytes are `data`, or None."""
    with tempfile.TemporaryDirectory(prefix="vtmb_tex_") as d:
        path = os.path.join(d, "alpha.tga")
        with open(path, "wb") as f:
            f.write(data)
        try:
            img = bpy.data.images.load(path)
        except RuntimeError:
            return None
        try:
            return _alpha_in_file(img) if img.size[0] and img.size[1] else None
        finally:
            bpy.data.images.remove(img)


def _alpha_of_import(img, content):
    """`_alpha_in_file` of the `.tth` or `.tga` that the import read `img` from, or None."""
    source = (img.get("vtmb_alpha_source") or img.get("vtmb_source")
              or bpy.path.abspath(img.filepath))

    def read(path):
        if "!" not in path:
            return _bytes_at(path)
        return content.read(path.split("!", 1)[1]) if content is not None else None

    if source.lower().endswith(".tga"):
        data = read(source)
        return _alpha_of_tga(data) if data else None
    if content is None or not source.endswith(".tth"):
        return None
    return _alpha_of_tth(read(source), read(source[:-1] + "z"))


def _alpha_of_tth(head, body):
    """`_alpha_in_file` of the `.tth` and the `.ttz` whose bytes are these, or None."""
    import numpy as np

    try:
        t = tth.Tth(head)
        _level, w, h, mip = t.top_mip(body)
        rgba = np.frombuffer(tth.decode(w, h, t.format, mip), np.uint8)
    except (TypeError, ValueError, zlib.error, struct.error):
        return None
    return w, h, rgba[3::4].reshape(h, w)[::-1].ravel().astype(np.float32) / 255.0


def _texture_with_lost_alpha(img, content):
    """The game's `.tth` with the name of the `.tga` that `img` is from, where that `.tth` has an
    alpha channel and Blender wrote the `.tga`, an opaque one, or None. A scene of an older addon
    has no `vtmb_alpha_source`."""
    path = bpy.path.abspath(img.filepath).replace("\\", "/")
    data = _bytes_at(path) if path.lower().endswith(".tga") else None
    rel = path.lower().rpartition("/%s/" % paths.MATERIALS_DIR)[2][:-4]
    # Blender saves run-length encoded (type 10), and with 24 bits what had no alpha channel.
    if (content is None or rel == path.lower()[:-4] or not data or len(data) < 18
            or data[2] != 10 or data[16] != 32 or b"TRUEVISION-XFILE" not in data[-26:]):
        return None
    rel = "%s/%s" % (paths.MATERIALS_DIR, rel)
    lost = _alpha_of_tth(content.read(rel + ".tth"), content.read(rel + ".ttz"))
    now = _alpha_of_tga(data)
    if lost is None or now is None or (lost[2] == 1.0).all() or (now[2] != 1.0).any():
        return None
    return content.where(rel + ".tth")


def _dropped_alpha(img, content):
    """(the alpha channel of `img`, bottom-up, or None for an opaque one, what to say of it).

    Blender fills the alpha of an image that ignores it with 1, and Image > Pack and Image >
    Save write that into the file. The texture the import read still has the channel."""
    size, note = tuple(img.size), ""
    w, h, alpha = _alpha_in_file(img)
    # A loose file's image has no `vtmb_packed_md5`, and is packed only once the user did that.
    is_packed_since = bool(img.packed_file) and "vtmb_packed_md5" not in img
    source = img.get("vtmb_alpha_source")
    if (alpha == 1.0).all() and (source or is_packed_since or _is_repainted(img)):
        got = _alpha_of_import(img, content)
        if got is None:
            return None, "is opaque, and the texture it was imported from can't be read"
        w, h, alpha = got
        note = "has the alpha of the texture it was imported from"
        if source and (alpha == 1.0).all():
            return None, ("is opaque, since %s has lost the alpha channel it had at the import: "
                          "put the original file back to have it written"
                          % source.replace("\\", "/"))
    if (alpha == 1.0).all():
        lost = None if source else _texture_with_lost_alpha(img, content)
        return None, ("is opaque, since Image > Save wrote %s without the alpha channel that %s "
                      "has: put the original file back to have it written"
                      % (bpy.path.abspath(img.filepath).replace("\\", "/"),
                         lost.replace("\\", "/"))) if lost else ""
    if (w, h) != size:
        return None, ("is opaque, since its alpha channel is %dx%d and the image is %dx%d"
                      % (w, h, *size))
    return alpha, note


def _has_usable_sides(w, h):
    """Whether the game loads a texture of that size."""
    return not (w & (w - 1) or h & (h - 1))


def _image_rgba(img, content=None, notes=None):
    """(w, h, top-down RGBA bytes) for an image with pixels, else None. `content` is where to
    read a dropped alpha channel, and the list `notes` takes what to say of one.

    `Image.pixels` is bottom-up, and on a byte buffer it is the file's own bytes over 255
    with no colour transform -- 0 of 48 channels move over a round trip through it. A
    float buffer holds scene-linear instead, so it takes the sRGB transfer function that
    a .tth's bytes are encoded with.
    """
    w, h = int(img.size[0]), int(img.size[1])
    if not (img.has_data and w > 0 and h > 0):
        return None
    ch = int(img.channels)
    if ch not in (1, 3, 4):
        return None
    try:
        import numpy as np

        a = np.empty(w * h * ch, dtype=np.float32)
        img.pixels.foreach_get(a)
        a = a.reshape(h, w, ch)
        # `vtmb_average` is on each image the import put on a material.
        if (ch == 4 and img.alpha_mode == "NONE" and "vtmb_average" in img
                and (a[:, :, 3] == 1.0).all()):
            alpha, note = _dropped_alpha(img, content)
            if alpha is not None:
                a[:, :, 3] = alpha.reshape(h, w)
            if note and notes is not None:
                notes.append(note)
        a = a[::-1]
        out = np.ones((h, w, 4), dtype=np.float32)
        if ch == 1:
            out[:, :, 0] = out[:, :, 1] = out[:, :, 2] = a[:, :, 0]
        else:
            out[:, :, :3] = a[:, :, :3]
            if ch == 4:
                out[:, :, 3] = a[:, :, 3]
        if img.is_float and not img.colorspace_settings.is_data:
            rgb = out[:, :, :3]
            out[:, :, :3] = np.where(
                rgb <= 0.0031308, rgb * 12.92,
                1.055 * np.power(np.maximum(rgb, 0.0031308), 1.0 / 2.4) - 0.055)
        return w, h, (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).tobytes()
    except (ImportError, RuntimeError, ValueError, TypeError):
        return None


def _write_tths(context, dirs, dest, names, enabled, fmt="auto", told=None, content=None):
    """The `.tth`/`.ttz` pair for each material the export just added. The set `told` takes
    each name whose missing texture the returned text is enough to explain. `content` is
    `_image_rgba`'s.

    Same directory and same stem as the `.vmt` beside it, because that file's
    `$basetexture` names exactly this path and nothing else in the `.mdl` says where an
    image is. The pixels come from the material's own Image Texture node.
    """
    if not dirs:
        return ""
    where = os.path.join(paths.content_root(dest) or os.path.dirname(dest),
                         paths.MATERIALS_DIR)
    got, blank, notes = [], [], {}
    for name in names:
        mat = bpy.data.materials.get(name)
        img = _base_image(mat) if mat is not None else None
        px = _image_rgba(img, content, notes.setdefault(name, [])) if img is not None else None
        if px is None:
            blank.append(name)
        else:
            got.append((name, px))
    told = set() if told is None else told
    if not enabled:
        told.update(name for name, _px in got
                    if not bpy.data.materials[name].get("vtmb_search_paths"))
        return ("; %d of them carr%s an image, which \"Write .tth/.ttz\" writes beside "
                "the .vmt" % (len(got), "ies" if len(got) == 1 else "y")) if got else ""
    wrote, kept, odd = [], [], []
    for name, (w, h, rgba) in got:
        if not _has_usable_sides(w, h):
            odd.append("%s (%dx%d)" % (name, w, h))
            told.add(name)
            continue
        stem = os.path.join(where, dirs[0], name)
        want = {"auto": None, "dxt1": tth.DXT1, "dxt5": tth.DXT5,
                "bgra": tth.BGRA8888}[fmt]
        mat, now = bpy.data.materials[name], hashlib.md5(rgba).hexdigest()
        had = list(mat.get("vtmb_written_image") or ())
        # A texture that an export of this scene wrote, with another image since.
        is_outdated = len(had) == 3 and had[0] == name and had[1] != now and had[2] == \
            _texture_md5(_bytes_at(stem + ".tth"), _bytes_at(stem + ".ttz"))
        if tth.write_pair(stem, w, h, rgba, overwrite=is_outdated, fmt=want):
            wrote.append(name)
            mat["vtmb_written_image"] = [
                name, now, _texture_md5(_bytes_at(stem + ".tth"), _bytes_at(stem + ".ttz"))]
        else:
            kept.append(name)
    out = ""
    if odd:
        out += ("; no .tth/.ttz written for %s, since the game loads no texture whose sides "
                "are not powers of two: resize the image" % blender_export.listed(odd))
    if wrote:
        out += "; wrote %d .tth/.ttz under %s" % (len(wrote), where)
    noted = ["%s %s" % (name, notes[name][0]) for name in wrote if notes[name]]
    if noted:
        out += ("; the .tth of %s. Blender drops the alpha channel of an imported image at Image > "
                "Pack and Image > Save: to write another one, set the image's Alpha to Straight "
                "and paint it" % ", of ".join(noted))
    if kept:
        out += "; %d pair%s already existed and %s left alone" % (
            len(kept), "" if len(kept) == 1 else "s",
            "was" if len(kept) == 1 else "were")
    if blank:
        out += ("; %d material%s named no image this export could read pixels from: %s"
                % (len(blank), "" if len(blank) == 1 else "s", blender_export.listed(blank)))
    return out


def _report_unkeepable(op, names):
    """Actions appended under "the file's own blocks", which an appended one has none of.

    Forced, not stamped: `per_action` turns a stored "keep" into "extract" wherever there
    is no donor animation behind the action, so this is only reachable by naming `keep` in
    the dialog, and the travel the source file carried is then written nowhere.
    """
    if not names:
        return
    op.report({"WARNING"},
              "%d action%s appended as %s new animation%s under \"the file's own "
              "blocks\", and a file has none for an animation it does not have, so the "
              "root motion stayed in the keys: %s. \"Each action's own\" or \"the "
              "engine carries it\" fits one from the keys instead"
              % (len(names), "" if len(names) == 1 else "s",
                 "a" if len(names) == 1 else "", "" if len(names) == 1 else "s",
                 blender_export.listed(names)))


def _report_includes(op, rows):
    for dest, wrote, why in rows:
        name = os.path.basename(dest.split("!")[-1])
        whole = ["%s from %s" % (anim, act) for anim, act, values in wrote if values is None]
        if whole:
            op.report({"INFO"}, "%s: %d animation%s written into it: %s"
                      % (name, len(whole), "" if len(whole) == 1 else "s",
                         blender_export.listed(whole)))
        values = ["%s of %s from %s" % (what, anim, act) for anim, act, what in wrote if what]
        if values:
            op.report({"INFO"}, "%s: written into it, and the keys left as it has them: %s"
                      % (name, blender_export.listed(values)))
        if why:
            op.report({"WARNING"}, "%s: not written: %s" % (name, why))


def _report_skipped(op, acts, src):
    if not acts:
        return
    files = sorted({os.path.basename(a["vtmb_source"]) for a in acts})
    op.report({"WARNING"},
              "%d action%s not written into %s, because %s from %s: %s. Copy into this "
              "model, in Object Data > VTMB animations, makes a copy that is"
              % (len(acts), "" if len(acts) == 1 else "s", os.path.basename(src),
                 "it came" if len(acts) == 1 else "they came", blender_export.listed(files),
                 blender_export.listed(a.name for a in acts)))


def _report_out_of_chain(op, acts):
    if acts:
        op.report({"WARNING"},
                  "not written, since the Animation chain, as far as its models are found, has "
                  "no model they came from: %s. Put the model back into the chain, or the "
                  "missing one on a content root, to write them into it, or use Copy into this "
                  "model, in Object Data > VTMB animations"
                  % blender_export.listed(
                      "%s (%s)" % (a.name, os.path.basename(a["vtmb_source"].split("!")[-1]))
                      for a in acts))


def _report_chain(op, r, src, content):
    """The written file's chained models, and what the export changed about them."""
    now = blender_export.listed(r["includes"]) or "no model"
    if r["chain"]:
        was = r["chain"][0]
        op.report({"INFO"}, "the animation chain is now %s, where the file had %s"
                  % (now, blender_export.listed(was) or "no model"))
        bad = blender_import.missing_paths(
            content, [p for p in r["includes"] if p not in was])["includes"]
        if bad:
            op.report({"WARNING"}, "added to the animation chain and found on no content root, "
                                   "so nothing plays from it: %s" % blender_export.listed(bad))
    elif r["is_chain_taken"]:
        op.report({"INFO"}, "the animation chain of %s is %s now, changed since the import or the "
                            "last export, and so is the armature's, which nothing edited"
                  % (os.path.basename(src), now))
    elif r["includes"]:
        op.report({"INFO"}, "this model chains its animations to %s" % now)
    if r["chain_lost"]:
        op.report({"WARNING"}, "the animation chain of %s loses %s, added to the file after this "
                               "armature was imported or last exported. To keep what was added, "
                               "put it into the armature's Animation chain and export again"
                  % (os.path.basename(src), blender_export.listed(r["chain_lost"])))
    if r["chain_left_out"]:
        op.report({"WARNING"}, "the armature's animation chain, %s, is not written: %s is another "
                               "model's file and keeps its own, %s"
                  % (blender_export.listed(r["chain_left_out"]), os.path.basename(src), now))


def _report_unedited(op, acts):
    if acts:
        op.report({"INFO"},
                  "not written into the included models, since nothing edited them after the "
                  "import or the last export: %s" % blender_export.listed(
                      "%s (%s)" % (a.name, os.path.basename(a["vtmb_source"].split("!")[-1]))
                      for a in acts))


def _report_include_markers(op, arm_obj, donor=False):
    """Name the event markers `blender_panel.include_event_markers` finds."""
    got = blender_panel.include_event_markers(arm_obj)
    if not got:
        return
    rows = ["%s on %s (from %s)"
            % (blender_export.listed("%s at frame %d" % (mk.name, mk.frame) for mk in marks),
               a.name, os.path.basename(a["vtmb_source"].split("!")[-1])) for a, marks in got]
    op.report({"WARNING"},
              "not written, markers on actions of included models: %s. An event belongs to a "
              "sequence, and the sequences of these actions are in the included file. To write "
              "one, %s, press Add animation event in the Dope Sheet's sidebar, VTMB tab, at the "
              "marker's frame, and export %s"
              % (blender_export.listed(rows, "; "),
                 "import that file by itself, taken out of its .vpk if it is in one" if donor
                 else "select the action in Object Data > VTMB animations, press Copy into this "
                      "model there",
                 "that file" if donor else "again"))


def _report_markers_without_sequence(op, arm_obj, with_new=True):
    got = blender_panel.markers_without_sequence(arm_obj, with_new)
    if got:
        op.report({"WARNING"},
                  "not written, event markers on actions whose sequence was removed: %s. An event "
                  "belongs to a sequence. To write them, press Add sequence in the Dope Sheet's "
                  "sidebar, VTMB tab, with the action shown there, and export again"
                  % blender_export.listed("%d on %s" % (len(marks), a.name) for a, marks in got))


def _report_other_characters(op, acts, donor=False):
    if acts:
        op.report({"WARNING"}, "not written, actions of another character: %s. %s"
                  % (blender_export.listed(a.name for a in acts),
                     "Every matching action writes one this armature plays, assigned or as an "
                     "NLA strip. The active action writes one after Copy into this model, in "
                     "Object Data > VTMB animations" if donor else
                     "Assign one to this armature or add it as an NLA strip to write it"))


def _report_synced_events(op, synced):
    """Name each event in what `sync_armature_events` returned: those whose marker was off its
    action's frames, and those copied without their options."""
    rows, unknown = synced
    if unknown:
        op.report({"WARNING"},
                  "events written with no options, since an earlier version of the addon copied "
                  "the action and neither the scene nor the file has the original's: %s. Remove "
                  "each and add it again with its options in the Dope Sheet's sidebar, VTMB tab"
                  % blender_export.listed(
                      "event %d of %s" % (eid, act.name) for act, eid in unknown))
    if rows:
        op.report({"WARNING"},
                  "events written on the nearest frame of their action, since their markers "
                  "were outside it: %s" % blender_export.listed(
                      "event %d of %s, frame %d instead of %d" % (
                          eid, act.name, min(max(frame, first), last), frame)
                      for act, eid, frame in rows
                      for first, last in [blender_export.action_frames(act)]))


def _report_deleted_events(op, arm_obj):
    """Name the events whose markers the user deleted, once."""
    gone = arm_obj.get(blender_panel.DELETED_EVENTS)
    if gone:
        op.report({"WARNING"},
                  "events taken out, since their markers were deleted or got a name other than "
                  "event and a number: %s" % blender_export.listed(
                      "event %d%s of %s" % (
                          e["event"], " with options \"%s\"" % e["options"] if e["options"]
                          else "", e["label"])
                      for e in gone))
        del arm_obj[blender_panel.DELETED_EVENTS]


def _report_ignored_strips(op, arm_obj, actions):
    strips = blender_export.ignored_strips(arm_obj, actions)
    if strips:
        op.report({"WARNING"},
                  "each action is written by itself, as its keys are, so these settings of the "
                  "NLA strips change nothing in the file: %s"
                  % blender_export.listed(strips))


def _report_one_action_only(op, edited, new):
    """Name what an export of one action leaves out of the file."""
    if edited or new:
        op.report({"WARNING"},
                  "edited or new, and not written, since Replace is set to one action: %s. To "
                  "write them, set Replace to Every matching action%s"
                  % (blender_export.listed(a.name for a in [*edited, *new]),
                     " and tick Add the rest as new" if new and not op.add_new else ""))


def _report_copy_over_original(op, m, actions, matched):
    """Name the active action where it is a copy and the action it was copied from is in the
    scene, since the export writes the copy over that one's animation."""
    for i, act in actions.items():
        name = m.anims[i].name
        original = matched.get(i)
        if original is not None and blender_export.is_copy_of(act, original):
            op.report({"WARNING"},
                      "%s is a copy of %s, and is written over the file's animation %s. To "
                      "write it as a new animation and keep the original, tick Add the rest "
                      "as new" % (act.name, original.name, name))


def _report_unclear_owner(op, arm_obj):
    """Name the actions made in Blender that another armature could own as well."""
    acts = blender_export.actions_made_here(arm_obj)[1]
    if acts:
        op.report({"WARNING"},
                  "not written, since several armatures have the bones keyed there and none plays "
                  "it: %s. To write one, assign it to %s or add it as an NLA strip there%s"
                  % (blender_export.listed(a.name for a in acts), arm_obj.name,
                     "" if getattr(op, "add_new", True) else ", and tick Add the rest as new"))


def _report_restored_normals(op, objs):
    """Report the exported `objs` whose custom normals a transform of the mesh bent."""
    for obj in objs:
        name = obj.name
        num_restored, num_kept = obj.data.pop(blender_export.RESTORED_KEY, (0, 0))
        if num_restored:
            op.report({"INFO"}, "A transform of the mesh, made with "
                                "Object > Apply or in Edit mode, bent the custom normals of %s, "
                                "so the export set those of %d vert%s to the imported ones, "
                                "moved with the mesh"
                      % (name, num_restored, "ex" if num_restored == 1 else "ices"))
        if num_kept:
            op.report({"WARNING"}, "%d vertices of %s were mirrored or scaled in the mesh, with "
                                   "Object > Apply or in Edit mode, and their normals are not "
                                   "the imported ones bent by that, so what the scene shows is "
                                   "written. A mirror made in Edit mode is not repaired. Where "
                                   "that is wrong, undo the mirror or scale and leave it on the "
                                   "object, a negative scale for a mirror"
                      % (num_kept, name))


def _report_modifiers(op, objs):
    """Name the modifiers of each written object that the file leaves out: all but Armature,
    whose job the vertex weights do in the game."""
    for obj in objs:
        names = [m.name for m in obj.modifiers
                 if m.type != "ARMATURE" and (m.show_viewport or m.show_render)]
        if names:
            one = len(names) == 1
            op.report({"WARNING"}, "%s is written without its modifier%s %s: apply %s first "
                                   "to export what %s"
                      % (obj.name, "" if one else "s", blender_export.listed(names),
                         "it" if one else "them", "it does" if one else "they do"))


def _report_renamed_materials(op):
    if _renamed_materials:
        one = len(_renamed_materials) == 1
        op.report({"INFO"}, "%d material%s written under the name %s imported with, since no "
                            "mesh of the model uses another material of that name: %s"
                  % (len(_renamed_materials), " is" if one else "s are",
                     "it was" if one else "they were",
                     blender_export.listed("%s as %s" % x for x in _renamed_materials)))


def _report_placed(op, moved, mesh=None):
    """Say of each object `placed` baked what the file holds of its move. `mesh` is the donor
    path's report, and None on the no-donor path, which writes every field of every object.

    A rebuilt model is written at the scene's positions, and an unedited normal turned with
    the object, whatever is ticked."""
    rebuilt = {row[0] for row in mesh["rebuilt"]} if mesh else set()
    in_place = set(mesh["in_place"]) if mesh else set()
    whole = {row["object"] for row in moved} if mesh is None else \
        rebuilt | {row["name"] for row in mesh.get("appended") or ()}
    for row in moved:
        name = row["object"]
        if not row["is_moved"] or mesh and name in mesh["placed_as_in_file"]:
            continue
        has_normals = name in whole or "normals" in mesh["fields"]
        if name not in whole and "positions" not in mesh["fields"]:
            op.report({"WARNING"}, "%s is moved in Object mode, but Positions is not "
                                   "ticked, so the file keeps its old placement%s"
                      % (name, ", and its normals and shape keys do not turn with "
                               "the object" if row["turned"] and name in in_place else ""))
            continue
        if name not in whole and name not in in_place:
            op.report({"WARNING"}, "%s is moved in Object mode, but no vertex of it is "
                                   "written, so the file does not hold the move" % name)
            continue
        op.report({"INFO"}, "%s is written where it stands in Object mode, relative to "
                            "the armature" % name)
        unticked = [label for label, is_moved in (("Positions", True),
                                                  ("Normals", row["turned"]))
                    if is_moved and name in rebuilt and label.lower() not in mesh["fields"]]
        if unticked:
            op.report({"WARNING"}, "%s %s not ticked, but %s is rebuilt from the scene, so "
                                   "its vertices are written where they stand%s"
                      % (" and ".join(unticked), "is" if len(unticked) == 1 else "are", name,
                         " and its normals are turned with them" if row["turned"] else ""))
        if has_normals and row["stretched"]:
            op.report({"INFO"}, "%s has a non-uniform scale, and its normals are written as "
                                "the viewport shades it. Object > Apply would bend its custom "
                                "normals" % name)


def _report_unsure_units(op, scale):
    """Name the meshes that may stand at the armature's `scale` or at the file's size."""
    for name, (unit, is_certain) in blender_export._units_by_object.items():
        if is_certain:
            continue
        factor = 1.0 / scale if unit == 1.0 else scale
        op.report({"WARNING"}, "The size of %s leaves open whether it is at the armature's scale "
                               "of %g or at the file's size, and it was taken to be at %s. If "
                               "the file has it at %g times the right size, scale it by %g in "
                               "Object mode and export again"
                  % (name, scale, "the file's size" if unit == 1.0 else "the armature's scale",
                     1.0 / factor, factor))


def _report_unfitted(op, names):
    """Name the actions `blender_export.lost_travel` answers for."""
    if not names:
        return
    op.report({"WARNING"},
              "%s the engine to carry the character, and the keys do not travel, so no "
              "movement block was written: %s. The import had Root motion off, which leaves "
              "the travel out of the scene"
              % ("1 action asks" if len(names) == 1 else "%d actions ask" % len(names),
                 blender_export.listed(names)))


def _report_file_travel(op, rows):
    """Name the actions made in Blender that `replacing_poses` wrote with the file's movement
    blocks: `rows` is `ActionSampler.file_travel`."""
    for travels, level, text in (
            (False, "WARNING", "made in place, so the engine moves the character as far as the "
             "replaced animation of the file does: %s. To write it without that movement, set "
             "Root motion to \"Nothing moves\""),
            (True, "INFO", "the engine moves the character as the replaced animation of the file "
             "does, and the skeleton goes the rest of the action's own way: %s. To have the "
             "engine follow the action, set Root motion to \"Engine carries the character\"")):
        got = ["%s, %.4g units" % (name, dist) for name, dist, own in rows or () if own == travels]
        if got:
            op.report({level}, text % blender_export.listed(got, "; ")
                      + " in the Dope Sheet's sidebar, VTMB tab")


def _report_unkeyed_pose(op, got):
    if got:
        op.report({"WARNING"}, "not written: %s. The written animation holds them at rest "
                               "where it has no key; key them to write the pose"
                  % blender_export.unkeyed_pose_text(*got))


def _report_moving_object(op, names):
    if names:
        op.report({"WARNING"}, "not written: %s. An animation holds the bones' movement alone; "
                               "key the root bone to move the character"
                  % blender_export.object_motion_text(names))


def _report_scaling_object(op, names, written):
    if names:
        op.report({"WARNING"}, "not written: %s" % blender_export.object_scale_text(names))
    if written:
        op.report({"WARNING"}, blender_export.scaled_motion_text(written))


def _report_scaled_armature(op, arm_obj, scaling_actions):
    """Warn of a scale of the armature object that no action of `scaling_actions` keys."""
    scale = arm_obj.matrix_world.to_scale()
    if scaling_actions or all(abs(x - 1.0) <= 1e-4 for x in scale):
        return
    op.report({"WARNING"}, "not written: the scale of the armature %r in Object mode, %s. The file "
                           "has the model without it. To write it, select the armature and its "
                           "meshes and use Object > Apply > Scale%s. Blender leaves the location "
                           "keys of the actions at their old size"
              % (arm_obj.name, " x ".join("%g" % round(x, 4) for x in scale),
                 "" if getattr(op, "write_positions", True)
                 else ", and export with Positions ticked"))


def _report_unwritable(op, names):
    if names:
        op.report({"WARNING"}, "not written: %s" % blender_export.unwritable_text(names))


def _report_curves_of_renamed_bones(op, lost, unsure):
    if lost:
        op.report({"WARNING"}, blender_export.lost_curves_text(lost))
    if unsure:
        op.report({"WARNING"}, blender_export.unsure_curves_text(unsure))


def _section(lay, idname, title, icon="NONE"):
    """A real collapsible header where Blender offers one, else a captioned box.

    `UILayout.panel` is 4.1 and later and returns a None body when collapsed, so callers
    have to skip their contents rather than draw into it.
    """
    try:
        header, body = lay.panel(idname, default_closed=False)
        header.label(text=title, icon=icon)
        return body
    except (AttributeError, TypeError):
        box = lay.box()
        box.label(text=title, icon=icon)
        return box


# Blender frees enum item strings it does not own, so the list a dynamic callback returns
# has to stay referenced here or the dropdown shows garbage.
_ANIM_ITEMS = []
_DROP_ITEMS = []
_ANIM_CACHE = {}
_MDL_CACHE = {}


def _cached_mdl(path):
    """One parsed Mdl, so the panel can count meshes on every redraw."""
    with mdl.raising_unreadable_file(path, "model"):
        key = (path, os.path.getmtime(path))
    if key not in _MDL_CACHE:
        _MDL_CACHE.clear()
        _MDL_CACHE[key] = mdl.Mdl(path)
    return _MDL_CACHE[key]


def _export_owner(context):
    """(the armature both exports write, "") or (None, why the scene does not say which).

    The active object, or the one owning it. An object belongs to its parent when that is an
    armature, which every mesh and empty the import and the panel buttons make is, and a mesh
    with no such parent to its first Armature modifier's object, so File > Export works with
    any of them selected. Deleting an object leaves none active: then the armature the
    selected objects belong to, or with none selected the only one of the view layer. The
    panels resolve an object the same way, through the same function.
    """
    active = context.active_object
    if active is not None:
        arm = blender_panel.owning_armature(active)
        return (arm, "") if arm is not None else (
            None, "The active object %r belongs to no armature. Click the armature to export, "
                  "or a mesh of it" % active.name)
    arms = []
    for obj in getattr(context, "selected_objects", None) or ():
        arm = blender_panel.owning_armature(obj)
        if arm is not None and arm not in arms:
            arms.append(arm)
    if not arms:
        layer = getattr(context, "view_layer", None)
        arms = [o for o in layer.objects if o.type == "ARMATURE"] if layer is not None else []
    if len(arms) == 1:
        return arms[0], ""
    if not arms:
        return None, "The scene has no armature to export"
    return None, ("No object is active, and there are several armatures (%s). Click the one to "
                  "export" % blender_export.listed(sorted(o.name for o in arms)))


def _export_armature(context):
    return _export_owner(context)[0]


def _base_from(op, context):
    """The .mdl being rewritten, and what named it: "source", "armature", "action" or "".

    Never the save path, and the armature's file before the active action's: with the chain
    on the action may be an include's, and the armature's stashes describe the armature's
    file only. The action's file only for an armature imported from nothing, a template's.
    """
    if getattr(op, "source", ""):
        return bpy.path.abspath(op.source), "source"
    obj = _export_armature(context)
    got = obj.get("vtmb_source") if obj else None
    if got:
        return got, "armature"
    ad = obj.animation_data if obj else None
    got = ad.action.get("vtmb_source") if ad and ad.action else None
    return (got, "action") if got else ("", "")


def _base_path(op, context):
    return _base_from(op, context)[0]


def _appends_active(op, act, adds):
    """Whether the active action goes in as a new animation: the dialog's add-new box is on,
    and it matches none of the file's or is a copy of an action that does."""
    return op.target == ACTIVE and op.add_new and act in adds


def _appended_text(context, act):
    """What an export that appends the action adds to the file, for the dialog."""
    arm_obj = _export_armature(context)
    return ("new animation, no sequence"
            if arm_obj is not None and blender_export.has_sequence_removed(arm_obj, act)
            else "new animation and sequence")


def _new_animations(op, arm_obj, addable):
    """The actions Add the rest as new adds. Beside a Replace of one action, those made here
    have to be played by the armature."""
    if op.target in (ALL, NONE):
        return list(addable)
    played = blender_export.armature_actions(arm_obj)
    return [a for a in addable if a in played or a.get("vtmb_source")]


def _cached_donor(path, arm_obj):
    """The cached file as an export of `arm_obj` reads it, None where it has no animation."""
    if not _base_anims(path):
        return None
    m = _cached_mdl(path)
    m.exported_armature = arm_obj
    return m


def _match_actions(path, arm_obj):
    """`match_actions` off the cached file, for the dialog's redraws."""
    m = _cached_donor(path, arm_obj)
    return (blender_export.match_indices([], path, arm_obj) if m is None
            else blender_export.match_actions(m, path, arm_obj))


def _active_lands(op, context, act):
    """How the export writes the active action, by the tests execute() makes: "replace"
    over an animation of the file, "append" as a new one, None where it is not written."""
    path = _base_path(op, context)
    if blender_export.is_left_out(act, path, _cached_donor(path, _export_armature(context))):
        return None
    found, _unwritten, addable = _match_actions(path, _export_armature(context))
    adds = _new_animations(op, _export_armature(context), addable) if op.add_new else []
    if op.target == ALL:
        return "replace" if act in found.values() else ("append" if act in adds else None)
    if _appends_active(op, act, adds):
        return "append"
    if op.target == ACTIVE and not _auto_name(op, context):
        return None
    return "replace"


def _restamp_sequences(obj, written, src, added, dropped, seqlist=None):
    """Write `vtmb_sequences` again when the export moved how many sequences the file has,
    or which order they are in.

    An append leaves the new sequence in the file and in no panel, since its events, pose
    parameters and record tail all resolve through the stash. It also answers the marks the
    scene put on the list: a fresh stash carries no `new` on any entry.

    Only when the file just written is the one the stash describes: the stash belongs to
    the armature's own model, and an export to another path leaves that model alone --
    which is why the marks survive a save-as, where the next export to that path has the
    donor's own list to apply them to again.

    Returns how many sequences moved, and 0 when nothing was written.
    """
    sl = seqlist or {}
    # An animation removed without a sequence still renumbers the blend cells.
    moved = (max(len(dropped["seqs"]), bool(dropped["anim"])) + len(added)
             + len(sl.get("added") or ())
             + len(sl.get("removed") or ()) + int(sl.get("reordered") or 0)
             + len(sl.get("already_in_file") or ()))
    if not blender_export.same_file(written, src):
        return 0
    stash, srcs = obj.get("vtmb_sequences") or (), sl.get("srcs")
    if not moved and (srcs is None or srcs == [str(s.get("src")) for s in stash]):
        if srcs is not None:
            with open(written, "rb") as f:
                blender_export.stamp_file_sequences(obj, f.read(), srcs, sl["labels"])
        return 0
    waiting = {label for label, _name in sl.get("waiting") or ()}
    blender_export.stash_sequences(obj, mdl.Mdl(written), srcs, [
        s.to_dict() for s in stash if s.get("label") in waiting])
    return moved or 1


def _restamp_after_removal(written, src, anim_names, removed):
    """Stamp the actions of `src` with the slots its animations have after the one at
    `removed` was taken out, and answer the actions of that one, which are of no file from
    then on. `anim_names` are the names before. Nothing, where the file written is not `src`."""
    if not blender_export.same_file(written, src):
        return []
    slots = {act: blender_export.stamped_index(anim_names, act) for act in bpy.data.actions
             if act.get("vtmb_source") and blender_export.same_file(act["vtmb_source"], src)}
    left = []
    for act, i in slots.items():
        if i == removed:
            act[blender_export.COPY_OF] = str(act.get("vtmb_anim_name") or act.name)
            for key in ("vtmb_source", "vtmb_anim_index", "vtmb_anim_name",
                        blender_export.FILE_DIGEST):
                if key in act:
                    del act[key]
            left.append(act)
        elif i is not None:
            act["vtmb_anim_index"] = i - (i > removed)
    return left


def _report_removed_animation(op, obj, src, gone, left):
    """Says what the export removed, and what makes the next one write it again."""
    said = "removed animation %s%s" % (
        gone["anim"], " and the %d sequence%s that played only it"
        % (len(gone["seqs"]), "" if len(gone["seqs"]) == 1 else "s") if gone["seqs"] else "")
    own = [act.name for act in left
           if act.get(blender_import.IMPORT) == obj.get(blender_import.IMPORT)]
    if not blender_export.same_file(op.filepath, src):
        said += (". %s still has it, so the next export from there writes it again unless "
                 "Delete is set to it" % os.path.basename(src))
    elif own:
        said += (". The blend still has %s, which an export with Add the rest as new adds as a "
                 "new animation. Delete the action to prevent that" % blender_export.listed(own))
    op.report({"WARNING"}, said)


def _report_deleted_names(op, r):
    """Says which file bone each bone renamed and then deleted was taken for, and where the
    vertices of the deleted bones went."""
    for name, was in sorted(r["deleted_names"].items()):
        op.report({"INFO"}, "bone %r, deleted in the scene, is taken for %r of the file"
                  % (name, was))
    for obj, name, bone in r["deleted_groups"]:
        op.report({"WARNING"}, "%s: bone %r was deleted, so its vertices that no remaining bone "
                               "moves now follow %r, the nearest bone left above it. Its other "
                               "vertices keep their remaining bones" % (obj, name, bone))


def _restamp_event_ranges(obj, written, src, ranges, before):
    """Keep in `vtmb_sequences` which of its action's frames each written animation holds,
    where Scene range chose them. `before` is {label: (events, range)} from before a new
    stash was read off the file, whose events are placed in the range."""
    if not blender_export.same_file(written, src):
        return
    for seq in obj.get("vtmb_sequences") or ():
        label = str(seq.get("label") or "")
        events, was = before.get(label) or ((), None)
        chosen = ranges.get(label, was)
        if chosen:
            seq["event_range"] = chosen
            seq["events"] = events
        elif "event_range" in seq:
            del seq["event_range"]


def _report_events_outside(op, names):
    if names:
        op.report({"WARNING"}, "not written, outside the scene range: %s"
                  % blender_export.listed(names))


def _restamp_springbones(obj, written, src, scene):
    """Write each surviving chain's `vtmb_spring_index` again when the export moved how
    many spring bone chains the file has.

    A removal renumbers every later chain and an addition gives the new one an ordinal it
    never had, so a second export off the stamps this one read would retune -- or drop --
    the wrong record. The tombstone and the authored-chain marker go with them: both have
    been answered and a second export must not answer them twice.

    Only when the file just written is the one the scene reads, for the reason
    `_restamp_sequences` states: the stamps belong to the armature's own model and an export
    to another path leaves that model alone. Returns how many chains moved, 0 when nothing
    was written.
    """
    moved = len(scene.get("spring_added") or ()) + len(scene.get("spring_removed") or ())
    if not moved or not blender_export.same_file(written, src):
        return 0
    for (name, nth), k in (scene.get("spring_stamps") or {}).items():
        chain = blender_export.SpringChain(obj.pose.bones[name], nth)
        chain["vtmb_spring_index"] = k
        if "vtmb_spring_new" in chain:
            del chain["vtmb_spring_new"]
    for name, nth in scene.get("spring_gone") or ():
        blender_export.SpringChain(obj.pose.bones[name], nth).clear()
    return moved


def _restamp_renamed_anims(obj, written, src, renames, anim_names):
    """Bring `vtmb_anim_name` and the sequence stash's blend cells onto the names just
    written, and answer how many moved. `renames` is {index: name now} over `anim_names`, the
    names the file had. Where it had a name twice, the index says which one was renamed.

    Both name an animation of the armature's own model, so leaving them behind costs the
    next export twice over: `renamed_anims` compares the stamp against the file and stops
    seeing a second rename once the two disagree, and `apply_sequences` resolves every
    blend cell by name and refuses a file that no longer carries the one the stash holds.

    Only when the file just written is the one the scene reads, for the reason
    `_restamp_sequences` states -- an export to another path leaves the model the stamps
    describe alone, where the old names are still the current ones, so the next export
    derives the same rename off the same donor and lands in the same place.
    """
    if not renames or not blender_export.same_file(written, src):
        return 0

    def name_now(was, index):
        found = [i for i in renames if anim_names[i] == was]
        if anim_names.count(was) > 1:
            found = [i for i in found if index is not None and int(index) == i]
        return renames[found[0]] if found else None

    n = 0
    for act in bpy.data.actions:
        now = name_now(str(act.get("vtmb_anim_name") or ""), act.get("vtmb_anim_index"))
        if now is None or not blender_export.same_file(act.get("vtmb_source"), src):
            continue
        act["vtmb_anim_name"] = now
        n += 1
    for x in obj.get(blender_export.OTHER_FILES_ANIMS_KEY) or ():
        x["anim"] = name_now(x["anim"], None) or x["anim"]
    blender_export.rename_anims_in_copies(obj, {
        was: [renames.get(i, was) for i, name in enumerate(anim_names) if name == was]
        for was in {anim_names[i] for i in renames}})
    stash = [dict(x) for x in obj.get("vtmb_sequences") or ()]
    cells = 0
    for seq in stash:
        blends = [list(col) for col in seq.get("blends") or ()]
        hint = [list(col) for col in seq.get("blend_index") or ()]
        moved = False
        for x, col in enumerate(blends):
            for y, name in enumerate(col):
                now = name_now(name, hint[x][y] if x < len(hint) and y < len(hint[x]) else None)
                if now is not None:
                    col[y], moved, cells = now, True, cells + 1
        if moved:
            seq["blends"] = blends
    if cells:
        obj["vtmb_sequences"] = stash
    return n + cells


def _base_anims(path):
    if not path or not os.path.exists(path):
        return []
    key = (path, os.path.getmtime(path))
    if key not in _ANIM_CACHE:
        _ANIM_CACHE.clear()
        try:
            _ANIM_CACHE[key] = [(a.name, a.numframes) for a in mdl.Mdl(path).anims]
        except Exception:
            _ANIM_CACHE[key] = []
    return _ANIM_CACHE[key]


def _mesh_fields(op):
    return tuple(f for f, p in (("positions", "write_positions"),
                                ("normals", "write_normals"),
                                ("uvs", "write_uvs"),
                                ("weights", "write_weights"))
                 if getattr(op, p))


def _mesh_status(op, context, base, fields):
    """(models the scene supplies, models the file has, fields it cannot store, objects
    the export appends as models)."""
    try:
        m = _cached_mdl(base)
        m.exported_armature = _export_armature(context)
    except Exception:
        return 0, 0, [], 0
    no = set()
    for _bi, _mi, _bp, mo in mesh_write.models_of(m):
        no |= set(mesh_write.supported(mo.filetype, fields)[1])
    return (len(blender_export.mesh_objects(m, base)),
            sum(1 for x in mesh_write.models_of(m) if blender_export.drawn_model(x[3])),
            sorted(no),
            len(blender_export.new_model_objects(m, base, _export_armature(context))))


def _drop_takes(op, context, base):
    """Sequence labels a delete of `op.drop` would take with it, or None if the file has
    no such animation. The refusal itself is `mdl_build.remove_animation`'s; this only
    says what the user is about to lose."""
    try:
        m = _cached_mdl(base)
    except Exception:
        return None
    names = [a.name for a in m.anims]
    if op.drop not in names:
        return None
    i = names.index(op.drop)
    return [s.label for s in m.seqs
            if i in [x for col in s.blends for x in col]]


def _surplus_bones(op, context, base):
    """Bones the armature has and the file does not, for the dialog. [] on any error:
    the draw runs on every redraw and a bad path is the Model section's to report."""
    obj = _export_armature(context)
    if not base or obj is None or obj.type != "ARMATURE":
        return []
    try:
        return blender_export.surplus_bones(_cached_mdl(base), obj)
    except Exception:
        return []


def _mesh_verts(base):
    """Vertices the file's models declare. 0 for the animation libraries and null.mdl."""
    try:
        return sum(mo.numvertices
                   for _bi, _mi, _bp, mo in mesh_write.models_of(_cached_mdl(base)))
    except Exception:
        return 0


def _donor_cdtextures(base):
    """The directory list the file being rewritten already carries."""
    try:
        return list(_cached_mdl(base).material_paths)
    except Exception:
        return []


def _auto_name(op, context):
    """Which animation the active-action entry lands on, through the same resolver the
    write uses, so the dialog cannot name one slot while the write takes another."""
    obj = _export_armature(context)
    ad = obj.animation_data if obj else None
    path = _base_path(op, context)
    m = _cached_donor(path, obj)
    if m is None or not (ad and ad.action) or blender_export.is_left_out(ad.action, path, m):
        return None
    i = blender_export.slot_in_donor(m, ad.action)
    return None if i is None else (i, *_base_anims(path)[i])


def _matches(op, context):
    """(animation, action) pairs the every-matching-action mode would write, and the
    (animation, action, kept) triples it would leave out, with the actions it could add."""
    path = _base_path(op, context)
    anims = _base_anims(path)
    hits, unwritten, addable = _match_actions(path, _export_armature(context))
    return [(anims[i][0], a.name) for i, a in sorted(hits.items())], unwritten, addable


def _drop_items(self, context):
    """The file's animations, plus a first entry that removes none.

    Blender takes a dynamic enum's first item as its default, so the do-nothing entry has
    to be first or opening the dialog would arm a delete.
    """
    global _DROP_ITEMS
    items = [(NONE, "Nothing", "Remove no animation. The default")]
    for i, (n, nf) in enumerate(_base_anims(_base_path(self, context))):
        items.append((n, "[%d] %s" % (i, n),
                      "Remove %s, %d frames long, and every sequence left with nothing "
                      "to play. Where a sequence blends it alongside others the export asks "
                      "whether to keep it, since one corner of a blend grid cannot be left "
                      "empty" % (n, nf)))
    _DROP_ITEMS = items
    return _DROP_ITEMS


def _target_items(self, context):
    """Blender takes a dynamic enum's first item as its default, and falls back to it
    without saying so when a remembered value is gone from the rebuilt list."""
    global _ANIM_ITEMS
    auto = _auto_name(self, context)
    # Kept short: the collapsed widget is about 30 characters wide and truncates in the
    # middle, and the line under it already names the slot.
    items = [
        (ACTIVE, "The active action", "Replace the one animation the active action came "
         "from%s. The usual case: import a model, edit one animation, export it back"
         % (", %s" % auto[1] if auto else "")),
        (ALL, "Every matching action",
         "Replace each animation that has an action of the same name. Use this after "
         "editing several animations of one file in the same Blender session"),
        (NONE, "Nothing",
         "Leave every animation alone. The skeleton, the material names and the "
         "sequence table still go from the scene into the file, as they do on every "
         "export, and Mesh below adds the vertex fields it names"),
    ]
    anims = _base_anims(_base_path(self, context))
    if anims:
        items.append(None)
        for i, (n, nf) in enumerate(anims):
            cur = bool(auto) and auto[0] == i
            items.append((n, "[%d] %s%s" % (i, n, " (*)" if cur else ""),
                          "Replace %s, %d frames long, with the active action. %s"
                          % (n, nf,
                             "(*) is where the active action came from, so this writes "
                             "back to its own slot" if cur else
                             "Use this to put a pose authored elsewhere into a slot it "
                             "did not come from. The sequences that play %s keep their "
                             "activity and flags" % n)))
    _ANIM_ITEMS = items
    return _ANIM_ITEMS


_ANSWERS_KEY = "vtmb_answers"
_pending = {}
_question_items = []
_outer_report = None


@contextlib.contextmanager
def _reports_to(op):
    """Sends the reports of every export run inside to `op`, or to the operator of an
    enclosing `_reports_to`."""
    global _outer_report
    was = _outer_report
    _outer_report = was or op.report
    try:
        yield
    finally:
        _outer_report = was


class _ReportsToCaller:
    # A nested bpy.ops call never shows its reports to the user, and raises its errors.
    # `__getattribute__`, because Blender ignores a `report` method defined on the class.
    def __getattribute__(self, name):
        if name == "report" and _outer_report is not None:
            return _outer_report
        return super().__getattribute__(name)


def _remembered(context):
    try:
        got = json.loads(context.scene.get(_ANSWERS_KEY) or "{}")
    except ValueError:
        return {}
    return got if isinstance(got, dict) else {}


def _set_answers(op, context):
    """Hands `blender_export` the operator's answers and the ones the scene remembers."""
    if op.forget_answers and _ANSWERS_KEY in context.scene:
        del context.scene[_ANSWERS_KEY]
    try:
        given = json.loads(op.answers) if op.answers else {}
    except ValueError:
        given = {}
    blender_export.answers = given
    blender_export.remembered_answers = _remembered(context)


def _op_values(op):
    names = []
    for cls in reversed(type(op).__mro__):
        for k in getattr(cls, "__annotations__", {}):
            if k not in names:
                names.append(k)
    out = {}
    for k in names:
        v = getattr(op, k, None)
        if v is not None:
            out[k] = v if isinstance(v, (str, int, float, bool, set)) else tuple(v)
    return out


@contextlib.contextmanager
def _edits_in_data(context):
    """Blender keeps an edit made in Edit Mode, or in Sculpt Mode under dyntopo, out of the
    mesh or armature the export reads. Takes every such object out of Edit Mode, and on exit
    puts the modes, the active object and the selection back."""
    layer = context.view_layer
    objs = list(layer.objects)
    if any(o.mode == "SCULPT" for o in objs):
        bpy.ops.ed.flush_edits()
    edited = [o for o in objs if o.mode == "EDIT" and o.type in ("MESH", "ARMATURE")]
    if not edited:
        yield
        return
    active, selected = layer.objects.active, {o for o in objs if o.select_get()}
    # One mode change moves every selected object of the active one's type.
    for o in edited:
        if o.mode == "EDIT":
            layer.objects.active = o
            bpy.ops.object.mode_set(mode="OBJECT")
    layer.objects.active = active
    try:
        yield
    finally:
        for o in objs:
            o.select_set(o in edited)
        for o in sorted(edited, key=lambda o: o != active):
            layer.objects.active = o
            if o.mode != "EDIT" and bpy.ops.object.mode_set.poll():
                bpy.ops.object.mode_set(mode="EDIT")
        for o in objs:
            o.select_set(o in selected)
        layer.objects.active = active


# (name in the scene, name in the file) of the materials the running export writes under the
# name they were imported with.
_renamed_materials = []


def _reads_edits(execute):
    """An export's `execute` with `_edits_in_data`, `imported_material_names` and
    `names_in_file_letters` around it. A message box it returns opens after the user's mode is
    back."""
    @functools.wraps(execute)
    def run(self, context):
        obj = _export_armature(context)
        if obj is None:
            return execute(self, context)
        meshes = blender_export.armature_meshes(context.scene, obj)
        base = _base_path(self, context) if hasattr(self, "source") else self.filepath
        dirs_in_file = (_donor_cdtextures(base)
                        if hasattr(self, "source") and self.cdtexture else ())
        with _edits_in_data(context), blender_export.imported_material_names(
                context, meshes, obj) as _renamed_materials[:]:
            _set_answers(self, context)
            try:
                with blender_export.names_in_file_letters(
                        self, obj, meshes, base, dirs_in_file):
                    got = execute(self, context)
            except blender_export.Question as exc:
                got = _question(self, context, exc)
            except blender_export.SceneRefused as exc:
                self.report({"ERROR"}, "refused: %s" % exc)
                got = {"CANCELLED"}
            finally:
                blender_export.answers = {}
        return got() if callable(got) else got
    return run


def _question(op, context, exc):
    """A function that asks the user in a message box and returns the operator's result, or
    without a window the result of reporting the refusal."""
    if context.window is None or bpy.app.background:
        op.report({"ERROR"}, "refused: %s. Nothing was written. A script answers with "
                             "answers=%r, where %s"
                  % (exc, json.dumps({exc.key: exc.choices[0][0]}, ensure_ascii=False),
                     ", ".join('"%s" is %s' % c[:2] for c in exc.choices)))
        return {"CANCELLED"}
    print("The export asks: %s" % exc)
    values = _op_values(op)
    values["answers"] = json.dumps(dict(blender_export.answers))
    values["forget_answers"] = False
    token = "%x" % (len(_pending) + 1)
    _pending.clear()
    _pending[token] = {"op": type(op).bl_idname, "values": values, "site": exc.site,
                       "key": exc.key}
    _question_items[:] = [tuple(c) for c in exc.choices]

    def show():
        with _reports_to(op):
            got = bpy.ops.vtmb.export_question("INVOKE_DEFAULT", token=token, lines=str(exc))
        # FINISHED only when a script answered the box in advance (`skip_dialogs`).
        return {"FINISHED"} if "FINISHED" in got else {"CANCELLED"}
    return show


def _export_without_donor(op, arm_obj):
    """Runs the export with no donor in place of `op`, the one with a donor, with the options
    the two share."""
    names = {"filepath", *EXPORT_OT_vtmb_mdl_scratch.__annotations__}
    values = {k: v for k, v in _op_values(op).items() if k in names}
    values.update(scale=float(arm_obj.get("vtmb_scale", 1.0) or 1.0), forget_answers=False,
                  cdtexture=op.cdtexture or _scratch_cdtexture(arm_obj))
    if op.root_motion == "keep":
        values["root_motion"] = "per_action"
    with _reports_to(op):
        return bpy.ops.export_scene.vtmb_mdl_scratch("EXEC_DEFAULT", **values)


# Text lines and choices together that keep a box within 1000 pixels of window height.
_QUESTION_ROWS = 23


class VTMB_OT_export_question(bpy.types.Operator):
    """What the export does with something it cannot write as the scene has it"""
    bl_idname = "vtmb.export_question"
    # Blender pushes no undo step for the export run inside this one, so this one takes it.
    bl_label = "Export VTMB Model " + VERSION
    bl_options = {"INTERNAL", "UNDO"}

    choice: bpy.props.EnumProperty(
        name="Choice", options={"SKIP_SAVE"},
        items=lambda self, context: _question_items or [("NONE", "Nothing", "")])
    remember: bpy.props.BoolProperty(
        name="Remember", options={"SKIP_SAVE"},
        description="Save this answer in the .blend for every case of this kind. The "
                    "export dialog's Questions section forgets it")
    token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    lines: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(
            self, width=560, title="The export cannot write this as it stands",
            confirm_text="Export")

    def draw(self, context):
        col = self.layout.column()
        rows = [""]
        for w in self.lines.split():
            if len(rows[-1]) + len(w) > 90:
                rows.append("")
            rows[-1] = (rows[-1] + " " + w).strip()
        fit = max(6, _QUESTION_ROWS - len(_question_items))
        if len(rows) > fit:
            rows[fit - 1:] = ["%d more lines are left out: the full text is in Window > Toggle "
                              "System Console" % (len(rows) - fit + 1)]
        for line in rows:
            col.label(text=line)
        col.separator()
        col.prop(self, "choice", expand=True)
        col.prop(self, "remember")

    def execute(self, context):
        pend = _pending.pop(self.token, None)
        if pend is None or self.choice == "NONE":
            return {"CANCELLED"}
        if self.remember and pend["site"] in _ASKED:
            context.scene[_ASKED[pend["site"]]] = self.choice.upper()
        elif self.remember:
            kept = _remembered(context)
            kept[pend["site"]] = self.choice
            context.scene[_ANSWERS_KEY] = json.dumps(kept, sort_keys=True)
        values = dict(pend["values"])
        given = json.loads(values["answers"])
        given[pend["key"]] = self.choice
        values["answers"] = json.dumps(given)
        group, name = pend["op"].split(".")
        with _reports_to(self):
            return getattr(getattr(bpy.ops, group), name)("EXEC_DEFAULT", **values)


def _refused():
    """Every module's `Refused`, looked up at the raise: `register` reloads the modules, and
    a tuple built at import would keep the classes the reload replaced."""
    return (mdl_build.Refused, mdl_rebuild.Refused, blender_scratch.Refused,
            bone_templates.Refused, cloth.Refused, mdl.UnreadableFile, phy.PhyError)


class VTMB_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    game_root: bpy.props.StringProperty(
        name="Game root", subtype="DIR_PATH", default="",
        description="The dir holding Vampire\\ and the mod dirs beside it")
    mods: bpy.props.StringProperty(
        name="Mod dirs", default="Unofficial_Patch;Vampire",
        description="Searched in this order, as the engine's -game argument would. "
                    "No file on disk records the order, so it has to be stated")
    extract_root: bpy.props.StringProperty(
        name="Extracted content", subtype="DIR_PATH", default="",
        description="Extra tree holding models/ and materials/, searched last. Optional: "
                    "a plain install already gives geometry, animation and textures, "
                    "since the packs are read directly and .tth/.ttz is decoded. Point "
                    "it at your own converted art, or at an extraction like VpkContent "
                    "whose loose .tga then win over the packed originals")

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "game_root")
        col.prop(self, "mods")
        col.prop(self, "extract_root")


def _prefs(context):
    addon = context.preferences.addons.get(__package__)
    p = getattr(addon, "preferences", None)
    if p is None:
        return "", (), ()
    return p.game_root, paths.split_list(p.mods), paths.split_list(p.extract_root)


class IMPORT_OT_vtmb_mdl(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.vtmb_mdl"
    bl_label = "Import VTMB Model " + VERSION
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".mdl"
    filter_glob: bpy.props.StringProperty(default="*.mdl", options={"HIDDEN"})

    use_packs: bpy.props.BoolProperty(
        name="Read game VPKs", default=True,
        description="Search the pack0NN.vpk archives under Game root as well as the loose "
                    "trees. Off restricts every lookup -- materials, textures and the "
                    "include-model chain -- to loose files, which on a stock install finds "
                    "almost nothing: a shipped model then imports untextured and a "
                    "character's animations do not resolve. Only useful against an "
                    "unpacked tree, or to prove a loose file is the one being read")
    with_mesh: bpy.props.BoolProperty(
        name="Mesh", default=True,
        description="Read the geometry: vertices, UVs, vertex groups and materials. "
                    "Faces come from the .vtx file beside the .mdl. Off leaves the "
                    "armature and its animations alone")
    with_flexes: bpy.props.BoolProperty(
        name="Flexes as shape keys", default=True,
        description="Build one shape key per flex the model names -- the facial morphs "
                    "195 of the shipped models carry. A morph the file holds as two "
                    "records, each drawn over its own weight range, is two keys, the "
                    "second named with Blender's .001. Position deltas only: a shape key "
                    "holds coordinates, so the normal delta each flex record also "
                    "carries stays in the file and out of the scene. An export onto the "
                    "file writes it back with an unedited key, and an export without a "
                    "donor computes it for every key from the morphed geometry. Off "
                    "leaves the mesh with no shape keys at all")
    with_phy: bpy.props.BoolProperty(
        name="Collision", default=True,
        description="Read the .phy beside the model, or in the packs: one wire mesh per "
                    "solid, parented to its bone, each loose part one convex piece. An "
                    "export writes an edited one back, asking about a part with a dent in "
                    "it, drops the solid of a deleted one and adds one for a new one")
    with_anims: bpy.props.BoolProperty(
        name="Animations", default=True,
        description="Import animations as actions")
    with_chained: bpy.props.BoolProperty(
        name="Chained models", default=True,
        description="Follow the include-model chain, which is where a character "
                    "model's animations actually live. Good for browsing what a "
                    "character can play, bad for editing one: a PC model chains to "
                    "about 1650 animations and Blender stutters for seconds at a time. "
                    "Turn it off, or pair it with a name filter, when authoring. Needs "
                    "Game root set in the addon preferences unless the chain sits under "
                    "this file's own tree")
    root_motion: bpy.props.BoolProperty(
        name="Root motion", default=True,
        description="Put back the motion studiomdl took out of the animation and left in "
                    "mstudiomovement_t, so a walk cycle crosses the scene instead of "
                    "marching in place. Off gives the bone data exactly as stored")
    anim_filter: bpy.props.StringProperty(
        name="Name filter", default="",
        description="Only import animations whose name contains this")
    max_anims: bpy.props.IntProperty(
        name="Max animations", default=0, min=0,
        description="0 imports every match; the chain of a player model holds "
                    "thousands, so pair 0 with a filter")

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = False
        lay.prop(self, "use_packs")
        lay.prop(self, "with_mesh")
        sub = lay.column()
        sub.enabled = self.with_mesh
        sub.prop(self, "with_flexes")
        lay.prop(self, "with_phy")
        lay.prop(self, "with_anims")
        col = lay.column()
        col.enabled = self.with_anims
        for p in ("with_chained", "root_motion", "anim_filter", "max_anims"):
            col.prop(self, p)
        if not self.with_anims:
            lay.label(text="Animations off: the four above only pick animations",
                      icon="INFO")

    def invoke(self, context, event):
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return super().invoke(context, event)

    def execute(self, context):
        game_root, mods, extract = _prefs(context)
        try:
            r = blender_import.import_mdl(
                context, self.filepath, anim_filter=self.anim_filter,
                max_anims=self.max_anims,
                with_mesh=self.with_mesh, with_flexes=self.with_flexes,
                with_phy=self.with_phy, with_anims=self.with_anims, with_chained=self.with_chained,
                game_root=game_root, mods=mods, extra_roots=extract,
                use_packs=self.use_packs, root_motion=self.root_motion)
        except mdl.UnreadableFile as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, "%s: %s -- traceback on the console"
                        % (type(exc).__name__, exc))
            return {"CANCELLED"}
        if r["warning"]:
            self.report({"WARNING"}, r["warning"])
        for name, num_cloths in r["cloths"]:
            if num_cloths > 1:
                self.report({"INFO"}, "%s has %d cloths. Under Show, in the Cloth panel, pick the "
                                      "one whose settings you want to see or change"
                            % (name, num_cloths))
        self.report({"INFO"}, "vtmb mdl: %d bones, %d verts, %d faces, %d animations "
                              "(%d chained), %d sequences, %d/%d materials textured, "
                              "%d collision solids"
                    % (r["bones"], r["verts"], r["faces"], r["anims"],
                       r["chained"], r["seqs"], r["textured"], r["materials"], r["hulls"]))
        return {"FINISHED"}


_ASKED = {"chained_actions": "vtmb_chained_actions", "mismatched_vtx": "vtmb_mismatched_vtx",
          "mismatched_dx7": "vtmb_mismatched_dx7", "missing_vtx": "vtmb_missing_vtx"}
_ASKED_LABELS = {"chained_actions": "Actions of included models",
                 "mismatched_vtx": "Another model's .dx80.vtx",
                 "mismatched_dx7": "Another model's .dx7_2bone.vtx",
                 "missing_vtx": "No .dx80.vtx"}


def _asked_default(prop):
    return "STOP" if prop.startswith("mismatched") else "ASK"


def _chained_actions_text(chained, base):
    files = sorted({os.path.basename(a["vtmb_source"].split("!")[-1]) for a in chained})
    return ("%d action%s came from %s, which %s includes: %s.\n"
            "Written into %s, they would replace %s animations of the same index."
            % (len(chained), "" if len(chained) == 1 else "s", blender_export.listed(files),
               os.path.basename(base),
               blender_export.listed(a.name for a in chained),
               "them" if len(files) > 1 else "it",
               "their" if len(files) > 1 else "its"))


_REPLACE_NOTHING_CHOICE = (
    "nothing", "Write the meshes alone",
    "No action is written, as Replace set to Nothing does, and the meshes and the rest are "
    "written as the scene has it")

CHAINED_ACTIONS_CHOICES = (
    ("skip", "Skip them (recommended)", "Only this model's own actions are written"),
    ("write", "Write each into its included model",
     "Animations only, poses matched by bone name, the included model's animation names kept"))


class VTMB_OT_chained_actions(bpy.types.Operator):
    """Ask whether the export writes actions of included models into those models"""
    bl_idname = "vtmb.chained_actions"
    bl_label = "Actions of included models"
    bl_options = {"INTERNAL"}

    choice: bpy.props.EnumProperty(
        name="Choice", options={"SKIP_SAVE"},
        items=tuple((v.upper(), label, d) for v, label, d in CHAINED_ACTIONS_CHOICES))
    remember: bpy.props.BoolProperty(
        name="Remember", options={"SKIP_SAVE"},
        description="Save this answer in the .blend. The export dialog's Questions section "
                    "changes it")
    lines: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(
            self, width=520, title=self.bl_label, confirm_text="Export")

    def draw(self, context):
        col = self.layout.column()
        for line in self.lines.split("\n"):
            col.label(text=line)
        col.separator()
        col.prop(self, "choice", expand=True)
        col.prop(self, "remember")

    def execute(self, context):
        if self.remember:
            context.scene[_ASKED["chained_actions"]] = self.choice
        bpy.ops.export_scene.vtmb_mdl("INVOKE_DEFAULT", chained_actions=self.choice)
        return {"FINISHED"}


class VTMB_OT_mismatched_vtx(bpy.types.Operator):
    """Ask what to do with a .vtx that belongs to another model, then open the export"""
    bl_idname = "vtmb.mismatched_vtx"
    bl_label = "Another model's .vtx"
    bl_options = {"INTERNAL"}

    case: bpy.props.EnumProperty(
        items=(("DX80", "dx80", ""), ("DX7", "dx7_2bone", ""), ("MISSING", "missing", "")),
        options={"HIDDEN", "SKIP_SAVE"})
    choice: bpy.props.EnumProperty(
        name="Choice", options={"SKIP_SAVE"},
        items=(("REWRITE", "Write a new .vtx from the scene's meshes",
                "Every model is rebuilt from the scene, and a model the scene has no mesh "
                "of is written with no mesh"),
               ("ANIMATIONS_ONLY", "Export the animations only",
                "Only the armature's bones and the animations are written. The .vtx is "
                "copied as it is, so the game still draws no geometry for this model"),
               ("REMAKE", "Remake the .dx7_2bone.vtx (recommended)",
                "Written from nothing off the triangles of the .dx80.vtx"),
               ("KEEP", "Keep it as it is",
                "Under -dxlevel 70 the game draws no geometry for this model"),
               ("NO_VTX", "Export without a .vtx",
                "The game draws no geometry for this model")))
    lines: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    can_rewrite: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    remember: bpy.props.BoolProperty(
        name="Remember", options={"SKIP_SAVE"},
        description="Save this answer in the .blend. The export dialog's Questions section "
                    "changes it")

    def invoke(self, context, event):
        self.choice = ("REMAKE" if self.case == "DX7" else
                       "REWRITE" if self.can_rewrite else
                       "NO_VTX" if self.case == "MISSING" else "ANIMATIONS_ONLY")
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(
            self, width=520, title=self.bl_label, confirm_text="Export")

    def draw(self, context):
        col = self.layout.column()
        for line in self.lines.split("\n"):
            col.label(text=line)
        col.separator()
        offered = (("REMAKE", "KEEP") if self.case == "DX7" else
                   ("REWRITE", "NO_VTX") if self.case == "MISSING" and self.can_rewrite else
                   ("NO_VTX",) if self.case == "MISSING" else
                   ("REWRITE", "ANIMATIONS_ONLY") if self.can_rewrite else
                   ("ANIMATIONS_ONLY",))
        for value in offered:
            col.prop_enum(self, "choice", value)
        col.prop(self, "remember")

    def execute(self, context):
        if self.remember and not (self.choice == "REWRITE" and not self.can_rewrite):
            prop, value = (("mismatched_dx7", self.choice) if self.case == "DX7" else
                           ("missing_vtx", "REWRITE" if self.choice == "REWRITE" else "KEEP")
                           if self.case == "MISSING" else ("mismatched_vtx", self.choice))
            context.scene[_ASKED[prop]] = value
        if self.case == "DX7":
            bpy.ops.export_scene.vtmb_mdl("INVOKE_DEFAULT", mismatched_dx7=self.choice)
        elif self.choice == "REWRITE" and not self.can_rewrite:
            return {"CANCELLED"}
        elif self.case == "MISSING":
            bpy.ops.export_scene.vtmb_mdl(
                "INVOKE_DEFAULT", missing_vtx="REWRITE" if self.choice == "REWRITE" else "KEEP")
        else:
            bpy.ops.export_scene.vtmb_mdl("INVOKE_DEFAULT", mismatched_vtx=self.choice)
        return {"FINISHED"}


def _report_undriven_flexes(op, names):
    if names:
        op.report({"WARNING"},
                  "%d flex%s written that no flex rule or eyeball names, so the game never "
                  "draws %s: %s. Add a rule for each in VTMB flex controllers"
                  % (len(names), "" if len(names) == 1 else "es",
                     "it" if len(names) == 1 else "them", blender_export.listed(names)))


def _report_flex_steps_without_key(op, gone):
    if gone:
        said = ["%s: %s%s" % (obj, key, "" if (key, n) == (fd, 1) else
                              " (flexdesc %s, step %d of %d)" % (fd, k, n) if n > 1
                              else " (flexdesc %s)" % fd)
                for obj, key, fd, k, n in gone]
        op.report({"WARNING"},
                  "%d of the file's flex steps not written, because no shape key "
                  "is named for %s any more -- deleted or renamed: %s. A renamed "
                  "key is written as a new flex under its new name; rename it back "
                  "to keep the file's"
                  % (len(gone), "it" if len(gone) == 1 else "them",
                     blender_export.listed(said)))


def _report_lost_key_windows(op, objs):
    """Name the keys given a flex and a window in the panel that are gone, where a key has none
    set, as after a rename."""
    for obj in objs:
        keys = obj.data.shape_keys
        names = [kb.name for kb in keys.key_blocks][1:] if keys else []
        # An export to a new file puts the stamps back under the old names of keys it knew again.
        renamed = blender_export.renamed_authored_keys(obj)
        known = {old for old, _flex, _targets in renamed.values()}
        lost = [n for n in obj.get(blender_panel.FLEX_AUTHORED) or ()
                if n not in names and n not in known]
        new = [n for n in names
               if n not in (obj.get("vtmb_flex_names") or ()) and n not in renamed]
        if lost and new:
            op.report({"WARNING"}, "%s: the flex and window set for %s are not written, since no "
                                   "shape key has that name any more -- deleted or renamed. "
                                   "Written under a key's own name at the default window: %s. "
                                   "Rename a key back, or use Set flex and window on it again"
                      % (obj.name, blender_export.listed(lost), blender_export.listed(new)))


def _report_normals_past_limit(op, rows):
    for name, num in rows:
        op.report({"WARNING"}, "%s was written with the imported normals. With the ones Blender "
                               "shows, it would need %d vertices, and the game draws nothing of "
                               "a model of more than %d: shade fewer of its faces flat, or mark "
                               "fewer edges sharp"
                  % (name, num, blender_export.build_mod.MAXSTUDIOVERTS))


def _report_cloth_box_off(op, r):
    for name in r["cloth_box_off"]:
        op.report({"WARNING"}, "%s: the mesh has the particles and pins of a cloth, but its Cloth "
                               "box is unticked, so all of it is drawn rigidly. Tick the box to "
                               "have it simulated" % name)


def _report_joined_garments(op, r):
    for name, num_garments, written, others, has_part_made_here in r["joined_garments"]:
        several, one = (
            ("garments of several models are in one cloth of it, and each of them gets",
             "The settings of one of them can't be read",
             "A joined garment keeps its own where it has pins, no face joins it to another one, "
             "and the object has at most %d cloths, the most that the game has room for. Leave "
             "it an object of its own otherwise" % blender_export.MAX_CLOTHS_PER_MODEL),
            ("the garment joined into it gets", "The garment's own can't be read",
             "If it should keep its own, set them on %s" % name))
        about, unread, remedy = several if num_garments > 1 else one
        if any(model == "" for model, _own in others):
            remedy = several[2]
        if others:
            op.report({"WARNING"}, "%s: %s its Cloth settings: %s. %s. %s"
                      % (name, about, written, ". ".join(
                          unread if model is None else
                          "The file has other ones for model %r: %s" % (model, own) if model else
                          "As an object of its own it had %s" % own
                          for model, own in others), remedy))
        if has_part_made_here:
            op.report({"WARNING"}, "%s: a part of its cloth isn't from the imported model, and "
                                   "gets the same Cloth settings as the rest: %s. If it was an "
                                   "object with other ones, a join dropped them. Leave it an "
                                   "object of its own to have both" % (name, written))


def _report_ignored_pins(op, r):
    for name, num in r["ignored_pins"]:
        if num:
            op.report({"WARNING"}, "%s: %d of the vertices in its pin group are on faces that the "
                                   "file draws rigidly, and these stay rigid. To have them "
                                   "simulated, separate them from the cloth into an object of "
                                   "their own. A garment cut from such faces can be joined again "
                                   "once you have unticked its Cloth box and ticked it"
                      % (name, num))


def _report_vertices_joined_by_face(op, r):
    for name, num in r["joined_by_face"]:
        if num:
            op.report({"WARNING"}, "%s: %d %s simulated as cloth, though not in the file and in a "
                                   "part with no pin of its own, since a face joins that part to "
                                   "the imported cloth. It stays rigid when it's kept as a "
                                   "separate object, or joined with no vertex merged and no face "
                                   "between the two"
                      % (name, num, "vertex is" if num == 1 else "vertices are"))


def _report_pins_with_vertex_taken_out(op, r):
    for name, num in r["pins_with_vertex_taken_out"]:
        op.report({"WARNING"}, "%s: %d pin%s of its cloth %s still pinned, because one of the "
                               "pin's vertices is in the pin group while others are out. To free "
                               "a pin, take every vertex of it out. They can lie up to 0.1 units "
                               "apart, so select them with Box Select and X-Ray on"
                  % (name, num, *(("", "is") if num == 1 else ("s", "are"))))


def _report_settings_of_joined_cloth(op, rows):
    for name, model in dict.fromkeys(rows):
        if model is None:
            op.report({"WARNING"}, "%s: a part of it has pins and is written rigid, since its "
                                   "Cloth box was never ticked. It was added in Edit Mode, or "
                                   "was an object of its own before a join. To have it "
                                   "simulated, untick the box of %s and tick it again"
                      % (name, name))
            continue
        op.report({"WARNING"}, "%s: the object of model %r was joined into it, and a join drops "
                               "that object's Cloth settings, so the ones of its file are "
                               "written. If you changed any after the last export, set them on "
                               "%s too" % (name, model, name))


def _report_flexed_cloth(op, r):
    for model, stuck, moved in r.get("cloth_flexed") or ():
        op.report({"WARNING"}, "model %s: %d of the %d vertices its shape keys move are drawn "
                               "in cloth triangles, so the game doesn't morph them"
                  % (model, stuck, moved))


class EXPORT_OT_vtmb_mdl(_ReportsToCaller, bpy.types.Operator, ExportHelper):
    bl_idname = "export_scene.vtmb_mdl"
    bl_label = "Export VTMB Model " + VERSION
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".mdl"
    filter_glob: bpy.props.StringProperty(default="*.mdl", options={"HIDDEN"})

    source: bpy.props.StringProperty(
        name="Rewrite", subtype="FILE_PATH", default="", options={"HIDDEN"},
        description="Scripting only: rewrite this .mdl instead of the one the active "
                    "action was imported from. The armature must carry every bone it has")
    # Drawn disabled purely to hang a tooltip off the filename; a label cannot have one.
    reading: bpy.props.StringProperty(
        name="File", default="",
        description="The .mdl the active action was imported from, or for an action made "
                    "in Blender the one the armature was imported from. It is the template "
                    "for the output: its hitboxes, attachments, cloth, flex, spring bones and "
                    "every animation you are not replacing are copied across byte for "
                    "byte, and so are its mesh, skeleton, materials and sequences unless "
                    "you tick them below. Everything written comes from this scene's "
                    "armature and meshes; nothing else in the scene reaches the file")
    target: bpy.props.EnumProperty(
        name="Replace", items=_target_items,
        description="Which of that file's animations get poses from Blender. The rest of "
                    "the file changes only where Mesh below says so")
    add_new: bpy.props.BoolProperty(
        name="Add the rest as new", default=False,
        description="Append every action that matches no animation of the file, and every "
                    "copy of an imported action that is still in the scene, "
                    "instead of listing it under Not written and dropping it. Each "
                    "gets a sequence of the same name, because the engine reaches an "
                    "animation only through one. Nothing is renumbered -- the "
                    "appended animation goes on the end and every index already "
                    "stored points below it -- and the animations already in the file "
                    "keep their poses, since one posscale/rotscale set serves the "
                    "whole file and they are re-encoded when a new pose widens it")
    drop: bpy.props.EnumProperty(
        name="Delete", items=_drop_items,
        description="One animation to remove from the file, taken after everything "
                    "else so the slots above still mean what they said. The sequences "
                    "it leaves with nothing to play go with it -- the engine reaches an "
                    "animation only through a sequence -- and where a sequence blends it "
                    "alongside others the export asks whether to keep it. The action "
                    "stays in the blend; delete that too if you do not want it appended "
                    "back")
    write_vmt: bpy.props.BoolProperty(
        name="Write .vmt for new materials", default=False,
        description="A material slot the file has no texture record for gets one, and "
                    "with this also a materials/<dir>/<name>.vmt beside the model, so it "
                    "resolves to something rather than the purple checkerboard. So does "
                    "any other material of the model whose .vmt is found nowhere, a renamed "
                    "one's being a copy of its .vmt under the new name. The .mdl "
                    "carries only a name and a directory list, so without the .vmt "
                    "nothing says which image the material means. An eye mesh's is the "
                    ".vmt it was imported with, $basetexture pointed at its image, and "
                    "the export asks when there is none to copy. An existing .vmt is "
                    "never overwritten")
    write_tth: bpy.props.BoolProperty(
        name="Write .tth/.ttz for new materials", default=False,
        description="The image on that material's Image Texture node, written as the "
                    ".tth/.ttz pair the .vmt's $basetexture names, so the material draws "
                    "that image and not the purple checkerboard. A full mip chain, in "
                    "whichever format the box below names. A material with no Image "
                    "Texture, or with several and "
                    "none of them feeding Base Color, is named in the report and skipped. "
                    "Neither half of an existing pair is overwritten. Nothing looks for "
                    "the image at all unless a .vmt is there too")
    chained_actions: bpy.props.EnumProperty(
        name="Actions of included models", default="ASK", options={"HIDDEN", "SKIP_SAVE"},
        items=(("ASK", "Ask", "The dialog asks. A script that runs the export straight gets "
                "Skip"),
               ("SKIP", "Skip", "Only this model's own actions are written"),
               ("WRITE", "Write into them",
                "Each edited action of an included model is written into that model, "
                "animations only")),
        description="What the export does with the armature's actions that were imported "
                    "from a model this one includes")
    asked_was: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    mismatched_vtx: bpy.props.EnumProperty(
        name="Another model's .vtx", default="STOP", options={"HIDDEN", "SKIP_SAVE"},
        items=(("STOP", "Ask", "The dialog asks. A script that runs the export straight is "
                "refused, and nothing is written"),
               ("REWRITE", "Write a new .vtx",
                "Rebuild every model from the scene and write each .vtx flavour beside the "
                "source from nothing"),
               ("ANIMATIONS_ONLY", "Export the animations only",
                "Write only the armature's bones and the animations, and copy every .vtx "
                "as it is, so the game still draws no geometry")),
        description="What the export does when the .dx80.vtx beside the source has another "
                    "checksum than the .mdl's. The game draws no geometry from such a pair. "
                    "Set by the message box the dialog opens on one")
    missing_vtx: bpy.props.EnumProperty(
        name="No .vtx", default="ASK", options={"HIDDEN", "SKIP_SAVE"},
        items=(("ASK", "Ask", "The dialog asks. A script that runs the export straight gets Keep"),
               ("KEEP", "Keep", "Write the .mdl with no .vtx"),
               ("REWRITE", "Write a new .vtx",
                "Rebuild every model from the scene and write a .vtx beside the export")),
        description="What the export does when no .dx80.vtx of the source is beside it, on a "
                    "content root or in a pack. Set by the message box the dialog opens on one")
    answers: bpy.props.StringProperty(
        options={"HIDDEN", "SKIP_SAVE"},
        description='JSON {"site" or "site/instance": choice} for the message boxes')
    forget_answers: bpy.props.BoolProperty(
        name="Forget the remembered answers", options={"SKIP_SAVE"},
        description="Clear every message box answer saved in the .blend before exporting")
    mismatched_dx7: bpy.props.EnumProperty(
        name="Another model's .dx7_2bone.vtx", default="STOP",
        options={"HIDDEN", "SKIP_SAVE"},
        items=(("STOP", "Ask", "The dialog asks. A script that runs the export straight is "
                "refused, and nothing is written"),
               ("REMAKE", "Remake", "Write it from nothing off the .dx80.vtx"),
               ("KEEP", "Keep", "Copy it as it is")),
        description="What the export does when the .dx7_2bone.vtx beside the source has "
                    "another checksum than the .mdl's and the .dx80.vtx is the model's own. "
                    "Set by the message box the dialog opens on one")
    write_2bone_vtx: bpy.props.BoolProperty(
        name="Also rewrite .dx7_2bone.vtx", default=False,
        description="Rewrite the second strip file beside the model as well as the "
                    ".dx80.vtx. The engine asks for it only under -dxlevel 70, and "
                    "leaving it alone leaves it describing the old geometry, which is "
                    "what the report warns about. It caps bones at two per triangle "
                    "where the .dx80.vtx allows nine, so it is revised from its own copy "
                    "and not derived from the other one. An export that changes how many "
                    "meshes a model has, deletes bones, or writes a changed model to another "
                    "file, writes the one beside the exported .mdl anew from the .dx80.vtx "
                    "with this off too. Nothing happens when no "
                    ".dx7_2bone.vtx sits beside the source")
    write_cloth: bpy.props.BoolProperty(
        name="Cloth from the scene", default=True,
        description="Refit each cloth object to the scene before writing: the stiffness, "
                    "slack and gravity on the VTMB cloth panel, and the rest length of "
                    "every spring against where its vertex now sits. A model of the file "
                    "without cloth whose Cloth box is ticked gets one. Off leaves the "
                    "file's own cloth object alone, which after a geometry edit simulates "
                    "the garment the model used to be; either way the report says what "
                    "the scene asked for. Where the scene and the file already agree, the "
                    "file's own cloth is written")
    write_flexes: bpy.props.BoolProperty(
        name="Shape keys as flexes", default=False,
        description="Rewrite each model's flexes from its shape keys -- the way to get a "
                    "facial morph authored in Blender into the file. Off keeps the "
                    "file's own flex records, also on a piece separated from its mesh or "
                    "joined back, and a vertex you added moves with none unless it is a "
                    "copy of one of the file's. On, an unedited key "
                    "is written as the file had it, and an edited one is the scene's "
                    "morph entire and not a patch: a shape key holds coordinates, "
                    "so the normal delta each flex record also carries is recomputed from "
                    "the morphed geometry and whatever the file said is gone. A model "
                    "whose vertex numbering the scene cannot reproduce is named in the "
                    "report and left alone, since the vertanim key is an index into the "
                    "mesh and nothing bounds it")
    tth_format: bpy.props.EnumProperty(
        name="Texture format", default="auto",
        items=[("auto", "Automatic",
                "DXT5 where the image uses alpha at all, DXT1 where it does not"),
               ("dxt1", "DXT1", "0.5 bytes a texel and no alpha"),
               ("dxt5", "DXT5", "1 byte a texel, alpha to about 1/16 of a step"),
               ("bgra", "BGRA8888 (uncompressed)",
                "4 bytes a texel and no compression loss -- 16 of the 83 shipped normal "
                "maps carry it")],
        description="What format the .tth/.ttz pair stores. The corpus is DXT5 x51, "
                    "BGRA8888 x16, DXT1 x13 and BGR888 x3 over the 83 normal maps that "
                    "decode, so compressed is the shipped norm and uncompressed is 4x to "
                    "8x the size")
    fit_hull: bpy.props.BoolProperty(
        name="Refit the bounding boxes", default=False,
        description="Recompute the movement hull from the mesh in the scene, and re-sweep "
                    "every sequence's cull box over the animations being exported. Off "
                    "keeps what the file shipped, which after a geometry change describes "
                    "where the vertices used to be. The model's own bounds start from "
                    "the header hull and are only widened by the playing sequence's box, "
                    "but what gets drawn is bounded by that sequence box alone, so a zero "
                    "one leaves the model visible only while its origin is on screen -- "
                    "and costs the entity the collision radius taken off the same six "
                    "floats. A sequence whose animations you are not exporting cannot be "
                    "swept and is left alone")
    model_name: bpy.props.StringProperty(
        name="Name in the file", default="",
        description="What studiohdr_t.name says this model is. Blank takes it from where "
                    "you are saving -- from this dialog only, so a script that does not "
                    "set it keeps the donor's. That is the convention 4383 of the 4445 "
                    "models follow: the path below models/, forward slashes, no models/ "
                    "prefix. A copy that keeps its donor's name lies in the one message "
                    "that matters when a .mdl and its .vtx stop pairing, since that "
                    "error prints this field and not the path actually loaded")
    cdtexture: bpy.props.StringProperty(
        name="Material dirs",
        description="Where the engine looks for the .vmt files, under materials/. Each "
                    "material name is tried in each of these in turn, and nothing binds "
                    "a directory to a particular material. Several are separated by ;. "
                    "The dialog starts this at what the armature was imported with, so "
                    "editing it in the Object Data panel is what changes it; empty "
                    "keeps the list the file already carries")
    root_motion_in_keys: bpy.props.BoolProperty(
        name="Imported with root motion", default=True,
        description="This action's keys still carry the motion an import put into them, "
                    "so it has to come back out before writing. Untick only for an "
                    "action imported with Root motion off. Leaving it ticked wrongly "
                    "writes the motion a second time on top of what the file already "
                    "stores and the animation covers twice the ground. Not the same as "
                    "the mode below: this is about the keys in the scene, that is about "
                    "the movement blocks in the file")
    root_motion: bpy.props.EnumProperty(
        name="Root motion",
        items=[("per_action", "Each action's own",
                "Every action decides for itself, from the Root motion field in the "
                "Action editor's sidebar. An import stamps that field to match the "
                "animation it came from, so this reproduces the file; an action that "
                "was never imported and was never set keeps the file's blocks. This is "
                "what a character wants -- a walk cycle is carried by the engine while a "
                "land or a charge travels on its own"),
               ("keep", "Engine carries the character, as the file has it",
                "Reuse the movement blocks the file already has, unchanged. Right "
                "whenever you did not move the animation, only changed how it looks. "
                "This is about the file's blocks; whether the keys in the scene still "
                "carry root motion is the checkbox above, and the two are set "
                "separately"),
               ("extract", "Engine carries the character",
                "Fit new movement blocks to the root bone's path in the scene, "
                "replacing whatever the file had. Use this when you changed where the "
                "animation goes, not just how it looks"),
               ("none", "Skeleton moves, engine does not",
                "Write no movement blocks and leave the motion in the keys, so the "
                "skeleton itself walks away from the origin and snaps back when the "
                "sequence loops. This is a real way to store an animation and 1344 of "
                "the game's own use it -- lands, charges and swarms, where the travel "
                "belongs to the animation rather than to the character"),
               ("in_place", "Nothing moves",
                "Write no movement blocks and take the net ground distance back out of "
                "the keys, so neither the engine nor the skeleton advances. The bob and "
                "sway stay, so a run cycle still runs -- on the spot")],
        default="per_action")
    use_range: bpy.props.BoolProperty(
        name="Scene range", default=False,
        description="Write the scene's Start and End frames rather than the action's "
                    "own first and last keyframe. Use this to export a slice of a "
                    "longer action")
    write_positions: bpy.props.BoolProperty(
        name="Positions", default=False,
        description="Write each vertex's location. Adding and removing vertices is "
                    "allowed: a mesh whose count moved is rebuilt whole and its "
                    ".dx80.vtx rewritten beside it. None of these four decides whether a "
                    "changed set of triangles is written -- that always is, and rebuilds "
                    "the model from the scene")
    write_normals: bpy.props.BoolProperty(
        name="Normals", default=False,
        description="Write each vertex's normal, which is what the file shades with. "
                    "The format stores one per vertex and spells a hard edge by "
                    "duplicating the vertex, which the rebuild does for you")
    write_uvs: bpy.props.BoolProperty(
        name="UVs", default=False,
        description="Write the texture coordinates. The file stores one UV per vertex "
                    "and spells a seam by duplicating the vertex, so a seam cut in "
                    "Blender rebuilds the mesh rather than being refused")
    write_weights: bpy.props.BoolProperty(
        name="Weights", default=False,
        description="Write which bones move each vertex and how much, from the vertex "
                    "groups named after the bones. Four bones per vertex at most and the "
                    "largest four win when Blender has more; three weights are stored to "
                    "1/255 and the fourth is whatever they leave over")

    @classmethod
    def poll(cls, context):
        # An armature imported with Animations off has no action, and `_base_from` reads
        # its file off `vtmb_source`, so a mesh-only re-export of it opens too.
        obj = _export_armature(context)
        if obj is None or obj.type != "ARMATURE":
            cls.poll_message_set(_export_owner(context)[1])
            return False
        ad = obj.animation_data
        if (ad is not None and ad.action is not None) or obj.get("vtmb_source"):
            return True
        cls.poll_message_set("%r was not imported from a .mdl and has no action, so there is no "
                             "file to take the rest of the model from. Export it with VTMB Model, "
                             "no donor" % obj.name)
        return False

    def invoke(self, context, event):
        # A scripted run leaves `source` set, and operator properties persist, so without
        # this the next dialog silently rewrites whatever that script pinned.
        self.source = ""
        # From the armature and not from the file: the import stamps the file's own list
        # there, so they agree until the panel is used, and the panel is the edit this
        # carries through. Empty with no stamp, which keeps the donor's.
        self.cdtexture = ";".join(
            blender_scratch.scene_cdtextures(_export_armature(context)))
        for prop, key in _ASKED.items():
            if getattr(self, prop) == _asked_default(prop) and context.scene.get(key):
                try:
                    setattr(self, prop, context.scene[key])
                except TypeError:
                    pass
        self.asked_was = ";".join(getattr(self, prop) for prop in _ASKED)
        base, why = _base_from(self, context)
        rows = []
        if base:
            try:
                _cached_mdl(base)
                blender_export.find_donor_vtx(
                    base, blender_import.Content(paths.roots(base, *_prefs(context))))
                rows = blender_export.mismatched_vtx_files(base)
            except mdl.UnreadableFile as exc:
                self.report({"ERROR"}, "refused: %s" % exc)
                return {"CANCELLED"}
        dx80 = [r for r in rows if r[0] == "dx80"]
        dx7 = [] if dx80 else [r for r in rows if r[0] == "dx7_2bone"]
        if dx80 and self.mismatched_vtx == "STOP":
            m = mdl.Mdl(base)
            m.exported_armature = _export_armature(context)
            meshed = blender_export.meshed_models(m, base)
            lacking = blender_export.unmeshed_models(m, base)
            _flavour, path, got, want = dx80[0]
            lines = [blender_export.mismatched_vtx_line(path, got, want),
                     "The game draws no geometry with it."]
            if meshed and lacking:
                lines.append("A new .vtx draws nothing for %s, which the scene has no mesh "
                             "of." % blender_export.listed(lacking))
            if not meshed:
                lines.append("The scene has no mesh of this model, so no new .vtx can be "
                             "written.")
            bpy.ops.vtmb.mismatched_vtx("INVOKE_DEFAULT", case="DX80",
                                        can_rewrite=bool(meshed), lines="\n".join(lines))
            return {"CANCELLED"}
        if (base and not dx80 and self.missing_vtx == "ASK"
                and not os.path.exists(blender_export.donor_vtx(base))):
            m = mdl.Mdl(base)
            m.exported_armature = _export_armature(context)
            meshed = blender_export.meshed_models(m, base)
            lines = ["No .dx80.vtx of %s was found beside it, on a content root or in a pack."
                     % os.path.basename(base),
                     "The game draws no geometry for a model without one."]
            if not meshed:
                lines.append("The scene has no mesh of this model, so no new .vtx can be "
                             "written.")
            bpy.ops.vtmb.mismatched_vtx("INVOKE_DEFAULT", case="MISSING",
                                        can_rewrite=bool(meshed), lines="\n".join(lines))
            return {"CANCELLED"}
        if dx7 and self.mismatched_dx7 == "STOP":
            _flavour, path, got, want = dx7[0]
            bpy.ops.vtmb.mismatched_vtx(
                "INVOKE_DEFAULT", case="DX7",
                lines=blender_export.mismatched_vtx_line(path, got, want)
                + "\nThe .dx80.vtx is the model's own. Under -dxlevel 70 the game opens the "
                  ".dx7_2bone.vtx and draws no geometry with it.")
            return {"CANCELLED"}
        chained = (blender_export.include_edits(
            _export_armature(context),
            blender_export.skipped_actions(_export_armature(context), base),
            blender_import.Content(paths.roots(base, *_prefs(context))))
            if base and self.chained_actions == "ASK" else [])
        if chained:
            bpy.ops.vtmb.chained_actions("INVOKE_DEFAULT",
                                         lines=_chained_actions_text(chained, base))
            return {"CANCELLED"}
        self.reading = ("%s (the active action's)" % os.path.basename(base)
                        if why == "action" else os.path.basename(base) or "(none)")
        self.filepath = base or self.filepath
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return super().invoke(context, event)

    def draw(self, context):
        lay = self.layout
        base, why = _base_from(self, context)
        ad = _export_armature(context).animation_data
        act = ad.action if ad else None

        box = _section(lay, "vtmb_model", "Model", icon="FILE_3D")
        if box is not None:
            if not base:
                box.label(text="neither the active action nor the armature came from a .mdl",
                          icon="ERROR")
            else:
                row = box.row()
                row.enabled = False
                row.prop(self, "reading", text="")
                if not self.filepath:
                    pass
                elif blender_export.same_file(base, self.filepath):
                    box.label(text="overwritten in place", icon="INFO")
                else:
                    box.label(text="saved as %s" % os.path.basename(self.filepath),
                              icon="INFO")
                box.prop(self, "write_flexes")
                box.prop(self, "write_cloth")
                box.prop(self, "write_2bone_vtx")
                box.prop(self, "fit_hull")
                row = box.split(factor=SPLIT)
                row.label(text="name in the file")
                row.prop(self, "model_name",
                         text="", placeholder=blender_scratch.embedded_name(self.filepath)
                         if self.filepath else "")
                was = _donor_cdtextures(base)
                box.prop(self, "cdtexture", placeholder=";".join(was))
                box.prop(self, "write_vmt")
                box.prop(self, "write_tth")
                row = box.column()
                row.enabled = self.write_tth
                row.prop(self, "tth_format")
                dirs = paths.cdtexture_list(self.cdtexture) if self.cdtexture else []
                if dirs and paths.engine_paths(dirs) != paths.engine_paths(was):
                    _pair(box, "the file says",
                          ";".join(was[:2]) + (" and %d more" % (len(was) - 2)
                                               if len(was) > 2 else "")
                          if was else "nothing", icon="ERROR")
                donor = _cached_donor(base, _export_armature(context))
                chain = donor and blender_export.chain_to_write(
                    _export_armature(context), donor)
                if chain is not None and not paths.is_same_chain(chain, donor.includes):
                    _pair(box, "chained models", blender_export.listed(chain) or "none")
                    _pair(box, "the file says", blender_export.listed(donor.includes) or "none",
                          icon="ERROR")
                extra = _surplus_bones(self, context, base)
                if extra:
                    _pair(box, "bones not in the file",
                          "%d, appended on export" % len(extra), icon="BONE_DATA")
                    box.label(text="    " + blender_export.listed(extra))

        box = _section(lay, "vtmb_anims", "Animations", icon="ACTION")
        if box is not None:
            row = box.split(factor=SPLIT)
            row.label(text="Replace")
            row.prop(self, "target", text="")
            row = box.split(factor=SPLIT)
            row.label(text="Unmatched")
            row.prop(self, "add_new", text="Add the rest as new")
            row = box.split(factor=SPLIT)
            row.label(text="Delete")
            row.prop(self, "drop", text="")
            if self.drop != NONE:
                takes = _drop_takes(self, context, base)
                if takes is None:
                    box.label(text="    %s is not an animation of this file" % self.drop,
                              icon="ERROR")
                elif takes:
                    box.label(text="    and the %d sequence%s that play%s only it: %s"
                              % (len(takes), "" if len(takes) == 1 else "s",
                                 "s" if len(takes) == 1 else "", blender_export.listed(takes)),
                              icon="TRASH")
                else:
                    box.label(text="    no sequence plays it, so none goes with it",
                              icon="TRASH")
            if self.target == ALL:
                if self.use_range:
                    box.label(text="    Scene range is ignored here: it applies to one "
                                   "animation at a time", icon="INFO")
                hits, unwritten, addable = _matches(self, context)
                _pair(box, "matched", "%d of %d" % (len(hits), len(_base_anims(base))),
                      icon="NONE" if hits else "ERROR")
                for name, act_name in hits[:4]:
                    box.label(text="    " + (name if name == act_name
                                             else "%s ← %s" % (name, act_name)))
                if len(hits) > 4:
                    box.label(text="    and %d more" % (len(hits) - 4))
                adds, rest = blender_export.split_unwritten(
                    unwritten, self.add_new, addable)
                if adds:
                    _pair(box, "added", "%d animation%s" % (
                        len(adds), "" if len(adds) == 1 else "s"), icon="ADD")
                    acts = [bpy.data.actions[u[1]] for u in adds]
                    names = blender_export.appended_names([n for n, _f in _base_anims(base)], acts)
                    for a in acts[:3]:
                        box.label(text="    %s → %s%s" % (
                            a.name, _appended_text(context, a),
                            "" if names[a] == a.name else ", " + names[a]))
                    if len(adds) > 3:
                        box.label(text="    and %d more" % (len(adds) - 3))
                if rest:
                    _pair(box, "not written", "%d action%s" % (
                        len(rest), "" if len(rest) == 1 else "s"), icon="ERROR")
                    for u in rest[:3]:
                        box.label(text="    " + blender_export.unwritten_line(*u))
                    if len(rest) > 3:
                        box.label(text="    and %d more" % (len(rest) - 3))
                unclear = blender_export.actions_made_here(_export_armature(context))[1]
                if unclear:
                    _pair(box, "armature unclear", "%d action%s, not written" % (
                        len(unclear), "" if len(unclear) == 1 else "s"), icon="ERROR")
                    for a in unclear[:3]:
                        box.label(text="    " + a.name)
                    if len(unclear) > 3:
                        box.label(text="    and %d more" % (len(unclear) - 3))
            elif self.target != NONE and act is None:
                box.label(text="no action is assigned: set Replace to Nothing to write "
                               "the meshes alone", icon="ERROR")
            elif self.target != NONE:
                auto = _auto_name(self, context)
                if blender_export.is_left_out(
                        act, base, _cached_donor(base, _export_armature(context))):
                    box.label(text="%s came from %s, so it is not written"
                              % (act.name, os.path.basename(act["vtmb_source"])),
                              icon="ERROR")
                    box.label(text="    VTMB animations > Copy into this model makes one "
                                   "that is")
                elif _active_lands(self, context, act) == "append":
                    names = blender_export.appended_names(
                        [n for n, _f in _base_anims(base)], [act])
                    _pair(box, "into", "a %s, %s" % (_appended_text(context, act), names[act]),
                          icon="ADD")
                elif self.target == ACTIVE and not auto:
                    box.label(text="that action came from no animation: tick Unmatched "
                                   "to append it", icon="ERROR")
                else:
                    a, b = (context.scene.frame_start, context.scene.frame_end) \
                        if self.use_range else blender_export.action_frames(act)
                    into = auto[1] if self.target == ACTIVE else self.target
                    _pair(box, "into", into if into == act.name
                          else "%s ← %s" % (into, act.name))
                    _pair(box, "frames", "%d-%d (%d)" % (a, b, b - a + 1))
                    box.prop(self, "use_range")

        if self.target != NONE and act is not None:
            box = _section(lay, "vtmb_rootmotion", "Root motion",
                           icon="ORIENTATION_GIMBAL")
            if box is not None:
                # The mode is the action's own, edited in Object Data > VTMB animations.
                # `root_motion` survives as a property a scripted caller can still force.
                arm = _export_armature(context)
                _pair(box, "this action's keys",
                      "carry the travel" if act.get("vtmb_root_motion")
                      else "do not carry it")
                nmv = arm.get("vtmb_movement_anims")
                if nmv is not None:
                    _pair(box, "the file's animations",
                          "%d carry a movement block" % nmv)
                lands = _active_lands(self, context, act)
                # An append reads the keys whole and has no donor blocks, so the box would
                # change nothing.
                if lands == "replace":
                    box.prop(self, "root_motion_in_keys")
                try:
                    _pair(box, "this action writes", "nothing, it is not written"
                          if lands is None else ROOT_MOTION_LABELS[
                              blender_export.root_motion_mode(
                                  act, self.root_motion, donor=lands == "replace",
                                  default="keep" if lands == "replace" else "extract")])
                except (ValueError, KeyError) as exc:
                    box.label(text=str(exc), icon="ERROR")
                if self.root_motion != blender_export.PER_ACTION:
                    box.label(text="forced by the caller, not by the action",
                              icon="INFO")
                else:
                    box.label(text="set it in Object Data > VTMB animations",
                              icon="ACTION")

        nverts = _mesh_verts(base)
        fields = _mesh_fields(self)
        box = _section(lay, "vtmb_mesh", "Mesh", icon="MESH_DATA")
        if box is not None:
            col = box.column(align=True)
            col.enabled = bool(nverts)
            for p in ("write_positions", "write_normals", "write_uvs", "write_weights"):
                col.prop(self, p)
            if not nverts:
                _pair(box, "meshes", "none: the file declares no vertices", icon="INFO")
            elif fields:
                got, total, no, new = _mesh_status(self, context, base, fields)
                arm = _export_armature(context)
                if got < total and arm is not None and blender_export.blanks_here(
                        arm, _cached_mdl(base)):
                    _pair(box, "meshes", "%d of %d, %d written with no vertex"
                          % (got, total, total - got), icon="INFO")
                else:
                    _pair(box, "meshes", "%d of %d" % (got, total),
                          icon="NONE" if got == total else "ERROR")
                if new:
                    _pair(box, "appended", "%d new object%s, a bodypart each"
                          % (new, "" if new == 1 else "s"), icon="ADD")
                if no:
                    _pair(box, "cannot store", ", ".join(no), icon="INFO")
            else:
                _pair(box, "meshes", "per-vertex fields left alone; a changed triangle "
                      "set still rebuilds the model", icon="INFO")

        box = _section(lay, "vtmb_asked", "Questions", icon="QUESTION")
        if box is not None:
            box.label(text="An answer set here, or remembered in a question, is saved in "
                           "the .blend.")
            for prop in _ASKED:
                box.label(text=_ASKED_LABELS[prop])
                box.row().prop(self, prop, expand=True)
            kept = _remembered(context)
            if kept:
                box.label(text="Remembered: " + ", ".join(
                    "%s = %s" % kv for kv in sorted(kept.items())))
                box.prop(self, "forget_answers")

        lay.label(text="Rebuilt from scratch: every offset recomputed, unreferenced "
                       "spans dropped.", icon="FILE_REFRESH")
        lay.label(text="Skeleton, materials and sequences follow the scene where it "
                       "differs from the file.", icon="OUTLINER")
        lay.label(text="Everything else is carried across unchanged.", icon="LOCKED")

    @_reads_edits
    def execute(self, context):
        obj = _export_armature(context)
        src = _base_path(self, context)
        if not src:
            self.report({"ERROR"}, "nothing to read from: neither this action nor the "
                                   "armature was imported from a .mdl, so there is no "
                                   "model to put it into")
            return {"CANCELLED"}
        if self.options.is_invoke:
            was = self.asked_was.split(";")
            for i, prop in enumerate(_ASKED):
                if i < len(was) and getattr(self, prop) != was[i]:
                    context.scene[_ASKED[prop]] = getattr(self, prop)
        target = self.target
        _report_synced_events(self, blender_panel.sync_armature_events(
            obj, with_new=self.add_new))
        stamps = contextlib.ExitStack()
        try:
            _set_answers(self, context)
            m = blender_export.read_donor(src, obj)
            stamps.enter_context(blender_export.scene_stamps(src, obj, self.filepath))
            matched, unwritten, addable = blender_export.match_actions(m, src, obj)
            adds = _new_animations(self, obj, addable) if self.add_new else []
            of_others = []
            content = blender_import.Content(paths.roots(src, *_prefs(context)))
            skipped = blender_export.skipped_actions(obj, src, m) if target != NONE else []
            out_of_chain = []
            edits = blender_export.include_edits(obj, skipped, content, out_of_chain)
            ad = obj.animation_data
            act = ad.action if ad else None
            if target not in (ALL, NONE) and act is None:
                got = blender_export.ask(
                    "no_action_assigned", None,
                    "no action is assigned to %s, so Replace has nothing to write: "
                    "set Replace to Nothing to write the meshes alone, or to Every "
                    "matching action" % obj.name,
                    [_REPLACE_NOTHING_CHOICE]
                    + ([("every", "Write every matching action",
                         "Each action matching an animation of %s replaces it, as "
                         "Replace set to Every matching action does, and the rest is "
                         "written as the scene has it" % os.path.basename(src))]
                       if matched or addable else []))
                target = NONE if got == "nothing" else ALL
            if target == NONE:
                actions = {}
            elif target == ALL:
                actions = matched
                appending = self.add_new
                if not actions and not adds and not (edits and self.chained_actions == "WRITE"):
                    got = blender_export.ask(
                        "no_action_matches_animation", None,
                        "no action shares a name with an animation of %s%s"
                        % (os.path.basename(src),
                           "; tick \"Add the rest as new\" to append %d of them"
                           % len(addable) if addable else ""),
                        [_REPLACE_NOTHING_CHOICE]
                        + ([("append", "Append every action as new",
                             "The %d action%s matching no animation of %s %s written as "
                             "new animations, as ticking Add the rest as new does, and the "
                             "rest as the scene has it"
                             % (len(addable), "" if len(addable) == 1 else "s",
                                os.path.basename(src),
                                "is" if len(addable) == 1 else "are"))]
                           if addable else []))
                    if got == "nothing":
                        target = NONE
                    else:
                        adds, appending = list(addable), True
                if target == ALL:
                    _taken, rest = blender_export.split_unwritten(
                        unwritten, appending, addable)
                    if rest:
                        self.report({"WARNING"},
                                    blender_export.describe_unwritten(rest))
                    others = blender_export.other_imports_actions(obj)
                    of_others = [
                        a for a in blender_export.named_for_another_file(
                            [x.name for x in m.anims], src, obj)
                        if a in others or not blender_export.is_imported_for(a, obj)]
            else:
                if _appends_active(self, act, adds) \
                        or blender_export.is_left_out(act, src, m):
                    actions = {}
                elif target == ACTIVE and blender_export.slot_in_donor(m, act) is None:
                    got = blender_export.ask(
                        "active_action_matches_no_animation", act.name,
                        "action %r is not named after any animation of %s, and the import did "
                        "not make it from one: tick \"Add the rest as new\" to append it, or "
                        "pick the animation it replaces under Replace"
                        % (act.name, os.path.basename(m.path)),
                        [("append", "Append it as a new animation",
                          "%s is written as a new animation with a sequence of its own, as "
                          "ticking Add the rest as new does, and the rest as the scene has it"
                          % act.name),
                         ("leave", "Leave it out",
                          "%s is not written, as Replace set to Nothing does, and the meshes "
                          "and the rest are written as the scene has it" % act.name)])
                    actions = {}
                    adds = [a for a in adds if a is not act] + ([act] if got == "append" else [])
                else:
                    actions = {blender_export.resolve_target(
                        m, act, "" if target == ACTIVE else target): act}
                    adds = [a for a in adds if a is not act]
            if target in (ALL, NONE):
                # Copy into this model is offered on an action of another file alone.
                can_copy = [a for a in of_others if blender_export.from_another_file(
                    a, obj.get("vtmb_source"))]
                _report_other_characters(
                    self, (blender_export.actions_made_here(obj)[2] if self.add_new else [])
                    + [a for a in of_others if a not in can_copy])
                _report_other_characters(self, can_copy, donor=True)
            if adds and not self.add_new:
                _report_synced_events(self, blender_panel.sync_armature_events(
                    obj, with_new=True))
            # Writing an animation and removing it in the same pass is contradictory, and
            # appending its action back is worse: the delete runs last and would leave the
            # file holding a fresh copy of what was asked to go.
            gone = "" if self.drop == NONE else self.drop
            if gone:
                names = [a.name for a in m.anims]
                if gone in names:
                    actions.pop(names.index(gone), None)
                adds = [a for a in adds if a.name != gone]
            # `vtmb_scale` is 1.0 on every imported armature -- the importer has no scale
            # option -- but the skeleton template takes one and stamps it, and that armature
            # reaches this path as soon as an action of it carries a `vtmb_source`. Without
            # this the bone positions, the poses, the accessories and the face all go in
            # unscaled while `fit_hull` alone divides.
            arm_scale = float(obj.get("vtmb_scale", 1.0) or 1.0)
            left_out = blender_export.ask_about_other_donor(
                m, obj, arm_scale, blender_import.Content(paths.roots(
                    obj.get("vtmb_source") or src, *_prefs(context))), _mesh_fields(self))
            blender_export.pick_model_claimants(m, src)
            blender_export.leave_one_number_per_cloth_vertex([
                *blender_export.mesh_objects(m, src).values(),
                *blender_export.new_model_objects(m, src, obj)])
            blender_panel.move_stamps_to_renamed_keys(self, blender_export.owned_meshes(obj))
            # Before the numbers change that tell which model a vertex was joined from.
            blender_export.attach_joined_flex_keys(obj, blender_export.owned_meshes(obj), m)
            _report_lid_targets_of_joined_head(
                self, blender_export.give_eyes_lid_targets_of_joined_head(
                    obj, blender_export.owned_meshes(obj), m))
            # Before `tick_boxes_of_joined_cloth`, which marks every vertex where the box is unset.
            with_cloth = blender_export.take_over_joined_models(m, src)
            objs = [*blender_export.mesh_objects(m, src).values(),
                    *blender_export.new_model_objects(m, src, obj)]
            _report_settings_of_joined_cloth(
                self, with_cloth + blender_export.add_settings_of_joined_cloth(objs))
            blender_export.tick_boxes_of_joined_cloth(objs)
            blender_export.number_joined_vertices(m, src)
            objs = (list(blender_export.mesh_objects(m, src).values())
                    + blender_export.new_model_objects(m, src, obj))
            _report_settings_of_joined_cloth(
                self, blender_export.give_joined_garments_own_cloths(objs, m))
            eye_vmts, eyes, drawn_materials = {}, [], set()
            # The dialog's Material dirs can make the file's list differ from the armature's.
            out_dirs = (paths.cdtexture_list(self.cdtexture) if self.cdtexture
                        else paths.engine_paths(m.material_paths))

            def vet(d, added):
                eyes.extend(blender_scratch.eye_mesh_materials(d))
                drawn_materials.update(blender_export.drawn_names(d))
                eye_vmts.update(_eye_vmts(
                    context, obj, out_dirs, self.filepath,
                    [n for n in eyes if n in added],
                    self.write_vmt, self.write_tth))

            # A script that leaves these two radios at Ask gets Keep and Skip, as their
            # descriptions say.
            missing_vtx = {"REWRITE": "rewrite", "KEEP": "keep"}.get(
                self.missing_vtx, "ask" if self.options.is_invoke
                or "missing_vtx" in blender_export.answers else "keep")
            chained_actions = self.chained_actions.lower()
            played = blender_export.armature_actions(obj)
            # Beside a Replace of one action, an edited one that nothing plays is only named.
            into_includes = [a for a in edits if target == ALL or a in played]
            if chained_actions == "ask" and target != NONE and (
                    self.options.is_invoke or "chained_actions" in blender_export.answers):
                chained_actions = (blender_export.ask(
                    "chained_actions", None, _chained_actions_text(into_includes, src),
                    CHAINED_ACTIONS_CHOICES) if into_includes else "skip")
            included = None
            if target != NONE and chained_actions == "write":
                # Before the main file is written, so the export an include's answer reruns
                # writes each file once.
                included = blender_export.emit_include_actions(
                    context, obj, src, arm_scale, content=content,
                    root_motion=self.root_motion,
                    root_motion_in_keys=self.root_motion_in_keys, actions=into_includes)
            one = target not in (ALL, NONE)
            in_file = {*blender_export.mesh_objects(m, src).values()}
            with blender_export.placed(objs, obj, _mesh_fields(self), m, arm_scale) as moved:
                r = blender_export.export_actions(
                    context, obj, src, self.filepath, actions, scale=arm_scale,
                    before_write=vet,
                    placed={row["object"]: row["matrix"] for row in moved},
                    root_motion_in_keys=self.root_motion_in_keys,
                    root_motion=self.root_motion,
                    mesh_fields=_mesh_fields(self), add=adds, drop=gone,
                    write_flexes=self.write_flexes,
                    write_cloth=self.write_cloth,
                    vtx_flavours=(("dx80", "dx7_2bone") if self.write_2bone_vtx
                                  else ("dx80",)),
                    # Derived only for a dialog, where the field is on screen with the
                    # derived value in it and the user can see and change it. A scripted call
                    # runs `execute` straight and gets `""`, which keeps the donor's name --
                    # otherwise every export to a new path would silently rewrite @12.
                    model_name=(self.model_name or
                                (blender_scratch.embedded_name(self.filepath)
                                 if self.options.is_invoke else "")),
                    cdtexture=self.cdtexture or None,
                    includes=(blender_export.chain_to_write(obj, m) if self.options.is_invoke
                              else None),
                    hull=(blender_scratch.fit_hull(objs, arm_scale, in_file=in_file)
                          if self.fit_hull else None),
                    frame_start=context.scene.frame_start if self.use_range and one else None,
                    frame_end=context.scene.frame_end if self.use_range and one else None,
                    content=content, mismatched_vtx=self.mismatched_vtx.lower(),
                    mismatched_dx7=self.mismatched_dx7.lower(),
                    missing_vtx=missing_vtx)
        except blender_export.Question as exc:
            return _question(self, context, exc)
        except blender_export.ExportWithoutDonor:
            return functools.partial(_export_without_donor, self, obj)
        except _refused() as exc:
            self.report({"ERROR"}, "refused: %s" % exc)
            return {"CANCELLED"}
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, "%s: %s -- traceback on the console"
                        % (type(exc).__name__, exc))
            return {"CANCELLED"}
        finally:
            stamps.close()
            blender_export.answers = {}
            blender_export.remembered_answers = {}
            blender_export.picked_model_objects.clear()
            blender_export.armatures_added_to_donor.clear()
        if left_out:
            self.report({"WARNING"}, "%s: added or edited since the import and left out, since %s "
                                     "is neither the file the armature was imported from nor a "
                                     "copy exported from it since that file was last written"
                        % (blender_export.listed(left_out), os.path.basename(src)))
        _report_unfitted(self, r.get("unfitted"))
        _report_unkeepable(self, r.get("unkeepable"))
        _report_file_travel(self, r.get("file_travel"))
        _report_unkeyed_pose(self, r.get("unkeyed_pose"))
        _report_moving_object(self, r.get("moving_object"))
        _report_scaling_object(self, r.get("scaling_object"), r.get("scaled_motion"))
        _report_scaled_armature(self, obj, r.get("scaling_object"))
        _report_unwritable(self, r.get("unwritable"))
        lost = list(r.get("lost_curves") or ())
        if target == ALL or self.add_new and target == NONE:
            _report_unclear_owner(self, obj)
            lost += _lost_curves_of_actions_left_out(obj)
        _report_curves_of_renamed_bones(self, lost, r.get("unsure_curves"))
        if target == ACTIVE:
            _report_copy_over_original(self, m, actions, matched)
        written = set(actions.values()) | set(adds)
        if target != NONE:
            _report_ignored_strips(
                self, obj, written.union(into_includes if chained_actions == "write" else ()))
            if target != ALL:
                _report_one_action_only(
                    self, [a for i, a in sorted(matched.items()) if a not in written
                           and m.anims[i].name != gone and blender_export.is_edited(a)],
                    [a for a in addable if a not in written and a != act])
            if chained_actions == "write":
                _report_includes(self, blender_export.write_include_actions(
                    context, obj, src, arm_scale, content=content, emitted=included))
                written |= set(into_includes)
        _report_out_of_chain(self, out_of_chain)
        left = [a for a in skipped if a not in written and a not in out_of_chain
                and (a in played or a in edits)]
        unedited = [a for a in left if chained_actions == "write" and a not in edits
                    and blender_export.is_included(a, obj)]
        _report_unedited(self, unedited)
        _report_skipped(self, [a for a in left if a not in unedited], src)
        _report_deleted_events(self, obj)
        _report_include_markers(self, obj, donor=True)
        mesh = r["mesh"]
        _report_restored_normals(self, objs)
        _report_placed(self, moved, mesh)
        other_normals = dict(mesh["other_normals"])
        for name in mesh["turned_with_mesh"] if "normals" not in mesh["fields"] else ():
            if name not in other_normals:
                self.report({"INFO"}, "%s is turned or stretched as a whole, and Normals is not "
                                      "ticked, so the file holds its imported normals, turned "
                                      "with the mesh" % name)
        for name, num in other_normals.items():
            self.report({"WARNING"}, "%s: the file's normals at %d vert%s may not be turned as the "
                                     "mesh is, since they differ from those the scene has from "
                                     "the import. An earlier version of this addon wrote a "
                                     "turned mesh so where Normals was not ticked. Tick Normals "
                                     "to write the scene's"
                        % (name, num, "ex" if num == 1 else "ices"))
        _report_unsure_units(self, arm_scale)
        if not r.get("only_animations"):
            _report_renamed_materials(self)
            _report_object_slots(self, objs)
        _report_modifiers(self, objs)
        for name, left in mesh["edits_left_out"]:
            self.report({"WARNING"}, "%s has edits the file does not hold, since the option that "
                                     "writes each is not ticked: %s"
                        % (name, "; ".join(
                            "%s, %d vert%s%s" % (option, n, "ex" if n == 1 else "ices",
                                                 " (%s)" % blender_export.listed(keys)
                                                 if keys else "")
                            for option, n, keys in left)))
        if mesh.get("blanked"):
            self.report({"INFO"}, "%d model%s of %s written with no vertex, since no mesh object "
                                  "of the armature holds %s: %s"
                        % (len(mesh["blanked"]), "" if len(mesh["blanked"]) == 1 else "s",
                           os.path.basename(src), "it" if len(mesh["blanked"]) == 1 else "them",
                           blender_export.listed(mesh["blanked"])))
        if mesh.get("unmeshed"):
            self.report({"WARNING"}, "%d model%s of %s written with no mesh, the scene having "
                                     "none of %s, so the game draws nothing for %s: %s"
                        % (len(mesh["unmeshed"]), "" if len(mesh["unmeshed"]) == 1 else "s",
                           os.path.basename(src),
                           *(("it", "it") if len(mesh["unmeshed"]) == 1 else ("them", "them")),
                           blender_export.listed(mesh["unmeshed"])))
        foreign = r.get("vtx_foreign")
        if foreign and foreign[0] == "animations_only":
            self.report({"WARNING"}, "Only the bones and animations were exported: %s does "
                                     "not have this model's checksum and was not rewritten, "
                                     "so the game draws no geometry for this model"
                        % blender_export.listed(name for name, _got, _want in foreign[1]))
        alone = r.get("vtx_left_alone")
        if alone:
            self.report({"WARNING"}, "%s%s. %s neither rewritten nor copied. Put this model's "
                                     "own beside the exported .mdl"
                        % ("Only the bones and animations were exported: "
                           if r["only_animations"] and not foreign else "",
                           blender_export.listed_by_reason(alone),
                           "It was" if len(alone) == 1 else "They were"))
        if mesh["missing"] and mesh["fields"]:
            self.report({"WARNING"}, "%d model%s of %s had no mesh in the scene and kept "
                                     "the file's own: %s"
                        % (len(mesh["missing"]), "" if len(mesh["missing"]) == 1 else "s",
                           os.path.basename(src), blender_export.listed(mesh["missing"])))
        if mesh["normals"]:
            self.report({"WARNING"}, "%d normals came from Blender rather than the file: "
                                     "up to 0.9 degrees on a filetype-0 model, and 2.0 or "
                                     "10.5 on a quantised one, whose normal is an index "
                                     "into a table the renderer holds"
                        % mesh["normals"])
        for name, n, num_beside in mesh.get("turned_normals") or ():
            if n:
                self.report({"WARNING"}, "%s: %d %s written with one normal, more than %d degrees "
                                         "from what Blender shows on some of the faces around: "
                                         "to have it split there, mark an edge between those "
                                         "faces sharp or split them off with V in Edit Mode"
                            % (name, n, "vertex is" if n == 1 else "vertices are",
                               blender_export.TURNED_DEGREES))
            if num_beside:
                self.report({"INFO"}, "%s: %d %s written with the imported normal. Blender shows "
                                      "one more than %d degrees from it, turned by adding or "
                                      "deleting a face there"
                            % (name, num_beside, "vertex is" if num_beside == 1
                               else "vertices are", blender_export.TURNED_DEGREES))
        _report_normals_past_limit(self, mesh["normals_past_limit"])
        if mesh["unsupported"]:
            self.report({"WARNING"}, "%s cannot be stored by every model of this file and "
                                     "was skipped there" % ", ".join(mesh["unsupported"]))
        for name, was, now in mesh["rebuilt"]:
            self.report({"INFO"}, "%s was rebuilt: %d vertices -> %d, and the "
                                  ".dx80.vtx rewritten with it" % (name, was, now))
        for name, k in mesh.get("left_out_meshes") or ():
            self.report({"INFO"}, "%s: written without file mesh %d, which no face is on"
                        % (name, k))
        for name, material, n, drawn in mesh.get("new_meshes") or ():
            self.report({"INFO"}, "%s: the %d triangle%s on %r %s written as a new mesh of its "
                                  "model%s" % (name, n, "" if n == 1 else "s", material,
                                               "is" if n == 1 else "are",
                                               ", which " + drawn if drawn else ""))
        for name, why in mesh.get("unstamped") or ():
            self.report({"WARNING"}, "%s still numbers its vertices as the file did before "
                                     "this export, since %s, so the next export can't match "
                                     "it to the file: re-import it first%s" % (
                                         name, why, ". An edited mesh keeps its numbering only "
                                         "where it is made local before the export, or edited "
                                         "and exported in its library file"
                                         if bpy.data.objects[name].data.library else ""))
        for name, ft in mesh.get("rebased") or ():
            self.report({"INFO"}, "%s keeps filetype %d: it is only shifted or scaled "
                                  "evenly, so its quantisation box moves with it and no "
                                  "vertex record changes" % (name, ft))
        for name, ft, out, weighted in mesh.get("dequantised") or ():
            why = []
            if out:
                why.append("%d vertices outside the box its filetype %d positions are "
                           "quantised into" % (out, ft))
            if weighted:
                why.append("%d vertices weighted to a bone other than bone 0, which a "
                           "filetype %d record has no field for" % (weighted, ft))
            if why:
                self.report({"WARNING"}, "%s has %s, so it is written as filetype 0, 44 "
                                         "bytes of floats per vertex"
                            % (name, " and ".join(why)))
            else:
                self.report({"INFO"}, "%s was filetype %d, quantised, and is written as "
                                      "filetype 0, 44 bytes of floats per vertex" % (name, ft))
        for x in mesh.get("appended") or ():
            self.report({"INFO"}, "%s appended as bodypart %d, one model of %d vertices "
                                  "and %d triangles%s"
                        % (x["name"], x["bodypart"], x["verts"], x["tris"],
                           "" if x["stamped"] else "; not stamped, since the armature "
                           "still describes %s" % os.path.basename(
                               obj.get("vtmb_source") or src)))
            for material, drawn in x["skins"]:
                self.report({"INFO"}, "%s: its mesh of %r %s" % (x["name"], material, drawn))
        for name, n in mesh.get("appended_without_flexes") or ():
            self.report({"WARNING"}, "%s: %d shape key%s not written, since Shape keys as "
                                     "flexes is not ticked" % (name, n, "" if n == 1 else "s"))
        for name, why in mesh.get("not_appended") or ():
            self.report({"WARNING"}, "%s claims no model of %s and was not appended: %s"
                        % (name, os.path.basename(src), why))
        num_on_bone0 = mesh["unskinned"] - mesh.get("bound_to_neighbours", 0)
        if num_on_bone0:
            self.report({"WARNING"}, "%d vertices are driven by no bone -- in no vertex "
                                     "group, in none above a zero weight, or in none that "
                                     "names a bone -- and were bound to bone 0, which "
                                     "drags them wherever it goes"
                        % num_on_bone0)
        for text in mesh.get("stray_text") or ():
            self.report({"WARNING"}, text)
        if mesh.get("rebuilt_uvs"):
            self.report({"INFO"}, "%d UV%s came from Blender rather than the file, on the "
                                  "file's own vertex"
                        % (mesh["rebuilt_uvs"],
                           "" if mesh["rebuilt_uvs"] == 1 else "s"))
        if mesh.get("rebuilt_added"):
            num_split = mesh["rebuilt_added"] - mesh["added_in_scene"]
            if not mesh["added_in_scene"]:
                why = ", which is what the format costs for a seam or a hard edge"
            elif num_split:
                why = (": %d added in the scene, and %d that the format costs for a seam or a "
                       "hard edge" % (mesh["added_in_scene"], num_split))
            else:
                why = ", added in the scene"
            self.report({"INFO"}, "a rebuild added %d %s%s"
                        % (mesh["rebuilt_added"],
                           "vertex" if mesh["rebuilt_added"] == 1 else "vertices", why))
        if mesh.get("tangents"):
            self.report({"INFO"}, "%d tangent%s recomputed, on the vertices that moved "
                                  "and their triangle neighbours. Everything else keeps "
                                  "the vector the file shipped"
                        % (mesh["tangents"], "" if mesh["tangents"] == 1 else "s"))
        for name, used, spare, lost in mesh.get("uv_spare") or ():
            if spare:
                self.report({"INFO"}, "%s: the file's UVs were written from %r and %s "
                                      "ignored. The format stores one UV per vertex, so "
                                      "a second layer cannot reach the file"
                            % (name, used,
                               "%r was" % spare[0] if len(spare) == 1
                               else "%d other layers were" % len(spare)))
            if lost:
                self.report({"WARNING"},
                            "%s: the import put the file's UVs in %r, which is no longer "
                            "the mesh's first UV layer -- it was renamed or deleted. %r "
                            "was written instead" % (name, lost, used))
        if mesh["crowded"]:
            total = sum(k for _n, k in mesh["crowded"])
            self.report({"WARNING"}, "%d vertex%s carr%s a fifth vertex group, which no "
                                     "record can hold: %s. The four heaviest are written, "
                                     "scaled up to share what the rest held"
                        % (total, "" if total == 1 else "es",
                           "ies" if total == 1 else "y",
                           blender_export.listed("%s x%d" % x for x in mesh["crowded"])))
        if mesh["renumbered"]:
            self.report({"WARNING"}, "%d rebuilt mesh%s could not keep the file's "
                                     "own vertex numbering, so nothing it keyed by "
                                     "vertex survives"
                        % (mesh["renumbered"],
                           "" if mesh["renumbered"] == 1 else "es"))
        if mesh["rebuilt_deleted"]:
            self.report({"INFO"},
                        "%d of the file's vertices are claimed by no vertex of the scene "
                        "and were dropped. Every survivor keeps the file's own order and "
                        "the flex payloads follow the new numbering"
                        % mesh["rebuilt_deleted"])
        for name, other, n in mesh.get("written_twice") or ():
            self.report({"WARNING"},
                        "%s: its model was written as the file has it, with %d face%s that "
                        "%s now has, so the file holds %s twice. Join the two objects again, "
                        "or delete %s from %s"
                        % (name, n, "" if n == 1 else "s", other,
                           *(("it", "it") if n == 1 else ("them", "them")), other))
        for name, lost, why in mesh.get("left_out_on_rebuild") or ():
            self.report({"WARNING"},
                        "%s: rebuilt from the scene as answered, without %s. The file "
                        "then lacks them. The question was: %s"
                        % (name, blender_export.listed(lost), why))
        for name, c in mesh["cloth_rebuilt"]:
            self.report({"WARNING"},
                        "%s: this model's cloth was regenerated for the vertices and faces the "
                        "edit left, which dropped %s%s. Spawn it before believing it"
                        % (name, _cloth_lost(c), " and added %d springs and %d faces"
                           % (c["springs_added"], c["faces_added"]) if c.get("faces_added")
                           else ""))
        for name, c in mesh["cloth_carried"]:
            self.report({"WARNING"},
                        "%s: this model's row-0 cloth objects were kept as they stand, %d "
                        "vertindex entr%s renumbered past the deleted vertices; the delete "
                        "cut the LODs, which dropped %d further cloth row%s and %d upper "
                        "seam%s"
                        % (name, c["renumbered"], "y" if c["renumbered"] == 1 else "ies",
                           c["rows"], "" if c["rows"] == 1 else "s",
                           c["seams"], "" if c["seams"] == 1 else "s"))
        for name, n in mesh["cloth_renumbered"]:
            self.report({"INFO"},
                        "%s: %d cloth vertindex entr%s renumbered past the vertices the "
                        "edit added -- every particle kept its anchor vertex"
                        % (name, n, "y" if n == 1 else "ies"))
        for name, c in mesh["cloth_promoted"]:
            n = c["promoted"]
            self.report({"WARNING"},
                        "%s: %d added vert%s became cloth particles, in %d triangle%s of the "
                        "cloth, and the cloth was regenerated around them, which dropped %s. "
                        "Spawn it before believing it"
                        % (name, n, "ex" if n == 1 else "ices", c["promoted_faces"],
                           "" if c["promoted_faces"] == 1 else "s", _cloth_lost(c)))
        for name, n in ([(name, c.get("unpinned"))
                         for name, c in mesh["cloth_rebuilt"] + mesh["cloth_promoted"]]
                        + [(e["object"], e["unpinned"]) for e in r.get("cloth_edits") or ()]):
            if n:
                self.report({"WARNING"},
                            "%s: %d cloth vert%s no pin, so %s drawn rigidly, not simulated"
                            % (name, n, "ex hangs from" if n == 1 else "ices hang from",
                               "it is" if n == 1 else "they are"))
        for name, n, why in mesh["cloth_rigid"]:
            self.report({"WARNING"},
                        "%s: %d added vert%s touching cloth %s drawn rigidly, not simulated: "
                        "%s" % (name, n, "ex" if n == 1 else "ices",
                                "is" if n == 1 else "are",
                                "; ".join("%d %s" % (c, w) for w, c in why)))
        if mesh["flex_dropped"]:
            self.report({"WARNING"},
                        "%d morph-target delta%s named a deleted vertex and went with "
                        "it%s" % (mesh["flex_dropped"],
                                  "" if mesh["flex_dropped"] == 1 else "s",
                                  "" if not mesh["flex_emptied"] else
                                  ", leaving %d flex%s holding none"
                                  % (mesh["flex_emptied"],
                                     "" if mesh["flex_emptied"] == 1 else "es")))
        if mesh["flexes"] or mesh["flex_records"]:
            self.report({"INFO"},
                        "%d morph target%s rebuilt from shape keys, %d vertex delta%s"
                        % (mesh["flexes"], "" if mesh["flexes"] == 1 else "s",
                           mesh["flex_records"],
                           "" if mesh["flex_records"] == 1 else "s"))
        for name, n, unmatched, are_keys_unwritten in mesh.get("flex_copies") or ():
            if n:
                self.report({"INFO"},
                            "%s: %d vert%s copied for faces on another material slot, at a new "
                            "seam or from a joined object move%s with the file's morph targets "
                            "as the original%s"
                            % (name, n, "ex" if n == 1 else "ices", "s" if n == 1 else "",
                               " does" if n == 1 else "s do"))
            if unmatched:
                self.report({"WARNING"},
                            "%s: %d added vert%s no copy of a vertex of the file with a morph "
                            "target, so no morph target moves %s in the file%s"
                            % (name, unmatched, "ex is" if unmatched == 1 else "ices are",
                               "it" if unmatched == 1 else "them",
                               ". Tick Shape keys as flexes to write what the shape keys do "
                               "there" if are_keys_unwritten else ""))
        if mesh["flex_skipped"]:
            self.report({"WARNING"},
                        "%d shape-key delta%s sat on a vertex the file has not got, so "
                        "there is no mesh-local index to write %s at"
                        % (mesh["flex_skipped"],
                           "" if mesh["flex_skipped"] == 1 else "s",
                           "it" if mesh["flex_skipped"] == 1 else "them"))
        for name, why in mesh["flex_refused"]:
            self.report({"WARNING"},
                        "%s: no shape key could be written -- %s" % (name, why))
        for name, why, keys in mesh["flex_recomputed"]:
            self.report({"WARNING"},
                        "%s: the file's own vertex numbering could not be recovered -- %s -- so "
                        "the normals of these morphs were computed again: %s"
                        % (name, why, blender_export.listed(keys)))
        for text in mesh["unsure_flexes"]:
            self.report({"WARNING"}, text)
        if mesh.get("flex_carried"):
            n = len(mesh["flex_carried"])
            self.report({"INFO"},
                        "%d shape key%s unedited and written as the file had %s, normal "
                        "deltas included" % (n, "" if n == 1 else "s",
                                             "it" if n == 1 else "them"))
        _report_flex_steps_without_key(self, mesh.get("flex_gone"))
        for name, n in mesh.get("flex_unkeyed") or ():
            self.report({"INFO"},
                        "%s has no shape key, so its %d flex record%s written as the file "
                        "had them: deleting every key does not remove a flex"
                        % (name, n, " is" if n == 1 else "s are"))
        if self.write_flexes:
            _report_lost_key_windows(self, objs)
        _report_undriven_flexes(self, mesh.get("flex_undriven"))
        vtx = r.get("vtx")
        for x in ([vtx] if vtx is not None else []) + list(r.get("vtx_more") or ()):
            if x.get("replaced"):
                _name, which = x["replaced"]
                self.report({"WARNING"}, "%s written from %s in place of the one %s"
                            % (os.path.basename(x["path"]),
                               "the scene's meshes" if r.get("vtx_from_scene")
                               else "the .dx80.vtx's triangles", which))
        if vtx is not None:
            self.report({"INFO"}, "%s rewritten, %d bytes over %d strip groups"
                        % (os.path.basename(vtx["path"]), vtx["bytes"], vtx["groups"]))
        for x in r.get("vtx_more") or ():
            self.report({"INFO"}, "%s rewritten too, %d bytes over %d strip groups"
                        % (os.path.basename(x["path"]), x["bytes"], x["groups"]))
        for x in ([vtx] if vtx is not None else []) + list(r.get("vtx_more") or ()):
            if x.get("boned"):
                self.report({"INFO"}, "%s: %d strip group%s now 12 bytes a vertex, since "
                                      "a 2-byte one binds bone 0 alone and %s vertices "
                                      "bind another bone"
                            % (os.path.basename(x["path"]), x["boned"],
                               "" if x["boned"] == 1 else "s",
                               "its" if x["boned"] == 1 else "their"))
        if r.get("dx7_not_written"):
            self.report({"WARNING"},
                        "%s.dx7_2bone.vtx, which the game opens only under -dxlevel 70, could "
                        "not be written: %s"
                        % (os.path.splitext(os.path.basename(self.filepath))[0],
                           r["dx7_not_written"]))
        for name in r["stale"]:
            self.report({"WARNING"}, "%s still describes the old geometry" % name)
        for suffix, line in r["foreign_beside"]:
            self.report({"WARNING"}, "%s It was there before the export, which has none to write. "
                                     "%s" % (line, {
                ".dx80.vtx": "The game draws no geometry for this model with it",
                ".dx7_2bone.vtx": "The game opens it only under -dxlevel 70, and draws no "
                                  "geometry for this model with it",
                ".phy": "The game loads it as this model's collision and ragdoll"}[suffix]))
        _report_answered_hulls(self, r)
        phy = r.get("phy")
        if phy is not None and "left_out" in phy:
            _report_scratch_phy(self, phy)
        elif phy is not None:
            if phy["copied"]:
                self.report({"INFO"}, "%s copied beside the model from %s"
                            % (phy["file"], phy["copied"]))
            if phy["built"]:
                b = phy["built"]
                n, gone = len(b["solids"]), b["gone"]
                why = ("since the model written over has no .phy" if not gone else
                       "since the file's %d solid%s (%s) lost the hull or the bone, with "
                       "studiomdl's settings where a hull has none"
                       % (len(gone), "" if len(gone) == 1 else "s",
                          blender_export.listed(repr(g) for g in gone)))
                self.report({"INFO"},
                            "%s written from the collision hull objects, %s: %d solid%s and "
                            "%d joint%s, %d convex piece%s, total mass %g, %d break piece%s"
                            % (phy["file"], why, n, "" if n == 1 else "s", b["joints"],
                               "" if b["joints"] == 1 else "s", b["parts"],
                               "" if b["parts"] == 1 else "s", b["totalmass"], b["breaks"],
                               "" if b["breaks"] == 1 else "s"))
            if phy.get("collision"):
                was, now = phy["collision"]
                self.report({"INFO"}, "%s: %d break piece%s, the pieces the prop breaks into, "
                                      "written from the armature's collision text, where it "
                                      "had %d" % (phy["file"], now, "" if now == 1 else "s",
                                                  was))
            hull_bones = phy["hull_bones"]
            dropped = [n for n in phy["dropped"] if n not in hull_bones]
            if dropped:
                self.report({"INFO"},
                            "%s: the solid%s of %s dropped with the bone or the collision "
                            "hull deleted, so %s"
                            % (phy["file"], "" if len(dropped) == 1 else "s",
                               blender_export.listed(repr(n) for n in dropped),
                               blender_export.NO_SOLID_TEXT))
            for was, now in hull_bones.items():
                self.report({"INFO"},
                            "%s: the collision hull of %r is on %r now, and its solid with it%s"
                            % (phy["file"], was, now, "" if was in phy["added"] else
                               ", so " + blender_export.NO_SOLID_TEXT))
            names = r["hulls_dropped"]
            if names:
                self.report({"INFO"},
                            "%s lost %s with a deleted bone and %s now marked as left out of "
                            "the .phy, so the next export does not ask about %s"
                            % ((blender_export.listed(names),) + (("its solid", "is", "it")
                               if len(names) == 1 else ("their solids", "are", "them"))))
            if phy["joined"]:
                _report_joined(self, phy["file"], phy["joined"])
            for a, b in phy["moved"]:
                self.report({"INFO"},
                            "%s: the solid of %r moved to %r, which its child bones now "
                            "hang from, so the ragdoll stays in one piece"
                            % (phy["file"], a, b))
            for b in phy["added"]:
                how, names = phy["placed"].get(b, (None, None))
                self.report({"INFO"}, "%s: a solid added on %r, %s"
                            % (phy["file"], b,
                               "now the ragdoll's root, with %s jointed to it"
                               % blender_export.listed(repr(n) for n in names) if how == "root"
                               else "jointed to that of %r, the ragdoll's root" % names
                               if how == "joined"
                               else "jointed to its nearest ancestor's solid, with %s, further "
                                    "down, now jointed to it"
                               % blender_export.listed(repr(n) for n in names)
                               if how == "between"
                               else "jointed to its nearest ancestor's solid"))
            for a, was, now in phy["rebuilt"]:
                self.report({"INFO"}, "%s: the solid of %r rebuilt from its edited hull, "
                                      "volume %s -> %s cubic inches; its mass is kept"
                            % (phy["file"], a, was, now))
            for a, key, was, now in phy["edited"]:
                self.report({"INFO"}, "%s: %r %s %s -> %s" % (phy["file"], a, key, was, now))
            if phy.get("tagged"):
                n = phy["tagged"]
                self.report({"INFO"}, "%s: %d solid%s tagged IVPS, without which a saved "
                                      "game rebuilds every part of the ragdoll from the "
                                      "first solid" % (phy["file"], n, "" if n == 1 else "s"))
            if phy["rewritten"]:
                self.report({"INFO"},
                            "%s rewritten for the renamed bones: %s"
                            % (phy["file"],
                               blender_export.listed("%r -> %r" % p for p in phy["rewritten"])))
            if phy["error"]:
                self.report({"ERROR"},
                            "%s was not written beside the model: %s"
                            % (phy["file"], phy["error"]))
            # A rename or a delete is the only failure that is not merely geometric: the
            # solid is looked up by name and an unmatched one is not created at all.
            for a, b in phy["renamed"]:
                self.report({"ERROR"},
                            "%s names bone %r, which this export renames to %r, so its "
                            "solid will not be found and that part of the ragdoll will "
                            "not be created. Rename it there too" % (phy["file"], a, b))
            for a in phy["removed"]:
                self.report({"ERROR"},
                            "%s names bone %r, which this export removes, so its solid "
                            "will not be found and that part of the ragdoll will not be "
                            "created" % (phy["file"], a))
            if (phy["geometry"] and not phy["renamed"] and not phy["removed"]
                    and not (phy["rebuilt"] or phy["added"] or phy["built"])):
                self.report({"WARNING"},
                            "%s keeps the hulls the collision objects hold, and the engine "
                            "never compares them with the mesh: edit those (an import with "
                            "Collision on makes them) for collision to follow the new "
                            "geometry" % phy["file"])
        _report_deleted_names(self, r)
        num_followed = len(r["deleted_groups"])
        for gone in r.get("removed") or []:
            self.report({"WARNING"},
                        "%r is not in the armature and was removed from the file: "
                        "%d child%s reparented onto its parent%s%s"
                        % (gone["name"],
                           len(gone["children"]),
                           "" if len(gone["children"]) == 1 else "ren",
                           "" if num_followed or not (gone["num_reweighted"] or gone["num_alone"])
                           else ", its weight on %d vert%s passed to their other bones, and %d "
                                "bound to it alone now follow%s %s"
                           % (gone["num_reweighted"],
                              "ex" if gone["num_reweighted"] == 1 else "ices",
                              gone["num_alone"], "s" if gone["num_alone"] == 1 else "",
                              "the file's first bone" if gone["is_root"] else "its parent"),
                           ("" if not gone["rebound"] else
                            ", and %d record%s that named it now name%s its parent: %s"
                            % (len(gone["rebound"]),
                               "" if len(gone["rebound"]) == 1 else "s",
                               "s" if len(gone["rebound"]) == 1 else "",
                               blender_export.listed(gone["rebound"])))))
            if gone.get("grown"):
                self.report({"WARNING"},
                            "A hitbox has no rotation, so %s, on %r before, %s now the smallest "
                            "along its new bone's axes that holds the old one: %s"
                            % ("1 box" if len(gone["grown"]) == 1
                               else "%d boxes" % len(gone["grown"]), gone["name"],
                               "is" if len(gone["grown"]) == 1 else "are each",
                               blender_export.listed("%s, %.2f times the volume" % x
                                         for x in gone["grown"])))
        for got in r.get("added_bones") or []:
            self.report({"INFO"},
                        "%r is in the armature and was not in the file, and is now bone "
                        "%d%s. Every animation grew an entry for it holding the bind "
                        "pose, and the chain joins by name, so an including model that "
                        "has no bone of that name leaves it unmatched"
                        % (got["name"], got["index"],
                           "" if got["parent"] is None else
                           " under %r" % got["parent"]))
        blind = r["mesh"].get("blind_normals") or 0
        if blind:
            self.report({"WARNING"},
                        "%d vertex normal%s moved by more than the round trip's own error "
                        "and by less than the export can tell from it, and %s written "
                        "from the file. Move one further than 1.5e-2 per component for the "
                        "edit to reach the file"
                        % (blind, "" if blind == 1 else "s",
                           "was" if blind == 1 else "were"))
        gaps = r["scene"].get("blind_bones") or []
        if gaps:
            self.report({"WARNING"},
                        "%d bone%s carr%s no imported rest pose -- %s -- so the only "
                        "baseline is the file's own record and a move under 1e-3 units, or "
                        "2e-3 on a quaternion entry, is not written. Re-import the model "
                        "to get the exact comparison"
                        % (len(gaps), "" if len(gaps) == 1 else "s",
                           "ies" if len(gaps) == 1 else "y",
                           blender_export.listed(gaps)))
        for row in r.get("lods") or []:
            if row["why"] is not None:
                self.report({"WARNING"}, "%s could not be cut to one LOD: %s"
                            % (row["file"], row["why"]))
            elif row["was"] not in (None, 1):
                # One value per model per LOD, so a file of several models repeats them, and
                # a negative marks the shadow LOD, which ComputeModelLod never picks.
                swaps = list(dict.fromkeys(x for x in row["dropped"] if x >= 0))
                lost = (["the model no longer swaps at %s"
                         % ", ".join("%g" % x for x in swaps)] if swaps else [])
                if any(x < 0 for x in row["dropped"]):
                    lost.append("its shadow LOD is gone")
                self.report({"INFO"},
                            "%s cut from %d LODs to 1, %d byte%s dropped: the addon writes "
                            "LOD 0 alone, so %s"
                            % (row["file"], row["was"], row["bytes"],
                               "" if row["bytes"] == 1 else "s",
                               " and ".join(lost) or "nothing else changes"))
        for flavour, n in r.get("vtx_eye_flags") or []:
            self.report({"INFO"}, "%s: the eye flag on %d mesh header%s set to follow the "
                                  "model's eye meshes" % (os.path.basename(
                                      blender_export.vtx_path(self.filepath, flavour)), n,
                                      "" if n == 1 else "s"))
        if r.get("no_vtx"):
            self.report({"WARNING"},
                        "%s has no .dx80.vtx beside it, so none was written, and the "
                        "engine draws nothing for a .mdl without one"
                        % os.path.basename(src))
        for name, model, nobj, rows, nmesh in r.get("cloth_removed") or []:
            self.report({"WARNING"},
                        "%s: the Cloth box is off, so model %s's cloth was removed -- %d "
                        "cloth object%s over %d row%s, binding %d mesh%s. The collision "
                        "capsules and spheres stay"
                        % (name, model, nobj, "" if nobj == 1 else "s",
                           rows, "" if rows == 1 else "s", nmesh,
                           "" if nmesh == 1 else "es"))
        for name, model, npart, npin, nrigid in r.get("cloth_added") or []:
            self.report({"INFO"}, "%s: cloth over %d particles, %d of them pinned, added to "
                                  "model %s%s"
                        % (name, npart, npin, model, "" if not nrigid else
                           "; %d vertices connected to no pinned one stay rigid" % nrigid))
        for name, why in r.get("cloth_not_added") or []:
            self.report({"WARNING"}, "%s: the Cloth box is on and no cloth is written, since "
                                     "%s" % (name, why))
        _report_cloth_box_off(self, r)
        _report_joined_garments(self, r)
        _report_ignored_pins(self, r)
        _report_vertices_joined_by_face(self, r)
        _report_pins_with_vertex_taken_out(self, r)
        _report_flexed_cloth(self, r)
        cl = r.get("cloth")
        for e in r.get("cloth_edits") or []:
            name = (e["object"] or e["model"]) + (
                ", cloth %d" % (e["index"] + 1) if e["index"] else "")
            moved = [w for w in ("sigma" if e["sigma"] else None,
                                 "slack" if e["slack"] else None,
                                 "gravity" if e["scale"] else None) if w]
            if e["sigma_edges"]:
                moved.append("the sigma of %d spring%s off the mesh's own edges"
                             % (e["sigma_edges"], "" if e["sigma_edges"] == 1 else "s"))
            if e["moved"]:
                moved.append("%d of the cloth's particles moved" % e["moved"])
            if e["flips"]:
                moved.append("%d vertex normal flip(s)" % len(e["flips"]))
            if e["repin"]:
                moved.append("the pin set" if e["kept"] else
                             "the pin set, which regenerates the springs and the mass "
                             "split around it")
            if e["pins_why"] is not None:
                self.report({"WARNING"},
                            "%s: the pin group names a different set of particles than "
                            "the file pins, and %s -- the file's own pins stay"
                            % (name, e["pins_why"]))
            num_rigid = e["pins_on_rigid_faces"]
            _report_ignored_pins(self, {"ignored_pins": [(name, num_rigid)]})
            if e["pins"] is not None and len(e["pins"][1]) > num_rigid:
                self.report({"WARNING"},
                            "%s: %d vertex(es) of the pin group anchor no cloth particle "
                            "and are ignored -- %s"
                            % (name, len(e["pins"][1]),
                               blender_export.listed(str(v) for v in e["pins"][1])))
            if e["num_flips_on_others"]:
                self.report({"WARNING"},
                            "%s: its flip attribute %s is set on %d %s of another cloth of the "
                            "mesh. The file has the flips that the other cloth's own attribute "
                            "holds, so set them there"
                            % (name, blender_export.cloth_mod.nth_cloth_name(
                                "vtmb_cloth_flip", e["nth"]), e["num_flips_on_others"],
                               "vertex" if e["num_flips_on_others"] == 1 else "vertices"))
            if e["unmatched"]:
                self.report({"WARNING"},
                            "%s: the model is written as the file has it, and no scene vertex "
                            "could be matched to one of the file's, so a change to its cloth's "
                            "per-edge sigmas, normal flips or pins was not looked for and is "
                            "not written" % e["object"])
                if not moved:
                    continue
            if e["why"] is not None:
                self.report({"WARNING"},
                            "%s: %s, so %s"
                            % (name, e["why"],
                               ("%s stayed as the file had it" % " and ".join(moved))
                               if moved else
                               "the file keeps the cloth object the geometry rebuild "
                               "wrote for the new vertex numbering" if e["rebuilt"] else
                               "the file keeps the cloth object it was compiled with, "
                               "which describes the geometry as it was then"))
                continue
            if not moved:
                continue
            if cl is None:
                self.report({"WARNING"},
                            "%s: %s and Cloth from the scene is off, so the file keeps the "
                            "cloth object it shipped with"
                            % (name, " and ".join(moved)))
            else:
                self.report({"INFO"}, "%s: cloth refitted -- %s, over %d springs"
                            % (name, " and ".join(moved), e["springs"]))
        if (cl or {}).get("repinned"):
            self.report({"WARNING"},
                        "%d cloth object(s) were regenerated around the pin set the scene "
                        "names, %d particles pinned in all -- every spring, every ring "
                        "distance and the collision triangles are functions of the pins, "
                        "so none of it could be written in place. Spawn it before "
                        "believing it" % (cl["repinned"], cl["pinned"]))
        if (cl or {}).get("flips"):
            self.report({"INFO"},
                        "%d cloth vertex normal flip(s) written" % cl["flips"])
        for name in (cl or {}).get("flattened") or []:
            self.report({"WARNING"},
                        "%s: this cloth object's stiffness varied spring by spring and the "
                        "panel holds one number, so every spring now carries it" % name)
        if r.get("boxes") is not None:
            done, total = r["boxes"]
            self.report({"INFO"} if done == total else {"WARNING"},
                        "the hull was refitted to the scene and %d of %d sequence cull "
                        "boxes re-swept%s" % (done, total, "" if done == total else
                                              "; the rest keep the file's own, which "
                                              "describe the geometry before this edit"))
        if r.get("hull") is not None:
            self.report({"INFO"}, "the hull is now %.0f %.0f %.0f .. %.0f %.0f %.0f"
                        % (r["hull"][0] + r["hull"][1]))
        if r.get("eyeposition") is not None:
            self.report({"INFO"}, "the eye position is now %.2f %.2f %.2f"
                        % tuple(r["eyeposition"]))
        _report_inverted(self, r.get("hull_inverted"))
        for name, (bi, mi) in r.get("remodelled") or []:
            self.report({"INFO"}, "model %d.%d is now named %r in the file"
                        % (bi, mi, name))
        for name, bi in r.get("rebodied") or []:
            self.report({"INFO"}, "bodypart %d is now named %r in the file" % (bi, name))
        if r.get("model_name"):
            self.report({"INFO"}, "the file now calls itself %r" % r["model_name"])
        if r.get("surfaceprop"):
            self.report({"INFO"}, "surface property %r written, where the file had %r"
                        % (r["surfaceprop"][1], r["surfaceprop"][0]))
        if r.get("cdtexture"):
            old, now = r["cdtexture"]
            self.report({"INFO"}, "the material directories are now %s, where the file "
                                  "had %s" % (", ".join(now), ", ".join(old) or "none"))
        if r["scene"]["accessories"]:
            self.report({"INFO"},
                        "%d attachment or hitbox record%s written from the scene's "
                        "empties%s"
                        % (r["scene"]["accessories"],
                           "" if r["scene"]["accessories"] == 1 else "s",
                           "" if r["scene"]["hitboxsets"]
                           else "; every box empty is gone, so the file now holds "
                                "numhitboxsets 0"))
        vol = r["scene"].get("cloth_volumes")
        if vol:
            self.report({"INFO"}, "%d cloth collision capsule or sphere record%s written "
                                  "from the scene's empties" % (vol, "" if vol == 1 else "s"))
        for two in r["scene"].get("cloth_two_bone") or ():
            self.report({"WARNING"}, _two_bone_capsule(*two))
        older = r["scene"].get("cloth_volumes_of_older_version")
        if older:
            _report_older_volumes(self, older)
        vol = r["scene"].get("cloth_volumes_unread")
        if vol:
            self.report({"WARNING"},
                        "%d cloth volume empt%s not read: this armature was imported before "
                        "cloth volumes were drawn, or one names a bone it has not got, so the "
                        "file keeps its own volumes. Import the file again to edit them"
                        % (vol, "y" if vol == 1 else "ies"))
        _report_chain(self, r, src, content)
        renamed = r.get("renamed") or []
        if renamed:
            self.report({"INFO"},
                        "%d bone%s renamed: %s"
                        % (len(renamed), "" if len(renamed) == 1 else "s",
                           blender_export.listed("%r is now %r" % (a, b) for a, b in renamed)))
            # The chain join is by name and nothing else -- an included file's bone that
            # stops matching is left at its -1 sentinel and simply stops being driven.
            if r.get("includes"):
                self.report({"WARNING"},
                            "an animation chain is joined by bone name, so a bone renamed "
                            "here stops matching in %s unless the same rename is made "
                            "there" % blender_export.listed(r["includes"]))
        moved_up = r["scene"].get("reparented") or []
        if moved_up:
            self.report({"INFO"}, "%s reparented onto %s"
                        % (blender_export.listed(a for a, _b in moved_up),
                           blender_export.listed(b for _a, b in moved_up)))
        n = r["scene"].get("rebased") or 0
        if n:
            rests = r["scene"]["rests_changed"]
            self.report({"INFO"}, "The rest pose of %d bone%s changed, measured from the parent "
                                  "(%s), so %d animation%s you did not export %s re-encoded for it"
                        % (len(rests), "" if len(rests) == 1 else "s",
                           blender_export.listed(rests),
                           n, "" if n == 1 else "s", "was" if n == 1 else "were"))
        wide = r["scene"].get("requantised") or []
        if wide:
            # One scale set serves every animation in the file, and fit_scales never
            # narrows, so widening it for the new bind requantises the bone everywhere.
            self.report({"WARNING"}, "%s needed a wider rotation scale, which requantises "
                                     "%s in every animation in the file"
                        % (blender_export.listed(wide),
                           "it" if len(wide) == 1 else "them"))
        # The same consequence off a different cause: `requantised` above is the bind
        # having moved, this is a pose the export authored falling outside the scales the
        # file was encoded with. Both can fire, over different animations.
        carried = r.get("requant_carried") or 0
        if carried:
            qb = r.get("requant_bones") or []
            self.report({"WARNING"}, "a pose you exported needed a wider scale on %s, "
                                     "which re-encoded %d animation%s already in the file"
                        % (blender_export.listed(qb),
                           carried, "" if carried == 1 else "s"))
        root = r["scene"].get("root_turned") or []
        if root:
            # A movement block is an offset on the entity transform, above the skeleton, so
            # nothing here can derive a rotation for it.
            self.report({"WARNING"}, "%s has no parent and its bind turned, so the skeleton "
                                     "now faces across the travel direction the movement "
                                     "blocks still state" % blender_export.listed(root))
        gone = r["dropped"]
        sl = r["scene"].get("seqlist") or {}
        changes = ["%d %s" % (n, what) for n, what in (
            (int(sl.get("appended") or 0) + len(sl.get("added") or ()), "added"),
            (len(gone["seqs"]) + len(sl.get("removed") or ()), "removed"),
            (int(sl.get("reordered") or 0), "in another position")) if n]
        events = {str(s.get("label") or ""): ([dict(e) for e in s.get("events") or ()],
                                              list(s.get("event_range") or ()))
                  for s in obj.get("vtmb_sequences") or ()}
        # First, since a stash read off the written file has the new names already.
        own = obj.get("vtmb_source")
        _restamp_renamed_anims(
            obj, self.filepath, own if r["scene"]["is_donor_a_copy"] else src,
            r["scene"]["names_by_renamed_index"], r["scene"]["anim_names"])
        stamped = _restamp_sequences(obj, self.filepath, own, r["added"],
                                     gone, sl)
        _restamp_event_ranges(obj, self.filepath, own, sl.get("event_ranges") or {}, events)
        _report_events_outside(self, sl.get("events_outside"))
        if sl.get("removed"):
            renamed = sl.get("scene_label") or {}
            self.report({"INFO"}, "removed %d sequence%s: %s"
                        % (len(sl["removed"]), "" if len(sl["removed"]) == 1 else "s",
                           blender_export.listed(
                               n + (" (%s in the scene)" % renamed[n] if n in renamed else "")
                               for n in sl["removed"])))
        if sl.get("added"):
            self.report({"INFO"}, "appended %d sequence%s: %s"
                        % (len(sl["added"]), "" if len(sl["added"]) == 1 else "s",
                           blender_export.listed(sl["added"])))
        if sl.get("already_in_file"):
            self.report({"INFO"}, "written over the sequences of %s that an earlier export of "
                                  "this scene added: %s"
                        % (os.path.basename(src), blender_export.listed(sl["already_in_file"])))
        for label, name in (sl.get("waiting") or ())[:3]:
            self.report({"WARNING"}, "not written: sequence %s, which plays %r, an action this "
                                     "export does not write" % (label, name))
        if sl.get("reordered"):
            self.report({"INFO"}, "%d sequence%s in another position, and every auto-layer "
                                  "index with them"
                        % (sl["reordered"], "" if sl["reordered"] == 1 else "s"))
        if sl.get("missing"):
            self.report({"WARNING"}, "%s has no sequence called %s, so the removal this "
                                     "scene is holding had nothing to answer"
                        % (os.path.basename(src), blender_export.listed(sl["missing"])))
        if sl.get("orphans"):
            self.report({"WARNING"}, "%d animation%s no sequence plays now: %s. The engine "
                                     "reaches an animation only through a sequence; 19 "
                                     "of the 4445 shipped models carry one"
                        % (len(sl["orphans"]),
                           "" if len(sl["orphans"]) == 1 else "s",
                           blender_export.listed(sl["orphans"])))
        _report_markers_without_sequence(self, obj, self.add_new or bool(r["added"]))
        if sl.get("autolayers_lost"):
            self.report({"WARNING"}, "auto-layer entries dropped with it: %s"
                        % blender_export.listed("%s lost %d" % (n, c)
                                    for n, c in sl["autolayers_lost"]))
        if sl.get("dangling"):
            self.report({"WARNING"}, "%s still names the removed sequence, and the engine "
                                     "resolves that at load time to nothing"
                        % blender_export.listed("%s at %s" % (n, f) for n, f in sl["dangling"]))
        if sl.get("twice"):
            self.report({"WARNING"}, "%d animation%s now played by more than one sequence: "
                                     "%s. 39 of the 4445 shipped models carry one, and the "
                                     "panels reach the earlier sequence of each"
                        % (len(sl["twice"]), "" if len(sl["twice"]) == 1 else "s",
                           blender_export.listed(sl["twice"])))
        if changes and not stamped:
            # The stash describes the armature's own model, which this export left alone,
            # so what it changed is reachable only by importing what it wrote.
            self.report({"WARNING"},
                        "the written file's sequences: %s. This armature's sequence list "
                        "describes %s. Import the written file to edit the sequences it holds"
                        % (", ".join(changes), os.path.basename(own or src)))
        ren = r["scene"].get("renamed_anims") or []
        if ren:
            what = blender_export.listed("%s -> %s" % (a, b) for a, b in ren)
            self.report({"INFO"}, "renamed %d animation%s: %s"
                        % (len(ren), "" if len(ren) == 1 else "s", what))
        # The stamp is what makes the next export replace this animation rather than append
        # it a second time. An export to another path than the action's file makes none: that
        # file does not hold this animation, so the next export has to append it again.
        for i, name, _nf, nmv in r["added"]:
            act = bpy.data.actions.get(r["added_from"].get(name, name))
            if act is None:
                continue
            # Its blocks were fitted from its keys, and are again when it replaces them.
            if nmv and act.get(blender_export.MODE_ATTR, "keep") == "keep":
                act[blender_export.MODE_ATTR] = "extract"
            # The donor can be a backup of the armature's own file.
            files = [act["vtmb_source"]] if act.get("vtmb_source") else [own, src]
            if not any(blender_export.same_file(self.filepath, path) for path in files):
                continue
            act["vtmb_anim_index"] = i
            # Without this the action's own name is the only thing saying what the record
            # is called, and `renamed_anims` cannot tell a later rename from Blender's
            # duplicate suffix.
            act["vtmb_anim_name"] = name
            blender_export.stamp_own_uid(act)
            if not act.get("vtmb_source"):
                act["vtmb_source"] = self.filepath
                if obj.get(blender_import.IMPORT):
                    act[blender_import.IMPORT] = obj[blender_import.IMPORT]
        blender_export.stamp_file_digests(obj, [*actions.values(), *adds], self.filepath)
        if gone["anim"]:
            had = [a.name for a in m.anims] + [row[1] for row in r["added"]]
            removed = had.index(gone["anim"])
            for i, now in r["scene"]["names_by_renamed_index"].items():
                had[i] = now
            _report_removed_animation(self, obj, src, gone, _restamp_after_removal(
                self.filepath, src, had, removed))
        what = blender_export.listed("%s from %r (%d frames)" % (n, a, f)
                         for _, n, a, f, _ in r["wrote"]) or "nothing"
        if r["added"]:
            what += "; added %s" % blender_export.listed("%s (%d frames)" % (n, f)
                                             for _i, n, f, _mv in r["added"])
        extra = ("; %s of %d vertices over %d meshes"
                 % ("+".join(mesh["fields"]), mesh["verts"], mesh["models"])
                 if mesh["verts"] else "")
        scene = r["scene"]
        if any(scene[k] for k in ("bones", "materials", "sequences")):
            extra += ("; the scene moved %d bones, renamed %d materials and changed %d "
                      "sequence fields"
                      % (scene["bones"], scene["materials"], scene["sequences"]))
        if scene["springs"]:
            extra += "; retuned %d spring bone fields" % scene["springs"]
        if scene.get("spring_ends"):
            self.report({"INFO"}, "%d spring bone chain%s given a named end bone. 0 of the "
                                  "600 shipped records name one -- they all run to the "
                                  "leaf -- so this takes a path no shipped file takes"
                        % (scene["spring_ends"],
                           "" if scene["spring_ends"] == 1 else "s"))
        for k, was, now in scene.get("spring_end_renamed") or ():
            self.report({"INFO"}, "spring bone chain %d ends at %r, the bone now called %r"
                        % (k, was, now))
        if scene.get("spring_switched"):
            self.report({"WARNING"},
                        "%d spring bone chain%s switched on or off. A chain that starts "
                        "switched off carries its start bone negated, and the game looks a "
                        "chain up by the raw field, so nothing in it can switch that chain "
                        "back on. 0 of the 600 shipped records are written that way"
                        % (scene["spring_switched"],
                           "" if scene["spring_switched"] == 1 else "s"))
        un = scene.get("spring_unclaimed") or []
        if un:
            self.report({"WARNING"},
                        "Spring bone %s: carried exactly as the file has %s, since no "
                        "bone in this scene claims %s ordinal and nothing here can "
                        "retune %s. Either the bone was deleted and kept in the file, or "
                        "an earlier version of this addon, which read one chain per bone, "
                        "imported the scene: import the file again to edit it"
                        % (blender_export.listed("chain %d, which starts at %r" % (k, n)
                                     for k, n in un),
                           "them" if len(un) > 1 else "it",
                           "their" if len(un) > 1 else "its",
                           "them" if len(un) > 1 else "it"))
        spring_added = scene.get("spring_added") or []
        spring_removed = scene.get("spring_removed") or []
        if spring_added or spring_removed:
            what = blender_export.listed(
                ["appended chain %d on %r" % (k, n) for k, n in spring_added]
                + ["dropped chain %d, which started at %r" % (k, n) for k, n in spring_removed])
            self.report({"INFO"}, "spring bone chains: %s" % what)
            if not _restamp_springbones(obj, self.filepath, src, scene):
                # The stamps describe the armature's own model, which this export left
                # alone, so the ordinals here still name that file's records.
                self.report({"WARNING"},
                            "the chain ordinals on this armature describe %s, which is "
                            "what the export read, not the %s it wrote. Import the written "
                            "file to edit the chains it holds"
                            % (os.path.basename(src), os.path.basename(self.filepath)))
        if scene.get("spring_over_mask"):
            # SetModel ORs 1 << ordinal into a 32-bit mask with a shl %cl, which masks the
            # count to 5 bits, so chain 32 shares chain 0's bit.
            self.report({"WARNING"},
                        "%d spring bone chain%s sit%s at ordinal %d or past it, where the "
                        "game's 32-bit disable mask has no bit of its own -- the chain "
                        "works, and nothing can switch it off"
                        % (scene["spring_over_mask"],
                           "" if scene["spring_over_mask"] == 1 else "s",
                           "s" if scene["spring_over_mask"] == 1 else "",
                           mdl_build.SPRING_MASK_BITS))
        sb = scene.get("blends_out_of_range") or []
        if sb:
            self.report({"WARNING"},
                        "%d blend cell%s name%s an animation the file has not got -- %s -- "
                        "so each keeps the index the file already carries. The model "
                        "shipped that way and nothing in the scene can name what is not "
                        "there"
                        % (len(sb), "" if len(sb) == 1 else "s",
                           "s" if len(sb) == 1 else "",
                           blender_export.listed("%r blend %d,%d at animation %d" % tuple(x)
                                     for x in sb)))
        for name, was in scene.get("dup_bones") or ():
            self.report({"WARNING"}, "%r says it was copied from %r, which another bone "
                                     "still is, so it is appended as a new bone and %r "
                                     "keeps the record" % (name, was, was))
        copies_of_picked = scene.get("copies_of_picked") or {}
        for name, model in scene.get("dup_models") or ():
            if name in copies_of_picked:
                picked, is_linked = copies_of_picked[name]
                self.report({"WARNING"}, "%r %s %r, which was chosen to write model %r, so "
                                         "nothing of it reached the file%s"
                            % (name, "shares its mesh with" if is_linked else
                               "was copied from the same object as", picked, model,
                               ". Make the copy single-user (Object > Relations > Make Single "
                               "User > Object & Data) to have it written as a model of its own"
                               if is_linked else ""))
                continue
            self.report({"WARNING"}, "%r claims model %r, which another object owns, so "
                                     "nothing of it reached the file -- a copy is appended "
                                     "as a model of its own only as the armature's child"
                        % (name, model))
        if scene.get("face"):
            extra += ("; rewrote %d eyeball or mouth record%s"
                      % (scene["face"], "" if scene["face"] == 1 else "s"))
        for name, key, live in scene.get("eye_radius_keys") or ():
            self.report({"WARNING"}, "the radius stored on eyeball %r, %.4f, is neither the "
                                     "sphere's, %.4f, nor the file's. The sphere's was "
                                     "written and is now the one stored" % (name, key, live))
        for name, model, i in scene.get("eye_empties") or ():
            self.report({"WARNING"}, "%r claims eyeball %d of model %r, which is no model "
                                     "of the donor's, or an empty sorting first by name "
                                     "already claims that index, or the empty names no "
                                     "model and the model has no such record, so nothing "
                                     "of it was written" % (name, i, model or ""))
        for name, model, i, k, meshed in scene.get("eyes_added") or ():
            if meshed and name in (scene.get("eyes_on_file_mesh") or ()):
                self.report({"WARNING"},
                            "%r appended as eyeball %d of model %r, and the mesh its material "
                            "slot names is drawn as that eye with the vertices and faces the "
                            "file has, since the model keeps the file's mesh"
                            % (name, k, model))
                continue
            self.report({"INFO"} if meshed else {"WARNING"},
                        "%r appended as eyeball %d of model %r%s"
                        % (name, k, model, "" if meshed else
                           ", whose meshes are written as the file has them and none names "
                           "it, so the game draws no eye for it"
                           if name in (scene.get("eyes_added_to_kept") or ()) else
                           ", but %s, so the game draws no eye for it"
                           % scene["eyes_undrawn"][name]
                           if scene["eyes_undrawn"].get(name) else
                           ", and no mesh is drawn as eyeball %d, so the game draws no eye "
                           "for it. Add Eyeball sets the mesh that is" % i))
        if scene.get("mouth_added"):
            self.report({"INFO"}, "a mouth record appended, the donor having none")
        if scene.get("flexes_removed"):
            self.report({"INFO"}, "the donor's %d flex controller(s) and %d flex rule(s) removed, "
                                  "the armature carrying none" % scene["flexes_removed"])
        if scene.get("mouth_removed"):
            self.report({"INFO"}, "the donor's mouth record removed, the armature carrying "
                                  "none; Add mouth puts one back")
        for model, i in scene.get("eye_records") or ():
            self.report({"WARNING"}, "eyeball %d of model %r has no empty, so it is written "
                                     "as the donor had it: this scene was imported before an "
                                     "export could remove an eyeball. Re-import the model to "
                                     "remove one by deleting its empty and its eye's faces"
                        % (i, model))
        for model, i in scene.get("eye_records_answered") or ():
            self.report({"INFO"}, "eyeball %d of model %r is written as the file has it, as "
                                  "answered" % (i, model))
        for model, i in scene.get("eyes_removed") or ():
            self.report({"INFO"}, "eyeball %d of model %r and its eye mesh are left out of "
                                  "the file; any later eyeball of the model moves down and "
                                  "its eye mesh follows" % (i, model))
        for name in scene.get("lids_unstamped") or ():
            self.report({"INFO"}, "%r has no lid flexes and no lid targets now, as its record "
                                  "in the file" % name)
        for name in scene.get("eyes_unstamped") or ():
            self.report({"INFO"}, "%r is an ordinary empty now, since its eyeball was removed "
                                  "as answered" % name)
        for name, has_lids in scene.get("eye_lid_targets") or ():
            self.report({"WARNING"}, _lid_targets_text(name, has_lids))
        if scene.get("flex") and scene["flex"][0] + scene["flex"][1]:
            nc, nr, added = scene["flex"]
            extra += ("; wrote %d flex controller%s and %d rule%s"
                      % (nc, "" if nc == 1 else "s", nr, "" if nr == 1 else "s"))
            if added:
                extra += " (%d new flexdesc%s)" % (added, "" if added == 1 else "es")
        told = set()
        if scene["added_materials"]:
            extra += ("; added %d material%s: %s"
                      % (len(scene["added_materials"]),
                         "" if len(scene["added_materials"]) == 1 else "s",
                         blender_export.listed(scene["added_materials"])))
            dirs = out_dirs
            unread = scene.get("eye_record_materials") or []
            mats = [n for n in scene["added_materials"] if n not in unread]
            if unread:
                extra += "; " + _record_only_text(unread)
            if mats:
                extra += _write_vmts(context, dirs, self.filepath, mats, self.write_vmt,
                                     dict(_copied_vmts(self, context, obj, dirs, mats),
                                          **eye_vmts))
                extra += _write_tths(context, dirs, self.filepath, mats, self.write_tth,
                                     self.tth_format, told,
                                     blender_import.Content(_roots(context, obj, self.filepath)))
        extra += _write_missing_vmts(self, context, obj, out_dirs, scene["renamed_materials"],
                                     () if r.get("only_animations")
                                     else drawn_materials - set(scene["added_materials"]), eyes,
                                     told)
        _follow_vmts(self, context, obj, out_dirs, sorted(drawn_materials))
        extra += _write_changed_images(self, context, obj, out_dirs, sorted(drawn_materials),
                                       told)
        if scene.get("skin_families"):
            extra += "; wrote the scene's %d skin famil%s" % (
                scene["skin_families"], "y" if scene["skin_families"] == 1 else "ies")
        if scene.get("slots_moved"):
            extra += ("; followed %d material slot%s that had moved since the import"
                      % (scene["slots_moved"],
                         "" if scene["slots_moved"] == 1 else "s"))
        for name in scene.get("slots_gone") or []:
            self.report({"WARNING"},
                        "the material slot holding %r is no longer in the scene. Every "
                        "mesh names a texture record and the format cannot spell "
                        "\"no material\", so that record keeps the name the file gave it%s"
                        % (name, ". A rename made in the same edit cannot be told from the "
                                 "delete and was not taken either"
                           if name in scene["names_maybe_renamed"] else ""))
        for line in _cloth_bumps(context, obj, self.filepath):
            self.report({"WARNING"}, line)
        for line in _expression_key_warnings(context, obj, self.filepath):
            self.report({"WARNING"}, line)
        self.report({"INFO"}, "wrote %d of %d animations over %d bones and %d sequences, "
                              "%d -> %d bytes: %s%s"
                              % (len(r["wrote"]), r["anims"], r["bones"], r["sequences"],
                                 r["was"], r["bytes"], what, extra))
        return {"FINISHED"}


# `build` emits a missing section with a count of zero, which nobody reads out of a header.
# The chain is the worst on a character: its animations live in the included files.
SCRATCH_DROPS = (
    ("procedural bones, IK chains and bone controllers -- a spring bone chain "
     "authored on a bone IS written"),
    ("every LOD below 0 -- the .dx80.vtx and .dx7_2bone.vtx are written with numLODs 1 "
     "and nothing adds one"),
    ("which hitbox set the engine selects at runtime -- the boxes and the sets "
     "themselves ARE written, whatever Fit hitboxes says"),
    ("the imported file's normal deltas of a morph -- each shape key's are computed from "
     "the geometry it morphs"),
)


def _report_joined(op, name, joined):
    root, others = joined
    op.report({"INFO"}, "%s: the solid%s of %s joined to that of %r, now the ragdoll's root, "
                        "so it stays in one piece"
              % (name, "" if len(others) == 1 else "s",
                 blender_export.listed(repr(n) for n in others), root))


def _report_answered_hulls(op, r):
    for names, what in ((r["hulls_left_out"], "left out of the .phy, as answered or as an "
                                              "earlier export in place marked it"),
                        (r["hull_pieces"], "written as part of the body's solid, as answered")):
        if names:
            op.report({"INFO"}, "%s %s %s"
                      % (blender_export.listed(names), "is" if len(names) == 1 else "are", what))


def _phy_elsewhere(context, path):
    """The `.phy` of another mod directory or a pack that the game loads with the .mdl at `path`,
    which has none beside it, or None."""
    roots = paths.roots(path, *_prefs(context))
    rel = paths.relative(os.path.splitext(path)[0] + ".phy", roots)
    return blender_import.Content(roots).where(rel) if rel else None


def _report_scratch_phy(op, phy):
    """What the scratch export wrote of collision, out of `export_scene`'s "phy"."""
    if "stale" in phy:
        n = phy["left_out"]
        why = ("no collision hull objects, so no .phy was written" if not n else
               "no .phy was written, as answered, so the scene's %d collision hull%s left out"
               % (n, " is" if n == 1 else "s are"))
        if phy["stale"] is None:
            op.report({"INFO"}, why + ": the model has no collision and no ragdoll")
        else:
            op.report({"WARNING"}, "%s, and %s is left as it was: the engine loads it with "
                                   "this model"
                      % (why, phy["stale"]))
    else:
        n = len(phy["solids"])
        op.report({"INFO"}, "wrote a .phy of %d solid%s and %d joint%s, %d convex piece%s, "
                            "total mass %s, %d break piece%s"
                    % (n, "" if n == 1 else "s", phy["joints"], "" if phy["joints"] == 1 else "s",
                       phy["parts"], "" if phy["parts"] == 1 else "s", "%g" % phy["totalmass"],
                       phy["breaks"], "" if phy["breaks"] == 1 else "s"))
        if phy["joined"]:
            _report_joined(op, "the .phy", phy["joined"])
        if phy["geometry"]:
            op.report({"WARNING"},
                      "the .phy holds the hulls of the collision objects, which were not edited "
                      "with the mesh, and the engine never compares the two: edit those "
                      "objects for collision to follow the new geometry")
        _report_answered_hulls(op, phy)


def _scratch_meshes(context, arm_obj):
    """The meshes the armature owns. A mesh it does not own, such as the factory Cube, is
    never written.

    Not filtered on `vtmb_model`: that marker comes from the importer, and a hand-built
    scene -- the case this operator exists for -- is exactly the one with none.
    """
    return blender_export.armature_meshes(context.scene, arm_obj)


def _scratch_face(arm_obj, meshes):
    """(shape keys, objects imported before vtmb_flex_descs, eyeball empties, mouth) for
    the dialog, reachable without a window as `_scratch_cdtexture` is."""
    keyed = [o for o in meshes if o.data.shape_keys]
    keys = sum(len(o.data.shape_keys.key_blocks) - 1 for o in keyed)
    old = [o.name for o in keyed if blender_export.prestamp_flexes(o)]
    eyes = sum(len(v) for v in blender_export.eyeball_objects(arm_obj).values())
    return keys, old, eyes, bool(arm_obj.get("vtmb_mouth"))


def _scratch_cdtexture(arm_obj):
    """What the dialog starts the Material dirs field at.

    Reachable without a window on purpose: `invoke` cannot be driven headless, so the seed
    would otherwise be the one part of the dialog no check can see.
    """
    return ";".join(blender_scratch.scene_cdtextures(arm_obj)) or "models/"


def _scratch_fit_hull(arm_obj):
    """The dialog's Fit hull default: off where the armature carries a hull, which an import
    stamps as the file's $bbox -- the movement box, which the mesh's extent is not."""
    return blender_scratch.scene_hull(arm_obj, can_ask=False) is None


def _scratch_sequences(arm_obj, actions):
    """(imported, written of them, labels left out, why it would be refused) for the
    dialog, or None with no stash.

    Reachable without a window for the reason `_scratch_cdtexture` is. Decided by
    `plan_sequences` over the animation indices the export will hand out, which are the
    actions' positions in `_ordered`, so the dialog and the write cannot disagree.
    """
    stash = arm_obj.get("vtmb_sequences")
    if not stash:
        return None
    written = [(a, k) for k, a in enumerate(blender_scratch._ordered(actions))]
    try:
        plan, skipped = blender_scratch.plan_sequences(arm_obj, written)
    except (blender_scratch.Refused, blender_export.Question) as exc:
        return len(stash), 0, [], str(exc)
    return len(stash), len(plan), skipped, None


def _unresolved(context, arm_obj, filepath, includes, cdtextures):
    """{kind: [name, ...]} a write would point at nothing, or {} with no content root.

    Anchored on the model the armature came from rather than on where it is being saved:
    an export usually goes somewhere outside the install, and rooting on that would find
    no content and then have nothing to say. Its tree is only looked in last, for the
    `.vmt` files the export writes. Silence with no root at all would read as
    "everything resolves", so only a lookup that really ran is reported.
    """
    game_root, mods, extract = _prefs(context)
    roots = paths.roots(arm_obj.get("vtmb_source") or filepath, game_root, mods, extract)
    if not roots:
        return {}
    roots = [*roots, paths.content_root(filepath) or os.path.dirname(filepath)]
    bad = blender_import.missing_paths(
        blender_import.Content(roots), includes, cdtextures,
        blender_panel.scene_material_names(context, arm_obj))
    return {k: v for k, v in bad.items() if v}


def _cloth_bumps(context, arm_obj, filepath):
    """A WARNING per cloth-bound mesh of the written file whose material has a `$bumpmap`.

    Read off the file just written rather than off any one writer, so a donor's carried
    objects, a regeneration and the no-donor path are all covered. The roots are the
    written file's own tree and the armature's source, since the `.vmt` may sit in either.
    A material no root resolves is not named here: `_unresolved` already names it, and the
    engine draws it with the error material, which has no bump map either.
    """
    try:
        with open(filepath, "rb") as f:
            head = f.read(232)
    except OSError:
        return []
    if (len(head) < 232 or not int.from_bytes(head[228:232], "little")
            & mdl_build.STUDIOHDR_FLAGS_CLOTH):
        return []
    roots = _roots(context, arm_obj, filepath)
    if not roots:
        return []
    hits, _unread = blender_export.cloth_bumpmaps(mdl.Mdl(filepath),
                                                  blender_import.Content(roots))
    out = []
    for name, k, mats, own, rec in hits:
        said = []
        if own:
            said.append("the bump map has no visible effect on its %d cloth vert%s, whose "
                        "tangent is their own normal" % (own, "ex" if own == 1 else "ices"))
        if rec:
            said.append("%d cloth vert%s keep%s the donor's blend records, which draw it "
                        "turned 90 degrees from the rigid vertices"
                        % (rec, "ex" if rec == 1 else "ices", "s" if rec == 1 else ""))
        out.append("%s mesh %d is cloth and %s %s a $bumpmap: %s"
                   % (name, k, blender_export.listed(mats),
                      "carries" if len(mats) == 1 else "carry", "; ".join(said)))
    return out


def _expression_key_warnings(context, arm_obj, filepath):
    """A WARNING line naming each key of the expression files the written model loads that
    names none of its flex controllers, and one per file that cannot be read."""
    try:
        m = mdl.Mdl(filepath)
    except (OSError, ValueError):
        return []
    controllers = [c.name for c in m.flexcontrollers]
    roots = _roots(context, arm_obj, filepath)
    if not controllers or not roots:
        return []
    content = blender_import.Content(roots)
    base = os.path.splitext(os.path.basename(m.name.replace("\\", "/")))[0]
    out, files, read = [], [], []
    for rel in ("expressions/%s_expressions.vfe" % base, "expressions/expressions.vfe"):
        b = content.read(rel)
        if b is None:
            continue
        name = os.path.basename(content.where(rel).split("!")[-1])
        try:
            files.append(vfe.read_flex_settings(b))
            read.append(name)
        except ValueError as e:
            out.append("%s could not be read, so its keys were not checked: %s" % (name, e))
    unnamed = vfe.keys_naming_no_controller(controllers, files)
    if unnamed:
        said = ["%s (%s)" % (key, blender_export.listed(users)) for key, users in unnamed.items()]
        out.append("%d key%s of %s name%s no flex controller of %s, so the game puts %s "
                   "weight on controller 0, %s: %s"
                   % (len(said), "" if len(said) == 1 else "s", blender_export.listed(read),
                      "s" if len(said) == 1 else "", os.path.basename(filepath),
                      "its" if len(said) == 1 else "their", controllers[0],
                      blender_export.listed(said)))
    return out


def _scratch_actions(arm_obj=None):
    """Every action keying a bone this armature has, or played by it, so nothing needs
    marking up first, but for `other_characters_actions` and those made in Blender that
    `actions_made_here` does not give this armature.

    Matched on the bone names rather than on `pose.bones` alone: a second rig's actions
    live in the same `bpy.data.actions`, and `sample_action` would assign one to this
    armature and read a pose of nothing moving. `blender_scratch._ordered` then sorts by
    `vtmb_anim_index` where the importer left one and keeps collection order otherwise.
    """
    have = None if arm_obj is None else blender_export.known_bone_names(arm_obj)
    out = []
    others = [] if arm_obj is None else [
        *blender_export.other_characters_actions(arm_obj),
        *(a for acts in blender_export.actions_made_here(arm_obj)[1:] for a in acts)]
    played = blender_export.armature_actions(arm_obj)
    for a in [a for a in bpy.data.actions if a not in others]:
        if a in played or blender_export.is_keying_bones(a, have):
            out.append(a)
    return out


def _lost_curves_of_actions_left_out(arm_obj):
    """`ActionSampler.lost_curves`' rows for the actions `_scratch_actions` leaves out because
    they key no bone of the scene's armatures. A deleted bone's are none."""
    bones = blender_export.deleted_since_import(
        arm_obj, blender_export.bone_name_history(arm_obj)).union(*(
            blender_export.known_bone_names(o) for o in bpy.data.objects if o.type == "ARMATURE"))
    skip = {*_scratch_actions(arm_obj), *blender_export.other_characters_actions(arm_obj)}
    imports = None, arm_obj.get(blender_import.IMPORT)
    out = []
    for a in bpy.data.actions:
        if a in skip or a.get(blender_import.IMPORT) not in imports:
            continue
        names = {blender_export.curve_bone(fc.data_path)
                 for fc in blender_import.action_fcurves(a)} - {None}
        if bones.isdisjoint(names):
            out += [(a.name, name, blender_export.NO_BONE_OF_NAME) for name in sorted(names)]
    return out


class EXPORT_OT_vtmb_mdl_scratch(_ReportsToCaller, bpy.types.Operator, ExportHelper):
    bl_idname = "export_scene.vtmb_mdl_scratch"
    bl_label = "Export VTMB Model, no donor " + VERSION
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".mdl"
    filter_glob: bpy.props.StringProperty(default="*.mdl", options={"HIDDEN"})

    scale: bpy.props.FloatProperty(
        name="Scale", default=1.0, min=1e-4, soft_max=100.0,
        description="Blender units per file unit; every bone and vertex position is "
                    "divided by it on the way out. An import stamps what it used on the "
                    "armature and this starts from that")
    surfaceprop: bpy.props.StringProperty(
        name="Surface", default="flesh",
        description="What the model sounds like and behaves like when hit: flesh, metal, "
                    "wood, concrete. Free text -- the engine looks it up in "
                    "scripts/surfaceproperties.txt and falls back without a word when "
                    "the name is not there. An import fills this in from the file it read")
    cdtexture: bpy.props.StringProperty(
        name="Material dirs", default="models/",
        description="Where the engine looks for the .vmt files, under materials/. Each "
                    "Blender material slot becomes a name tried in each of these in turn, "
                    "so a slot named tor_femamor0head resolves as "
                    "materials/<first that has it>/tor_femamor0head.vmt. Several are "
                    "separated by ;, because nothing binds a directory to a particular "
                    "material and 615 of the 4445 shipped models need more than one. An "
                    "import fills this in from the file it read")
    write_vmt: bpy.props.BoolProperty(
        name="Write .vmt for every material", default=False,
        description="Also write a materials/<dir>/<name>.vmt beside the model for each "
                    "material this export writes. Every material here is one the export "
                    "added -- there is no donor to have carried a texture record -- so "
                    "without this the model resolves nothing and draws as the purple "
                    "checkerboard. The .mdl carries only a name and the directory list "
                    "above, so nothing else says which image a material means. An "
                    "imported material's is a copy of the .vmt it was imported with, "
                    "$basetexture pointed at its image where that is written or was "
                    "changed, and the export asks when an eye mesh has none to copy. An "
                    "existing .vmt is never overwritten")
    write_tth: bpy.props.BoolProperty(
        name="Write .tth/.ttz for every material", default=False,
        description="The image on each material's Image Texture node, written as the "
                    ".tth/.ttz pair the .vmt's $basetexture names. A full mip chain, in "
                    "whichever format the box below names. A material with no Image "
                    "Texture, or with several and none of them feeding Base Color, is "
                    "named in the report and skipped. Neither half of an existing pair "
                    "is overwritten. Nothing looks for the image at all unless a .vmt is "
                    "there too")
    tth_format: bpy.props.EnumProperty(
        name="Texture format", default="auto",
        items=[("auto", "Automatic",
                "DXT5 where the image uses alpha at all, DXT1 where it does not"),
               ("dxt1", "DXT1", "0.5 bytes a texel and no alpha"),
               ("dxt5", "DXT5", "1 byte a texel, alpha to about 1/16 of a step"),
               ("bgra", "BGRA8888 (uncompressed)",
                "4 bytes a texel and no compression loss -- 16 of the 83 shipped normal "
                "maps carry it")],
        description="What format the .tth/.ttz pair stores. The corpus is DXT5 x51, "
                    "BGRA8888 x16, DXT1 x13 and BGR888 x3 over the 83 normal maps that "
                    "decode, so compressed is the shipped norm and uncompressed is 4x to "
                    "8x the size")
    activity: bpy.props.StringProperty(
        name="Activity", default="ACT_IDLE",
        description="The activity every sequence claims. An action carrying its own "
                    "vtmb_activity overrides this one")
    answers: bpy.props.StringProperty(
        options={"HIDDEN", "SKIP_SAVE"},
        description='JSON {"site" or "site/instance": choice} for the message boxes')
    forget_answers: bpy.props.BoolProperty(
        name="Forget the remembered answers", options={"SKIP_SAVE"},
        description="Clear every message box answer saved in the .blend before exporting")
    use_range: bpy.props.BoolProperty(
        name="Scene range", default=False,
        description="Sample the scene's Start and End frames rather than each action's "
                    "own first and last keyframe")
    root_motion: bpy.props.EnumProperty(
        name="Root motion",
        items=[("per_action", "Each action's own",
                "Every action decides for itself, from the Root motion field in the "
                "Action editor's sidebar. There is no donor file here, so an action set "
                "to keep the file's blocks has them fitted from its keys instead -- the "
                "only way to say the engine carries this one when there is nothing to "
                "keep. An action that was never imported and was never set is extracted"),
               ("extract", "Engine carries the character",
                "Put the ground distance the root covers into a movement block, so the "
                "engine carries the character while the animation plays on the spot. "
                "The bob and sway stay in the keys. This is what a walk cycle wants, "
                "and what an import with Root motion on needs putting back"),
               ("none", "Skeleton moves, engine does not",
                "Write no movement blocks and leave the motion in the keys, so the "
                "skeleton itself moves and snaps back when the sequence loops. Right "
                "where the travel belongs to the animation rather than to the character"),
               ("in_place", "Nothing moves",
                "Write no movement blocks and take the net ground distance back out of "
                "the keys, so neither the engine nor the skeleton advances. The bob and "
                "sway stay, so a run cycle still runs -- on the spot")],
        default="per_action")
    chain: bpy.props.BoolProperty(
        name="Keep the animation chain", default=True,
        description="Write the included models the armature carries, so the engine reads "
                    "their animations as if they were this file's. This is where a "
                    "character's walk cycles actually live -- a bone-set template puts "
                    "the chain there, and an import stamps whatever the donor had. The "
                    "join is by bone name and is case-insensitive, so a renamed bone "
                    "silently loses every animation that moved it")
    fit_hull: bpy.props.BoolProperty(
        name="Fit hull to the mesh", default=True,
        description="Set the movement hull to the bounding box of the geometry. Off "
                    "writes the armature's Hull min and max from the VTMB panel, which an "
                    "import sets to the file's, or without them the humanoid default of "
                    "(-16,-16,0)..(16,16,72). Neither is the truth: this field is the hull "
                    "the .qc's $bbox sets, not the mesh's extent")
    fit_hitboxes: bpy.props.BoolProperty(
        name="Fit hitboxes to the skin", default=True,
        description="Give every bone that owns geometry a hitbox enclosing it, so the "
                    "model can be shot. Ignored where the scene carries box empties of "
                    "its own, which are written either way. Off writes no hitbox set "
                    "at all and the engine "
                    "falls back to the movement hull, which is one box for the whole "
                    "body. The hit group each box reports is a guess off the bone name "
                    "unless the pose bone carries a vtmb_hitgroup")
    no_mesh: bpy.props.BoolProperty(
        name="Skeleton without mesh", default=False, options={"SKIP_SAVE"},
        description="Enabled only when the armature owns no mesh. Writes the bones, "
                    "animations and sequences with one model of no mesh, as null.mdl and "
                    "9 of Troika's cinematic files are: an animation-only file, such as "
                    "the one a logic_choreographed_scene names as its Base Animation. The "
                    "engine draws nothing of it. Unticked, the export asks. If a mesh "
                    "should have been written, parent it to the armature or give it an "
                    "Armature modifier naming the armature")
    checksum: bpy.props.IntProperty(
        name="Checksum", default=0x5A534E31, subtype="UNSIGNED",
        description="Scripting only. Written into both files; any value is legal as long "
                    "as the two agree, which they do by construction. The engine draws "
                    "nothing at all when they disagree")

    @classmethod
    def poll(cls, context):
        # Not the donor operator's four conditions: those want an assigned action, and
        # allsequences.mdl ships 59 bones with no animations and no sequences.
        obj = _export_armature(context)
        if obj is None or obj.type != "ARMATURE":
            cls.poll_message_set(_export_owner(context)[1])
            return False
        if not obj.data.bones:
            cls.poll_message_set("The armature %r has no bones" % obj.name)
            return False
        return True

    def invoke(self, context, event):
        obj = _export_armature(context)
        self.scale = float(obj.get("vtmb_scale", 1.0) or 1.0)
        self.surfaceprop = str(obj.get("vtmb_surfaceprop", "flesh"))
        self.cdtexture = _scratch_cdtexture(obj)
        self.fit_hull = _scratch_fit_hull(obj)
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return super().invoke(context, event)

    def draw(self, context):
        lay = self.layout
        obj = _export_armature(context)
        meshes = _scratch_meshes(context, obj)
        actions = _scratch_actions(obj)

        box = _section(lay, "vtmb_s_model", "Model", icon="FILE_3D")
        if box is not None:
            _pair(box, "name in the file", blender_scratch.embedded_name(self.filepath))
            box.prop(self, "scale")
            box.prop(self, "surfaceprop")
            box.prop(self, "cdtexture")
            dirs = paths.cdtexture_list(self.cdtexture)
            stamped = blender_scratch.scene_cdtextures(obj)
            if len(dirs) > 1:
                for p in dirs[:4]:
                    box.label(text="    materials/" + p)
                if len(dirs) > 4:
                    box.label(text="    and %d more" % (len(dirs) - 4))
            if stamped and dirs != stamped:
                _pair(box, "the imported model said", ";".join(stamped[:2])
                      + (" and %d more" % (len(stamped) - 2) if len(stamped) > 2 else ""),
                      icon="ERROR")
            box.prop(self, "write_vmt")
            box.prop(self, "write_tth")
            row = box.row()
            row.enabled = self.write_tth
            row.prop(self, "tth_format")

        box = _section(lay, "vtmb_s_geom", "Geometry", icon="MESH_DATA")
        if box is not None:
            _pair(box, "bones", str(len(obj.data.bones)))
            _pair(box, "meshes", "%d object%s" % (len(meshes),
                                                  "" if len(meshes) == 1 else "s"),
                  icon="NONE" if meshes else "ERROR")
            row = box.row()
            row.enabled = not meshes
            row.prop(self, "no_mesh")
            if not meshes and not self.no_mesh:
                box.label(text="the armature owns no mesh: parent one to it or bind one "
                               "with an Armature modifier, or tick Skeleton without mesh",
                          icon="ERROR")
                stray = [o.name for o in context.scene.objects if o.type == "MESH"]
                if stray:
                    _pair(box, "not the armature's", blender_export.listed(stray),
                          icon="INFO")
            elif not meshes:
                box.label(text="one model of no mesh is written, and the engine draws "
                               "nothing of it", icon="INFO")
            no_uv = [o.name for o in meshes
                     if blender_export.uv_layer_of(o)[0] is None]
            if no_uv:
                _pair(box, "no UV layer", blender_export.listed(no_uv), icon="ERROR")
            spare = sorted({n for o in meshes
                            for n in blender_export.uv_layer_of(o)[1]})
            if spare:
                _pair(box, "UV layers not written", blender_export.listed(spare), icon="INFO")
            lost = sorted({blender_export.uv_layer_of(o)[2] for o in meshes} - {None})
            if lost:
                _pair(box, "UV layer gone", blender_export.listed(lost), icon="ERROR")

            keys, old, eyes, mouth = _scratch_face(obj, meshes)
            if keys:
                _pair(box, "shape keys", "%d, written as flexes" % keys)
            if old:
                _pair(box, "imported before 2026-10-15", "asked about, as a key may "
                      "sum two steps: %s" % blender_export.listed(old), icon="ERROR")
            if eyes or mouth:
                _pair(box, "face", "%d eyeball empt%s%s"
                      % (eyes, "y" if eyes == 1 else "ies", ", a mouth" if mouth else ""))

        box = _section(lay, "vtmb_s_anims", "Animations", icon="ACTION")
        if box is not None:
            _pair(box, "actions", str(len(actions)),
                  icon="NONE" if actions else "INFO")
            for a in actions[:4]:
                box.label(text="    " + a.name)
            if len(actions) > 4:
                box.label(text="    and %d more" % (len(actions) - 4))
            box.prop(self, "use_range")
            box.prop(self, "activity")
            # This operator writes every action, so one action's answer says nothing --
            # what is reported is the split across all of them.
            try:
                if self.root_motion != blender_export.PER_ACTION:
                    _pair(box, "root motion", "%s, forced by the caller"
                          % ROOT_MOTION_LABELS[self.root_motion])
                else:
                    rows = _mode_tally(actions)
                    if len(rows) < 3:
                        _pair(box, "root motion",
                              ", ".join("%d %s" % (n, lab) for lab, n in rows)
                              or "no actions")
                    else:
                        _pair(box, "root motion", "%d actions" % len(actions))
                        for lab, n in rows:
                            _pair(box, "    " + lab, str(n))
            except (ValueError, KeyError) as exc:
                box.label(text=str(exc), icon="ERROR")
            if self.root_motion == blender_export.PER_ACTION:
                box.label(text="set it in Object Data > VTMB animations", icon="ACTION")
            box.prop(self, "chain")
            chain = blender_scratch.scene_includes(obj)
            if not chain:
                _pair(box, "chained models", "none on this armature", icon="INFO")
            elif self.chain:
                for p in chain[:3]:
                    box.label(text="    " + p)
                if len(chain) > 3:
                    box.label(text="    and %d more" % (len(chain) - 3))
            else:
                _pair(box, "chained models", "%d dropped" % len(chain), icon="ERROR")

        box = _section(lay, "vtmb_s_fit", "Fit", icon="SHADING_BBOX")
        if box is not None:
            box.prop(self, "fit_hull")
            box.prop(self, "fit_hitboxes")
            hull = (blender_scratch.fit_hull(meshes, self.scale, obj) if self.fit_hull
                    else None)
            typed = blender_scratch.scene_hull(obj, self.scale, can_ask=False)
            if hull is not None:
                _pair(box, "hull", "%.0f %.0f %.0f .. %.0f %.0f %.0f"
                      % (hull[0] + hull[1]))
                if typed is not None:
                    _pair(box, "replacing", "%.0f %.0f %.0f .. %.0f %.0f %.0f, the armature's"
                          % (typed[0] + typed[1]), icon="ERROR")
            elif typed is not None:
                _pair(box, "hull", "%.0f %.0f %.0f .. %.0f %.0f %.0f, the armature's"
                      % (typed[0] + typed[1]),
                      icon="INFO" if self.fit_hull else "NONE")
            else:
                _pair(box, "hull", "%sthe default %.0f %.0f %.0f .. %.0f %.0f %.0f"
                      % (("no vertices, so " if self.fit_hull else "",)
                         + blender_scratch.HULL_DEFAULT[0] + blender_scratch.HULL_DEFAULT[1]),
                      icon="INFO")
            eye = blender_scratch.scene_eyeposition(obj, self.scale, can_ask=False)
            _pair(box, "eye position", "%.1f %.1f %.1f, the armature's" % eye if eye
                  else "0 0 0, the model's origin", icon="NONE" if eye else "INFO")

        kept = _remembered(context)
        if kept:
            box = _section(lay, "vtmb_s_asked", "Questions", icon="QUESTION")
            if box is not None:
                box.label(text="Remembered: " + ", ".join(
                    "%s = %s" % kv for kv in sorted(kept.items())))
                box.prop(self, "forget_answers")

        box = _section(lay, "vtmb_s_drops", "Not written", icon="LOCKED")
        if box is not None:
            seqs = _scratch_sequences(obj, actions)
            if seqs is not None and seqs[3]:
                _pair(box, "sequences", "refused: %s" % seqs[3], icon="ERROR")
            elif seqs is not None and seqs[2]:
                _pair(box, "sequences", "%d of %d imported, citing an animation no action "
                      "being written carries: %s" % (len(seqs[2]), seqs[0],
                                                     blender_export.listed(seqs[2])),
                      icon="ERROR")
            for line in SCRATCH_DROPS:
                box.label(text=line)

    @_reads_edits
    def execute(self, context):
        obj = _export_armature(context)
        meshes = _scratch_meshes(context, obj)
        dirs = paths.cdtexture_list(self.cdtexture)
        eye_vmts = {}

        def vet(d, added):
            eye_vmts.update(_eye_vmts(
                context, obj, dirs, self.filepath,
                [n for n in blender_scratch.eye_mesh_materials(d) if n in added],
                self.write_vmt, self.write_tth))

        _set_answers(self, context)
        _report_synced_events(self, blender_panel.sync_armature_events(obj, with_new=True))
        stamps = contextlib.ExitStack()
        try:
            stamps.enter_context(blender_export.put_stamps_back_unless_written(obj))
            blender_panel.move_stamps_to_renamed_keys(self, meshes)
            blender_export.attach_joined_flex_keys(obj, meshes)
            _report_lid_targets_of_joined_head(
                self, blender_export.give_eyes_lid_targets_of_joined_head(obj, meshes))
            blender_export.stamp_missing_model_numbers(obj, meshes)
            blender_export.leave_one_number_per_cloth_vertex(meshes)
            _report_settings_of_joined_cloth(
                self, blender_export.add_settings_of_joined_cloth(meshes))
            blender_export.tick_boxes_of_joined_cloth(meshes)
            _report_settings_of_joined_cloth(
                self, blender_export.give_joined_garments_own_cloths(meshes))
            scene_actions = _scratch_actions(obj)
            # An export over the source changes the file these are read from.
            steps_without_key = () if self.no_mesh else blender_export.flex_steps_without_key(
                obj, meshes)
            with blender_export.placed(meshes, obj) as moved:
                hull = blender_scratch.fit_hull(meshes, self.scale) if self.fit_hull else None
                typed = blender_scratch.scene_hull(obj, self.scale)
                r = blender_scratch.export_scene(
                    context, obj, meshes, scene_actions, self.filepath, self.checksum,
                    before_write=vet, scale=self.scale,
                    surfaceprop=(self.surfaceprop if self.properties.is_property_set("surfaceprop")
                                 else None),
                    cdtexture=self.cdtexture, hull=hull, use_range=self.use_range,
                    activity=self.activity, hitboxes=self.fit_hitboxes,
                    root_motion=self.root_motion, no_mesh=self.no_mesh,
                    includes=(blender_scratch.scene_includes(obj) if self.chain else ()))
        except blender_export.Question as exc:
            return _question(self, context, exc)
        except _refused() as exc:
            self.report({"ERROR"}, "refused: %s" % exc)
            return {"CANCELLED"}
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, "%s: %s -- traceback on the console"
                        % (type(exc).__name__, exc))
            return {"CANCELLED"}
        finally:
            stamps.close()
            blender_export.answers = {}
            blender_export.remembered_answers = {}
        _report_unfitted(self, r.get("unfitted"))
        _report_unkeepable(self, r.get("unkeepable"))
        _report_unkeyed_pose(self, r.get("unkeyed_pose"))
        _report_other_characters(self, blender_export.actions_made_here(obj)[2]
                                 + blender_export.other_characters_actions(obj))
        _report_unclear_owner(self, obj)
        _report_ignored_strips(self, obj, scene_actions)
        blender_export.stamp_file_digests(obj, scene_actions, self.filepath)
        _report_deleted_events(self, obj)
        _report_include_markers(self, obj)
        _report_markers_without_sequence(self, obj)
        _report_moving_object(self, r.get("moving_object"))
        _report_scaling_object(self, r.get("scaling_object"), r.get("scaled_motion"))
        _report_scaled_armature(self, obj, r.get("scaling_object"))
        _report_unwritable(self, r.get("unwritable"))
        _report_curves_of_renamed_bones(
            self, r["lost_curves"] + _lost_curves_of_actions_left_out(obj), r["unsure_curves"])
        _report_restored_normals(self, meshes)
        for mesh_obj in () if self.no_mesh else meshes:
            for text in blender_export.take_unsure_flex_texts(mesh_obj):
                self.report({"WARNING"}, text)
        _report_flex_steps_without_key(self, steps_without_key)
        _report_placed(self, moved)
        _report_renamed_materials(self)
        _report_object_slots(self, meshes)
        _report_modifiers(self, meshes)
        phy = r["phy"]
        if "stale" in phy and phy["stale"] is None:
            phy["stale"] = _phy_elsewhere(context, self.filepath)
        _report_scratch_phy(self, phy)
        if (r.get("skin_families") or 0) > 1:
            self.report({"INFO"}, "wrote %d skin families" % r["skin_families"])
        if obj.get("vtmb_surfaceprop") is None and self.surfaceprop == "flesh":
            self.report({"INFO"}, "the armature names no surface property, so the model and "
                                  "its bones are written as flesh: set Surface for another")
        if r.get("meshless"):
            self.report({"WARNING"}, "the armature owns no mesh, so one bodypart holding "
                                     "one model of no mesh was written, as null.mdl ships: "
                                     "the engine draws nothing of it")
        for bodypart, model in r["models_without_mesh"]:
            self.report({"INFO"}, "model %r of bodypart %r is written with no mesh, so the "
                                  "models after it keep their numbers" % (model, bodypart))
        num_on_bone0 = r["unskinned"] - r["bound_to_neighbours"]
        if num_on_bone0:
            self.report({"WARNING"}, "%d vertices belong to no bone and were pinned to "
                                     "bone 0, which drags them wherever it goes"
                        % num_on_bone0)
        for text in r.get("stray_text") or ():
            self.report({"WARNING"}, text)
        if r["crowded"]:
            total = sum(k for _n, k in r["crowded"])
            self.report({"WARNING"}, "%d vertex%s carr%s a fifth vertex group, which no "
                                     "record can hold: %s. The four heaviest are written, "
                                     "scaled up to share what the rest held"
                        % (total, "" if total == 1 else "es",
                           "ies" if total == 1 else "y",
                           blender_export.listed("%s x%d" % x for x in r["crowded"])))
        for name, npin, npart, nrigid in r.get("cloths") or ():
            self.report({"INFO"}, "%s: cloth over %d particles, %d of them pinned%s"
                        % (name, npart, npin, "" if not nrigid else
                           "; %d vertices connected to no pinned one stay rigid" % nrigid))
        _report_cloth_box_off(self, r)
        _report_joined_garments(self, r)
        _report_ignored_pins(self, r)
        _report_vertices_joined_by_face(self, r)
        _report_pins_with_vertex_taken_out(self, r)
        _report_flexed_cloth(self, r)
        for name, copies in r.get("seams") or ():
            self.report({"INFO"}, "%s: %d vertices on a UV mirror seam written twice, one "
                                  "per tangent handedness, so both sides light their bump "
                                  "map the right way" % (name, copies))
        _report_normals_past_limit(self, r.get("normals_past_limit") or ())
        nvol, vleft = r.get("cloth_volumes") or (0, 0)
        if nvol:
            self.report({"INFO"}, "%d cloth collision capsule or sphere record%s written from "
                                  "the scene's empties%s"
                        % (nvol, "" if nvol == 1 else "s",
                           "" if not vleft else
                           "; %d naming a model this export does not write left out" % vleft))
        _report_older_volumes(self, r["cloth_volumes_of_older_version"])
        for two in r.get("cloth_two_bone") or ():
            self.report({"WARNING"}, _two_bone_capsule(*two))
        _report_deleted_names(self, r)
        for name, bone, times in r.get("boxes_grown") or ():
            self.report({"WARNING"}, "%r was on bone %r, which was deleted. A hitbox has no "
                                     "rotation, so it is now the smallest along its new "
                                     "bone's axes that holds the old one, %.2f times the "
                                     "volume" % (name, bone, times))
        springs = r["springs_written"]
        for name in dict.fromkeys(n for _k, n in springs["bones_gone"]):
            ks = [str(k) for k, n in springs["bones_gone"] if n == name]
            self.report({"WARNING"}, "bone %r was deleted, and with it spring bone chain%s %s "
                                     "of the imported file, which started there"
                        % (name, "" if len(ks) == 1 else "s", " and ".join(ks)))
        lost = springs["not_in_scene"]
        if lost:
            self.report({"WARNING"}, "spring bone chain%s %s of the imported file %s left out: "
                                     "no bone of the scene carries %s, and the file cannot be "
                                     "read. A deleted bone takes its chain with it, and a "
                                     "scene imported by an earlier version of this addon lacks "
                                     "the second chain of a bone. Put the file back or import "
                                     "it again to keep %s"
                        % ("" if len(lost) == 1 else "s", blender_export.listed(map(str, lost)),
                           "is" if len(lost) == 1 else "are", *(
                               ("it", "it") if len(lost) == 1 else ("them", "them"))))
        for chain, end, now in springs["ends_gone"]:
            self.report({"WARNING"}, "spring bone chain %s ended at bone %r, which was "
                                     "deleted. It now %s" % (chain, end, "ends at %r" % now
                                     if now else "has no end bone and runs to the leaf"))
        _restamp_springbones(obj, self.filepath, obj.get("vtmb_source"), springs)
        nbox, nset = r.get("scene_hitboxes") or (0, 0)
        nfit = r.get("refit_hitboxes") or 0
        if nset:
            self.report({"INFO"},
                        "%d hitbox%s in %d set%s written from the scene's own box empties, "
                        "so Fit hitboxes did not run%s"
                        % (nbox, "" if nbox == 1 else "es", nset,
                           "" if nset == 1 else "s",
                           " -- untick it or delete the boxes to refit off the skin"
                           if self.fit_hitboxes else ""))
        elif nfit:
            self.report({"INFO"},
                        "%d hitbox%s refitted off the skin, the scene carrying none"
                        % (nfit, "" if nfit == 1 else "es"))
        if r["dropped"]:
            self.report({"WARNING"}, "dropped %s"
                        % blender_export.listed("%s x%d" % (k, v)
                                    for k, v in sorted(r["dropped"].items())))
        _report_events_outside(self, r.get("events_outside"))
        if r.get("seqs_skipped"):
            self.report({"WARNING"}, "%d of the %d imported sequences cite an animation no "
                                     "action being written carries and were left out: %s"
                        % (len(r["seqs_skipped"]), r["seqs_imported"],
                           blender_export.listed(r["seqs_skipped"])))
        if r.get("seqs_no_weight"):
            self.report({"WARNING"},
                        "written with activity weight 1 and a box made from the scene: %s. An "
                        "older version of the addon imported this scene and kept neither, and the "
                        "file it imported is gone, may have been changed since, or has no such "
                        "sequence. Import the model again to have both"
                        % blender_export.listed(r["seqs_no_weight"]))
        nf = r.get("flexes") or 0
        if nf or r.get("flex_controllers") or r.get("eyeballs") or r.get("mouths"):
            self.report({"INFO"}, "%d flex%s over %d vertex record%s from the shape keys, "
                                  "%d controller%s, %d rule%s, %d eyeball%s, %d mouth"
                        % (nf, "" if nf == 1 else "es", r["flex_records"],
                           "" if r["flex_records"] == 1 else "s",
                           r["flex_controllers"], "" if r["flex_controllers"] == 1 else "s",
                           r["flex_rules"], "" if r["flex_rules"] == 1 else "s",
                           r["eyeballs"], "" if r["eyeballs"] == 1 else "s", r["mouths"]))
        if not self.no_mesh:
            _report_lost_key_windows(self, meshes)
        _report_undriven_flexes(self, r["flex_undriven"])
        for name, (bi, mi) in r["remodelled"]:
            self.report({"INFO"}, "model %d.%d is now named %r in the file" % (bi, mi, name))
        for model, i in r.get("eye_unmeshed") or ():
            self.report({"WARNING"}, "eyeball %d of model %r is the eye of no mesh, so the "
                                     "engine draws no eye for it. walkie_talki1 and "
                                     "sabbat_hand ship that way" % (i, model))
        for name, model, i in r.get("eye_empties") or ():
            self.report({"WARNING"}, "%r claims eyeball %d of model %r, which no written "
                                     "model is or an empty sorting first by name already "
                                     "claims, so nothing of it was written" % (name, i, model))
        for name, key, live in r.get("eye_radius_keys") or ():
            self.report({"WARNING"}, "the radius stored on eyeball %r, %.4f, is not the "
                                     "sphere's, %.4f. The sphere's was written and is now the "
                                     "one stored" % (name, key, live))
        for name, has_lids in r.get("eye_lid_targets") or ():
            self.report({"WARNING"}, _lid_targets_text(name, has_lids))
        eye_meshes = r.get("eye_mesh_materials") or []
        unread = [n for n in r.get("eye_materials") or [] if n not in eye_meshes]
        if unread:
            self.report({"INFO"}, _record_only_text(unread))
        mats = [n for n in r.get("material_names") or [] if n not in unread]
        if mats:
            said = _write_vmts(context, dirs, self.filepath, mats, self.write_vmt,
                               dict(_copied_vmts(self, context, obj, dirs, mats), **eye_vmts))
            told = set()
            said += _write_tths(context, dirs, self.filepath, mats, self.write_tth,
                                self.tth_format, told,
                                blender_import.Content(_roots(context, obj, self.filepath)))
            _follow_vmts(self, context, obj, dirs, mats)
            said += _write_changed_images(self, context, obj, dirs, mats, told)
            if said:
                self.report({"INFO"}, "%d material%s: %s%s"
                            % (len(mats), "" if len(mats) == 1 else "s",
                               blender_export.listed(mats), said))
        # After the .vmt files of new materials are written.
        unresolved = _unresolved(
            context, obj, self.filepath,
            blender_scratch.scene_includes(obj) if self.chain else (),
            paths.cdtexture_list(self.cdtexture))
        for kind, bad in sorted(unresolved.items()):
            self.report({"WARNING"}, "%d %s resolve against nothing and will not draw: %s"
                        % (len(bad), kind, blender_export.listed(bad)))
        for line in _cloth_bumps(context, obj, self.filepath):
            self.report({"WARNING"}, line)
        for line in _expression_key_warnings(context, obj, self.filepath):
            self.report({"WARNING"}, line)
        _report_inverted(self, r.get("hull_inverted"))
        if hull is not None and typed is not None:
            self.report({"INFO"}, "the hull was fitted to the mesh, %.0f %.0f %.0f .. %.0f "
                                  "%.0f %.0f, replacing the armature's %.0f %.0f %.0f .. "
                                  "%.0f %.0f %.0f" % (hull[0] + hull[1] + typed[0] + typed[1]))
        if r["renumbered"]:
            self.report({"WARNING"}, "%s is written over the file this scene was imported "
                                     "from, and its vertices are numbered anew. "
                                     "The scene's meshes keep the old numbers, so import the "
                                     "model again before exporting it with a donor. An export "
                                     "without one can be repeated as it is"
                        % os.path.basename(self.filepath))
        self.report({"INFO"}, "wrote %s, its .dx80.vtx and .dx7_2bone.vtx: %d bones, "
                              "%d bodyparts, %d materials, %d animations (%d with root "
                              "motion), %d sequences, %d chained, %d hitboxes, %d faces, "
                              "%d verts, %d + %d + %d bytes"
                    % (os.path.basename(self.filepath), r["bones"], r["bodyparts"],
                       r["materials"], r["anims"], r["with_root_motion"], r["seqs"],
                       r["includes"], r["hitboxes"], r["faces"], r["verts"], r["bytes"],
                       r["vtx_bytes"], r["vtx2_bytes"]))
        return {"FINISHED"}


if hasattr(bpy.types, "FileHandler"):
    class IO_FH_vtmb_mdl(bpy.types.FileHandler):
        bl_idname = "IO_FH_vtmb_mdl"
        bl_label = "VTMB Model"
        bl_import_operator = "import_scene.vtmb_mdl"
        bl_file_extensions = ".mdl"

        @classmethod
        def poll_drop(cls, context):
            return context.area and context.area.type == "VIEW_3D"


def _classes_to_register():
    return ([VTMB_AddonPreferences, IMPORT_OT_vtmb_mdl, EXPORT_OT_vtmb_mdl,
             EXPORT_OT_vtmb_mdl_scratch, VTMB_OT_mismatched_vtx, VTMB_OT_chained_actions,
             VTMB_OT_export_question]
            + list(blender_templates.CLASSES) + list(blender_panel.CLASSES)
            + ([IO_FH_vtmb_mdl] if hasattr(bpy.types, "FileHandler") else []))


CLASSES = _classes_to_register()


def _menu(self, context):
    self.layout.operator(IMPORT_OT_vtmb_mdl.bl_idname, text="VTMB Model (.mdl)")


def _menu_export(self, context):
    self.layout.operator(EXPORT_OT_vtmb_mdl.bl_idname, text="VTMB Model (.mdl)")


def _menu_export_scratch(self, context):
    self.layout.operator(EXPORT_OT_vtmb_mdl_scratch.bl_idname,
                         text="VTMB Model, no donor (.mdl)")


def unregister():
    for menu, fn in ((bpy.types.TOPBAR_MT_file_import, _menu),
                     (bpy.types.TOPBAR_MT_file_export, _menu_export),
                     (bpy.types.TOPBAR_MT_file_export, _menu_export_scratch),
                     (bpy.types.VIEW3D_MT_add, blender_templates.menu)):
        try:
            menu.remove(fn)
        except Exception:
            pass
    blender_panel.unregister_props()
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


def register():
    # addon_utils compares only __init__.py's mtime, so without this an edit to any
    # other module survives a disable/enable cycle as stale code.
    # Dependency order: a module has to be reloaded before anything that imports it, or the
    # importer keeps the old object and the reload buys nothing.
    for m in (checksum, sections, relocs, normal_table, cloth, mdl, mdl_write, mdl_build,
              mdl_rebuild, mesh_write, paths, phy, tth, vfe, vmt_write, vpk, vtx, vtx_write,
              vtx_rebuild, bone_templates, blender_dialogs,
              blender_import, blender_export, blender_flex_preview, blender_scratch,
              blender_templates, blender_panel):
        importlib.reload(m)
    # Tolerate a half-registered state left by an edit-and-re-enable cycle: a stale
    # class of the same bl_idname otherwise makes register_class raise.
    unregister()
    # CLASSES still names the classes blender_panel and blender_templates had before the reload.
    global CLASSES
    CLASSES = _classes_to_register()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    blender_panel.register_props()
    bpy.types.TOPBAR_MT_file_import.append(_menu)
    bpy.types.TOPBAR_MT_file_export.append(_menu_export)
    bpy.types.TOPBAR_MT_file_export.append(_menu_export_scratch)
    bpy.types.VIEW3D_MT_add.append(blender_templates.menu)

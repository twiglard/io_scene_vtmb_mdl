#!/usr/bin/env python3
"""Blender side of the VTMB MDL exporter: a scene back into an existing .mdl.

The file is rebuilt from its own decoded records with the scene applied on top: the
animations named, the skeleton, the material names, the sequence table, and whichever of
positions, normals, UVs and weights the caller asked for. Everything else keeps the donor's
content. The first export lays the file out again, dropping what no offset reaches, so an
unedited model's bytes change once and a second export writes the first's.

A mesh whose vertex count moved, or whose UV corners disagree -- a seam, which the format
spells by duplicating the vertex -- is rebuilt whole and its `.dx80.vtx` rewritten beside
the model. A mesh that did not move takes the index-for-index patch instead.
"""

import array
import collections
import contextlib
import copy
import functools
import hashlib
import atexit
import itertools
import math
import os
import re
import shutil
import random
import statistics
import struct
import tempfile
import types
import unicodedata
import uuid
import zlib

import bmesh
import bpy
import mathutils

from . import cloth as cloth_mod
from . import mdl as mdl_mod
from . import mdl_build as build_mod
from . import mdl_rebuild as rebuild_mod
from . import mdl_write as write_mod
from . import mesh_write as mesh_mod
from . import paths as paths_mod
from . import phy as phy_mod
from . import vtx as vtx_mod
from . import vtx_rebuild as vtxr_mod
from . import vtx_write as vtxw_mod
from .mdl_build import listed, listed_by_reason


UV_TOL = 1e-6
# Custom split normals are stored as two 16-bit angles, so an untouched mesh's corners
# disagree by up to 1.25e-02; under this a normal is taken as unedited.
NORMAL_EPS = 1.5e-2
# Few untouched normals are off by more. `_one_normal` counts the edited ones between this
# and NORMAL_EPS, and the export reports them.
NORMAL_NOISE = 9.2e-3
# How far one normal per vertex may be from what Blender shows before the export says so.
TURNED_DEGREES = 5.0
NORMAL_ATTR = "vtmb_normal"
ANGLES_ATTR = "vtmb_corner_angles"
# In `ANGLES_ATTR`, a corner `_normals_not_set` leaves out. Blender stores no angle below -32767.
LEFT_OUT_ANGLE = -32768
# On a mesh whose faces the import shaded smooth. Earlier imports left them flat.
SMOOTH_KEY = "vtmb_smooth"
# 1 on a vertex an edit added before an export in place, whose normal and UV are the scene's.
ADDED_ATTR = "vtmb_added"
# Against the import stash an untouched bone compares exactly -- until an edit happens.
# Leaving Edit Mode recomposes every bone from head/tail/roll, and that reaches bones the
# edit never named: over andrei (171 bones) and toreador_male_armor_3 (73), moving a bone
# 3 units and turning one 0.35 rad, the worst deviation on an unreached bone is 1.368e-05
# and the smallest on a reached one is 3.403e-01. It does not track how far the bone sits
# from its parent -- the worst lands at |pos| 1.0 to 9.2 where bones reach 44 -- so an
# absolute bound is the right form. This is 7.3x over the noise and 3400x under the signal.
REST_EPS = 1e-4
# Without a stash the file's record is the baseline, and Blender loses 3.2e-05 of a bone's
# offset to chain composition and 1.4e-03 per quaternion entry to head/tail/roll storage.
REST_POS_EPS = 1e-3
REST_POS_REL = 1e-4
REST_QUAT_EPS = 2e-3
# On a pose bone, the file's own rest at import (`unit_rests`), which the file no longer holds
# after an edit was exported in place.
FILE_REST_KEY = "vtmb_file_rest"
# A v2531 bone is a position and a quaternion; there is no scale field anywhere in
# `mstudiobone_t`. So a scaled pose bone cannot be written, and a collapsed one is worse
# than unwritable: `local_from_world` inverts a parent's matrix to take its children back
# into its frame, and a singular matrix divides by zero in `mat_inverse` -- three frames
# below where a user could see what caused it.
#
# Two tests, because the two need different bounds. Neither can be tight: file quaternions
# are unit only to ~4.4e-5, the importer hands Blender the matrix rather than the channels,
# and Blender back-solves a scale out of it. Measured over andrei, toreador, vv and
# werewolf on an untouched import -- 48 000 samples over 40 frames each -- `pb.scale`
# reaches 1.62e-04 off unit and the object-space `pb.matrix` reaches 4.0e-04, both worst on
# `Bip01 R Thigh`. So this is set 60x above the drift and still far under any scale a user
# would type.
POSE_SCALE_EPS = 1e-2
# A rotation has determinant 1, so this only has to separate collapsed from not.
SINGULAR_DET = 1e-9
SKIN_ATTR = "vtmb_skin"
WEIGHT_ATTR = "vtmb_weight"
COUNT_ATTR = "vtmb_numbones"
# `model_number` of the model each vertex's tag numbers, and on the mesh itself that of the
# model it was imported as.
MODEL_ATTR = "vtmb_orig_model"
# The UV of each file vertex as `vtmb_uv` holds it, which an edit gives to exact copies of the
# vertex alone.
HOME_UV_KEY = "vtmb_orig_uv"
# `tag_check_stamps` of each vertex, zeros on one that no import since stamped them on.
TAG_CHECK_ATTR = "vtmb_orig_check"
# The particle stamp of each file vertex, under `cloth.nth_cloth_name`'s names.
HOME_PARTICLE_KEY = "vtmb_orig_particle"
# For each vertex in the pin group at the import or the last export in place: 64 (over 1 after a
# merge) if the file names it for the pin, else 1. -1 where that export wrote such a pin free.
CLOTH_PIN_ATTR = "vtmb_cloth_pin"
# On each edge of a mesh with a Sigma set, from the last export over its file: that Sigma, and the
# edge's own sigma then. A join drops the object's Sigma, and gives edges without these two 0, 0.
EXPORTED_SIGMA_ATTR = "vtmb_cloth_exported_sigma"
# The group they were in, where an export in place marked them.
MARKED_GROUP_KEY = "vtmb_cloth_marked_group"
# 1 on each face that is one of the file's cloth faces, -1 on every other face of the file and 0
# on a face made since. A face cut from another copies its number.
FACE_ATTR = "vtmb_cloth_face"
DIGEST_KEY = "vtmb_mdl_sha256"
# On an object whose Cloth box an export unticked, having written its model without cloth. The
# box's own toggle takes it off.
CLOTH_UNTICKED_KEY = "vtmb_cloth_unticked_by_export"
# The `model_number` of the model whose Cloth settings an object has, where that isn't its
# mesh's own: another one after a join, 0 or -1 for none. Goes once an export stamps the object.
# A later cloth has its own under `cloth.nth_cloth_name`'s name, or else goes by the first's.
SETTINGS_MODEL_KEY = "vtmb_model_of_cloth_settings"
# On an object, {str(nth): `_cloth_numbers_on`'s} for each cloth that had no vertex left at the last
# export over its file, as after a garment was separated.
SETTINGS_WITHOUT_CLOTH_KEY = "vtmb_settings_without_cloth"
# StudioRender.dll puts the cloths of a model on the stack in arrays of 8, and never compares the
# file's number of them with that.
MAX_CLOTHS_PER_MODEL = 8
# The Cloth settings of an object's first cloth. `cloth.nth_cloth_name` names those of the others.
CLOTH_NUMBER_KEYS = ("vtmb_cloth_preset", "vtmb_cloth_scale", "vtmb_cloth_slack",
                     "vtmb_cloth_sigma", "vtmb_cloth_bend_sigma")
CLOTH_SETTING_KEYS = (*CLOTH_NUMBER_KEYS, "vtmb_cloth_pin_group", MARKED_GROUP_KEY)
# True on each vertex of a cloth whose Cloth box the user had unticked when it was exported. A
# join keeps it, while the joined object's own box is lost.
BOX_OFF_ATTR = "vtmb_cloth_box_off"
# A boolean attribute with this and `_cloth_record`'s digits as its name is True on each vertex
# whose cloth has these settings. A join keeps attributes and drops the object's settings.
CLOTH_RECORD_PREFIX = "vtmb_cloth_set"
# The attribute of a mesh that several objects with different settings use.
RECORD_OF_SEVERAL_OBJECTS = CLOTH_RECORD_PREFIX + "_of_several_objects"
# On an object, the names of the records that hold its own settings.
CLOTH_RECORDS_KEY = "vtmb_cloth_records"
# On the armature, {`_copy_name`: where it was written, what differs there} for each copy an
# export wrote elsewhere since the file the armature came from was last written.
COPIES_KEY = "vtmb_copies"
# On an object or a mesh, {`_copy_name`: which of its stamps differ for that copy}. An
# attribute's are in one named "attribute@copy", so an edit of the mesh carries them along.
IN_COPIES_KEY = "vtmb_in_copies"
# On the armature, per file an export wrote other than in place, its bones whose names are not
# those the scene's stamps have: {"sha256", "size", "names": [name, stamp's name, ...]}.
COPY_BONES_KEY = "vtmb_copies_bones"
# As COPY_BONES_KEY, but "names" has the stamp's name of each animation of the file, or "".
COPY_ANIMS_KEY = "vtmb_copies_animations"
# On the armature, {"anim": the animation's name, "action": the action} for each animation that
# an export without a donor wrote into its own file from another file's action.
OTHER_FILES_ANIMS_KEY = "vtmb_anims_of_other_files"
# On the armature, {"action": the action} for each action that Remove sequence left with none.
NO_SEQUENCE_KEY = "vtmb_actions_without_sequence"
# On the armature, {"action", "key", "held", "value"} where the action's property `key` holds the
# `held` of another armature's sequence: this one's has `value`. Either is left out for none.
OWN_FIELDS_KEY = "vtmb_own_action_fields"
# As COPY_BONES_KEY, but "names" has the "src" of the `vtmb_sequences` entry that each sequence
# of the file has or will get, or "". The imported file has a row, and so has each that an
# export in place wrote, for a backup of it.
COPY_SEQS_KEY = "vtmb_copies_sequences"
# On the armature, {"action", "src"} for each action whose sequence an export made by itself, until
# the list has an entry for it, which then gets that "src".
SRCS_OF_NEW_KEY = "vtmb_srcs_of_new_sequences"
# On the armature, {an entry's "src": the label its sequence has in the armature's own file}, in
# the file's order. An older version of the addon stored the labels alone, which "src" numbered.
FILE_SEQS_KEY = "vtmb_file_sequences"
# On a pose bone, the names such copies have for it other than its own.
COPY_BONE_NAMES_KEY = "vtmb_bone_names_in_copies"
# On the armature, the bones' names at the import, in the order `build_actions` keys them in.
IMPORTED_BONES_KEY = "vtmb_imported_bones"
# The 4x4, row by row, an in-place export wrote the object's model into the file through.
PLACEMENT_KEY = "vtmb_placement"
# The armature's scale, by which an in-place export divided the mesh of a file's model.
DIVISOR_KEY = "vtmb_divisor"
# `_restore_applied_normals`' counts, on a mesh whose restore no export has reported yet. An
# export that stops at a question has already restored the normals.
RESTORED_KEY = "vtmb_restored_normals"
ROOT_MOTION_MODES = ("keep", "extract", "none", "in_place")
PER_ACTION = "per_action"
MODE_ATTR = "vtmb_root_motion_mode"


class SceneRefused(build_mod.Refused, ValueError):
    """A refusal of what the scene holds: `Refused`, so both operators report it as one
    with no traceback, and ValueError, so a caller that catches one still does."""


class Question(SceneRefused):
    """A refusal the user can answer: `choices` is [(value, label, description)], and the
    operator asks, then runs the export again with `answers[key]` set to the value."""

    def __init__(self, site, key, text, choices):
        SceneRefused.__init__(self, text)
        self.site, self.key, self.choices = site, key, list(choices)


class ExportWithoutDonor(SceneRefused):
    """The user's answer to run the export with no donor instead."""


answers = {}
# The answers the scene remembers, used only where the question offers them.
remembered_answers = {}
_ignored_stale_objects = set()
# Pointers of the mesh objects with no faces that the running export writes as if deleted.
_faceless_objects_left_out = set()

# Names of the hull objects the running export leaves out of the `.phy` by an answer, given
# now or, on an object carrying `vtmb_phy_left_out`, in an earlier export in place. A hull
# whose solid an earlier one dropped with its bone carries it too.
_hulls_left_out = set()
# The same for the hulls it writes as further pieces of a prop's one solid, which an export in
# place stamps `vtmb_phy_piece`.
_hull_pieces = set()
# Flavours of the source's `.vtx` files that `vtx_faults` names and the running export neither
# writes, copies nor changes.
_vtx_left_alone = set()
# Pointers of the objects the user picked, for the running export, to write a model that
# several objects claim. The other claimants are left out.
picked_model_objects = set()
# {normalised path: (path, bytes)} of the files the running export has made and not written yet.
_unwritten_files = {}
# {object pointer: its own mesh} while `placed` has a temporary copy of that mesh on the object.
_scene_mesh_by_object = {}
# {object pointer: `_normals_not_set` of its mesh as the scene has it} during `placed`.
_normals_by_object = {}
# {name of a file's mesh object: `_unit_of_mesh`'s answer} from the last `placed`.
_units_by_object = {}
# {object pointer: `slot_faces` of its mesh} from before `placed` moved the mesh.
_slot_faces_by_object = {}
# {mesh pointer: (the import's normals, `_live_normals`, `_vertices_off_by_rounding`)} from
# before `placed` moved the mesh.
# The move rounds custom normals a second time, on a sliver face by more than NORMAL_NOISE.
_normals_before_move = {}
# One entry while `scene_stamps` runs: None, or what the export says of the copy it wrote.
_written_copy = []
# For each object that `give_joined_garments_own_cloths` changed since the running export began:
# (object, `_settings_per_cloth`'s, `_make_own_cloth`'s, arguments of `_take_exported_sigma`).
_garments_made_cloths = []
# One entry while `put_stamps_back_unless_written` runs: whether `write_files` wrote anything.
_has_written_files = []
# Pointers of the armatures whose meshes the running export adds to another model's file.
armatures_added_to_donor = set()


def _scene_mesh(obj):
    return _scene_mesh_by_object.get(obj.as_pointer(), obj.data)


def ask(site, instance, text, choices):
    """The value `answers` holds for this instance of the site, else the site's own or the one
    remembered when it is one of `choices`, else raises `Question` with `text`. A name picked
    for one instance and remembered for the site is not among another instance's choices."""
    key = site if instance is None else "%s/%s" % (site, instance)
    got, offered = answers.get(key), [c[0] for c in choices]
    if got is None:
        got = next((x for x in (answers.get(site), remembered_answers.get(key),
                                remembered_answers.get(site)) if x in offered), None)
    if got is None:
        raise Question(site, key, text, choices)
    if got not in offered:
        raise SceneRefused("%s: the answer %r is none of %s" % (text, got, ", ".join(offered)))
    return got


# The events whose options name a file, and those whose options name a bone.
EVENTS_NAMING_A_FILE = {4100, 4102, 4150, 4151, 4154, 4155, 5005, *range(5111, 5121)}
_EVENTS_NAMING_A_BONE = {2070, 2071, 5118}
_PLAIN_LETTERS = dict(zip(
    "\u0142\u0141\u0111\u0110\u00f8\u00d8\u0131\u00f0\u00d0\u00df\u00e6\u00c6\u0153"
    "\u0152\u00fe\u00de\u0127\u0126",
    "l L d D o O i d D ss ae AE oe OE th Th h H".split()))
# {text in the scene: the plain letters the running export writes for it}.
_plain_texts = {}
# {the name a bone has during the running export: the scene's, which an unassigned action keys}.
_scene_bone_names = {}
# {"path": the file the running export edits or writes over, "names": what
# `names_in_base_file` read of it}.
_base_file = {}


def letters_outside(text, is_file_name=False):
    """The letters of `text` past Latin-1, which the file can't hold, or past ASCII in the name
    of a file."""
    return [c for c in dict.fromkeys(text) if ord(c) > (0x7f if is_file_name else 0xff)]


def letters_text(letters, is_file_name=False):
    return "%s the letter%s %s" % (
        "the game finds no file whose name has" if is_file_name else "the file can't hold",
        "" if len(letters) == 1 else "s", listed([repr(c) for c in letters]))


def plain_text(text, is_file_name=False):
    """`text` with a plain letter for each of `letters_outside`, or None where one has none."""
    out = ""
    for c in unicodedata.normalize("NFC", text):
        if letters_outside(c, is_file_name):
            c = _PLAIN_LETTERS.get(c) or "".join(
                x for x in unicodedata.normalize("NFKD", c) if not unicodedata.combining(x))
        out += c
    return out if out and not letters_outside(out, is_file_name) else None


def in_file_letters(what, text, was=None, taken=(), is_file_name=False, leave=None):
    """`text`, or, where it has `letters_outside`, what the user picks: the plain letters,
    `was`, the text in the file, or None for `leave`, a (value, label, description). Where the
    file has the plain letters already, it gives them and asks nothing."""
    letters = letters_outside(text, is_file_name)
    if not letters or text == was:
        return text
    if text in _plain_texts and _plain_texts[text] not in taken:
        return _plain_texts[text]
    plain, choices = plain_text(text, is_file_name), []
    if plain is not None and plain not in taken and (
            plain == was or plain in names_in_base_file(what)):
        _plain_texts[text] = plain
        return plain
    said = "%s %r: %s" % (what, text, letters_text(letters, is_file_name))
    if plain is not None and plain not in taken:
        choices.append(("plain", "Write %r" % plain,
                        "The files have the plain letters wherever they hold this name, and "
                        "the scene keeps its own"))
    if was is not None and was != plain and not letters_outside(was, is_file_name):
        choices.append(("leave", "Keep the old %r" % was,
                        "The change of this name is not written, and the rest is"))
    elif was is None and leave is not None:
        choices.append(leave)
    if not choices:
        raise SceneRefused(said + ". Give it another name")
    if ask("letters_outside_file", "%s/%s" % (what, text), said, choices) != "plain":
        return was
    _plain_texts[text] = plain
    return plain


def _file_texts(d):
    """(what it names, its record or `d`, the attribute or `extra` key that holds it, the names
    it must differ from, whether the game opens a file by it) of each text a scene sets, except
    the names of bones and materials."""
    for what, recs, is_file_name in (
            ("attachment", d.attachments, False), ("hitbox set", d.hitboxsets, False),
            ("include", d.includes, True), ("animation", d.anims, False),
            ("sequence", d.seqs, False), ("flex", d.flexdescs, False),
            ("flex controller", d.flexcontrollers, False),
            ("pose parameter", d.poseparams, False), ("bodypart", d.bodyparts, False)):
        names = [r.name for r in recs]
        for r in recs:
            yield what, r, "name", names, is_file_name
    for what, recs, key in (("activity", d.seqs, "activity"),
                            ("flex controller type", d.flexcontrollers, "type"),
                            ("surface property", d.bones, "surfaceprop")):
        for r in recs:
            yield what, r, key, (), False
    yield "surface property", d, "surfaceprop", (), False
    yield "name in the file", d, "name", (), True


def _file_text(rec, key):
    return getattr(rec, key) if hasattr(rec, key) else rec.extra.get(key)


def texts_of_file(d):
    """{(id of a record, key): (the record, its text)}, for `put_in_file_letters`."""
    return {(id(r), key): (r, _file_text(r, key)) for _what, r, key, _n, _f in _file_texts(d)}


def _event_options(records):
    """[(event, options)] of `mstudioevent_t` records."""
    return [(struct.unpack_from("<i", r, 4)[0], bytes(r[12:]).split(b"\0")[0].decode("latin1"))
            for r in records]


def names_in_base_file(what):
    """The texts that the file the running export edits or writes over has for `what`, those
    of "event" being `_event_options`."""
    if "names" not in _base_file:
        names = _base_file["names"] = {}
        try:
            with open(_base_file.get("path") or "", "rb") as f:
                d = build_mod.from_bytes(f.read())
        except (OSError, ValueError, IndexError, struct.error, build_mod.Refused):
            return ()
        for kind, rec, key, _taken, _is_file_name in _file_texts(d):
            names.setdefault(kind, set()).add(_file_text(rec, key))
        names["bone"] = {r.name for r in d.bones}
        names["material"] = {r.name for r in d.textures}
        names["material directory"] = {x for c in d.cdtextures if c for x in (c, c.rstrip("/"))}
        names["model"] = {
            os.path.splitext(bytes(mo.raw[:128]).split(b"\0")[0].decode("latin1"))[0]
            for r in d.bodyparts for mo in r.kids}
        names["event"] = {x for r in d.seqs for x in _event_options(r.extra.get("events") or ())}
    return _base_file["names"].get(what, ())


def put_in_file_letters(d, in_file=None):
    """Asks about each text of `d` with `letters_outside`. `in_file` is a donor's
    `texts_of_file`, from before the scene's edits."""
    for what, rec, key, taken, is_file_name in _file_texts(d):
        text = _file_text(rec, key)
        if not text or not letters_outside(text, is_file_name):
            continue
        new = in_file_letters(what, text, (in_file or {}).get((id(rec), key), (None, None))[1],
                              taken, is_file_name)
        if hasattr(rec, key):
            setattr(rec, key, new)
        else:
            rec.extra[key] = new


def model_name_in_file_letters(name, was=None):
    """`name`, or the user's answer about its letters. Asked without the ending, so that an
    added object's bodypart, which has that name, brings up no second question."""
    stem, end = os.path.splitext(name)
    stem_was = was and os.path.splitext(was)[0]
    got = in_file_letters("model", stem, stem_was)
    return was if was and got == stem_was != stem else got + end


@contextlib.contextmanager
def names_in_file_letters(op, arm_obj, objs, base, dirs_in_file=()):
    """Asks about the path, the material directories, the materials and the bones that have
    `letters_outside`, and gives them the names picked for one export. `base` is the path of
    the file edited or written over, `dirs_in_file` the donor's material directories."""
    from . import blender_scratch as scratch

    _plain_texts.clear()
    _base_file.clear()
    _base_file["path"] = base
    name = scratch.embedded_name(op.filepath)
    over, plain_name = letters_outside(name, True), plain_text(name, True)
    if over and not (same_file(base, op.filepath)
                     and plain_name in names_in_base_file("name in the file")):
        stem, end = os.path.splitext(op.filepath)
        plain = plain_text(os.path.basename(stem), True)
        plain = plain and os.path.join(os.path.dirname(stem), plain) + end
        choices = [("leave", "Save it under that name",
                    "The game can't load the model until its files are renamed. The name inside "
                    "the .mdl has plain letters")]
        if (plain and not letters_outside(scratch.embedded_name(plain), True)
                and not os.path.exists(plain)):
            choices.insert(0, ("plain", "Save it as %r" % os.path.basename(plain),
                               "Each file of the model is saved under that name"))
        if ask("letters_outside_path", name, "the model's path %r: %s"
               % (name, letters_text(over, True)), choices) == "plain":
            op.filepath = plain
    if over and plain_name is not None:
        _plain_texts[name] = plain_name
        if getattr(op, "model_name", "") == name:
            op.model_name = plain_name
    dirs, new_dirs = [x for x in op.cdtexture.split(";") if x.strip()], []
    known = paths_mod.cdtexture_list(";".join(dirs_in_file))
    for x in dirs:
        got = x if paths_mod.cdtexture_list(x)[0] in known else in_file_letters(
            "material directory", x, is_file_name=True, leave=(
                "leave_directory", "Leave it out", "The file's list has no such directory")
            if len(dirs) > 1 else None)
        new_dirs += [got] if got else []
    if new_dirs != dirs:
        op.cdtexture = ";".join(new_dirs)
    swapped, renamed, bones = [], [], arm_obj.data.bones
    held = [str(x) for x in arm_obj.get("vtmb_skin_materials") or ()]
    try:
        used = {mat for o in objs for mat in o.data.materials if mat is not None}
        for mat in sorted(used, key=lambda x: x.name):
            was = vmt_names(mat)
            if mat.library is not None or mat.name in was:
                continue
            free = [x for x in was if x not in {o.name for o in used}]
            new = in_file_letters("material", mat.name, free[-1] if free else None,
                                  bpy.data.materials, True)
            if new != mat.name:
                swapped.append((mat, mat.name, new))
                _swap_names(mat, new)
        taken = {b.name for b in bones} | {g.name for o in objs for g in o.vertex_groups}
        for name in [b.name for b in bones] if arm_obj.data.library is None else ():
            pb = arm_obj.pose.bones.get(name)
            was = pb.get("vtmb_bone_name") if pb is not None else None
            new = in_file_letters("bone", name, was if was and (was == name or was not in bones)
                                  else None, taken)
            if new != name:
                renamed.append((name, new))
                bones[name].name = new
                _scene_bone_names[new] = name
        yield
    finally:
        _scene_bone_names.clear()
        for was, new in reversed(renamed):
            bones[new].name = was
        for mat, was, _new in reversed(swapped):
            _swap_names(mat, was)
        back = {new: was for _mat, was, new in swapped}
        names = [str(x) for x in arm_obj.get("vtmb_skin_materials") or ()]
        if names != held and any(x in back for x in names):
            arm_obj["vtmb_skin_materials"] = [back.get(x, x) for x in names]


def _leave_action_out_choice(name):
    return ("leave", "Leave this action out",
            "%s is not written, and the rest is written as the scene has it. With a donor "
            "the file keeps the animation the action would replace; without one, each "
            "sequence blending it is left out" % name)


def leave_out_knockbacks_past_limit(d):
    """Asks about each sequence carrying more knockback records than MAXSTUDIOKNOCKBACKS,
    which `emit` refuses, and keeps that many of it."""
    limit = build_mod.MAXSTUDIOKNOCKBACKS
    for k, r in enumerate(d.seqs):
        kbs = r.extra.get("knockbacks") or []
        if len(kbs) <= limit:
            continue
        label = r.name if r.name else str(k)
        ask("knockbacks_past_limit", label,
            "sequence %r carries %d knockback records, and the game runs the first %d of a "
            "sequence and never those past them" % (label, len(kbs), limit),
            [("leave", "Leave out the records past %d" % limit,
              "The first %d are written, which are all the game runs, and the rest as the "
              "scene has it" % limit)])
        r.extra["knockbacks"] = kbs[:limit]


def leave_out_parts_not_carried(d):
    """The `drop` that `emit` takes: True after asking about the parts `Desc.dropped` names,
    which `emit` refuses without it, and False when the description carries everything."""
    build_mod._drop_stale_cloth(d)
    if not d.dropped:
        return False
    parts = ", ".join("%s x%d" % (k, v) for k, v in sorted(d.dropped.items()))
    ask("parts_not_carried", d.name or None,
        "%s: the export cannot write %s" % (d.name or "the model", parts),
        [("leave", "Write the file without them",
          "The file loses %s, and the rest is written as the scene has it" % parts)])
    return True


def _model_name(mr):
    return bytes(mr.raw[0:128]).split(b"\0")[0].decode("latin1", "replace")


def ask_to_empty_model(name, n):
    """Asks about a model of `n` vertices, more than MAXSTUDIOVERTS, which `emit` refuses."""
    limit = build_mod.MAXSTUDIOVERTS
    ask("model_past_vertex_limit", name,
        "model %r carries %d vertices, and the game draws nothing of a model of more than %d"
        % (name, n, limit),
        [("empty", "Write the model with no vertex",
          "%s is written with no mesh, vertex, shape key or eyeball, so the game draws "
          "nothing of it, as it would not have anyway, and the rest is written as the scene "
          "has it" % name)])


def models_past_vertex_limit(d):
    """{(bodypart, model)} of each model carrying more vertices than MAXSTUDIOVERTS, after
    asking to write each with no vertex."""
    out = set()
    for bi, bp in enumerate(d.bodyparts):
        for mi, mr in enumerate(bp.kids):
            n = len(mr.extra.get("tangents") or b"") // 16
            if n > build_mod.MAXSTUDIOVERTS:
                ask_to_empty_model(_model_name(mr), n)
                out.add((bi, mi))
    return out


def ask_to_empty_kept_models(d, kept):
    """The (bodypart, model) keys of `kept`, models to be written with the file's mesh, that
    have a vertex, after asking to write each with none: a new .vtx has no triangle for them."""
    out = set()
    for bi, mi in sorted(kept):
        mr = d.bodyparts[bi].kids[mi]
        if len(mr.extra.get("tangents") or b"") // 16:
            name = _model_name(mr)
            ask("kept_mesh_with_new_vtx", name,
                "%s was to keep the file's mesh. A new .vtx is being written, which can hold no "
                "triangle of that mesh" % name,
                [("empty", "Write the model with no vertex",
                  "%s is written with no mesh, vertex, shape key or eyeball, so the game draws "
                  "nothing of it, and the rest is written as the scene has it" % name)])
            out.add((bi, mi))
    return out


def swap_reversed_hitbox_corners(boxes, d, set_name):
    """`boxes`, [(bone, group, bbmin, bbmax)], with the corners swapped on each axis where
    bbmin lies past bbmax, which `add_hitbox` refuses, after asking."""
    out = []
    for k, (bone, group, lo, hi) in enumerate(boxes):
        if any(a > c for a, c in zip(lo, hi)):
            bname = d.bones[bone].name if 0 <= bone < len(d.bones) else str(bone)
            ask("hitbox_corners_reversed", "%s/%d" % (set_name, k),
                "hitbox %d of set %r, on bone %r, has its lower corner %s past its "
                "upper corner %s"
                % (k, set_name, bname, tuple(lo), tuple(hi)),
                [("swap", "Swap the corners on each such axis",
                  "The box is written over the same span with the lower corner below the "
                  "upper one, and the rest as the scene has it")])
            lo, hi = (tuple(min(a, c) for a, c in zip(lo, hi)),
                      tuple(max(a, c) for a, c in zip(lo, hi)))
        out.append((bone, group, lo, hi))
    return out


def leave_out_cloth_volumes_past_limit(d):
    """Asks about each kind of cloth volume a model with cloth draws more of at once than the
    game's stack array holds, which `emit` refuses, and leaves out the last in file order."""
    blobs = {"capsule": ("clothcollide", 36), "sphere": ("clothsphere", 20)}
    for what, limit, text in build_mod.cloth_volumes_past_limit(d):
        key, stride = blobs[what]
        most = [max((len(mr.extra.get(key) or b"") // stride for mr in bp.kids), default=0)
                for bp in d.bodyparts]
        excess, keep, gone = sum(most) - limit, list(most), []
        for bi in reversed(range(len(d.bodyparts))):
            if excess <= 0:
                break
            cut = min(excess, most[bi])
            keep[bi] -= cut
            excess -= cut
            for mr in d.bodyparts[bi].kids:
                n = len(mr.extra.get(key) or b"") // stride
                gone += ["%s %d of model %r" % (what, i, _model_name(mr))
                         for i in range(keep[bi], n)]
        ask("cloth_volumes_past_limit", what, text,
            [("leave", "Leave out the %ss past %d" % (what, limit),
              "Left out, the last in file order first: %s. The rest is written as the "
              "scene has it" % listed(gone))])
        for bi, bp in enumerate(d.bodyparts):
            for mr in bp.kids:
                if len(mr.extra.get(key) or b"") > keep[bi] * stride:
                    mr.extra[key] = mr.extra[key][:keep[bi] * stride]


def root_motion_mode(action, chosen, donor=True, default="keep"):
    """Which of the four writes this action's travel takes, or None where the user
    answered to leave the action out.

    `chosen` is the export dialog's setting and forces every action unless it is
    `per_action`, which reads the action instead. An action with no stamp falls back to
    the count the import stamps beside it -- `keep` where the animation it came from
    carried a movement block, `none` where it did not, which reproduces the file -- and an
    action that was never imported falls back to `default`.

    A stamped `keep` means the movement blocks the file already has, so where there is no
    donor animation behind the action -- the scratch export, and an append -- it becomes
    `extract`: fitting blocks from the keys is the only way to say the engine carries this
    one when there is nothing to keep.
    """
    # A forced mode is taken literally, `keep` included: only a stamp is reinterpreted,
    # so a caller naming one of the four still gets exactly it.
    if chosen != PER_ACTION:
        return chosen
    mode = action.get(MODE_ATTR)
    if mode is None:
        nmv = action.get("vtmb_movements")
        mode = default if nmv is None else ("keep" if nmv else "none")
    mode = str(mode)
    if mode not in ROOT_MOTION_MODES:
        got = ask("root_motion_mode", action.name,
                  "action %r has Root motion set to %r, which is none of %s. The VTMB tab of "
                  "the Dope Sheet's sidebar sets it"
                  % (action.name, mode, ", ".join(ROOT_MOTION_MODES)),
                  [("unstamped", "Write it as with Root motion not set",
                    "An imported action moves the model the way the file's animation does, and "
                    "one made in Blender the way the export does by default"),
                   _leave_action_out_choice(action.name)])
        if got == "leave":
            return None
        nmv = action.get("vtmb_movements")
        mode = default if nmv is None else ("keep" if nmv else "none")
    return "extract" if (mode == "keep" and not donor) else mode


def lost_travel(action, movements):
    """True where an animation's blocks are lost because an import with Root motion off left
    the travel out of the keys. One imported with it on has whatever travel there was."""
    return (not movements and bool(action.get("vtmb_movements"))
            and not action.get("vtmb_root_motion", True))


def _rows(mat, scale):
    """A mathutils.Matrix as the format's 3x4, with the import scale taken back out."""
    return [[mat[i][0], mat[i][1], mat[i][2], mat[i][3] / scale] for i in range(3)]


def _stash_claims(arm_obj):
    """{the file bone a pose bone says it came from: [pose bone names]}."""
    out = {}
    for pb in arm_obj.pose.bones:
        was = pb.get("vtmb_bone_name")
        if was:
            out.setdefault(str(was), []).append(pb.name)
    return out


def _one_claimant(was, names):
    """The pose bone that owns file bone `was`, or None where nothing in the scene decides.

    Shift+D copies the stash, so two bones can both say they came from one record. The copy
    is the one Blender renamed, which leaves the original still called after the record --
    that is the whole tiebreak, and `_one_model` takes the same one through
    `vtmb_model_label`. Two claimants and neither named after it is a rename or a delete on
    top of a duplicate, where nothing says which of them is the record's own.
    """
    if len(names) == 1:
        return names[0]
    own = [n for n in names if n == was]
    return own[0] if len(own) == 1 else None


def bone_stamp(arm_obj, name):
    """What a stash naming the armature's bone `name` keeps beside that name, to know the bone
    after a rename: [`name`, the bone's name in the file]. None for a bone without the import's
    stamp and for a copy."""
    pb = arm_obj.pose.bones.get(name)
    was = str(pb.get("vtmb_bone_name") or "") if pb is not None else ""
    if not was or _one_claimant(was, _stash_claims(arm_obj)[was]) != name:
        return None
    return [name, was]


def stamped_name(name, stamp):
    """The file's name of the bone a stash calls `name`, off the `bone_stamp` kept beside it.
    None where there is none, or a script has set another name since."""
    stamp = [str(x) for x in stamp or ()]
    return stamp[1] if len(stamp) == 2 and stamp[0] == name else None


def set_bone_stamp(row, key, stamp):
    """`row[key]` set to the `bone_stamp` `stamp`, or removed where that is None."""
    if stamp is not None:
        row[key] = stamp
    elif key in row:
        del row[key]


def _row_of_copy(m, arm_obj, key):
    """What `key` on the armature has for the file `m` was read from, else None."""
    data = getattr(m, "d", b"")
    rows = [r for r in arm_obj.get(key) or () if r["size"] == len(data)]
    # Hashing a large model takes 45 ms, and an export asks this for each action.
    if rows and getattr(m, "digest_of", (None,))[0] is not data:
        m.digest_of = data, mdl_digest(data)
    return next((r for r in rows if r["sha256"] == m.digest_of[1]), None)


def _names_in_copy(m, arm_obj, key):
    row = _row_of_copy(m, arm_obj, key)
    return None if row is None else [str(x) for x in row["names"]]


def _stamp_names_in_copy(arm_obj, key, data, names, **others):
    digest = mdl_digest(data)
    arm_obj[key] = [*(row.to_dict() for row in arm_obj.get(key) or () if row["sha256"] != digest),
                    {"sha256": digest, "size": len(data), "names": names, **others}]


def imported_bone_names(m, arm_obj):
    """{`m`'s name of a bone, those this export removed too: the name the scene's stamps have
    for it}. They differ in a copy that an export wrote after a rename (`COPY_BONES_KEY`). ""
    for a bone added since the import under an imported bone's name."""
    pairs = _names_in_copy(m, arm_obj, COPY_BONES_KEY) or []
    names = dict(zip(pairs[::2], pairs[1::2]))
    taken = set(names.values())
    return {name: names.get(name, "" if name in taken else name)
            for name in (*(b.name for b in m.bones), *getattr(m, "gone", ()))}


def stamped_bones_in_file(m, arm_obj):
    """{the name a mouth, a spring bone chain's end or a knockback keeps of a bone: `m`'s name
    of that bone}, by the bone's stamp, and for a deleted bone by `imported_bone_names`."""
    out = {was: name for name, was in imported_bone_names(m, arm_obj).items() if was}
    claims = _stash_claims(arm_obj)
    for name, now in bone_map(m, arm_obj).items():
        pb = arm_obj.pose.bones.get(now)
        was = str(pb.get("vtmb_bone_name") or "") if pb is not None else ""
        if was and _one_claimant(was, claims[was]) == now:
            out[was] = name
    return out


def stashed_bone(arm_obj, name, stamp, record_bone=None):
    """(the pose bone that a spring bone chain's end or the mouth is on, or None where it was
    deleted, the name to look a deleted one up by).

    `name` is what the scene keeps and `stamp` the `bone_stamp` beside it. Without a stamp,
    `name` is the file's where the imported record is on `record_bone` of that name, else
    Blender's, else the file's.
    """
    bones = arm_obj.pose.bones
    was = stamped_name(name, stamp)
    if was is None and name != record_bone and name in bones:
        return bones[name], name
    was = was or name
    names = _stash_claims(arm_obj).get(was)
    if names:
        got = _one_claimant(was, names)
        return (None if got is None else bones[got]), was
    pb = bones.get(was)
    return (None if pb is None or pb.get("vtmb_bone_name") else pb), was


def duplicate_bones(m, arm_obj):
    """[(pose bone, the file bone it says it came from)] for the copies that are not it.

    `add_surplus_bones` appends each of them, which is what a Shift+D asks for. Reported
    because nothing else says so and a copy sits on top of the original until it is moved.
    """
    claims = _stash_claims(arm_obj)
    out = []
    for b in m.bones:
        names = claims.get(b.name) or []
        if len(names) < 2:
            continue
        got = _one_claimant(b.name, names)
        out += [(n, b.name) for n in sorted(names) if n != got]
    return out


def bone_map(m, arm_obj):
    """{file bone name: armature bone name} for the file bones the armature still has.

    Blender records nothing about a rename, and every reader here resolves a file bone by
    name, so without a stash a renamed bone is indistinguishable from one deleted and one
    added -- and `drop_missing_bones` would take it out of the file. The importer stamps
    `vtmb_bone_name` on each pose bone, so the bone says which record it came from whatever
    it is called now.

    The stash is taken first and a Blender bone is claimed once, so a name freed by a rename
    cannot be picked up by a second file bone. A bone with no stash -- one the user built,
    or a scene older than the stamp -- resolves by its own name, which is what every export
    before this did. What is left resolves by the names an earlier in-place export
    replaced, for an include file of the same model.

    A record more than one pose bone claims goes to `_one_claimant` rather than to whichever
    came first in `pose.bones`, whose order is the armature's and not the user's. Where it
    names none, the export asks to append every claimant as a new bone.
    """
    dbs = arm_obj.data.bones
    claims, imported = _stash_claims(arm_obj), imported_bone_names(m, arm_obj)
    stash = {}
    for b in m.bones:
        names = claims.get(imported[b.name])
        if not names:
            continue
        got = _one_claimant(imported[b.name], names)
        if got is None:
            copies = listed(map(repr, sorted(names)))
            ask("bones_claim_one_file_bone", b.name,
                "%d bones are copies of the file's bone %r -- %s -- and none of them is still "
                "called that, so nothing in the scene says which one is the file's. Rename "
                "that one back to %r, and the others are written as new bones"
                % (len(names), b.name, copies, b.name),
                [("append", "Append them all as new bones",
                  "%s are written as new bones and file bone %r is removed, its weights and "
                  "records passing to its parent, and the rest as the scene has it"
                  % (copies, b.name))])
            continue
        stash[b.name] = got
    out = {k: name for k, name in getattr(m, "added_names", {}).items() if name in dbs}
    taken = set(out.values())
    for b in m.bones:
        got = stash.get(b.name)
        if got is not None and got in dbs and got not in taken:
            out[b.name] = got
            taken.add(got)
    for b in m.bones:
        if b.name not in out and b.name in dbs and b.name not in taken:
            out[b.name] = b.name
            taken.add(b.name)
    earlier = {}
    for pb in arm_obj.pose.bones:
        for was in {*map(str, pb.get("vtmb_bone_names_earlier") or ()),
                    *map(str, pb.get(COPY_BONE_NAMES_KEY) or ())}:
            earlier.setdefault(was, []).append(pb.name)
    for b in m.bones:
        names = [n for n in earlier.get(b.name, ()) if n not in taken]
        if b.name not in out and len(names) == 1:
            out[b.name] = names[0]
            taken.add(names[0])
    return out


class BoneIndices(dict):
    """{bone name: index in the written file}. `deleted` holds the names in it of deleted
    bones, each with the index of the bone that takes the vertices no other bone binds."""
    deleted = frozenset()


def bone_indices(m, arm_obj):
    """The `BoneIndices` of the armature's bones. A bone deleted in Blender and kept in the
    file answers to the file's name."""
    bmap = bone_map(m, arm_obj)
    out = BoneIndices((bmap[b.name], b.index) for b in m.bones if b.name in bmap)
    for b in m.bones:
        if b.name not in bmap and b.name not in arm_obj.data.bones:
            out.setdefault(b.name, b.index)
    at = {b.name: b.index for b in m.bones}
    deleted = {name: at[left] for name, left in bones_left_for_deleted(m, bmap).items()
               if name not in arm_obj.data.bones and name not in out}
    out.update(deleted)
    out.deleted = frozenset(deleted)
    return out


def bones_left_for_deleted(m, bmap):
    """{a deleted bone, by the file's name and by the scene's: the file's name of the nearest
    bone above it that is written, or its own where the user kept it in the file}."""
    out = {}
    for name in (*getattr(m, "gone", ()), *getattr(m, "deleted_names", ())):
        left = _passed_to(m, bmap, name)[0]
        if left in bmap or left in getattr(m, "deleted_bones_kept", ()):
            out[name] = left
    return out


def imported_record(m, obj):
    """(bone name, values) of the record of `m` an imported empty came from, by its ordinal
    stamps, else None. The values are those in the bone's space, as `record_space` has them:
    an attachment's 12, a box's 6, an eyeball's origin, up and forward. A volume's centre is in
    model space."""
    def at(rows, key):
        k = obj.get(key)
        return rows[int(k)] if k is not None and 0 <= int(k) < len(rows) else None

    models = [mo for bp in m.bodyparts for mo in bp.models]
    bone, values = -1, ()
    if obj.get("vtmb_attachment") is not None:
        rec = at(m.attachments, "vtmb_attachment_index")
        if rec is not None:
            bone, values = rec.bone, [x for row in rec.local for x in row]
    elif obj.get("vtmb_hitbox_group") is not None:
        held = at(m.hitboxsets, "vtmb_hitboxset_index")
        rec = at(held.boxes, "vtmb_hitbox_index") if held is not None else None
        if rec is not None:
            bone, values = rec.bone, rec.bbmin + rec.bbmax
    elif obj.get("vtmb_eyeball") is not None:
        mo = next((x for x in models if x.name == obj.get("vtmb_eyeball_model")), None)
        rec = at(mo.eyeballs, "vtmb_eyeball") if mo is not None else None
        if rec is not None:
            bone, values = rec.bone, rec.org + rec.up + rec.forward
    elif obj.get("vtmb_cloth_volume_model") is not None and VOLUME_MESH_KEY not in obj:
        mo = at(models, "vtmb_cloth_volume_model")
        if mo is not None and obj.get("vtmb_cloth_capsule") is not None:
            rec = at(mo.clothcapsules, "vtmb_cloth_capsule")
            if rec is not None:
                bone, values = ((rec.bone1, rec.p1) if obj.get("vtmb_cloth_capsule_end")
                                else (rec.bone0, rec.p0))
        elif mo is not None:
            rec = at(mo.clothspheres, "vtmb_cloth_sphere")
            if rec is not None:
                bone, values = rec.bone, rec.centre
    return (m.bones[bone].name, tuple(values)) if 0 <= bone < len(m.bones) else None


def deleted_bone_names(m, arm_obj, deleted):
    """({the name a bone was deleted under: its name in the file}, the ones of `deleted` that
    no name was found for). `deleted` is the file's bones the armature lacks.

    Blender keeps no trace of a deleted bone's stamp. An imported empty or hull still on it
    has its record in the file, which names the bone. Past those, a name the scene still uses
    is a deleted bone's where one of each is left.
    """
    dbs, deleted = arm_obj.data.bones, set(deleted)
    if not deleted:
        return {}, []
    by_lower = {n.lower(): n for n in deleted}
    in_file = {was: n for n, was in imported_bone_names(m, arm_obj).items() if was}
    by_import = {was.lower(): n for was, n in in_file.items() if n in deleted}
    held, groups, votes = set(), set(), collections.Counter()
    for obj in arm_obj.children:
        if obj.parent_type != "BONE" or not obj.parent_bone or obj.parent_bone in dbs:
            continue
        held.add(obj.parent_bone)
        solid = obj.get("vtmb_phy_name")
        was = (by_import.get(str(solid).lower()) if solid else
               by_lower.get((imported_record(m, obj) or ("",))[0].lower()))
        if was is not None:
            votes[obj.parent_bone, was] += 1
    for obj in armature_meshes(bpy.context.scene, arm_obj):
        groups |= {g.name for g in obj.vertex_groups if g.name not in dbs} - claimed_groups(obj)
    # Blender leaves a renamed bone's group as it was where another group has the new name.
    groups -= {was for was, names in _stash_claims(arm_obj).items() if deleted & set(names)}
    literal = (held | groups) & deleted
    votes = {k: n for k, n in votes.items() if k[0] not in literal and k[1] not in literal}
    out = {name: was for (name, was), n in votes.items()
           if all(n > other for (a, b), other in votes.items() if (a == name) != (b == was))}
    left = deleted - literal - set(out.values())
    # Import stashes and typed names, which a rename does not follow.
    known = set(_stash_claims(arm_obj)) | {b.name for b in m.bones}
    typed = [kb.get("bone") for s in arm_obj.get("vtmb_sequences") or ()
             for kb in s.get("knockbacks") or ()]
    mouth = arm_obj.get("vtmb_mouth") or {}
    for name, stamp in [(mouth.get("bone"), mouth.get("bone_stamp"))] + [
            (chain.get("vtmb_spring_end"), chain.get("vtmb_spring_end_stamp"))
            for pb in arm_obj.pose.bones for chain in bone_spring_chains(pb)]:
        was = stamped_name(name, stamp)
        was = in_file.get(was, was)
        if was is None:
            typed.append(name)
        elif was in left and name not in dbs and name not in deleted:
            out[str(name)] = was
            left.discard(was)
    held |= {str(x) for x in typed if x and x not in dbs and x not in known}
    for names in (held, groups):
        names = names - deleted - set(out)
        if names:
            if len(names) == len(left) == 1:
                out[names.pop()] = left.pop()
            break
    return out, sorted(left)


def renamed_and_deleted_text(m):
    """What a question about a bone found nowhere adds where a deleted bone of the file is
    left without a name in the scene."""
    left = getattr(m, "deleted_unnamed", ())
    if not left:
        return ""
    return (" It may be a bone renamed and then deleted, since the armature also lacks the "
            "file's %s." % listed(map(repr, left)))


def _weights_on_deleted(obj, deleted, standing):
    """[(vertex index, a name of `deleted`, its group's weight)] of the vertices that no bone
    of `standing` has a weight on."""
    names, out = [g.name for g in obj.vertex_groups], []
    if not set(names) & set(deleted):
        return out
    for v in obj.data.vertices:
        held = [(names[x.group], x.weight) for x in v.groups if x.weight > 0.0]
        if not any(name in standing for name, _w in held):
            out += [(v.index, name, w) for name, w in held if name in deleted]
    return out


def groups_of_deleted_bones(objs, m, bmap):
    """[(object name, a deleted bone's vertex group on it, the armature bone that takes the
    vertices no other bone binds)]."""
    left = {name: bmap.get(x, x) for name, x in bones_left_for_deleted(m, bmap).items()}
    left = {name: bone for name, bone in left.items() if name != bone}
    standing = {*bmap.values(), *getattr(m, "deleted_bones_kept", ())}
    return sorted({(obj.name, name, left[name]) for obj in objs
                   for _vi, name, _w in _weights_on_deleted(obj, left, standing)})


def follow_deleted_groups(arm_obj, targets, standing):
    """After an export in place, writes into the scene where the vertices of the deleted bones
    went: `targets` is {the group of one: the bone that took each vertex no bone of `standing`
    binds}. The next export finds no trace of the deleted bone in the file."""
    targets = {name: bone for name, bone in targets.items() if name != bone}
    for obj in armature_meshes(bpy.context.scene, arm_obj):
        # Blender keeps the groups' names and weights on the mesh, and `placed` drops the copy
        # it moved.
        written, me = obj.data, _scene_mesh(obj)
        if written != me:
            obj.data = me
        try:
            groups, claimed = obj.vertex_groups, claimed_groups(obj)
            for vi, name, weight in _weights_on_deleted(obj, targets, standing):
                bone = targets[name]
                (groups.get(bone) or groups.new(name=bone)).add([vi], weight, "ADD")
            for name in targets:
                if groups.get(name) is not None and name not in claimed:
                    groups.remove(groups[name])
        finally:
            if written != me:
                obj.data = written


def restamp_bones(d, m, arm_obj, scene, anim_only):
    """After an export over the armature's own file, set every bone name the scene keeps from
    that file to the name just written: each bone's own, the mouth's, a spring bone chain's
    end and each knockback's. Each bone's flags are set to those written too. The hitbox and
    attachment empties name theirs by parenting, which Blender renames and
    `follow_deleted_bones` moves. After an export with no donor `m`
    holds only `bones`, `added` and `gone`.

    A renamed bone's `vtmb_bone_names_earlier` holds its former names, which an include file
    of the same model still has."""
    imported, added, renamed = imported_bone_names(m, arm_obj), getattr(m, "added", ()), {}
    gone = {imported[name] for name in getattr(m, "gone", ())}
    for was, now in zip(m.bones, d.bones):
        pb = arm_obj.pose.bones.get(now.name)
        if pb is not None and "vtmb_bone_flags" in pb:
            pb["vtmb_bone_flags"] = struct.unpack_from("<i", now.raw, mdl_mod.BONE_FLAGS)[0]
        stamp = None if pb is None else pb.get("vtmb_bone_name")
        if stamp is None or stamp == now.name:
            continue
        if was.name in added:
            pb.pop("vtmb_bone_names_earlier", None)
        else:
            pb["vtmb_bone_names_earlier"] = [
                *[str(x) for x in pb.get("vtmb_bone_names_earlier") or ()], str(stamp)]
            renamed[str(stamp)] = now.name
        pb["vtmb_bone_name"] = now.name
    copies = [row.to_dict() for row in arm_obj.get(COPY_BONES_KEY) or ()]
    if copies and renamed:
        for row in copies:
            row["names"][1::2] = [renamed.get(was, was) for was in row["names"][1::2]]
        arm_obj[COPY_BONES_KEY] = copies

    def update_bone(row, k, key="bone", stamp_key=None):
        """Sets the bone of the stash `row`, whose record is on bone `k`. True where that
        changed it, the record's values in the bone's own space then being the ones to
        keep."""
        name = str(row.get(key) or "")
        if not name:
            return False
        stamped = stamped_name(name, row.get(stamp_key)) if stamp_key else None
        was = stamped or name
        if anim_only and was not in gone and not (
                0 <= k < len(m.bones) and imported[m.bones[k].name] == was):
            if stamped:
                row[stamp_key] = [name, renamed.get(stamped, stamped)]
            return False
        now = d.bones[k].name if 0 <= k < len(d.bones) else ""
        if stamp_key:
            set_bone_stamp(row, stamp_key, bone_stamp(arm_obj, now))
        if now == name and was not in gone:
            return False
        row[key] = now
        return True

    mouth = arm_obj.get("vtmb_mouth")
    if d.mouths and mouth:
        k, *forward = struct.unpack_from("<i3f", d.mouths[0].raw, 0)
        if (update_bone(mouth, k, stamp_key="bone_stamp")
                and mouth.get("forward") is not None):
            mouth["forward"] = forward
    stamps = scene.get("spring_stamps") or {
        (c.name, c.nth): k for k, c in spring_chains(arm_obj)[0].items()}
    for (name, nth), k in stamps.items():
        chain = SpringChain(arm_obj.pose.bones[name], nth)
        if k < len(d.springbones) and chain.get("vtmb_spring_end"):
            end = struct.unpack_from("<i", d.springbones[k].raw, 0x04)[0]
            update_bone(chain, end, "vtmb_spring_end", "vtmb_spring_end_stamp")
    # Where the number of sequences moved, `_restamp_sequences` stashes the file's anew.
    stash = arm_obj.get("vtmb_sequences") or ()
    srcs = (scene.get("seqlist") or {}).get("srcs")
    if srcs is None:
        by_name = {r.name: r for r in d.seqs}
        recs = [by_name.get(str(s.get("label") or "")) for s in stash]
    else:
        by_src = dict(zip(srcs, d.seqs))
        recs = [by_src.get(str(s.get("src"))) for s in stash]
    for s, rec in zip(stash, recs):
        if rec is None:
            continue
        kbs, have = s.get("knockbacks") or (), rec.extra.get("knockbacks") or ()
        for kb, r in zip(kbs, have if len(have) == len(kbs) else ()):
            k = struct.unpack_from("<i", r.raw, 0x08)[0]
            if update_bone(kb, k) and kb.get("raw"):
                raw = str(kb["raw"])
                kb["raw"] = raw[:0x18] + r.raw[0x0c:0x24].hex() + raw[0x48:]


def knockback_bones(d, m, arm_obj):
    """{the name a stashed knockback has for a bone: its index now}. A bone the scene deleted
    answers (the index of the bone above it that takes its records, or None, the 3x4 to that
    bone's space).

    A knockback record is the only stash entry that names a bone, and it names it by the
    name the file carried at import. `d.bones` already carries the name the export is about
    to write, so resolving through that refuses every renamed bone -- and the knockback bone
    is a label in the panel, so the rename is the only way a scene reaches these records at
    all. `m.bones` is index-aligned with `d.bones` through both `_EditedBones` wraps and
    keeps the file's own names, which is what every other reader here resolves through.

    """
    if len(m.bones) != len(d.bones):
        raise ValueError(
            "the bone list being written has %d bones and the one carrying the file's own "
            "names has %d, so a stashed bone name resolves to the wrong index"
            % (len(d.bones), len(m.bones)))
    at = {b.name: k for k, b in enumerate(m.bones)}
    out = dict(at)
    for name in (*getattr(m, "gone", ()), *getattr(m, "deleted_names", ())):
        left, rest = _passed_to(m, at, name)
        out.setdefault(name, (at.get(left), rest))
    return {**out, **{was: out[name]
                      for was, name in stamped_bones_in_file(m, arm_obj).items()}}


def renamed_bones(m, arm_obj, bmap=None):
    """{file bone index: the name Blender now gives it}, for the ones that differ.

    A `.mdl` bone name is a string-table entry `emit` authors from `Rec.name`, so writing
    one costs nothing. What it costs elsewhere is the include chain, whose only join is by
    name: `Studio_BuildChainedModelBoneMaps` pairs two files' bones with `__strcmpi` and
    leaves an unmatched entry at its -1 sentinel, so a bone renamed on one side of a chain
    stops being driven by the other. The operator reports that where the file has includes.
    """
    bmap = bone_map(m, arm_obj) if bmap is None else bmap
    return {k: bmap[b.name] for k, b in enumerate(m.bones)
            if b.name in bmap and bmap[b.name] != b.name}


def _det3(w):
    """Determinant of a 3x4's rotation part."""
    return (w[0][0] * (w[1][1] * w[2][2] - w[1][2] * w[2][1])
            - w[0][1] * (w[1][0] * w[2][2] - w[1][2] * w[2][0])
            + w[0][2] * (w[1][0] * w[2][1] - w[1][1] * w[2][0]))


def unwritable_scale(pbs, world, frame, without_scale=False):
    """(question site, why) naming the bone, or None if this frame can be written.

    Parents precede their children in the file, so a scale that came down the chain names
    the bone it started on rather than the first descendant to notice it. `without_scale`
    passes a scaled bone that still has volume.
    """
    for pb, w in zip(pbs, world):
        sc = tuple(pb.scale)
        singular = abs(_det3(w)) < SINGULAR_DET
        if any(abs(x - 1.0) > POSE_SCALE_EPS for x in sc) and (singular or not without_scale):
            return ("pose_bone_without_volume" if singular else "pose_bone_scaled",
                    "%r is scaled (%.4g, %.4g, %.4g) at frame %d. The file holds a "
                    "position and a rotation for each bone and has no scale field: key the "
                    "scale back to 1 and build the size into the mesh instead"
                    % (pb.name, sc[0], sc[1], sc[2], frame))
        if singular:
            return ("pose_bone_without_volume",
                    "%r has no volume at frame %d: it is scaled flat, so where its child bones "
                    "stand from it cannot be worked out. A constraint or a driver is the usual "
                    "cause where the bone's own scale reads 1"
                    % (pb.name, frame))
    return None


def _without_scale(mat):
    loc, rot, _scale = mat.decompose()
    return mathutils.Matrix.LocRotScale(loc, rot, None)


_POSE_FIELDS = ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle",
                "scale")
_POSE_CHANNEL = re.compile(r'pose\.bones\["(?:[^"\\]|\\.)*"\]\.(?:%s)$' % "|".join(_POSE_FIELDS))
_BONE_PATH = re.compile(r'pose\.bones\["((?:[^"\\]|\\.)*)"\]')
_POSED_EPS = 1e-3


def stored_rate(action):
    """The frame rate stamped on the action, no lower than its field allows, or None."""
    fps = action.get("vtmb_fps")
    return None if fps is None else max(0.01, float(fps))


def scene_rate(scene):
    return scene.render.fps / scene.render.fps_base


def action_frames(action):
    """(first, last) frame of the action an export writes where Scene range is off."""
    lo, hi = action.frame_range
    return int(round(lo)), int(round(hi))


def frame_at(span, cycle):
    """The frame at `cycle` of `span`, (first, last), or None for an empty one."""
    return span[0] + int(round(cycle * max(1, span[1] - span[0]))) if span else None


def event_frame(action, cycle):
    """The frame of the action at `cycle` of its written length."""
    return frame_at(action_frames(action), cycle)


def events_over(action, events, first, last):
    """`events`, whose cycles are of `action`, for an animation of its frames `first` to
    `last`, and those the range leaves out."""
    start, end = action_frames(action)
    if events is None or (start, end) == (first, last):
        return events, []
    out, outside = [], []
    for e in events:
        at = start + float(e.get("cycle") or 0.0) * max(1, end - start)
        if not first - 1e-3 <= at <= last + 1e-3:
            outside.append(e)
            continue
        e = {k: e[k] for k in e.keys()}
        e["cycle"] = min(1.0, max(0.0, (at - first) / float(max(1, last - first))))
        out.append(e)
    return out, outside


def outside_event_names(rec, action, outside):
    """One text per event `events_over` left out of the sequence `rec`."""
    return ["event %d of %s at frame %d" % (int(e.get("event") or 0), rec.name,
                                            event_frame(action, float(e.get("cycle") or 0.0)))
            for e in outside]


def played_slots(ad):
    """{action: the slot of it the armature plays}, the assigned action's before a strip's."""
    if ad is None or not hasattr(ad, "action_slot"):
        return {}
    out = {ad.action: ad.action_slot} if ad.action else {}
    for tr in ad.nla_tracks:
        for s in tr.strips:
            if s.action and out.get(s.action) is None:
                out[s.action] = s.action_slot
    return out


def _assigned_curves(ad):
    """The curves Blender evaluates for the action of the animation data or NLA strip `ad`,
    its slot's where it has slots."""
    if not hasattr(ad.action, "layers"):
        return list(ad.action.fcurves)
    return [fc for layer in ad.action.layers for strip in layer.strips
            for bag in getattr(strip, "channelbags", ())
            if bag.slot_handle == ad.action_slot_handle for fc in bag.fcurves]


_OBJECT_PLACEMENTS = re.compile("(delta_)?(location|rotation_euler|rotation_quaternion)$"
                               "|rotation_axis_angle$")
_OBJECT_SCALES = re.compile("(delta_)?scale$")


def is_moving_object(curves, transforms=_OBJECT_PLACEMENTS):
    """Whether the curves change one of the armature object's own `transforms`."""
    return any(transforms.match(fc.data_path)
               and (len(fc.modifiers) or len({round(k.co[1], 4) for k in fc.keyframe_points}) > 1)
               for fc in curves)


def is_scaling_object(curves):
    """Whether the curves give the armature object a scale other than 1, constant or not."""
    return is_moving_object(curves, _OBJECT_SCALES) or any(
        _OBJECT_SCALES.match(fc.data_path) and abs(k.co[1] - 1.0) > POSE_SCALE_EPS
        for fc in curves for k in fc.keyframe_points)


def object_scale_text(names):
    return ("the armature object's own scale in %s. An animation holds no scale: resize the "
            "mesh and the bones instead" % listed(names))


def scaled_motion_text(names):
    return ("the armature object is scaled in %s, and the movement written there is divided by "
            "that scale, in proportion to the body, which the file holds at its own size"
            % listed(names))


def object_motion_text(names):
    return "the armature object's own movement in %s" % listed(names)


def unwritable_text(names):
    return "%s, which key%s no bone" % (listed(names), "s" if len(names) == 1 else "")


def _channel(obj, path):
    """(owner, name, is a custom property) of an animated path. Raises ValueError where it
    resolves to nothing."""
    custom = path.endswith('"]')
    if custom:
        at = path.rindex('["')
        owner, name = path[:at], bpy.utils.unescape_identifier(path[at + 2:-2])
    else:
        owner, _dot, name = path.rpartition(".")
    obj.path_resolve(path)
    return (obj.path_resolve(owner) if owner else obj), name, custom


def _posed_channels(arm_obj):
    """[(bone, data path)] of each transform a bone holds away from rest, but for one that a
    driver or an NLA strip sets."""
    ad, out = arm_obj.animation_data, []
    driven = {fc.data_path for fc in ad.drivers} if ad is not None else set()
    if ad is not None and ad.use_nla:
        solo = [tr for tr in ad.nla_tracks if tr.is_solo]
        for tr in solo or [tr for tr in ad.nla_tracks if not tr.mute]:
            for s in tr.strips:
                if s.action and not s.mute:
                    driven.update(fc.data_path for fc in _assigned_curves(s))
    for pb in arm_obj.pose.bones:
        loc, rot, scale = pb.matrix_basis.decompose()
        turned = {"QUATERNION": "rotation_quaternion",
                  "AXIS_ANGLE": "rotation_axis_angle"}.get(pb.rotation_mode, "rotation_euler")
        for field, posed in (("location", max(map(abs, loc)) > _POSED_EPS),
                             (turned, max(map(abs, rot[1:])) > _POSED_EPS),
                             ("scale", max(abs(x - 1.0) for x in scale) > _POSED_EPS)):
            path = 'pose.bones["%s"].%s' % (bpy.utils.escape_identifier(pb.name), field)
            if posed and path not in driven:
                out.append((pb.name, path))
    return out


def unkeyed_pose_text(action_name, bones):
    return "the pose of %s, which %r does not key" % (listed(bones), action_name)


def curve_bone(path):
    """The bone name in an animated path, or None where the path is no bone's."""
    hit = _BONE_PATH.match(path)
    return None if hit is None else bpy.utils.unescape_identifier(hit.group(1))


def bone_name_history(arm_obj):
    """{bone: (its name at the import or None, {every name the scene has for it})}. A bone made
    as a copy of another has its own name alone."""
    claims, out = _stash_claims(arm_obj), {}
    for pb in arm_obj.pose.bones:
        was = str(pb.get("vtmb_bone_name") or "")
        in_scene = _scene_bone_names.get(pb.name, pb.name)
        if not was or _one_claimant(was, claims[was]) != pb.name:
            out[pb.name] = None, {pb.name, in_scene}
            continue
        names = [*map(str, pb.get("vtmb_bone_names_earlier") or ()), was]
        out[pb.name] = names[0], {pb.name, in_scene, *names,
                                  *map(str, pb.get(COPY_BONE_NAMES_KEY) or ())}
    return out


def known_bone_names(arm_obj):
    """Every name the scene has for a bone of the armature, those before a rename included."""
    if arm_obj.pose is None:
        # Blender makes the pose when it first evaluates the object.
        return {b.name for b in arm_obj.data.bones}
    return set().union(*(names for _was, names in bone_name_history(arm_obj).values()))


def deleted_since_import(arm_obj, history):
    """The names at the import of the bones the armature has lost since."""
    left = {bone if was is None else was for bone, (was, _names) in history.items()}
    left.update(_stash_claims(arm_obj))
    return {str(n) for n in arm_obj.get(IMPORTED_BONES_KEY) or ()} - left


NO_BONE_OF_NAME = "no bone has that name, and nothing in the scene says which one had it"


def bones_of_curves(arm_obj, action, names, history):
    """({name: the bone its curves in `action` were made for, or None}, [(name, why its curves
    move no bone)], [(name, why they may be another bone's)]) of the bone `names` in its curves.

    Blender renames a bone in the curves of the actions the armature plays and in no other, so
    an action has each bone's name as of the last rename it was played at. An imported action
    keys every bone in the order of `IMPORTED_BONES_KEY`, which tells even two exchanged names
    apart. In any other action, `history` tells a name that one bone alone has had."""
    from . import blender_import
    at = {bone: bone for bone, (was, _names) in history.items() if was is None}
    at.update((was, bone) for bone, (was, _names) in history.items() if was is not None)
    order = [str(n) for n in arm_obj.get(IMPORTED_BONES_KEY) or ()]
    # An action made in Blender can have the import id too, but only an import stamps the length.
    is_own = (action.get("vtmb_numframes") is not None
              and action.get(blender_import.IMPORT) is not None
              and action.get(blender_import.IMPORT) == arm_obj.get(blender_import.IMPORT))
    deleted = deleted_since_import(arm_obj, history)
    known = set(order).union(*(had for _was, had in history.values()))

    def can_be(name, was):
        return (name == was or name not in known
                or was in at and name in history[at[was]][1])

    if is_own and len(names) == len(order) and all(map(can_be, names, order)):
        return ({name: at.get(was) for name, was in zip(names, order)},
                [(name, "several bones are copies of the bone it was")
                 for name, was in zip(names, order) if was not in at and was not in deleted], [])
    former = {name: [bone for bone, (_was, had) in history.items()
                     if bone != name and name in had] for name in names}
    out = {}
    for name in names:
        if name in history:
            out[name] = name
        else:
            only = former[name][0] if len(former[name]) == 1 else None
            out[name] = None if only in names or sum(
                only in former[n] for n in names if n not in history) > 1 else only
    lost, unsure = [], []
    for name in names:
        if name in history:
            others = [repr(bone) for bone in former[name]] + (
                ["a deleted bone"] if name in deleted else [])
            if others:
                unsure.append((name, "%s had that name before" % listed(others)))
        elif out[name] is None and former[name]:
            lost.append((name, "%s had that name and %s" % (
                listed(map(repr, former[name])),
                "has other channels there" if len(former[name]) == 1
                else "nothing says whose the channels are")))
        elif out[name] is None and name not in deleted and not (
                is_own and set(history) <= set(out.values())):
            lost.append((name, NO_BONE_OF_NAME))
    return out, lost, unsure


def _by_bone_and_reason(rows):
    out = {}
    for action, name, why in rows:
        out.setdefault((name, why), {})[action] = None
    return out.items()


def lost_curves_text(rows):
    """What to say of `ActionSampler.lost_curves`."""
    return ("not written: %s. Blender renames a bone only in the action the armature plays: "
            "assign each action named, and with it assigned rename the bone to the name it has "
            "there and back to have it written"
            % "; ".join("the movement of %r in %s, since %s" % (name, listed(actions), why)
                        for (name, why), actions in _by_bone_and_reason(rows)))


def unsure_curves_text(rows):
    """What to say of `ActionSampler.unsure_curves`."""
    return ("%s. Blender renames a bone only in the action the armature plays: play each action "
            "named to see whether it moves the right bone, since that is what was written"
            % "; ".join("the movement of %r in %s is written on the bone called that now, but %s"
                        % (name, listed(actions), why)
                        for (name, why), actions in _by_bone_and_reason(rows)))


class ActionSampler:
    """Assigns actions to an armature for `read_poses`, each from the rest pose with the NLA
    off, and on exit puts back what the sampling changed. A `with` block that assigns no
    action changes nothing.

    `unkeyed_pose` is (action name, bones) where the armature's own action was sampled and
    leaves a transform the user posed without a key, which is written at rest. Else None.
    `object_motion` is True where the assigned action moves the armature object and the user
    chose to write that. `moving_object` names those whose object motion is left out,
    `scaling_object` those that scale the object, which no animation holds, `scaled_motion`
    those whose object motion is written off a scaled object, and `unwritable` those `assign`
    returned False for. `file_travel` is (name, how far along the ground, does it travel
    itself) for each action made in Blender written with the file's movement blocks.
    `lost_curves` and `unsure_curves` are [(action name, bone name in its curves, why)] of
    `bones_of_curves`' last two.
    """

    def __init__(self, context, arm_obj):
        self.scene, self.arm_obj = context.scene, arm_obj
        self.saved = self.unkeyed_pose = None
        self.others, self.moving_object, self.object_motion = {}, [], False
        self.scaling_object, self.scaled_motion, self.unwritable = [], [], []
        self.file_travel = []
        self.lost_curves, self.unsure_curves, self.redirected = [], [], []

    def __enter__(self):
        return self

    def _save(self):
        ad, arm = self.arm_obj.animation_data, self.arm_obj.data
        self.shown = ad.action if ad is not None else None
        self.posed = _posed_channels(self.arm_obj)
        self.history = bone_name_history(self.arm_obj)
        # Assigning another action loses which slot of the first one the armature plays.
        self.slots = played_slots(ad)
        self.pose = [(pb, [tuple(getattr(pb, f)) for f in _POSE_FIELDS])
                     for pb in self.arm_obj.pose.bones]
        # An action cannot be assigned while a strip is being tweaked.
        tweaked = ad is not None and ad.use_tweak_mode
        if tweaked:
            ad.use_tweak_mode = False
        self.saved = (ad is not None and (ad.action, getattr(ad, "action_slot", None),
                                          ad.use_nla, tweaked),
                      arm.pose_position, self.scene.frame_current, self.scene.frame_subframe)
        if ad is None:
            ad = self.arm_obj.animation_data_create()
        ad.use_nla = False
        # Rest Position evaluates every bone at its bind, whatever the action keys.
        if arm.pose_position != "POSE":
            arm.pose_position = "POSE"

    def assign(self, action):
        """Assign `action`. False where it keys nothing an animation holds."""
        from . import blender_import
        if self.saved is None:
            self._save()
        self._put_back_curves()
        self._put_back_others()
        ad = self.arm_obj.animation_data
        ad.action = action
        if self.slots.get(action) is not None:
            ad.action_slot = self.slots[action]
        else:
            blender_import._bind_slot(self.arm_obj, action)
        curves = _assigned_curves(ad)
        self._redirect_curves(action, curves)
        keyed = {fc.data_path for fc in curves}
        moves, scales = is_moving_object(curves), is_scaling_object(curves)
        self.object_motion = moves and self._ask_about_object_motion(action.name, scales)
        if moves and not self.object_motion:
            self.moving_object.append(action.name)
        if scales:
            self.scaling_object.append(action.name)
        if self.object_motion:
            self.scene.frame_set(action_frames(action)[0])
            if any(abs(x - 1.0) > POSE_SCALE_EPS for x in self.arm_obj.matrix_world.to_scale()):
                self.scaled_motion.append(action.name)
        # A constraint's influence or a custom property keyed by one action holds its last
        # value for every action after it that leaves it unkeyed.
        for path in keyed:
            if path in self.others or _POSE_CHANNEL.match(path):
                continue
            try:
                owner, name, custom = _channel(self.arm_obj, path)
            except ValueError:
                continue
            v = owner[name] if custom else getattr(owner, name)
            self.others[path] = tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v
        for pb, _fields in self.pose:
            pb.matrix_basis = mathutils.Matrix()
        if action == self.shown:
            bones = list(dict.fromkeys(b for b, path in self.posed if path not in keyed))
            self.unkeyed_pose = (action.name, bones) if bones else None
        if self.object_motion or any(self._is_pose_path(path) for path in keyed):
            return True
        self.unwritable.append(action.name)
        if action == self.shown:
            self.unkeyed_pose = None
        return False

    def _redirect_curves(self, action, curves):
        """Points the curves of a bone renamed since at its name now, and those of a deleted
        bone at none where another bone has its name now, until `_put_back_curves`."""
        names = list(dict.fromkeys(n for n in (curve_bone(fc.data_path) for fc in curves)
                                   if n is not None))
        bones, lost, unsure = bones_of_curves(self.arm_obj, action, names, self.history)
        self.lost_curves += [(action.name, *row) for row in lost]
        self.unsure_curves += [(action.name, *row) for row in unsure]
        for fc in curves:
            path = fc.data_path
            name = curve_bone(path)
            if name is None or bones[name] == name or (
                    bones[name] is None and name not in self.history):
                continue
            self.redirected.append((fc, path))
            fc.data_path = 'pose.bones["%s"]%s' % (
                bpy.utils.escape_identifier(bones[name] or ""),
                path[_BONE_PATH.match(path).end():])

    def _put_back_curves(self):
        for fc, path in self.redirected:
            fc.data_path = path
        self.redirected = []

    def _is_pose_path(self, path):
        """Whether a curve on `path` can move a bone: it is no transform of the object."""
        if _OBJECT_PLACEMENTS.match(path) or _OBJECT_SCALES.match(path):
            return False
        try:
            self.arm_obj.path_resolve(path)
        except ValueError:
            return False
        return True

    def _ask_about_object_motion(self, name, scales):
        return ask(
            "armature_object_moves", name,
            "action %r moves the armature object itself, and an animation holds the bones "
            "alone" % name,
            [("write", "Write the motion",
              "Each root bone also takes the object's movement and rotation since the first "
              "frame written. The export's Root motion, or the action's own where that is "
              "set to Each action's own, says whether the engine or the skeleton carries the "
              "movement. The rotation stays in the bones' keys either way%s"
              % (". The object's scale is not written" if scales else "")),
             ("leave", "Leave it out",
              "The bones are written as they move within the object, and the report names "
              "the action")]) == "write"

    def _put_back_others(self):
        for path, v in self.others.items():
            owner, name, custom = _channel(self.arm_obj, path)
            if custom:
                owner[name] = v
            else:
                setattr(owner, name, v)

    def __exit__(self, *exc):
        if self.saved is None:
            return
        self._put_back_curves()
        was, position, frame, subframe = self.saved
        ad = self.arm_obj.animation_data
        if was:
            action, slot, use_nla, tweaked = was
            ad.action = action
            if action is not None and hasattr(ad, "action_slot"):
                ad.action_slot = slot
            ad.use_nla = use_nla
            if tweaked:
                ad.use_tweak_mode = True
        else:
            self.arm_obj.animation_data_clear()
        if self.arm_obj.data.pose_position != position:
            self.arm_obj.data.pose_position = position
        self.scene.frame_set(frame, subframe=subframe)
        # After the frame change, which overwrites a pose the user has not keyed yet.
        self._put_back_others()
        for pb, fields in self.pose:
            for f, v in zip(_POSE_FIELDS, fields):
                setattr(pb, f, v)


def _file_poses(m, names, anim, frame):
    """{index in `m`: (pos, quat)} of the bones `names` on a frame of the file's `anim`, or at
    rest without one, each in the parent that `m` has for it."""
    file = m
    while isinstance(file, _EditedBones):
        file = file._m
    pose = (file.local_pose(anim, min(max(frame, 0), anim.numframes - 1))
            if anim is not None else [(list(b.pos), list(b.quat)) for b in file.bones])
    at, world = {b.name: k for k, b in enumerate(file.bones)}, file.world_matrices(pose)
    rest = mdl_mod.mat_from_quat_pos((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0))
    local = write_mod.local_from_world(m, [world[at[b.name]] if b.name in at else rest
                                           for b in m.bones])

    def parent_name(bones, k):
        return bones[bones[k].parent].name if bones[k].parent >= 0 else None
    return {i: pose[at[b.name]] if parent_name(m.bones, i) == parent_name(file.bones, at[b.name])
            else local[i] for i, b in enumerate(m.bones) if b.name in names}


def read_poses(context, arm_obj, m, frames, scale, anim=None, root_motion_in_keys=False,
               keep_missing=False, object_motion=False, movements=None, bmap=None):
    """Local (pos, quat) per bone per frame, inverting everything the importer applied.

    `pose.bones[].matrix` is object space, and the importer's rest_local_inv and
    matrix_local factors cancel down the chain, so it is exactly the world matrix the
    importer built -- no reconstruction from matrix_basis needed.

    `keep_missing` with `anim`: a bone of `m` the armature lacks keeps `anim`'s own pose.
    A bone the user kept in the file after deleting it keeps `anim`'s pose, or its rest
    where there is no `anim`. None where the user answered to leave the action out.
    `object_motion` adds the armature object's own motion since the first frame.
    `root_motion_in_keys` takes `movements`, else `anim`'s, back out of the poses.
    `bmap` is {bone of `m`: pose bone}, by default `bone_map`.
    """
    bmap = bone_map(m, arm_obj) if bmap is None else bmap
    missing = [b.name for b in m.bones if b.name not in bmap]
    kept = getattr(m, "deleted_bones_kept", ())
    refused = [n for n in missing if n not in kept]
    if refused and not (keep_missing and anim is not None):
        raise SceneRefused("armature has no bone %s" % listed(refused))
    pbs = [arm_obj.pose.bones[bmap[b.name]] if b.name in bmap else None for b in m.bones]
    scene = context.scene
    ad = arm_obj.animation_data
    name = ad.action.name if ad is not None and ad.action is not None else None
    frames, out, k, without_scale = list(frames), [], 0, False
    moved, to_start = mathutils.Matrix(), None
    carried = types.SimpleNamespace(movements=movements if movements is not None
                                    else anim.movements if anim is not None else [])
    while k < len(frames):
        f = frames[k]
        scene.frame_set(f)
        if object_motion:
            if to_start is None:
                to_start = arm_obj.matrix_world.inverted_safe()
            moved = _without_scale(to_start @ arm_obj.matrix_world)
        own = _file_poses(m, missing, anim, f - frames[0]) if missing else {}
        world = [_rows(moved @ pb.matrix if object_motion else pb.matrix, scale)
                 if pb is not None else None for pb in pbs]
        bad = unwritable_scale([pb for pb in pbs if pb is not None],
                               [w for pb, w in zip(pbs, world) if pb is not None], f,
                               without_scale)
        if bad:
            site, why = bad
            choices = [_leave_action_out_choice(name)]
            if site == "pose_bone_scaled":
                choices.insert(0, ("without_scale", "Write it without the scale",
                                   "Each bone keeps the position and rotation Blender shows, "
                                   "and the game draws the scaled bone at unit scale"))
            if ask(site, name, why, choices) == "leave":
                return None
            # Every frame is written unscaled, the ones before this included.
            out, k, without_scale = [], 0, True
            continue
        if without_scale:
            world = [_rows(moved @ _without_scale(pb.matrix), scale) if pb is not None else w
                     for pb, w in zip(pbs, world)]
        for i, (pos, quat) in own.items():
            parent = m.bones[i].parent
            on = world[parent] if parent >= 0 else _rows(moved, scale)
            turn = mdl_mod.mat_from_quat_pos(quat, pos)
            world[i] = mdl_mod.mat_mul(on, turn)
            if parent >= 0 and m.bones[i].flags & mdl_mod.BONE_ROTATION_FROM_ROOT:
                world[i] = [turn[r][0:3] + [world[i][r][3]] for r in range(3)]
        if root_motion_in_keys and carried.movements:
            off = mdl_mod.mat_inverse(mdl_mod.root_motion_matrix(carried, f - frames[0]))
            world = [mdl_mod.mat_mul(off, w) for w in world]
        local = write_mod.local_from_world(m, world)
        for i, pose in own.items():
            if not (object_motion and m.bones[i].parent < 0):
                local[i] = pose
        out.append(local)
        k += 1
    return write_mod.unwind_signs(out)


def to_file(local, scale):
    """(pos, quat) in the file's convention out of a parent-relative Blender matrix.

    The importer scales translation only, so the rotation comes back untouched and only the
    offset divides out. Blender orders a quaternion w first and the file x first.
    """
    t, q = local.to_translation(), local.to_quaternion()
    return (t.x / scale, t.y / scale, t.z / scale), (q.x, q.y, q.z, q.w)


def bone_flags(arm_obj, name):
    """`vtmb_bone_flags` as the importer stashed it, or None to keep the file's own.

    Verbatim, with none of `blender_scratch`'s zero-used-by-mask guard: there is a file
    value here and it is already what the engine accepts -- manbat's Dummy01 ships 0x0 --
    so forcing a bit in would edit a bone nobody asked to edit.
    """
    pb = arm_obj.pose.bones.get(name)
    f = pb.get("vtmb_bone_flags") if pb is not None else None
    return None if f is None else int(f)


def stashed_matrix(arm_obj, name, key):
    """The pose bone's `key` as a Matrix, or None where the importer stashed none."""
    pb = arm_obj.pose.bones.get(name)
    v = pb.get(key) if pb is not None else None
    if v is None or len(v) != 16:
        return None
    return mathutils.Matrix([tuple(v[i * 4:i * 4 + 4]) for i in range(4)])


def unit_rests(m, stamped=lambda b: None):
    """[the 3x4 model-space rest of each bone of `m`, file units], composed off unit
    quaternions. `stamped` gives the rest to take for a bone, or None for its record's."""
    out = []
    for b in m.bones:
        rows = stamped(b)
        if rows is None:
            norm = math.sqrt(sum(x * x for x in b.quat)) or 1.0
            rows = mdl_mod.mat_from_quat_pos(tuple(x / norm for x in b.quat), b.pos)
            if b.parent >= 0:
                rows = mdl_mod.mat_mul(out[b.parent], rows)
        out.append(rows)
    return out


def has_import_ends(arm_obj, name):
    """True when the bone's stored head and tail equal the importer's stash exactly. False
    where there is no stash."""
    pb = arm_obj.pose.bones.get(name)
    ends = pb.get("vtmb_rest_head_tail") if pb is not None else None
    db = arm_obj.data.bones[name]
    return ends is not None and list(ends) == list(db.head_local) + list(db.tail_local)


def is_rest_unedited(arm_obj, name):
    """True when the bone's stored head and tail equal the importer's stash exactly and its
    roll is within REST_EPS of it. False where any part of the rest stash is missing.

    Leaving Edit Mode copies head and tail bit for bit on a bone nobody edited, while
    `matrix_local`, derived from them again, moves by up to 8.5e-3 on a bone at the 1e-4 floor.
    """
    was = stashed_matrix(arm_obj, name, "vtmb_rest_matrix")
    db = arm_obj.data.bones[name]
    if (was is None or not has_import_ends(arm_obj, name)
            or "vtmb_rest_local" not in arm_obj.pose.bones[name]):
        return False
    axis = db.tail_local - db.head_local
    turn = (db.AxisRollFromMatrix(db.matrix_local.to_3x3(), axis=axis)[1]
            - db.AxisRollFromMatrix(was.to_3x3(), axis=axis)[1])
    return abs(math.remainder(turn, 2.0 * math.pi)) <= REST_EPS


def moved_from_file(m, b, pos, quat):
    """Did this bone leave the file's own record, allowing for what Blender cannot hold.

    Only for a bone the importer stashed no baseline for. The bounds are far coarser than
    an edit, so the answer is one-sided: a real edit under them is missed, silently.
    """
    tol = REST_POS_EPS + REST_POS_REL * max(abs(x) for x in b.pos)
    return not (all(abs(x - y) <= tol for x, y in zip(pos, b.pos))
                and all(abs(x - y) <= REST_QUAT_EPS for x, y in zip(quat, b.quat)))


def reparented(m, k, db, file_of, kept=()):
    """The file bone index Blender's parent names, or None where it agrees with the file.

    Raises where the edit cannot be written. The engine walks the bone array in order and
    builds each world matrix off its parent's, so a parent has to sit earlier than its
    child -- 0 of 61 925 bones over the 4445 shipped models break that -- and nothing here
    renumbers the array.

    A deletion is a reparent too, and reaches this in agreement rather than as an edit:
    `drop_missing_bones` rebinds the children in `d` and `_EditedBones` puts that chain
    back in `m` before the first reader runs. Blender hands the children of a bone
    `kept` names to its parent, so that parent agrees with the file too.
    """
    b = m.bones[k]
    name = db.parent.name if db.parent is not None else None
    now = -1 if name is None else file_of.get(name)
    if now is None:
        raise SceneRefused(
            "bone %r is parented to %r, which the file has no bone for -- parent it to "
            "one the file carries, or let the export add %r first"
            % (b.name, name, name))
    want = b.parent
    while want >= 0 and m.bones[want].name in kept:
        want = m.bones[want].parent
    if now == want:
        return None
    if now >= k:
        was = m.bones[b.parent].name if b.parent >= 0 else "nothing"
        ask("reparented", b.name,
            "bone %r was reparented from %s to %r. In the file's list of bones a parent must "
            "come first, and there %r is number %d and %r number %d, an order the export keeps"
            % (b.name, was, m.bones[now].name, m.bones[now].name, now, b.name, k),
            [("keep", "Keep the file's parent",
              "The bone keeps %s as its parent in the file and stands where the scene has it"
              % was)])
        return None
    return now


def read_bones(m, arm_obj, scale, blind=None):
    """{index: (pos, quat, flags, parent)} for the bones of `m` the armature actually moved.

    A bone still sitting on its imported pose is left out, so an unedited export keeps the
    file's bone values -- the same reason the mesh puts an unmoved vertex back with its file
    bytes rather than Blender's.

    `parent` is None on all but a reparented bone. The local matrix is taken against the
    chain the OUTPUT will have -- the file's where Blender agrees with it, Blender's where
    it does not -- so the record and the parent it names stay consistent with each other.

    `blind` is filled with the bones whose only baseline is the file's own record, where
    the comparison is one-sided -- see `moved_from_file`.

    A deletion or an edit anywhere above a bone has Blender derive its `matrix_local` again,
    which moves a short bone far from the origin past REST_EPS with nobody having edited it.
    So a bone that `is_rest_unedited` keeps its record while every bone above it is written at
    the rest the file gave it. Below one that is not, its record puts it back at that rest
    where Blender draws it turned from it by more than REST_EPS, 0.15 on a bone at the 1e-4
    floor 288 units out, and the bones below it then keep theirs. A bone whose parent is
    written turned that far from what Blender draws is taken against the written one.

    In the armature's own file, or a copy of it, a record can hold an edit of an earlier export
    that the scene no longer has. Such a bone gets the rest the import read back.
    """
    dbs = arm_obj.data.bones
    bmap = bone_map(m, arm_obj)
    kept = getattr(m, "deleted_bones_kept", ())
    added = getattr(m, "added", ())
    missing = [b.name for b in m.bones if b.name not in bmap and b.name not in kept]
    if missing:
        raise SceneRefused("armature has no bone %s" % listed(missing))
    file_of = {bmap[b.name]: k for k, b in enumerate(m.bones) if b.name in bmap}
    rest_of_kept = {}
    is_own = same_file(arm_obj.get("vtmb_source"), m.path) or is_own_copy(m)

    def stamped_file_rest(b):
        pb = arm_obj.pose.bones.get(bmap.get(b.name, ""))
        v = pb.get(FILE_REST_KEY) if pb is not None and b.name not in added else None
        return None if v is None else [list(v[i:i + 4]) for i in (0, 4, 8)]

    rests_now = unit_rests(m)
    rests_at_import = unit_rests(m, stamped_file_rest) if is_own else rests_now
    # {file bone index: its model-space rest, file units}, and the bones where the two agree.
    file_rest, written_rest, at_file_rest = {-1: None}, {-1: None}, {-1}

    def compose(above, pos, quat):
        own = mdl_mod.mat_from_quat_pos(quat, pos)
        return own if above is None else mdl_mod.mat_mul(above, own)

    def is_turned(a, b, eps=REST_EPS):
        return any(abs(a[i][j] - b[i][j]) > eps for i in range(3) for j in range(3))

    def is_apart(a, b):
        return any(abs(x - y) > REST_EPS for r, s in zip(a, b) for x, y in zip(r, s))

    def record_in(above, rows):
        """(pos, quat) that puts a bone at `rows` under a parent at `above`."""
        if above is not None:
            rows = mdl_mod.mat_mul(mdl_mod.mat_inverse(above), rows)
        return to_file(mathutils.Matrix(rows + [[0.0, 0.0, 0.0, 1.0]]), 1.0)

    def with_sign_of(b, quat):
        # A quaternion and its negation are one rotation, so the nearer sign wins or a bone
        # the importer flipped reads as moved.
        return tuple(-x for x in quat) if sum(x * y for x, y in zip(quat, b.quat)) < 0 else quat

    def was_drawn_turned(k):
        """Whether the import drew file bone `k` turned from the file's rest, past what the
        file's quaternions, unit to 4.4e-5, add up to down a chain. False with no stash."""
        was = (stashed_matrix(arm_obj, bmap[m.bones[k].name], "vtmb_rest_matrix")
               if k >= 0 and m.bones[k].name in bmap else None)
        return was is not None and is_turned(file_rest[k], _rows(was, scale), REST_QUAT_EPS)

    def rest(k):
        """Armature-space rest of file bone `k`, composed off the file's record where the
        armature no longer has the bone."""
        b = m.bones[k]
        if b.name in bmap:
            return dbs[bmap[b.name]].matrix_local
        if k not in rest_of_kept:
            q = mathutils.Quaternion((b.quat[3],) + tuple(b.quat[:3]))
            own = (mathutils.Matrix.Translation(mathutils.Vector(b.pos) * scale)
                   @ q.to_matrix().to_4x4())
            rest_of_kept[k] = own if b.parent < 0 else rest(b.parent) @ own
        return rest_of_kept[k]

    has_earlier_edit = any(map(is_apart, rests_now, rests_at_import))
    out = {}
    for k, b in enumerate(m.bones):
        file_rest[k] = compose(file_rest[b.parent], b.pos, b.quat)
        if has_earlier_edit:
            file_rest[k] = rests_at_import[k]
        if b.name not in bmap:
            written_rest[k] = compose(written_rest[b.parent], b.pos, b.quat)
            if b.parent in at_file_rest:
                at_file_rest.add(k)
            continue
        parent = reparented(m, k, dbs[bmap[b.name]], file_of, kept)
        pk = b.parent if parent is None else parent
        now = local = dbs[bmap[b.name]].matrix_local
        if pk >= 0:
            local = rest(pk).inverted() @ now
        pos, quat = to_file(local, scale)
        above = written_rest[pk]
        parent_turned = pk >= 0 and is_turned(above, _rows(rest(pk), scale))
        if parent_turned:
            pos, quat = record_in(above, _rows(now, scale))
        quat = with_sign_of(b, quat)
        flags = bone_flags(arm_obj, bmap[b.name])
        # The stashed baseline is against the parent's import-time matrix_local, which a
        # kept bone no longer has, and its composed rest misses it by float32 storage loss.
        base = (stashed_matrix(arm_obj, bmap[b.name], "vtmb_rest_local")
                if pk < 0 or m.bones[pk].name in bmap else None)
        unedited = b.name not in added and is_rest_unedited(arm_obj, bmap[b.name])
        if b.name in added:
            # `add_surplus_bones` took the record against the parent Blender shows.
            moved = parent_turned
        elif parent is None and pk in at_file_rest and unedited:
            moved = False
        elif base is None:
            moved = moved_from_file(m, b, pos, quat)
            if (blind is not None and not moved
                    and (pos != tuple(b.pos) or quat != tuple(b.quat))):
                blind.append(b.name)
        else:
            # An edited parent is written as Blender draws it. Where the import had drawn it
            # turned, the file's record of a bone that moved with it no longer fits.
            moved = (any(abs(local[i][j] - base[i][j]) > REST_EPS
                         for i in range(4) for j in range(4))
                     or pk not in at_file_rest and not parent_turned and was_drawn_turned(pk)
                     and is_turned(compose(above, b.pos, b.quat), _rows(now, scale)))
        if has_earlier_edit and not moved and parent is None and b.name not in added:
            old, new = (compose(None, *record_in(rests[pk] if pk >= 0 else None, rests[k]))
                        for rests in (rests_now, rests_at_import))
            if is_apart(old, new):
                moved = True
                pos, quat = record_in(rests_at_import[pk] if pk >= 0 else None,
                                      rests_at_import[k])
                quat = with_sign_of(b, quat)
        if not moved and parent is None:
            # Blender's own pos and quat are the file's to within the bound above, and
            # writing them for new flags alone hands `rebase_carried` a bone that reads as
            # moved under its exact `!=`, which re-quantises every animation in the file for
            # storage noise. A reparent keeps Blender's, since the two parents give genuinely
            # different parent-relative binds.
            pos, quat = b.pos, b.quat
            if pk in at_file_rest:
                at_file_rest.add(k)
        elif unedited:
            at_file_rest.add(k)
            if is_turned(file_rest[k], _rows(now, scale)):
                pos, quat = record_in(above, file_rest[k])
                quat = with_sign_of(b, quat)
        written_rest[k] = compose(above, pos, quat)
        if moved or parent is not None or (flags is not None and flags != b.flags):
            out[k] = (pos, quat, flags, parent)
    return out


def surplus_bones(m, arm_obj):
    """Bones the armature has that the file does not, in armature order.

    The export dialog's prediction, called before anything is written, where it is the list
    of bones the export is about to add. The export path itself has no use for it:
    `add_surplus_bones` places every one of them or raises naming the ones it could not, so
    asked afterwards this answers [] whatever happened. What the export reports is
    `add_surplus_bones`' own list of what it placed.
    """
    have = set(bone_map(m, arm_obj).values())
    return [b.name for b in arm_obj.data.bones if b.name not in have]


class _EditedBones(object):
    """`m` with the bone list an add or a removal left behind.

    Either changes the file's bone list and nothing else a reader takes off `m`: geometry,
    materials and animations are all still the donor's. So the bone list is substituted and
    every other attribute delegates. `mdl_build._skeleton` is already what hands that same
    list to `mdl_write`, and `blender_scratch` already passes it where an `Mdl` is expected.
    """

    def __init__(self, m, d, deleted_bones_kept=(), deleted_names=None, deleted_unnamed=None,
                 added_names=None):
        """`deleted_names` and `deleted_unnamed` are what `deleted_bone_names` answers, and
        `added_names` {the name `add_surplus_bones` gave a bone in `d`: the armature's}."""
        self._m = m
        self.added_names = added_names or getattr(m, "added_names", {})
        self.deleted_names = (getattr(m, "deleted_names", {}) if deleted_names is None
                              else deleted_names)
        self.deleted_unnamed = (getattr(m, "deleted_unnamed", ()) if deleted_unnamed is None
                                else deleted_unnamed)
        self.bones = build_mod._skeleton(d).bones
        self.deleted_bones_kept = (set(getattr(m, "deleted_bones_kept", ()))
                                   | set(deleted_bones_kept))
        # {removed bone: its parent}, both file names, carried across a second wrap, and
        # {removed bone: its rest in that parent, a 3x4}.
        have = {b.name for b in self.bones}
        self.added = set(getattr(m, "added", ())) | (have - {b.name for b in m.bones})
        self.gone = dict(getattr(m, "gone", {}))
        self.gone_rests = dict(getattr(m, "gone_rests", {}))
        for b in m.bones:
            if b.name not in have:
                self.gone[b.name] = m.bones[b.parent].name if b.parent >= 0 else None
                self.gone_rests[b.name] = mdl_mod.mat_from_quat_pos(b.quat, b.pos)

    def __getattr__(self, name):
        return getattr(self._m, name)


class _ReparentedBones(_EditedBones):
    """`m` with the bones of `parents`, {bone index: its new parent or -1}, on that parent."""

    def __init__(self, m, parents):
        self._m = m
        self.bones = [copy.copy(b) for b in m.bones]
        for k, parent in parents.items():
            self.bones[k].parent = parent


def drop_missing_bones(d, m, arm_obj):
    """Take out of `d` every bone the armature no longer has, highest index first.

    Blender performed the deletion and this is the file catching up, so nothing here decides
    what a removal means -- `read_bones` takes each survivor's rest matrix against the file's
    reparented chain afterwards, which is Blender's own geometry.

    Descending, because an index is stated against the file as it was and `remove_bone`
    renumbers everything above the bone it takes and nothing below. A record that stops the
    removal asks, and Keep leaves the bone in the file. Returns (the removals, the names
    of the bones kept). A removal's `grown` names each hitbox of its bone that takes more
    room in the bone it passed to, `(name, times the volume)`.
    """
    gone = [k for k, b in enumerate(m.bones) if b.name not in bone_map(m, arm_obj)]
    out, kept = [], []
    for k in reversed(gone):
        stop = build_mod.bone_removal_stop(d, k)
        if stop is not None:
            ask(stop[0], m.bones[k].name,
                "bone %r was deleted in the scene, but %s"
                % (m.bones[k].name, stop[1]),
                [("keep", "Keep the bone in the file",
                  "The file still holds bone %r with its records as the donor had them, so "
                  "its deletion is not written, and the rest is written as the scene has it"
                  % m.bones[k].name)])
            kept.append(m.bones[k].name)
            continue
        name, kids, num_reweighted, num_alone, rebound = build_mod.remove_bone(d, k)
        out.append({"name": name, "children": kids, "num_reweighted": num_reweighted,
                    "num_alone": num_alone, "rebound": rebound,
                    "is_root": m.bones[k].parent < 0})
    out.reverse()
    grown = {}
    for s in d.hitboxsets:
        for j, x in enumerate(s.kids):
            if "box" in x.extra:
                _m, lo, hi, first = x.extra["box"]
                v = struct.unpack_from("<i6f", x.raw, 0x04)
                times = (math.prod(b - a for a, b in zip(v[1:4], v[4:7]))
                         / (math.prod(b - a for a, b in zip(lo, hi)) or 1.0))
                if times > 1.001:
                    grown.setdefault(first, []).append(
                        ("%s%d of set %r" % (mdl_mod.hitgroup_name(v[0]), j, s.name), times))
    for row in out:
        row["grown"] = grown.get(row["name"], [])
    return out, kept


def add_surplus_bones(d, m, arm_obj, scale):
    """Append every armature bone the file does not have, parents before children.

    The mirror of `drop_missing_bones`: Blender put the bone there and this is the file
    catching up. `add_bone` appends, so nothing already in the file renumbers -- what it
    must not do is emit a child ahead of its parent, because the engine walks the array
    once in order and a child read first composes against a world matrix that has not been
    computed. Armature order is neither hierarchy order nor stable, so a bone waits until
    its parent has an index.

    The rest transform is taken the way `read_bones` takes it, parent-local off Blender's
    own `matrix_local`, so a bone whose parent is also new is placed against the parent
    Blender shows rather than against anything the file holds.

    A new bone has no `vtmb_bone_flags` to read, so it takes `BONE_USED` -- 62439 of 62702
    corpus bones carry that bit, and a bone carrying no bit of the 0xfffc mask gets no bone
    matrix, so anything skinned to it draws nothing.

    One called what a renamed bone is still called in the file gets another name in `d`, which
    `renamed_bones` sets right with the rest. Its row has it as `name_in_file`.
    """
    dbs = arm_obj.data.bones
    have = bone_map(m, arm_obj)
    index = {}
    for k, b in enumerate(m.bones):
        arm_name = have.get(b.name)
        if arm_name is not None:
            index[arm_name] = k
    todo, out = [b for b in dbs if b.name not in index], []
    while todo:
        left = []
        for db in todo:
            par = db.parent
            if par is not None and par.name not in index:
                left.append(db)
                continue
            local = db.matrix_local
            if par is not None:
                local = par.matrix_local.inverted() @ local
            pos, quat = to_file(local, scale)
            flags = bone_flags(arm_obj, db.name)
            name_in_file = db.name
            while name_in_file in have or name_in_file != db.name and name_in_file in dbs:
                name_in_file += "+"
            i = build_mod.add_bone(d, name_in_file,
                                   index[par.name] if par is not None else -1,
                                   pos, quat,
                                   build_mod.BONE_USED if flags is None else flags,
                                   d.surfaceprop)
            index[db.name] = i
            out.append({"name": db.name, "name_in_file": name_in_file, "index": i,
                        "parent": par.name if par is not None else None})
        if len(left) == len(todo):
            # Blender cannot hold a parent cycle, so this is a reader that stopped
            # agreeing with `data.bones` rather than a scene the user can build.
            raise SceneRefused("cannot place %s: no bone of it has a parent that resolves"
                               % listed(sorted(b.name for b in left)))
        todo = left
    return out


def _is_model_owner(obj, m, source):
    """Whether the mesh `obj` can hold a model of `source` on this export: it belongs to
    `m.exported_armature`, which came from `source` or wrote it as a copy. Where the caller
    named no armature, any that came from `source` will do, and so does none."""
    arm = getattr(m, "exported_armature", None)
    if arm is None:
        return obj.parent is None or same_file(obj.parent.get("vtmb_source"), source)
    from . import blender_panel
    return (blender_panel.owning_armature(obj) == arm
            and (same_file(arm.get("vtmb_source"), source) or is_own_copy(m)))


def _model_index(obj, m):
    """The flat index of the model of `m` that the mesh `obj` says it holds, or None."""
    row = None
    if not _written_copy and IN_COPIES_KEY in obj and is_own_copy(m):
        row = obj[IN_COPIES_KEY].get(_copy_name(m))
    got = None if row is None else row["set"].get("vtmb_index")
    return obj.get("vtmb_index") if got is None else got


def _model_claims(m, source):
    """{(bodypart index, model index): [objects]} -- every scene mesh saying it is that one.

    The importer stamps `vtmb_bodypart`/`vtmb_model` on each object and `vtmb_source` on
    the armature it parents them to, so the file is identified through the armature rather
    than by object name, which the user is free to change. The index on a mesh of another
    import counts in that import's file, so it says something here only where that is this
    very file and no mesh of the armature's own import has the index.
    """
    flat, arm_obj = mesh_mod.models_of(m), getattr(m, "exported_armature", None)
    out, others = {}, {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not _is_model_owner(obj, m, source):
            continue
        gi = _model_index(obj, m)
        if gi is not None and 0 <= gi < len(flat):
            is_other = arm_obj is not None and is_of_other_import(obj, arm_obj)
            (others if is_other else out).setdefault(tuple(flat[gi][:2]), []).append(obj)
    digest = mdl_digest(m.d) if others.keys() - out.keys() else None
    for key in others.keys() - out.keys():
        same = [obj for obj in others[key] if obj.get(DIGEST_KEY) == digest]
        if len(same) == 1:
            out[key] = same
    return out


def _is_ownerless(obj, arm_obj):
    """Whether `obj` is in the scene of `arm_obj` and under no armature, and no import made it
    for another one."""
    from . import blender_panel
    return (bool(set(arm_obj.users_scene) & set(obj.users_scene))
            and blender_panel.owning_armature(obj) is None
            and not is_of_other_import(obj, arm_obj))


def ownerless_models(m):
    """The meshes in the armature's scene that an import of this very file made, or that were
    separated from one, and that are under no armature now. By name."""
    num_models, digest = len(mesh_mod.models_of(m)), mdl_digest(m.d)
    out = []
    for obj in bpy.data.objects:
        gi = obj.get("vtmb_index") if obj.type == "MESH" else None
        if (gi is not None and 0 <= gi < num_models and obj.get(DIGEST_KEY) == digest
                and _is_ownerless(obj, m.exported_armature)):
            out.append(obj.name)
    return sorted(out)


def ownerless_meshes(arm_obj, mesh_objs):
    """`ownerless_models` with no file to read: the meshes that the import of `arm_obj` made, or
    that were separated from one, and that are under no armature now. By name."""
    from . import blender_import
    digests = {o.get(DIGEST_KEY) for o in mesh_objs} - {None}
    out = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.get("vtmb_index") is None:
            continue
        # An older addon version gave no import id, so there the digest of its file tells.
        has_ids = None not in (obj.get(blender_import.IMPORT), arm_obj.get(blender_import.IMPORT))
        if (has_ids or obj.get(DIGEST_KEY) in digests) and _is_ownerless(obj, arm_obj):
            out.append(obj.name)
    return sorted(out)


def _one_model(objs):
    """The object that owns the model, or None where nothing in the scene decides.

    `_one_claimant` for meshes: Shift+D copies the stamps and renames the mesh datablock,
    so the original is the one whose datablock is still called what `vtmb_model_label`
    says -- the comparison `renamed_models` already makes. Alt+D shares the datablock, so
    both objects match it and neither wins, unless the user picked one in the box.
    """
    if len(objs) == 1:
        return objs[0]
    own = [o for o in objs if o.data.get("vtmb_model_label") == _scene_mesh(o).name]
    if len(own) == 1:
        return own[0]
    picked = [o for o in objs if o.as_pointer() in picked_model_objects]
    return picked[0] if len(picked) == 1 else None


def _shared_model_text(label, names):
    """Why nothing in the scene says which of the objects `names` holds the model `label`, and
    what does."""
    objs = [bpy.data.objects[n] for n in names]
    own = next((str(o.data["vtmb_model_label"]) for o in objs
                if o.data.get("vtmb_model_label") is not None), label)
    linked = [o for o in objs if any(o != x and _scene_mesh(o) == _scene_mesh(x) for x in objs)]
    if not linked:
        return ("%s are copies of one imported object, model %r of the file, which holds one "
                "mesh per model. The export tells the original by the name of its mesh, %r, "
                "which none of them has now. Give the one to write that name (the field at the "
                "top of its Data properties), or delete the others"
                % (listed(map(repr, names)), label, own))
    return ("%s share one mesh, as an Alt+D copy does with its original, so each would be "
            "written as model %r of the file, which holds one mesh per model. Delete the copy, "
            "or select it and use Object > Relations > Make Single User > Object & Data%s, "
            "which makes it a model of its own"
            % (listed(repr(o.name) for o in linked), label,
               "" if _scene_mesh(linked[0]).name == own else
               " and give the mesh of the other the name %r (the field at the top of its Data "
               "properties)" % own))


def pick_model_claimants(m, source):
    """Asks which object writes each model that several objects claim, where nothing tells the
    one the import made, and records the pick for the running export. The operator calls it
    before listing the meshes to place, so the picked object's Object-mode move is written."""
    for label, names in duplicate_models(m, source)[1]:
        got = ask("objects_claim_one_model", label, _shared_model_text(label, names),
                  [(n, "Write %s" % n,
                    "%s is written as model %r, %s left out of the file, and the rest as "
                    "the scene has it" % (n, label, listed(x for x in names if x != n)
                                          + (" is" if len(names) == 2 else " are")))
                   for n in names[:3]])
        picked_model_objects.add(bpy.data.objects[got].as_pointer())


def duplicate_models(m, source):
    """(copies, models no one object owns), out of the objects claiming one.

    A copy never writes the model it claims. `new_model_objects` appends one parented to
    the armature as a model of its own; any other reaches the file nowhere.
    """
    dups, clash = [], []
    for key, objs in sorted(_model_claims(m, source).items()):
        if len(objs) < 2:
            continue
        label = m.bodyparts[key[0]].models[key[1]].name
        got = _one_model(objs)
        names = sorted(o.name for o in objs)
        if got is None:
            clash.append((label, names))
        else:
            dups += [(n, label) for n in names if n != got.name]
    return dups, clash


def mesh_objects(m, source):
    """{(bodypart index, model index): object} for the scene meshes belonging to `m`.

    A model more than one object claims is left out rather than settled by `bpy.data`
    order: `duplicate_models` is what names it and `export_actions` asks about it. This
    does not raise, the export dialog drawing through it (`__init__._mesh_status`). An
    object the running export ignores for its stale stamps, or leaves out for having no
    faces, is left out too.
    """
    out = {}
    for key, objs in _model_claims(m, source).items():
        obj = _one_model(objs)
        if (obj is not None and obj.as_pointer() not in _ignored_stale_objects
                and obj.as_pointer() not in _faceless_objects_left_out):
            out[key] = obj
    return out


def _file_digest(m):
    if getattr(m, "sha256", None) is None:
        m.sha256 = mdl_digest(m.d)
    return m.sha256


def _copy_name(m):
    """What a copy is called on the scene, an ID property's key holding 63 bytes."""
    return _file_digest(m)[:16]


def is_own_copy(m):
    """Whether `m`, at another path than the file `m.exported_armature` came from, is a copy an
    export wrote from that armature or that very file."""
    arm = getattr(m, "exported_armature", None)
    if arm is None or same_file(arm.get("vtmb_source"), m.path):
        return False
    digest = _file_digest(m)
    return _copy_name(m) in (arm.get(COPIES_KEY) or ()) or any(
        o.type == "MESH" and o.get(DIGEST_KEY) == digest and not is_of_other_import(o, arm)
        for o in arm.children_recursive)


def is_own_file_or_copy(m, arm_obj):
    """Whether `m`, a `read_donor`, is the file the armature came from or a copy of it."""
    return same_file(arm_obj.get("vtmb_source"), m.path) or is_own_copy(m)


def read_donor(source, arm_obj):
    """The `Mdl` at `source` for an export of `arm_obj`. A copy it wrote says which bones that
    export took out, since the scene still has their groups and empties."""
    m = mdl_mod.Mdl(source)
    m.exported_armature = arm_obj
    if is_own_copy(m):
        row = _plain((arm_obj.get(COPIES_KEY) or {}).get(_copy_name(m)) or {})
        gone = row.get("gone_bones") or {}
        gone = {name: x for name, x in gone.items() if name not in arm_obj.data.bones}
        m.gone = {name: x["to"] for name, x in gone.items()}
        m.gone_rests = {name: [x["at"][i:i + 4] for i in (0, 4, 8)] for name, x in gone.items()}
    return m


def stamp_copy_bones(d, m, arm_obj, data):
    """What finds the scene's bones again in `data`, a file written while the stamps still
    describe another one. `m` is the donor, or None."""
    imported = {} if m is None else imported_bone_names(m, arm_obj)
    claims, names = _stash_claims(arm_obj), []
    for bone in d.bones:
        pb = arm_obj.pose.bones.get(bone.name)
        # A deleted bone kept in the file has the donor's name.
        was = str(imported.get(bone.name) or "" if pb is None
                  else pb.get("vtmb_bone_name") or "")
        if was in ("", bone.name) or (
                pb is not None and _one_claimant(was, claims[was]) != bone.name):
            continue
        names += [bone.name, was]
        if pb is not None:
            pb[COPY_BONE_NAMES_KEY] = sorted(
                {bone.name, *map(str, pb.get(COPY_BONE_NAMES_KEY) or ())})
    if names:
        _stamp_names_in_copy(arm_obj, COPY_BONES_KEY, data, names)


def _animations_row(m):
    """The row of `COPY_ANIMS_KEY` for `m`, else None. One is made for a copy of the armature's
    file that no export wrote, a backup of it."""
    arm_obj = getattr(m, "exported_armature", None)
    if arm_obj is None:
        return None
    row, own = _row_of_copy(m, arm_obj, COPY_ANIMS_KEY), arm_obj.get("vtmb_source")
    if row is not None or not own or same_file(own, m.path):
        return row
    try:
        st = os.stat(own)
        key = m.d, own, st.st_mtime_ns
        if st.st_size != len(m.d):
            return None
        if getattr(m, "compared_with_own_file", ((None,),))[0] != key:
            with open(own, "rb") as f:
                m.compared_with_own_file = key, f.read() == m.d
    except OSError:
        return None
    return {"names": [a.name for a in m.anims]} if m.compared_with_own_file[1] else None


def replaced_own_file(arm_obj, dest):
    """The armature's own file as it is before an export to `dest` replaces it, else None."""
    if not same_file(arm_obj.get("vtmb_source"), dest):
        return None
    try:
        return mdl_mod.Mdl(dest)
    except (OSError, mdl_mod.UnreadableFile):
        return None


def stamp_replaced_anims(arm_obj, replaced, data):
    """What finds the scene's animations again in a backup of `replaced`, the
    `replaced_own_file`, once `data` is written in its place."""
    if (replaced is not None and replaced.d != data
            and _row_of_copy(replaced, arm_obj, COPY_ANIMS_KEY) is None):
        stamp_copy_anims(arm_obj, replaced.d, [a.name for a in replaced.anims], {})


def stamped_anim_names(m):
    """The name the scene's stamps have for each animation of `m`, "" for one added since the
    import. None for the armature's own file, and one that is no version of it."""
    row = _animations_row(m)
    return None if row is None else [str(x) for x in row["names"]]


def imported_anim_names(m):
    """`stamped_anim_names`, with `m`'s own name for an animation that has none there or whose
    name an added one has taken."""
    now, was = [a.name for a in m.anims], stamped_anim_names(m)
    if was is None:
        return now
    added = {n for n, w in zip(now, was) if not w}
    return [w if w and w not in added else n for n, w in zip(now, was)]


def added_slots(m):
    """{action: the index in `m` of the animation that an export added for it}. None where
    `stamped_anim_names` is None."""
    row = _animations_row(m)
    return None if row is None else {
        x["action"]: int(x["anim"]) for x in row.get("added") or () if x.get("action")}


def stamp_copy_anims(arm_obj, data, names, actions):
    """What finds the scene's animations again in `data`, a copy of the armature's file, where
    `actions` has the action of each animation by index."""
    added = [{"anim": i, "action": actions[i]} for i, name in enumerate(names)
             if not name and i in actions]
    _stamp_names_in_copy(arm_obj, COPY_ANIMS_KEY, data, names,
                         **({"added": added} if added else {}))


def rename_anims_in_copies(arm_obj, renamed):
    """Follow an in-place export. `renamed` is {a stamp's name before it: the names after it of
    the animations that had that one, in the file's order}."""
    copies = [row.to_dict() for row in arm_obj.get(COPY_ANIMS_KEY) or ()]
    if copies and renamed:
        for row in copies:
            names = [str(was) for was in row["names"]]
            now = {was: iter(to) for was, to in renamed.items() if names.count(was) == len(to)}
            row["names"] = [next(now[was]) if was in now else was for was in names]
        arm_obj[COPY_ANIMS_KEY] = copies


def name_in_own_file(arm_obj, act):
    """The name of the action's animation in the armature's own file, or None where it has none
    that an import or an export stamped."""
    if same_file(act.get("vtmb_source"), arm_obj.get("vtmb_source")):
        return act.get("vtmb_anim_name")
    return next((x["anim"] for x in arm_obj.get(OTHER_FILES_ANIMS_KEY) or ()
                 if x.get("action") == act), None)


def own_field(arm_obj, act, key):
    """The row of `OWN_FIELDS_KEY` for the action's property `key`, or None. Something else can
    have set the property since, and the row counts no more then."""
    return next((x for x in arm_obj.get(OWN_FIELDS_KEY) or ()
                 if x.get("action") == act and x["key"] == key
                 and x.get("held") == act.get(key)), None)


def action_field(arm_obj, act, key):
    """The Activity or flags `act` gives its sequence on `arm_obj`, or None where it has none."""
    row = own_field(arm_obj, act, key)
    return act.get(key) if row is None else row.get("value")


def set_action_field(arm_obj, act, key, value, others):
    """Set the Activity or flags `act` gives its sequence on `arm_obj`, and on every other
    armature but `others`, which keep what they have. A `value` of None leaves it none."""
    was = {o: action_field(o, act, key) for o in others}
    if value is not None:
        act[key] = value
    elif key in act:
        del act[key]
    for o in bpy.data.objects:
        if o not in was and not o.get(OWN_FIELDS_KEY):
            continue
        rows = [x.to_dict() for x in o.get(OWN_FIELDS_KEY) or ()
                if x.get("action") != act or x["key"] != key]
        if o in was:
            rows.append({"action": act, "key": key, **{
                k: x for k, x in (("held", value), ("value", was[o])) if x is not None}})
        o.pop(OWN_FIELDS_KEY, None)
        if rows:
            o[OWN_FIELDS_KEY] = rows


def has_sequence_removed(arm_obj, act):
    """Whether Remove sequence took the action's last sequence, so that no export gives it one."""
    return any(x.get("action") == act for x in arm_obj.get(NO_SEQUENCE_KEY) or ())


def set_sequence_removed(arm_obj, acts, is_removed):
    """Sets what `has_sequence_removed` returns for each of `acts`."""
    rows = [{"action": x["action"]} for x in arm_obj.get(NO_SEQUENCE_KEY) or ()
            if x.get("action") and x["action"] not in acts]
    rows += [{"action": act} for act in acts if is_removed]
    arm_obj.pop(NO_SEQUENCE_KEY, None)
    if rows:
        arm_obj[NO_SEQUENCE_KEY] = rows


def stash_sequences(arm_obj, m, srcs, left=()):
    """Sets the scene's list of sequences to those of `m`, the armature's own file as just
    written, then `left`, the entries of the old list that it lacks. `srcs` has the "src" of
    the entry that each sequence of `m` was written from, or "". None where nothing of the old
    list counts any more, as at an import."""
    from . import blender_import
    stash = blender_import.sequence_stash(m)
    if srcs is None:
        for key in (COPY_SEQS_KEY, "vtmb_seqs_removed", NO_SEQUENCE_KEY, SRCS_OF_NEW_KEY):
            arm_obj.pop(key, None)
    else:
        was = {str(s.get("src")): s.get("src") for s in arm_obj.get("vtmb_sequences") or ()}
        for s, src in zip(stash, srcs):
            s["src"] = was[src] if src in was else src or new_sequence_src()
        _set_srcs_of_new_sequences(arm_obj, {
            act: src for act, src in srcs_of_new_sequences(arm_obj).items() if src not in srcs})
    arm_obj["vtmb_sequences"] = stash + [{**s, "new": 1} for s in left]
    stamp_file_sequences(arm_obj, m.d, [str(s["src"]) for s in stash], [s.label for s in m.seqs])


def stamp_file_sequences(arm_obj, data, srcs, labels):
    """Record the sequences of the armature's own file, `data`, for `match_sequences` and
    `is_removal_pending`."""
    arm_obj[FILE_SEQS_KEY] = dict(zip(srcs, labels))
    _stamp_names_in_copy(arm_obj, COPY_SEQS_KEY, data, srcs)
    removals = [{"label": label, "src": src} for label, src in seq_tombstones(arm_obj)
                if src is not None]
    arm_obj.pop("vtmb_seqs_removed", None)
    if removals:
        arm_obj["vtmb_seqs_removed"] = removals


def new_sequence_src():
    """The `src` of a sequence that no import made."""
    return uuid.uuid4().hex


def srcs_of_new_sequences(arm_obj):
    """`SRCS_OF_NEW_KEY` as {action: src}."""
    return {x["action"]: str(x["src"]) for x in arm_obj.get(SRCS_OF_NEW_KEY) or ()
            if x.get("action")}


def _set_srcs_of_new_sequences(arm_obj, srcs):
    arm_obj.pop(SRCS_OF_NEW_KEY, None)
    if srcs:
        arm_obj[SRCS_OF_NEW_KEY] = [{"action": act, "src": src} for act, src in srcs.items()]


def src_of_new_sequence(arm_obj, act, src=None):
    """The `src` of the sequence that an export makes for `act`, the same at each export: `src`
    where it has none so far."""
    srcs = srcs_of_new_sequences(arm_obj)
    if act not in srcs:
        srcs[act] = src or new_sequence_src()
        _set_srcs_of_new_sequences(arm_obj, srcs)
    return srcs[act]


def take_src_of_new_sequence(arm_obj, act):
    """The `src` for the entry that the list now gets for `act`."""
    srcs = srcs_of_new_sequences(arm_obj)
    src = srcs.pop(act, None)
    _set_srcs_of_new_sequences(arm_obj, srcs)
    return src or new_sequence_src()


def stamp_added_sequences(arm_obj):
    """Give each added entry of the scene's list its `src`, which an older version of the addon
    left out."""
    for s in arm_obj.get("vtmb_sequences") or ():
        if s.get("new") and s.get("src") is None:
            s["src"] = new_sequence_src()


def file_sequence_labels(arm_obj):
    """`FILE_SEQS_KEY` as {src: label}, from either form."""
    labels = arm_obj.get(FILE_SEQS_KEY) or ()
    return {str(src): str(label) for src, label in (
        labels.items() if hasattr(labels, "items") else enumerate(labels))}


def imported_anims_written(arm_obj, written):
    """{the stamp's (name, index) of an animation of the armature's file: its index in the file
    written} from the (action, index) pairs an export wrote, copies of an action left out."""
    acts = {}
    for act, a in written:
        if (act.get("vtmb_anim_name") is not None
                and same_file(act.get("vtmb_source"), arm_obj.get("vtmb_source"))):
            was = str(act["vtmb_anim_name"]), int(act.get("vtmb_anim_index", -1))
            acts.setdefault(was, {})[act] = a
    return {was: by_act[first_of_copies(by_act, was[0])] for was, by_act in acts.items()}


def _plain(value):
    """An ID property's value with nothing in it that still points into the ID."""
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    elif hasattr(value, "to_list"):
        value = value.to_list()
    if isinstance(value, dict):
        return {k: _plain(x) for k, x in value.items()}
    return [_plain(x) for x in value] if isinstance(value, (list, tuple)) else value


# What an export stamps on the armature beside the meshes, and what the user can edit of all it
# stamps. A copy's value of the latter counts only while the scene's is as it was then.
_STAMPS_OF_ARMATURE = ("vtmb_skin_table", "vtmb_skin_refs", "vtmb_skin_materials",
                       "vtmb_skin_textures", "vtmb_bodyparts", "vtmb_phy_solids",
                       "vtmb_written_without_donor", "vtmb_file_includes")
_EDITABLE_STAMPS = frozenset(_STAMPS_OF_ARMATURE[:-2] + (
    "vtmb_bodypart", "vtmb_cloth", "vtmb_eyeball_iris", "vtmb_eyeball_glint",
    "vtmb_eyeball_lidflexes", "vtmb_eyeball_uppertarget", "vtmb_eyeball_lowertarget",
    "vtmb_phy_left_out", "vtmb_phy_piece"))
# Lists that belong together, so a copy's and the scene's are merged by shape key.
_FLEX_STAMPS = ("vtmb_flex_names", "vtmb_flex_descs", "vtmb_flex_targets", "vtmb_flex_authored",
                "vtmb_flex_authored_checksums", "vtmb_flex_key_order")
# {attribute type: (its `foreach_get` field, array type, numbers per element)}
_ATTRIBUTE_FIELDS = {"INT": ("value", "i", 1), "FLOAT": ("value", "f", 1),
                     "BOOLEAN": ("value", "b", 1), "INT16_2D": ("value", "h", 2),
                     "FLOAT2": ("vector", "f", 2), "FLOAT_VECTOR": ("vector", "f", 3),
                     "FLOAT_COLOR": ("color", "f", 4)}


def _stamped_objects(arm_obj):
    """The objects whose stamps an export of `arm_obj` can write or read."""
    from . import blender_panel
    below = set(arm_obj.children_recursive)
    return [o for o in bpy.data.objects if o.library is None and o != arm_obj
            and (o.type == "MESH" or any(k.startswith("vtmb_") for k in o.keys()))
            and (o in below or blender_panel.owning_armature(o) == arm_obj
                 or _is_ownerless(o, arm_obj))]


def _stamped_meshes(objs):
    return {_scene_mesh(o) for o in objs if o.type == "MESH" and o.data.library is None}


def _read_attribute(att):
    field, code, width = _ATTRIBUTE_FIELDS[att.data_type]
    values = array.array(code, [0]) * (width * len(att.data))
    att.data.foreach_get(field, values)
    return att.data_type, att.domain, values


def _write_attribute(me, name, stamp):
    data_type, domain, values = stamp
    att = me.attributes.get(name)
    if att is not None and (att.data_type, att.domain) != (data_type, domain):
        me.attributes.remove(att)
        att = None
    if att is None:
        att = me.attributes.new(name, data_type, domain)
    att.data.foreach_set(_ATTRIBUTE_FIELDS[data_type][0], values)


def _stamps(arm_obj, objs):
    """({ID: {key: value}}, {mesh: {attribute: `_read_attribute`'s}}) of every stamp that a copy
    can have otherwise. The lid drivers read an eyeball's radius key, which every export sets to
    the sphere's size."""
    meshes = _stamped_meshes(objs)
    props = {arm_obj: {k: _plain(arm_obj[k]) for k in _STAMPS_OF_ARMATURE if k in arm_obj}}
    for x in (*objs, *meshes):
        props[x] = {k: _plain(x[k]) for k in x.keys()
                    if k.startswith("vtmb_") and k not in (IN_COPIES_KEY, "vtmb_eyeball_radius")}
    return props, {me: {att.name: _read_attribute(att) for att in me.attributes
                        if att.name.startswith("vtmb_") and "@" not in att.name
                        and att.name != BOX_OFF_ATTR
                        and att.data_type in _ATTRIBUTE_FIELDS} for me in meshes}


def _put_stamps_back(arm_obj, objs, before):
    now = _stamps(arm_obj, objs)
    for x, was in before[0].items():
        for k in now[0][x].keys() - was.keys():
            del x[k]
        for k, value in was.items():
            if k not in now[0][x] or now[0][x][k] != value:
                x[k] = value
    for me, was in before[1].items():
        for k in now[1][me].keys() - was.keys():
            me.attributes.remove(me.attributes[k])
        for k, stamp in was.items():
            if now[1][me].get(k) != stamp:
                _write_attribute(me, k, stamp)


def _keep_stamps_of_copy(arm_obj, before, after, name, written):
    """Keeps what `after` has otherwise than `before`, both `_stamps`', under the copy's `name`.
    `written` is `_export_actions`' entry in `_written_copy`."""
    rows = {}
    for x, now in after[0].items():
        was = before[0][x]
        now.pop(CLOTH_RECORDS_KEY, None)
        changed = {k: v for k, v in now.items() if k not in was or was[k] != v}
        gone = [k for k in was if k not in now and k != CLOTH_RECORDS_KEY]
        rows[x] = {"set": changed, "gone": gone,
                   "was": {k: was[k] for k in (*changed, *gone)
                           if k in _EDITABLE_STAMPS and k in was}}
        if any(k in changed or k in gone for k in _FLEX_STAMPS):
            rows[x]["flexes_were"] = {k: was[k] for k in _FLEX_STAMPS if k in was}
    for me, *attributes in ((me, before[1][me], now) for me, now in after[1].items()):
        # The records are the user's and the same for every file.
        was, now = ({k: v for k, v in x.items() if not k.startswith(CLOTH_RECORD_PREFIX)}
                    for x in attributes)
        rows[me]["attributes"] = [k for k, v in now.items() if was.get(k) != v]
        rows[me]["attributes_gone"] = [k for k in was if k not in now]
        for k in rows[me]["attributes"]:
            _write_attribute(me, "%s@%s" % (k, name), now[k])
    for x, row in rows.items():
        if x != arm_obj and any(row.values()):
            x[IN_COPIES_KEY] = {**_plain(x.get(IN_COPIES_KEY) or {}), name: row}
    arm_obj[COPIES_KEY] = {**_plain(arm_obj.get(COPIES_KEY) or {}), name: {
        **rows[arm_obj], "path": written["path"], "gone_bones": written["gone_bones"]}}


def _show_joined_stamps_of_copy(me, name, before):
    """Gives the vertices of the objects joined to that of `me` since the copy `name` was written
    the stamps they had for it. `before` is `me`'s own attributes, read before it was given the
    copy's. A join drops what says which of them a joined object had otherwise in the copy, and
    leaves 0 on all its vertices in each one that it had not. An object imported since then had
    none, so its vertices keep those in `before`."""
    joined, numbers = {}, me.attributes.get("%s@%s" % (MODEL_ATTR, name))
    numbers_before = before.get(MODEL_ATTR)
    tags, checks = (me.attributes.get("%s@%s" % (k, name)) for k in ("vtmb_orig", TAG_CHECK_ATTR))
    for vi in range(len(me.vertices)):
        number = 0 if numbers is None else numbers.data[vi].value
        model = number, 0 if number or numbers_before is None else numbers_before[2][vi]
        if model == (0, 0) and tags is not None and checks is not None:
            # A mesh of 0.2.52 has no model numbers. Each tag that the copy wrote has its check.
            check = checks.data[vi].vector[0]
            if not tags.data[vi].value and round(check) != tag_check(0):
                joined.setdefault(bool(check), []).append(vi)
        elif model not in ((0, 0), (me.get(MODEL_ATTR), 0)):
            joined.setdefault(model, []).append(vi)
    if not joined:
        return
    # A copy's export numbers every face, so one with 0 is newer.
    joined_elements = {"POINT": joined.values(), "FACE": [[i] for i in range(len(me.polygons))]}
    in_copy = {att.name.partition("@")[0]: _read_attribute(att) for att in me.attributes
               if att.name.endswith("@" + name) and att.domain in joined_elements}
    for k in in_copy.keys() | before.keys():
        att, was = me.attributes.get(k), before.get(k) or in_copy[k]
        got = in_copy.get(k, was)
        if (was[1] not in joined_elements or got[:2] != was[:2]
                or k not in in_copy and att is not None):
            continue
        width = _ATTRIBUTE_FIELDS[was[0]][2]
        now = (_read_attribute(att)[2] if att is not None
               else array.array(was[2].typecode, [-1 if k == "vtmb_orig" else 0]) * len(was[2]))
        for indices in joined_elements[was[1]]:
            is_in_copy = any(any(got[2][i * width:(i + 1) * width]) for i in indices)
            values = got[2] if is_in_copy or k not in before else was[2]
            for i in indices:
                now[i * width:(i + 1) * width] = values[i * width:(i + 1) * width]
        _write_attribute(me, k, (*was[:2], now))


def _take_flexes_set_since(obj, were, now):
    """Gives `obj`, which has a copy's `_FLEX_STAMPS`, each shape key whose flex or window was set
    since that copy was written, and takes off it those dropped since. `were` and `now` are the
    scene's stamps, then and at present."""
    from . import blender_import
    from . import blender_panel
    # The export does this too, and would undo what `now` has for such a key.
    _put_own_flex_keys_back(obj)
    of_copy = {k: _plain(obj[k]) for k in _FLEX_STAMPS if k in obj}
    rows, rows_were, rows_now = (_flex_rows(stamped_flex_keys(x)) for x in (of_copy, were, now))
    authored, authored_were, authored_now = (
        [str(x) for x in stamps.get(blender_panel.FLEX_AUTHORED) or ()]
        for stamps in (of_copy, were, now))
    blender_import.stamp_flex_keys(obj, {
        **{x: row for x, row in rows.items() if x in rows_now or x not in rows_were},
        **{x: row for x, row in rows_now.items() if row != rows_were.get(x)
           or x in authored_now and x not in authored_were}})
    checksums = {**dict(zip(authored, of_copy.get(FLEX_AUTHORED_CHECKSUMS) or ())),
                 **dict(zip(authored_now, now.get(FLEX_AUTHORED_CHECKSUMS) or ()))}
    authored = list(dict.fromkeys([
        *(x for x in authored if x in authored_now or x not in authored_were), *authored_now]))
    obj[blender_panel.FLEX_AUTHORED] = authored
    obj[FLEX_AUTHORED_CHECKSUMS] = [str(checksums.get(x, "")) for x in authored]
    # Not the present order, by which the export knows a key renamed since the last one was set.
    if FLEX_KEY_ORDER in now:
        obj[FLEX_KEY_ORDER] = now[FLEX_KEY_ORDER]


def _show_stamps_of_copy(arm_obj, objs, name):
    """Gives the scene the stamps it had for the copy `name` when that was written."""
    rows = [(arm_obj, (arm_obj.get(COPIES_KEY) or {}).get(name))]
    rows += [(x, (x.get(IN_COPIES_KEY) or {}).get(name)) for x in (*objs, *_stamped_meshes(objs))]
    for x, row in rows:
        # A mesh without stamps for the copy can have vertices of one with them joined to it.
        row = {"set": {}, "gone": (), "was": {}} if row is None else _plain(row)
        before = {} if not isinstance(x, bpy.types.Mesh) else {
            att.name: _read_attribute(att) for att in x.attributes
            if att.name.startswith("vtmb_") and "@" not in att.name
            and att.data_type in _ATTRIBUTE_FIELDS}
        # A copy that 0.2.52 wrote has no such entry.
        flexes_were = row.get("flexes_were")
        flexes_now = {k: _plain(x[k]) for k in _FLEX_STAMPS if k in x}

        def is_as_it_was(k):
            # This one says who unticked the box, so it goes where the box does.
            k = "vtmb_cloth" if k == CLOTH_UNTICKED_KEY else k
            return k not in _EDITABLE_STAMPS or (
                k in row["was"] and _plain(x[k]) == row["was"][k] if k in x
                else k not in row["was"])

        changed = {k: value for k, value in row["set"].items() if is_as_it_was(k)}
        gone = [k for k in row["gone"] if k in x and is_as_it_was(k)]
        for k, value in changed.items():
            x[k] = value
        for k in gone:
            del x[k]
        if flexes_were is not None and flexes_were != flexes_now:
            _take_flexes_set_since(x, flexes_were, flexes_now)
        for k in row.get("attributes", ()):
            att = x.attributes.get("%s@%s" % (k, name))
            if att is not None:
                _write_attribute(x, k, _read_attribute(att))
        for k in row.get("attributes_gone", ()):
            if x.attributes.get(k) is not None:
                x.attributes.remove(x.attributes[k])
        if before:
            _show_joined_stamps_of_copy(x, name, before)


def forget_copies(arm_obj, names=None):
    """Drops what the scene keeps of the copies `names`, or of all: once the file the armature
    came from is written over, the stamps they differ from are gone."""
    copies = _plain(arm_obj.get(COPIES_KEY) or {})
    names = set(copies) if names is None else set(names)
    if not names:
        return
    left = {k: v for k, v in copies.items() if k not in names}
    if left:
        arm_obj[COPIES_KEY] = left
    else:
        arm_obj.pop(COPIES_KEY, None)
    objs = _stamped_objects(arm_obj)
    for x in (*objs, *_stamped_meshes(objs)):
        rows = _plain(x.get(IN_COPIES_KEY) or {})
        dropped = names & rows.keys()
        for name in dropped:
            for k in rows.pop(name).get("attributes", ()):
                att = x.attributes.get("%s@%s" % (k, name))
                if att is not None:
                    x.attributes.remove(att)
        if rows and dropped:
            x[IN_COPIES_KEY] = rows
        elif dropped:
            del x[IN_COPIES_KEY]


def _objects_ready_for_stamps(arm_obj):
    """`_stamped_objects`, once the two steps are done that change more than the stamps, which
    `_put_stamps_back` couldn't undo."""
    objs = _stamped_objects(arm_obj)
    for obj in objs:
        _put_own_flex_keys_back(obj)
        if obj.type == "MESH" and obj.get("vtmb_orig_co") is not None:
            _take_applied_transform(obj)
    return objs


@contextlib.contextmanager
def put_stamps_back_unless_written(arm_obj):
    """Undoes what an export changed in the scene's stamps and the pins of joined garments where
    it ends before it writes its files, so that the next one gives the same warnings."""
    if _has_written_files:
        yield
        return
    objs = _objects_ready_for_stamps(arm_obj)
    before = _stamps(arm_obj, objs)
    _garments_made_cloths.clear()
    _has_written_files.append(False)
    try:
        yield
    finally:
        if not _has_written_files.pop():
            _put_stamps_back(arm_obj, objs, before)
            _put_pins_of_garments_back()
        _garments_made_cloths.clear()


@contextlib.contextmanager
def scene_stamps(source, arm_obj, dest):
    """The scene's stamps for one export of `source` to `dest`, outside `placed`. Where `source`
    is a copy `arm_obj` wrote, they number that copy meanwhile. Once `dest` is written as a
    further copy, what `_export_actions` stamped for it is kept, and the scene describes the
    file it came from again."""
    own = arm_obj.get("vtmb_source")
    m = None if same_file(own, source) else read_donor(source, arm_obj)
    is_copy = m is not None and is_own_copy(m)
    if not is_copy and (m is not None or same_file(own, dest)):
        with put_stamps_back_unless_written(arm_obj):
            yield
        return
    objs = _objects_ready_for_stamps(arm_obj)
    before = _stamps(arm_obj, objs)
    if is_copy:
        _show_stamps_of_copy(arm_obj, objs, _copy_name(m))
    _written_copy.append(None)
    _garments_made_cloths.clear()
    try:
        yield
    finally:
        written = _written_copy.pop()
        if written is None:
            _put_stamps_back(arm_obj, objs, before)
            _put_pins_of_garments_back()
        elif not same_file(own, dest):
            after = _stamps(arm_obj, objs)
            _put_stamps_back(arm_obj, objs, before)
            if _garments_made_cloths:
                _keep_own_cloths_of_garments()
                before = _stamps(arm_obj, objs)
            name = written["digest"][:16]
            forget_copies(arm_obj, [k for k, x in (arm_obj.get(COPIES_KEY) or {}).items()
                                    if k == name or same_file(x["path"], dest)])
            _keep_stamps_of_copy(arm_obj, before, after, name, written)


def ignored_stale_models(m, source):
    """The (bodypart index, model index) keys whose object the running export ignores for
    its stale stamps, each written with the file's mesh."""
    return {key for key, objs in _model_claims(m, source).items()
            if any(o.as_pointer() in _ignored_stale_objects for o in objs)}


PLACED_TOL = 1e-6


def is_moved_from(inv, world):
    """Whether `inv @ world` moves a point, past the rounding of the product: matrices hold
    single precision, and a turned armature off the origin leaves a few of its last places."""
    rel = inv @ world
    return any(abs(rel[r][c] - (r == c)) > max(PLACED_TOL, 2.0 ** -20 * sum(
        abs(inv[r][k] * world[k][c]) for k in range(4))) for r in range(3) for c in range(4))


def _has_nonuniform_scale(rel):
    """Whether the 4x4 `rel` changes angles."""
    lin = rel.to_3x3()
    gram = lin.transposed() @ lin
    mean = (gram[0][0] + gram[1][1] + gram[2][2]) / 3.0
    return any(abs(gram[r][c] - mean * (r == c)) > 1e-5 * mean
               for r in range(3) for c in range(3))


def _corner_normals(me):
    nor = array.array("f", [0.0]) * (len(me.loops) * 3)
    me.corner_normals.foreach_get("vector", nor)
    return nor


def _flipped_corners(me):
    """The corner `me.flip_normals()` puts at each corner. It keeps a face's first corner and
    turns the rest around."""
    return [p.loop_start + (-i % p.loop_total) for p in me.polygons for i in range(p.loop_total)]


def _vertices_not_of_file(obj, me):
    """The vertices of `me` that the export of `obj` writes after the file's own, whether an
    export has marked them as added yet or not. Empty where nothing tells."""
    from . import blender_scratch as scratch_mod
    ident = scratch_mod.identity_map(obj, me)
    return set() if ident is None else set(range(len(me.vertices))).difference(ident.values())


def _normals_to_set_again(me, shown=(), added=()):
    """`_corner_normals`, with the stashed normal at each corner of the vertices `shown`, which
    `_show_normals` set, and the import's own at each other corner within the rounding of
    custom normals of it, since setting a normal again rounds it a second time. A dead corner
    gets the normal of another corner of its vertex, else the import's. A vertex an edit added
    keeps Blender's, since its stash is what the last export wrote, rounded once more each time.
    `added` has those that no export has marked yet."""
    from . import blender_scratch as scratch_mod
    nor, dead = _corner_normals(me), _dead_loops(me)
    stash = _stashed(me, NORMAL_ATTR, len(me.vertices), width=3, field="vector")
    added = scratch_mod.unstamped_vertices(me) | scratch_mod._marked_added(me) | set(added)
    if stash:
        stash = [() if vi in added else n for vi, n in enumerate(stash)]
    corner_verts, live = [loop.vertex_index for loop in me.loops], {}
    for i, vi in enumerate(corner_verts):
        want = mdl_mod.unit_normal(stash[vi]) if stash else ()
        if i not in dead:
            if any(want) and (vi in shown or all(
                    abs(a - b) <= NORMAL_NOISE for a, b in zip(nor[i * 3:i * 3 + 3], want))):
                nor[i * 3:i * 3 + 3] = array.array("f", want)
            live.setdefault(vi, nor[i * 3:i * 3 + 3])
    for i in dead:
        n = live.get(corner_verts[i]) or (stash[corner_verts[i]] if stash else ())
        if any(n):
            nor[i * 3:i * 3 + 3] = array.array("f", n)
    return nor


def _transform_mesh(me, rel, shown=(), added=()):
    """`me` through `rel`, shaded as the viewport shades an object moved by `rel`. A mirror
    winds each face the other way so it still faces out. Blender keeps custom normals relative
    to the faces, which a mirror or a non-uniform scale bends. Any other move rounds the
    positions, which can turn a face of almost no area by any angle. So the normals are set
    again after every move. `shown` and `added` are `_normals_to_set_again`'s."""
    mirrored = rel.determinant() < 0
    turned = None
    if me.has_custom_normals:
        turned = _turned_normals(rel, _normals_to_set_again(me, shown, added))
    me.transform(rel, shape_keys=True)
    if mirrored:
        me.flip_normals()
    if turned is not None:
        order = _flipped_corners(me) if mirrored else range(len(me.loops))
        me.normals_split_custom_set([turned[i * 3:i * 3 + 3] for i in order])


def _affine_fit(pairs):
    """The 4x4 as rows of Python floats that carries the first point of each pair closest to
    the second, or None where the first points lie in one plane."""
    n = len(pairs)
    home, now = ([sum(pair[k][c] for pair in pairs) / n for c in range(3)] for k in (0, 1))
    S, T = [[0.0] * 3 for _ in range(3)], [[0.0] * 3 for _ in range(3)]
    for p, q in pairs:
        for c in range(3):
            for r in range(3):
                S[r][c] += (p[r] - home[r]) * (p[c] - home[c])
                T[r][c] += (q[r] - now[r]) * (p[c] - home[c])
    C = build_mod._cofactor(S)
    det = sum(x * y for x, y in zip(S[0], C[0]))
    if det <= 1e-12 * (S[0][0] + S[1][1] + S[2][2]) ** 3:
        return None
    L = [[sum(T[r][k] * C[c][k] for k in range(3)) / det for c in range(3)] for r in range(3)]
    return [row + [now[r] - sum(row[c] * home[c] for c in range(3))] for r, row in enumerate(L)]


def _whitening(points, tol):
    """The 4x4 that gives `points` mean zero and unit covariance, by the Cholesky factor of
    their covariance matrix, or None where they lie within about `tol` of one plane. A long
    thin mesh is as well spread as any other after it."""
    n = len(points)
    mean = [sum(p[c] for p in points) / n for c in range(3)]
    S = [[sum((p[r] - mean[r]) * (p[c] - mean[c]) for p in points) / n for c in range(3)]
         for r in range(3)]
    C = build_mod._cofactor(S)
    det, minors = sum(x * y for x, y in zip(S[0], C[0])), C[0][0] + C[1][1] + C[2][2]
    # The two quotients are close to the smallest variance in any direction and the next one.
    if (minors <= tol * tol * (S[0][0] + S[1][1] + S[2][2])
            or det <= tol * tol * minors):
        return None
    G = [[0.0] * 3 for _ in range(3)]
    for r in range(3):
        for c in range(r + 1):
            left = S[r][c] - sum(G[r][k] * G[c][k] for k in range(c))
            G[r][c] = math.sqrt(left) if r == c else left / G[c][c]
    out = [[0.0] * 4 for _ in range(3)]
    for r in range(3):
        for c in range(3):
            out[r][c] = ((r == c) - sum(G[r][k] * out[k][c] for k in range(r))) / G[r][r]
        out[r][3] = -sum(out[r][c] * mean[c] for c in range(3))
    return out + [[0.0, 0.0, 0.0, 1.0]]


def _transform_applied(obj):
    """The 4x4 that Object > Apply put into `obj`'s mesh since the export stashed its vertex
    positions, or None: the one move that carries the tagged vertices of more than half of the
    stashed places to where they are, and leaves no other vertex where it was."""
    from . import blender_scratch as scratch_mod
    home = obj.get("vtmb_orig_co")
    tags = scratch_mod.stamped_tags(obj.data)
    if home is None or tags is None:
        return None
    home = list(home)
    return _move_of_most([(home[j * 3:j * 3 + 3], tuple(v.co))
                          for v, j in zip(obj.data.vertices, tags)
                          if 0 <= j and j * 3 + 3 <= len(home)])


def _move_of_most(pairs):
    """The 4x4 that carries the first point of more than half of `pairs`, each (where a vertex
    was, where it is), to the second, or None where that is no one move, or another vertex
    stayed where it was."""
    if not pairs:
        return None
    # Ten times what float32 leaves of the largest coordinate after one transform.
    tol = 1e-5 * max(1.0, max(abs(x) for pair in pairs for p in pair for x in p))

    def is_at(p, q):
        return all(abs(a - b) <= tol for a, b in zip(p, q))

    def moved_by(move, p):
        return [sum(row[c] * p[c] for c in range(3)) + row[3] for row in move]

    # A mesh can hold most of its vertices at the origin, which no mirror or scale moves.
    pairs = list({(tuple(p), q): (p, q) for p, q in pairs}.values())
    left = [i for i, (p, q) in enumerate(pairs) if is_at(p, q)]
    white = _whitening([p for p, _q in pairs], tol)
    if len(left) * 2 > len(pairs) or white is None:
        return None
    left = [(moved_by(white, pairs[i][0]), pairs[i][1]) for i in left]
    pairs = [(moved_by(white, p), q) for p, q in pairs]
    # An edited vertex among those drawn spoils a fit, so few are drawn, several times. All
    # are fitted first, since four that lie close together carry their rounding far.
    rng = random.Random(0)
    some = rng.sample(pairs, min(200, len(pairs)))
    best, num_best = None, 0
    for num_try in range(61):
        move = _affine_fit(rng.sample(pairs, min(4, len(pairs))) if num_try else pairs)
        num_fit = 0 if move is None else sum(is_at(moved_by(move, p), q) for p, q in some)
        if num_fit > num_best:
            best, num_best = move, num_fit
        if num_best == len(some):
            break
    fits = [(p, q) for p, q in pairs if best and is_at(moved_by(best, p), q)]
    # Any four points have a fit, so a match of fewer than six proves nothing.
    move = _affine_fit(fits) if len(fits) >= 6 and len(fits) * 2 > len(pairs) else None
    if move is None or not all(is_at(moved_by(move, p), q) for p, q in left):
        return None
    return mathutils.Matrix([[sum(row[k] * white[k][c] for k in range(4)) for c in range(4)]
                             for row in move] + [[0.0, 0.0, 0.0, 1.0]])


def _restore_applied_normals(obj, move, stash):
    """(vertices given their imported normal, vertices kept): each vertex whose custom normal
    is the imported one, but for the bend that a mirror or a non-uniform scale of the mesh
    gave it with `move`, loses the bend, and any other keeps what the scene shows. Another
    `move` bends normals only by rounding, which can turn a face of almost no area, so the
    counts are then those bent and 0. None where no normal is bent. Neither count has a
    vertex that lies only on faces with no area. A copy of the mesh takes the `stash`
    normals at the stashed positions, and then the scene's, which bends them as Blender did."""
    from . import blender_scratch as scratch_mod
    me = obj.data
    mirrored = move.determinant() < 0
    if not me.has_custom_normals:
        return None
    copied = me.copy()
    try:
        if mirrored:
            copied.flip_normals()
        order = _flipped_corners(me) if mirrored else range(len(me.loops))
        unmoved = array.array("f", _moved_points(move.inverted(), [c for v in me.vertices
                                                                  for c in v.co]))
        now_at = array.array("f", [0.0]) * len(unmoved)
        me.vertices.foreach_get("co", now_at)
        home, home_at = obj["vtmb_orig_co"], unmoved[:]
        near, moved = 1e-5 * max(1.0, max(abs(c) for c in home)), set(range(len(me.vertices)))
        for i, j in enumerate(scratch_mod.stamped_tags(me)):
            if 0 <= j and j * 3 + 3 <= len(home):
                at = home_at[i * 3:i * 3 + 3] = array.array("f", home[j * 3:j * 3 + 3])
                # The rounding left by `move` and back turns a face of almost no area.
                if all(abs(a - b) <= near for a, b in zip(at, unmoved[i * 3:i * 3 + 3])):
                    unmoved[i * 3:i * 3 + 3] = at
                    moved.discard(i)

        def normals_at(co):
            copied.vertices.foreach_set("co", co)
            copied.update()
            return _corner_normals(copied)

        # An added vertex has no stashed normal, so its own loses the bend.
        was = normals_at(unmoved)
        imported, unread = normals_at(home_at), _dead_loops(copied)
        copied.normals_split_custom_set([
            at if any(at) else was[i * 3:i * 3 + 3] for i, at in enumerate(
                stash[loop.vertex_index * 3:loop.vertex_index * 3 + 3] for loop in copied.loops)])
        unbent = normals_at(unmoved)
        if mirrored:
            copied.flip_normals()
        bent = normals_at(now_at)
    finally:
        bpy.data.meshes.remove(copied)

    def is_near(a, b, eps=NORMAL_EPS):
        return all(abs(x - y) <= eps for x, y in zip(a, b))

    now, dead, kept = _corner_normals(me), _dead_loops(me), set()
    corner_verts = [loop.vertex_index for loop in me.loops]
    # Undoing the bend can enlarge the rounding of an unedited normal that was set again, and
    # the bend can shrink a small edit, so an edited one is off both ways.
    for i, (vi, k) in enumerate(zip(corner_verts, order)):
        want = mdl_mod.unit_normal(stash[vi * 3:vi * 3 + 3])
        if (i not in dead and k not in unread and any(want)
                and not is_near(imported[k * 3:k * 3 + 3], want)
                and not is_near(now[i * 3:i * 3 + 3], bent[i * 3:i * 3 + 3], NORMAL_NOISE)):
            kept.add(vi)
    turned, unbent = _turned_normals(move, stash), _turned_normals(move, unbent)
    # On a face of 1e-9 `unbent` is off by the rounding of the positions, so a vertex among
    # unmoved ones takes the import's own normal.
    tilted = {vi for p in me.polygons if not moved.isdisjoint(p.vertices) for vi in p.vertices}
    out = []
    for i, (vi, k) in enumerate(zip(corner_verts, order)):
        n, at_import = now[i * 3:i * 3 + 3], mdl_mod.unit_normal(turned[vi * 3:vi * 3 + 3])
        if vi not in kept and any(at_import) and vi not in tilted:
            n = at_import
        elif vi not in kept and i not in dead:
            n = unbent[k * 3:k * 3 + 3]
            if any(at_import) and is_near(n, at_import):
                n = at_import
        out.append(n)
    off = {vi for i, vi in enumerate(corner_verts)
           if i not in dead and not is_near(now[i * 3:i * 3 + 3], out[i])}
    is_bending = mirrored or _has_nonuniform_scale(move)
    if not is_bending and not off:
        return None
    angles, stamped = _corner_angles(me), _corner_angles(me, ANGLES_ATTR)
    me.normals_split_custom_set(out)
    if stamped is not None:
        # The angles of a corner on which no normal was set are no edit now either.
        now = _corner_angles(me)
        for i in range(0, len(now), 2):
            if angles[i:i + 2] == stamped[i:i + 2]:
                stamped[i:i + 2] = now[i:i + 2]
        me.attributes[ANGLES_ATTR].data.foreach_set("value", stamped)
    if not is_bending:
        return len(off), 0
    drawn = {vi for i, vi in enumerate(corner_verts) if i not in dead}
    return sum(any(stash[vi * 3:vi * 3 + 3]) for vi in drawn - kept), len(kept)


def _take_applied_transform(obj, scale=1.0):
    """What Object > Apply leaves behind when it moves the vertices, moved with them: the
    stashed normals, the stashed positions, the place of each slot's first face, and the
    placement the file holds the mesh at.
    The custom normals the Apply bent are restored in the scene's mesh, so the next export
    reads the same. Where too many vertices moved since to find the move, the lengths of the
    edges tell whether it brought the mesh to `scale`, the armature's."""
    move = _transform_applied(obj)
    if move is None and scale != 1.0:
        ratio = _edge_ratio(obj.data, None, list(obj.get("vtmb_orig_co") or ()))
        if ratio is not None and _nearer_unit(ratio, scale) == (scale, True):
            move = mathutils.Matrix.Scale(scale, 4)
    if move is None or not move.determinant():
        return
    me, back = obj.data, move.inverted()
    att = me.attributes.get(NORMAL_ATTR)
    if att is not None and att.data_type == "FLOAT_VECTOR":
        nor = array.array("f", [0.0]) * (len(att.data) * 3)
        att.data.foreach_get("vector", nor)
        counts = _restore_applied_normals(obj, move, nor)
        if counts is not None:
            me[RESTORED_KEY] = counts
        att.data.foreach_set("vector", _turned_normals(move, nor))
    for o in [obj] + _mesh_sharers(obj):
        if o.get("vtmb_orig_co") is None:
            continue
        reach = max(1.0, max(abs(x) for x in o["vtmb_orig_co"]))
        o["vtmb_orig_co"] = _moved_points(move, list(o["vtmb_orig_co"]))
        # `slot_moves` compares a face's centre for equality, so the mesh's own is stamped.
        faces = [float(x) for x in o.get("vtmb_slot_faces") or ()]
        for i in range(0, len(faces) - 3, 4):
            centre = move @ mathutils.Vector(faces[i:i + 3])
            at = [x for x in slot_faces(me) if x[3] == faces[i + 3]
                  and (centre - mathutils.Vector(x[:3])).length <= 1e-4 * reach]
            if faces[i + 3]:
                faces[i:i + 3] = at[0][:3] if len(set(at)) == 1 else centre
        if faces:
            o["vtmb_slot_faces"] = faces
        held = o.pop(PLACEMENT_KEY, None)
        held = mathutils.Matrix([held[i:i + 4] for i in range(0, 16, 4)]) @ back if held else back
        if any(abs(held[r][c] - (r == c)) > PLACED_TOL * (reach if c == 3 else 1.0)
               for r in range(3) for c in range(4)):
            o[PLACEMENT_KEY] = [x for row in held for x in row]


def _vertices_off_home(obj):
    """({vertex: its position in the file}, the vertices of `obj`'s mesh that aren't there, an
    added one among them), both empty for a mesh the import didn't stamp."""
    from . import blender_scratch as scratch_mod
    me, home = obj.data, list(obj.get("vtmb_orig_co") or ())
    at = {vi: mathutils.Vector(home[j * 3:j * 3 + 3])
          for j, vi in (scratch_mod.identity_map(obj, me) or {}).items()
          if j * 3 + 3 <= len(home)}
    if not at:
        return {}, set()
    # A quantised model holds a position no closer than a step of its box.
    steps = mdl_mod.QUANT_MAX.get(obj.get("vtmb_filetype"), 1e5)
    near = max(max(p[c] for p in at.values()) - min(p[c] for p in at.values())
               for c in range(3)) / steps
    near = max(near, 1e-5 * max(1.0, max(abs(c) for c in home)))
    return at, {v.index for v in me.vertices if v.index not in at
                or max(abs(c) for c in v.co - at[v.index]) > near}


def _smooth_normal(faces, vi, at):
    """The mean normal of `faces` around vertex `vi`, weighted by the angle each has there, with
    the vertices at `at`."""
    out = mathutils.Vector()
    for face in faces:
        i, normal = face.index(vi), mathutils.Vector()
        for a, b in zip(face, face[1:] + face[:1]):
            normal += (at[a] - at[face[0]]).cross(at[b] - at[face[0]])
        sides = at[face[i - 1]] - at[vi], at[face[(i + 1) % len(face)]] - at[vi]
        if all(side.length for side in sides):
            out += normal.normalized() * sides[0].angle(sides[1])
    return out.normalized()


def _corners_at_home(me, home, stash):
    """(vertex, normal shown, normal stashed) of each corner on a face with an area, with the
    vertices at the positions in `home`, {vertex: position}."""
    mesh_copy = me.copy()
    try:
        for vi, at in home.items():
            mesh_copy.vertices[vi].co = at
        mesh_copy.update()
        shown, dead = _corner_normals(mesh_copy), _dead_loops(mesh_copy)
        return [(loop.vertex_index, shown[loop.index * 3:loop.index * 3 + 3],
                 mdl_mod.unit_normal(stash[loop.vertex_index]))
                for loop in mesh_copy.loops if loop.index not in dead]
    finally:
        bpy.data.meshes.remove(mesh_copy)


def _normals_at_angles(me, angles):
    """`_corner_normals` of `me` as if its custom normals were stored as `angles`. An edit in Edit
    Mode stores them anew at length 1, which changes the angles beside a face with no area."""
    copied = me.copy()
    try:
        copied.attributes["custom_normal"].data.foreach_set("value", angles)
        copied.update()
        return _corner_normals(copied)
    finally:
        bpy.data.meshes.remove(copied)


def _normals_not_set(obj, fields):
    """{vertex: the normal to write} for each vertex that shows another normal than the stashed
    one though none was set on it since `stash_corner_angles`.

    Where no vertex of its faces moved, that is the stashed normal, else that one turned as
    the smooth normal of its faces turned: a flat face turns its own corners alone, and the
    mean of a vertex's can then point into the mesh. A moved vertex whose corners agree keeps
    what Blender shows unless a face added or deleted there turned it, and so does a vertex
    whose shading was edited or whose face was flipped. A moved one does too while positions
    aren't written or another object shares the mesh, since `_restamp` then stamps half of this."""
    from . import blender_scratch as scratch_mod
    me = obj.data
    angles, (stamped, marked) = _corner_angles(me), _stamped_angles(me)
    stash = _stashed(me, NORMAL_ATTR, len(me.vertices), width=3, field="vector")
    home, moved = _vertices_off_home(obj)
    if angles is None or stamped is None or not stash or not home:
        return {}
    left_out, is_smooth = scratch_mod._marked_added(me), bool(me.get(SMOOTH_KEY))
    left_out.update(vi for e in me.edges if e.use_edge_sharp for vi in e.vertices)
    faces_of, corners_of = {}, {}
    normals, dead = _corner_normals(me), _dead_loops(me)
    imported = normals if angles == stamped else _normals_at_angles(me, stamped)

    def is_set(i):
        return i in marked or (
            angles[i * 2:i * 2 + 2] != stamped[i * 2:i * 2 + 2]
            and any(abs(a - b) > NORMAL_NOISE for a, b in zip(
                *(mdl_mod.unit_normal(n[i * 3:i * 3 + 3]) for n in (normals, imported)))))

    for p in me.polygons:
        face = tuple(p.vertices)
        if p.use_smooth != is_smooth:
            left_out.update(face)
        for i, vi in zip(p.loop_indices, face):
            faces_of.setdefault(vi, []).append(face)
            if i not in dead:
                corners_of.setdefault(vi, []).append(normals[i * 3:i * 3 + 3])
            if is_set(i):
                left_out.add(vi)

    def is_shown(vi, normal):
        return all(abs(a - b) <= NORMAL_NOISE for n in corners_of[vi] for a, b in zip(n, normal))

    can_turn = {"positions", "normals"} <= set(fields) and not _mesh_sharers(obj)
    co, out = [v.co for v in me.vertices], {}
    at_home = _corners_at_home(me, home, stash)
    # Turning a face over turns its normals over too, and can leave their angles as they were.
    left_out.update(vi for vi, n, unit in at_home
                    if any(unit) and all(abs(a + b) <= NORMAL_EPS for a, b in zip(n, unit)))
    # On flat faces a corner's stored angles don't depend on the other faces of its vertex. With
    # unchanged angles, another normal comes from a face added or deleted there.
    changed = {vi for vi, n, unit in at_home
               if any(abs(a - b) > NORMAL_NOISE for a, b in zip(n, unit))
               } if is_smooth and can_turn and moved else ()
    for vi in corners_of:
        if vi in left_out or vi not in home or not any(stash[vi]):
            continue
        unit, around = mdl_mod.unit_normal(stash[vi]), {u for f in faces_of[vi] for u in f}
        if moved.isdisjoint(around):
            if not is_shown(vi, unit):
                out[vi] = stash[vi]
        elif (can_turn and around <= home.keys()
              and (vi in changed or not is_shown(vi, mdl_mod.unit_normal(
                  scratch_mod._settled_normal(stash[vi], corners_of[vi])[0])))):
            was, now = (_smooth_normal(faces_of[vi], vi, at) for at in (home, co))
            if was.length and now.length:
                out[vi] = tuple(was.rotation_difference(now) @ mathutils.Vector(unit))
    return out


def _objects_of_new_models(objs):
    """The pointers of the objects among `objs` that claim the model another one owns, as a part
    separated from it does. Each is written as a new model."""
    claims = {}
    for obj in objs:
        if obj.get("vtmb_index") is not None:
            claims.setdefault((obj.get(DIGEST_KEY), obj["vtmb_index"]), []).append(obj)
    return {o.as_pointer() for group in claims.values() for owner in [_one_model(group)]
            for o in group if owner is not None and o != owner}


def _show_normals(me, normals):
    """Set and stash `normals`, {vertex: normal}, on `me`, a temporary copy of a scene's mesh.
    Every other corner keeps its angles, since setting its normal again would round it."""
    stash = _stashed(me, NORMAL_ATTR, len(me.vertices), width=3, field="vector")
    angles, stash = _corner_angles(me), [normals.get(vi, n) for vi, n in enumerate(stash)]
    me.normals_split_custom_set([stash[loop.vertex_index] for loop in me.loops])
    now = _corner_angles(me)
    for loop in me.loops:
        if loop.vertex_index in normals:
            i = loop.index * 2
            angles[i:i + 2] = now[i:i + 2]
    me.attributes["custom_normal"].data.foreach_set("value", angles)
    me.attributes[NORMAL_ATTR].data.foreach_set("vector", [c for n in stash for c in n])
    me.update()


def _edge_ratio(me, rel, was):
    """The median, over the edges of `me` between two tagged vertices, of the edge's length
    through the 4x4 `rel`, None for no move, over the distance their positions have in the flat
    list `was`. None without such an edge."""
    from . import blender_scratch as scratch_mod
    tags = scratch_mod.stamped_tags(me)
    if tags is None:
        return None
    co = [v.co if rel is None else rel @ v.co for v in me.vertices]
    was = [mathutils.Vector(was[i:i + 3]) for i in range(0, len(was), 3)]
    lengths = [((co[a] - co[b]).length, (was[tags[a]] - was[tags[b]]).length)
               for a, b in (e.vertices for e in me.edges)
               if 0 <= min(tags[a], tags[b]) and max(tags[a], tags[b]) < len(was)]
    ratios = [x / y for x, y in lengths if x and y]
    return statistics.median(ratios) if ratios else None


def _nearer_unit(ratio, scale):
    """(1.0 or `scale`, whichever `ratio` is nearer to, whether it is nearer by far)."""
    off, off_scale = abs(math.log(ratio)), abs(math.log(ratio / scale))
    return (scale if off_scale < off else 1.0,
            3.0 * min(off, off_scale) <= max(off, off_scale))


def _unit_of_mesh(obj, rel, in_file, scale, is_recorded=True):
    """(the length one unit of the file has in `obj`'s mesh as `rel` places it, 1.0 or the
    armature's `scale`, whether that is certain). `in_file` has the model's positions. An
    imported mesh keeps the file's size until the user scales it. Without `is_recorded`,
    DIVISOR_KEY, which is for the mesh where its object stands, doesn't count."""
    if scale == 1.0 or not obj.data.vertices:
        return 1.0, True
    if obj.get("vtmb_appended") or is_recorded and obj.get(DIVISOR_KEY) == scale:
        return scale, True
    held = obj.get(PLACEMENT_KEY)
    if held is not None:
        held = mathutils.Matrix([held[i:i + 4] for i in range(0, 16, 4)])
    now, was = (1.0 if x is None else abs(x.to_3x3().determinant()) ** (1.0 / 3.0)
                for x in (rel, held))
    if any(abs(x / scale - 1.0) <= 1e-5 for x in (now, now / (was or 1.0))):
        return scale, True
    ratio = _edge_ratio(obj.data, rel, in_file)
    if ratio is not None:
        return _nearer_unit(ratio, scale)
    now, was = (max((max(c) - min(c) for c in zip(*points)), default=0.0) for points in (
        [v.co if rel is None else rel @ v.co for v in obj.data.vertices],
        [in_file[i:i + 3] for i in range(0, len(in_file), 3)]))
    return (_nearer_unit(now / was, scale)[0] if now and was else scale), False


def _divided_placement(rel, unit):
    """The 4x4 of `rel`, a 4x4 or None for no move, followed by a division by `unit`."""
    if unit == 1.0:
        return rel
    by, rel = mathutils.Matrix.Scale(1.0 / unit, 4), rel or mathutils.Matrix()
    return by @ rel if is_moved_from(by, rel) else None


def _placement_in_file_units(obj, rel, in_file, scale):
    """`rel`, `placement_on`'s for the object of a file's model, also divided by the armature's
    `scale` where the mesh stands at that scale. `in_file` has the model's positions."""
    return _divided_placement(rel, _unit_of_mesh(obj, rel, in_file, scale)[0])


@contextlib.contextmanager
def placed(objs, arm_obj, fields=("positions", "normals"), m=None, scale=1.0):
    """Each mesh object's transform relative to the armature, baked into its vertices, shape
    keys and normals for one export, then the saved arrays written back.

    Every reader takes `co` in mesh space, and the file holds the mesh where the viewport
    draws it, shaded as the viewport shades it. The importer's stashes are mesh space
    too and move with it: `NORMAL_ATTR` is what `_one_normal` writes for a vertex on no
    live face and for one within `NORMAL_EPS` of it, and `vtmb_orig_co` is what
    `identity_map` measures a duplicated vertex against. Yields one dict per object moved.
    A mirroring move, or a move of a mesh another object shares, asks whether to write the
    object at its mesh-local positions or to move a temporary copy of the mesh. A mesh with
    custom normals is moved on a copy too, since the move sets them again. `fields` is
    what the export writes of a mesh, a mirror needing both positions and normals. Without
    positions every move is made on a copy, `_mesh_at_file_placement` reading the original.
    A mesh with `_normals_not_set` is replaced by a copy that shows them, but not a new model's.
    The meshes of the donor `m`'s models that stand at `scale`, the armature's, are also
    divided by it.
    """
    written = {o.as_pointer() for o in objs}
    in_file = {} if m is None or scale == 1.0 else {
        o.as_pointer(): _flat_positions(m, *key) for key, o in mesh_objects(m, m.path).items()}
    todo, moved_as_copy, of_new_models = [], set(), _objects_of_new_models(objs)
    _normals_by_object.clear()
    _units_by_object.clear()

    def in_file_units(obj, rel, is_recorded=True):
        at = in_file.get(obj.as_pointer())
        if at is None:
            return rel
        _units_by_object[obj.name] = _unit_of_mesh(obj, rel, at, scale, is_recorded)
        return _divided_placement(rel, _units_by_object[obj.name][0])

    for obj in objs:
        _take_applied_transform(obj, scale if obj.as_pointer() in in_file else 1.0)
        # A part cut out of a copy shows other normals along the cut than the file's model has.
        _normals_by_object[obj.as_pointer()] = (
            {} if obj.as_pointer() in of_new_models else _normals_not_set(obj, fields))
        in_scene = placement_on(arm_obj, obj)
        rel = in_file_units(obj, in_scene)
        if rel is None:
            continue
        if rel.determinant() < 0:
            choices, way_out = [_mesh_local_choice(obj)], ""
            if obj.get("vtmb_cloth"):
                way_out = (". A mesh with cloth can't be written mirrored: clear the negative "
                           "scale in Object mode")
            elif not {"positions", "normals"} <= set(fields):
                way_out = (". Tick Positions and Normals to have the export offer to write it "
                           "mirrored")
            else:
                choices.append((
                    "mirrored", "Write it mirrored where it stands",
                    "%s is written where the viewport draws it, each face wound the other way "
                    "so that it still faces out, and the rest as the scene has it. The scene's "
                    "mesh stays as it is" % obj.name))
            if ask("mesh_mirrored_in_object_mode", obj.name,
                   "%s has a negative scale in Object mode, which would turn its faces inside "
                   "out in the file%s" % (obj.name, way_out),
                   choices) == "local":
                rel, in_scene = in_file_units(obj, None, False), None
            else:
                moved_as_copy.add(obj.as_pointer())
        # The claimants a pick left out are not written, so moving their mesh moves nothing
        # in the file.
        picked = obj.as_pointer() in picked_model_objects
        users = [o.name for o in bpy.data.objects if o.data is obj.data and o is not obj
                 and (o.as_pointer() in written or not picked)]
        if users:
            moved_as_copy.add(obj.as_pointer())
        if users and in_scene is not None:
            if ask("moved_mesh_shared", obj.name,
                   "%s is moved in Object mode and shares its mesh with %s, so writing it "
                   "where it stands would move the other as well"
                   % (obj.name, listed(users)),
                   [_mesh_local_choice(obj),
                    ("copy", "Write it where it stands, from a copy of the mesh",
                     "%s is written where the viewport draws it, the move leaves %s as it is, "
                     "and the rest is written as the scene has it. The objects still share the "
                     "mesh in the scene" % (obj.name, listed(users)))]) == "local":
                rel, in_scene = in_file_units(obj, None, False), None
        if rel is None:
            continue
        stretched = _has_nonuniform_scale(rel)
        if obj.data.has_custom_normals or "positions" not in fields:
            moved_as_copy.add(obj.as_pointer())
        lin = (in_scene or mathutils.Matrix()).to_3x3()
        todo.append((obj, rel, {
            "object": obj.name,
            "is_moved": in_scene is not None,
            "matrix": tuple(tuple(rel[r][c] for c in range(4)) for r in range(4)),
            "offset": tuple(rel.translation),
            "turned": any(abs(lin[r][c] - (r == c)) > PLACED_TOL
                          for r in range(3) for c in range(3)),
            "stretched": stretched}))
    saved = []
    try:
        for obj in objs:
            if _normals_by_object[obj.as_pointer()] and "normals" in fields:
                _scene_mesh_by_object[obj.as_pointer()] = scene_me = obj.data
                obj.data = scene_me.copy()
                _show_normals(obj.data, _normals_by_object[obj.as_pointer()])
        for obj, rel, _row in todo:
            scene_me, me = _scene_mesh(obj), obj.data
            _slot_faces_by_object[obj.as_pointer()] = slot_faces(me)
            if obj.as_pointer() in moved_as_copy and me == scene_me:
                _scene_mesh_by_object[obj.as_pointer()] = scene_me
                obj.data = me = scene_me.copy()
            held = _stashed(me, NORMAL_ATTR, len(me.vertices), width=3, field="vector")
            if held and me.has_custom_normals:
                live = _live_normals(me)
                _normals_before_move[me.as_pointer()] = (
                    held, live, _vertices_off_by_rounding(me, held, live))
            co = array.array("f", [0.0]) * (len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            keys = []
            for kb in me.shape_keys.key_blocks if me.shape_keys else ():
                a = array.array("f", [0.0]) * (len(kb.data) * 3)
                kb.data.foreach_get("co", a)
                keys.append(a)
            att = me.attributes.get(NORMAL_ATTR)
            nor = None
            if att is not None and att.data_type == "FLOAT_VECTOR":
                nor = array.array("f", [0.0]) * (len(att.data) * 3)
                att.data.foreach_get("vector", nor)
            home = obj.get("vtmb_orig_co")
            home = list(home) if home is not None else None
            turned = moved = None
            _transform_mesh(me, rel, _normals_by_object[obj.as_pointer()]
                            if "normals" in fields else (), _vertices_not_of_file(obj, me))
            if nor is not None:
                turned = _turned_normals(rel, nor)
                att.data.foreach_set("vector", turned)
            if home is not None:
                moved = _moved_points(rel, home)
                obj["vtmb_orig_co"] = moved
            saved.append((obj, scene_me, rel, co, keys, nor, turned, home, moved))
            me.update()
        yield [row for _obj, _rel, row in todo]
    finally:
        copies = set()
        for obj in objs:
            _slot_faces_by_object.pop(obj.as_pointer(), None)
            _normals_before_move.pop(obj.data.as_pointer(), None)
            scene_me = _scene_mesh_by_object.pop(obj.as_pointer(), None)
            if scene_me is not None and obj.data != scene_me:
                copied, obj.data = obj.data, scene_me
                copies.add(obj.as_pointer())
                bpy.data.meshes.remove(copied)
        for obj, me, rel, co, keys, nor, turned, home, moved in saved:
            back = rel.inverted()
            me.vertices.foreach_set("co", co)
            for kb, a in zip(me.shape_keys.key_blocks if me.shape_keys else (), keys):
                kb.data.foreach_set("co", a)
            att = me.attributes.get(NORMAL_ATTR)
            if (nor is not None and att is not None and len(att.data) * 3 == len(nor)
                    and obj.as_pointer() not in copies):
                now = array.array("f", [0.0]) * len(nor)
                att.data.foreach_get("vector", now)
                # A stash that changed was restamped from the file, which holds the mesh placed
                # where the object carries a placement.
                att.data.foreach_set("vector", nor if now in (turned, nor)
                                     else _turned_normals(back, now) if PLACEMENT_KEY in obj
                                     else now)
            now = obj.get("vtmb_orig_co")
            now = list(now) if now is not None else None
            if home is not None and now == moved:
                obj["vtmb_orig_co"] = home
            elif now is not None and now != home:
                obj["vtmb_orig_co"] = _moved_points(back, now)
            me.update()
        _normals_by_object.clear()


@contextlib.contextmanager
def _mesh_at_file_placement(obj, held):
    """`obj` on a temporary copy of its scene mesh, moved as the file holds the model: by
    `held`, the 4x4 row by row an earlier export stamped, or not at all where it is None."""
    baked, obj.data = obj.data, _scene_mesh(obj).copy()
    me, normals = obj.data, _normals_by_object.get(obj.as_pointer())
    try:
        if normals:
            _show_normals(me, normals)
        if held is not None:
            rel = mathutils.Matrix([held[i:i + 4] for i in range(0, 16, 4)])
            _transform_mesh(me, rel, normals or (), _vertices_not_of_file(obj, me))
            stash = _stashed(me, NORMAL_ATTR, len(me.vertices), width=3, field="vector")
            if stash:
                me.attributes[NORMAL_ATTR].data.foreach_set(
                    "vector", _turned_normals(rel, [c for n in stash for c in n]))
            me.update()
        yield
    finally:
        obj.data = baked
        bpy.data.meshes.remove(me)


def _move_since_file(obj, matrix, m, model):
    """The 4x4 from where the file holds `obj`'s model to where the scene does, None for no
    move. `matrix` is what `placed` baked, or None. The placement an in-place export stamped
    is taken off it, unless more vertices then miss their place, as after a Ctrl+A."""
    from . import blender_scratch as scratch_mod
    held = obj.get(PLACEMENT_KEY)
    if held is None:
        return matrix
    now = mathutils.Matrix(matrix) if matrix else mathutils.Matrix()
    was = mathutils.Matrix([held[i:i + 4] for i in range(0, 16, 4)])
    move = None if now == was else now @ was.inverted_safe()
    tags = scratch_mod.stamped_tags(obj.data) or ()
    points = [mathutils.Vector(v.pos) for v in m.vertices(model)]

    def num_vertices_in_place(by):
        at = points if by is None else [by @ p for p in points]
        return sum(1 for v, j in zip(obj.data.vertices, tags) if 0 <= j < len(at)
                   and (v.co - at[j]).length <= build_mod.PLACED_POSITION_TOL)

    if num_vertices_in_place(move) < num_vertices_in_place(now if matrix else None):
        return matrix
    return None if move is None else tuple(tuple(row) for row in move)


def _flat_positions(m, bi, mi):
    """The x, y, z of each vertex of a model of `m`, in turn."""
    return [c for v in m.vertices(m.bodyparts[bi].models[mi]) for c in v.pos]


def _moved_points(m, flat):
    """A flat list of 3 floats per point, each through the 4x4 `m`."""
    return [c for i in range(0, len(flat) - 2, 3)
            for c in m @ mathutils.Vector(flat[i:i + 3])]


def _turned_normals(rel, flat):
    """`flat` normals through the inverse transpose of `rel`'s 3x3, each kept at its own
    length: a zero stash stays zero and a unit one unit, whatever the scale."""
    nm = rel.to_3x3().inverted_safe().transposed()
    out = array.array("f", flat)
    for i in range(0, len(out) - 2, 3):
        n = mathutils.Vector(flat[i:i + 3])
        v = nm @ n
        if v.length:
            v *= n.length / v.length
        out[i:i + 3] = array.array("f", v)
    return out


def owned_meshes(arm_obj):
    """The mesh objects of every scene that this armature owns, less its collision hulls. A
    deleted one that a cloth volume names is still in the blend, in no scene."""
    from . import blender_panel
    return [o for o in bpy.data.objects
            if o.type == "MESH" and not o.get("vtmb_phy_hull") and o.users_scene
            and blender_panel.owning_armature(o) == arm_obj]


def new_model_objects(m, source, arm_obj):
    """The armature's meshes that claim no model of `source`, or are a Shift+D copy of one that
    does, by name."""
    if arm_obj is None or not (same_file(arm_obj.get("vtmb_source"), source) or is_own_copy(m)
                               or arm_obj.as_pointer() in armatures_added_to_donor):
        return []
    claimed, copies = set(), set()
    for objs in _model_claims(m, source).values():
        claimed |= set(id(o) for o in objs)
        got = _one_model(objs) if len(objs) > 1 else None
        if got is not None and got.as_pointer() not in picked_model_objects:
            copies |= set(id(o) for o in objs if o is not got)
    return sorted((o for o in owned_meshes(arm_obj)
                   if id(o) not in claimed or id(o) in copies), key=lambda o: o.name)


def drawn_names(d):
    """The texture names some mesh of `d` draws, in any skin family."""
    rows = d.skin or [range(len(d.textures))]
    out = set()
    for bp in d.bodyparts:
        for mr in bp.kids:
            for mesh in mr.kids:
                ref = struct.unpack_from("<i", mesh.raw, 0)[0]
                for row in rows:
                    if 0 <= ref < len(row) and 0 <= row[ref] < len(d.textures):
                        out.add(d.textures[row[ref]].name)
    return out


def _skin_ref(d, tex, family, shown=None):
    """The skinref a new mesh draws texture `tex` through: `shown`, where that draws it in
    skin family `family`, or the first that draws it in every family, appended if none does."""
    if not d.skin:
        return tex
    row = d.skin[family] if 0 <= family < len(d.skin) else d.skin[0]
    if shown is not None and 0 <= shown < len(row) and row[shown] == tex:
        return shown
    for r in range(len(row)):
        if all(r < len(x) and x[r] == tex for x in d.skin):
            return r
    for x in d.skin:
        x.append(tex)
    return len(row) - 1


def _shown_skin_refs(d, m, source):
    """{object name: {material name: skinref of its first file mesh showing that material}}."""
    out = {}
    for (bi, mi), obj in sorted(mesh_objects(m, source).items()):
        stash, moves, mats = obj.get("vtmb_meshes") or (), slot_moves(obj)[0], obj.data.materials
        refs = out[obj.name] = {}
        for j, rec in enumerate(d.bodyparts[bi].kids[mi].kids):
            slot = slot_of(stash, moves, j)
            if slot is not None and slot < len(mats) and mats[slot]:
                refs.setdefault(mats[slot].name, struct.unpack_from("<i", rec.raw, 0)[0])
    return out


def _shown_skin_ref(shown, obj, name):
    """The skinref `_shown_skin_refs` has for material `name`, on `obj` before the others."""
    return next((refs[name] for refs in [shown.get(obj.name, {}), *shown.values()]
                 if name in refs), None)


def _skin_ref_text(d, ref):
    """What skinref `ref` draws in the file's skin families, for a message. Empty with one."""
    if len(d.skin) < 2:
        return ""
    drawn = list(dict.fromkeys(d.textures[row[ref]].name for row in d.skin))
    if len(drawn) == 1:
        return "draws %r in every skin family" % drawn[0]
    return ("draws in each skin family what the mesh that already had this material draws: %s"
            % listed(map(repr, drawn)))


def _give_file_flexes(d, row, models, scale):
    """Gives a model `append_models` added, `row` being its row, the flex records its vertices
    have in the donor. `models` is `flexed_models`'s. How many of its shape keys move a vertex
    otherwise than these do."""
    obj, bi, origins = row["object"], row["bodypart"], row["origins"]
    given = flexes_of_other_models(obj.data, models, scale)
    build_mod.copy_flexes(d, bi, 0, origins, [[None] * len(run) for run in origins],
                          emptied=given)
    if not has_shape_keys(obj):
        return 0
    if not given:
        return len(obj.data.shape_keys.key_blocks) - 1
    return len(_shape_keys_off_file(d, bi, 0, obj, {
        vi: (k, j) for k, run in enumerate(origins) for j, vi in enumerate(run)}, scale)[1])


def append_models(d, objs, bone_index, family, added, scale=1.0, shown=None):
    """Each object appended as a bodypart of one model, read as the no-donor path reads it.
    The caller writes the shape keys, once it knows which models are past the vertex limit.

    ([row], {(bodypart, 0, mesh): triangles}, [(object name, why not appended)])."""
    from . import blender_scratch as scratch_mod
    rows, faces, skipped = [], {}, []
    for obj in objs:
        carry = []
        try:
            split, num_past_limit = scratch_mod.split_within_vertex_limit(
                obj, bone_index, scale, carry=carry)
        except scratch_mod.Refused as e:
            skipped.append((obj.name, str(e)))
            continue
        runs, unskinned, _k, why, _e, origins = split
        mats = obj.data.materials
        meshes, slots = [], []
        for slot, verts, tris in runs:
            name = mats[slot].name if slot < len(mats) and mats[slot] else obj.name
            ref = _skin_ref(d, _material_index(d, name, added), family,
                            _shown_skin_ref(shown or {}, obj, name))
            meshes.append((ref, verts, tris))
            slots.append((slot, ref, len(verts)))
        bi = build_mod.add_model(d, meshes, bodypart=obj.name,
                                 model=model_name_in_file_letters(obj.name + ".smd"))
        d.faces.pop()
        for k, (_r, _v, tris) in enumerate(meshes):
            faces[(bi, 0, k)] = list(tris)
        rows.append({"object": obj, "name": obj.name, "bodypart": bi, "slots": slots,
                     "partition": why is None, "verts": sum(len(v) for _r, v, _t in meshes),
                     "tris": sum(len(t) for _r, _v, t in meshes),
                     "unskinned": unskinned, "stamped": False,
                     "origins": origins, "carry": carry, "num_past_limit": num_past_limit,
                     "skins": [(mats[s].name, _skin_ref_text(d, ref))
                               for s, ref, _n in slots
                               if s < len(mats) and mats[s] and len(d.skin) > 1]})
    return rows, faces, skipped


def _flat_index(d, bi):
    """The flat model index of bodypart `bi`'s first model."""
    return sum(len(bp.kids) for bp in d.bodyparts[:bi])


def _mesh_sharers(obj):
    """The other mesh objects of the scene on `obj`'s mesh."""
    me = _scene_mesh(obj)
    return [o for o in bpy.data.objects
            if o.type == "MESH" and o != obj and _scene_mesh(o) == me]


def _has_sharer_numbered_otherwise(obj):
    """True when another object on `obj`'s mesh, which holds one set of tags, came from another
    file or model, or has the file's vertices at other places."""
    def numbering(o):
        return o.get(DIGEST_KEY), o.get("vtmb_index"), list(o.get("vtmb_orig_co") or ())
    own = numbering(obj)
    return any(numbering(o) != own for o in _mesh_sharers(obj)
               if o.get("vtmb_orig_co") is not None)


def _unwritten_twins(obj, objs):
    """The linked duplicates of `obj` that claim its model and are not in `objs`, those the
    export writes."""
    from . import blender_panel
    owner = blender_panel.owning_armature(obj)
    return [o for o in _mesh_sharers(obj)
            if o not in objs and blender_panel.owning_armature(o) == owner
            and o.get("vtmb_index") == obj.get("vtmb_index")]


def _drop_vertex_tags(obj):
    """Leave `identity_map` nothing to number `obj` by. On a mesh another object shares the
    tags stay, since they number that one's model, and `obj` loses the positions they need. So
    they do on a linked mesh, which no script can change."""
    if _mesh_sharers(obj) or _scene_mesh(obj).library is not None:
        obj.pop("vtmb_orig_co", None)
        return
    attributes = _scene_mesh(obj).attributes
    for name in ("vtmb_orig", TAG_CHECK_ATTR):
        if name in attributes:
            attributes.remove(attributes[name])


def stamp_appended(d, rows, arm_obj=None):
    """The import's own stamps on each appended object, so the next export rewrites its
    model rather than appending another."""
    eyes = eyeball_objects(arm_obj) if arm_obj is not None else {}
    for row in rows:
        obj, me = row["object"], _scene_mesh(row["object"])
        obj["vtmb_index"] = _flat_index(d, row["bodypart"])
        for vol in arm_obj.children_recursive if arm_obj is not None else ():
            if vol.get(VOLUME_MESH_KEY) == obj:
                vol["vtmb_cloth_volume_model"] = obj["vtmb_index"]
                del vol[VOLUME_MESH_KEY]
        obj["vtmb_bodypart"] = obj.name
        obj["vtmb_model"] = obj.name + ".smd"
        obj["vtmb_filetype"] = 0
        obj["vtmb_appended"] = True
        moves = slot_moves(obj)[0]
        stash = obj.get("vtmb_meshes")
        if row["partition"] and stash is not None and len(stash) == len(row["slots"]):
            # The runs were the import's meshes, so its counts and tags still number them.
            obj["vtmb_meshes"] = [[slot, int(x[1])]
                                  for (slot, _r, _n), x in zip(row["slots"], stash)]
        else:
            # A copy's stash and tags describe its original, which the split renumbered.
            obj["vtmb_meshes"] = [[slot, n] for slot, _r, n in row["slots"]]
            if not row["partition"]:
                _drop_vertex_tags(obj)
        stamp_slots(obj)
        # An eye stamp no empty on this model claims is a copy's, naming its original's
        # eyeball, which this model has not got.
        mine = {int(o["vtmb_eyeball"]) for o in eyes.get(obj.name + ".smd", ())}
        eye = [[int(a) if moves is None else moves.get(int(a)), int(b)]
               for a, b in obj.get("vtmb_eye_slots") or () if int(b) in mine]
        eye = [x for x in eye if x[0] is not None]
        if eye:
            obj["vtmb_eye_slots"] = eye
        else:
            obj.pop("vtmb_eye_slots", None)
        refs = dict((slot, ref) for slot, ref, _n in row["slots"])
        # The skin-family switch reads one per slot, and an empty slot has none.
        if all(s in refs for s in range(len(me.materials))):
            obj["vtmb_skinrefs"] = [refs[s] for s in range(len(me.materials))]
        elif arm_obj is not None and is_of_other_import(obj, arm_obj):
            obj.pop("vtmb_skinrefs", None)
        obj["vtmb_uv_layer"] = uv_layer_of(obj)[0].name
        me["vtmb_model_name"] = obj.name + ".smd"
        me["vtmb_model_label"] = me.name
        row["stamped"] = True
    if arm_obj is not None and rows:
        widen_skin_table(d, arm_obj)


def mdl_digest(data):
    return hashlib.sha256(data).hexdigest()


def model_number(digest, index):
    """A number for the model at flat `index` of the file with this SHA-256. It fits a float32,
    so an edit that interpolates it between vertices of one model gives it back."""
    return 1 + zlib.crc32(("%s %d" % (digest, index)).encode()) % (1 << 20)


def tag_check(tag):
    """A number for `tag`, never 0, that fits a float32. An edit that averages the tags of several
    vertices averages these too, and the mean of these isn't the one of the mean tag."""
    return 1 + zlib.crc32(b"%d" % tag) % (1 << 20)


def tag_check_stamps(verts):
    """Per file vertex, its number's `tag_check`, then the number of the first vertex at its
    place and the `tag_check` of that. A merge of vertices at one place leaves the last two."""
    from . import blender_scratch as scratch_mod
    tree, first = scratch_mod.kdtree_of([v.pos for v in verts]), {}
    for j, v in enumerate(verts):
        if j not in first:
            for _co, k, _d in tree.find_range(v.pos, scratch_mod.HOME_TOL):
                first.setdefault(k, j)
    return [(tag_check(j), first[j], tag_check(first[j])) for j in range(len(verts))]


def stamp_written(data, m, source, numbering, drops, cells, fields, appended, scale=1.0,
                  placed=(), emptied=(), kept_models=(), ownerless=(), with_file_normals=(),
                  cloths_made=(), is_cloth_written=True, is_written_elsewhere=False):
    """Each object of `source` stamped as an import of `data`, written over it, would be.
    `numbering` is `split_mesh`'s (origins, carry) per rebuilt model, an origin None for a
    vertex the scene has not got, with (slot, skinref) for each new mesh. `emptied` holds the
    models written with no mesh for an object with no faces, and `kept_models` those written
    as the file had them. `ownerless` names `ownerless_models`' objects, which a later export
    writes once they are parented back. `with_file_normals` holds the models of `cells` written
    with the file's normals though `fields` has them. `cloths_made` is `add_scene_cloth`'s.
    `is_cloth_written` is false for an export with "Cloth from the scene" off, and
    `is_written_elsewhere` true for one to a copy, after which the scene keeps its own stamps.
    [(object, why not)]."""
    w = mdl_mod.Mdl(source, data)
    written = {(bi, mi): mo for bi, mi, _bp, mo in mesh_mod.models_of(w)}
    jobs = []

    def emptied_job(obj, key):
        n = len(obj.get("vtmb_meshes") or ())
        return obj, written.get(key), 1.0, ([[]] * n, [None] * n, ()), range(n), ()

    for key, obj in sorted(mesh_objects(m, source).items()):
        if key in numbering:
            wrote = ("positions", "normals")
        else:
            wrote = tuple(f for f in fields if key in cells
                          and (f != "normals" or key not in with_file_normals))
        jobs.append((obj, written.get(key), 1.0, numbering.get(key), drops.get(key, ()),
                     wrote))
    for key, claimants in sorted(_model_claims(m, source).items()):
        for obj in claimants:
            # `faceless_emptied`'s objects are in `mesh_objects`, and their models are as empty.
            if obj.as_pointer() in _faceless_objects_left_out or key in emptied:
                jobs = [job for job in jobs if job[0] != obj]
                jobs.append(emptied_job(obj, key))
    for row in appended:
        if row["stamped"]:
            jobs.append((row["object"], written.get((row["bodypart"], 0)), scale,
                         (row["origins"], row["carry"], ()), (), ("positions", "normals")))
    unchanged = {obj for key, obj in mesh_objects(m, source).items()
                 if key in kept_models and key in written}
    digest, left, stamped = mdl_digest(data), [], []
    flat = mesh_mod.models_of(m)
    for obj in map(bpy.data.objects.get, ownerless):
        key = tuple(flat[obj["vtmb_index"]][:2])
        if key in written and written[key].meshes:
            obj[DIGEST_KEY] = digest
        else:
            jobs.append(emptied_job(obj, key))
    from . import blender_import
    own_id = m.exported_armature.get(blender_import.IMPORT)
    objs = [job[0] for job in jobs]
    numbers = {x["object"]: x["numbers"] for x in cloths_made}
    for obj, mo, unit, runs, dropped, wrote in jobs:
        first = not any(o in stamped for o in _mesh_sharers(obj))
        matrix = dict(placed).get(obj.name)
        why = _restamp(obj, w, mo, unit, runs, dropped, wrote, objs, first, matrix, digest,
                       numbers.get(obj), is_cloth_written)
        if why is None:
            stamped.append(obj)
            for key in [k for k in obj.keys() if k.startswith(SETTINGS_MODEL_KEY)]:
                del obj[key]
            if is_cloth_written and not is_written_elsewhere:
                stamp_exported_sigma(obj)
            stamp_settings_without_cloth(obj)
            obj.pop(OWN_FLEX_KEYS_KEY, None)
            obj[DIGEST_KEY] = digest
            if own_id is not None:
                obj[blender_import.IMPORT] = own_id
            if "positions" in wrote:
                obj.pop(PLACEMENT_KEY, None)
                obj.pop(DIVISOR_KEY, None)
                divisor = _units_by_object.get(obj.name, (1.0, True))[0]
                if divisor != 1.0:
                    obj[DIVISOR_KEY] = divisor
                held = matrix
                if unit != 1.0:
                    held = mathutils.Matrix.Scale(1.0 / unit, 4) @ mathutils.Matrix(
                        held or mathutils.Matrix())
                if held is not None:
                    obj[PLACEMENT_KEY] = [c for row in held for c in row]
            for twin in _unwritten_twins(obj, objs):
                particles = {key for o in (obj, twin) for key in o.keys()
                             if key.startswith(HOME_PARTICLE_KEY)}
                for key in (DIGEST_KEY, PLACEMENT_KEY, DIVISOR_KEY, "vtmb_meshes",
                            "vtmb_eye_slots", "vtmb_filetype", "vtmb_orig_co", HOME_UV_KEY,
                            OWN_FLEX_KEYS_KEY, *particles):
                    twin.pop(key, None)
                    if key in obj:
                        got = obj[key]
                        twin[key] = got if isinstance(got, (str, int, float)) else [
                            list(x) if hasattr(x, "__len__") else x for x in got]
                if matrix is not None and "vtmb_orig_co" in twin:
                    twin["vtmb_orig_co"] = _moved_points(
                        mathutils.Matrix(matrix).inverted(), list(twin["vtmb_orig_co"]))
        elif obj in unchanged:
            # Its stamps describe that model as well as they did before.
            obj[DIGEST_KEY] = digest
        else:
            left.append((obj.name, why))
    return left


def _has_numbers_of(me, mo, own, numbers):
    """Whether the stamps on `me` already number its vertices and its cloths' particles as the
    model `mo` does. `own` is {vertex: its number in `mo`}, and `numbers` the `nth` in the scene
    of each cloth object of `mo`."""
    from . import blender_import
    from . import blender_scratch as scratch_mod
    stamps = [("vtmb_orig", range(mo.numvertices))] + [
        (cloth_mod.nth_cloth_name("vtmb_cloth_particle", number),
         blender_import.cloth_particle_stamps(mo, mo.numvertices, nth))
        for nth, number in enumerate(numbers)]
    return all(have is None or all(have[vi] == want[j] for vi, j in own.items())
               for name, want in stamps for have in [scratch_mod._point_ints(me, name)])


def _restamp(obj, w, mo, unit, runs, dropped, wrote, objs, first, matrix, digest,
             numbers=None, is_cloth_written=True):
    """None once `obj` carries an import's stamps of `w`'s model `mo`, else why not. A
    vertex written twice claims its original's copy, else the first.

    A mesh several of `objs`, the objects being stamped, share is stamped by the `first` of
    them. The others keep its tags where those number their models too, and else have none.
    `matrix` is the move `placed` made for `obj`, or None. `numbers` is `author_cloth`'s where it
    made the model's cloth."""
    from . import blender_import
    from . import blender_scratch as scratch_mod
    me, moved = _scene_mesh(obj), _vertices_off_home(obj)[1]
    if mo is None:
        return "the file as written has no model for it"
    is_linked = me.library is not None
    cannot_write = is_linked and "its mesh %r is linked from %s, which an export can't change" % (
        me.name, os.path.basename(me.library.filepath))
    first = first and not is_linked
    verts = w.vertices(mo)
    counts = [x.numvertices for x in mo.meshes]
    spec = obj.get("vtmb_meshes")
    tags = rows = None
    unstamped = scratch_mod.unstamped_vertices(me)
    # Before the tags change, which `stamped_particles` reads.
    numbers = numbers or scratch_mod.numbers_of_file_cloths(
        obj, sum(c.row == 0 for c in mo.cloths))
    was_on = [scratch_mod.stamped_particles(obj, number) for number in numbers] if first else []
    on_new_cloth = set().union(*(scratch_mod.vertices_on_unstamped_cloth(obj, number)
                                 for number in numbers)) if first else set()
    if runs is None:
        # `vtmb_orig_co` moves with the mesh being written, which can be a copy of `me`.
        ident = scratch_mod.identity_map(obj, obj.data)
        if ident is None and len(me.vertices) == len(verts):
            ident = {j: j for j in range(len(verts))}
        if ident is None:
            return "its vertices carry no tags and its count differs from the file's"
        if spec is not None and [int(n) for _s, n in spec] != counts:
            return "the vertices it had per material slot at import differ from the file's"
        own = {b: j for j, b in ident.items() if j < len(verts)}
        if is_linked and not _has_numbers_of(me, mo, own, numbers):
            return cannot_write
    else:
        origins, carry, new_slots = runs
        kept = [k for k in range(len(origins)) if k not in dropped]
        if [len(origins[k]) for k in kept] != counts:
            return "the file as written holds other mesh counts than the export wrote"
        flat = [(b, carry[k] is not None and carry[k][i] is not None)
                for k in kept for i, b in enumerate(origins[k])]
        own = {b: j for j, (b, home) in enumerate(flat) if home and b is not None}
        for j, (b, _home) in enumerate(flat):
            if b is not None:
                own.setdefault(b, j)
        # A vertex the file no longer has keeps its number on a linked mesh.
        if is_linked and any(carry[k] is not None for k in kept) and (
                not _has_numbers_of(me, mo, own, numbers) or any(
                    j >= 0 and vi not in own
                    for vi, j in enumerate(scratch_mod._point_ints(me, "vtmb_orig") or ()))):
            return cannot_write
        if spec is not None and len(spec) + len(new_slots) == len(origins):
            stamped = [int(slot) for slot, _n in spec] + _stamp_added_slots(obj, new_slots)
            rows = [[stamped[k], n] for k, n in zip(kept, counts)]
        if all(carry[k] is None for k in kept):
            _drop_vertex_tags(obj)
        elif rows is not None:
            tags = [-1] * len(me.vertices)
            for b, j in own.items():
                tags[b] = j
        else:
            return "the material slots it had at import do not match the file's meshes"
    if tags is not None:
        att = me.attributes.get("vtmb_orig")
        if att is None or len(att.data) != len(me.vertices):
            return "its mesh lost the vertex numbers the import stored on it"
        twins = _unwritten_twins(obj, objs)
        originals = set((scratch_mod.identity_map(obj, obj.data) or {}).values())
        if tags != list(scratch_mod._point_ints(me, "vtmb_orig")):
            if not first:
                _drop_vertex_tags(obj)
                tags = None
            elif any(o not in objs and o not in twins and o.get(DIGEST_KEY) is not None
                     for o in _mesh_sharers(obj)):
                return ("its mesh is shared with an object this export does not write, and one "
                        "set of tags cannot number both")
            else:
                att.data.foreach_set("value", tags)
    if first:
        added = {b: 0 for b in unstamped if b in own}
        if tags is not None:
            added.update((b, 0) for run in origins for b in run
                         if b is not None and b not in originals)
        if added and me.attributes.get(ADDED_ATTR) is None:
            me.attributes.new(ADDED_ATTR, "INT", "POINT")
        _set_points(me, ADDED_ATTR, "value", 1, added, [[1]])
    if rows is not None:
        obj["vtmb_meshes"] = rows
        gone = {int(spec[k][0]) for k in dropped if k < len(spec)}
        eye = [[int(a), int(b)] for a, b in obj.get("vtmb_eye_slots") or ()
               if int(a) not in gone]
        if eye:
            obj["vtmb_eye_slots"] = eye
        else:
            obj.pop("vtmb_eye_slots", None)
    has_new_home = "positions" in wrote and (tags is not None or runs is None)
    if has_new_home:
        obj["vtmb_orig_co"] = [c * unit for v in verts for c in v.pos]
    if tags is not None or runs is None:
        obj[HOME_UV_KEY] = [c for v in verts for c in (v.uv[0], 1.0 - v.uv[1])]
    for key in [k for k in obj.keys() if numbers and k.startswith(HOME_PARTICLE_KEY)]:
        del obj[key]
    for nth, number in enumerate(numbers):
        obj[cloth_mod.nth_cloth_name(HOME_PARTICLE_KEY, number)] = (
            blender_import.cloth_particle_stamps(mo, len(verts), nth))
    obj["vtmb_filetype"] = mo.filetype
    if not first:
        return None
    if (tags is None and rows is not None and not _mesh_sharers(obj)
            and (MODEL_ATTR in me.attributes or not obj.get("vtmb_appended"))):
        # For an object this one is joined to. Without the positions, `identity_map` reads none.
        obj.pop("vtmb_orig_co", None)
        tags = [own.get(vi, -1) for vi in range(len(me.vertices))]
        me.attributes.new("vtmb_orig", "INT", "POINT").data.foreach_set("value", tags)
    if tags is not None:
        if TAG_CHECK_ATTR not in me.attributes:
            me.attributes.new(TAG_CHECK_ATTR, "FLOAT_VECTOR", "POINT")
        checks = tag_check_stamps(verts)
        me.attributes[TAG_CHECK_ATTR].data.foreach_set("vector", [
            c for j in tags for c in (checks[j] if j >= 0 else (0, 0, 0))])
    if mo.cloths:
        copies = {b: [j] for b, j in own.items()}
        for j, (b, _home) in enumerate(flat if runs is not None else ()):
            if b is not None:
                copies[b].append(j)
        if me.attributes.get("vtmb_cloth_particle") is not None:
            # An export while they were rigid marked their faces so.
            att = me.attributes.get(FACE_ATTR)
            for p, x in zip(me.polygons, att.data) if on_new_cloth and att is not None else ():
                if x.value < 0 and on_new_cloth.issuperset(p.vertices):
                    x.value = 0
            blender_import.stamp_cloth_faces(me, [
                {b for b, js in copies.items() if not vs.isdisjoint(js)}
                for vs in blender_import.vertices_by_cloth(mo)])
        for nth, (number, was) in enumerate(zip(numbers, was_on)):
            stamps, side = (scratch_mod._point_ints(me, cloth_mod.nth_cloth_name(name, number))
                            for name in ("vtmb_cloth_particle", "vtmb_cloth_side"))
            hanging = _stamps_of_unpinned_parts(obj, was, copies, blender_import.
                                                cloth_particle_stamps(mo, len(verts), nth))
            # One merged from several keeps the stamps it has for them all: a particle, no side.
            _restamp_cloth(me, mo, len(verts), nth, number, copies, {
                b for b in copies if b not in hanging and (
                    runs is not None or not stamps or not side or side[b] or not stamps[b])})
            _set_points(me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", number), "value", 1,
                        {b: b for b in hanging}, {b: [s] for b, s in hanging.items()})
            key = cloth_mod.nth_cloth_name(HOME_PARTICLE_KEY, number)
            if hanging and key in obj:
                in_file = list(obj[key])
                for b, s in hanging.items():
                    for j in copies[b]:
                        in_file[j] = s
                obj[key] = in_file
            if is_cloth_written:
                _mark_written_pins(obj, me, mo, len(verts), nth, number, copies)
    _set_points(me, "vtmb_uv", "vector", 2, own, [(v.uv[0], 1.0 - v.uv[1]) for v in verts])
    if me.attributes.get(MODEL_ATTR) is not None:
        number = model_number(digest, obj["vtmb_index"])
        others = scratch_mod.vertices_of_other_models(me) - set(own)
        _set_points(me, MODEL_ATTR, "value", 1,
                    {b: 0 for b in range(len(me.vertices)) if b not in others}, [[number]])
        me[MODEL_ATTR] = number
    # A placement an earlier export wrote stands between the file's normals and the mesh's.
    has_new_normals = "normals" in wrote and ("positions" in wrote or PLACEMENT_KEY not in obj)
    left_out = set()
    if has_new_normals:
        normals = [v.normal for v in verts]
        # The first copy of a vertex split at a hard edge can hold one corner's normal, and the
        # next export would settle on another from that stash.
        stash = _stashed(obj.data, NORMAL_ATTR, len(obj.data.vertices), width=3,
                         field="vector")
        if stash and runs is not None:
            num_copies = collections.Counter(b for b, _home in flat)
            settled = scratch_mod.settled_normals(obj.data, stash)
            for b, j in own.items():
                if num_copies[b] > 1:
                    normals[j] = settled[b]
        # `placed` turns the stash back itself where it moved the scene's own mesh.
        if matrix is not None and "positions" in wrote and obj.data != me:
            flat = _turned_normals(mathutils.Matrix(matrix).inverted(),
                                   [c for n in normals for c in n])
            normals = [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]
        _set_points(me, NORMAL_ATTR, "vector", 3, own, normals)
        stash_corner_angles(me)
        shown, dead = _corner_normals(me), _dead_loops(me)
        written = {b: mdl_mod.unit_normal(normals[j]) for b, j in own.items()}
        left_out = {loop.vertex_index for loop in me.loops
                    if loop.index not in dead and loop.vertex_index in written
                    and any(abs(a - b) > NORMAL_EPS for a, b in zip(
                        shown[loop.index * 3:loop.index * 3 + 3], written[loop.vertex_index]))}
        left_out.difference_update(_normals_by_object.get(obj.as_pointer(), ()))
    if has_new_home != has_new_normals:
        left_out.update(vi for p in me.polygons if not moved.isdisjoint(p.vertices)
                        for vi in p.vertices)
    _leave_out_normals(me, left_out)
    if mo.filetype == 0:
        _stamp_weights(me, own, verts)
    return None


def _slots_of_meshes(m, obj, mo, own):
    """The material slot of `obj` each mesh of `mo` is on: that of its faces, `own` being {vertex:
    its number in `mo`}, or that of its material where no face has it, else one past the last."""
    of_vertex = [k for k, x in enumerate(mo.meshes) for _ in range(x.numvertices)]
    counts = [collections.Counter() for _ in mo.meshes]
    for p in obj.data.polygons:
        ks = {of_vertex[own[vi]] if vi in own else None for vi in p.vertices}
        if len(ks) == 1 and None not in ks:
            counts[ks.pop()][p.material_index] += 1
    here = [mat.name if mat else None for mat in obj.data.materials]
    names = list(m.exported_armature.get("vtmb_skin_materials") or ())
    out = []
    for x, count in zip(mo.meshes, counts):
        ref = m.skins[0][x.material] if m.skins and x.material < len(m.skins[0]) else x.material
        name = names[ref] if 0 <= ref < len(names) else ""
        out.append(count.most_common(1)[0][0] if count
                   else here.index(name) if name in here else len(here))
    return out


def _is_cloth_marked_box_off(obj, vertices):
    """Whether an export found the Cloth box unticked by the user on the object that all the
    pinned cloth among `vertices` was on."""
    from . import blender_scratch as scratch_mod
    att = obj.data.attributes.get(BOX_OFF_ATTR)
    off = {vi for vi, x in enumerate(att.data) if x.value} if att is not None else set()
    return (not off.isdisjoint(vertices)
            and off.issuperset(scratch_mod.vertices_on_pinned_cloth(obj) & set(vertices)))


def _tick_box_of_joined_cloth(obj, own):
    """Ticks the Cloth box of `obj` where the user never set it, unless an export marked `own`,
    the vertices of the cloth joined to it, as those of one with the box unticked."""
    obj.pop("vtmb_cloth_generated", None)
    if "vtmb_cloth" not in obj or CLOTH_UNTICKED_KEY in obj and not obj["vtmb_cloth"]:
        obj["vtmb_cloth"] = int(not _is_cloth_marked_box_off(obj, own))
        obj.pop(CLOTH_UNTICKED_KEY, None)


def _add_missing_cloth_settings(obj, of_file, nth, own):
    """`of_file`, the keys an import has for the `nth` cloth object of `obj`, on `obj` where it
    has none of its own. A pin group of the user's gets the pins of the cloth, whose vertices
    are in `own`, unless it has some of them. Answers whether `obj` now has the file's numbers."""
    preset, scale, slack, sigma, group = (
        cloth_mod.nth_cloth_name("vtmb_cloth_" + key, nth)
        for key in ("preset", "scale", "slack", "sigma", "pin_group"))
    # The panel never stores the import's own group name, so an object with it had every setting
    # from an import, and a preset it lacks is one the user took off.
    if obj.get(group) != of_file[group]:
        named, of_import = map(obj.vertex_groups.get, (str(obj.get(group) or ""), of_file[group]))
        pins, imported_pins = ([] if vg is None else [
            vi for vi in own if any(g.group == vg.index for g in obj.data.vertices[vi].groups)]
            for vg in (named, of_import))
        if named is None:
            obj.pop(group, None)
        elif imported_pins and not pins:
            named.add(imported_pins, 1.0, "REPLACE")
            # Left there, they would come back once the user takes them all out of the other group.
            of_import.remove(imported_pins)
        has_preset = preset in obj
        for key, value in of_file.items():
            if key not in obj and not (has_preset and key in (scale, slack)):
                obj[key] = value
    return own.isdisjoint(_recorded_vertices(obj)) and all(
        obj.get(key) == of_file.get(key) for key in (preset, scale, slack, sigma))


def _stamp_as_model(m, obj, gi, own):
    """Gives `obj` the stamps an import of `m` puts on the object of its model at flat index
    `gi`. `own` is {vertex: its number in that model} for the vertices that were on that object.
    Answers whether the model has a cloth whose settings `obj` now shows as the file has them."""
    from . import blender_import
    from . import blender_scratch as scratch_mod
    _bi, _mi, bp, mo = mesh_mod.models_of(m)[gi]
    me, arm_obj, digest = obj.data, m.exported_armature, mdl_digest(m.d)
    has_cloth_of_user = bool(scratch_mod.vertices_on_unstamped_cloth(obj))
    unit, verts = float(arm_obj.get("vtmb_scale", 1.0) or 1.0), m.vertices(mo)
    slots, moves = _slots_of_meshes(m, obj, mo, own), slot_moves(obj)[0]
    refs = {k if moves is None else moves.get(k): int(x)
            for k, x in enumerate(obj.get("vtmb_skinrefs") or ())}
    refs.update(zip(slots, (x.material for x in mo.meshes)))
    eyes = [[slot, x.materialparam] for slot, x in zip(slots, mo.meshes) if x.materialtype == 1]
    for key in ["vtmb_appended", "vtmb_eye_slots", "vtmb_skinrefs", PLACEMENT_KEY, DIVISOR_KEY,
                OWN_FLEX_KEYS_KEY,
                *(k for k in obj.keys() if k.startswith(HOME_PARTICLE_KEY))]:
        obj.pop(key, None)
    obj["vtmb_index"], obj["vtmb_filetype"], obj[DIGEST_KEY] = gi, mo.filetype, digest
    obj["vtmb_bodypart"], obj["vtmb_model"] = bp.name, mo.name
    obj["vtmb_meshes"] = [[slot, x.numvertices] for slot, x in zip(slots, mo.meshes)]
    if eyes:
        obj["vtmb_eye_slots"] = eyes
    if all(slot in refs for slot in range(len(me.materials))):
        obj["vtmb_skinrefs"] = [refs[slot] for slot in range(len(me.materials))]
    stamp_slots(obj)
    home, rel = [c for v in verts for c in v.pos], placement_on(arm_obj, obj)
    if unit != 1.0:
        obj[DIVISOR_KEY] = unit
        rel = mathutils.Matrix.Scale(1.0 / unit, 4) @ (rel or mathutils.Matrix())
    if rel is not None and rel.determinant():
        home = _moved_points(rel.inverted(), home)
        obj[PLACEMENT_KEY] = [c for row in rel for c in row]
    obj["vtmb_orig_co"] = home
    obj[HOME_UV_KEY] = [c for v in verts for c in (v.uv[0], 1.0 - v.uv[1])]
    if has_shape_keys(obj):
        blender_import.stamp_flex_keys(obj, {**blender_import.named_flex_keys(mo),
                                             **stamped_flex_keys(obj)})
    cloths = [c for c in mo.cloths if c.row == 0]
    if cloths:
        _tick_box_of_joined_cloth(obj, own)
    is_as_in_file = bool(cloths and obj["vtmb_cloth"])
    numbers = scratch_mod.numbers_of_file_cloths(obj, len(cloths), own)
    for nth, (number, c) in enumerate(zip(numbers, cloths)):
        _take_exported_sigma(me, c, number, own)
        of_file = _settings_in_file(me, c, verts, number, own)
        if has_cloth_of_user and number:
            obj[cloth_mod.nth_cloth_name(SETTINGS_MODEL_KEY, number)] = model_number(digest, gi)
        elif has_cloth_of_user:
            # The first cloth's settings are those of the one the user made.
            of_file, is_as_in_file = {"vtmb_cloth_pin_group": scratch_mod.PIN_GROUP}, False
        is_as_in_file &= _add_missing_cloth_settings(obj, of_file, number, own)
        obj[cloth_mod.nth_cloth_name(HOME_PARTICLE_KEY, number)] = (
            blender_import.cloth_particle_stamps(mo, len(verts), nth))
    number = model_number(digest, gi)
    settings_model = obj.pop(SETTINGS_MODEL_KEY, me.get(MODEL_ATTR) or 0)
    if not is_as_in_file and settings_model != number:
        obj[SETTINGS_MODEL_KEY] = settings_model
    layer = uv_layer_of(obj)[0]
    if layer is not None and "vtmb_uv_layer" not in obj:
        obj["vtmb_uv_layer"] = layer.name
    if "vtmb_addon_version" not in obj:
        # Every addon that numbers vertices per model writes the pin group as this one does.
        obj["vtmb_addon_version"] = blender_import._addon_version()
    me["vtmb_model_name"], me["vtmb_model_label"] = mo.name, me.name
    me[MODEL_ATTR], me[SMOOTH_KEY] = number, True
    return is_as_in_file


def _digests_of_donor_and_source(arm_obj, m=None):
    """The `mdl_digest` of the donor `m` and of the file that `arm_obj` was imported from."""
    out = [] if m is None else [_file_digest(m)]
    try:
        with open(str(arm_obj.get("vtmb_source") or ""), "rb") as f:
            out.append(mdl_digest(f.read()))
    except OSError:
        pass
    return out


def stamp_missing_model_numbers(arm_obj, objs, m=None):
    """Gives the mesh of each of `objs` that an import before `MODEL_ATTR` made the number of its
    model, where a join left it no vertex of its own. Without it, `vertices_of_other_models` finds
    none there. An object without `DIGEST_KEY` gets the number its model has in the donor `m` or
    in the armature's file where a vertex has that number, and else -1, which no model has."""
    from . import blender_scratch as scratch_mod
    for obj in objs:
        me = obj.data
        numbers = scratch_mod._point_ints(me, MODEL_ATTR)
        if (numbers and 0 not in numbers and me.get(MODEL_ATTR) is None and me.library is None
                and obj.get("vtmb_index") is not None):
            digest, index = obj.get(DIGEST_KEY), obj["vtmb_index"]
            me[MODEL_ATTR] = model_number(digest, index) if digest is not None else next(
                (x for x in (model_number(y, index)
                             for y in _digests_of_donor_and_source(arm_obj, m))
                 if x in numbers), -1)


def take_over_joined_models(m, source):
    """An object that no file holds, or whose model an export appended, becomes the object of the
    model whose object was joined into it, as if the join had been made the other way round. A
    join keeps the other object's numbers on its vertices and drops the rest of its stamps, its
    Cloth settings too. Answers [(object name, model name)] of those that now show the settings
    of a cloth as the file has them."""
    from . import blender_scratch as scratch_mod
    arm_obj = getattr(m, "exported_armature", None)
    if arm_obj is not None:
        stamp_missing_model_numbers(arm_obj, owned_meshes(arm_obj), m)
    pieces = [] if arm_obj is None else [
        o for o in owned_meshes(arm_obj)
        if (o.get("vtmb_appended") or o.get("vtmb_index") is None) and o.data.library is None
        and not _mesh_sharers(o) and scratch_mod.vertices_of_other_models(o.data)]
    if not pieces:
        return []
    with_cloth, models = [], mesh_mod.models_of(m)
    digest, claimed = mdl_digest(m.d), _model_claims(m, source)
    without_object = {model_number(digest, gi): gi for gi, (bi, mi, _bp, mo) in enumerate(
        models) if (bi, mi) not in claimed and mo.numvertices}
    for obj in sorted(pieces, key=lambda o: o.name):
        me, found = obj.data, {}
        tags, checks = (scratch_mod._point_ints(me, "vtmb_orig"),
                        scratch_mod._point_vectors(me, TAG_CHECK_ATTR, 3))
        numbers = scratch_mod._point_ints(me, MODEL_ATTR) if tags and checks else ()
        for vi, number in enumerate(numbers):
            if number in without_object and round(checks[vi][0]) == tag_check(tags[vi]):
                found.setdefault(number, {})[vi] = tags[vi]
        if found:
            number, was = max(found, key=lambda x: len(found[x])), obj.get("vtmb_index")
            gi = without_object.pop(number)
            if _stamp_as_model(m, obj, gi, found[number]):
                with_cloth.append((obj.name, models[gi][3].name))
            meshes = volume_model_meshes(arm_obj)[0]
            _attach_volumes(arm_obj, obj, [
                o for o in arm_obj.children_recursive if o.library is None
                and o.get("vtmb_cloth_volume_model") is not None
                and (o[VOLUME_MESH_KEY] == obj if VOLUME_MESH_KEY in o
                     else o["vtmb_cloth_volume_model"] == was and was not in meshes)])
    return with_cloth


def add_settings_of_joined_cloth(objs):
    """Gives each of `objs` with no imported cloth of its own the Cloth settings that the file has
    for the garment joined into it, as `take_over_joined_models` does where the garment's own
    object is gone, and answers as that does. If its file can't be read, it gives the box and pins
    alone, and so it does for the first cloth where the user made one on the object."""
    from . import blender_scratch as scratch_mod
    with_cloth = []
    for obj in objs:
        me = obj.data
        if (obj.library is not None or me.library is not None or SETTINGS_MODEL_KEY in obj
                or obj.get("vtmb_cloth_pin_group") == scratch_mod.PIN_GROUP
                or any(k.startswith(HOME_PARTICLE_KEY) for k in obj.keys())):
            continue
        rigid, on_cloth = scratch_mod.vertices_on_rigid_faces(me), {}
        for nth in itertools.count():
            stamps = scratch_mod._point_ints(
                me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
            if stamps is None:
                break
            vertices = {vi for vi, s in enumerate(stamps) if s} - rigid
            if vertices:
                on_cloth[nth] = vertices
        if not on_cloth:
            continue
        numbers = scratch_mod._point_ints(me, MODEL_ATTR) or [0] * len(me.vertices)
        number = collections.Counter(
            numbers[vi] for vertices in on_cloth.values() for vi in vertices).most_common(1)[0][0]
        own = (set().union(*on_cloth.values()) if not number else
               {vi for vi, x in enumerate(numbers) if x == number})
        model, cloths, verts = _models_with_cloth({number}).get(number, (None, (), ()))
        settings = {}
        for nth, c in zip(scratch_mod.numbers_of_file_cloths(obj, len(cloths), own), cloths):
            _take_exported_sigma(me, c, nth, own)
            settings[nth] = _settings_in_file(me, c, verts, nth, own)
        is_in_file = bool(settings)
        has_cloth_of_user = bool(scratch_mod.vertices_on_unstamped_cloth(obj))
        for nth in on_cloth if not is_in_file else (0,) if has_cloth_of_user else ():
            settings[nth] = {cloth_mod.nth_cloth_name("vtmb_cloth_pin_group", nth):
                             cloth_mod.nth_cloth_name(scratch_mod.PIN_GROUP, nth)}
        _tick_box_of_joined_cloth(obj, own)
        is_as_in_file = all([_add_missing_cloth_settings(obj, of_file, nth, own)
                             for nth, of_file in settings.items()])
        is_as_in_file = is_as_in_file and is_in_file and not has_cloth_of_user
        obj[SETTINGS_MODEL_KEY] = number if is_as_in_file else -1
        for nth in settings if is_in_file and has_cloth_of_user else ():
            if nth:
                obj[cloth_mod.nth_cloth_name(SETTINGS_MODEL_KEY, nth)] = number
        if is_as_in_file and obj["vtmb_cloth"]:
            with_cloth.append((obj.name, model))
    return with_cloth


def number_joined_vertices(m, source):
    """A piece separated, exported as a model of its own and joined back has that model's tags,
    so its vertices would be written as new ones. Each one still standing where the file holds a
    vertex that no other has the tag of, with its UV, normal and material, gets that tag, and
    those on the cut get the tags of the vertices they were cut from, as a split leaves them.
    A vertex merged from several at one place gets the tag of the first of them. It counts as
    added where they had several UVs or normals, since its corners then still have these.
    The flip bits set on the piece meanwhile stay. So does the piece's place where the mesh it is
    joined to was moved in Object mode since, so each vertex is looked for there too."""
    from . import blender_scratch as scratch_mod
    take_over_joined_models(m, source)
    digest, models = mdl_digest(m.d), {(b, i): mo for b, i, _bp, mo in mesh_mod.models_of(m)}
    if getattr(m, "exported_armature", None) is not None:
        attach_joined_volumes(m.exported_armature, owned_meshes(m.exported_armature), digest)
    for key, obj in mesh_objects(m, source).items():
        me, mo = obj.data, models[key]
        scratch_mod.mark_vertices_with_cancelled_normals(obj)
        tags, home = scratch_mod.stamped_tags(me), list(obj.get("vtmb_orig_co") or ())
        spec, moves = obj.get("vtmb_meshes") or (), slot_moves(obj)[0]
        if (-1 not in (tags or ()) or obj.get(DIGEST_KEY) != digest
                or me.library is not None or not home or len(home) != 3 * mo.numvertices
                or [int(n) for _s, n in spec] != [x.numvertices for x in mo.meshes]
                or _has_sharer_numbered_otherwise(obj)):
            continue
        _take_applied_transform(obj)
        homes = [list(obj["vtmb_orig_co"])]
        uvs, stash = (scratch_mod._point_vectors(me, name, width)
                      for name, width in (("vtmb_uv", 2), (NORMAL_ATTR, 3)))
        averaged = scratch_mod.vertices_with_averaged_tags(me)
        made_from = scratch_mod.file_vertices_merged(obj, me)
        # A copy moved elsewhere can still have the tag of a vertex that a merge took.
        taken = set().union(*made_from.values())
        tags = [-1 if j in taken else j for j in tags]
        unclaimed = set(range(mo.numvertices)).difference(tags)
        if not unclaimed or uvs is None or stash is None:
            continue
        verts = m.vertices(mo)
        file_uvs = [(v.uv[0], 1.0 - v.uv[1]) for v in verts]
        normals = [c for v in verts for c in v.normal]
        if obj.get(PLACEMENT_KEY) is not None:
            normals = _turned_normals(_file_placement(obj).inverted(), normals)
        moved_home = _places_before_move(obj, m, key)
        if moved_home is not None:
            homes.append(moved_home)
        normals = [tuple(normals[i:i + 3]) for i in range(0, len(normals), 3)]
        slots = [int(s) if moves is None else moves.get(int(s)) for s, n in spec for _ in range(n)]
        slots_of = {}
        for p in me.polygons:
            for vi in p.vertices:
                slots_of.setdefault(vi, set()).add(p.material_index)
        own, merged, used = {}, {}, set()
        for vi, js in made_from.items():
            js = [j for j in js if slots[j] in slots_of.get(vi, slots)]
            num = min(set(js) - used, default=None)
            if num is not None:
                own[vi], merged[vi] = num, js
                used.add(num)
        added = {vi for vi, js in merged.items() if any(
            max(abs(a - b) for a, b in zip(file_uvs[j], file_uvs[js[0]])) > UV_TOL
            or not mdl_mod.is_same_normal(normals[j], normals[js[0]]) for j in js)}
        joined = {vi for vi, tag in enumerate(tags) if tag < 0 and vi not in merged}
        tree = mathutils.kdtree.KDTree(len(joined))
        for vi in joined:
            tree.insert(me.vertices[vi].co, vi)
        tree.balance()

        def joined_at(co, j):
            return [vi for _co, vi, _d in tree.find_range(co, scratch_mod.HOME_TOL)
                    if vi not in own and slots[j] in slots_of.get(vi, ())
                    and all(abs(a - b) <= UV_TOL * max(1.0, abs(b))
                            for a, b in zip(uvs[vi], file_uvs[j]))
                    and all(abs(a - b) <= NORMAL_EPS for a, b in zip(
                        mdl_mod.unit_normal(stash[vi]), mdl_mod.unit_normal(normals[j])))]

        for home in homes:
            for j in sorted(unclaimed.difference(used, own.values())):
                at = joined_at(home[j * 3:j * 3 + 3], j)
                if at:
                    own[min(at)] = j
        if not own:
            continue
        copied = {vi: 0 for vi, j in enumerate(scratch_mod._point_ints(me, "vtmb_orig"))
                  if vi not in own and (j in taken or vi in averaged)}
        _set_points(me, "vtmb_orig", "value", 1, copied, [[-1]])
        _set_points(me, TAG_CHECK_ATTR, "vector", 3, copied, [(0.0, 0.0, 0.0)])
        for j, vi in (scratch_mod.identity_map(obj, me) or {}).items():
            places = me.vertices[vi].co, *(home[j * 3:j * 3 + 3] for home in homes[1:])
            at = {x for co in places for x in joined_at(co, j)} if j < len(verts) else ()
            if at:
                own.update((copy, j) for copy in at)
                # `identity_map` tells copies by stashes equal to the bit.
                file_uvs[j], normals[j] = uvs[vi], stash[vi]
        _set_points(me, "vtmb_orig", "value", 1, own, [[j] for j in range(len(verts))])
        _set_points(me, TAG_CHECK_ATTR, "vector", 3, own, tag_check_stamps(verts))
        _set_points(me, MODEL_ATTR, "value", 1, {vi: 0 for vi in own}, [[me.get(MODEL_ATTR, 0)]])
        if added and ADDED_ATTR not in me.attributes:
            me.attributes.new(ADDED_ATTR, "INT", "POINT")
        _set_points(me, ADDED_ATTR, "value", 1, {vi: int(vi in added) for vi in own}, [[0], [1]])
        _set_points(me, "vtmb_uv", "vector", 2, own, file_uvs)
        _set_points(me, NORMAL_ATTR, "vector", 3, own, normals)
        if mo.filetype == 0:
            _stamp_weights(me, own, verts)
        copies = {vi: [j] for vi, j in enumerate(tags) if j >= 0}
        copies.update((vi, merged.get(vi, [j])) for vi, j in own.items())
        for nth, number in enumerate(scratch_mod.numbers_of_file_cloths(
                obj, sum(c.row == 0 for c in mo.cloths))):
            flip_name, side_name = (cloth_mod.nth_cloth_name(name, number)
                                    for name in ("vtmb_cloth_flip", "vtmb_cloth_side"))
            flips, sides = (scratch_mod._point_ints(me, name) for name in (flip_name, side_name))
            _restamp_cloth(me, mo, len(verts), nth, number, copies, own)
            if flips and sides:
                in_file = scratch_mod._point_ints(me, side_name)
                # A vertex on no side of a cloth has a bit only where the user set it.
                _set_points(me, flip_name, "value", 1, {
                    vi: vi for vi in own if vi not in merged and in_file[vi]
                    and (sides[vi] or flips[vi])}, [[bool(x)] for x in flips])
    for key, obj in mesh_objects(m, source).items():
        if (models[key].cloths and obj.get(DIGEST_KEY) == digest and obj.data.library is None
                and not _has_sharer_numbered_otherwise(obj)):
            _number_cut_pins_on_garment(obj, m, key, models[key])


def _file_placement(obj):
    """The 4x4 at which the file holds the mesh of `obj`."""
    held = obj.get(PLACEMENT_KEY)
    return (mathutils.Matrix() if held is None
            else mathutils.Matrix([held[i:i + 4] for i in range(0, 16, 4)]))


def _places_before_move(obj, m, key):
    """The place in the mesh of `obj` where the armature has each vertex of the file's model `key`,
    flat, or None where `obj` was not moved in Object mode since the file was written."""
    arm_obj = getattr(m, "exported_armature", None)
    if arm_obj is None:
        return None
    rel = _placement_in_file_units(obj, placement_on(arm_obj, obj), _flat_positions(
        m, *key), float(arm_obj.get("vtmb_scale", 1.0) or 1.0)) or mathutils.Matrix()
    held = _file_placement(obj)
    if not rel.determinant() or not is_moved_from(rel.inverted(), held):
        return None
    return _moved_points(rel.inverted() @ held, list(obj["vtmb_orig_co"]))


def _number_cut_pins_on_garment(obj, m, key, mo):
    """Where a garment was separated and joined back to a body moved in Object mode meanwhile, a
    pinned vertex on the cut has a copy on each, now apart, with one number of the file. Only the
    garment's keeps it, and the body's counts as added: a pin on the body would be on no cloth
    face, and no face of the cloth could be written."""
    from . import blender_scratch as scratch_mod
    me = obj.data
    tags, is_pinned = scratch_mod.stamped_tags(me), {}
    for ms in mo.meshes:
        for v, (column, p, _is_flipped) in (ms.clothbind[0] if ms.clothbind else {}).items():
            is_pinned[ms.vertexoffset + v] = p < next((
                c.numfixed for c in mo.cloths if c.row == 0 and c.col == column), 0)
    copies = {}
    for vi, j in enumerate(tags or ()):
        if is_pinned.get(j):
            copies.setdefault(j, []).append(vi)
    copies = {j: vs for j, vs in copies.items() if len(vs) > 1}
    if not copies or len(obj.get("vtmb_orig_co") or ()) != 3 * mo.numvertices:
        return
    _take_applied_transform(obj)
    home, moved_home = list(obj["vtmb_orig_co"]), _places_before_move(obj, m, key)
    if moved_home is None:
        return
    on_cloth = {vi for p in me.polygons
                if any(is_pinned.get(tags[vi]) is False for vi in p.vertices) for vi in p.vertices}

    def at(places, j, vs):
        co = mathutils.Vector(places[j * 3:j * 3 + 3])
        return {vi for vi in vs if (me.vertices[vi].co - co).length <= scratch_mod.HOME_TOL}

    added = {}
    for j, vs in copies.items():
        left = at(home, j, vs)
        if at(moved_home, j, vs) & on_cloth and left.isdisjoint(on_cloth):
            added.update(dict.fromkeys(left, 0))
    _set_points(me, "vtmb_orig", "value", 1, added, [[-1]])
    _set_points(me, TAG_CHECK_ATTR, "vector", 3, added, [(0.0, 0.0, 0.0)])


def _stamp_weights(me, own, verts):
    _set_points(me, SKIN_ATTR, "color", 4, own, [[float(b) for b in v.bones] for v in verts])
    _set_points(me, WEIGHT_ATTR, "color", 4, own, [v.weights for v in verts])
    _set_points(me, COUNT_ATTR, "value", 1, own, [[v.numbones] for v in verts])


def _stamps_of_unpinned_parts(obj, was, copies, stamps):
    """{vertex: stamp} for each part of the cloth `was`, `stamped_particles`' before this export,
    that the file has no particle for, since no pin held it. With them an export after it is
    joined back makes it cloth again. They are past the numbers `stamps` has for the file's."""
    from . import blender_scratch as scratch_mod
    in_file = {b for b, js in copies.items() if any(stamps[j] for j in js)}
    if not was or all(b in in_file or was[b] == 0 for b in copies):
        return {}
    out, number = {}, max(stamps)
    for part in scratch_mod.cloth_parts(obj, was):
        if len(part) < 3 or any(not in_file.isdisjoint(vs) for vs in part):
            continue
        for vs in part:
            number += 1
            out.update((v, number) for v in vs if v in copies)
    return out


def _restamp_cloth(me, mo, nvert, nth, number, copies, only=None):
    """The stamps of the model's `nth` cloth on each vertex of `me`: its particle, side and
    flip bit, under `cloth.nth_cloth_name`'s names for `number`. `copies` lists the file
    vertices written from it, and any one of them can be the anchor of a pin that moves nothing,
    while the others have no particle. A vertex written with and without the bit has no side, as
    `cloth_flip_bits` keeps the file's bits then.
    `only`, where given, holds the vertices to stamp."""
    from . import blender_import
    stamps = blender_import.cloth_particle_stamps(mo, nvert, nth)
    only = copies if only is None else only
    own = {b: max(js, key=lambda j: stamps[j] > 0) for b, js in copies.items() if b in only}
    _set_points(me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", number), "value", 1, own,
                [[x] for x in stamps])
    c = [c for c in mo.cloths if c.row == 0][nth]
    bound = {e.vertexoffset + v: (p, flip) for e in mo.meshes if e.clothbind
             for v, (col, p, flip) in e.clothbind[0].items() if col == c.col}
    own = {b: [bound[j] for j in js if j in bound] for b, js in copies.items()}
    both = {b for b, rows in own.items() if len({flip for _p, flip in rows}) > 1}
    particles = [own[b][0][0] if own.get(b) else None for b in range(len(me.vertices))]
    flips = [bool(own.get(b)) and b not in both and own[b][0][1]
             for b in range(len(me.vertices))]
    _set_points(me, cloth_mod.nth_cloth_name("vtmb_cloth_flip", number), "value", 1,
                {b: b for b in only if own.get(b)}, [[x] for x in flips])
    sides = blender_import.cloth_side_stamps(me, particles, c.faces, flips)
    _set_points(me, cloth_mod.nth_cloth_name("vtmb_cloth_side", number), "value", 1,
                {b: b for b in only}, [[0 if b in both else x] for b, x in enumerate(sides)])


def _mark_written_pins(obj, me, mo, nvert, nth, number, copies):
    """`CLOTH_PIN_ATTR` on the vertices of `obj` for the pins of the model's `nth` cloth."""
    from . import blender_import
    from . import blender_scratch as scratch_mod
    marks = blender_import.cloth_pin_stamps(mo, nvert, nth)
    pinned, every = scratch_mod._pinned_vertices(obj, number), range(len(me.vertices))
    name = cloth_mod.nth_cloth_name(CLOTH_PIN_ATTR, number)
    was, written = scratch_mod._point_ints(me, name), []
    for b in every:
        mark = max((marks[j] for j in copies.get(b, ())), default=0)
        written.append([mark if b in pinned else -1 if not mark and was and was[b] else 0])
    _set_points(me, name, "value", 1, {b: b for b in every}, written)
    group = str(obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_pin_group", number))
                or cloth_mod.nth_cloth_name(scratch_mod.PIN_GROUP, number))
    obj[cloth_mod.nth_cloth_name(MARKED_GROUP_KEY, number)] = group


def _stamp_added_slots(obj, added):
    """The stamped index of the slot of each (slot, skinref) in `added`, a slot the import
    did not stamp getting the name, faces and skinref an import would stamp. The skinref is
    None where the slot has none yet."""
    moves = slot_moves(obj)[0]
    if moves is None:
        return [slot for slot, _ref in added]
    mats, now = obj.data.materials, _unmoved_slot_faces(obj)
    names = [str(x) for x in obj["vtmb_slot_mats"]]
    faces = [float(x) for x in obj.get("vtmb_slot_faces") or ()]
    refs = dict(enumerate(int(x) for x in obj.get("vtmb_skinrefs") or ()))
    stamped = {at: k for k, at in moves.items() if at is not None}
    for slot, ref in added:
        if slot not in stamped:
            stamped[slot] = k = len(names)
            names.append(mats[slot].name if slot < len(mats) and mats[slot] else "")
            if len(faces) == 4 * k:
                faces.extend(now[slot] if slot < len(now) else (0.0,) * 4)
        if ref is not None:
            refs[stamped[slot]] = ref
    if added:
        obj["vtmb_slot_mats"], obj["vtmb_slot_faces"] = names, faces
        # A slot's index is its place in the list, so the list ends at the first without one.
        obj["vtmb_skinrefs"] = [refs[k] for k in itertools.takewhile(
            refs.__contains__, itertools.count())]
    return [stamped[slot] for slot, _ref in added]


def _set_points(me, name, field, width, own, values):
    """`name` of each Blender vertex in `own` set to its file vertex's `values`."""
    att = me.attributes.get(name)
    if att is None or att.domain != "POINT" or len(att.data) != len(me.vertices):
        return
    zero = 0 if field == "value" else 0.0
    buf = [zero] * (width * len(me.vertices))
    att.data.foreach_get(field, buf)
    for b, j in own.items():
        buf[b * width:(b + 1) * width] = list(values[j])
    att.data.foreach_set(field, buf)


def widen_skin_table(d, arm_obj):
    """The columns an append added to the file's skin table, added to the armature's.

    A slot stamped with a position past the armature's table was otherwise read by the
    family switch as a record index, which put another record's material on the new mesh
    and the export then renamed its record to match. `_skin_ref` appends each column
    drawing one record in every family, so row 0 names it.
    """
    table, names, _nfile = skin_table(arm_obj)
    if not table or not d.skin or len(d.skin[0]) <= len(table[0]):
        return 0
    if "vtmb_skin_textures" not in arm_obj:
        arm_obj["vtmb_skin_textures"] = len(names)
    w = len(table[0])
    for c in range(w, len(d.skin[0])):
        name = d.textures[d.skin[0][c]].name
        if name not in names:
            names.append(name)
        for row in table:
            row.append(names.index(name))
    arm_obj["vtmb_skin_table"] = [r for row in table for r in row]
    arm_obj["vtmb_skin_refs"] = len(table[0])
    arm_obj["vtmb_skin_materials"] = names
    return len(d.skin[0]) - w


def renamed_model(obj, written=()):
    """The name Blender now gives the mesh datablock of `obj`, or None where nobody renamed it.
    The number of a copied or appended datablock is Blender's, and it stays where another of
    the objects `written` came from the same model, since each needs a name.

    The import puts `mstudiomodel_t.name` on the datablock and stashes both what the file
    said and what Blender actually assigned, because Blender caps a datablock name at 63
    bytes and suffixes a duplicate: 3 of the corpus's 4567 model names are over 63 and 14
    repeat inside one file. Comparing against what was assigned is therefore the only way
    to tell a rename from Blender's own bookkeeping, and a datablock with no stash, which
    is a mesh the user put on the object, is left alone rather than guessed at.
    """
    me = _scene_mesh(obj)
    label = me.get("vtmb_model_label")
    if label in (None, me.name):
        return None
    name, number = re.fullmatch(r"(.*?)(\.\d{3})?", me.name, re.DOTALL).groups()
    if number and name == re.sub(r"\.\d{3}$", "", label) and not any(
            o != obj and o.get("vtmb_model") == obj.get("vtmb_model") for o in written):
        return None
    return me.name


def renamed_models(m, source):
    """{(bodypart, model): `renamed_model`} for the mesh datablocks renamed. In a copy, a
    datablock nobody renamed since gives its imported name where the copy has another."""
    out, is_copy = {}, is_own_copy(m)
    for (bi, mi), obj in mesh_objects(m, source).items():
        name = renamed_model(obj)
        if is_copy and name is None:
            name = _scene_mesh(obj).get("vtmb_model_name")
            if name == m.bodyparts[bi].models[mi].name:
                continue
        if name is not None:
            out[bi, mi] = str(name)
    return out


def _model_name_within_field(name, was=None):
    """`name`, or after asking, the first 127 bytes of it, which `mstudiomodel_t.name`
    holds with its terminator, or what `model_name_in_file_letters` gives. `was` is the name
    in the file. Blender 5.3 keeps a datablock name of 200 bytes."""
    name = model_name_in_file_letters(name, was)
    b = name.encode("latin-1")
    if len(b) <= 127:
        return name
    cut = b[:127].decode("latin-1")
    ask("model_name_too_long", name,
        "model name %r is %d bytes, and the file has room for 127"
        % (name, len(b)),
        [("cut", "Write the name cut to 127 bytes",
          "The model is named %r in the file, and the rest is written as the scene has it"
          % cut)])
    return cut


def renamed_bodyparts(m, source):
    """{bodypart index: the name the scene now gives it} for the bodyparts renamed.

    The import stamps `mstudiobodyparts_t`'s name as `vtmb_bodypart` on each object of the
    bodypart, and the panel renames them together. Two objects of one bodypart giving it two
    new names cannot both be written.
    """
    got = {}
    for (bi, _mi), obj in mesh_objects(m, source).items():
        name = obj.get("vtmb_bodypart")
        if name is None:
            continue
        if str(name) != m.bodyparts[bi].name:
            got.setdefault(bi, {}).setdefault(str(name), []).append(obj.name)
    out = {}
    for bi, names in sorted(got.items()):
        if len(names) > 1:
            ask("renamed_bodyparts", m.bodyparts[bi].name,
                "bodypart %r is renamed %s; a bodypart has one name, and the Bodypart "
                "field sets it on every object of the bodypart at once"
                % (m.bodyparts[bi].name,
                   listed(("%r by %s" % (n, listed(sorted(objs)))
                           for n, objs in sorted(names.items())), "; ")),
                [("keep", "Keep the file's name", "Neither rename is written")])
            continue
        out[bi] = next(iter(names))
    return out


def _per_vertex(me, count, get, skip=None):
    """Every distinct per-loop value each vertex carries, as a list per vertex."""
    out = [[] for _ in range(count)]
    for loop in me.loops:
        if skip and loop.index in skip:
            continue
        out[loop.vertex_index].append(get(loop))
    return out


def _dead_loops(me):
    """Loops whose corner normal is not a reading of anything: those on a face with no area,
    and those whose normal is not of length 1, as on a face of 1e-12.

    Blender builds each corner's normal space from the face normal, and a face whose
    corners coincide has none -- it falls back to (0, 0, 1), and the custom normal decoded
    against that space comes back with every component perpendicular to it gone and its
    length short of 1. Measured on `heather_3.mdl`: a face with all three corners at
    (23.32, 1.721, 45.727) turns (0.07721, 0.10293, -0.99169) into (0, 0, -0.99168).
    """
    out = set()
    for p in me.polygons:
        if p.area == 0.0:
            out.update(p.loop_indices)
    normals = _corner_normals(me)
    out.update(i for i in range(len(me.loops))
               if abs(sum(c * c for c in normals[i * 3:i * 3 + 3]) - 1.0) > 1e-3)
    return out


def uv_layer_of(obj):
    """(the layer holding the file's UVs, the layers ignored, the import's layer if it is
    no longer the first).

    The format stores one UV per vertex, so a second layer is a Blender-side working set
    and cannot reach the file. The first layer is the file's: the import made it on a fresh
    mesh and Blender has no operator that reorders UV layers, only ones that append and
    delete. The active layer is not it -- `mesh.uv_texture_add`, which the + button in the
    UV Maps panel runs, makes the layer it adds active.

    `vtmb_uv_layer` is not resolved through, only compared: the same operator names its
    layer `UVMap` too, so once the import's layer has been renamed the stamp matches the
    new one instead. It answers whether the import's layer is still the first, and a
    mismatch is a rename or a delete either way.
    """
    me = obj.data
    layers = list(me.uv_layers)
    if not layers:
        return None, [], None
    use = layers[0]
    want = obj.get("vtmb_uv_layer")
    lost = None if want is None or str(want) == use.name else str(want)
    return use, [x.name for x in layers[1:]], lost


def _one_uv(me, count, uv_layer):
    """One UV per vertex, refusing a vertex whose loops disagree.

    The refusal is unreachable: `_must_rebuild` tests the same vertices against the same
    UV_TOL under the same `"uvs" in fields` gate and routes a disagreement to the split
    path before this runs. It stands as the precondition of the in-place path rather than
    as a limit -- the format spells a seam by duplicating the vertex, and the rebuild does.
    """
    per = _per_vertex(me, count, lambda l: tuple(uv_layer.data[l.index].uv))
    split = [i for i, vs in enumerate(per)
             if any(max(abs(a - b) for a, b in zip(vs[0], v)) > UV_TOL for v in vs)]
    if split:
        raise SceneRefused("%s: %d vertices carry more than one UV (first is vertex %d), "
                           "which the format can only store by splitting the vertex and "
                           "that would change the vertex count"
                           % (me.name, len(split), split[0]))
    return [vs[0] if vs else None for vs in per]


def _live_normals(me):
    """The corner normals of each vertex of `me`, less those `_dead_loops` names."""
    nor = _corner_normals(me)
    return _per_vertex(me, len(me.vertices),
                       lambda loop: tuple(nor[loop.index * 3:loop.index * 3 + 3]),
                       skip=_dead_loops(me))


def _vertices_off_by_rounding(me, stash, live):
    """The vertices of `live`, `_live_normals` of `me`, that a copy of `me` shows the same once
    it takes the normals of `stash`, though both are more than NORMAL_NOISE off `stash`."""
    def is_apart(a, b, eps):
        return any(abs(x - y) > eps for x, y in zip(a, b))

    far = [vi for vi, corners in enumerate(live) if stash[vi] and any(stash[vi]) and any(
        is_apart(n, mdl_mod.unit_normal(stash[vi]), NORMAL_NOISE) for n in corners)]
    if not far:
        return set()
    copied = me.copy()
    try:
        copied.normals_split_custom_set([stash[loop.vertex_index] or (0.0, 0.0, 0.0)
                                         for loop in me.loops])
        shown = _live_normals(copied)
    finally:
        bpy.data.meshes.remove(copied)
    # Object > Apply sets each normal again, which moves it by one more rounding.
    return {vi for vi in far if len(shown[vi]) == len(live[vi])
            and not any(is_apart(a, b, 1e-3) for a, b in zip(shown[vi], live[vi]))}


def _one_normal(me, count, stash):
    """One normal per vertex, how many came from Blender rather than `stash`, and how many
    were edited by too little to be told from the round trip's error.

    Averaging the corners is only ever a fallback: the round trip through custom split
    normals is lossy, so a vertex still within NORMAL_EPS of the normal the importer
    stashed is written back exactly instead of being degraded by re-export.  The file's own
    length stays with it, Blender's corner normals all being of length 1.

    An exactly-zero stash is kept wherever the import stamped the vertex.  3021 vertices
    over 71 corpus files carry one, Blender hands back (0, 0, 1) for them, and no average can
    be within NORMAL_EPS of zero, so the test above would replace every one.

    Corners on a face with no area are left out of the average, and a vertex that has no
    other corner keeps its stash.  `_dead_loops` is what they are; five of `heather_3`'s
    8388 vertices sit on nothing else, and averaging what Blender hands back for them
    writes a normal 7.392 deg from the file's.

    A mesh that `placed` moved is compared as it was before the move.
    """
    def corner(l):
        return tuple(me.corner_normals[l.index].vector)

    def unit_mean(vs):
        avg = [sum(v[c] for v in vs) / len(vs) for c in range(3)]
        n = math.sqrt(sum(x * x for x in avg)) or 1.0
        return tuple(x / n for x in avg)

    if stash:
        from .blender_scratch import unstamped_vertices
        unstamped = unstamped_vertices(me)
        stash = [None if i in unstamped else n for i, n in enumerate(stash)]
    dead = _dead_loops(me)
    per = _per_vertex(me, count, corner, skip=dead)
    every = _per_vertex(me, count, corner) if dead else per
    unmoved, live, rounded = _normals_before_move.get(me.as_pointer(), (stash, per, None))
    out, edited, near = [], 0, []
    for i, vs in enumerate(per):
        if not vs and stash and stash[i]:
            out.append(stash[i])
            continue
        # With no stash there is nothing better to hand back than what Blender says, bad
        # normal space and all: a scratch model has no file normal to keep.
        vs = vs or every[i]
        if not vs:
            out.append(None)
            continue
        avg = unit_mean(vs)
        dev = None
        if stash and stash[i]:
            now, was = (unit_mean(live[i]), unmoved[i]) if live[i] else (avg, stash[i])
            dev = max(abs(a - b) for a, b in zip(now, mdl_mod.unit_normal(was)))
        if dev is not None and (stash[i] == (0.0, 0.0, 0.0) or dev <= NORMAL_EPS):
            out.append(stash[i])
            if stash[i] != (0.0, 0.0, 0.0) and dev > NORMAL_NOISE:
                near.append(i)
        else:
            out.append(avg)
            edited += 1
    if near and rounded is None:
        rounded = _vertices_off_by_rounding(me, stash, per)
    return out, edited, sum(i not in rounded for i in near)


def _stashed(me, name, count, width=4, field="color"):
    """An attribute the importer wrote, as one tuple per vertex."""
    att = me.attributes.get(name)
    if att is None or len(att.data) != count:
        return None
    flat = [0.0] * (count * width)
    att.data.foreach_get(field, flat)
    return [tuple(flat[i * width:i * width + width]) for i in range(count)]


def _skinning(weights, bones):
    """What a record would skin by: its four stored weights against their bones, as a
    multiset, with the unweighted slots left out.

    Four, not the three `u8_weights` returns -- the fourth is the shortfall and pairing
    three bytes against four bones drops slot 3 from the comparison entirely. Unweighted
    slots are left out because their bone index is whatever studiomdl left there and no
    reconstruction can produce it.
    """
    q = mesh_mod.u8_weights(weights)
    q.append(255 - sum(q))
    return sorted((x, bone) for x, bone in zip(q, bones) if x)


def _weighted_slots(weights, bones):
    """((slot, bone), ...) for each slot a record weights. A donor `.vtx` record pairs its
    bone slot i with weight i of the `.mdl` vertex (BUGS 197)."""
    q = mesh_mod.u8_weights(weights)
    q.append(255 - sum(q))
    return tuple((s, bone) for s, (x, bone) in enumerate(zip(q, bones)) if x)


def has_moved_vertex(donor, written):
    """Whether a vertex of `written` lies elsewhere than the same vertex of `donor`."""
    return any(abs(a - b) > build_mod.PLACED_POSITION_TOL
               for v, w in zip(donor, written) for a, b in zip(v.pos, w.pos))


def meshes_with_changed_bindings(model, donor, written):
    """The model's mesh indices holding a vertex weighted to other bones, or in other slots,
    than the donor's `.vtx` binds it by."""
    out = set()
    for k, e in enumerate(model.meshes):
        for i in range(e.vertexoffset, e.vertexoffset + e.numvertices):
            if (_weighted_slots(written[i].weights, written[i].bones)
                    != _weighted_slots(donor[i].weights, donor[i].bones)):
                out.add(k)
                break
    return out


def _parent_bone(obj):
    """(armature, pose bone) that `obj`, or the nearest object above it that hangs from a
    bone, is parented to in Object mode, or None."""
    while obj is not None:
        if (obj.parent_type == "BONE" and obj.parent is not None
                and obj.parent.type == "ARMATURE"):
            pb = obj.parent.pose.bones.get(obj.parent_bone)
            return None if pb is None else (obj.parent, pb)
        obj = obj.parent
    return None


def parent_bone_index(obj, bone_index):
    """The written index of the bone `obj` is parented to, or None."""
    got = _parent_bone(obj)
    if got is None:
        return None
    return bone_index.get(got[1].name)


def placement_on(arm_obj, obj):
    """`obj`'s 4x4 relative to `arm_obj`, with the bone it is parented to at rest: the file
    holds vertices at the rest pose, and the game moves them with the bone as Blender does.
    None where that moves no point (`is_moved_from`)."""
    got = _parent_bone(obj)
    world = obj.matrix_world
    if got is not None:
        arm, pb = got
        rest = pb.bone.matrix_local
        if any(abs(pb.matrix[r][c] - rest[r][c]) > PLACED_TOL
               for r in range(3) for c in range(4)):
            world = (arm.matrix_world @ rest @ pb.matrix.inverted_safe()
                     @ arm.matrix_world.inverted_safe() @ world)
    inv = arm_obj.matrix_world.inverted()
    return inv @ world if is_moved_from(inv, world) else None


def bone_weights(v, groups, bone_index):
    """{bone: the weight the vertex groups give it} for one vertex. The group of a deleted
    bone counts where no other bone has a weight, since Blender draws the rest without it."""
    out, deleted = {}, {}
    for g in v.groups:
        name = groups[g.group].name
        bone = bone_index.get(name)
        if bone is not None:
            into = deleted if name in getattr(bone_index, "deleted", ()) else out
            into[bone] = min(1.0, into[bone] + g.weight) if bone in into else g.weight
    return out if not deleted or any(w > 0.0 for w in out.values()) else deleted


def _is_imported_skin(weight_of, stash):
    """Whether {bone: weight} is what the import put in the vertex groups for a record of
    these (weights, bones, count), which need not add up to 1."""
    weights, bones, count = stash
    put = {bone: round(x * 255.0) for x, bone in zip(weights[:count], bones) if x > 0.0}
    return bool(put) and put == {bone: q for bone, q in (
        (bone, round(x * 255.0)) for bone, x in weight_of.items()) if q}


def _weights_adding_up_to_1(weights):
    """`weights` divided by their total, in the 255ths a record stores. Blender deforms by the
    divided ones too, while the engine pulls a vertex short of 1 toward the origin."""
    total = sum(weights)
    q = [round(x / total * 255.0) for x in weights]
    q[q.index(max(q))] += 255 - sum(q)
    return [x / 255.0 for x in q]


def _one_skin(v, groups, bone_index, stash, parent=None):
    """(weights, bones, count, whether a binding was lost) for one vertex, keeping the
    file's slot order where the vertex keeps the file's bones -- the order is not
    derivable, so losing it would move bytes on a rewrite that changed nothing. An edited
    vertex gets weights that add up to 1, and one nobody edited keeps the file's.

    A vertex the file binds to nothing keeps its stash outright. 5716 shipped vertices
    over 13 models have numbones 0 and weight bytes (255, 0, 0); the importer makes no
    vertex group for one, so an empty reconstruction is what an untouched vertex looks
    like and there is no edit to honour.

    A vertex no bone drives on a file that bound it to one is an edit, and it goes to bone
    0 at full weight: the format has no model space -- the skinning block reads bone[0]
    and transforms by it before it reads the count at all, StudioRender 0x2c0172b9 -- so
    numbones 0 does not mean "follows nothing", and `split_mesh` gives such a vertex
    `[(0, 1.0)]` already. Writing that here is what makes one scene state produce one
    record whichever path takes it, and the count is reported rather than left to be
    found in game.

    `parent` is the bone that takes a vertex no group binds: the one the object is parented
    to in Object mode, or one of `stray_bindings`.
    """
    weight_of = bone_weights(v, groups, bone_index)
    pairs = sorted(((x, -b) for b, x in weight_of.items()), reverse=True)[:4]
    if parent is not None and not any(x > 0.0 for x, _ in pairs):
        pairs = [(1.0, -parent)]
    w = [x for x, _ in pairs] + [0.0] * (4 - len(pairs))
    b = [-x for _, x in pairs] + [0] * (4 - len(pairs))
    n = sum(1 for x in w if x > 0.0)
    if stash is not None:
        sw, sb, sn = stash
        sb = [int(x) for x in sb]
        # The padding of `b` names bone 0, which must not take the shortfall of an edit.
        is_whole = n == 4 or sum(w) > 1.0 - 0.5 / 255.0
        if ((not n and not sn) or _is_imported_skin(weight_of, (sw, sb, sn))
                or (is_whole and _skinning(sw, sb) == _skinning(w, b))):
            return list(sw), sb, sn, False
    if n:
        w = _weights_adding_up_to_1(w)
    if stash is not None:
        weighted = [s for s, _bone in _weighted_slots(sw, sb)]
        if n and len(set(b[:n])) == n and sorted(sb[s] for s in weighted) == sorted(b[:n]):
            # The same bones at new weights stay in the file's slots, so the donor's .vtx
            # still draws the vertex right.
            weight_of = dict(zip(b[:n], w[:n]))
            return [weight_of[sb[s]] if s in weighted else 0.0 for s in range(4)], sb, sn, False
    if not n:
        return [1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0], 1, True
    return w, b, n, False


def skin_counted(model):
    """Whether a vertex no bone drives on this model is reported.

    Not on a quantised one: its record has no weight field and the engine binds each of its
    vertices to bone 0 at full weight (StudioRender 0x2c018720), which is what the split
    writes for a vertex in no group. A scene imported before the importer put them in bone
    0's group holds none in any."""
    return model.filetype not in mdl_mod.QUANT_MAX


def crowded_vertices(obj, bone_index):
    """Vertices carrying a fifth bone group, which no record can hold.

    Counted off the object and not off what `_one_skin` returns, which has already taken
    the four heaviest. A group naming no bone is not a binding and does not count -- that
    is a group which never skinned, not skinning the format lost. The four kept weights are
    divided by their total, so each takes its part of what the fifth held.
    """
    groups = obj.vertex_groups
    n = 0
    for v in obj.data.vertices:
        ws = list(bone_weights(v, groups, bone_index).values())
        if len(ws) > 4 and mesh_mod.dropped_weights(ws):
            n += 1
    return n


def claimed_groups(obj):
    """The vertex groups something on the object records a use of its own for.

    A vertex group is Blender's general per-vertex weight and skinning is one use of it:
    the import makes one for the cloth pin set, a modifier names one to limit itself to,
    a shape key names one to scale its range by. None of those is a binding, so naming
    them would make `stray_groups` noise instead of a finding.
    """
    from . import blender_scratch as scratch_mod
    out = {str(obj.get("vtmb_cloth_pin_group") or scratch_mod.PIN_GROUP)}
    out.update(str(v) for k, v in obj.items() if k.startswith("vtmb_cloth_pin_group_"))
    # A mesh with a pin group of the user's gets the import's too when a garment is joined into it.
    out.update(a.name.replace("vtmb_cloth_particle", scratch_mod.PIN_GROUP)
               for a in obj.data.attributes if a.name.startswith("vtmb_cloth_particle"))
    for mod in obj.modifiers:
        out.add(getattr(mod, "vertex_group", "") or "")
    keys = getattr(obj.data, "shape_keys", None)
    for key in (keys.key_blocks if keys else ()):
        out.add(key.vertex_group or "")
    out.discard("")
    return out


def stray_groups(obj, bone_index):
    """The object's vertex groups that hold a vertex at a weight above zero and name no
    bone of the file.

    Everything that reads a skin filters on `name in bone_index` -- `_one_skin`,
    `crowded_vertices` and `split_mesh` alike -- so a bone name typed wrong, or a group
    left behind by a bone the scene deleted, takes every vertex in it out of the skinning
    and says nothing. It does not come out as an obviously broken file either: a vertex
    left with no binding goes to bone 0 at full weight, so the geometry ships drawn by the
    wrong bone.

    Named and not refused, because nothing here tells a typo from a group somebody keeps
    on purpose; `claimed_groups` covers the purposes the scene itself records. A group
    with no weight above zero drives nothing and is left out -- that is an empty group and
    it costs the file nothing.
    """
    groups = obj.vertex_groups
    if not groups:
        return []
    claimed = claimed_groups(obj)
    live = set()
    for v in obj.data.vertices:
        for g in v.groups:
            if g.weight > 0.0:
                live.add(g.group)
    return sorted(groups[i].name for i in live
                  if groups[i].name not in bone_index
                  and groups[i].name not in claimed)


def stray_bindings(obj, bone_index):
    """(how many vertices one of `stray_groups` takes weight from, {vertex left with none:
    the bone index it goes to instead}).

    That is the bone the object is parented to, else the heaviest bone of the vertices next
    to it, taken from the nearest bound ones inwards, else None. Vertices at one position
    count as one, since the import splits the mesh along its UV seams.
    """
    names = set(stray_groups(obj, bone_index))
    if not names:
        return 0, {}
    groups, me = obj.vertex_groups, obj.data
    stray = {g.index for g in groups if g.name in names}
    at = [tuple(round(c, 4) for c in v.co) for v in me.vertices]
    num_weighted, unbound, near = 0, [], {}
    for v in me.vertices:
        held = collections.Counter({
            b: w for b, w in bone_weights(v, groups, bone_index).items() if w > 0.0})
        is_stray = any(g.group in stray and g.weight > 0.0 for g in v.groups)
        num_weighted += is_stray
        if held:
            near.setdefault(at[v.index], collections.Counter()).update(held)
        elif is_stray:
            unbound.append(v.index)
    parent = parent_bone_index(obj, bone_index)
    if parent is not None or not unbound:
        return num_weighted, dict.fromkeys(unbound, parent)

    def heaviest(held):
        return min(held, key=lambda b: (-round(held[b], 5), b))

    next_to = {}
    for e in me.edges:
        a, b = (at[i] for i in e.vertices)
        next_to.setdefault(a, set()).add(b)
        next_to.setdefault(b, set()).add(a)
    bound = {p: heaviest(held) for p, held in near.items()}
    left = {at[i] for i in unbound} - set(near)
    while left:
        ring = {}
        for p in left:
            held = collections.Counter()
            for q in next_to.get(p, ()):
                held.update(near.get(q, {}))
            if held:
                ring[p] = heaviest(held)
        if not ring:
            break
        bound.update(ring)
        near.update((p, {b: 1.0}) for p, b in ring.items())
        left -= set(ring)
    return num_weighted, {i: bound.get(at[i]) for i in unbound}


def num_bound_to_neighbours(obj, bone_index):
    """How many vertices `stray_bindings` puts on the bone of the vertices next to them."""
    if parent_bone_index(obj, bone_index) is not None:
        return 0
    return sum(1 for k in stray_bindings(obj, bone_index)[1].values() if k is not None)


def stray_groups_text(name, odd, obj, bone_index):
    """What a report says of the `stray_groups` `odd` of one written object."""
    num_weighted, bound = stray_bindings(obj, bone_index)
    called = {}
    for n, k in bone_index.items():
        called.setdefault(k, n)
    parent = parent_bone_index(obj, bone_index)
    near = collections.Counter(k for k in bound.values() if k is not None).most_common()
    num_on_bone0 = sum(1 for k in bound.values() if k is None)
    goes = []
    if parent is not None and bound:
        goes.append("all go to %r, the bone the object is parented to" % called[parent])
    elif near:
        goes.append("%d go to the bone of the vertices next to them, %s"
                    % (len(bound) - num_on_bone0,
                       listed("%r (%d)" % (called[k], n) for k, n in near)))
    if num_on_bone0:
        goes.append("%d, next to no vertex on a bone, go to bone 0, %r"
                    % (num_on_bone0, called.get(0)))
    has_cloth = any(a.name.startswith("vtmb_cloth_particle") for a in obj.data.attributes)
    return ("%s: %s name%s no bone, so %d vert%s the weight held there%s. A bone name spelt "
            "wrong lands here%s"
            % (name, listed(map(repr, odd)), "s" if len(odd) == 1 else "",
               num_weighted, "ex loses" if num_weighted == 1 else "ices lose",
               ". Of the %d with no other weight, %s" % (len(bound), "; ".join(goes))
               if bound else "",
               ", and so does the pin group of a cloth joined to this mesh: choose that one as "
               "Pin group in the VTMB cloth panel" if has_cloth else ""))


def read_mesh(obj, model, bone_index, fields):
    """One `mdl.Vertex` per file vertex, in file order, inverting what the importer did,
    plus the normals taken from Blender, the ones in the band where the two cannot be told
    apart, and the vertices the scene has taken out of every group.

    Only the requested fields are read, because the per-loop agreement check refuses a
    mesh a write of some other field would have been fine with.
    """
    me = obj.data
    if len(me.vertices) != model.numvertices:
        raise SceneRefused("%s: %d vertices in the scene, %d in %s -- a mesh write cannot "
                           "change the count"
                           % (obj.name, len(me.vertices), model.numvertices, model.name))
    n = model.numvertices
    uvs = normals = [None] * n
    edited = blind = unskinned = 0
    if "uvs" in fields:
        uv_layer = uv_layer_of(obj)[0]
        if uv_layer is None:
            from .blender_scratch import zero_uvs_choice
            if ask("no_uv_layer", obj.name,
                   "%s has no UV layer, and UVs is ticked" % obj.name,
                   [("keep", "Keep the file's UVs",
                     "%s's UVs are written as the file has them, and its other ticked fields "
                     "as the scene has them" % obj.name), zero_uvs_choice(obj)]) == "zero":
                uvs = [vs[0] if vs else None
                       for vs in _per_vertex(me, n, lambda _loop: (0.0, 0.0))]
        else:
            uvs = _one_uv(me, n, uv_layer)
    if "normals" in fields:
        normals, edited, blind = _one_normal(
            me, n, _stashed(me, NORMAL_ATTR, n, width=3, field="vector"))
    skin = None
    if "weights" in fields:
        sb, sw = _stashed(me, SKIN_ATTR, n), _stashed(me, WEIGHT_ATTR, n)
        sn = _stashed(me, COUNT_ATTR, n, width=1, field="value")
        skin = list(zip(sw, sb, [int(x[0]) for x in sn])) if sb and sw and sn else None
    out = []
    parent = parent_bone_index(obj, bone_index)
    near = stray_bindings(obj, bone_index)[1] if "weights" in fields else {}
    for i, v in enumerate(me.vertices):
        x = mdl_mod.Vertex()
        x.pos = tuple(v.co)
        # None where Blender holds nothing: a vertex no triangle references has no loops,
        # so it has neither UV nor corner normal, and the file's own bytes must stand.
        x.normal = normals[i]
        x.uv = (uvs[i][0], 1.0 - uvs[i][1]) if uvs[i] else None
        x.weights, x.bones, x.numbones, lost = _one_skin(
            v, obj.vertex_groups, bone_index, skin[i] if skin else None, near.get(i, parent))
        unskinned += lost or (parent is None and near.get(i) is not None)
        out.append(x)
    return out, edited, blind, unskinned


def _canon_faces(tris):
    """Triangles counted as rotations starting at the lowest corner.

    Rotation-blind so the two spellings of one face compare equal, winding-sensitive so a
    reversed one does not, and a Counter rather than a set because 11 of 4463 shipped
    models carry a repeated triangle -- 25 extra copies, `chinabldgroof` 4 and `tunabp2b`
    5 -- and Blender keeps every one of them, so multiplicity is part of what the donor
    said.
    """
    import collections
    return collections.Counter(vtxr_mod._canon(t) for t in tris)


def _donor_faces(source, m, meshes=None):
    """{(bodypart, model): the donor's own LOD-0 triangles}, in the file's winding.

    Triangles live in the .vtx alone -- `mstudiomesh_t` carries no count -- so a face
    added, deleted or reversed reaches the file by no other route and the .mdl offers
    nothing to compare on. Corners come out model-local, which is what a Blender object's
    vertices are indexed by, by the same mapping `blender_import` reads them in through.

    Empty where no .vtx sits beside the source, which leaves the caller comparing what it
    compared before rather than rebuilding every model on a missing file, and where the one
    there is another model's or has a `vtx_write.vtx_fault`, whose triangles the import did not
    read either.

    `meshes`, if given, is filled with {(bodypart, model): {triangle: {file mesh index}}},
    which is what says a face has moved to another material slot.
    """
    path = donor_vtx(source)
    if not source or not os.path.exists(path):
        return {}
    if vtxw_mod.vtx_fault(m, source, path):
        return {}
    reader = vtx_mod.Vtx(path)
    if reader.checksum & 0xffffffff != _header_u32(source, 8):
        return {}
    models = mesh_mod.models_of(m)
    out, per = {}, {}
    for sg in reader.groups:
        if sg.lod != 0 or sg.model >= len(models):
            continue
        mo = models[sg.model][3]
        if sg.mesh >= len(mo.meshes):
            continue
        base = mo.meshes[sg.mesh].vertexoffset
        ids = reader.orig_vert_ids(sg)
        tris = [tuple(ids[x] + base for x in t) for t in reader.triangles(sg)]
        per.setdefault(sg.model, []).extend(tris)
        if meshes is not None:
            at = meshes.setdefault((models[sg.model][0], models[sg.model][1]), {})
            for t in tris:
                at.setdefault(vtxr_mod._canon(t), set()).add(sg.mesh)
    for gi, tris in per.items():
        bi, mi = models[gi][0], models[gi][1]
        out[(bi, mi)] = _canon_faces(tris)
    return out


def moved_faces(obj, donor_meshes):
    """How many triangles sit on a material slot other than the one their file mesh speaks
    through now, by `vtmb_meshes` and `slot_moves`. One whose mesh lost its slot counts where
    another file mesh speaks through the slot it is on. A triangle the donor carries on two
    meshes decides nothing."""
    stash = obj.get("vtmb_meshes")
    if not stash or not donor_meshes:
        return 0
    moves = slot_moves(obj)[0]
    slots = [slot_of(stash, moves, j) for j in range(len(stash))]
    me = obj.data
    me.calc_loop_triangles()
    n = 0
    for tri in me.loop_triangles:
        js = donor_meshes.get(vtxr_mod._canon(tuple(tri.vertices)[::-1]))
        if not js or len(js) != 1:
            continue
        j = next(iter(js))
        if j < len(slots) and slots[j] != tri.material_index and (
                slots[j] is not None or tri.material_index in slots):
            n += 1
    return n


def _scene_faces(me):
    """The scene's triangles in the file's own winding, model-local.

    `wound` reverses in both directions -- the format winds a triangle against its outward
    normal and Blender winds it with -- so the reverse here is what puts a Blender face
    back in the donor's terms.
    """
    me.calc_loop_triangles()
    return _canon_faces(tuple(tri.vertices)[::-1] for tri in me.loop_triangles)


def _corner_angles(me, name="custom_normal"):
    """The two angles from its face that Blender stores for each corner's custom normal, or the
    copy of them in the attribute `name`. None where the mesh has none."""
    att = me.attributes.get(name)
    if att is None or att.data_type != "INT16_2D" or len(att.data) != len(me.loops):
        return None
    angles = array.array("h", [0]) * (2 * len(me.loops))
    att.data.foreach_get("value", angles)
    return angles


def stash_corner_angles(me):
    """Keep a copy of `_corner_angles`, which setting a normal changes and a move doesn't."""
    angles = _corner_angles(me)
    if angles is None:
        return
    att = me.attributes.get(ANGLES_ATTR) or me.attributes.new(ANGLES_ATTR, "INT16_2D", "CORNER")
    att.data.foreach_set("value", angles)


def _stamped_angles(me):
    """(the angles `stash_corner_angles` kept, the corners `_leave_out_normals` marked), where a
    marked corner has the angles it has now. (None, an empty set) where the mesh has none."""
    angles, stamped = _corner_angles(me), _corner_angles(me, ANGLES_ATTR)
    if angles is None or stamped is None:
        return None, set()
    marked = {i for i in range(len(me.loops)) if stamped[i * 2] == LEFT_OUT_ANGLE}
    for i in marked:
        stamped[i * 2:i * 2 + 2] = angles[i * 2:i * 2 + 2]
    return stamped, marked


def _leave_out_normals(me, vertices):
    """Make `_normals_not_set` leave out `vertices`, whose stashed normal isn't what the next
    export must write there, by a mark in the stamped angles of each corner."""
    stamped = _corner_angles(me, ANGLES_ATTR)
    if not vertices or stamped is None:
        return
    for loop in me.loops:
        if loop.vertex_index in vertices:
            stamped[loop.index * 2] = stamped[loop.index * 2 + 1] = LEFT_OUT_ANGLE
    me.attributes[ANGLES_ATTR].data.foreach_set("value", stamped)


def _num_turned(me, normals):
    """How many vertices of `normals`, {vertex: the normal written}, show a face one more than
    `TURNED_DEGREES` from it: first those showing several normals, then those showing one."""
    shown, dead, corners_of = _corner_normals(me), _dead_loops(me), {}
    least, several, one = math.cos(math.radians(TURNED_DEGREES)), 0, 0
    for loop in me.loops:
        if loop.index not in dead and loop.vertex_index in normals:
            corners_of.setdefault(loop.vertex_index, []).append(
                shown[loop.index * 3:loop.index * 3 + 3])
    for vi, corners in corners_of.items():
        unit = mdl_mod.unit_normal(normals[vi])
        if min(sum(a * b for a, b in zip(n, unit)) for n in corners) < least:
            if any(abs(a - b) > 2 * NORMAL_NOISE for n in corners for a, b in zip(n, corners[0])):
                several += 1
            else:
                one += 1
    return several, one


def _hard_edges(me, not_set=None):
    """(whether an edge was made hard, how many of the other vertices show a face a normal more
    than `TURNED_DEGREES` from the mean, which is the one written).

    A hard edge is one whose faces hold normals further than `NORMAL_EPS` apart at a vertex, which
    `_split_preserved` writes twice, where the import's own normals set on this mesh agree, and
    that is marked sharp or had a normal set since `stash_corner_angles`. An import before
    `SMOOTH_KEY` left faces flat, so moving a vertex turns the normals of each face around it on
    its own: such a vertex keeps one normal. Faces shaded smooth since then turn together, so any
    difference across their edge counts, unless they wind it alike or a third face shares it,
    where Blender turns them apart too. On a mesh with that key, so does any across an edge of a
    flat face. A mesh with no stash cannot be split and keeps its numbering.
    The vertices of `not_set`, which is `_normals_not_set`'s, are at no hard edge."""
    from . import blender_scratch as scratch_mod
    stash = _stashed(me, NORMAL_ATTR, len(me.vertices), width=3, field="vector")
    if not stash:
        return False, 0
    flat, dead, corners_of = _corner_normals(me), _dead_loops(me), {}
    normals = [flat[i:i + 3] for i in range(0, len(flat), 3)]
    for loop in me.loops:
        if loop.index not in dead:
            corners_of.setdefault(loop.vertex_index, []).append(loop.index)

    def is_apart(a, b, eps=NORMAL_EPS):
        return max(abs(x - y) for x, y in zip(a, b)) > eps

    added, off = scratch_mod.unstamped_vertices(me) | scratch_mod._marked_added(me), {}
    for vi, loops in corners_of.items():
        if vi in (not_set or ()):
            continue
        live = [normals[i] for i in loops]
        base = mdl_mod.unit_normal(scratch_mod._mean_normal(live) if vi in added
                                   else scratch_mod._settled_normal(stash[vi], live)[0])
        far = [i for i in loops if is_apart(normals[i], base)] if any(base) else ()
        if far:
            off[vi] = far
    if not off:
        return False, 0
    angles, unset = _stamped_angles(me)[0], None
    copied = me.copy()
    try:
        copied.normals_split_custom_set([stash[loop.vertex_index] for loop in me.loops])
        flat = _corner_normals(copied)
        # As the corners would be on this mesh if no normal had been set.
        if angles is not None:
            copied.attributes["custom_normal"].data.foreach_set("value", angles)
            copied.update()
            unset = _corner_normals(copied)
    finally:
        bpy.data.meshes.remove(copied)
    imported = [flat[i:i + 3] for i in range(0, len(flat), 3)]
    off = {vi for vi, far in off.items()
           if any(is_apart(normals[i], imported[i], NORMAL_NOISE) for i in far)}
    set_since = set() if unset is None else {
        i for vi in off for i in corners_of[vi]
        if is_apart(normals[i], unset[i * 3:i * 3 + 3])}
    sides, was_smooth = {}, bool(me.get(SMOOTH_KEY))
    for p in me.polygons if off else ():
        corners = list(p.loop_indices)
        for i, j in zip(corners, corners[1:] + corners[:1]):
            ends = me.loops[i].vertex_index, me.loops[j].vertex_index
            if not off.isdisjoint(ends):
                sides.setdefault(me.loops[i].edge_index, []).append((ends, (i, j), p.use_smooth))
    for edge, faces in sides.items():
        is_smooth = (len(faces) == 2 and faces[0][0] == faces[1][0][::-1]
                     and any(shade for _ends, _corners, shade in faces))
        is_shaded_flat = was_smooth and not all(shade for _ends, _corners, shade in faces)
        is_hard = is_smooth or is_shaded_flat or me.edges[edge].use_edge_sharp
        for vi in off.intersection(faces[0][0]):
            at = [i for ends, corners, _shade in faces for v, i in zip(ends, corners)
                  if v == vi and i not in dead]
            if ((is_hard or not set_since.isdisjoint(at))
                    and any(is_apart(normals[i], normals[at[0]])
                            and not is_apart(imported[i], imported[at[0]]) for i in at[1:])):
                return True, 0
    # `_one_normal` counts a value several corners share once.
    return False, _num_turned(me, {vi: scratch_mod._mean_normal(
        {tuple(normals[i]) for i in corners_of[vi]}) for vi in off})[0]


def _must_rebuild(obj, model, fields, donor_faces=None, box=None, donor_meshes=None):
    """Whether this object has outgrown the in-place path.

    In place patches fields index for index; the split path rewrites the whole model and
    is what a changed vertex count, a UV seam, a hard edge or a changed face needs. A seam or
    a hard edge is a vertex whose corners disagree, which the format spells by duplicating the
    vertex -- so it is a count change wearing another hat.

    `donor_faces` is what the .vtx said, and None where no .vtx was found. Comparing it is
    what stops a face deleted, added between existing vertices, or flipped from writing a
    file identical to the one it was edited from: none of the three moves the vertex count
    or a UV, so every other test here passes on an edit the file never took.

    `box` is the quantisation box `rebased_box` moved with the object, if it did.
    """
    me = obj.data
    # An appended model's vertices are in `split_mesh` order, so patching it index for
    # index would write each Blender vertex onto another file vertex.
    if obj.get("vtmb_appended"):
        return True
    from . import blender_scratch as scratch_mod
    # As many vertices joined as were deleted leave the count as it was.
    if len(me.vertices) != model.numvertices or scratch_mod.vertices_of_other_models(me):
        return True
    if donor_faces is not None and _scene_faces(me) != donor_faces:
        return True
    # In place keeps each triangle in the strip group it came from, so a face moved to
    # another slot would keep its old material.
    if moved_faces(obj, donor_meshes):
        return True
    if "positions" in fields and outside_box(me, model, box):
        return True
    # On the scene's own mesh, since a moved copy had its normals set a second time.
    if "normals" in fields and _hard_edges(
            _scene_mesh(obj), _normals_by_object.get(obj.as_pointer()))[0]:
        return True
    if "uvs" not in fields:
        return False
    uv = uv_layer_of(obj)[0]
    if uv is None:
        return False
    per = _per_vertex(me, model.numvertices, lambda l: tuple(uv.data[l.index].uv))
    return any(vs and any(max(abs(a - b) for a, b in zip(vs[0], v)) > UV_TOL for v in vs)
               for vs in per)


def outside_box(me, model, box=None):
    """How many vertices stand where a quantised model's positions cannot reach.

    `pack_model` clamps each coordinate into the box `quant_offset`/`quant_scale` span, and
    every shipped quantised model has a vertex on each wall (4324 of 4324 model-axes), so
    any outward move would land on the wall. The split writes 44-byte float records.
    `box` is (offset, scale) in place of the model's own, as `rebased_box` gives.
    """
    if model.filetype not in mdl_mod.QUANT_MAX:
        return 0
    lim = mdl_mod.QUANT_MAX[model.filetype]
    norm = mdl_mod.QUANT_NORM[model.filetype]
    off, sc = box or (model.quant_offset, model.quant_scale)
    co = [0.0] * (len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    return sum(1 for i in range(len(me.vertices))
               if any(not 0 <= mesh_mod.quantise(co[i * 3 + c], off[c], sc[c], norm) <= lim
                      for c in range(3)))


def off_bone0(obj, model, bone_index):
    """How many vertices of a quantised model are weighted to a bone other than bone 0.

    A filetype 1 or 2 record has no bone or weight field and StudioRender `0x2c018720`
    binds every such vertex to bone 0 at 255, so the import puts each one in bone 0's group
    at 1.0 and any other weight past `WEIGHT_FLOOR` is an edit only filetype 0 can hold. A
    group naming no bone is `stray_groups`' to report and counts nothing here.
    """
    if model.filetype not in mdl_mod.QUANT_MAX:
        return 0
    groups, parent = obj.vertex_groups, parent_bone_index(obj, bone_index)
    if not parent and not any(bone_index.get(g.name) for g in groups):
        return 0
    held = [bone_weights(v, groups, bone_index) for v in obj.data.vertices]
    return sum(1 for ws in held
               if any(b and w > mesh_mod.WEIGHT_FLOOR for b, w in ws.items())
               or (parent and not any(w > 0.0 for w in ws.values())))


HDR_VECTORS = (("vtmb_eyeposition", mdl_mod.HDR_EYEPOSITION),
               ("vtmb_hull_min", mdl_mod.HDR_HULL_MIN),
               ("vtmb_hull_max", mdl_mod.HDR_HULL_MAX))


_SOURCE_VECTORS = {}


def source_vectors(path):
    """{header offset: (x, y, z)} off the model at `path`, in file units, or {} when nothing
    readable as a v2531 model is there. Cached on the path, its mtime and its size."""
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return {}
    stamp = (st.st_mtime_ns, st.st_size)
    got = _SOURCE_VECTORS.get(path)
    if got is not None and got[0] == stamp:
        return got[1]
    end = mdl_mod.HDR_HULL_MAX + 12
    try:
        with open(path, "rb") as f:
            head = f.read(end)
    except OSError:
        return {}
    out = {}
    if (len(head) == end and head[:4] == mdl_mod.MAGIC
            and struct.unpack_from("<i", head, 4)[0] == mdl_mod.VERSION):
        out = {off: struct.unpack_from("<3f", head, off) for _key, off in HDR_VECTORS}
    _SOURCE_VECTORS[path] = (stamp, out)
    return out


def header_vectors(arm_obj, scale=1.0, can_ask=True):
    """{header offset: (x, y, z)} in file units, for each of the three the armature carries.

    A key is absent on a .blend saved before the import stamped them. It is then read off
    the armature's `vtmb_source`, which is what the panel shows for it, so editing one
    component of a vector keeps the file's other two. With no readable source either -- an
    armature no import made -- it is left out, and the donor path keeps the file's and the
    no-donor path `new`'s. A key holding other than 3 numbers asks whether to read it as
    absent, or is read so without `can_ask`, as a dialog has it.
    """
    out, src = {}, None
    for key, off in HDR_VECTORS:
        v = arm_obj.get(key)
        if v is not None:
            v = [float(c) for c in v]
            if len(v) != 3:
                label = {"vtmb_eyeposition": "Eye position", "vtmb_hull_min": "Hull min",
                         "vtmb_hull_max": "Hull max"}[key]
                if can_ask:
                    ask("header_vector_not_three_numbers", key,
                        "the armature's %s (custom property %s) holds %d numbers where a "
                        "position takes 3" % (label, key, len(v)),
                        [("unset", "Write it as if %s were not set" % label,
                          "The file gets the %s of the imported file, else the donor's, else "
                          "the default of an export with no donor" % label)])
                v = None
        if v is None:
            if src is None:
                src = source_vectors(arm_obj.get("vtmb_source"))
            if off in src:
                out[off] = src[off]
            continue
        out[off] = tuple(c / scale for c in v)
    return out


def inverted_axes(d):
    """The axes on which the written hull's min is above its max. 0 of 4445 shipped."""
    lo = struct.unpack_from("<3f", d.hdr, mdl_mod.HDR_HULL_MIN)
    hi = struct.unpack_from("<3f", d.hdr, mdl_mod.HDR_HULL_MAX)
    return "".join("xyz"[c] for c in range(3) if lo[c] > hi[c])


def _num_other_normals(obj, model, normals):
    """How many of `normals`, those to be written for `obj`, aren't the ones that the import or an
    export stored on it, which turn with it."""
    stash = _stashed(obj.data, NORMAL_ATTR, len(normals), width=3, field="vector")
    # A quantised normal is an index into a table with gaps of 2 or 10.5 degrees.
    tol = {1: 0.035, 2: 0.19}.get(model.filetype, 3 * _APPLIED_MOVE_TOL)
    return sum(math.dist(mdl_mod.unit_normal(a), mdl_mod.unit_normal(b)) > tol
               for a, b in zip(stash or (), normals))


# What rounding leaves in the 3x3 of a `_move_of_most` that only moved a small or flat mesh: 6e-5
# at 100 units from the origin, 5e-4 at 10000.
_APPLIED_MOVE_TOL = 1e-3


def _has_file_axes(place, tol=PLACED_TOL):
    """Whether the 4x4 `place` only moves and scales uniformly, so that normals stay."""
    s = place[0][0]
    return s > 0.0 and all(abs(place[r][c] - (s if r == c else 0.0)) <= tol * s
                           for r in range(3) for c in range(3))


def rebased_box(model, place):
    """(offset, scale) of the quantisation box a quantised model moved by `placed` takes, or
    None where the move has no such box.

    A vertex is `offset + q * norm * scale`, so moved by a uniform scale `s` and a
    translation `T` it is the same `q` in the box (s * offset + T, s * scale): the vertex
    records, the normal indices and the tangents stand, and only the box moves. A rotation
    or a stretch turns the normals, and an index into the renderer's table cannot be turned
    without moving it up to 10.5 degrees, so that model is rebuilt as filetype 0. Rounded
    to f32, which is what the record holds and what the quantise divides by.
    """
    if place is None or model.filetype not in mdl_mod.QUANT_MAX or not _has_file_axes(place):
        return None
    s = place[0][0]
    f32 = struct.Struct("<f")
    return (tuple(f32.unpack(f32.pack(s * model.quant_offset[c] + place[c][3]))[0]
                  for c in range(3)),
            tuple(f32.unpack(f32.pack(s * model.quant_scale[c]))[0] for c in range(3)))


def _eyes_with_lid_morphs_only_on_model(d, bi, mi):
    """The eyeball records naming a lid morph whose flex records only this model carries."""
    def flexdescs(mr):
        return {struct.unpack_from("<i", f.raw, 0)[0] for mesh in mr.kids for f in mesh.kids}
    here = flexdescs(d.bodyparts[bi].kids[mi])
    for pi, bp in enumerate(d.bodyparts):
        for qi, mr in enumerate(bp.kids):
            if (pi, qi) != (bi, mi):
                here -= flexdescs(mr)
    out = []
    for bp in d.bodyparts:
        for mr in bp.kids:
            for e in (mr.extra or {}).get("eyes") or ():
                ids = struct.unpack_from("<6i", e.raw, 0x44) + struct.unpack_from(
                    "<2i", e.raw, 0x74)
                if any(ids) and any(i in here for i in ids[6:]):
                    out.append(e)
    return out


def _offer_rebuild_within_vertex_limit(asked, choices, rebuild, meshes):
    """`asked`, after appending `rebuild` to `choices` when the model rebuilt from `meshes`
    stays within MAXSTUDIOVERTS, or else with its vertex count against the limit added."""
    numvertices = sum(len(v) for _m, v, _f in meshes)
    # Rebuilt past MAXSTUDIOVERTS, the model could only be written with no vertex.
    if numvertices > build_mod.MAXSTUDIOVERTS:
        return (asked + ", and the model rebuilt from the scene would carry %d vertices, where "
                "the game draws nothing of a model of more than %d"
                % (numvertices, build_mod.MAXSTUDIOVERTS))
    choices.append(rebuild)
    return asked


def _keep_file_mesh_choice(name):
    return ("keep", "Keep the file's mesh",
            "%s's model is written as the file has it, and the rest as the scene has it" % name)


def ask_about_faceless_meshes(m, source, deletion_blanks):
    """({(bodypart, model)} to write with no vertex, {(bodypart, model)} to write as the file
    has them), after asking about each scene mesh with no faces. `deletion_blanks` is whether
    the export writes a model whose object is gone with no vertex, and there Leave adds the
    object to `_faceless_objects_left_out` instead."""
    out, kept = set(), set()
    for key, obj in sorted(mesh_objects(m, source).items()):
        if obj.data.polygons:
            continue
        if deletion_blanks:
            what = "as deleting the object would"
        else:
            what = ("where deleting the object would keep the file's mesh, since this scene's "
                    "import did not make an object for every model")
        got = ask("mesh_without_faces", obj.name, "%s has no faces" % obj.name,
                  [_keep_file_mesh_choice(obj.name),
                   ("leave", "Leave the mesh out",
                    "%s's model is written with no vertex, shape key or eyeball, %s, and the "
                    "rest as the scene has it" % (obj.name, what))])
        if got == "keep":
            kept.add(key)
        elif deletion_blanks:
            _faceless_objects_left_out.add(obj.as_pointer())
        else:
            out.add(key)
    return out, kept


def is_every_flex_rewritten(obj, write_flexes):
    """Whether an export that finds none of the file's vertices in `obj` writes each flex of its
    model from its shape keys."""
    return write_flexes and has_shape_keys(obj) and (
        has_scene_numbering(obj) or not prestamp_flexes(obj))


def kept_models_missing_an_eye(d, m, arm_obj, source, fields, write_cloth, placed, settled,
                               renamed=None, write_flexes=False):
    """{(bodypart, model)} of the models outside `settled` whose scene mesh lost an eye's
    faces and whose rebuild is answered with the file's mesh. `rebuild_cell` asks on a copy of
    `d` here, because `apply_face` takes the eyeball out before the geometry pass."""
    gone = {}
    for (bi, mi), at in eye_mesh_parts(m, source).items():
        if (bi, mi) not in settled:
            gone[bi, mi] = {x.materialparam for x in m.bodyparts[bi].models[mi].meshes
                            if x.materialtype == 1} - set(at)
    drops = eye_mesh_drops(m, source, gone)
    if not drops:
        return set()
    trial = copy.deepcopy(d)
    if write_cloth:
        remove_cloth(trial, m, source)
    objs = mesh_objects(m, source)
    bone_index = bone_indices(m, arm_obj)
    _set_scene_lid_flexes(trial, m, arm_obj, eyeball_objects(arm_obj, renamed), gone)
    out = set()
    for (bi, mi), empty in sorted(drops.items()):
        obj = objs[bi, mi]
        if rebuild_cell(trial, obj, bi, mi, bone_index, fields,
                        place=(placed or {}).get(obj.name), empty=empty,
                        remake_cloth=write_cloth,
                        are_flexes_rewritten=is_every_flex_rewritten(obj, write_flexes)) is None:
            out.add((bi, mi))
    return out


def _set_scene_lid_flexes(d, m, arm_obj, eyes, gone):
    """The eyeball records `apply_face` will leave in `d`, with only their lid flexes from the
    scene: the ones whose index `gone` holds taken out, and a new empty's record added.
    `rebuild_cell` offers Rebuild by these."""
    bmap = bone_map(m, arm_obj)
    for bi, mi, _bp, mo in mesh_mod.models_of(m):
        extra = d.bodyparts[bi].kids[mi].extra
        recs, named = extra.get("eyes") or [], eyes.get(mo.name) or []
        left = []
        for i, rec, eye in _eye_pairs(recs, named or eyes.get("") or []):
            if i in gone.get((bi, mi), ()):
                continue
            if eye is not None and _accessory_bone(eye, m, arm_obj, bmap, "eyeball",
                                                   can_keep_file_record=True) != "keep":
                _set_lid_flexes(rec.raw, _lid_flex_ids(d, eye))
            left.append(rec)
        seen = set(range(len(recs)))
        for eye in named:
            i = int(eye["vtmb_eyeball"])
            if i in seen:
                continue
            seen.add(i)
            if _accessory_bone(eye, m, arm_obj, bmap, "eyeball", can_leave_out=True) != "leave":
                rec = build_mod.Rec(bytearray(140))
                _set_lid_flexes(rec.raw, _lid_flex_ids(d, eye))
                left.append(rec)
        extra["eyes"] = left


def _file_mesh_run(d, bi, mi, k, donor_tris, place):
    """File mesh `k`'s (vertices, faces) as `split_mesh` gives a run, moved by `place`."""
    mr = d.bodyparts[bi].kids[mi]
    n, off = struct.unpack_from("<2i", mr.kids[k].raw, 0x08)
    filetype = struct.unpack_from("<i", mr.raw, 0x9c)[0]
    vs = mdl_mod.decode_vertices(
        filetype, mr.extra["verts"], off * mdl_mod.VERTEX_STRIDE[filetype], n,
        struct.unpack_from("<3f", mr.raw, 0xa0), struct.unpack_from("<3f", mr.raw, 0xac))
    pos = [c for v in vs for c in v.pos]
    nor = [c for v in vs for c in v.normal]
    if place is not None:
        rel = mathutils.Matrix(place)
        pos, nor = _moved_points(rel, pos), _turned_normals(rel, nor)
    verts = [(tuple(pos[i * 3:i * 3 + 3]), tuple(nor[i * 3:i * 3 + 3]), v.uv,
              list(zip(v.bones, v.weights))[:v.numbones] or [(0, 1.0)])
             for i, v in enumerate(vs)]
    return verts, [tuple(i - off for i in t) for t in donor_tris or ()
                   if all(off <= i < off + n for i in t)]


def _merged_from(d, obj, bi, mi, place):
    """`split_mesh`'s `merged_from` for the object of one of the file's models."""
    from . import blender_scratch as scratch_mod
    own = scratch_mod.file_vertices_of_added(obj, obj.data)
    verts = [(normal, u, 1.0 - v) for k in range(len(d.bodyparts[bi].kids[mi].kids))
             for _co, normal, (u, v), _skin in _file_mesh_run(d, bi, mi, k, (), place)[0]
             ] if own else ()
    return {vi: [verts[j] for j in js] for vi, js in own.items()}


def rebuild_cell(d, obj, bi, mi, bone_index, fields=("uvs", "normals"),
                 donor_tris=None, place=None, empty=(), remake_cloth=False,
                 meshes_from_file=(), are_flexes_rewritten=False):
    """One model's geometry replaced from the scene, its per-mesh triangles and its edits.

    Refuses a renumbering the file cannot absorb rather than dropping what it would break:
    `split_mesh` reports `kept` 0 when the original partition could not be recovered, and
    names which of its ten conditions forced that. A flex payload or a cloth binding keyed
    to the old numbering would be carried onto the wrong vertices; with neither of those
    present renumbering costs nothing.

    A delete is not that case. The survivors keep the file's own order, so `split_mesh`
    reports the donor vertex each written one came from and the flex payloads are
    renumbered through it -- a record naming the deleted vertex is dropped and the rest
    keep the vertex they named. Where no deleted vertex was a particle's anchor or bound in
    row 0, the row-0 cloth objects are carried as they stand and come back as
    {"carried": True, ...}. Otherwise the binding is regenerated for the particles whose
    anchor vertex survived, `mstudiocloth_t.vertindex` being one ushort per particle naming
    a model vertex that has to exist; what that drops comes back in `edits["cloth"]`. An
    addition alone keeps every particle and renumbers `vertindex` past it, which comes back
    as {"renumbered": n}, unless an added vertex shares triangles with one cloth object's
    particles: then the object is regenerated with it as a particle, "promoted" counting
    them. Added vertices touching cloth and left rigid come back as "rigid" and "why".

    A model carrying cloth also gets `edits["cloth_map"]`, the written numbering
    `cloth_scene` reads the scene through.

    `fields` is what the checkboxes asked for. Without it a face added or a winding
    reversed changes Blender's corner normal on every vertex it touches, and the split
    would take that as an edit and write it -- on an export that never asked for normals.

    `empty` names file meshes written with no vertex, for the caller to drop, and
    `meshes_from_file` those of them written as the file has them instead. None where the
    user kept the file's mesh. Where the user answered Rebuild, `edits["left_out"]` is
    (what the model was written without, the question's text, whether its flexes went).

    `remake_cloth` takes out the cloth an export generated from this object, or an imported
    one with faces on another slot or with a pinned copy beside it, asking nothing,
    `edits["remake_cloth"]` telling the caller to make it again from the edited mesh.

    Faces on a slot naming no file mesh come back in `edits["new_runs"]`, a run per slot for
    `add_new_meshes`. Only where the numbering is lost does that ask first.

    `edits["without"]` holds the file meshes that no face is on and the user answered to
    leave out, written with no vertex as those in `empty` are.

    `edits["num_past_limit"]` is `split_within_vertex_limit`'s vertex count.

    `are_flexes_rewritten` is `is_every_flex_rewritten`'s. A lost numbering then loses only the
    flexes that no shape key is for, `edits["flex_groups"]` holding `mdl_build.flex_groups`'s
    of the file's model, and `edits["numbering_lost"]` is (why, {name of each shape key that the
    file has a flex of}).
    """
    # Deferred: blender_scratch imports this module, so a top-level import is a cycle.
    from . import blender_scratch as scratch_mod
    if uv_layer_of(obj)[0] is None:
        if ask("mesh_without_uv_layer", obj.name, "%s has no UV layer" % obj.name,
               [_keep_file_mesh_choice(obj.name),
                scratch_mod.zero_uvs_choice(obj, "uvs" in fields)]) == "keep":
            return None
    carry, merged_from = [], _merged_from(d, obj, bi, mi, place)
    split, num_past_limit = scratch_mod.split_within_vertex_limit(
        obj, bone_index, 1.0, fields, carry, empty=empty, place_by_slot=True,
        missing_uv=(0.0, 0.0), merged_from=merged_from)
    runs, unskinned, kept, why, edits, origins = split
    mr = d.bodyparts[bi].kids[mi]
    count = len(mr.kids)
    without, gone = _meshes_without_faces(mr, obj, empty, donor_tris if kept else None)
    if without:
        carry, empty = [], {*empty, *without}
        split, num_past_limit = scratch_mod.split_within_vertex_limit(
            obj, bone_index, 1.0, fields, carry, empty=empty, place_by_slot=True,
            missing_uv=(0.0, 0.0), merged_from=merged_from)
        runs, unskinned, kept, why, edits, origins = split
    edits["num_past_limit"] = num_past_limit
    is_cloth_moved = bool(kept and remake_cloth and mr.extra.get("cloth")
                          and obj.get("vtmb_cloth")
                          and _has_cloth_copies_in_other_mesh(
                              obj, origins, carry, mr.extra["cloth"]["cols"]))
    moved_copies = (_moved_cloth_copies(obj, mr.extra["cloth"]["cols"])
                    if kept and mr.extra.get("cloth") and obj.get("vtmb_cloth", 1) else [])
    for k in meshes_from_file if kept else ():
        verts, faces = _file_mesh_run(d, bi, mi, k, donor_tris, place)
        runs[k] = (runs[k][0], verts, faces)
        carry[k], origins[k] = list(range(len(verts))), [None] * len(verts)
        edits["deleted"] -= len(verts)
    drop_cloth = drop_flexes = False
    # A cloth object `author_cloth` made from this mesh can be made from it again.
    remake = bool(remake_cloth and mr.extra.get("cloth") and obj.get("vtmb_cloth")
                  and (obj.get("vtmb_cloth_generated") or is_cloth_moved
                       or any(has_pin for _vs, has_pin in moved_copies)
                       or scratch_mod.has_pinned_part_file_lacks(
                           obj, _num_particles(mr.extra["cloth"]))))
    cloth = None if remake else mr.extra.get("cloth")
    asked = None
    problems, new_faces = [], ""
    if not kept:
        runs, origins, problems, new_faces = _runs_by_file_mesh(obj, runs, origins, empty,
                                                                count)
        carry = [None] * len(runs)
    mismatch = None
    if problems or (len(obj.get("vtmb_meshes") or ()) != count
                    and (kept or len(runs) != count)):
        mismatch = ("%d meshes in the scene against %d in bodypart %d model %d%s, so its faces "
                    "cannot be matched to the file's meshes" % (
                        len(runs), count - (0 if kept else len(empty)), bi, mi,
                        ", where " + " and ".join(problems) if problems else ""))
    if not kept:
        why = why or "every vertex in the scene was added, or joined from another object"
        carries = []
        has_flexes = any(x.kids for x in mr.kids)
        if are_flexes_rewritten:
            has_flexes = False
        elif has_flexes and _is_split_as_in_file(mr, runs, donor_tris, place):
            has_flexes = False
        if has_flexes:
            carries.append("morphs, which the file keeps by vertex number")
        if cloth:
            carries.append("a cloth, which the file ties to its vertices by number")
        if carries:
            asked = ("%s: the file's own vertex numbering could not be recovered -- %s -- "
                     "and this model carries %s%s%s"
                     % (obj.name, why, " and ".join(carries),
                        ". The scene has %s, which names no mesh of the file" % new_faces
                        if new_faces else "",
                        ". No face is on the material slot of %s" % gone if without else ""))
            choices = [("keep", "Keep the file's mesh",
                        "%s's model is written as the file has it, and the rest as the scene "
                        "has it" % obj.name)]
            if mismatch is not None:
                asked += ". Nor can the model be rebuilt without them, with " + mismatch
            else:
                lidded = _eyes_with_lid_morphs_only_on_model(d, bi, mi) if has_flexes else []
                lacks = listed(w for w, on in (
                    ("its morphs", has_flexes),
                    ("the lid flexes of %d eyeball%s naming them"
                     % (len(lidded), "" if len(lidded) == 1 else "s"), bool(lidded)),
                    ("its cloth", bool(cloth)), (gone, bool(without))) if on)
                asked = _offer_rebuild_within_vertex_limit(asked, choices, (
                    "rebuild", "Rebuild it without them",
                    "%s's model is rebuilt from the scene, and the file then lacks %s%s"
                    % (obj.name, lacks, ". A new mesh holds the %s" % new_faces
                       if new_faces else "")), runs)
            if ask("vertex_numbering_not_recovered", obj.name, asked, choices) == "keep":
                return None
            drop_cloth, drop_flexes = bool(cloth), has_flexes
    if mismatch is not None:
        ask("mesh_count_changed", obj.name, "%s: %s" % (obj.name, mismatch),
            [_keep_file_mesh_choice(obj.name)])
        return None
    if without and asked is None:
        if ask("mesh_count_changed", obj.name,
               "%s: no face is on the material slot of %s%s"
               % (obj.name, gone, ", and the scene has %s, which names no mesh of the file"
                  % new_faces if new_faces else ""),
               [("without_mesh", "Write the model without %s"
                 % ("that mesh" if len(without) == 1 else "those meshes"),
                 "%s's model is written from the scene, and the file then lacks %s. The "
                 "texture and the skin table stay as they are%s"
                 % (obj.name, gone, ". A new mesh holds the %s" % new_faces
                    if new_faces else "")),
                _keep_file_mesh_choice(obj.name)]) == "keep":
            return None
    elif new_faces and asked is None and count:
        if ask("mesh_count_changed", obj.name,
               "%s: the file's own vertex numbering could not be recovered -- %s -- and the "
               "scene has %s, which names no mesh of the file" % (obj.name, why, new_faces),
               [("new_mesh", "Write them as a new mesh",
                 "%s's model is rebuilt from the scene, with a mesh more for each such slot, "
                 "which its material draws" % obj.name),
                _keep_file_mesh_choice(obj.name)]) == "keep":
            return None
    # After the questions, since an answer of Keep keeps the file's cloth object.
    if remake:
        mr.extra["cloth"] = None
    all_origins, all_carry = origins, carry
    new_runs, runs, origins, carry = runs[count:], runs[:count], origins[:count], carry[:count]
    if kept:
        runs, origins, carry, was = _in_file_order(
            runs, origins, _carry_with_copies(mr, runs, origins, carry, edits), carry)
        all_origins, all_carry = origins + all_origins[count:], was + all_carry[count:]
    # `origins` is one list per run and the written model-local numbering is the runs
    # concatenated in that order, which is the order `replace_model` is handed.
    vertex = [vi for run in origins for vi in run]
    meshes = [(None, v, f) for _slot, v, f in runs]
    flips = cloth_flip_bits(obj, vertex, scratch_mod.numbers_of_file_cloths(
        obj, mr.extra["cloth"]["cols"])[0]) if mr.extra.get("cloth") else None
    cloth_tris = None
    if mr.extra.get("cloth"):
        starts = [0]
        for _slot, v, _f in runs:
            starts.append(starts[-1] + len(v))
        at_place = cloth_mod.joined_places([tuple(p[0]) for _slot, v, _f in runs for p in v])
        alike = iter(_sides_split_alike(
            obj.data, [tuple(i + j for j in t) for i, (_slot, _v, f) in zip(starts, runs)
                       for t in f], vertex, at_place))
        cloth_tris = [[tuple(j - i for j in next(alike)) for _t in f]
                      for i, (_slot, _v, f) in zip(starts, runs)]
    rigid_sources = scratch_mod.vertices_on_rigid_faces(obj.data)
    stop = None if drop_cloth else build_mod.cloth_rebuild_stop(
        d, bi, mi, meshes, carry if kept else None, flips, vertex, cloth_tris, rigid_sources)
    if stop is not None:
        asked = "%s: %s" % (obj.name, stop[1])
        choices = [("keep", "Keep the file's mesh",
                    "%s's model is written as the file has it, with its cloth binding, and "
                    "the rest as the scene has it" % obj.name)]
        cols = mr.extra["cloth"]["cols"]
        remake = bool(stop[0] == "cloth_table_wider_than_one_column" and remake_cloth
                      and obj.get("vtmb_cloth") and all(
                          scratch_mod.stamped_particles(obj, number) is not None
                          for number in scratch_mod.numbers_of_file_cloths(obj, cols)))
        asked = _offer_rebuild_within_vertex_limit(asked, choices, (
            "rebuild", "Rebuild it with its cloth",
            "%s's model is rebuilt from the scene, and each cloth that the mesh still has is "
            "made again from its faces, pin group and settings" % obj.name) if remake else (
            "rebuild", "Rebuild it without cloth",
            "%s's model is rebuilt from the scene, and the file then lacks %s. "
            "The collision capsules and spheres stay"
            % (obj.name, "its cloth binding" if cols == 1 else
               "all %d cloths of it, those that nobody edited too" % cols)), meshes)
        if ask(stop[0], obj.name, asked, choices) == "keep":
            return None
        drop_cloth = not remake
        if remake:
            mr.extra["cloth"] = None
    # After every question, since the file's mesh is kept with its flexes.
    if are_flexes_rewritten and not kept:
        rows = _flex_rows(stamped_flex_keys(obj))
        keys = [kb.name for kb in obj.data.shape_keys.key_blocks[1:]]
        held = build_mod.flex_groups(d, bi, mi)
        edits["flex_groups"] = held
        # The mesh never had the file's normals where the import put no number on its vertices.
        if not has_scene_numbering(obj):
            edits["numbering_lost"] = why, {name for name in keys if rows.get(name) in held}
        build_mod.clear_flexes(d, bi, mi)
    lost = []
    if drop_cloth:
        cl = mr.extra["cloth"]
        lost.append("its cloth binding, %d object%s over %d row%s binding %d mesh%s"
                    % (len(cl["slots"]), "" if len(cl["slots"]) == 1 else "s",
                       cl["rows"], "" if cl["rows"] == 1 else "s",
                       len(cl["meshes"]), "" if len(cl["meshes"]) == 1 else "es"))
        mr.extra["cloth"] = None
    if drop_flexes:
        edits["lids_dropped"] = _eyes_with_lid_morphs_only_on_model(d, bi, mi)
        n = build_mod.clear_flexes(d, bi, mi)
        lost.append("its %d morph-target record%s" % (n, "" if n == 1 else "s"))
        n = len(edits["lids_dropped"])
        if n:
            lost.append("the lid flexes and lid targets of %d eyeball%s"
                        % (n, "" if n == 1 else "s"))
    edits["emptied_flexes"] = []
    if kept and empty:
        ident = scratch_mod.identity_map(obj, obj.data)
        edits["emptied_flexes"] = [
            (kids, {b - at: vi for b, vi in ident.items()})
            for at, kids in build_mod.mesh_flexes(mr, empty, place)]
        for k in without:
            n, at = struct.unpack_from("<2i", mr.kids[k].raw, 0x08)
            edits["deleted"] -= sum(1 for b in ident if at <= b < at + n)
    copies = _cloth_copies_in_other_mesh(obj, mr, runs, origins, carry) if kept else ()
    faces, edits["tangents"], flex, edits["cloth"] = build_mod.replace_model(
        d, bi, mi, meshes, donor_tris=donor_tris,
        carry=carry if kept else None, flips=flips, place=place, sources=vertex,
        cloth_tris=cloth_tris, rigid_sources=rigid_sources)
    # The emptied meshes' records leave with them, and those of a vertex another mesh draws
    # are written there.
    drawn = set(vertex)
    moved = sum(1 for kids, at in edits["emptied_flexes"] for fx in kids
                for j, *_delta in build_mod.flex_record_deltas(fx) if at.get(j) in drawn)
    edits["flex_dropped"] = flex[0] - moved
    edits["flex_emptied"] = flex[1] - sum(len(kids) for kids, _at in edits["emptied_flexes"])
    edits["origins"], edits["carry"], edits["new_runs"] = all_origins, all_carry, new_runs
    edits["remake_cloth"], edits["without"] = remake, without
    cl = mr.extra.get("cloth")
    edits["rigid_copies"] = sum(
        k not in cl["meshes"] or cl["data"][cl["meshes"][k][0][0] + i] == 0xff
        for k, i in copies) if cl else 0
    # A copy on another mesh's slot is in `rigid_copies`.
    rigid = {origins[k][i] for k, ((own_at, _p34, _p38), n) in cl["meshes"].items()
             for i in range(n) if cl["data"][own_at + i] == 0xff} if cl else set()
    edits["rigid_moved_copies"] = collections.Counter(
        has_pin for vs, has_pin in moved_copies for _vi in vs & rigid)
    edits["copied"] = scratch_mod.copied_vertices(obj, obj.data) if kept else {}
    if lost:
        edits["left_out"] = (lost, asked, drop_flexes)
    if d.bodyparts[bi].kids[mi].extra.get("cloth"):
        # The cloth object now names the WRITTEN numbering, which is Blender's only where
        # nothing was added or deleted, so `cloth_edits` reads the scene through this.
        outcome = edits["cloth"]
        edits["cloth_map"] = {
            "vertex": vertex, "runs": [len(v) for _s, v, _f in runs],
            "written": [v[0] for _s, verts, _f in runs for v in verts],
            "carry": carry if kept else None,
            "regenerated": isinstance(outcome, dict) and "renumbered" not in outcome}
    return faces, unskinned, kept, edits


def _is_split_as_in_file(mr, runs, donor_tris, place):
    """Whether `runs`, split with no tag to number them by, number the vertices as model `mr`
    of the file does: the same triangles, and most vertices where the file has them."""
    if struct.unpack_from("<i", mr.raw, 0x9c)[0] or donor_tris is None:
        return False
    counts = [struct.unpack_from("<i", x.raw, 0x08)[0] for x in mr.kids]
    if [len(v) for _s, v, _f in runs] != counts:
        return False
    tris, at = [], 0
    for _s, verts, faces in runs:
        tris += [tuple(at + i for i in t) for t in faces]
        at += len(verts)
    if _canon_faces(tris) != _canon_faces(donor_tris):
        return False
    move = mathutils.Matrix(place) if place is not None else mathutils.Matrix()
    num_in_place = sum(
        1 for i, v in enumerate(v for _s, verts, _f in runs for v in verts)
        if (move @ mathutils.Vector(struct.unpack_from("<3f", mr.extra["verts"], i * 44 + 12))
            - mathutils.Vector(v[0])).length <= build_mod.PLACED_POSITION_TOL)
    return num_in_place * 2 > at


def moved_by_shape_keys(obj, members):
    """The entries of `members`, Blender vertices of `obj`, that a shape key moves. All of
    them where `obj` has no shape key to tell by."""
    keys = obj.data.shape_keys
    if keys is None or not members:
        return members
    base, *others = [[tuple(v.co) for v in kb.data] for kb in keys.key_blocks]
    moved = {vi for co in others for vi in moved_vertices(co, base)}
    return [vi for vi in members if vi in moved]


def _carry_with_copies(mr, runs, origins, carry, edits):
    """`carry` with each copy of an original that an earlier export wrote, at a seam or a hard
    edge, naming the record it wrote: one no vertex of the scene claims, where the original's
    own is, the nearest UV first. The scene has no tag for a copy, so without this every
    export after counts it as deleted and added again."""
    if struct.unpack_from("<i", mr.raw, 0x9c)[0]:
        return carry
    old, spans = mr.extra["verts"], [struct.unpack_from("<2i", x.raw, 0x08) for x in mr.kids]
    place = {vi: old[(off + j) * 44 + 12:(off + j) * 44 + 24]
             for (_n, off), run, was in zip(spans, origins, carry)
             for vi, j in zip(run, was) if j is not None and vi is not None}
    out = []
    for (n, off), (_slot, verts, _tris), run, was in zip(spans, runs, origins, carry):
        was, free = list(was), {}
        for j in sorted(set(range(n)) - set(was)):
            free.setdefault(old[(off + j) * 44 + 12:(off + j) * 44 + 24], []).append(j)
        pairs = []
        for i, vi in enumerate(run if free else ()):
            for j in free.get(place.get(vi), ()) if was[i] is None else ():
                *normal, u, v = struct.unpack_from("<5f", old, (off + j) * 44 + 24)
                duv = max(abs(u - verts[i][2][0]), abs(v - verts[i][2][1]))
                pairs.append((round(duv, 6), not mdl_mod.is_same_normal(normal, verts[i][1]),
                              i, j))
        claimed = set()
        for _duv, _is_other_normal, i, j in sorted(pairs):
            if was[i] is None and j not in claimed:
                was[i] = j
                claimed.add(j)
        edits["added"] -= len(claimed)
        edits["deleted"] -= len(claimed)
        out.append(was)
    return out


def _in_file_order(runs, origins, carry, all_carry):
    """The four with each run's vertices that `carry` numbers first and in the file's order,
    which a mesh losing none then keeps for its own, as `mdl_build._regrow_cloth` needs."""
    out = [], [], [], []
    for (slot, verts, tris), run, was, was_before in zip(runs, origins, carry, all_carry):
        order = sorted(range(len(verts)), key=lambda i: (was[i] is None, was[i] or 0))
        at = {i: j for j, i in enumerate(order)}
        out[0].append((slot, [verts[i] for i in order],
                       [tuple(at[i] for i in t) for t in tris]))
        for rows, row in zip(out[1:], (run, was, was_before)):
            rows.append([row[i] for i in order])
    return out


def _meshes_without_faces(mr, obj, empty, donor_tris=None):
    """([file mesh], their names for a message): the meshes outside `empty` that have vertices
    in the file and no face on their slot. None where `vtmb_meshes` holds another mesh count,
    or where one is an eyeball's, which the eyeball questions settle.

    With `donor_tris`, the triangles the model's file draws, an eyeball's mesh is left out
    alone, and so is a mesh the file draws no triangle of either."""
    stash = obj.get("vtmb_meshes") or ()
    if len(stash) != len(mr.kids):
        return [], ""
    moves, used = slot_moves(obj)[0], {p.material_index for p in obj.data.polygons}
    out = [j for j, (_slot, n) in enumerate(stash)
           if int(n) and j not in empty and slot_of(stash, moves, j) not in used]
    eyes = {j for j in out if struct.unpack_from("<i", mr.kids[j].raw, 0x18)[0] == 1}
    if donor_tris is not None:
        drawn = {t[0] for t in donor_tris}
        at = [struct.unpack_from("<2i", x.raw, 0x08) for x in mr.kids]
        out = [j for j in out if j not in eyes
               and not drawn.isdisjoint(range(at[j][1], at[j][1] + at[j][0]))]
    elif eyes:
        return [], ""
    names = [str(x) for x in obj.get("vtmb_slot_mats") or ()]
    return out, listed("file mesh %d%s" % (j, " (%s)" % names[int(stash[j][0])]
                                           if int(stash[j][0]) < len(names) else "")
                       for j in out)


def _has_cloth_copies_in_other_mesh(obj, origins, carry, cloths):
    """Whether a vertex the import stamped with a particle of one of the model's `cloths` cloth
    objects is copied into a mesh other than its own, which happens where a face of it changed
    to that mesh's slot or to a new one."""
    from . import blender_scratch as scratch_mod
    stamps = [scratch_mod.stamped_particles(obj, nth)
              for nth in scratch_mod.numbers_of_file_cloths(obj, cloths)]
    on_cloth = {vi for s in stamps for vi, p in enumerate(s or ()) if p}
    home = {vi: k for k, was in enumerate(carry)
            for vi, o in zip(origins[k], was) if o is not None}
    return any(o is None and vi in on_cloth and home.get(vi) != k
               for k, was in enumerate(carry) for vi, o in zip(origins[k], was))


def _moved_cloth_copies(obj, cloths):
    """[(vertices, whether one is in a pin group or stands on a cloth vertex of the file)] of the
    cloth faces in each connected part of the mesh that has none of the file's own vertices and
    stands somewhere else than they do, as faces duplicated in Edit Mode do. A part that is
    pinned everywhere is left out. `cloths` is the number of the model's cloth objects."""
    from . import blender_scratch as scratch_mod
    me, ident = obj.data, scratch_mod.identity_map(obj, obj.data)
    att = me.attributes.get(FACE_ATTR)
    if not ident or att is None or att.domain != "FACE" or len(ident) == len(me.vertices):
        return []
    place = [tuple(round(c, 4) for c in v.co) for v in me.vertices]
    originals, parent = set(ident.values()), list(range(len(me.vertices)))

    def root(i):
        while parent[i] != i:
            parent[i] = i = parent[parent[i]]
        return i

    at = {}
    for vi in set(range(len(place))) - originals:
        parent[root(vi)] = root(at.setdefault(place[vi], vi))
    for p in me.polygons:
        for vi in p.vertices[1:]:
            parent[root(vi)] = root(p.vertices[0])
    beside = {root(vi) for vi in originals}
    stands_on = _find_by_position({place[vi]: vi for vi in originals})
    parts, on_cloth = {}, {}
    for p, x in zip(me.polygons, att.data):
        if x.value == 1 and root(p.vertices[0]) not in beside:
            parts.setdefault(root(p.vertices[0]), set()).update(p.vertices)
        elif x.value == 1:
            on_cloth.update((place[vi], vi) for vi in originals.intersection(p.vertices))
    pinned = set().union(*(scratch_mod._pinned_vertices(obj, nth)
                           for nth in scratch_mod.numbers_of_file_cloths(obj, cloths)))
    joins_cloth = _find_by_position(on_cloth)
    return [(vs, any(vi in pinned or joins_cloth(place[vi]) is not None for vi in vs))
            for vs in parts.values()
            if vs - pinned and any(stands_on(place[vi]) is None for vi in vs)]


def _cloth_copies_in_other_mesh(obj, mr, runs, origins, carry):
    """{(mesh, vertex)} of a split that kept the numbering: the added vertices of each face whose
    corners all copy ones the file's cloth binds in another mesh. Unlike
    `_has_cloth_copies_in_other_mesh` it needs no particle stamp."""
    from . import blender_scratch as scratch_mod
    cl, ident = mr.extra.get("cloth"), scratch_mod.identity_map(obj, obj.data)
    if not cl or not ident or not obj.get("vtmb_cloth", 1):
        return set()
    bound = {}
    for k, ((own_at, _p34, _p38), n) in cl["meshes"].items():
        at = struct.unpack_from("<i", mr.kids[k].raw, 0x0c)[0]
        bound.update((ident[at + j], k) for j in range(n)
                     if cl["data"][own_at + j] != 0xff and at + j in ident)
    return {(k, i) for k, (_slot, _verts, tris) in enumerate(runs) for t in tris
            if all(bound.get(origins[k][i], k) != k for i in t)
            for i in t if carry[k][i] is None}


def _runs_by_file_mesh(obj, runs, origins, empty, count):
    """(runs, origins, problems, new faces) of a split that lost the file's numbering, one run
    per file mesh of the model's `count` in file order, paired by the slot each speaks through
    now, then one per slot naming none, which "new faces" counts for a message.

    A mesh in `empty`, or with no vertex in the file, gets an empty run. `problems` says which
    other meshes have no face, and the runs come back as given. An object whose
    `vtmb_meshes` holds another mesh count, or none, comes back as given too, by position."""
    stash = obj.get("vtmb_meshes") or ()
    if len(stash) != count:
        return runs, origins, [], ""
    moves, mats = slot_moves(obj)[0], obj.data.materials
    names = [str(x) for x in obj.get("vtmb_slot_mats") or ()]
    left = {run[0]: (run, orig) for run, orig in zip(runs, origins)}
    paired, problems, new_faces = [], [], []
    for j, (was, n) in enumerate(stash):
        slot = slot_of(stash, moves, j)
        got = None if j in empty else left.pop(slot, None)
        if got is None and int(n) and j not in empty:
            problems.append("%d%s" % (j, " (%s)" % names[was] if was < len(names) else ""))
        paired.append(got or ((slot, [], []), []))
    for slot, (run, orig) in sorted(left.items()):
        name = mats[slot].name if slot < len(mats) and mats[slot] else "no material"
        n = len(run[2])
        new_faces.append("%s on material slot %d (%s)"
                         % ("%d triangle%s" % (n, "" if n == 1 else "s") if not new_faces else n,
                            slot, name))
        paired.append((run, orig))
    if problems:
        return (runs, origins,
                ["no face is on the material slot of file mesh " + listed(problems)]
                + ([listed(new_faces) + ", which names no mesh of the file"] if new_faces else []),
                "")
    return [x[0] for x in paired], [x[1] for x in paired], [], listed(new_faces)


NEW_MESH_WITHOUT_CLOTH = "on the new mesh of %r, which gets no cloth binding"


def _vertices_on_cloth(cl, origins):
    """The Blender vertices a model's cloth binds, `origins` naming them per written mesh."""
    return {origins[k][j] for k, ((own_at, _p34, _p38), n) in cl["meshes"].items()
            for j in range(n) if cl["data"][own_at + j] != 0xff}


def add_new_meshes(d, obj, bi, mi, edits, family, added, shown):
    """`rebuild_cell`'s `new_runs` written as meshes after the model's last, which cloth kept
    from the file doesn't bind: [(mesh index, slot, skinref, material, triangles, vertices on
    that cloth)]. `shown` is `_shown_skin_refs`."""
    mats, out = obj.data.materials, []
    cl = (d.bodyparts[bi].kids[mi].extra.get("cloth")
          if edits["new_runs"] and obj.get("vtmb_cloth", 1) else None)
    cloth = _vertices_on_cloth(cl, edits["origins"]) if cl else ()
    for slot, verts, tris in edits["new_runs"]:
        name = mats[slot].name if slot < len(mats) and mats[slot] else obj.name
        ref = _skin_ref(d, _material_index(d, name, added), family,
                        _shown_skin_ref(shown, obj, name))
        k = build_mod.add_mesh_to_model(d, bi, mi, ref, verts, tris)
        out.append((k, slot, ref, name, tris,
                    sum(1 for vi in edits["origins"][k] if vi in cloth)))
    return out


# Hard edges in the 195 flexed models start at 5 degrees between the copies' normals.
SEAM_MAX_NORMAL_DEGREES = 1.0


def _seam_weld_map(me, coords):
    """For each vertex, the first vertex at its exact position in `coords` whose written normal
    lies within SEAM_MAX_NORMAL_DEGREES of its own, or else itself (BUGS 189)."""
    cos_max = math.cos(math.radians(SEAM_MAX_NORMAL_DEGREES))
    count = len(me.vertices)
    normals = _one_normal(me, count, _stashed(me, NORMAL_ATTR, count, width=3,
                                              field="vector"))[0]
    out = list(range(count))
    roots = {}
    for vi in range(count):
        n = normals[vi]
        length = math.sqrt(sum(c * c for c in n)) if n else 0.0
        if not length:
            continue
        here = roots.setdefault(tuple(coords[vi]), [])
        for wi, m, m_length in here:
            if sum(a * b for a, b in zip(n, m)) >= cos_max * length * m_length:
                out[vi] = wi
                break
        else:
            here.append((vi, n, length))
    return out


def _vertex_normals(me, coords, weld_map=None):
    """Per-vertex normals off `coords`, area-weighted over the mesh's own triangles. Every
    vertex `weld_map` sends to one vertex gets the normal of their summed triangles.

    The file's own normals are not the base here: what a flex record adds is the CHANGE
    a morph makes, so both sides have to be computed the same way for the difference to
    mean anything.
    """
    acc = [[0.0, 0.0, 0.0] for _ in range(len(me.vertices))]
    for tri in me.loop_triangles:
        a, b, c = (coords[i] for i in tri.vertices)
        u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        # Not normalised: the cross product's length is twice the triangle's area, which
        # is the weight studiomdl and Blender both use.
        n = (u[1] * v[2] - u[2] * v[1],
             u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0])
        for i in tri.vertices:
            acc[i][0] += n[0]
            acc[i][1] += n[1]
            acc[i][2] += n[2]
    if weld_map is not None:
        for vi, wi in enumerate(weld_map):
            if wi != vi:
                for c in range(3):
                    acc[wi][c] += acc[vi][c]
        acc = [acc[wi] for wi in weld_map]
    out = []
    for n in acc:
        L = (n[0] ** 2 + n[1] ** 2 + n[2] ** 2) ** 0.5
        out.append((n[0] / L, n[1] / L, n[2] / L) if L else (0.0, 0.0, 0.0))
    return out


# A record whose two magnitude bytes both round to zero says nothing and still costs 8
# bytes, so the step each byte spells is what decides whether a vertex is in the flex at
# all: 8.0/255 = 0.0314 units of position, 2.0/255 = 0.00784 of normal.
FLEX_POS_STEP = build_mod.M.FLEX_POSITION_DELTA_SCALE / 255.0
FLEX_NRM_STEP = build_mod.M.FLEX_NORMAL_DELTA_SCALE / 255.0


# What an import puts on an object with shape keys: their names, and the flexdesc and the four
# targets of each. The armature has those of all models of its file.
FLEX_KEY_STAMPS = ("vtmb_flex_names", "vtmb_flex_descs", "vtmb_flex_targets")


def stamped_flex_keys(obj):
    """{shape key name: (flexdesc, its four targets)} of the import's stamps on `obj`."""
    names, *rows = (obj.get(key) or () for key in FLEX_KEY_STAMPS)
    return dict(zip(names, zip(*rows)))


def key_flex(name, names, descs, targets):
    """(flexdesc, target or None) for the shape key called `name`, off the import's stamps.

    Matched by the name the import assigned rather than by position: a key renamed or
    reordered in Blender must not take another flex's numbers. A key the file did not carry
    gets studiomdl's default target and a flexdesc of its own name.
    """
    fd, t = name, None
    if name in names:
        at = names.index(name)
        if at < len(targets):
            t = tuple(float(c) for c in targets[at])
        if descs is not None and at < len(descs):
            fd = str(descs[at])
    return fd, t


def key_coordinates(obj, kb, base):
    """Where Blender draws each vertex with `kb` alone at value 1, `base` being the first
    key's coordinates: `kb` adds its difference from the key it is relative to, times each
    vertex's weight in its vertex group."""
    co = [tuple(v.co) for v in kb.data]
    first = obj.data.shape_keys.key_blocks[0]
    group = obj.vertex_groups.get(kb.vertex_group) if kb.vertex_group else None
    if kb.relative_key == first and group is None:
        return co
    rel = base if kb.relative_key == first else [tuple(v.co) for v in kb.relative_key.data]
    weights = [1.0] * len(co)
    if group is not None:
        weights = [sum(g.weight for g in v.groups if g.group == group.index)
                   for v in obj.data.vertices]
    return [tuple(b[c] + w * (p[c] - r[c]) for c in range(3))
            for b, w, p, r in zip(base, weights, co, rel)]


def moved_vertices(co, base):
    return [i for i in range(len(co))
            if max(abs(co[i][c] - base[i][c]) for c in range(3)) > 1e-6]


def key_deltas(me, co, base, base_n, moved, scale=1.0, weld_map=None):
    """[(Blender vertex, position delta, normal delta)] in file units, over every vertex
    once `moved` is not empty. `weld_map` is the one `base_n` was computed with.

    A vertex that stays put still turns when a face around it moves, and studiomdl writes
    it with a zero position delta; looking at `moved` alone dropped that ring (BUGS 187).
    A vertex under half a step of both bytes is left out: its record would say nothing.
    """
    if not moved:
        return []
    morph_n = _vertex_normals(me, co, weld_map)
    moved = set(moved)
    out = []
    for vi in range(len(co)):
        if vi in moved:
            delta = tuple((co[vi][c] - base[vi][c]) / scale for c in range(3))
        else:
            delta = (0.0, 0.0, 0.0)
        ndelta = tuple(morph_n[vi][c] - base_n[vi][c] for c in range(3))
        if (sum(c * c for c in delta) ** 0.5 < FLEX_POS_STEP / 2.0
                and sum(c * c for c in ndelta) ** 0.5 < FLEX_NRM_STEP / 2.0):
            continue
        out.append((vi, delta, ndelta))
    return out


def shape_key_flexes(d, obj, bi, mi, scale=1.0, origins=(), meshes_not_in_scene=(), carry=(),
                     copied=None, emptied=()):
    """Rebuild one model's flexes from its shape keys. (keys, records, skipped, why, two).

    The vertanim key is mesh-local and the reader adds it to the mesh's own first vertex,
    so the file's partition has to be recoverable before a key can be written at all --
    `original_runs` is what recovers it, and its members are in file order, member k of
    run r being mesh r's vertex k. `origins` is a rebuild's, the Blender vertex of every
    written one per mesh, which with `carry` places every vertex of the rebuilt model.
    Without it an added vertex's delta is counted as skipped.

    The file's own flexes go first. A key that still moves every vertex by what its
    records say is unedited, and those records go back byte for byte, normal deltas and
    all. A copy the key moves as its original gets the original's record, and any other
    vertex the edit added gets the key's delta. Every mesh of any other key is written as
    the scene's morph entire: a shape key holds coordinates only, so the normal delta is
    recomputed from the morphed geometry and the file's own is gone. `carry`, `copied` and
    `emptied` are `mdl_build.copy_flexes`'s.

    `two` names the keys carried whole. `gone` names each of the file's (flexdesc,
    target) records no key claims any more, which go unwritten, and `unkeyed` is how many
    records a model with no shape key at all keeps as the file had them. Keys an import
    before 2026-10-15 made ask (`prestamp_flexes`), and Keep leaves the file's records.
    `meshes_not_in_scene` names file meshes the scene has no vertex of, on which an edited
    key keeps the file's records.
    """
    from . import blender_scratch as scratch_mod
    me = obj.data
    keys = me.shape_keys
    two = {"carried": [], "gone": [], "unkeyed": 0}
    if keys is None or len(keys.key_blocks) < 2:
        # No key is read as no edit, so deleting every key cannot remove a flex.
        two["unkeyed"] = sum(len(x.kids) for x in d.bodyparts[bi].kids[mi].kids)
        return 0, 0, 0, None, two
    if prestamp_flexes(obj):
        ask("shape_keys_summed_by_old_import", obj.name, _summed_keys(obj.name),
            [("keep", "Keep the file's flex records",
              "%s's flex records are written as the file has them, as unticking Shape keys as "
              "flexes would do for this object alone" % obj.name)])
        return 0, 0, 0, None, two
    why = []
    runs = scratch_mod.original_runs(obj, me, why, empty=meshes_not_in_scene)
    if runs is None:
        return 0, 0, 0, (why[0] if why else "the file's partition was not recoverable"), two
    me.calc_loop_triangles()
    if any(carry):
        # `_in_file_order` puts a copy that has a record in the file between these.
        local = {vi: (k, j) for k, (run, was) in enumerate(zip(origins, carry))
                 for j, vi in enumerate(run) if vi is not None and was and was[j] is not None}
    else:
        local = {vi: (k, j) for k, (_slot, members) in enumerate(runs)
                 for j, vi in enumerate(members)}
    copies = {}
    for k, run in enumerate(origins):
        for j, vi in enumerate(run):
            if vi is not None and local.get(vi) != (k, j):
                copies.setdefault(vi, []).append((k, j))

    blocks = list(keys.key_blocks)
    base = [tuple(v.co) for v in blocks[0].data]
    weld = _seam_weld_map(me, base)
    base_n = _vertex_normals(me, base, weld)
    targets = obj.get("vtmb_flex_targets") or []
    names = list(obj.get("vtmb_flex_names") or [])
    descs = obj.get("vtmb_flex_descs")
    # Read before the clear: the file's records are already on the written numbering.
    held = build_mod.flex_groups(d, bi, mi)
    from_emptied = _emptied_flex_groups(d, emptied)
    in_emptied = {vi for _kids, at in emptied for vi in at.values()}
    copied = copied or {}
    meshes = d.bodyparts[bi].kids[mi].kids
    # Each record's place in its mesh, so a key the file carried goes back where the file
    # had it. Key order differs from the file's on 71 of the 195 flexed models.
    place = {id(rec): j for mesh in meshes for j, rec in enumerate(mesh.kids)}
    rank = {}
    claimed = set()
    build_mod.clear_flexes(d, bi, mi)
    nkeys = nrec = skipped = nnew = 0
    for kb in blocks[1:]:
        co = key_coordinates(obj, kb, base)
        moved = moved_vertices(co, base)
        fd, t = key_flex(kb.name, names, descs, targets)
        # A key with no stamp claims no file record: it is one the user made.
        name = (fd, build_mod.flex_target_key(t)) if descs is not None and t is not None else None
        group = held.get(name, ([], {}) if name in from_emptied else None)
        # Before the no-move test: the two eyelid records of a pair can cancel exactly, and
        # a key holding their sum then moves nothing.
        slot, deltas = {}, None
        if group is not None:
            claimed.add((fd, build_mod.flex_target_key(t)))
            recs, total = group
            for k, rec in recs:
                slot.setdefault(k, place[id(rec)])
            off = _vertices_off_sum(co, base, local, total, scale)
            if off and moved:
                deltas = key_deltas(me, co, base, base_n, moved, scale, weld)
            if not off or (deltas and _is_written_key(recs, off, deltas, local)):
                for k, rec in recs:
                    meshes[k].kids.append(rec)
                    rank[id(rec)] = (0, place[id(rec)])
                heads, sums = from_emptied.get(name, (set(), {}))
                heads = heads | {bytes(rec.raw[:0x14]) for _k, rec in recs}
                own = set()
                for vi in copies:
                    was = copied.get(vi, vi)
                    want = ([(a - b) / scale for a, b in zip(co[was], base[was])]
                            if was in local else
                            sums.get(was, NO_DELTA) if was in in_emptied else None)
                    if want is None or _is_off(co, base, vi, want, scale):
                        own.add(vi)
                if copies:
                    build_mod.copy_flexes(d, bi, mi, origins, carry, copied, emptied, heads, own)
                if own and moved:
                    if deltas is None:
                        deltas = key_deltas(me, co, base, base_n, moved, scale, weld)
                    mine = {}
                    for vi, delta, ndelta in deltas:
                        for k, j in copies[vi] if vi in own else ():
                            mine.setdefault(k, []).append((j, delta, ndelta))
                    for k in sorted(mine):
                        build_mod.extend_flex(d, bi, mi, k, fd, sorted(mine[k]), t, heads)
                for mesh in meshes:
                    for rec in mesh.kids:
                        if bytes(rec.raw[:0x14]) in heads:
                            nrec += struct.unpack_from("<i", rec.raw, 0x14)[0] & 0xFFFF
                        rank.setdefault(id(rec), (1, nnew))
                two["carried"].append(kb.name)
                nkeys += 1
                continue
            else:
                for k, rec in recs:
                    if k in meshes_not_in_scene:
                        meshes[k].kids.append(rec)
                        rank[id(rec)] = (0, place[id(rec)])
        if not moved:
            continue
        per_mesh = {}
        if deltas is None:
            deltas = key_deltas(me, co, base, base_n, moved, scale, weld)
        for vi, delta, ndelta in deltas:
            at = ([local[vi]] if vi in local else []) + copies.get(vi, [])
            skipped += not at
            for k, j in at:
                per_mesh.setdefault(k, []).append((j, delta, ndelta))
        if not per_mesh:
            continue
        # What an earlier export wrote of a key with no stamp is replaced here, not lost.
        claimed.add((fd, build_mod.flex_target_key(build_mod.FLEX_TARGET if t is None else t)))
        nkeys += 1
        nnew += not slot
        for k in sorted(per_mesh):
            recs = sorted(per_mesh[k])
            build_mod.add_flex(d, bi, mi, k, fd, recs, t)
            rank[id(meshes[k].kids[-1])] = (0, slot[k]) if k in slot else (1, nnew)
            nrec += len(recs)
    _file_order(meshes, rank)
    two["gone"] = _unclaimed(_with_records_of_others(d, held, emptied), claimed, obj)
    return nkeys, nrec, skipped, None, two


def _shape_keys_off_file(d, bi, mi, obj, local, scale, others=()):
    """({vertices}, [key names]) that the shape keys of `obj` move otherwise than the flex
    records of the model at (bi, mi) of `d`, keys the scene no longer has included. `local` is
    {vertex: (the file's mesh, index in it)}, a copy's being its original's. Where the model has
    records, `mdl_build.copy_flexes` counts the moved vertices that are in no file mesh. `others`
    is `flexes_of_other_models`'s, whose vertices are compared with their own records."""
    me = obj.data
    blocks = list(me.shape_keys.key_blocks)
    base = [tuple(v.co) for v in blocks[0].data]
    names = list(obj.get("vtmb_flex_names") or [])
    descs, targets = obj.get("vtmb_flex_descs"), obj.get("vtmb_flex_targets") or []
    held = build_mod.flex_groups(d, bi, mi, [kids for kids, _at in others])
    num_meshes = len(d.bodyparts[bi].kids[mi].kids)
    local = {**local, **{vi: (num_meshes + i, j) for i, (_kids, at) in enumerate(others)
                         for j, vi in at.items()}}
    verts, edited, claimed, normals = set(), [], set(), None
    for kb in blocks[1:]:
        co = key_coordinates(obj, kb, base)
        fd, t = key_flex(kb.name, names, descs, targets)
        group = fd, build_mod.flex_target_key(build_mod.FLEX_TARGET if t is None else t)
        claimed.add(group)
        recs, total = held.get(group, ((), {}))
        off = {vi for vi in (local if held else range(len(base)))
               if _is_off(co, base, vi, total.get(local.get(vi), NO_DELTA), scale)}
        if off and recs and all(vi in local for vi in off):
            if normals is None:
                me.calc_loop_triangles()
                weld = _seam_weld_map(me, base)
                normals = _vertex_normals(me, base, weld)
            deltas = key_deltas(me, co, base, normals, moved_vertices(co, base), scale, weld)
            if _is_written_key(recs, off, deltas, local):
                off = set()
        if off:
            verts |= off
            edited.append(kb.name)
    for key, fd, step, _n in _unclaimed(held, claimed, obj):
        total = [held[at][1] for at in held if at[0] == fd][step - 1]
        verts |= {vi for vi, at in local.items() if at in total}
        edited.append("%s, deleted or renamed" % key)
    return verts, edited


def flexed_models(d, m):
    """{model number: a copy of the model} for each model of the donor with a flex record, for
    `flexes_of_other_models` to read once the export has changed `d`."""
    digest, models = mdl_digest(m.d), [mr for bp in d.bodyparts for mr in bp.kids]
    return {model_number(digest, gi): copy.deepcopy(mr) for gi, mr in enumerate(models)
            if any(mesh.kids for mesh in mr.kids)}


def _vertices_by_number(me, models):
    """{model number: {file vertex: [the vertices of `me` numbered as it]}} for the numbers in
    `models`. An edit that averaged a vertex's number leaves it out."""
    from . import blender_scratch as scratch_mod
    tags, numbers = (scratch_mod._point_ints(me, k) for k in ("vtmb_orig", MODEL_ATTR))
    checks = scratch_mod._point_vectors(me, TAG_CHECK_ATTR, 3)
    out = {}
    for vi, (tag, number, check) in enumerate(zip(tags or (), numbers or (), checks or ())):
        if number in models and round(check[0]) == tag_check(tag):
            out.setdefault(number, {}).setdefault(tag, []).append(vi)
    return out


def _num_deltas_elsewhere(obj, objs, models, carry):
    """How many flex deltas of the donor's model of `obj` move a vertex that `obj` lost to
    another of `objs`, as a piece cut off it. `carry` is `rebuild_cell`'s."""
    number = obj.data.get(MODEL_ATTR)
    if number not in models:
        return 0
    elsewhere = {j for o in objs if o != obj
                 for j in _vertices_by_number(o.data, {number}).get(number, ())}
    n = 0
    for mesh, was in zip(models[number].kids, carry):
        first = struct.unpack_from("<i", mesh.raw, 0x0c)[0]
        lost = {j - first for j in elsewhere}.difference(was or ())
        n += sum(len(lost & build_mod.flex_entries(fx).keys()) for fx in mesh.kids)
    return n


def flexes_of_other_models(me, models, scale, own=None):
    """`mdl_build.copy_flexes`'s `emptied` for the vertices of `me` that have the number of a
    vertex in one of `models`, `flexed_models`'s, as those of a piece cut off that model or
    joined from it have. The records are turned as most of its vertices here were since.
    `own` is the number of the model that `me` itself is, which is left out."""
    out = []
    for number, at in sorted(_vertices_by_number(me, models.keys() - {own}).items()):
        mr = models[number]
        filetype = struct.unpack_from("<i", mr.raw, 0x9c)[0]
        verts = mr.extra["verts"]
        verts = mdl_mod.decode_vertices(
            filetype, verts, 0, len(verts) // mdl_mod.VERTEX_STRIDE[filetype],
            struct.unpack_from("<3f", mr.raw, 0xa0), struct.unpack_from("<3f", mr.raw, 0xac))
        move = _move_of_most([(tuple(verts[j].pos), tuple(me.vertices[vi].co / scale))
                              for j, vis in at.items() if j < len(verts) for vi in vis])
        if move is not None and all(abs(move[r][c] - (r == c)) <= 1e-4
                                    for r in range(3) for c in range(3)):
            move = None
        for mesh, (first, kids) in zip(mr.kids, build_mod.mesh_flexes(
                mr, range(len(mr.kids)), move)):
            n = struct.unpack_from("<i", mesh.raw, 0x08)[0]
            here = {j - first: vis for j, vis in at.items() if first <= j < first + n}
            out += [(kids, {j: vis[nth] for j, vis in here.items() if nth < len(vis)})
                    for nth in range(max(map(len, here.values()), default=0))]
    return out


def edits_left_out(d, m, bi, mi, obj, fields, write_flexes, held, arm_obj, scale, is_rebuilt,
                   empty=(), flexed=None):
    """[(option, number of vertices, [shape key names])] for each mesh option not ticked that
    would write an edit of `obj`, compared with the model at (bi, mi) of the donor.

    `fields` and `write_flexes` are the options ticked, and `held` is
    `_mesh_at_file_placement`'s, so a move in Object mode is no edit. A rebuilt model is
    written at the scene's positions and weights whatever is ticked, and `empty` names its
    meshes that are not written from the scene, besides those that lost every vertex. `flexed`
    is `flexed_models`'s, whose records a rebuilt model's joined vertices get.
    """
    from . import blender_scratch as scratch_mod
    mo = m.bodyparts[bi].models[mi]
    donor, num = m.vertices(mo), len(obj.data.vertices)
    left = [f for f in ("normals", "uvs") + (() if is_rebuilt else ("positions", "weights"))
            if f not in fields]
    has_keys = not write_flexes and has_shape_keys(obj) and not prestamp_flexes(obj)
    if not left and not has_keys:
        return []
    spans = []
    claimed, at, lost = set(scratch_mod.stamped_tags(obj.data) or ()), 0, set(empty)
    for k, (_slot, n) in enumerate(obj.get("vtmb_meshes") or ()):
        if claimed.isdisjoint(range(at, at + int(n))):
            lost.add(k)
        at += int(n)
    runs = (scratch_mod.original_runs(obj, obj.data, carry=spans, empty=lost)
            if is_rebuilt or has_keys else None)
    if is_rebuilt and runs is None:
        return []
    copied = scratch_mod.copied_vertices(obj, obj.data) if has_keys and runs else {}
    file_vertex, merged = {j: j for j in range(num)}, {}
    if is_rebuilt:
        merged = {vi: js for vi, js in scratch_mod.file_vertices_of_added(
            obj, obj.data).items() if len(js) > 1}
        file_vertex = {vi: j for j, vi in scratch_mod.identity_map(obj, obj.data).items()
                       if j < len(donor)}
    out = []
    with _mesh_at_file_placement(obj, held):
        me = obj.data
        if "positions" in left:
            out.append(("Positions", sum(
                1 for v, x in zip(me.vertices, donor)
                if (v.co - mathutils.Vector(x.pos)).length > build_mod.PLACED_POSITION_TOL), []))
        if "normals" in left and (is_rebuilt or mesh_mod.supported(mo.filetype, left)[0]):
            # An added vertex is no edit. `_one_normal` keeps the zero normal given for one, but
            # counts each vertex the import did not stamp.
            stash = [donor[file_vertex[vi]].normal if vi in file_vertex and vi not in merged
                     else (0.0, 0.0, 0.0) for vi in range(num)]
            normals, edited, _blind = _one_normal(me, num, stash)
            edited -= sum(normals[vi] is not None for vi in scratch_mod.unstamped_vertices(me))
            out.append(("Normals", edited, []))
        layer = uv_layer_of(obj)[0]
        if "uvs" in left and (layer is not None or obj.get("vtmb_uv_layer") is not None):
            moved = set()
            for loop in me.loops:
                vi = loop.vertex_index
                if vi in file_vertex:
                    u, w = layer.data[loop.index].uv if layer is not None else (0.0, 0.0)
                    if all(max(abs(u - x), abs(1.0 - w - y)) > UV_TOL * max(1.0, abs(x), abs(y))
                           for x, y in (donor[j].uv for j in merged.get(vi, [file_vertex[vi]]))):
                        moved.add(vi)
            out.append(("UVs", len(moved), []))
        if "weights" in left:
            out.append(("Weights", _num_reweighted(d, bi, mi, obj, m, arm_obj), []))
        if has_keys and runs is not None:
            local = {vi: (k, j) for k, ((_slot, members), (_n, kept_at))
                     in enumerate(zip(runs, spans)) for vi, j in zip(members, kept_at)}
            local.update({vi: local[o] for vi, o in copied.items() if o in local})
            verts, names = _shape_keys_off_file(
                d, bi, mi, obj, local, scale, flexes_of_other_models(
                    me, flexed, scale, me.get(MODEL_ATTR)) if is_rebuilt else ())
            out.append(("Shape keys as flexes", len(verts), names))
    return [row for row in out if row[1] or row[2]]


def _num_reweighted(d, bi, mi, obj, m, arm_obj):
    """How many vertices of `obj` the scene binds otherwise than the model at (bi, mi) of `d`,
    whose vertices have already passed from a deleted bone to those left."""
    bone_index, mo = bone_indices(m, arm_obj), m.bodyparts[bi].models[mi]
    if mo.filetype in mdl_mod.QUANT_MAX:
        return off_bone0(obj, mo, bone_index)
    parent, n = parent_bone_index(obj, bone_index), 0
    near = stray_bindings(obj, bone_index)[1]
    written = mdl_mod.decode_vertices(
        mo.filetype, d.bodyparts[bi].kids[mi].extra.get("verts") or b"", 0, mo.numvertices)
    for v, x in zip(obj.data.vertices, written):
        weights, bones, _count, is_unbound = _one_skin(
            v, obj.vertex_groups, bone_index, (x.weights, x.bones, x.numbones),
            near.get(v.index, parent))
        n += is_unbound or _skinning(weights, bones) != _skinning(x.weights, x.bones)
    return n


def has_shape_keys(obj):
    """Whether `obj` has a shape key past the first, which only gives the rest positions."""
    keys = obj.data.shape_keys
    return keys is not None and len(keys.key_blocks) > 1


def prestamp_flexes(obj):
    """Whether an import before `vtmb_flex_descs` (2026-10-15) made this object's keys. Every
    other import writes both, `vtmb_flex_names` having arrived with the flex import (007bc19)."""
    return obj.get("vtmb_flex_names") is not None and obj.get("vtmb_flex_descs") is None


def has_scene_numbering(obj):
    """Whether the file has the vertices of `obj`'s model in the scene's order: an export added
    the model, or found no vertex in the scene with a number of the file's."""
    return bool(obj.get("vtmb_appended")) or obj.get("vtmb_orig_co") is None


def _summed_keys(name):
    return ("%s was imported before 2026-10-15, when a morph the file draws in steps, each "
            "over its own flex weight range, was summed into one shape key, and nothing in "
            "the scene says which keys those are. Written as one record the game would draw "
            "each in one step. Re-import the model, which makes one key per step" % name)


def _unclaimed(held, claimed, obj):
    """Each file record group no key of `obj` claimed, as the key name the import gave it, its
    flexdesc, and which of that flexdesc's steps it is: [(key, flexdesc, k, n)].

    A deleted key and a renamed one both land here: the stamps pair a key by its name. A window
    that no stamp of `obj` has was a replaced mesh's, or a joined model's took its place in the
    stamps. The keys of that flex stand in for it where there is one per step of the file's mesh.
    """
    rows = _flex_rows(stamped_flex_keys(obj))
    names = {row: name for name, row in reversed(rows.items())}
    num_keys = collections.Counter(
        rows.get(kb.name, (kb.name,))[0] for kb in obj.data.shape_keys.key_blocks[1:])
    steps, steps_of_mesh = {}, collections.defaultdict(set)
    for (fd, t), (recs, _sums) in held.items():
        steps.setdefault(fd, []).append(t)
        if (fd, t) in claimed or (fd, t) not in names:
            for k, _rec in recs:
                steps_of_mesh[fd, k].add((fd, t))
    without_key = {x for (fd, _k), of_mesh in steps_of_mesh.items() if len(of_mesh) > num_keys[fd]
                   for x in of_mesh} | names.keys()
    return [(names.get((fd, t), fd), fd, steps[fd].index(t) + 1, len(steps[fd]))
            for fd, t in held if (fd, t) in without_key and (fd, t) not in claimed]


def _with_records_of_others(d, held, others):
    """`held`, `mdl_build.flex_groups`'s, with the records in `others`, `mdl_build.copy_flexes`'s
    `emptied`, that move a vertex there."""
    out = dict(held)
    for nth, (kids, at) in enumerate(others):
        for group, (_heads, sums) in _emptied_flex_groups(d, [(kids, at)]).items():
            if sums:
                recs, total = out.get(group, ((), {}))
                out[group] = [*recs, (("other", nth), None)], total
    return out


def _steps_without_key(d, held, others, obj):
    """`_unclaimed` where every shape key of `obj` is written, over `held` and `others` as
    `_with_records_of_others` has them."""
    rows = _flex_rows(stamped_flex_keys(obj))
    default = build_mod.flex_target_key(build_mod.FLEX_TARGET)
    claimed = {rows.get(kb.name, (kb.name, default)) for kb in obj.data.shape_keys.key_blocks[1:]}
    return _unclaimed(_with_records_of_others(d, held, others), claimed, obj)


def _file_order(meshes, rank):
    """Each mesh's flexes back in the file's order, a key the file did not carry last."""
    for mesh in meshes:
        mesh.kids.sort(key=lambda rec: rank[id(rec)])


NO_DELTA = (0.0, 0.0, 0.0)


def _is_off(co, base, vi, want, scale, tol=1e-3):
    """Whether a shape key moves Blender vertex `vi` by other than `want`, in file units."""
    return any(abs((co[vi][c] - base[vi][c]) / scale - want[c]) > tol for c in range(3))


def _vertices_off_sum(co, base, local, total, scale):
    """The originals a shape key moves by other than `total`, the summed records the import
    built it from."""
    return [vi for vi, at in local.items()
            if _is_off(co, base, vi, total.get(at, NO_DELTA), scale)]


def _is_written_key(recs, off, deltas, local):
    """Whether each vertex in `off` has the record an earlier export wrote of the key now in
    the scene: the 8-byte form rounds a delta by more than `_is_off` allows."""
    by_mesh = {}
    for k, rec in recs:
        by_mesh.setdefault(k, []).append(rec)
    if any(local[vi][0] not in by_mesh for vi in off):
        return False
    entries = {k: [(struct.unpack_from("<i", rec.raw, 0x1c)[0] & 0xFFFF,
                    build_mod.flex_entries(rec)) for rec in of_mesh]
               for k, of_mesh in by_mesh.items()}
    now = {vi: (delta, ndelta) for vi, delta, ndelta in deltas}
    for vi in off:
        k, j = local[vi]
        got = [(form, at[j]) for form, at in entries[k] if j in at]
        if len(got) != (vi in now) or any(
                rec != build_mod._flex_records([(j, *now[vi])], form) for form, rec in got):
            return False
    return True


def _emptied_flex_groups(d, emptied):
    """{(flexdesc name, target): (first 20 bytes of each record, {Blender vertex: summed
    delta})} of `emptied`, `mdl_build.copy_flexes`'s records of meshes written empty."""
    out = {}
    for kids, at in emptied:
        for fx in kids:
            fd = struct.unpack_from("<i", fx.raw, 0)[0]
            if not 0 <= fd < len(d.flexdescs):
                continue
            heads, sums = out.setdefault(
                (d.flexdescs[fd].name, struct.unpack_from("<4f", fx.raw, 4)), (set(), {}))
            heads.add(bytes(fx.raw[:0x14]))
            for j, delta, _ndelta in build_mod.flex_record_deltas(fx):
                if delta is not None and j in at:
                    sums[at[j]] = [a + b for a, b in zip(sums.get(at[j], NO_DELTA), delta)]
    return out


# PR #2 corrected the packed position on 2026-08-20. A `.blend` saved by an import older
# than that holds every filetype-2 model 255x oversized, and `vtmb_orig_co` is wrong the same
# way, so the export's own before/after comparison cannot see it. Filetypes 0 and 1 decode
# the same today as they did then.
STALE_DECODE = {2: (0, 2, 0)}


# Both landed while `bl_info` read 0.2.49, so only their absence dates an import. A datablock
# with no `vtmb_model_label` under an object carrying both is one the user put there.
OLD_STAMPS = (
    ("vtmb_slot_mats", "which material sat in each slot, so a slot reordered or deleted "
                       "since cannot be told from one that was not"),
    ("vtmb_uv_layer", "which UV layer is the file's, so a renamed first layer cannot be told "
                      "from a deleted one"),
)


def _version(obj):
    got = obj.get("vtmb_addon_version")
    return tuple(int(x) for x in got) if got is not None else None


def old_imports(m, source, arm_obj):
    """[(name, what it lacks)] for each part of the scene an import older than a stamp the
    export reads made. Nothing tells an edit there from what that import left, so
    `export_actions` raises Refused on any of it."""
    flat = mesh_mod.models_of(m)
    want = {(bp.name, mo.name) for _bi, _mi, bp, mo in flat}
    out = []
    for obj in bpy.data.objects:
        if (obj.type == "MESH" and obj.get("vtmb_index") is None
                and _is_model_owner(obj, m, source)
                and (obj.get("vtmb_bodypart"), obj.get("vtmb_model")) in want):
            out.append((obj.name, "does not say which of the file's models it is by number"))
    models = {(bi, mi): mo for bi, mi, _bp, mo in flat}
    seen = set()
    for key, obj in sorted(mesh_objects(m, source).items()):
        if obj.name in seen:
            continue
        seen.add(obj.name)
        mo, got = models[key], _version(obj)
        floor = STALE_DECODE.get(mo.filetype)
        if floor is not None and (got is None or got < floor):
            out.append((obj.name, "was imported 255 times too large, by an addon older than "
                                  "2026-08-20"))
        for k, why in OLD_STAMPS:
            if obj.get(k) is None:
                out.append((obj.name, "does not say " + why))
        if mo.cloths and "vtmb_cloth" not in obj:
            out.append((obj.name, "does not say whether its Cloth box is ticked"))
        if mo.cloths and (got is None or got < CLOTH_PIN_VERSION):
            out.append((obj.name, "was imported by addon %s, whose cloth pin group came from "
                                  "the mesh binding and pins fewer particles than the file"
                                  % (".".join(str(x) for x in got) if got
                                     else "0.2.49 or older")))
    names = [a.name for a in m.anims]
    for i, act in sorted(match_indices(names, source, arm_obj)[0].items()):
        if act.name != names[i] and act.get("vtmb_anim_name") is None:
            out.append(("%s (animation %r)" % (act.name, names[i]),
                        "does not say the name it was imported under, so a rename cannot be "
                        "told from the number Blender adds to a copy"))
    if arm_obj is not None:
        bare = [x for x in arm_obj.get("vtmb_sequences") or ()
                if not x.get("new") and x.get("src") is None]
        if bare:
            out.append((arm_obj.name, "holds %d sequence%s and does not say which of the "
                                      "file's %s"
                        % (len(bare), *(("", "it is") if len(bare) == 1
                                        else ("s", "each is")))))
    return out


def _old_import_text(old):
    return ("an import older than what this export reads made part of this scene: %s. "
            "Nothing tells an edit there from what that import left. Re-import the model"
            % listed_by_reason(old))


def stale_stamps(m, source):
    """[(object name, why)] for each object whose stamps number another file than the one
    at `source`, by its SHA-256 and, where tags number it, its per-mesh vertex counts."""
    models = {(bi, mi): mo for bi, mi, _bp, mo in mesh_mod.models_of(m)}
    digest, out = None, []
    for key, obj in sorted(mesh_objects(m, source).items()):
        got = obj.get(DIGEST_KEY)
        if got is not None:
            if digest is None:
                digest = mdl_digest(m.d)
            if got != digest:
                out.append((obj.name, "was made from another version of it"))
                continue
        spec = obj.get("vtmb_meshes")
        if spec is None or obj.data.attributes.get("vtmb_orig") is None:
            continue
        have = [int(n) for _s, n in spec]
        want = [x.numvertices for x in models[key].meshes]
        if have != want:
            out.append((obj.name, "was made from meshes with other vertex counts"))
    return out


# The digest of the file an export without a donor wrote over the armature's own.
WRITTEN_ANEW_KEY = "vtmb_written_without_donor"


def is_other_than_written(m, source, arm_obj):
    """Whether `m`, read from the armature's own file, is not what the last export wrote there,
    where one without a donor has numbered the scene's records anew."""
    return (same_file(arm_obj.get("vtmb_source"), source)
            and arm_obj.get(WRITTEN_ANEW_KEY) not in (None, mdl_digest(m.d)))


def solids_by_name(source, arm_obj, content):
    """{(hull object, stamp): number} of the solid in the donor's `.phy` with the hull's imported
    name or its bone's, -1 for one with none. Empty where that file cannot be read."""
    try:
        data = donor_phy(source, content)[1]
        names = [] if data is None else [n.lower() for n in phy_mod.solid_names(data)]
    except phy_mod.PhyError:
        return {}
    return {(o, "vtmb_phy_solid"): next((names.index(n) for n in (
        str(o.get("vtmb_phy_name")).lower(), (hull_bone(o) or "").lower()) if n in names), -1)
        for o in hull_objects(arm_obj)}


def numbers_by_name(m, source, arm_obj, content):
    """{(object, stamp): number} of the record in `m` with the name of each mesh, cloth volume
    and collision hull, -1 for a hull with none. None where the meshes number the vertices of
    another file, a name is no model's or two models', or an eyeball or a volume was added or
    deleted, since an export without a donor numbers those that are left anew."""
    models = [mo for bp in m.bodyparts for mo in bp.models]
    names, digest = [mo.name for mo in models], mdl_digest(m.d)
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and _is_model_owner(o, m, source)
              and o.get("vtmb_index") is not None]
    if any(o.get(DIGEST_KEY) != digest or names.count(o.get("vtmb_model")) != 1 for o in meshes):
        return None
    at = {o["vtmb_index"]: names.index(o["vtmb_model"]) for o in meshes}
    volumes = [o for o in arm_obj.children_recursive
               if o.get("vtmb_cloth_volume_model") is not None and VOLUME_MESH_KEY not in o]
    out = {(o, key): at.get(o[key], -1) for key, objs in (
        ("vtmb_index", meshes), ("vtmb_cloth_volume_model", volumes)) for o in objs}
    have = {(out[o, "vtmb_cloth_volume_model"], stamp, o[stamp]) for o in volumes
            for stamp in ("vtmb_cloth_capsule", "vtmb_cloth_sphere") if stamp in o}
    if have != {(gi, stamp, k) for gi in at.values() for stamp, records in (
            ("vtmb_cloth_capsule", models[gi].clothcapsules),
            ("vtmb_cloth_sphere", models[gi].clothspheres)) for k in range(len(records))}:
        return None
    eyes = eyeball_objects(arm_obj)
    if any(len(eyes.get(names[gi], ())) != len(models[gi].eyeballs) for gi in at.values()):
        return None
    return {**out, **solids_by_name(source, arm_obj, content)}


def renumber_by_name(m, source, arm_obj, numbers):
    """Stamps the scene with `numbers`, `numbers_by_name`'s, as an import of `m` would."""
    for (obj, key), number in numbers.items():
        obj[key] = number
    arm_obj["vtmb_bodyparts"] = [{"name": bp.name, "models": [mo.name for mo in bp.models]}
                                 for bp in m.bodyparts]
    del arm_obj[WRITTEN_ANEW_KEY]
    number_joined_vertices(m, source)


def models_without_object(m, source):
    """The (bodypart index, model index) keys of the models with a vertex that no mesh object of
    the scene is paired with."""
    found = mesh_objects(m, source)
    return {(bi, mi) for bi, mi, _bp, mo in mesh_mod.models_of(m)
            if mo.numvertices and (bi, mi) not in found}


def ask_about_stale_stamps(m, source, arm_obj, stale, numbers, rewrite):
    """The answer about the objects `stale`, `stale_stamps`'s, or about a file on disk that the
    last export did not write, `numbers` being `numbers_by_name`'s. `rewrite` is whether every
    model is written from the scene, so that none can keep the file's mesh."""
    from . import blender_panel
    name, digest, said = os.path.basename(source), mdl_digest(m.d), listed_by_reason(stale)
    writers = {a.name for a in (blender_panel.owning_armature(o) for o in bpy.data.objects
                                if o.type == "MESH" and o.get(DIGEST_KEY) == digest)
               if a not in (None, arm_obj)}
    writers |= {o.name for o in bpy.data.objects
                if o != arm_obj and o.get(WRITTEN_ANEW_KEY) == digest}
    by_other_import = ("is the file as %s has it, another import of the model in this scene"
                       % listed(sorted(writers)))
    keep = ("keep", "Keep the file's mesh",
            "The model of each object named is written as the file has it, %sand the rest "
            "as the scene has it" % ("" if arm_obj.get(WRITTEN_ANEW_KEY)
                                     else "and so is a model that no object has, "))
    without_donor = ("without_donor", "Export without a donor",
                     "Every mesh is written as the scene has it, with its vertices numbered "
                     "anew, and nothing is taken from %s" % name)
    if is_other_than_written(m, source, arm_obj):
        is_before = any(o.get(DIGEST_KEY) == digest for o in arm_obj.children_recursive)
        text = ("%s on disk %s. %s. Re-import the model to edit the file on disk"
                % (name, by_other_import if writers and not is_before else
                   "is not the file this scene's last export wrote there",
                   "It is the one from before an export without a donor, which numbered "
                   "the models anew" if is_before else
                   "Nothing in the scene says which of its models, vertices and collision "
                   "solids are which"))
        choices = [("by_name", "Pair the scene with the file by name",
                    "Each mesh, cloth volume and collision hull is written as the scene has it, "
                    "to the record of its name, and a model whose object was deleted is written "
                    "%s" % ("with no vertex" if rewrite or blanks_here(arm_obj, m) else
                            "as the file has it"))] * bool(numbers) + [without_donor]
    elif arm_obj.get(WRITTEN_ANEW_KEY):
        text = ("%s on disk was written by an export without a donor, which numbers the vertices "
                "anew, and this scene has the numbers of the file before it: %s. "
                "Re-import the model, or go on exporting it without a donor" % (name, said))
        choices = [keep, without_donor]
    elif writers:
        text = ("%s on disk %s, and %s has the numbers of the file before it: %s. Export it "
                "without a donor to another file to keep its edits, or re-import the model"
                % (name, by_other_import, arm_obj.name, said))
        choices = [without_donor if rewrite else keep]
    else:
        text = ("%s on disk is not the file this scene's vertex numbering was taken from: %s. "
                "The file can come from an export that Ctrl+Z undid, from one made after this "
                ".blend was saved, or from another import of the model. Re-import the model"
                % (name, said))
        choices = [keep, without_donor]
    if not rewrite:
        return ask("stale_stamps", None, text, choices)
    return ask("stale_stamps_with_new_vtx", None, text + ". A new .vtx is being written, which "
               "can hold no triangle of the file's mesh for these objects' models",
               [c for c in choices if c is not keep])


def edited_meshes(arm_obj, scale, content):
    """The armature's mesh objects that differ from the file it came from, and those that no
    model of that file can be compared with. By name."""
    own, out = arm_obj.get("vtmb_source"), {o.name for o in owned_meshes(arm_obj)}
    if not own or not out:
        return sorted(out)
    try:
        m = read_donor(own, arm_obj)
        find_donor_vtx(own, content)
    except mdl_mod.UnreadableFile:
        return sorted(out)
    d, donor_meshes = build_mod.from_bytes(bytes(m.d)), {}
    donor_faces = _donor_faces(own, m, donor_meshes)
    stale = {name for name, _why in stale_stamps(m, own)}
    for (bi, mi), obj in mesh_objects(m, own).items():
        mo, held = m.bodyparts[bi].models[mi], obj.get(PLACEMENT_KEY)
        held = None if held is None else list(held)
        now = _placement_in_file_units(obj, placement_on(arm_obj, obj), _flat_positions(
            m, bi, mi), scale) or mathutils.Matrix()
        was = (mathutils.Matrix() if held is None
               else mathutils.Matrix([held[i:i + 4] for i in range(0, 16, 4)]))
        if obj.name in stale or any(abs(a - b) > PLACED_TOL for x, y in zip(now, was)
                                    for a, b in zip(x, y)):
            continue
        if not (_must_rebuild(obj, mo, mesh_mod.supported(mo.filetype, mesh_mod.FIELDS)[0],
                              donor_faces.get((bi, mi)), None, donor_meshes.get((bi, mi)))
                or edits_left_out(d, m, bi, mi, obj, (), False, held, arm_obj, 1.0, False)):
            out.discard(obj.name)
    return sorted(out)


def ask_about_other_donor(m, arm_obj, scale, content, fields):
    """Where `m` is neither the file the armature came from nor a copy it wrote, asks whether to
    add its meshes to the models of `m`. Returns the names of the edited ones left out."""
    if is_own_file_or_copy(m, arm_obj):
        return []
    names = edited_meshes(arm_obj, scale, content)
    if not names or not fields or not any(
            drawn_model(mo) for _bi, _mi, _bp, mo in mesh_mod.models_of(m)):
        return names
    base = os.path.basename(m.path)
    # Only a script's `source` gives another donor to an armature that has a `vtmb_source`.
    text = ("%s is neither the file this armature was imported from nor a copy exported from "
            "it since that file was last written, so none of its models is replaced by a mesh "
            "of the scene. Added or edited since the import: %s" if arm_obj.get("vtmb_source")
            else "The armature was imported from no file, and %s is no copy exported from it, so "
            "none of the file's models is replaced by a mesh of the scene. The armature's "
            "meshes: %s")
    got = ask("donor_of_other_model", None, text % (base, listed(map(repr, names))),
              [("add", "Add the armature's meshes",
                "Every mesh object of the armature is written as a new model beside those of "
                "%s. Another export with the file written as donor adds them again" % base),
               ("keep", "Keep the file's meshes",
                "%s keeps its models, the scene's meshes are left out, and the rest is written "
                "as the scene has it" % base)])
    if got == "keep":
        return names
    armatures_added_to_donor.add(arm_obj.as_pointer())
    return []


def ask_about_models_written_anew(m, arm_obj, objs, ignored=()):
    """(`objs`, those the export appends, without the ones whose model the last export, one with
    no donor over the same file, has already put in it, {(bodypart, model)} of the models to
    keep as the file has them for those and for the stale objects `ignored`)."""
    if arm_obj.get(WRITTEN_ANEW_KEY) != mdl_digest(m.d):
        return objs, set()

    def name(obj):
        return str(obj.get("vtmb_model") or obj.name + ".smd")

    models = {mo.name for bp in m.bodyparts for mo in bp.models}
    # That export gave each object it wrote with a model number the number of its own model, so
    # one here that has a number is a copy made since, or was left out of that file.
    there = [o for o in objs if o.get("vtmb_index") is None and name(o) in models]
    if there:
        ask("model_written_without_donor", None,
            "%s: the export without a donor put %s in the file, and this one would add %s a second "
            "time. Re-import the model, or go on exporting it without a donor"
            % (os.path.basename(m.path), listed(repr(o.name) for o in there),
               "it" if len(there) == 1 else "them"),
            [("keep", "Keep the file's mesh",
              "The model of each object named is written as the file has it, and the rest as the "
              "scene has it")])
    # An object made in Blender has no model number, and a deleted object's bodypart left the
    # file, so only the names pair the objects with its models.
    kept = {name(o) for o in [*there, *ignored]}
    return [o for o in objs if o not in there], {
        (bi, mi) for bi, mi, _bp, mo in mesh_mod.models_of(m) if mo.name in kept}


def read_meshes(m, source, fields, boxes=None, blank=None, rebuild_all=False,
                write_cloth=False, held_of=None, arm_obj=None, past_limit=None):
    """{(bodypart, model): vertices} for every model of `m` the scene supplies, plus the
    models it does not, the fields the file cannot carry, the objects holding a vertex whose
    fifth bone group no record can hold, the vertices whose normal moved by more than the
    round trip's own error and less than `NORMAL_EPS`, which are written from the stash and
    so lose the edit, the UV layers no model wrote, the donor's own triangles, the
    vertices no bone drives any more, which go to bone 0 at full weight, the vertex
    groups that skin something and name no bone, and per object how many vertices `_hard_edges`
    counts.

    `blank`, a list where the scene's import made an object for every model with a
    vertex, collects (bodypart, model, name) for each such model whose object is gone
    instead of naming it missing. `rebuild_all` sends every model the scene supplies down
    the rebuild path, for a `.vtx` written from nothing. `write_cloth` sends a quantised one
    the scene marks as cloth there too. `held_of` is {(bodypart, model):
    `_mesh_at_file_placement`'s `held`} for each moved model whose positions stay. With no
    `arm_obj` a vertex group binds the bone the file calls by its name. `past_limit`, a dict,
    gets the vertex count each model would need for the scene's normals, where that is past
    MAXSTUDIOVERTS and nothing else would have it rebuilt: it is written with the file's."""
    from . import blender_scratch as scratch_mod
    found = mesh_objects(m, source)
    ignored = ignored_stale_models(m, source)
    bone_index = ({b.name: b.index for b in m.bones} if arm_obj is None
                  else bone_indices(m, arm_obj))
    donor_meshes = {}
    donor_faces = _donor_faces(source, m, donor_meshes)
    edits, rebuild, missing, unsupported, renormals = {}, {}, [], set(), 0
    blind_normals = unskinned = 0
    turned = []
    crowded, uv_spare, stray = [], [], []
    for bi, mi, _bp, mo in mesh_mod.models_of(m):
        ok, no = mesh_mod.supported(mo.filetype, fields)
        obj = found.get((bi, mi))
        if obj is None and (bi, mi) in ignored:
            continue
        if obj is None:
            # The import makes no object for a model of no LOD-0 triangle, which 97 shipped
            # models over 91 files are, so the scene has nothing of it to supply.
            name = mo.name or "model %d of bodypart %d" % (mi, bi)
            if drawn_model(mo, donor_faces, bi, mi) and blank is not None:
                blank.append((bi, mi, name))
            elif drawn_model(mo, donor_faces, bi, mi):
                missing.append(name)
                unsupported |= set(no)
            continue
        # Before the rebuild branch below, which would report nothing for a model that
        # took the split path.
        used, spare, lost = uv_layer_of(obj)
        if spare or lost:
            uv_spare.append((obj.name, used.name, spare, lost))
        over = crowded_vertices(obj, bone_index)
        if over:
            crowded.append((obj.name, over))
        odd = stray_groups(obj, bone_index)
        if odd:
            stray.append((obj.name, odd))
        not_set = _normals_by_object.get(obj.as_pointer(), {})
        num_turned, num_beside = (_num_turned(_scene_mesh(obj), not_set)
                                  if "normals" in ok else (0, 0))

        def needs_rebuild(written):
            return _must_rebuild(obj, mo, written, donor_faces.get((bi, mi)),
                                 (boxes or {}).get((bi, mi)), donor_meshes.get((bi, mi)))

        # StudioRender 0x2c01aba2 draws no cloth on a model of filetype 1 or 2.
        is_rebuilt = (
            rebuild_all
            or (write_cloth and mo.filetype in mdl_mod.QUANT_MAX and needs_cloth(mo, obj))
            or ("weights" in fields and off_bone0(obj, mo, bone_index)))
        if not is_rebuilt and needs_rebuild(ok):
            without, num = tuple(f for f in ok if f != "normals"), None
            if past_limit is not None and not needs_rebuild(without):
                num = scratch_mod.split_within_vertex_limit(
                    obj, bone_index, fields=ok, place_by_slot=True, missing_uv=(0.0, 0.0))[1]
            if num is None:
                is_rebuilt = True
            else:
                past_limit[bi, mi], ok = num, without
        if is_rebuilt:
            # The split writes 44-byte records, so a quantised model gains the weights and
            # normals its own record has no field for; nothing is unsupported there.
            rebuild[(bi, mi)] = obj
            if num_turned or num_beside:
                turned.append((obj.name, num_turned, num_beside))
            continue
        unsupported |= set(no)
        if ok or (bi, mi) in (past_limit or ()):
            with (_mesh_at_file_placement(obj, held_of[bi, mi])
                  if (bi, mi) in (held_of or {}) else contextlib.nullcontext()):
                edits[(bi, mi)], n, nb, nu = read_mesh(obj, mo, bone_index, ok)
            renormals += n
            blind_normals += nb
            num_turned += _hard_edges(_scene_mesh(obj), not_set)[1] if "normals" in ok else 0
            if num_turned or num_beside:
                turned.append((obj.name, num_turned, num_beside))
            unskinned += nu if skin_counted(mo) else 0
    return (edits, rebuild, missing, sorted(unsupported), renormals, crowded,
            blind_normals, uv_spare, donor_faces, unskinned, stray, turned)


def drawn_model(mo, donor_faces=None, bi=None, mi=None):
    """Whether the import made an object for this model: it has vertices and, where the
    donor's .vtx was read, LOD-0 triangles."""
    if not mo.numvertices:
        return False
    return not donor_faces or bool(donor_faces.get((bi, mi)))


def named_index(anim_names, action):
    """The slot whose animation bears this action's exact name, or None."""
    for i, n in enumerate(anim_names):
        if n == action.name:
            return i
    return None


def stamped_index(anim_names, action):
    """The slot of the animation that `vtmb_anim_index` and `vtmb_anim_name` stamp, or None.
    The name decides where the two disagree, since an animation removed from the file moves the
    later ones to other slots, and one renamed in the file keeps its slot."""
    i, was = action.get("vtmb_anim_index"), action.get("vtmb_anim_name")
    if i is None:
        return None
    i = int(i) if 0 <= int(i) < len(anim_names) else None
    if was is None or i is not None and anim_names[i] == was:
        return i
    if anim_names.count(was) == 1:
        return anim_names.index(was)
    if i is not None and any(
            a.get("vtmb_anim_name") == anim_names[i]
            and same_file(a.get("vtmb_source"), action.get("vtmb_source"))
            for a in bpy.data.actions if a != action):
        return None
    return i


def name_index(anim_names, action):
    """The slot one named action lands on, or None.

    Its own name first, `vtmb_anim_index` second, and that one only beside `vtmb_source`:
    without it the index is of a file this action was added to. Duplicating an action copies the
    property, so it can point at a slot the action is no longer called after. The dialog
    and the write must both come through here, or one displays a slot and the other
    writes a different one. Only for the paths that carry a single action -- with several
    in play the stamp is not enough on its own, which is what `match_indices` decides.
    """
    i = named_index(anim_names, action)
    return stamped_index(anim_names, action) if i is None and action.get("vtmb_source") else i


def renamed_slot(anim_names, action, arm_obj, added):
    """The slot that an action has in a copy of the armature's file by `added_slots`, or by the
    name it was stamped with, else None. The copy may lack an animation the file has, so equal
    names are paired in order, where the copy has as many as the scene's actions or the file."""
    if action in added:
        return added[action]
    was, own = action.get("vtmb_anim_name"), arm_obj.get("vtmb_source")
    slots = [k for k, name in enumerate(anim_names) if name == was]
    if not slots or not same_file(action.get("vtmb_source"), own):
        return None
    if len(slots) == 1:
        return slots[0]
    index = int(action.get("vtmb_anim_index", -1))
    indexes = sorted({int(a.get("vtmb_anim_index", -1)) for a in bpy.data.actions
                      if a.get("vtmb_anim_name") == was and same_file(a.get("vtmb_source"), own)})
    if len(indexes) != len(slots):
        # An import can leave out animations of the file.
        try:
            indexes = [k for k, anim in enumerate(mdl_mod.Mdl(own).anims) if anim.name == was]
        except (OSError, mdl_mod.UnreadableFile):
            return None
    return (slots[indexes.index(index)] if len(indexes) == len(slots) and index in indexes
            else None)


def slot_in_donor(m, action):
    """`name_index` for the donor `m`, which can be a copy of the armature's file."""
    names = imported_anim_names(m)
    if stamped_anim_names(m) is None or same_file(action.get("vtmb_source"), m.path):
        return name_index(names, action)
    i = named_index(names, action)
    return (renamed_slot(names, action, m.exported_armature, added_slots(m)) if i is None
            else i)


def resolve_target(m, action, name):
    """Which animation of the donor this action replaces."""
    names = [a.name for a in m.anims]
    if name:
        if name not in names:
            raise SceneRefused("%s has no animation named %r" % (m.path, name))
        return names.index(name)
    i = slot_in_donor(m, action)
    if i is None:
        raise build_mod.Refused(
            "action %r is not named after any animation of %s, and the import did not make "
            "it from one: tick \"Add the rest as new\" to append it, or pick the "
            "animation it replaces under Replace" % (action.name, os.path.basename(m.path)))
    return i


def same_file(a, b):
    if a and a == b:
        return True
    try:
        return bool(a) and bool(b) and os.path.samefile(a, b)
    except OSError:
        return bool(a) and bool(b) and \
            os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def from_another_file(act, source):
    """Whether the import stamped this action for a file other than `source`, as it stamps
    an include's animation imported with the chain on. Neither the active-action write nor
    the append takes one: it would put the include's animation into this file unasked."""
    got = act.get("vtmb_source")
    return bool(got) and not same_file(got, source)


def is_left_out(act, source, m):
    """`from_another_file` for the donor `m` read from `source`, or None. A copy of the
    armature's file takes that file's actions."""
    return from_another_file(act, source) and (
        m is None or stamped_anim_names(m) is None
        or not same_file(act["vtmb_source"], m.exported_armature.get("vtmb_source")))


def is_imported_for(act, arm_obj):
    """Whether the action's stamp names a file `arm_obj` was imported from, its includes'
    files among them."""
    from . import blender_panel
    got = act.get("vtmb_source")
    return bool(got) and os.path.normcase(os.path.normpath(got)) in (
        blender_panel.chain_paths(arm_obj) or ())


def other_imports_actions(arm_obj):
    """The actions another armature's import made of animations this one was imported with
    too, less those this one plays."""
    from . import blender_import
    own = arm_obj.get(blender_import.IMPORT)
    ids = {o.get(blender_import.IMPORT) for o in bpy.data.objects if o.type == "ARMATURE"}
    ids -= {None, own}
    if own is None or not ids:
        return []

    def animation(a):
        return a.get("vtmb_source"), a.get("vtmb_anim_index"), a.get("vtmb_anim_name")

    has = {animation(a) for a in bpy.data.actions if a.get(blender_import.IMPORT) == own}
    played = armature_actions(arm_obj)
    return [a for a in bpy.data.actions
            if a.get(blender_import.IMPORT) in ids and a.get("vtmb_source")
            and animation(a) in has and a not in played]


def other_characters_actions(arm_obj):
    """The actions only another armature was imported with, less those this one plays."""
    from . import blender_panel
    others = set().union(*(blender_panel.chain_paths(o) or () for o in bpy.data.objects))
    others -= blender_panel.chain_paths(arm_obj) or set()
    played = armature_actions(arm_obj)
    return other_imports_actions(arm_obj) + [
        a for a in bpy.data.actions if others and a.get("vtmb_source") and a not in played
        and os.path.normcase(os.path.normpath(a["vtmb_source"])) in others]


def named_for_another_file(anim_names, source, arm_obj):
    """The actions named after an animation of `source` that do not replace it: those of
    another file, but for one the armature plays that came with another character, and for
    the armature's own where `source` is not its own file. `other_imports_actions` too."""
    if arm_obj is None:
        return []
    played, names = armature_actions(arm_obj), set(anim_names)
    found = [a for a in bpy.data.actions if a.name in names and from_another_file(a, source)
             and (a not in played or is_imported_for(a, arm_obj))]
    if same_file(arm_obj.get("vtmb_source"), source):
        return found + [a for a in other_imports_actions(arm_obj)
                        if same_file(a.get("vtmb_source"), source)]
    others = other_characters_actions(arm_obj)
    return [a for a in found if a in others]


def armature_actions(arm_obj):
    """Every action the armature currently plays -- its own, and its NLA strips' -- once."""
    ad = getattr(arm_obj, "animation_data", None)
    if ad is None:
        return []
    out = [ad.action] if ad.action else []
    for tr in ad.nla_tracks:
        out += [s.action for s in tr.strips if s.action]
    return list(dict.fromkeys(out))


def is_keying_bones(action, bones):
    """Whether a curve of the action is on one of the bone names `bones`, or on any bone where
    `bones` is None."""
    from . import blender_import
    for fc in blender_import.action_fcurves(action):
        if fc.data_path.startswith('pose.bones["'):
            name = curve_bone(fc.data_path)
            # A malformed path counts as a match: dropping the action would be a silent
            # narrowing, and exporting one too many is visible in the count.
            if bones is None or name is None or name in bones:
                return True
    return False


def _slot_owners(act, arms):
    """The armatures of `arms` that Blender could have named a slot of `act` after. One renamed
    since its import could have had the name of its file, with a number or without."""
    def bare(name):
        return re.sub(r"\.\d{3,}$", "", name)

    names = {slot.identifier[2:] for slot in getattr(act, "slots", ())
             if slot.identifier.startswith("OB")}
    stems, out = {bare(n) for n in names}, []
    for o in arms:
        stem = os.path.splitext(os.path.basename(str(o.get("vtmb_source") or "")))[0]
        was = stem if stem and bare(o.name) != bare(stem) else ""
        if o.name in names or bare(was) in stems or not stem and o.data.name in names:
            out.append(o)
    return out


def actions_made_here(arm_obj):
    """([the actions made in Blender for `arm_obj`], [those that another armature with the bones
    they key could own as well], [those of another armature that key its bones]). An action
    belongs to the armatures that play it or whose sequence list has or had it, else to the one
    whose import id it has, else to the only one with its bones or that its slot could be named
    after."""
    from . import blender_import
    if arm_obj is None:
        return [], [], []
    played = armature_actions(arm_obj)
    mine = known_bone_names(arm_obj)
    others = [o for o in bpy.data.objects
              if o.type == "ARMATURE" and o != arm_obj and o.users_scene]

    def is_owner(o, act):
        return (act in armature_actions(o)
                or any(seq.get("action") == act for seq in o.get("vtmb_sequences") or ())
                or has_sequence_removed(o, act))

    own, unclear, foreign = [], [], []
    for act in bpy.data.actions:
        if act in played:
            own.append(act)
            continue
        if act.get("vtmb_source") or not is_keying_bones(act, mine):
            continue
        if is_owner(arm_obj, act):
            own.append(act)
            continue
        if any(is_owner(o, act) for o in others):
            foreign.append(act)
            continue
        import_id = act.get(blender_import.IMPORT)
        could = [o for o in [arm_obj, *others]
                 if import_id and o.get(blender_import.IMPORT) == import_id]
        if len(could) != 1:
            could = [arm_obj] + [o for o in others
                                 if is_keying_bones(act, known_bone_names(o))]
        if len(could) > 1:
            named = _slot_owners(act, could)
            could = named if len(named) == 1 else could
        (unclear if len(could) > 1 else own if could == [arm_obj] else foreign).append(act)
    return own, unclear, foreign


def stamp_import_ids():
    """Give each action made in Blender the import id of the one armature it belongs to. Before
    an import, since the new armature can take the name that the action's slot has."""
    from . import blender_import
    arms = {o: o.get(blender_import.IMPORT) for o in bpy.data.objects if o.type == "ARMATURE"}
    owners = {}
    for o in arms:
        for act in actions_made_here(o)[0]:
            owners.setdefault(act, []).append(o)
    for act, own in owners.items():
        if (len(own) == 1 and arms[own[0]] and not act.get("vtmb_source")
                and act.get(blender_import.IMPORT) not in arms.values()):
            act[blender_import.IMPORT] = arms[own[0]]


def skipped_actions(arm_obj, source, donor=None):
    """The actions an export of `source` leaves out, by `is_left_out`: those the armature
    plays, then the ones of its import that it does not play and that were edited, or written
    into an included model before."""
    from . import blender_import
    if arm_obj is None:
        return []
    played, own = armature_actions(arm_obj), arm_obj.get(blender_import.IMPORT)
    return [a for a in played if is_left_out(a, source, donor)] + [
        a for a in bpy.data.actions
        if a.get(blender_import.IMPORT) == own and a not in played
        and is_left_out(a, source, donor) and is_imported_for(a, arm_obj)
        and (INCLUDE_DIGEST in a or is_edited(a) or is_sequence_edited(arm_obj, a))]


# On an action written into an included model: `mdl_digest` of that file as it was before this
# scene first wrote into it.
INCLUDE_DIGEST = "vtmb_include_digest"
# Beside it: whether the keys were written there, or only other values. An earlier version of
# the addon wrote the keys always.
INCLUDE_HAS_KEYS = "vtmb_include_has_keys"


def is_included(act, arm_obj):
    """Whether the action came from a model `arm_obj` includes: from another file than its own,
    which an exported copy as donor is not, and from no other character's."""
    got = act.get("vtmb_source")
    return (bool(got) and not same_file(got, arm_obj.get("vtmb_source"))
            and (is_imported_for(act, arm_obj)
                 or not any(o.type == "ARMATURE" and same_file(got, o.get("vtmb_source"))
                            for o in bpy.data.objects)))


# On the armature: the chained models its file had when this scene read or wrote it last.
FILE_CHAIN = "vtmb_file_includes"


def is_chain_edited(arm_obj):
    """Whether the armature's Animation chain is another one than its file had. True for an
    armature that an earlier version of the addon imported, since nothing says what it had."""
    had = arm_obj.get(FILE_CHAIN)
    return had is None or not paths_mod.is_same_chain(had, arm_obj.get("vtmb_includes"))


def chain_to_write(arm_obj, m):
    """The chained models the export dialog writes into `m`, or None to keep the file's. An
    empty list says nothing about another model's file, as with Material dirs. An unedited one
    says nothing about the armature's own, which another scene can have changed since."""
    if arm_obj is None or arm_obj.get("vtmb_includes") is None:
        return None
    chain = paths_mod.engine_paths(arm_obj["vtmb_includes"])
    if is_own_file_or_copy(m, arm_obj):
        return chain if is_chain_edited(arm_obj) else None
    return chain or None


def _chain_test(arm_obj, content):
    """is_in_chain(act): whether the armature's Animation chain, or a model it reaches, is the
    file the action came from. Where only a model on no content root could reach that file, it
    is whether the chain is still the one of the armature's own file. True for a file outside
    any `models` folder, since nothing says what a chain would call it."""
    from . import blender_import
    if arm_obj.get("vtmb_includes") is None:
        return lambda act: True
    top = types.SimpleNamespace(path=arm_obj.get("vtmb_source") or "",
                                includes=paths_mod.engine_paths(arm_obj["vtmb_includes"]))
    # Read only as far as the actions asked about need: the models are large.
    found, unread, models = set(), [], blender_import.chain(top, content)

    def is_unedited():
        if FILE_CHAIN in arm_obj:
            return not is_chain_edited(arm_obj)
        try:
            own = _read_include(top.path, content)
        except (mdl_mod.UnreadableFile, TypeError):
            return False
        return paths_mod.is_same_chain(top.includes, own.includes)

    def is_in_chain(act):
        got = act["vtmb_source"]
        rel = (got.split("!", 1)[1] if "!" in got
               else paths_mod.relative(got, content.roots))
        if rel is None:
            # A file on no content root any more still has its game path at its end.
            at = got.replace("\\", "/").lower().rfind("/models/")
            if at < 0:
                return True
            rel = got[at + 1:]
        rel = rel.replace("\\", "/").lower()
        while rel not in found:
            name, sub = next(models, (None, None))
            if name is None:
                return bool(unread) and is_unedited()
            found.add(name.replace("\\", "/").strip().lower())
            if sub is None:
                unread.append(name)
        return True

    return is_in_chain


def include_edits(arm_obj, actions, content, out_of_chain=None):
    """Those of `actions` to write into the included models they came from: the edited ones, any
    played one that an earlier version of the addon imported, since nothing says whether it was
    edited, and any written before into a file that was put back since. Another would replace
    what an export of another character wrote into the file. One whose model the Animation chain
    no longer has goes to the list `out_of_chain` instead."""
    digests, is_in_chain = {}, _chain_test(arm_obj, content)

    def is_put_back(act):
        inc, had = act["vtmb_source"], act.get(INCLUDE_DIGEST)
        if had is not None and inc not in digests:
            try:
                digests[inc] = mdl_digest(_read_include(inc, content).d)
            except (mdl_mod.UnreadableFile, TypeError):
                digests[inc] = None
        return had is not None and digests[inc] == had

    edits = [a for a in actions if is_included(a, arm_obj)
             and (a.get(FILE_DIGEST) is None or is_edited(a) or is_put_back(a)
                  or is_sequence_edited(arm_obj, a))]
    chained = [a for a in edits if is_in_chain(a)]
    if out_of_chain is not None:
        out_of_chain += [a for a in edits if a not in chained]
    return chained


def _read_include(inc, content):
    """A loose copy an earlier export wrote shadows the pack, as it does in the engine."""
    path, blob = content.find(inc.split("!", 1)[1]) if "!" in inc else (inc, None)
    return mdl_mod.Mdl(path or inc, blob)


def _include_dest(inc, source, content):
    """Where a write into the include `inc` goes: the file itself, or for a packed one the
    loose path at its place under the content root `source` sits on."""
    if "!" not in inc:
        return inc
    own = paths_mod.relative(source, content.roots) if content is not None else None
    for r in content.roots if own else ():
        if same_file(os.path.join(r, *own.split("/")), source):
            return os.path.join(r, *inc.split("!", 1)[1].split("/"))
    return None


def _is_written_to(inc, dest, source, content):
    """Whether `_include_dest` of `inc` is `dest`."""
    if "!" not in inc:
        return same_file(inc, dest)
    # Compared first, since `_include_dest` asks the disk.
    return (dest.replace("\\", "/").lower().endswith(
                inc.split("!", 1)[1].replace("\\", "/").lower())
            and same_file(_include_dest(inc, source, content), dest))


def write_include_actions(context, arm_obj, source, scale, content=None, root_motion="keep",
                          root_motion_in_keys=True, emitted=None):
    """Writes each action an export of `source` skips into the include it was imported from,
    animations only: poses by bone name, the include's animation names kept, no armature
    stash read. [(include, [(animation, action, None where its keys were written, else what
    else was, "" for nothing)], why not written or None)]. `emitted` is what
    `emit_include_actions` returned for these arguments, written instead of emitting. Each
    action written counts as unedited from then on, and what another one of the file holds
    unedited becomes what the file has now."""
    rows, files, digests = emitted if emitted is not None else emit_include_actions(
        context, arm_obj, source, scale, content, root_motion, root_motion_in_keys)
    if not files:
        return rows
    from . import blender_import
    of_dest = {dest: [a for a in bpy.data.actions if a.get("vtmb_source") and a.library is None
                      and _is_written_to(a["vtmb_source"], dest, source, content)]
               for dest, _data in files}
    try:
        for dest, _data in files:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
        write_files(files)
    except (OSError, SceneRefused) as exc:
        return [(dest, [], _with_actions(str(exc), (row[1] for row in wrote))) if wrote
                else (dest, wrote, why) for dest, wrote, why in rows]
    for dest, data in files:
        m = mdl_mod.Mdl(dest, data)
        first_seqs, names = blender_import._first_seq(m), [a.name for a in m.anims]
        written = {name: values is None for path, wrote, _why in rows if path == dest
                   for _anim, name, values in wrote}
        was, now = digests[dest]
        for act in of_dest[dest]:
            index, has_keys = stamped_index(names, act), written.get(act.name)
            had_keys = INCLUDE_DIGEST in act and act.get(INCLUDE_HAS_KEYS, True)
            if has_keys is not None:
                act[INCLUDE_DIGEST], act[INCLUDE_HAS_KEYS] = was, has_keys or had_keys
            elif had_keys and act[INCLUDE_DIGEST] == now:
                # The file was put back, which it no longer shows now.
                act[FILE_DIGEST] = ""
            if index is not None:
                if has_keys:
                    act[FILE_RATE] = m.anims[index].fps
                    act[FILE_DIGEST] = action_digest(act)
                if FILE_RATE in act:
                    if has_keys is not None or not is_rate_edited(act):
                        act["vtmb_fps"] = m.anims[index].fps
                    act[FILE_RATE] = m.anims[index].fps
            _take_sequence_fields(act, first_seqs.get(index), has_keys is not None)
            if was == mdl_digest(data):
                for key in (INCLUDE_DIGEST, INCLUDE_HAS_KEYS):
                    if key in act:
                        del act[key]
    return rows


def _with_actions(why, names):
    return "%s, since %s" % (listed(names), why)


def _include_claimant(claim, anim_name, played):
    """(the action of `claim` to write over the include's animation, why each other one is not
    written). A played one goes first, and a copy is no edit of the animation while the action
    it was copied from is in the blend."""
    def original(act):
        alike = [act, *(a for a in bpy.data.actions if is_copy_of(a, act))]
        # The import puts the include's name before the animation's.
        return first_of_copies(alike, next(
            (a.name for a in alike if a.name.rpartition("|")[2] == anim_name), anim_name))

    first = [a for a in claim if a in played] or [a for a in claim if original(a) == a]
    if len(first) > 1:
        return None, ["%s claims %s with %d others" % (a.name, anim_name, len(first) - 1)
                      for a in first]
    act = first[0] if first else None
    why = []
    for a in claim:
        if a != act and original(a) == a:
            why.append("%s is left out, since the armature plays %s as %s"
                       % (a.name, act.name, anim_name))
        elif a != act:
            why.append("%s is a copy of %s, and an include gets no new animation. Copy into "
                       "this model, in Object Data > VTMB animations, makes one that this "
                       "model gets" % (a.name, original(a).name))
    return act, why


def is_made_in_place(path, travel):
    """Whether an action whose root is at `path[i]` on frame i stays in place for the movement
    blocks of an animation that carry it `travel` along the ground.

    With their blocks taken out, the 286 walks, runs and combat steps shipped with one end at
    most 0.03 of the travel from their start and never get over 0.54 of it away. Of all 1043
    animations with a block, 1014 stay within the bounds here.
    """
    def ground(p):
        return math.dist(p[:2], path[0][:2])

    return ground(path[-1]) <= 0.15 * travel and max(map(ground, path)) <= 0.6 * travel


def replacing_poses(context, arm_obj, m, frames, scale, anim, action, mode, sampler,
                    root_motion_in_keys=True, keep_missing=False):
    """(poses, movements) of the assigned action written over `anim`. `movements` is None
    where the file's blocks stand as they are, and `poses` None where the user answered to
    leave the action out."""
    last, in_keys = len(frames) - 1, action.get("vtmb_root_motion")

    def read(blocks=None, taken_out=False, frames=frames):
        return read_poses(context, arm_obj, m, frames, scale, anim,
                          root_motion_in_keys=taken_out, keep_missing=keep_missing,
                          object_motion=sampler.object_motion, movements=blocks)

    if mode != "keep":
        poses = read()
        if poses is None or mode == "none":
            return poses, []
        # "in_place" drops the block: the ramp it holds is the net ground displacement, and
        # the rise and sway of a run cycle stay in the keys.
        movements, poses = write_mod.extract_root_motion(m, poses)
        return poses, movements if mode == "extract" else []
    blocks = None
    is_own = in_keys is None
    if anim.movements and (is_own or anim.movements[-1].endframe != last):
        poses = read()
        start, end = action_frames(action)
        whole = (poses if not is_own or (frames[0], frames[-1]) == (start, end)
                 else read(frames=range(start, end + 1)))
        if poses is None or whole is None:
            return None, None
        if is_own:
            in_keys = not is_made_in_place(
                [p[0][0] for p in whole],
                max(math.hypot(*mv.position[:2]) for mv in anim.movements))
        if anim.movements[-1].endframe != last:
            blocks = _fitting_movements(anim, [p[0][0] for p in poses],
                                        in_keys and root_motion_in_keys, last >= end - start)
        kept = anim.movements if blocks is None else blocks
        travel = math.hypot(*kept[-1].position[:2]) if kept else 0.0
        if is_own and travel >= 0.05:
            sampler.file_travel.append((action.name, travel, bool(in_keys)))
    return read(blocks, bool(in_keys and root_motion_in_keys)), blocks


def _fitting_movements(anim, path, in_keys, is_whole_action):
    """`anim`'s blocks over the length of `path`, the root bone's position per frame: played
    over the new length, or cut or held where that is closer to a path that has the travel.
    A part of an action that stays in place gets that part of the way."""
    last = len(path) - 1

    def off(blocks):
        a = types.SimpleNamespace(movements=blocks)
        return sum(math.dist([p[i] - path[0][i] for i in (0, 1)],
                             mdl_mod.anim_position(a, f)[0][:2]) for f, p in enumerate(path))

    ways = [write_mod.movements_over(anim, last, stretch) for stretch in (True, False)]
    return min(ways, key=off) if in_keys else ways[0 if is_whole_action else 1]


def emit_include_actions(context, arm_obj, source, scale, content=None, root_motion="keep",
                         root_motion_in_keys=True, actions=None):
    """`write_include_actions`'s rows, [(include path, bytes)] and {include path: `mdl_digest`
    before this scene first wrote into it and now}, writing nothing, so a question any include
    raises comes before any file is written. `actions` are the ones to
    write, the `include_edits` of `skipped_actions` by default."""
    from . import blender_import
    groups, played = {}, armature_actions(arm_obj)
    if actions is None:
        actions = include_edits(arm_obj, skipped_actions(arm_obj, source), content)
    for act in actions:
        groups.setdefault(act["vtmb_source"], []).append(act)
    out, files, digests = [], [], {}
    with ActionSampler(context, arm_obj) as sampler:
        for inc, acts in sorted(groups.items()):
            dest = _include_dest(inc, source, content)
            names_acts = [a.name for a in acts]
            try:
                m = _read_include(inc, content)
            except (mdl_mod.UnreadableFile, TypeError) as exc:
                out.append((inc, [], _with_actions(
                    "it cannot be read: %s" % getattr(exc, "reason", exc), names_acts)))
                continue
            if dest is None:
                out.append((inc, [], _with_actions(
                    "it is in a pack and no content root holds %s" % os.path.basename(source),
                    names_acts)))
                continue
            try:
                bad = verify_writer(bytes(m.d), m.path)
            except mdl_mod.UnreadableFile as exc:
                out.append((inc, [], _with_actions(
                    "it cannot be read: %s" % exc.reason, names_acts)))
                continue
            if bad:
                out.append((inc, [], _with_actions(
                    "the writer does not reproduce it: %s" % listed(bad, "; "), names_acts)))
                continue
            names = [a.name for a in m.anims]
            now = mdl_digest(m.d)
            was = next((a[INCLUDE_DIGEST] for a in bpy.data.actions if INCLUDE_DIGEST in a
                        and a.get("vtmb_source") == inc), now)
            first_seqs = blender_import._first_seq(m)
            for act in bpy.data.actions:
                # The file was put back, so what an export wrote into it is an edit again.
                if act.get(INCLUDE_DIGEST) == now and act.get("vtmb_source") == inc:
                    index = stamped_index(names, act)
                    record_sequence_fields(act, first_seqs.get(index))
                    if FILE_RATE in act and index is not None:
                        act[FILE_RATE] = m.anims[index].fps
            slots = {}
            for act in acts:
                slots.setdefault(stamped_index(names, act), []).append(act)
            for act in bpy.data.actions:
                if act in acts or act.get("vtmb_source") != inc:
                    continue
                index = stamped_index(names, act) if act in played else None
                if index is not None and index in slots:
                    slots[index].append(act)
            edits, rates, wrote, why, seq_edits = {}, {}, [], [], {}
            for index, claim in sorted(slots.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
                if index is None:
                    why += ["%s claims no animation" % a.name for a in claim]
                    continue
                act, others = _include_claimant(claim, names[index], played)
                why += others
                if act not in acts:
                    continue
                if (act.get(FILE_DIGEST) == action_digest(act) and not (
                        act.get(INCLUDE_DIGEST) == now and act.get(INCLUDE_HAS_KEYS, True))):
                    # Another import of the file can have written keys that this action lacks.
                    if is_rate_edited(act):
                        rates[index] = act
                    if is_sequence_edited(arm_obj, act):
                        seq_edits[index] = act
                    continue
                if not sampler.assign(act):
                    why.append(unwritable_text([act.name]))
                    continue
                first, last = action_frames(act)
                frames = list(range(first, last + 1))
                mode = root_motion_mode(act, root_motion)
                if mode is None:
                    continue
                try:
                    poses, movements = replacing_poses(
                        context, arm_obj, m, frames, scale, m.anims[index], act, mode, sampler,
                        root_motion_in_keys, keep_missing=True)
                except SceneRefused as exc:
                    why.append("%s: %s" % (act.name, exc))
                    continue
                if poses is None:
                    continue
                edits[index] = {"poses": poses, "movements": movements,
                                "fps": (stored_rate(act) if FILE_RATE not in act
                                        or is_rate_edited(act) else None),
                                "flags": act.get("vtmb_flags"), "is_edited": True}
                wrote.append((names[index], act.name, None))
                if is_sequence_edited(arm_obj, act):
                    seq_edits[index] = act
            if edits or rates or seq_edits:
                d = build_mod.apply_anims(build_mod.from_bytes(bytes(m.d)), edits, inc)
                citers = _first_citers(d, seq_edits)
                edited = {a: edited_sequence_fields(arm_obj, a) for a in seq_edits.values()}
                for k, citing in citers.items():
                    _apply_seq_action(arm_obj, d.seqs[k], citing, edited)
                values = {act: [] for i, act in sorted({**rates, **seq_edits}.items())
                          if i not in edits}
                for index, act in rates.items():
                    struct.pack_into("<f", d.anims[index].raw, 0x04, stored_rate(act))
                    values[act].append("the frame rate")
                for k, citing in citers.items():
                    for act, key in ((a, key) for a in citing for key in edited[a]):
                        field = {"vtmb_seq_flags": "the sequence flags",
                                 "vtmb_activity": "the Activity"}[key]
                        if not is_sequence_edit_in(d.seqs[k], arm_obj, act, key, edited[act]):
                            why.append(_other_value_text(
                                d.seqs[k], field, key, act,
                                [a.name for a in citing if a != act and key in edited[a]
                                 and is_sequence_edit_in(d.seqs[k], arm_obj, a, key, edited[a])]))
                        elif act in values:
                            values[act].append(field)
                cited = set(itertools.chain.from_iterable(citers.values()))
                # One without a written field is here too, for it takes the file's values.
                wrote += [(names[stamped_index(names, act)], act.name, listed(got))
                          for act, got in values.items() if got or act in cited]
                uncited = [a.name for a in seq_edits.values()
                           if not any(a in citing for citing in citers.values())]
                if uncited:
                    why.append("no sequence of it plays %s, so the Activity and the sequence "
                               "flags, Loops among them, are not written" % listed(uncited))
                if wrote:
                    drop = leave_out_parts_not_carried(d)
                    files.append((dest, build_mod.emit(d, checksum=d.checksum, drop=drop)))
                    digests[dest] = was, now
            with_keys = [a for _n, a, values in wrote if values is None]
            if sampler.unkeyed_pose and sampler.unkeyed_pose[0] in with_keys:
                why.append(unkeyed_pose_text(*sampler.unkeyed_pose))
            moving = [a for a in with_keys if a in sampler.moving_object]
            if moving:
                why.append(object_motion_text(moving))
            scaling = [a for a in with_keys if a in sampler.scaling_object]
            if scaling:
                why.append(object_scale_text(scaling))
            scaled = [a for a in with_keys if a in sampler.scaled_motion]
            if scaled:
                why.append(scaled_motion_text(scaled))
            tried = {a.name for a in acts}
            for rows, text in ((sampler.lost_curves, lost_curves_text),
                               (sampler.unsure_curves, unsure_curves_text)):
                rows = [row for row in rows if row[0] in tried]
                if rows:
                    why.append(text(rows))
            out.append((dest, wrote, "; ".join(why) or None))
    return out, files, digests


# `action_digest` of an imported action as the file has it.
FILE_DIGEST = "vtmb_file_digest"
# On an included model's action: the frame rate that model has.
FILE_RATE = "vtmb_file_fps"
# On an included model's action: the flags and the activity its sequence has in that model.
FILE_SEQUENCE_FIELDS = "vtmb_file_sequence_fields"


def _values_of_sequence(seq):
    return {"vtmb_seq_flags": seq.flags if seq is not None else 0,
            "vtmb_activity": (seq.activity or "") if seq is not None else ""}


def record_sequence_fields(action, seq):
    """Record on the action of an included model what that model has. `seq` is the sequence its
    flags and activity are of, or None."""
    action[FILE_SEQUENCE_FIELDS] = "%(vtmb_seq_flags)d %(vtmb_activity)s" % _values_of_sequence(seq)


def _recorded_sequence_fields(action):
    had = action.get(FILE_SEQUENCE_FIELDS)
    if had is None:
        return {}
    flags, _space, activity = had.partition(" ")
    return {"vtmb_seq_flags": int(flags), "vtmb_activity": activity}


def edited_sequence_fields(arm_obj, action):
    """{property: the included model's value} for the sequence flags and the activity that differ
    from that model's. Empty for an action that an earlier version of the addon imported."""
    return {key: had for key, had in _recorded_sequence_fields(action).items()
            if type(had)(action_field(arm_obj, action, key) or type(had)()) != had}


def is_sequence_edited(arm_obj, action):
    """Whether the action of an included model has other sequence flags or another activity than
    that model. False for one that an earlier version of the addon imported."""
    return bool(edited_sequence_fields(arm_obj, action))


def with_sequence_edit(key, had, now, have):
    """`have`, a value of the property `key`, with the edit that made `now` of `had`: only the
    flags that it changed."""
    if key == "vtmb_seq_flags":
        changed = had ^ int(now or 0)
        return have & ~changed | int(now or 0) & changed
    return have if (now or "") == had else now


def _value_of_record(rec, key):
    if key == "vtmb_seq_flags":
        return struct.unpack_from("<i", rec.raw, mdl_mod.SEQ_FLAGS)[0]
    return rec.extra.get("activity") or ""


def is_sequence_edit_in(rec, arm_obj, action, key, edited):
    """Whether the sequence record `rec` has the action's edit of the property `key`. `edited` is
    its `edited_sequence_fields`."""
    have = _value_of_record(rec, key)
    return with_sequence_edit(key, edited[key], action_field(arm_obj, action, key), have) == have


def _other_value_text(rec, field, key, action, setters):
    """Why the action's edit of `field` is not in `rec`, whose value the actions `setters` set."""
    return "%s of %s, since the sequence %r has %s%s, and the action has that too now" % (
        field, action.name, rec.name,
        ("0x%04x" if key == "vtmb_seq_flags" else "%r") % _value_of_record(rec, key),
        " from %s" % listed(setters) if setters else "")


def _take_sequence_fields(action, seq, is_written):
    """After an export wrote the included model that the action is of, gives it what `seq`, the
    sequence its flags and activity are of, has there now. An edit that no export wrote stays."""
    if seq is None:
        return
    had, have = _recorded_sequence_fields(action), _values_of_sequence(seq)
    if not had and not is_written and any(
            (action.get(key) or type(v)()) != v for key, v in have.items()):
        return
    for key, v in have.items():
        action[key] = v if is_written or not had else with_sequence_edit(
            key, had[key], action.get(key), v)
    record_sequence_fields(action, seq)


def curve_checksum(data_path, index, co):
    return zlib.crc32(co, zlib.crc32(b"%s %d" % (data_path.encode(), index)))


def _curve_effects(fc):
    """What changes the curve beside its keys: its modifiers' values, and whether it is muted."""
    out = [(fc.data_path, fc.array_index, "muted")] if fc.mute else []
    for mod in fc.modifiers:
        values = [(p.identifier, getattr(mod, p.identifier)) for p in mod.bl_rna.properties
                  if p.identifier not in ("rna_type", "name", "active", "show_expanded")]
        out.append((fc.data_path, fc.array_index, [
            (key, [(x.frame, x.min, x.max) for x in v] if key == "control_points"
             else v if isinstance(v, (bool, int, float, str)) else list(v)) for key, v in values]))
    return out


def action_digest(action, total=None):
    """A checksum of the keys, the length and the values that only an export writing the
    action's animation takes from it, but for the curves' handles and interpolation. Every
    export writes Loops and the activity, which `is_sequence_edited` compares, and
    `is_rate_edited` compares the frame rate of an included model's action. `total` is
    the sum of the `curve_checksum`s, for a caller that has the keys: reading them back is
    slow."""
    from . import blender_import
    effects = []
    for fc in blender_import.action_fcurves(action) if total is None else ():
        effects += _curve_effects(fc)
        co = array.array("f", bytes(8 * len(fc.keyframe_points)))
        fc.keyframe_points.foreach_get("co", co)
        total = (total or 0) + curve_checksum(fc.data_path, fc.array_index, co)
    values = [None if FILE_RATE in action else action.get("vtmb_fps"),
              *map(action.get, ("vtmb_flags", MODE_ATTR))]
    text = repr((action_frames(action), values)) + (repr(effects) if effects else "")
    return "%08x" % (((total or 0) + zlib.crc32(text.encode())) & 0xffffffff)


def is_edited(action):
    """Whether the action differs from the file's, as one made here does. False for one that an
    earlier version of the addon imported, since nothing says what the file had."""
    had = action.get(FILE_DIGEST)
    if had is None:
        return not action.get("vtmb_source")
    return is_rate_edited(action) or had != action_digest(action)


def is_rate_edited(action):
    """Whether the action of an included model has another frame rate than that model. False
    where nothing but its `action_digest` says so."""
    had, now = action.get(FILE_RATE), action.get("vtmb_fps")
    return None not in (had, now) and had != now


def _stamp_file_digest(action):
    if FILE_RATE in action and "vtmb_fps" in action:
        action[FILE_RATE] = action["vtmb_fps"]
    action[FILE_DIGEST] = action_digest(action)


def stamp_file_digests(arm_obj, actions, written):
    """Record that the file written holds these actions, if it is the armature's own. An action
    of an included model keeps its record, which is of that model's file."""
    if same_file(written, arm_obj.get("vtmb_source")):
        for act in actions:
            if not is_included(act, arm_obj):
                _stamp_file_digest(act)


def ignored_strips(arm_obj, actions):
    """["name (scale 2, muted)"] for the NLA strips of `actions` whose settings change what
    plays in Blender. A muted and locked track is where Blender stashes an action."""
    ad = arm_obj.animation_data
    out = []
    for track in ad.nla_tracks if ad else ():
        for strip in track.strips:
            why = []
            if abs(strip.scale - 1.0) > 1e-4:
                why.append("scale %.3g" % strip.scale)
            if strip.use_reverse:
                why.append("reversed")
            if abs(strip.repeat - 1.0) > 1e-4:
                why.append("repeated %.3g times" % strip.repeat)
            if strip.action in actions and not (track.mute and track.lock):
                first, last = action_frames(strip.action)
                start, end = strip.action_frame_start, strip.action_frame_end
                if start > first + 0.5 or end < last - 0.5:
                    why.append("frames %g to %g of %d to %d" % (start, end, first, last))
            if strip.mute or track.mute and not track.lock:
                why.append("muted")
            if why and strip.action in actions:
                out.append("%s (%s)" % (strip.action.name, ", ".join(why)))
    return out


# On an action with an animation's stamps and an imported material, its own session_uid.
# Blender copies it to a copy.
OWN_UID = "vtmb_session_uid"


def stamp_own_uid(act):
    act[OWN_UID] = act.session_uid


def has_own_uid(act):
    """Whether the import or an export stamped this action or material. False for a copy made
    of it since, and for one that an earlier version of the addon stamped."""
    return act.get(OWN_UID) == act.session_uid


def is_copy_of(act, original):
    """Whether both actions have the same animation from the same import, so that one was
    duplicated from the other. An earlier import of the file made no copies of this one's."""
    from . import blender_import
    keys = ("vtmb_source", "vtmb_anim_index", blender_import.IMPORT)
    return (act != original and bool(act.get("vtmb_source"))
            and all(act.get(k) == original.get(k) for k in keys))


def match_indices(anim_names, source, arm_obj=None, added=None):
    """Which action replaces which animation, as ({index: action}, unwritten, addable).

    The name decides, but for `named_for_another_file`; `vtmb_anim_index` answers only for
    an action nobody else contests.
    `action.copy()` carries custom properties over, so `run_0.001`, `run_0.002` and
    `run_0.003` all read index 0 and all claim animation 0 -- picking one is picking by
    `bpy.data.actions` order, which the author cannot see, so where `has_own_uid` names no
    single one, none is written and the tie is reported.
    `unwritten` is (animation, action, kept) for every candidate left out,
    `kept` being the action that took the slot or None when the animation is left alone.

    `addable` holds the actions an append can take: those that the `anim is None` rows name,
    an action of this file's that matches no animation of it or one made here
    (`actions_made_here`), and the copies of an action that took its slot.

    With `added`, the `added_slots`, `source` is a copy of the armature's file and
    `anim_names` are `imported_anim_names`, and `renamed_slot` finds the slot there.
    """
    named, stamped, loose, unwritten = {}, {}, [], []
    elsewhere = named_for_another_file(anim_names, source, arm_obj)
    if added is not None:
        elsewhere = elsewhere + other_imports_actions(arm_obj)
    for act in bpy.data.actions:
        if act in elsewhere:
            continue
        i = named_index(anim_names, act)
        if i is not None:
            named[i] = act
            continue
        if added is not None:
            j = renamed_slot(anim_names, act, arm_obj, added)
            if j is not None:
                stamped.setdefault(j, []).append(act)
            elif same_file(act.get("vtmb_source"), arm_obj.get("vtmb_source")):
                if act.get("vtmb_anim_name") in anim_names:
                    unwritten.append((act["vtmb_anim_name"], act.name, None))
                else:
                    loose.append(act)
            continue
        if not same_file(act.get("vtmb_source"), source):
            continue
        j = stamped_index(anim_names, act)
        if j is None:
            loose.append(act)
        else:
            stamped.setdefault(j, []).append(act)

    found, copies = dict(named), []
    for j, acts in sorted(stamped.items()):
        first = acts if len(acts) == 1 else [a for a in acts if has_own_uid(a)]
        if j not in found and len(first) == 1:
            found[j] = first[0]
            acts = [a for a in acts if a != first[0]]
        if j in found:
            unwritten += [(anim_names[j], a.name, found[j].name) for a in acts]
            copies += [a for a in acts if is_copy_of(a, found[j]) or a in (added or ())]
        else:
            unwritten += [(anim_names[j], a.name, None) for a in acts]
    # Came from this file and now points at no animation of it -- a rename, or a stamp
    # that outlived the animation it named.
    addable = loose + copies
    unwritten += [(None, a.name, None) for a in loose]
    # Keying into a fresh action leaves neither a name nor a stamp, so it never became a
    # candidate above and would otherwise be dropped without appearing anywhere at all.
    seen = set(found.values()) | {a for a in loose}
    named_out = {u[1] for u in unwritten}
    for act in actions_made_here(arm_obj)[0]:
        if act not in seen and act.name not in named_out \
                and not from_another_file(act, source):
            unwritten.append((None, act.name, None))
            named_out.add(act.name)
            addable.append(act)
    return found, unwritten, addable


def match_actions(m, source, arm_obj=None):
    return match_indices(imported_anim_names(m), source, arm_obj, added_slots(m))


def renamed_anims(anim_names, source, arm_obj=None, added=None):
    """{index: the name Blender now gives it}.

    The index comes off `match_indices`, which is already what decides which action writes
    which animation, so this adds no second rule -- it reads that map and reports the slots
    whose action is no longer called after the record.  An action that took its slot by
    name renames nothing by construction.

    `vtmb_anim_name` is what makes a rename sayable, and the file's own name at the slot is
    not enough: Blender deduplicates, so the two animations called `walk` that 3 of the
    4445 shipped models carry import as `walk` and `walk.001`, and the second differs from
    the record's name on a plain re-export that renamed nothing.  The stamp also has to
    still agree with the file, or it describes an animation some earlier export already
    renamed and the scene is not the authority any more. An action with no stamp is one an
    import before it made, which `old_imports` refuses.
    """
    found = match_indices(anim_names, source, arm_obj, added)[0]
    out = {}
    for i, act in sorted(found.items()):
        was = anim_names[i] if act in (added or ()) else act.get("vtmb_anim_name")
        if was is None or str(was) != anim_names[i]:
            continue
        # Blender's suffix, where another character's action already has the name.
        if not re.fullmatch(re.escape(anim_names[i]) + r"(\.\d{3})?", act.name):
            out[i] = act.name
    return out


# On a copy "Copy into this model" made, and on an action whose animation an export removed
# from its file: the animation's name there.
COPY_OF = "vtmb_copy_of"


def written_names(actions, taken=()):
    """{action: its animation's name}: the action's own, less the ".001" that Blender adds to
    a name already taken where the file it came from has none. An action keeps the number
    where another one is written by the name without it, or `taken` has that name."""
    names = {act: act.name for act in actions}
    taken = {name.lower() for name in [*names.values(), *taken]}
    for act in actions:
        stem = re.sub(r"\.\d{3,}$", "", act.name)
        if stem != act.name and stem.rpartition("|")[2] == str(
                act.get("vtmb_anim_name") or act.get(COPY_OF) or "").rpartition("|")[2] \
                and stem.lower() not in taken:
            names[act] = stem
            taken.add(stem.lower())
    return names


def appended_names(anim_names, actions):
    """`written_names` of the actions an export adds to a file that has `anim_names`. An
    action of no file replaces the animation of its own name, so its name is taken too."""
    return written_names(actions, [*anim_names, *(
        a.name for a in bpy.data.actions if not a.get("vtmb_source"))])


def first_of_copies(actions, anim_name):
    """Which of an imported action and the copies made of it since has the animation's
    sequences: the one called after it, else the imported one, else the shortest name."""
    return min(actions, key=lambda a: (a.name != anim_name, not has_own_uid(a), len(a.name),
                                       a.name))


def split_unwritten(unwritten, adding, addable=()):
    """(rows an append would take, rows nothing takes). Of the rows that name an animation, an
    append takes those whose action is one of `addable`."""
    names = {a.name for a in addable}
    takes = [adding and (u[0] is None or u[1] in names) for u in unwritten]
    return ([u for u, is_taken in zip(unwritten, takes) if is_taken],
            [u for u, is_taken in zip(unwritten, takes) if not is_taken])


def unwritten_line(anim, act, kept):
    """One row of `match_indices`' second return, in the dialog's own arrow idiom."""
    if kept is not None:
        return "%s (%s is written over animation %s)" % (act, kept, anim)
    if anim is None:
        return "%s → nothing" % act
    return "%s ← nothing (%s and others claim it)" % (anim, act)


def describe_unwritten(unwritten, limit=build_mod.MAX_LISTED):
    return "%d action%s not written: %s" % (
        len(unwritten), "" if len(unwritten) == 1 else "s",
        listed((unwritten_line(*u) for u in unwritten), "; ", limit))


def skin_table(arm_obj):
    """(rows, names, nfile): the armature's skin table as rows of record indices, the name
    of each record, and how many of those records the imported file carried.

    A record at or past `nfile` is one a skin-family cell named and the file had not got,
    so the export finds or adds it by name.
    """
    flat = [int(x) for x in arm_obj.get("vtmb_skin_table") or ()]
    nref = int(arm_obj.get("vtmb_skin_refs") or 0)
    rows = ([flat[f:f + nref] for f in range(0, len(flat), nref)]
            if flat and nref > 0 else [])
    names = [str(x) for x in arm_obj.get("vtmb_skin_materials") or ()]
    return rows, names, int(arm_obj.get("vtmb_skin_textures", len(names)))


def skin_edited(arm_obj):
    """Whether a skin-family operator has edited the table, which is what makes the export
    write the armature's table over the file's."""
    return bool(arm_obj.get("vtmb_skin_edited"))


def armature_meshes(scene, arm_obj):
    """The mesh objects this armature owns, below it through any chain of parents or bound by
    an Armature modifier, less its collision hulls."""
    from . import blender_panel
    return [o for o in scene.objects if o.type == "MESH" and not o.get("vtmb_phy_hull") and (
        any(getattr(mo, "object", None) is arm_obj for mo in o.modifiers)
        or blender_panel.owning_armature(o) == arm_obj)]


def vmt_names(mat):
    """The names a `.vmt` of `mat` is under, the import's among them, the latest used first. An
    older addon version stamped one string."""
    got = mat.get("vtmb_vmt_name") or ()
    return [got] if isinstance(got, str) else [str(x) for x in got]


def unnumbered_name(name):
    """`name` without the `.001` Blender ends a second material of one name with, or None."""
    hit = re.match(r"(.+)\.\d{3,}$", name)
    return hit and hit.group(1)


def slot_names_at_import(objs, mat):
    """What the import called the materials of the slots of `objs` that hold `mat` now."""
    out = []
    for obj in objs:
        mats, stamp = obj.data.materials, [str(x) for x in obj.get("vtmb_slot_mats") or ()]
        for slot, at in sorted((slot_moves(obj)[0] or {}).items()):
            if at is not None and at < len(mats) and mats[at] == mat:
                out.append(stamp[slot])
    return out


def _has_pixels_of(img, other):
    """Whether two images with no unsaved painting show the same."""
    if img == other:
        return True
    if tuple(img.size) != tuple(other.size) or img.channels != other.channels:
        return False
    if img.packed_file and other.packed_file:
        return img.packed_file.data == other.packed_file.data
    a, b = (array.array("f", [0.0]) * len(x.pixels) for x in (img, other))
    img.pixels.foreach_get(a)
    other.pixels.foreach_get(b)
    return a == b


def is_material_in_file(context, arm_obj, mat, name):
    """Whether the game draws the imported material `mat` as the scene has it where a file of
    `arm_obj` names `name`: `mat` shows the image it was imported with, and was imported with
    the `.vmt` that the armature's material directories have under that name."""
    from . import _base_image, _has_new_image, blender_panel
    img, other = _base_image(mat), bpy.data.materials.get((name, None))
    if _has_new_image(mat, img):
        return False
    shown = _base_image(other) if other is not None else None
    if (img is not None and shown is not None and not shown.is_dirty and img.get("vtmb_source")
            and img["vtmb_source"] == shown.get("vtmb_source")
            and not _has_pixels_of(img, shown)):
        return False
    dirs = [paths_mod.engine_paths(x) for x in (mat["vtmb_search_paths"],
                                                arm_obj.get("vtmb_cdtexture"))]
    if [x.lower() for x in dirs[0]] == [x.lower() for x in dirs[1]]:
        return True
    content = blender_panel._content(context, arm_obj)
    vmts = [None, None] if content is None else [
        next((blob for blob in (content.read(stem + ".vmt")
                                for stem in paths_mod.material_stems(name, x))
              if blob is not None), None) for x in dirs]
    if vmts == [None, None]:
        return other is None or mat.get("vtmb_texture") == other.get("vtmb_texture")
    return vmts[0] == vmts[1]


def materials_with_imported_name(context, objs, arm_obj):
    """{material: name} for each imported material of `objs`, the meshes of `arm_obj`, that
    Blender numbered because the scene has one of that name already, as an appended mesh's are,
    where no mesh of `objs` uses that one and `is_material_in_file` holds. It is written under
    the name without the number."""
    # A scene of an older import has the names on the armature and on each mesh object alone.
    in_file = [str(x) for x in arm_obj.get("vtmb_skin_was") or arm_obj.get("vtmb_skin_materials")
               or ()][:arm_obj.get("vtmb_skin_textures")]
    imported = set(in_file).union(*(map(str, o.get("vtmb_slot_mats") or ()) for o in objs))
    used = {mat for o in objs for mat in o.data.materials if mat is not None}
    names, out = {mat.name for mat in used}, {}
    for mat in sorted(used, key=lambda x: x.name):
        name = unnumbered_name(mat.name)
        if (name and (name in imported or name in vmt_names(mat))
                and name not in names and mat.name not in in_file
                and mat.get("vtmb_search_paths") and mat.library is None
                and is_material_in_file(context, arm_obj, mat, name)):
            names.add(name)
            out[mat] = name
    return out


def _swap_names(mat, name):
    """Gives `mat` the name `name`, and the scene's material of that name the name of `mat`."""
    other, was = bpy.data.materials.get((name, None)), mat.name
    if other is not None:
        other.name = "vtmb renaming"
    mat.name = name
    if other is not None:
        other.name = was


@contextlib.contextmanager
def imported_material_names(context, objs, arm_obj):
    """`materials_with_imported_name` under those names in the scene for one export, which
    finds materials by name throughout. Yields [(name in the scene, name in the file)]."""
    swapped = []
    try:
        for mat, name in materials_with_imported_name(context, objs, arm_obj).items():
            swapped.append((mat, mat.name, name))
            _swap_names(mat, name)
        yield [(was, name) for _mat, was, name in swapped]
    finally:
        for mat, was, _name in reversed(swapped):
            _swap_names(mat, was)


def skin_slots(objs, arm_obj):
    """[(object, slot it is in now, skinref)] for every slot an import or export stamped. A
    mesh of another import than `arm_obj`'s has none: its skinrefs count in that one's table."""
    out = []
    for o in objs:
        if is_of_other_import(o, arm_obj):
            continue
        refs = [int(x) for x in (o.get("vtmb_skinrefs") or ())]
        # Through the import's stamp, since a reordered slot holds a different material
        # and writing by the stamped index would put a family's picture on the wrong mesh.
        moves = slot_moves(o)[0]
        for slot, r in enumerate(refs):
            at = slot if moves is None else moves.get(slot)
            if at is not None and at < len(o.data.materials):
                out.append((o, at, r))
    return out


def write_skin_table(arm_obj, rows, names=None):
    if "vtmb_skin_textures" not in arm_obj:
        arm_obj["vtmb_skin_textures"] = len(arm_obj.get("vtmb_skin_materials") or ())
    arm_obj["vtmb_skin_table"] = [r for row in rows for r in row]
    arm_obj["vtmb_skin_families"] = len(rows)
    if names is not None:
        arm_obj["vtmb_skin_materials"] = names
    arm_obj["vtmb_skin_edited"] = True


def _is_copy_for_other_model(mat, arm_obj, objs):
    """Whether `mat` was copied from another material, and a model other than the one of
    `arm_obj` and its meshes `objs` has it."""
    return OWN_UID in mat and not has_own_uid(mat) and any(
        mat.name in (o.get("vtmb_skin_materials") or ()) if o.type == "ARMATURE" else
        o.type == "MESH" and o not in objs and mat in list(o.data.materials)
        for o in bpy.data.objects if o != arm_obj)


def sync_skin_table(arm_obj, objs, materials):
    """Take what each shown slot holds into the skin table, before anything re-points it.

    A material renamed while its family showed renames its texture record in every family
    that draws it; the record's old name is then on no material in the blend. On a model
    of more than one family, any other material put into a slot is the shown family's
    choice at that position, as the panel's picker makes it, so the other families keep
    theirs. On a model of one family the slot renames the record, as the export always
    has. `vtmb_skin_was` keeps the file's names, which is what lets the export tell a
    rename from another donor's record. Returns how many positions changed.
    """
    rows, names, nfile = skin_table(arm_obj)
    fam = int(arm_obj.get("vtmb_skin_family") or 0)
    if not 0 <= fam < len(rows):
        return 0
    many = len(rows) > 1
    renamed, picked, done = 0, 0, set()
    for o, at, r in skin_slots(objs, arm_obj):
        mat = o.data.materials[at]
        if mat is None or not 0 <= r < len(rows[fam]) or r in done:
            continue
        done.add(r)
        rec = rows[fam][r]
        if not 0 <= rec < len(names) or names[rec] == mat.name:
            continue
        if not many or (materials.get(names[rec]) is None and mat.name not in names):
            if "vtmb_skin_was" not in arm_obj:
                arm_obj["vtmb_skin_was"] = names[:nfile]
            names[rec] = mat.name
            renamed += 1
            continue
        if mat.name not in names:
            names.append(mat.name)
        rows[fam][r] = names.index(mat.name)
        picked += 1
    # A record no slot shows takes the new name of the one material imported under its old one,
    # before one copied from that.
    for rec in range(min(nfile, len(names)) if many else 0):
        if not names[rec] or materials.get(names[rec]) is not None:
            continue
        got = [mat for mat in materials
               if names[rec] in vmt_names(mat) and mat.name not in names
               and not _is_copy_for_other_model(mat, arm_obj, objs)]
        got = [mat for mat in got if has_own_uid(mat)] or got
        if len(got) == 1:
            if "vtmb_skin_was" not in arm_obj:
                arm_obj["vtmb_skin_was"] = names[:nfile]
            names[rec] = got[0].name
            renamed += 1
    if picked:
        write_skin_table(arm_obj, rows, names)
    elif renamed:
        arm_obj["vtmb_skin_materials"] = names
    return renamed + picked


def resolve_skin_table(d, arm_obj):
    """The armature's skin table with every record index resolved against `d`, and the
    names of the records it had to add, or None where the user kept the file's table.

    A file record keeps its index; a record a cell added is found by name, else appended
    with no skinref of its own, the form 648 shipped models carry. A file wider than the
    table is one an earlier export appended a model to, and the appended column draws
    one record in every family, so row 0's tail extends each row. A cell naming no material
    asks to write the file's record there, family 0's for a family the file has not got.
    """
    rows, names, nfile = skin_table(arm_obj)
    have = {t.name: k for k, t in enumerate(d.textures)}
    added, out = [], []
    width = len(d.skin[0]) if d.skin else 0
    choices = [("keep", "Keep the file's skin table",
             "The file's skin families and texture names are written as it has them, and the "
             "scene's edits to either are not")]
    if rows and len(rows[0]) > width:
        ask("skin_table_too_wide", None,
            "the armature's skin table has %d texture positions and the file has %d, so its "
            "families do not fit this file" % (len(rows[0]), width), choices)
        return None
    for f, row in enumerate(rows):
        new = []
        for r, idx in enumerate(row):
            if 0 <= idx < nfile:
                if idx >= len(d.textures):
                    ask("skin_cell_past_file_textures", None,
                        "skin family %d draws the file's texture %d at position %d, and the "
                        "file has %d textures" % (f, idx, r, len(d.textures)), choices)
                    return None
                new.append(idx)
                continue
            name = names[idx] if 0 <= idx < len(names) else ""
            if not name:
                own = d.skin[f][r] if f < len(d.skin) else d.skin[0][r]
                ask("skin_cell_names_no_material", "%d/%d" % (f, r),
                    "skin family %d names no material at position %d" % (f, r),
                    [("file", "Write the file's texture at that position",
                      "Position %d of family %d draws the texture %r, as the file's %s does, "
                      "and the rest of the table as the scene has it"
                      % (r, f, d.textures[own].name if own < len(d.textures) else "",
                         "family %d" % f if f < len(d.skin) else "family 0"))])
                new.append(own)
                continue
            if name not in have:
                have[name] = build_mod.add_texture(d, name)
                added.append(name)
            new.append(have[name])
        out.append(new + list(d.skin[0][len(new):]))
    return out, added


def skin_renames(d, arm_obj, reached, is_copy=False):
    """{record: name} for the records no slot reaches now that a slot renamed while another
    family was showing.

    `vtmb.set_skin_family` copies each shown slot's name into `vtmb_skin_materials` before
    it switches, and `vtmb_skin_was` keeps what the file called each record. A record
    whose file name is no longer the donor's is another file's and is left alone, unless the
    donor is a copy of the scene's own file (`is_own_copy`).
    """
    _rows, names, nfile = skin_table(arm_obj)
    if is_copy:
        return {k: names[k] for k in range(min(nfile, len(names), len(d.textures)))
                if k not in reached and names[k] and names[k] != d.textures[k].name}
    was = [str(x) for x in arm_obj.get("vtmb_skin_was") or ()]
    out = {}
    for k in range(min(nfile, len(was), len(names), len(d.textures))):
        if k in reached or not names[k] or names[k] == was[k]:
            continue
        if d.textures[k].name == was[k]:
            out[k] = names[k]
    return out


def scratch_skin_rows(d, arm_obj, mesh_objs):
    """The armature's skin families laid over a no-donor file, whose one row the scratch
    writer built as identity. Returns how many families the file then carries.

    Each column of that row is a texture named after a slot's material, and the slot's
    `vtmb_skinrefs` stamp says which position of the armature's table it shows. The
    family on screen is the identity row itself; another family's record there is found
    by name or added with no skinref. A column no stamped slot shows, or one the families
    agree on, draws the same record in every family. A material showing two positions the
    families paint differently asks whether to write the family on screen alone.
    """
    rows, names, _nfile = skin_table(arm_obj)
    if len(rows) < 2 or not d.skin:
        return len(d.skin)
    fam = int(arm_obj.get("vtmb_skin_family") or 0)
    if not 0 <= fam < len(rows):
        ask("skin_family_outside_skin_table", None,
            "the armature's skin family is %d, but its skin table holds %d"
            % (fam, len(rows)),
            [("one_family", "Write only the skin family on screen",
              "The file carries one skin family, made from the materials the slots show, "
              "and the armature's %d are not written. The armature keeps its table, so "
              "setting the family and exporting again writes them all" % len(rows))])
        return len(d.skin)
    have = {t.name: k for k, t in enumerate(d.textures)}
    col_ref, one_family = {}, False
    for obj in mesh_objs:
        if is_of_other_import(obj, arm_obj):
            continue
        refs = [int(x) for x in obj.get("vtmb_skinrefs") or ()]
        moves = slot_moves(obj)[0]
        mats = obj.data.materials
        for slot, r in enumerate(refs):
            at = slot if moves is None else moves.get(slot)
            if at is None or not 0 <= at < len(mats) or mats[at] is None:
                continue
            t = have.get(mats[at].name)
            if t is None or not 0 <= r < len(rows[0]):
                continue
            was = col_ref.setdefault(t, r)
            if was != r and any(row[was] != row[r] for row in rows):
                ask("material_shows_two_skin_positions", mats[at].name,
                    "material %r shows skin positions %d and %d, which the other skin "
                    "families paint differently" % (mats[at].name, was, r),
                    [("one_family", "Write only the skin family on screen",
                      "The file carries one skin family, family %d, which the scene shows, "
                      "and the other %d are not written" % (fam, len(rows) - 1))])
                one_family = True
    if one_family:
        return len(d.skin)
    width = len(d.skin[0])
    out = []
    for f, row in enumerate(rows):
        new = []
        for t in range(width):
            r = col_ref.get(t)
            name = names[row[r]] if r is not None and 0 <= row[r] < len(names) else ""
            if f == fam or not name:
                new.append(d.skin[0][t])
                continue
            if name not in have:
                have[name] = build_mod.add_texture(d, name)
            new.append(have[name])
        out.append(new)
    d.skin = out
    return len(out)


def skin_family(m, arm_obj):
    """Which row of the skin table the scene's material slots are showing, or None where the
    user kept the file's material names and skin table.

    Out of range is asked about, not clamped: the engine clamps to row 0 silently, and a
    rename read back through the wrong row renames every mstudiotexture_t in the file.
    """
    fam = int(arm_obj.get("vtmb_skin_family") or 0)
    if skin_edited(arm_obj):
        n = len(skin_table(arm_obj)[0])
        text = "the armature's skin family is %d, but its skin table holds %d" % (fam, n)
    elif m.skins:
        n = len(m.skins)
        text = ("the armature's skin family is %d, but %s carries %d"
                % (fam, os.path.basename(m.path), n))
    else:
        return fam
    if 0 <= fam < n:
        return fam
    ask("skin_family_outside_skin_table", None, text,
        [("keep", "Keep the file's material names and skin table",
          "No material slot renames a texture record and the file's skin families are "
          "written as it has them, and the rest is written as the scene has it")])
    return None


def slot_faces(me):
    """(x, y, z, face count) for each material slot of `me`, xyz its first face's centre;
    (0, 0, 0, 0) where no face uses it. A position and not an index, since deleting faces
    renumbers every later one."""
    idx = array.array("i", [0]) * len(me.polygons)
    me.polygons.foreach_get("material_index", idx)
    counts = collections.Counter(idx)
    out = []
    for j in range(len(me.materials)):
        if counts[j]:
            c = me.polygons[idx.index(j)].center
            out.append((c[0], c[1], c[2], float(counts[j])))
        else:
            out.append((0.0, 0.0, 0.0, 0.0))
    return out


def _unmoved_slot_faces(obj):
    """`slot_faces` of `obj`'s mesh at its mesh-local positions, which `placed` may have moved
    it from. `vtmb_slot_faces` holds mesh-local positions."""
    return _slot_faces_by_object.get(obj.as_pointer()) or slot_faces(obj.data)


def stamp_slots(obj, moves=None):
    """What each slot holds and which faces use it, which is what `slot_moves` reads.

    `moves` is `slot_moves`' map from before the slots were re-pointed: the stamp stays in
    the import's slot order, which `vtmb_skinrefs`, `vtmb_meshes` and `vtmb_eye_slots`
    are indexed by, so a reordered slot is stamped where it came from. A stamped slot no
    slot holds keeps its name and no faces.
    """
    me = obj.data
    names = [m.name if m else "" for m in me.materials]
    now = _unmoved_slot_faces(obj)
    if moves is None:
        obj["vtmb_slot_mats"] = names
        obj["vtmb_slot_faces"] = [x for pair in now for x in pair]
        return
    old = [str(x) for x in (obj.get("vtmb_slot_mats") or ())]
    at = [moves.get(k) for k in range(len(old))]
    obj["vtmb_slot_mats"] = [old[k] if j is None else names[j] for k, j in enumerate(at)]
    obj["vtmb_slot_faces"] = [x for j in at for x in ((0.0,) * 4 if j is None else now[j])]


def slot_moves(obj):
    """({slot the import stamped: the slot it is in now}, [names no slot holds any more]).

    A material slot index is the addon's only handle on which material speaks for which
    file mesh, and Blender renumbers slots on a reorder or a delete, so the stamped index
    names a different material afterwards and every texture record downstream is renamed
    to whatever moved into its place. 1686 of the corpus's 4567 models carry two or more
    slots, so that is 38% of it. `obj["vtmb_slot_mats"]` is what the import put in each
    slot, and finding a stamped name at another index is what says the slots moved.

    A name no slot holds is read two ways, and the slot count is what separates them.
    Blender appends an added slot, so the count only falls when a slot was deleted: while
    it holds or grows, an absent name is a rename and the slots no stamped name claimed
    are what it was renamed to, its own index first and the rest in index order -- one
    rename alone is exact, and with no reorder every rename is. Once the count has fallen,
    a deletion and a rename are the same evidence and neither is guessed at, so the
    unmatched names are reported and a rename made in the same edit is lost with them.

    Names come second. Blender's Move up/down takes a slot's faces with it, and a material
    put into a slot moves none, so names alone read two slots given each other's materials
    as a reorder (BUGS 179). `obj["vtmb_slot_faces"]` holds each slot's first face's centre
    and face count, and the one slot now matching both is that slot. A slot with no face, a
    file mesh whose triangles all sit in a lower LOD, any slot an edit has given or taken
    faces or whose first face it moved, and slots stamped alike, go by name. Two meshes over
    one surface stamp alike (`panel_cloth.mdl`'s two sides), and once an edit takes faces
    from one, both stamps match the other alone (BUGS 181).

    None rather than a map where the object carries no stamp -- a `.blend` saved before
    2026-09-09 -- since the index is then all there is and reading every slot as deleted
    would be worse than the defect.
    """
    stamp = [str(x) for x in (obj.get("vtmb_slot_mats") or ())]
    if not stamp:
        return None, []
    mats = obj.data.materials
    out = {}
    faces = [float(x) for x in (obj.get("vtmb_slot_faces") or ())]
    if len(faces) == 4 * len(stamp):
        keys = [tuple(faces[4 * slot:4 * slot + 4]) for slot in range(len(stamp))]
        at = {}
        for j, key in enumerate(_unmoved_slot_faces(obj)):
            if key[3]:
                at.setdefault(key, []).append(j)
        for slot, key in enumerate(keys):
            if key[3] and keys.count(key) == 1 and len(at.get(key, ())) == 1:
                out[slot] = at[key][0]
    # One slot per stamped slot, and a slot still holding its own stamped name keeps it:
    # a family drawing one material at two positions stamps the name twice.
    taken = set(out.values())
    for slot, name in enumerate(stamp):
        if (slot not in out and slot not in taken and slot < len(mats)
                and mats[slot] is not None and mats[slot].name == name):
            out[slot] = slot
            taken.add(slot)
    here = {}
    for j, mm in enumerate(mats):
        if mm is not None and j not in taken:
            here.setdefault(mm.name, []).append(j)
    for slot, name in enumerate(stamp):
        if slot not in out:
            out[slot] = here[name].pop(0) if here.get(name) else None
    left = [slot for slot in sorted(out) if out[slot] is None]
    idle = [j for j in range(len(mats))
            if mats[j] is not None and j not in set(out.values())]
    gone = []
    if len(mats) < len(stamp):
        gone = [stamp[slot] for slot in left]
    else:
        for slot in left:
            if slot in idle:
                idle.remove(slot)
                out[slot] = slot
        for slot in left:
            if out[slot] is not None:
                continue
            if idle:
                out[slot] = idle.pop(0)
            else:
                gone.append(stamp[slot])
    return out, gone


def slot_of(stash, moves, j):
    """The slot file mesh `j` speaks through now, or None if there is no longer one."""
    if j >= len(stash):
        return None
    slot = int(stash[j][0])
    if moves is None:
        return slot
    return moves.get(slot)


def read_materials(m, source, family=0, rows=None):
    """({file texture index: name}, slots reordered, [slots deleted]).

    `rows` is the skin table the slots show where the scene edited it, else the file's.

    `obj["vtmb_meshes"]` records which slot each file mesh landed in, and it is the only
    thing that maps a material back: Blender's per-face slot cannot speak for a mesh whose
    triangles all sit in a lower LOD, and nothing stops two meshes sharing one material --
    though 0 of the corpus's 4567 models do. That index is resolved through `slot_moves`
    rather than used directly.

    A deleted slot leaves the file's own name standing, because every mesh names an
    `mstudiotexture_t` and there is no way to spell "no material" in the format.
    """
    out, moved, gone, refs_with_file_name = {}, 0, [], set()
    for (bi, mi), obj in sorted(mesh_objects(m, source).items()):
        stash = obj.get("vtmb_meshes")
        if not stash:
            continue
        mats = obj.data.materials
        moves, missing = slot_moves(obj)
        gone.extend(missing)
        for j, mesh in enumerate(m.bodyparts[bi].models[mi].meshes):
            if j >= len(stash):
                break
            slot = slot_of(stash, moves, j)
            if slot is None or not 0 <= slot < len(mats) or mats[slot] is None:
                continue
            if slot != int(stash[j][0]):
                moved += 1
            ref = mesh.material
            table = m.skins if rows is None else rows
            row = table[family] if 0 <= family < len(table) else None
            if row and 0 <= ref < len(row):
                ref = row[ref]
            name = mats[slot].name
            if ref in refs_with_file_name:
                continue
            if out.get(ref, name) != name:
                ask("texture_named_twice", str(ref),
                    "texture %d is named both %r and %r by the scene's materials"
                    % (ref, out[ref], name),
                    [("keep", "Keep the file's name",
                      "Texture %d keeps the name the file gives it, and neither name is "
                      "written" % ref)])
                del out[ref]
                refs_with_file_name.add(ref)
                continue
            out[ref] = name
    return out, moved, gone


def names_maybe_renamed(m, source):
    """The materials of deleted slots whose mesh has a slot that is none of the import's."""
    out = set()
    for obj in mesh_objects(m, source).values():
        if not obj.get("vtmb_meshes"):
            continue
        moves, missing = slot_moves(obj)
        if any(mat is not None and at not in (moves or {}).values()
               for at, mat in enumerate(obj.data.materials)):
            out.update(missing)
    return out


def new_materials(m, source, kept=()):
    """Blender material slot names on this file's meshes that no file mesh maps to, less
    those of the models in `kept`, which are written with the file's mesh.

    `obj["vtmb_meshes"]` records the slot each file mesh landed in, so a slot outside that
    set is one the scene added. Whether anything then references the record is a separate
    question and not one this has to answer: 648 shipped models carry an
    `mstudiotexture_t` no strip group reaches, so an unused record is legal.

    An appended object's meshes are the slots a face is on, so it has none to add.
    """
    out, seen = [], set()
    for key, obj in sorted(mesh_objects(m, source).items()):
        stash = obj.get("vtmb_meshes")
        if not stash or key in kept or obj.get("vtmb_appended"):
            continue
        # Resolved the same way `read_materials` resolves it, or a reorder makes every
        # slot look like one the scene added and the export appends the whole set again.
        moves = slot_moves(obj)[0]
        used = {slot_of(stash, moves, j) for j in range(len(stash))}
        for slot, mat in enumerate(obj.data.materials):
            if mat is None or slot in used or mat.name in seen:
                continue
            seen.add(mat.name)
            out.append(mat.name)
    return out


# The 32-chain limit and why it is hardware rather than a declared bound are on
# mdl_build.SPRING_MASK_BITS, which is the one definition of it.
SPRING_MASK_BITS = build_mod.SPRING_MASK_BITS

# (record offset, the pose bone key, what mdl_build.SPRING_DEFAULTS calls it). The retune
# loop and the panel's Add button both read this, so the five live in one place.
SPRING_KEYS = ((0x08, "vtmb_spring_unk08", "unk08"),
               (0x0c, "vtmb_spring_gravity", "gravity"),
               (0x10, "vtmb_spring_damping", "damping"),
               (0x14, "vtmb_spring_exp", "springexp"),
               (0x18, "vtmb_spring_maxangle", "maxangledeg"))


# Every key a chain puts on its pose bone. `vtmb_spring_index` is the ordinal the import
# stamped and `vtmb_spring_new` is what the panel writes for a chain the scene authored;
# `vtmb_spring_removed` is the tombstone that says drop the record -- deleting the keys
# cannot, an unclaimed record being carried verbatim.
SPRING_ALL = ("vtmb_spring_index", "vtmb_spring_new", "vtmb_spring_removed",
              "vtmb_spring_end", "vtmb_spring_end_stamp",
              "vtmb_spring_disabled") + tuple(k for _a, k, _f in SPRING_KEYS)


class SpringChain(object):
    """The `SPRING_ALL` keys of one spring bone chain on the pose bone it starts at. A bone's
    first chain has them as they are and its nth has `_n` after each."""

    def __init__(self, bone, nth=1):
        self.bone, self.nth, self.name = bone, nth, bone.name
        self.text = repr(bone.name) + ("" if nth == 1 else " (chain %d on that bone)" % nth)

    def key(self, key):
        return key if self.nth == 1 else "%s_%d" % (key, self.nth)

    def path(self, key):
        return '["%s"]' % self.key(key)

    def get(self, key, default=None):
        return self.bone.get(self.key(key), default)

    def __contains__(self, key):
        return self.key(key) in self.bone

    def __getitem__(self, key):
        return self.bone[self.key(key)]

    def __setitem__(self, key, value):
        self.bone[self.key(key)] = value

    def __delitem__(self, key):
        del self.bone[self.key(key)]

    def is_present(self):
        return (self.get("vtmb_spring_index") is not None
                or self.get("vtmb_spring_gravity") is not None)

    def clear(self):
        for key in SPRING_ALL:
            if key in self:
                del self[key]


def spring_record_keys(m, s):
    """{key: value} an import stamps for the spring bone chain record `s` of `m`."""
    end = m.bones[s.endbone].name if 0 <= s.endbone < len(m.bones) else ""
    out = {"vtmb_spring_index": s.index, "vtmb_spring_end": end,
           "vtmb_spring_disabled": bool(s.disabled)}
    if end:
        out["vtmb_spring_end_stamp"] = [end, end]
    out.update((key, getattr(s, field)) for _at, key, field in SPRING_KEYS)
    return out


def bone_spring_chains(pb):
    """The spring bone chains a pose bone holds, as `SpringChain`s."""
    nths = {1}
    for key in pb.keys():
        hit = re.match(r"vtmb_spring_[a-z0-9]+_(\d+)$", key)
        if hit:
            nths.add(int(hit.group(1)))
    return [c for c in (SpringChain(pb, nth) for nth in sorted(nths)) if c.is_present()]


def spring_defaults():
    """{the pose bone key: the value a new chain starts at}, the corpus's own per field."""
    was = dict(build_mod.SPRING_DEFAULTS)
    return dict((key, was[field]) for _at, key, field in SPRING_KEYS)


def spring_start(k, have, off):
    """The `mstudiospringbone_t.bone` a chain takes when the scene switches it off or on.

    A negative field means three things at once and only the first is an encoding. The start
    bone is `-1 - bone`, read off SpringBoneChain_Construct (`client.dll 0x100ac115`);
    `CBaseAnimating::SetModel` switches the chain off through the mask above; and
    `CBaseAnimating::LookupPhysicsChain` (`vampire.dll 0x10097980`) compares the RAW field at
    `0x10097a5f` against a `LookupBone` result, which is never negative. That lookup is the one
    route from a bone name to the ordinal `TurnOnPhysicsChain` takes -- it is what animation
    events 2070 and 2071 resolve -- so a record written in the negative form can never be found
    and nothing in the game turns the chain back on. 0 of 600 shipped records use it.
    """
    start = have if have >= 0 else -1 - have
    if not off:
        return start
    if k >= SPRING_MASK_BITS:
        _ask_to_switch_spring_on(k)
        return start
    return -1 - start


def spring_endbone(k, start, end, m, have):
    """The `mstudiospringbone_t.endbone` a named end bone resolves to, or None where the user
    kept `have`, the file's. A deleted end bone offers the nearest bone left above it too,
    where that lies below the start.

    -1 is the sentinel and the only value 600 of 600 shipped records carry: the chain
    descends first-child from its start bone, `client.dll 0x100ac243`. A name takes the
    other branch, `0x100ac1dd`, which scans candidate bone indices from `numbones - 1`
    downward and appends one whenever it equals the current tail's parent, ending at
    `candidate < startbone` with no test that the start bone was ever reached. So the walk
    succeeds exactly when the start bone is the end bone or an ancestor of it, and on
    anything else the engine builds a chain the start bone is not in -- silently. That is
    refused here rather than written.
    """
    for b in m.bones:
        if b.name == end:
            j = b.index
            break
    else:
        gone = getattr(m, "gone", {})
        was = getattr(m, "deleted_names", {}).get(end, end)
        choices, near = _keep_spring_end_choices(m, have), was
        while near in gone:
            near = gone[near]
        j = next((b.index for b in m.bones if b.name == near), start)
        if j != start and _is_at_or_below(m, j, start):
            choices.append(("nearest", "End the chain at %r" % near,
                            "The chain is written ending at %r, the nearest bone left above "
                            "the deleted %r" % (near, end)))
        got = ask("spring_end_bone_not_in_file", str(k),
                  "spring bone chain %d ends at %r, %s.%s Empty means the chain runs to the leaf"
                  % (k, end, "which was deleted in the scene" if was in gone
                     else "which the file has no bone called",
                     "" if was in gone else renamed_and_deleted_text(m)), choices)
        return j if got == "nearest" else None
    if not _is_at_or_below(m, j, start):
        ask("spring_end_bone_not_below_start", str(k),
            "spring bone chain %d starts at %r and ends at %r, which is not below it. The "
            "engine walks up from the end bone and stops at the start bone's index, so "
            "the chain it builds would not contain %r"
            % (k, m.bones[start].name, end, m.bones[start].name),
            _keep_spring_end_choices(m, have))
        return None
    return j


def _is_at_or_below(m, bone, start):
    steps = 0
    while bone >= 0 and bone != start and steps <= len(m.bones):
        bone = m.bones[bone].parent
        steps += 1
    return bone == start


def _keep_spring_end_choices(m, have):
    if have < 0:
        return [("keep", "Run the chain to the leaf",
                 "The chain is written with no end bone, as with Ends at left empty, so it "
                 "runs from its start bone's first child to the leaf")]
    return [("keep", "Keep the file's end bone %r" % m.bones[have].name,
             "The chain keeps the end bone the file gives it")]


def spring_chains(arm_obj):
    """(claimed {ordinal: `SpringChain`}, [chains to append], {ordinal: chain to drop}).

    A chain carrying `vtmb_spring_index` claims that record; `vtmb_spring_new`, which
    the Add operator writes and the restamp clears, is a chain the scene authored and is
    appended.

    Both markers are positive and neither is the absence of the other, because absence is
    already spoken for twice over. A deleted stamp is exactly what a record no pose bone
    claims looks like -- a scene imported when the addon read one chain per bone has one
    for 4 of the 4445 shipped files -- and that record is carried verbatim, so a bone
    left holding the fields without a stamp is not an addition. A removal is a tombstone,
    `vtmb_spring_removed`, for the same reason.
    """
    claimed, add, drop = {}, [], {}
    for chain in (c for pb in arm_obj.pose.bones for c in bone_spring_chains(pb)):
        k = chain.get("vtmb_spring_index")
        if k is None:
            if chain.get("vtmb_spring_new"):
                add.append(chain)
            continue
        k = int(k)
        if k in claimed or k in drop:
            continue
        if chain.get("vtmb_spring_removed"):
            drop[k] = chain
        else:
            claimed[k] = chain
    return claimed, add, drop


def spring_start_bone(rec):
    """The index of the bone a chain's record starts at, which is -1 - index where it is off."""
    v = struct.unpack_from("<i", rec.raw, 0x00)[0]
    return v if v >= 0 else -1 - v


def _num_equal_spring_values(chain, rec):
    """How many of the five floats and the off switch the chain and the record agree on."""
    is_off = struct.unpack_from("<i", rec.raw, 0x00)[0] < 0
    return (bool(chain.get("vtmb_spring_disabled")) == is_off) + sum(
        chain.get(key) is not None
        and struct.pack("<f", float(chain.get(key))) == bytes(rec.raw[at:at + 4])
        for at, key, _field in SPRING_KEYS)


def spring_chains_in_file(d, m, arm_obj):
    """`spring_chains` by the ordinals of `d`, the donor's, with the chains it lacks to append.

    The scene's ordinals are another file's where `d` is a copy that an export wrote without a
    removed chain or without a donor, and after Ctrl+Z of an export in place. So a chain's
    record is one that starts at its bone. The ordinals decide where all of the bone's are
    there, unless `d` is a copy, and else the values do.
    """
    is_copy = is_own_copy(m)
    is_own = is_copy or same_file(m.path, arm_obj.get("vtmb_source"))
    starts, claimed, add, drop = {}, {}, [], {}
    for k, r in enumerate(d.springbones):
        starts.setdefault(spring_start_bone(r), []).append(k)
    in_file = {v: k for k, v in bone_map(m, arm_obj).items()}
    index = {b.name: b.index for b in m.bones}
    for pb in arm_obj.pose.bones:
        file_bone = index.get(in_file.get(pb.name))
        left, found = list(starts.get(file_bone, ())), {}
        chains = [c for c in bone_spring_chains(pb)
                  if c.get("vtmb_spring_index") is not None or c.get("vtmb_spring_new")]
        stamps = {c.nth: int(c.get("vtmb_spring_index")) for c in chains
                  if c.get("vtmb_spring_index") is not None}
        if not is_copy and len(set(stamps.values()) & set(left)) == len(stamps):
            found = dict(stamps)
            left = [k for k in left if k not in stamps.values()]
        rest = [c for c in chains if c.nth not in found]
        lacks_some = len(rest) > len(left)
        pairs = sorted((lacks_some and bool(c.get("vtmb_spring_removed")),
                        -_num_equal_spring_values(c, d.springbones[k]), c.nth, k)
                       for c in rest for k in left)
        for _is_removed, minus_equal, nth, k in pairs:
            # A chain made since the import is in the armature's own file only after Ctrl+Z.
            is_same = is_copy or nth in stamps or -minus_equal == 1 + len(SPRING_KEYS)
            if nth not in found and k not in found.values() and is_same:
                found[nth] = k
        for c in chains:
            if c.get("vtmb_spring_removed"):
                if c.nth in found:
                    drop[found[c.nth]] = c
            elif c.nth in found:
                claimed[found[c.nth]] = c
            elif c.nth not in stamps or is_own and file_bone is not None:
                add.append(c)
    return claimed, add, drop


def apply_springbones(d, m, arm_obj):
    """What the scene does to the spring bone chains, as a dict.

    `spring_chains_in_file` matches them to the records.

    A record whose ordinal no pose bone claims is carried verbatim and named in
    `unclaimed` as `(ordinal, start bone name)`: its bone was deleted and kept in the file,
    or the scene was imported when the addon read one chain per bone.

    Dropped first, appended second, retuned last, so every ordinal a mask limit or a report
    names is the one this export is writing and not the one it read. `stamps`,
    {(bone, nth chain on it): ordinal}, is what each surviving chain should carry
    afterwards, which the operator writes back when the file it wrote is the one the scene
    reads: a removal shifts every later ordinal, so a second export off the stamps this one
    read would drop the wrong record.

    Comparison is against the packed float32, not the Python float, so a value the user
    never touched cannot rewrite the bytes it came from.
    """
    claimed, add, drop = spring_chains_in_file(d, m, arm_obj)
    out = {"changed": 0, "ends": 0, "switched": 0, "unclaimed": [],
           "added": [], "removed": [], "stamps": {}, "gone": [], "over_mask": 0,
           "end_renamed": []}

    def name_of(i):
        return m.bones[i].name if 0 <= i < len(m.bones) else "bone %d" % i

    had = len(d.springbones)
    for k in sorted(drop, reverse=True):
        r = build_mod.remove_springbone(d, k)
        out["removed"].append((k, name_of(spring_start_bone(r))))
        out["gone"].append((drop[k].name, drop[k].nth))
    out["removed"].reverse()
    out["gone"].reverse()
    renum = dict((k, k - sum(1 for g in drop if g < k))
                 for k in range(had) if k not in drop)
    claimed = dict((renum[k], chain) for k, chain in claimed.items() if k in renum)

    bmap = bone_map(m, arm_obj)
    file_names = {v: k for k, v in bmap.items()}
    imported, stamped = imported_bone_names(m, arm_obj), stamped_bones_in_file(m, arm_obj)
    for chain in add:
        for b in m.bones:
            if b.name == file_names.get(chain.name, chain.name):
                bi = b.index
                break
        else:
            raise build_mod.Refused(
                "a spring bone chain is authored on %r, which the file has no bone called"
                % chain.name)
        off = bool(chain.get("vtmb_spring_disabled"))
        if off and len(d.springbones) >= build_mod.SPRING_MASK_BITS:
            _ask_to_switch_spring_on(len(d.springbones))
            off = False
        k = build_mod.add_springbone(d, bi, disabled=off)
        out["added"].append((k, chain.name))
        claimed[k] = chain
        if k >= build_mod.SPRING_MASK_BITS:
            out["over_mask"] += 1

    for k, r in enumerate(d.springbones):
        chain = claimed.get(k)
        if chain is None:
            out["unclaimed"].append((k, name_of(spring_start_bone(r))))
            continue
        out["stamps"][chain.name, chain.nth] = k
        have0 = struct.unpack_from("<i", r.raw, 0x00)[0]
        off = chain.get("vtmb_spring_disabled")
        # Absent is the scene never having said, the rule +0x04 and the five floats follow.
        want0 = have0 if off is None else spring_start(k, have0, off)
        if have0 != want0:
            struct.pack_into("<i", r.raw, 0x00, want0)
            out["changed"] += 1
            out["switched"] += 1
        have = struct.unpack_from("<i", r.raw, 0x04)[0]
        end = chain.get("vtmb_spring_end")
        if end is None:
            # The scene never said, which is what a .blend predating the property and a
            # deleted key both look like. Carry the file's own, the rule the five floats
            # below already follow -- writing -1 here would repoint the chain at the leaf.
            want = have
        elif end:
            # `m.bones` keeps the file's names, so the end resolves through `bone_map`.
            eb, was = stashed_bone(arm_obj, str(end), chain.get("vtmb_spring_end_stamp"),
                                   imported[m.bones[have].name]
                                   if 0 <= have < len(m.bones) else None)
            fname = (stamped.get(was, was) if eb is None
                     else file_names.get(eb.name, eb.name))
            if eb is not None and eb.name != end:
                out["end_renamed"].append((k, str(end), eb.name))
            # +0x00 carries the start bone as -1-bone when the chain starts disabled, and
            # want0 is the form this export is writing rather than the one it read.
            want = spring_endbone(k, want0 if want0 >= 0 else -1 - want0, fname, m, have)
            if want is None:
                want = have
            else:
                out["ends"] += 1
        else:
            want = -1
        if have != want:
            struct.pack_into("<i", r.raw, 0x04, want)
            out["changed"] += 1
        for at, key, _field in SPRING_KEYS:
            v = chain.get(key)
            if v is None:
                continue
            packed = struct.pack("<f", float(v))
            if bytes(r.raw[at:at + 4]) != packed:
                r.raw[at:at + 4] = packed
                out["changed"] += 1
    return out


# An accessory matrix survives Blender as the object's loc/rot/scale, so reading one back
# is a decomposition and not a copy. Measured over both check donors, the worst deviation
# is 1.325e-08 on an attachment matrix and 1.666e-06 on a box half-extent, which is a
# sqrt of float32 sums -- so the bound is relative, at 18x the worst seen.
ACC_EPS = 1e-6


def _same(a, b):
    return abs(a - b) <= ACC_EPS * max(1.0, abs(a), abs(b))


def accessory_objects(arm_obj, kept_stray_empties=()):
    """(attachment empties, {set ordinal: [box empties]}, {set ordinal: set name}).

    Grouped by the stamped ordinal and not by the hierarchy: an empty carries one parent
    and that parent is the bone, so a set cannot also be an object parent.  A record the
    scene added carries no ordinal and sorts last, which is where `emit` appends it.
    `kept_stray_empties` count as the armature's.
    """
    attach, boxes, names = [], {}, {}
    for obj in list(arm_obj.children_recursive) + list(kept_stray_empties):
        if obj.get("vtmb_attachment") is not None:
            attach.append(obj)
        elif obj.get("vtmb_hitbox_group") is not None:
            boxes.setdefault(int(obj.get("vtmb_hitboxset_index") or 0), []).append(obj)
        elif obj.get("vtmb_hitboxset") is not None:
            names[int(obj.get("vtmb_hitboxset_index") or 0)] = str(obj["vtmb_hitboxset"])
    big = 1 << 30
    attach.sort(key=lambda o: (int(o.get("vtmb_attachment_index", big)), o.name))
    for k in boxes:
        boxes[k].sort(key=lambda o: (int(o.get("vtmb_hitbox_index", big)), o.name))
    return attach, boxes, names


def eyeball_objects(arm_obj, renamed=None):
    """The eyeball empties under one armature, in the order the file will carry them.

    Keyed on `vtmb_eyeball_model` because an eyeball belongs to one mstudiomodel_t and the
    scene has no other way to say which; an empty the scene added carries no model name and
    lands on the first model the export writes. `renamed` is `resolve_eyeball_models`'.
    """
    out = {}
    for obj in arm_obj.children_recursive:
        if obj.get("vtmb_eyeball") is None:
            continue
        model = (renamed or {}).get(obj.name)
        if model is None:
            model = str(obj.get("vtmb_eyeball_model") or "")
        out.setdefault(model, []).append(obj)
    big = 1 << 30
    for k in out:
        out[k].sort(key=lambda o: (int(o.get("vtmb_eyeball", big)), o.name))
    return out


def stray_eyeballs(m, arm_obj):
    """Eyeball empties of this file's models, in the armature's scene, under no armature.

    Clear Parent (Alt+P) takes an empty out of `eyeball_objects`, which would read it as
    deleted; nothing then says which bone it moves with.
    """
    models = {mo.name for bp in m.bodyparts for mo in bp.models}
    scenes = set(arm_obj.users_scene)
    out = []
    for obj in bpy.data.objects:
        if (obj.get("vtmb_eyeball") is None
                or str(obj.get("vtmb_eyeball_model") or "") not in models
                or not scenes & set(obj.users_scene)):
            continue
        up = obj.parent
        while up is not None and up.type != "ARMATURE":
            up = up.parent
        if up is None and not is_of_other_import(obj, arm_obj):
            out.append(obj.name)
    return sorted(out)


def _renamed_model(m, name):
    """The one model of `m` whose object still names it `name`, else None. An in-place export
    by an older addon version left the object of a renamed model so, and a copy written under
    another name does."""
    digest, is_copy = mdl_digest(m.d), is_own_copy(m)
    got = [m.bodyparts[bi].models[mi].name
           for (bi, mi), obj in mesh_objects(m, m.path).items()
           if obj.get("vtmb_model") == name and (is_copy or obj.get(DIGEST_KEY) == digest)]
    return got[0] if len(got) == 1 else None


def _eyeball_empty_of_missing_model(m, eyes, i):
    """(the name of a model that is in neither the file nor the scene, the empty that is for
    its eyeball `i`), or None. `eyes` is `eyeball_objects`'."""
    models = {mo.name for bp in m.bodyparts for mo in bp.models}
    for name, objs in sorted(eyes.items()):
        if not name or name in models or bpy.data.objects.get(name[:-4]) is not None:
            continue
        for obj in objs:
            if int(obj["vtmb_eyeball"]) == i:
                return name, obj
    return None


def resolve_eyeball_models(m, arm_obj, objs, source):
    """{empty name: model} for each eyeball empty naming a model that neither `m` nor the
    appended `objs` write: `_renamed_model`'s, else the one of `objs` that came from it and
    draws the eye. Where several do, asks which. The same for an empty of a model of `m`
    whose object doesn't draw the eye any more, as after its faces were separated."""
    models = {mo.name for bp in m.bodyparts for mo in bp.models}
    written = {o.name + ".smd" for o in objs}
    owners = {}
    for (bi, mi), o in (mesh_objects(m, source) if objs else {}).items():
        owners.setdefault(m.bodyparts[bi].models[mi].name, []).append(o)
    out = {}
    for obj in arm_obj.children_recursive:
        i, name = obj.get("vtmb_eyeball"), str(obj.get("vtmb_eyeball_model") or "")
        if i is None or not name or name in written:
            continue
        if name in models:
            has = owners.get(name)
            if not has or any(_draws_eyeball(o, int(i)) for o in has):
                continue
        now = None if name in models else _renamed_model(m, name)
        if now is not None:
            out[obj.name] = now
            continue
        got = [o for o in objs
               if str(o.get("vtmb_model") or "") == name and _draws_eyeball(o, int(i))]
        if len(got) == 1:
            out[obj.name] = got[0].name + ".smd"
        elif got:
            names = [o.name for o in got]
            pick = ask("objects_draw_one_eyeball", obj.name,
                       "%r, eyeball %d of %r: %s each came from the eyeball's model and still "
                       "draw it, so nothing says which one the eyeball goes with. Choose one, "
                       "or delete the eye's faces from the others"
                       % (obj.name, int(i), name, listed(map(repr, names))),
                       [(n, "Attach it to %s" % n,
                         "Eyeball %r is written on %s's model, and the rest as the scene has it"
                         % (obj.name, n)) for n in names[:3]])
            out[obj.name] = pick + ".smd"
    return out


def _eyeball_slots(obj):
    """[(eyeball index, material slot)] for each `vtmb_eye_slots` entry of `obj` whose slot is
    still there."""
    moves = slot_moves(obj)[0]
    rows = [(int(i), int(slot) if moves is None else moves.get(int(slot)))
            for slot, i in obj.get("vtmb_eye_slots") or ()]
    return [(i, slot) for i, slot in rows
            if slot is not None and 0 <= slot < len(obj.data.materials)]


def _draws_eyeball(obj, i):
    """Whether a `vtmb_eye_slots` entry of `obj` names eyeball `i` on a slot with faces."""
    with_faces = {p.material_index for p in obj.data.polygons}
    return any(k == i and slot in with_faces for k, slot in _eyeball_slots(obj))


# On an eyeball empty, the material its eye mesh had at the import or the last export.
EYE_MESH_MATERIAL_KEY = "vtmb_eyeball_mesh_material"


def _has_faces_of_model(obj, slot, numbers):
    """Whether a face on `slot` has a vertex with one of the model numbers `numbers`, or with any
    where that is empty."""
    from . import blender_scratch as scratch_mod
    of_vertex = scratch_mod._point_ints(obj.data, MODEL_ATTR)
    return of_vertex is not None and any(
        of_vertex[vi] in numbers if numbers else of_vertex[vi]
        for p in obj.data.polygons if p.material_index == slot for vi in p.vertices)


def attach_joined_eyes(arm_obj, models, num_eyeballs=None):
    """Attaches each eyeball whose model draws it no more, as after its faces were joined to
    another object, to the one object with faces on its eye mesh's material: the empty gets an
    index of that object's model, and the object a `vtmb_eye_slots` entry. Asks where no vertex
    of these faces is one of the eyeball's model. `models` is {mesh object to write: its model's
    name}, `num_eyeballs` {model name: how many the donor has}."""
    eyes = [o for objs in eyeball_objects(arm_obj).values() for o in objs if o.library is None]
    if not eyes:
        return
    slots = {o: _eyeball_slots(o) for o in models}
    with_faces = {o: {p.material_index for p in o.data.polygons} for o in models}
    # An export without a donor leaves the vertices the numbers of the file before it.
    digests = (set() if WRITTEN_ANEW_KEY in arm_obj
               else {o.get(DIGEST_KEY) for o in models} - {None})
    in_file = [name for bp in arm_obj.get("vtmb_bodyparts") or () for name in bp["models"]]
    for eye in eyes:
        model, i = str(eye.get("vtmb_eyeball_model") or ""), int(eye["vtmb_eyeball"])
        own = [(o, slot) for o, name in models.items() if model in (name, o.get("vtmb_model"))
               for k, slot in slots[o] if k == i]
        drawn = [(o, slot) for o, slot in own if slot in with_faces[o]]
        mats = {o.data.materials[slot] for o, slot in drawn or own} - {None}
        if len(mats) == 1 and eye.get(EYE_MESH_MATERIAL_KEY) not in mats:
            eye[EYE_MESH_MATERIAL_KEY] = min(mats, key=lambda x: x.name)
        mat = eye.get(EYE_MESH_MATERIAL_KEY)
        if drawn or mat is None or not model:
            continue
        if not any(model in (name, o.get("vtmb_model")) for o, name in models.items()):
            # An export without a donor put the name it gave an object's model on the empty,
            # and the object has become that of a model of the file since, with its eye slots.
            taken = {(o.get("vtmb_eyeball_model"), int(o["vtmb_eyeball"])) for o in eyes}
            free = [(k, name) for o, name in models.items() for k, slot in slots[o]
                    if slot in with_faces[o] and o.data.materials[slot] == mat
                    and not taken & {(name, k), (o.get("vtmb_model"), k)}]
            if len(free) == 1:
                eye["vtmb_eyeball"], eye["vtmb_eyeball_model"] = free[0]
                continue
        found = [(o, slot) for o in models for slot, x in enumerate(o.data.materials)
                 if x == mat and slot in with_faces[o] and slot not in {s for _k, s in slots[o]}]
        numbers = {model_number(x, gi) for x in digests
                   for gi, name in enumerate(in_file) if name == model}
        joined = [x for x in found if _has_faces_of_model(*x, numbers)]
        if len(joined or found) != 1:
            continue
        (obj, slot), = joined or found
        if not joined and ask(
                "eye_material_on_other_object", eye.name,
                "no mesh of model %r draws eyeball %r any more. %s has faces of the material %r "
                "of its eye mesh, and nothing in the scene says that they came from that model. "
                "Choose whether they are the eye's mesh now"
                % (model, eye.name, obj.name, mat.name),
                [("draw", "Draw the eyeball with them",
                  "The eyeball is written on %s's model, with these faces as its eye mesh"
                  % obj.name),
                 ("ordinary", "Write them as an ordinary mesh",
                  "%s's mesh of material %r is written as a mesh that is no eye, and the eyeball "
                  "still has none" % (obj.name, mat.name))]) == "ordinary":
            continue
        names = {models[obj], obj.get("vtmb_model")}
        taken = [int(o["vtmb_eyeball"]) for o in eyes if o.get("vtmb_eyeball_model") in names]
        taken += [int(k) for o, name in models.items() if name in names
                  for _slot, k in o.get("vtmb_eye_slots") or ()]
        index = max([(num_eyeballs or {}).get(models[obj], 0) - 1, *taken], default=-1) + 1
        eye["vtmb_eyeball"], eye["vtmb_eyeball_model"] = index, models[obj]
        stamped, = _stamp_added_slots(obj, [(slot, None)])
        obj["vtmb_eye_slots"] = [
            *([int(s), int(k)] for s, k in obj.get("vtmb_eye_slots") or ()), [stamped, index]]
        slots[obj].append((index, slot))


def mark_added_eye_meshes(d, obj, bi, mi, new, at):
    """Each of `new`, `add_new_meshes`' for `obj`, on a slot that a `vtmb_eye_slots` entry names,
    marked as the mesh of that entry's eyeball. `at` is {eyeball index: its record's position}.
    Answers the positions."""
    eyeball_of, out = {slot: i for i, slot in _eyeball_slots(obj)}, set()
    for k, slot, *_rest in new:
        pos = at.get(eyeball_of.get(slot))
        if pos is not None:
            struct.pack_into("<2i", d.bodyparts[bi].kids[mi].kids[k].raw, 0x18, 1, pos)
            out.add(pos)
    return out


# The stamp each kind of accessory empty carries, and what the message calls it.
ACCESSORY_KEYS = (("vtmb_attachment", "attachment"), ("vtmb_hitbox_group", "hitbox"),
                  ("vtmb_hitboxset", "hitbox set"), ("vtmb_cloth_volume_model", "cloth volume"),
                  ("vtmb_phy_hull", "collision hull"))


def is_of_other_import(obj, arm_obj):
    """Whether an import made `obj` for another armature than `arm_obj`. False where either has
    no import id, as one made in Blender or by an older addon version."""
    from . import blender_import
    ids = obj.get(blender_import.IMPORT), arm_obj.get(blender_import.IMPORT)
    return None not in ids and ids[0] != ids[1]


def adopt_objects(arm_obj, meshes):
    """Every accessory under `arm_obj`, and each of `meshes`, those in the file written over the
    armature's own, given its import id, wherever they came from. A mesh left out of that file
    keeps its id, since its `vtmb_index` counts in the file of its own import."""
    from . import blender_import
    keys = [key for key, _kind in ACCESSORY_KEYS] + ["vtmb_eyeball"]
    meshes = {o for o in meshes if o.get("vtmb_index") is not None}
    for obj in arm_obj.children_recursive if arm_obj.get(blender_import.IMPORT) else ():
        if obj in meshes or any(obj.get(key) is not None for key in keys):
            if is_of_other_import(obj, arm_obj):
                for key in ("vtmb_skinrefs", "vtmb_phy_solid"):
                    obj.pop(key, None)
            obj[blender_import.IMPORT] = arm_obj[blender_import.IMPORT]


def stray_accessories(arm_obj, eyes=False):
    """[(kind, name)]: accessory empties in the armature's scene under no armature.

    Clear Parent (Alt+P) leaves the empty in the outliner and takes it out of what the
    export reads, which would write it as deleted. One left by another import's deleted armature
    is not listed (`is_of_other_import`).
    """
    keys = ACCESSORY_KEYS + ((("vtmb_eyeball", "eyeball"),) if eyes else ())
    scenes = set(arm_obj.users_scene)
    out = []
    for obj in bpy.data.objects:
        kind = next((k for key, k in keys if obj.get(key) is not None), None)
        if kind is None or not scenes & set(obj.users_scene):
            continue
        up = obj.parent
        while up is not None and up.type != "ARMATURE":
            up = up.parent
        if up is None and not is_of_other_import(obj, arm_obj):
            out.append((kind, obj.name))
    return sorted(out)


LEAVE_STRAY_OBJECTS_CHOICE = ("leave", "Leave them out",
                              "Each object named is written as deleted, and the rest as the "
                              "scene has it")


def stray_text(stray):
    kinds = collections.defaultdict(list)
    for kind, name in stray:
        kinds[kind].append(repr(name))
    said = listed("%s %s" % (kind if len(names) == 1 else kind + ("es" if kind[-1] == "x" else "s"),
                             listed(names)) for kind, names in kinds.items())
    one = len(stray) == 1
    it = "it" if one else "them"
    return ("%s %s under no armature, so the export would write %s as deleted. Parent %s "
            "back under the armature (Ctrl+P), or delete %s"
            % (said, "is" if one else "are", it, it, it))


def bone_space(obj):
    """An accessory empty's matrix in its bone's space, where the viewport draws it.

    Blender places a bone child at `bone.matrix_local @ Translation((0, length, 0)) @
    matrix_parent_inverse @ matrix_basis`. Ctrl+P > Bone puts the bone's own inverse in
    the parent inverse and the world matrix in `matrix_basis`, so the whole product is
    read. The import's parent inverse cancels the tail offset, and while it still does,
    `matrix_basis` is read alone: Edit Mode recomputes every bone's length, by up to 7.6e-06
    on andrei, and the product would carry that into every record. The recomputed length
    can also leave `_tail_inverse`'s bound, by 7.6e-05 on creation1_lower, so on a bone that
    `has_import_ends` the inverse is compared exactly with the length the import stashed.
    On a bone Blender deleted, `matrix_basis` alone, still in that bone's space
    (`record_space`).
    """
    arm_obj = obj.parent
    bone = (arm_obj.data.bones.get(obj.parent_bone)
            if arm_obj is not None and arm_obj.type == "ARMATURE"
            and obj.parent_type == "BONE" else None)
    if bone is None or _tail_inverse(obj.matrix_parent_inverse, bone.length):
        return obj.matrix_basis
    was = arm_obj.pose.bones[bone.name].get("vtmb_rest_length")
    if (was is not None and obj.matrix_parent_inverse[1][3] == -was
            and _tail_inverse(obj.matrix_parent_inverse, was)
            and has_import_ends(arm_obj, bone.name)):
        return obj.matrix_basis
    return (mathutils.Matrix.Translation((0.0, bone.length, 0.0))
            @ obj.matrix_parent_inverse @ obj.matrix_basis)


def _passed_to(m, bmap, name):
    """(the first bone above the removed file bone `name` that survives, the 3x4 from
    `name`'s rest space to its): `name` and the identity where nothing removed it, None for
    the bone where nothing above it survives."""
    gone, at = getattr(m, "gone", {}), mdl_mod.mat_identity()
    if name not in bmap:
        name = getattr(m, "deleted_names", {}).get(name, name)
    while name in gone and name not in bmap:
        at = mdl_mod.mat_mul(m.gone_rests[name], at)
        name = gone[name]
    return name, at


def _surviving_bones(m, arm_obj):
    """The file names of the bones a record can pass to: `bone_map`'s, or those the no-donor
    export writes, which appends every copy of a bone and so has nothing to ask."""
    names = getattr(m, "survivors", None)
    return bone_map(m, arm_obj) if names is None else names


def _deleted_parent(obj, m):
    """The file's name of the deleted bone `obj` is on, or None where its bone stands."""
    if obj.parent_type != "BONE" or obj.parent_bone in obj.parent.data.bones:
        return None
    return getattr(m, "deleted_names", {}).get(obj.parent_bone, obj.parent_bone)


def record_space(obj, m, scale):
    """`bone_space(obj)`, and for an empty on a bone this export removed, its matrix in the
    space of the bone its record passed to (`_passed_to`)."""
    local, bone = bone_space(obj), _deleted_parent(obj, m)
    if bone is None or bone not in getattr(m, "gone", {}):
        return local
    at = _passed_to(m, _surviving_bones(m, obj.parent), bone)[1]
    return mathutils.Matrix([r[:3] + [r[3] * scale] for r in at]
                            + [[0.0, 0.0, 0.0, 1.0]]) @ local


def _tail_inverse(inv, length):
    """Whether `inv` is `Translation((0, -length, 0))` up to 16 float32 steps of the length,
    the parent inverse `blender_import._bone_child` sets."""
    if any(inv[r][c] != (1.0 if r == c else 0.0) for r in range(4) for c in range(3)):
        return False
    return (inv[0][3] == 0.0 and inv[2][3] == 0.0 and inv[3][3] == 1.0
            and abs(inv[1][3] + length) <= max(length, 1.0) * 2.0 ** -19)


# Deleting one end of a capsule is itself refused, so the way out names both, and so is
# deleting an eyeball's empty while its eye's faces stay (decision 21).
_DELETE = {"cloth capsule end": "delete both of the capsule's ends",
           "eyeball": "delete it and the eye's faces, which removes the eyeball and its "
                      "mesh"}


def _file_record(obj, key, records):
    """The record in `records` an empty the import made came from, by its ordinal stamp
    `key`, or None."""
    k = obj.get(key)
    if records is None or k is None or not 0 <= int(k) < len(records):
        return None
    return records[int(k)]


def _record_ordinal(obj):
    """(stamp keys, ordinals) naming the file record an accessory empty the import made
    came from, or None."""
    if obj.get("vtmb_attachment") is not None:
        keys = ("vtmb_attachment_index",)
    elif obj.get("vtmb_hitbox_group") is not None:
        keys = ("vtmb_hitboxset_index", "vtmb_hitbox_index")
    elif obj.get("vtmb_hitboxset") is not None:
        keys = ("vtmb_hitboxset_index",)
    else:
        return None
    got = tuple(obj.get(k) for k in keys)
    return None if None in got else (keys, tuple(int(x) for x in got))


def _ask_about_empty(site, obj, text, can_keep_file_record, can_leave_out):
    choices = ([("keep", "Keep the file's record",
                 "%s is written as the file has it, and the rest as the scene has it"
                 % obj.name)] if can_keep_file_record else [])
    if can_leave_out:
        choices.append(("leave", "Leave it out",
                       "%s is left out of the file, as deleting it would, and the rest is "
                       "written as the scene has it" % obj.name))
    if not choices:
        raise build_mod.Refused(text)
    return ask(site, obj.name, text, choices)


def _accessory_bone(obj, m, arm_obj, bmap, what, can_keep_file_record=False,
                    can_leave_out=False):
    """The file bone index an accessory empty is mounted on, or the user's answer "keep" or
    "leave", which only `can_keep_file_record` and `can_leave_out` offer.

    An empty whose bone Blender deleted passes to the first ancestor the file keeps, which is
    where `remove_bone` already put the file's own record. One on a deleted bone the user
    kept in the file stays on that bone.
    """
    fix = ("Parent it to one of the model's bones (Ctrl+P > Bone, or Object properties > "
           "Relations), or %s" % _DELETE.get(what, "delete it"))
    want = obj.parent_bone if obj.parent_type == "BONE" else ""
    if not want:
        return _ask_about_empty("accessory_empty_unparented", obj,
                                "%s %r is not parented to a bone, so nothing says which bone "
                                "it moves with. %s" % (what, obj.name, fix),
                                can_keep_file_record, can_leave_out)
    bone = _deleted_parent(obj, m)
    for b in m.bones:
        if bmap.get(b.name) == want or (b.name == bone and b.name not in bmap
                                        and bone in getattr(m, "deleted_bones_kept", ())):
            return b.index
    if bone in getattr(m, "gone", {}):
        name = _passed_to(m, bmap, bone)[0]
        if name in bmap or name in getattr(m, "deleted_bones_kept", ()):
            return next(b.index for b in m.bones if b.name == name)
    return _ask_about_empty("accessory_bone_not_in_model", obj,
                            "%s %r is on bone %r, which is not one this model carries.%s %s"
                            % (what, obj.name, want, renamed_and_deleted_text(m), fix),
                            can_keep_file_record, can_leave_out)


def follow_deleted_bones(m, arm_obj, scale, bmap):
    """Each empty on a bone this export in place removed, parented to the bone that took its
    record (`_accessory_bone`) and standing where the record is, and the vertex groups of
    those bones (`follow_deleted_groups`). The next export finds no trace of the removed bone
    in the file. `bmap` is {file name: armature name} of the bones written."""
    dbs = arm_obj.data.bones
    for obj in arm_obj.children:
        if obj.type != "EMPTY" or obj.parent_type != "BONE" or obj.parent_bone in dbs:
            continue
        name = _passed_to(m, bmap, _deleted_parent(obj, m))[0]
        kept = name not in bmap
        if kept and (name == obj.parent_bone
                     or name not in getattr(m, "deleted_bones_kept", ())):
            continue
        at = record_space(obj, m, scale)
        if obj.get("vtmb_hitbox_group") is not None:
            lo, hi = hitbox_extent(obj, scale, m)
            at = (mathutils.Matrix.Translation([(a + b) * 0.5 * scale for a, b in zip(lo, hi)])
                  @ mathutils.Matrix.Diagonal(
                      [(b - a) * 0.5 * scale for a, b in zip(lo, hi)] + [1.0]))
        obj.parent_bone = name if kept else bmap[name]
        if not kept:
            obj.matrix_parent_inverse = mathutils.Matrix.Translation(
                (0.0, -dbs[bmap[name]].length, 0.0))
        obj.matrix_basis = at
    follow_deleted_groups(arm_obj, {
        name: bmap.get(left, left) for name, left in bones_left_for_deleted(m, bmap).items()
        if name not in dbs}, {*(b.name for b in dbs), *getattr(m, "deleted_bones_kept", ())})


def read_attachments(m, arm_obj, scale, file_records=None, kept_stray_empties=(), written=None):
    """[(name, type, bone, 12 floats)] out of the scene, in bone space (`bone_space`).

    `file_records` is the file's own list. An empty the user kept the file's record for,
    and each of `kept_stray_empties`, takes its record from there. `written`, a list, collects
    the empty of each record.
    """
    bmap = bone_map(m, arm_obj)
    out, written = [], [] if written is None else written
    for obj in accessory_objects(arm_obj, kept_stray_empties)[0]:
        rec = _file_record(obj, "vtmb_attachment_index", file_records)
        if obj in kept_stray_empties:
            if rec is not None:
                out.append(rec)
                written.append(obj)
            continue
        bi = _accessory_bone(obj, m, arm_obj, bmap, "attachment", rec is not None, True)
        if bi == "keep":
            out.append(rec)
            written.append(obj)
        if bi in ("keep", "leave"):
            continue
        local = record_space(obj, m, scale)
        row = tuple(local[r][c] / (scale if c == 3 else 1.0) for r in range(3) for c in range(4))
        # One added or removed attachment has the whole list written again, so the others
        # keep the file's numbers.
        if rec is not None and bi == rec[2] and _is_same_attachment(rec[3], row):
            row = rec[3]
        out.append((str(obj.get("vtmb_attachment") or obj.name),
                    int(obj.get("vtmb_attachment_type") or 0), bi, row))
        written.append(obj)
    return out


def hitbox_extent(obj, scale, m=None):
    """(bbmin, bbmax) in bone space off one box empty's own matrix, in the space of the bone
    its record passed to where the export of `m` removed the empty's (`_passed_to`).

    A CUBE empty draws -size to +size, so the box is the empty's own scale and translation
    and comes back without a bounding-box walk.  0 of the 14151 shipped boxes has a zero
    extent on any axis, so nothing here has to survive a degenerate one.  Shared by the
    donor path and `blender_scratch.scene_hitboxes`, so what a box empty means has one
    definition and a turn asks the same question on both.
    """
    local = bone_space(obj)
    mid = [local[r][3] / scale for r in range(3)]
    half = [local.col[c].to_3d().length / scale for c in range(3)]
    # The bone's axis each of the empty's lies on: a mirrored box, or one turned by a right
    # angle, is still a box along the bone's axes.
    axis = [max(range(3), key=lambda r: abs(local[r][c])) for c in range(3)]
    if sorted(axis) != [0, 1, 2]:
        axis = [0, 1, 2]
    # mstudiobbox_t is an AABB in bone space and carries no rotation, so a turned empty
    # would be written as its unturned self. 1e-3 is three orders above the 1e-6 the
    # identity round trip costs and far below any deliberate turn.
    turn = max(abs(abs(local[r][c]) / (half[c] * scale or 1.0) - (r == axis[c]))
               for c in range(3) for r in range(3))
    if turn <= 1e-3:
        half = [half[axis.index(r)] for r in range(3)]
    else:
        got = ask("hitbox_turned", obj.name,
                  "hitbox %r is turned out of its bone's axes, and the file holds no rotation "
                  "for a hitbox" % obj.name,
                  [("enclose", "Write the box that encloses it",
                    "%s is written as the box along its bone's axes that encloses the turned "
                    "one, which is larger than the box the scene shows, and the rest as the "
                    "scene has it" % obj.name),
                   ("unturned", "Write it unturned",
                    "%s is written at its size along its bone's axes, as if its rotation "
                    "were cleared, and the rest as the scene has it" % obj.name)])
        if got == "enclose":
            half = [sum(abs(local[r][c]) for c in range(3)) / scale for r in range(3)]
    lo, hi = (tuple(a - b for a, b in zip(mid, half)),
              tuple(a + b for a, b in zip(mid, half)))
    bone = _deleted_parent(obj, m)
    if bone is not None and bone in getattr(m, "gone", {}):
        return build_mod.box_in_space(
            _passed_to(m, _surviving_bones(m, obj.parent), bone)[1], lo, hi)
    return lo, hi


def read_hitboxsets(m, arm_obj, scale, file_sets=None, kept_stray_empties=(), written=None):
    """[(set name, [(bone, group, bbmin+bbmax)])] out of the scene, in bone space.

    `file_sets` is the file's own list, read from as `read_attachments` reads its
    `file_records`. `written`, a list, collects (the set's ordinal in the scene, the empty of
    each of its boxes) per set.
    """
    bmap = bone_map(m, arm_obj)
    _attach, boxes, names = accessory_objects(arm_obj, kept_stray_empties)
    for obj in kept_stray_empties:
        rec = _file_record(obj, "vtmb_hitboxset_index", file_sets)
        if obj.get("vtmb_hitboxset") is not None and rec is not None:
            names[int(obj["vtmb_hitboxset_index"])] = rec[0]
    out = []
    # A set with no boxes is still a set: 358 of the 4445 shipped models carry exactly one
    # and it is empty, so keying off `boxes` alone drops it and numhitboxsets goes to 0.
    for k in sorted(set(boxes) | set(names)):
        recs, empties = [], []
        file_boxes = file_sets[k][1] if file_sets is not None and k < len(file_sets) else None
        for obj in boxes.get(k, ()):
            rec = _file_record(obj, "vtmb_hitbox_index", file_boxes)
            if obj in kept_stray_empties:
                if rec is not None:
                    recs.append(rec)
                    empties.append(obj)
                continue
            bi = _accessory_bone(obj, m, arm_obj, bmap, "hitbox", rec is not None, True)
            if bi == "keep":
                recs.append(rec)
                empties.append(obj)
            if bi in ("keep", "leave"):
                continue
            lo, hi = hitbox_extent(obj, scale, m)
            box = (bi, int(obj.get("vtmb_hitbox_group") or 0), lo + hi)
            # One edited box has the whole list written again, so the others keep the file's.
            # A corner near 0 carries the rounding of the empty's centre and size, far from it.
            if (rec is not None and box[:2] == rec[:2] and all(
                    abs(a - b) <= ACC_EPS * max(1.0, abs(rec[2][k % 3]), abs(rec[2][k % 3 + 3]))
                    for k, (a, b) in enumerate(zip(box[2], rec[2])))):
                box = rec
            recs.append(box)
            empties.append(obj)
        out.append((names.get(k, "default"), recs))
        if written is not None:
            written.append((k, empties))
    return out


# Assigning `matrix_basis` decomposes to loc/quaternion/scale in float32 and recomposes on
# read, which moves a direction cosine by up to 4.3e-06 on jeanette -- enough to flip the
# sign of a component that is itself 2.2e-06. That is far below anything an eyeball's aim
# can mean and far above ACC_EPS, so the two unit vectors get their own absolute bound;
# without it every re-export rewrites every eyeball record it did not touch.
DIR_EPS = 1e-5


def _same_dir(a, b):
    return abs(a - b) <= DIR_EPS


def _is_same_attachment(a, b):
    """True when two attachments' 12 numbers agree but for the rounding of a matrix."""
    return all(_same(x, y) if k % 4 == 3 else _same_dir(x, y)
               for k, (x, y) in enumerate(zip(a, b)))


def _material_index(d, name, added=None):
    """The mstudiotexture_t slot named `name`, appended if the file carries none.

    An append is collected rather than silent: it is the one route by which an eyeball
    puts a material in a file, it runs after the mesh pass that fills
    `scene["added_materials"]`, and a name reaching here by a typo would otherwise cost a
    texture record and no `.vmt` with nothing said.
    """
    for i, r in enumerate(d.textures):
        if r.name == name:
            return i
    build_mod.add_material(d, name, None)
    if added is not None:
        added.append(name)
    return len(d.textures) - 1


def face_flexes_refused(d):
    """Asks about a mouth whose flex no flex rule writes, and writes the file with no mouth.
    Then asks about the eyeballs naming lid flexes nothing makes, and writes each with no
    lid flexes, as setting its Lid flexes to None would.

    The mouth's flex and lid flexes 0-5 are weights only a flex rule writes; lid flexes 6-7
    are weights the eyeball code writes and only a shape key shows (`r_studioflex.cpp:118-144`).
    9 of the 4445 shipped files fail it, named in roadmap section 4c.
    """
    rules = {struct.unpack_from("<i", r.raw, 0)[0] for r in d.flexrules}
    keys = {struct.unpack_from("<i", f.raw, 0)[0] for bp in d.bodyparts for mr in bp.kids
            for mesh in mr.kids for f in mesh.kids}

    def names(ids):
        return ", ".join(repr(d.flexdescs[i].name) if 0 <= i < len(d.flexdescs)
                         else "#%d" % i for i in dict.fromkeys(ids))

    mouth_bad = [i for i in (struct.unpack_from("<i", r.raw, 16)[0] for r in d.mouths)
                 if i not in rules]
    bad, eyes, named = collections.defaultdict(list), [], []
    for bp in d.bodyparts:
        for mr in bp.kids:
            model = bytes(mr.raw[:128]).split(b"\0")[0].decode("latin1")
            for k, e in enumerate((mr.extra or {}).get("eyes") or ()):
                ids = struct.unpack_from("<6i", e.raw, 0x44) + struct.unpack_from(
                    "<2i", e.raw, 0x74)
                if not any(ids):
                    continue
                inputs = [i for i in ids[:6] if i not in rules]
                morphs = [i for i in ids[6:] if i not in keys]
                where = "eyeball %d of %r" % (k, model)
                if inputs:
                    bad["lid flexes %s, which no flex rule writes" % names(inputs)].append(where)
                if morphs:
                    bad["lid flexes %s, which no shape key carries" % names(morphs)].append(where)
                if inputs or morphs:
                    eyes.append((e, inputs + morphs))
                    named.append(where)
    if mouth_bad:
        ask("mouth_flex_without_rule", None,
            "the game would weight the mouth's %s, which no flex rule writes, for nothing. "
            "Write a flex rule of that name (Add flex line, in the armature's VTMB flex "
            "controllers panel), or give the mouth a Jaw flex a rule writes (VTMB eyeballs "
            "and mouth)" % names(mouth_bad), [leave_mouth_out_choice()])
    if bad:
        ask("lid_flexes_without_rule_or_key", None,
            "nothing makes these face flexes, so the game would weight them for nothing: "
            "%s. Write a flex rule of that name (Add flex line, in the armature's VTMB flex "
            "controllers panel) or a shape key of that name, or set the eyeball empty's Lid "
            "flexes to None (VTMB eyeball)"
            % listed(("%s, on %s" % (flexes, listed(on)) for flexes, on in bad.items()), "; "),
            [("none", "Write each named eyeball with no lid flexes",
              "%s %s written with its eight lid flexes and both lid targets at 0, as with "
              "its Lid flexes set to None, and the rest as the scene has it"
              % (listed(named), "is" if len(named) == 1 else "are each"))])
    if not mouth_bad and not bad:
        return
    if mouth_bad:
        del d.mouths[:]
    _clear_lid_flexes(d, [e for e, _ids in eyes],
                      mouth_bad + [i for _e, ids in eyes for i in ids])


def _take_dropped_flexes(d, drops):
    """The flex records of the meshes in `drops`, {(bodypart, model): file meshes}, taken out
    of `d`. Returns the eyeball records with a lid morph among them."""
    gone = set()
    for (bi, mi), ks in drops.items():
        for k, mesh in enumerate(d.bodyparts[bi].kids[mi].kids):
            if k in ks:
                gone |= {struct.unpack_from("<i", f.raw, 0)[0] for f in mesh.kids}
                mesh.kids = []
    return [e for bp in d.bodyparts for mr in bp.kids for e in (mr.extra or {}).get("eyes") or ()
            if any(i and i in gone for i in struct.unpack_from("<2i", e.raw, 0x74))]


def _clear_lid_flexes(d, eyes, unmade):
    """Each eyeball record in `eyes` with no lid flexes and no lid targets. A flexdesc in
    `unmade` that the face pass appended goes where nothing names it any more."""
    for e in eyes:
        struct.pack_into("<6i6f2i", e.raw, 0x44, *([0] * 6 + [0.0] * 6 + [0] * 2))
    named = {struct.unpack_from("<i", r.raw, 0)[0] for r in d.flexrules}
    for r in d.flexrules:
        ops = r.extra.get("ops") or b""
        named.update(v for op, v in struct.iter_unpack("<2i", bytes(ops))
                     if op == mdl_mod.STUDIO_FETCH2)
    named |= {struct.unpack_from("<i", f.raw, 0)[0] for bp in d.bodyparts for mr in bp.kids
              for mesh in mr.kids for f in mesh.kids} | build_mod.driven_flexdescs(d)
    named.update(struct.unpack_from("<i", r.raw, 16)[0] for r in d.mouths)
    # The file's own slots stay where they are.
    build_mod.drop_flexdescs(d, {i for i in unmade
                                 if i >= d.file_flexdesc_count and i not in named})


# The three lid-flex name sets the corpus carries, and there is no fourth: over the 602
# shipped records the eight names are these sixteen or all absent -- right on 196 records,
# left on 196, none on 210 -- and NO record is partly written. So a scene picks a set and
# never eight strings, which is what makes the half-written record unreachable.
EYE_LID_FLEXES = {
    "right": ("upper_right_lowerer", "upper_right_neutral", "upper_right_raiser",
              "lower_right_lowerer", "lower_right_neutral", "lower_right_raiser",
              "upper_right", "lower_right"),
    "left": ("upper_left_lowerer", "upper_left_neutral", "upper_left_raiser",
             "lower_left_lowerer", "lower_left_neutral", "lower_left_raiser",
             "upper_left", "lower_left"),
}


def eyeball_radius(obj, scale, sizes=(1.0, 1.0, 1.0)):
    """The record's radius in model units: the empty's display size times its scale `sizes`.

    The import draws each eyeball as a SPHERE empty of exactly that size, so resizing the
    sphere is the edit a person makes; `vtmb_eyeball_radius` records what the file held
    and is compared against this rather than read, because a key that wins makes the
    viewport lie about the number being written.  Shipped radii are 0.5 on 568 records,
    0.577 on 20, 0.57 on 10 and 0.6 on 4, so the import's `max(..., 1e-4)` clamp is
    reached by 0 of 602 and the round trip through the display size is exact.
    """
    r = obj.empty_display_size / (scale or 1.0)
    return r * _radius_scale("eyeball_scaled_unevenly", "eyeball", obj, sizes, r)


def _radius_scale(site, kind, obj, sizes, radius):
    """Which of a SPHERE empty's three scales `sizes` its radius is times. Asks where they
    differ. `radius` is the unscaled one."""
    if max(sizes) - min(sizes) <= DIR_EPS * max(1.0, max(sizes)):
        return sizes[0]
    got = ask(site, obj.name,
              "%s %r is scaled %.4g %.4g %.4g, and a sphere has one radius"
              % (kind, obj.name, *obj.scale),
              [("largest", "Use the largest scale",
                "%s is written with radius %.4g, off its largest axis, so the file holds "
                "a sphere wider than the scene's narrowest axis, and the rest as the "
                "scene has it" % (obj.name, radius * max(sizes))),
               ("smallest", "Use the smallest scale",
                "%s is written with radius %.4g, off its smallest axis, and the rest as "
                "the scene has it" % (obj.name, radius * min(sizes)))])
    return max(sizes) if got == "largest" else min(sizes)


_FLEXCTRL_RE = re.compile(
    r"^\s*(\S+)\s+(?:range\s+(\S+)\s+(\S+)\s+)?(\S+)\s*$")

# Commonest first over 8649 controllers on 198 models: 2940, 2159, 1568, 1176, 784, 20, 2.
# The field is a string and not an enum, so the panel offers these and takes an eighth.
FLEX_TYPES = ("phoneme", "mouth", "eyelid", "brow", "nose", "morph", "wholeface")


def flex_controller_fields(line):
    """(type, min, max, name) off a `$flexcontroller` line, or ValueError naming it.

    The one grammar: the panel stores through it and `apply_flex` reads through it, so a
    line the panel wrote is one the export can parse.
    """
    mo = _FLEXCTRL_RE.match(line)
    if not mo:
        raise ValueError("flex controller %r is not `<type> [range <min> <max>] <name>`"
                         % line)
    t, lo, hi, name = mo.groups()
    try:
        lo = 0.0 if lo is None else float(lo)
        hi = 1.0 if hi is None else float(hi)
    except ValueError:
        raise ValueError("flex controller %r has a range that is not two numbers" % line)
    if lo == hi:
        raise ValueError("flex controller %r has an empty range: the server normalises a "
                         "value to (v - min) / (max - min), which divides by zero" % line)
    return t, lo, hi, name


def flex_controller_line(ctype, lo, hi, name):
    """The inverse of `flex_controller_fields`, in the import's own spelling."""
    rng = "" if (lo, hi) == (0.0, 1.0) else "range %g %g " % (lo, hi)
    return "%s %s%s" % (ctype, rng, name)


# Springs store `w0 = 2*sigma*k0` and `w1 = -2*sigma*(1-k0)` and group 1 stores
# `rest2 = slack * d2`, so one authored number moving is visible in every spring. Under
# 1e-4 is the preset table's own rounding -- `cloth.recover` matches a preset to exactly
# that -- and writing it would move a file nobody edited.
CLOTH_TOL = 1e-4
# Below this a rest separation carries no direction and its ratio is not recoverable.
CLOTH_MIN_D2 = 1e-9
# Cleared by cloth-donor.py's `noratio` control, which refits to the new separation itself
# and so loses the group-1 slack and whatever else the spring's own ratio carried.
CLOTH_KEEP_RATIO = True


def _cloth_slots(cl):
    """[(slot, offset into cl["data"])] of the cloth objects in row 0, which are the ones that
    the importer puts on the mesh object, in the file's order."""
    return [(k, at) for k, at in cl.get("slots") or () if k < (cl.get("cols") or 0)]


def _cloth_header(data, at):
    """The mstudiocloth_t fields a rewrite needs, off one object inside the carried blob."""
    scale = struct.unpack_from("<f", data, at)[0]
    npart, nfixed, _nfree, pvoff = struct.unpack_from("<4i", data, at + 0x04)
    _ns, ns0, ns1, spoff = struct.unpack_from("<4i", data, at + 0x14)
    pv = list(struct.unpack_from("<%dH" % npart, data, at + pvoff)) \
        if pvoff and npart else []
    springs = [struct.unpack_from("<2H3f", data, at + spoff + q * 16)
               for q in range(ns0 + ns1)] if spoff else []
    return scale, npart, nfixed, ns0, spoff, pv, springs


def _d2(p, q):
    return sum((a - b) ** 2 for a, b in zip(p, q))


def cloth_sigma_edges(obj, pv, springs, ns0, pos, nth=0):
    """{group-0 spring: the sigma the mesh edge carrying it holds}, empty where none does.

    `cloth.edge_keys` is the resolution and the import stamps the attribute through the same
    call, so a spring reaches the edge it was written to. 289 of the corpus's 30 623 group-0
    springs reach none and are absent here, which leaves them the value the file holds, but
    for one along an edge that was cut.
    `pv` names Blender vertices and `pos` is the file's position per Blender vertex. `nth` is
    `cloth.nth_cloth_name`'s here and in the two functions below.
    """
    me = obj.data
    att = me.attributes.get(cloth_mod.nth_cloth_name("vtmb_cloth_sigma", nth))
    if att is None or att.domain != "EDGE" or len(att.data) != len(me.edges):
        return {}
    buf = [0.0] * len(me.edges)
    att.data.foreach_get("value", buf)
    at = {cloth_mod.pair(*tuple(e.vertices)): e.index for e in me.edges}
    keys, missed = cloth_mod.edge_keys(pv, springs, ns0, pos, set(at))
    out = {q: buf[at[k]] for q, k in keys.items() if buf[at[k]] != cloth_mod.SIGMA_UNSET}
    # `kept_cloth_scene` numbers a file vertex that the object lacks past the object's own.
    places = {p: tuple(me.vertices[v].co) for p, v in enumerate(pv) if v < len(me.vertices)}
    lacking = {q: springs[q][:2] for q in missed if places.keys() >= {*springs[q][:2]}}
    if lacking:
        near = cloth_mod.adjacency([s[:2] for s in springs[:ns0]], len(pv))
        given = cloth_mod.sigmas_of_cut_edges(
            {cloth_mod.pair(*springs[q][:2]): s for q, s in out.items()},
            [(a, b, w) for a, b in lacking.values() for w in near[a] & near[b] & places.keys()],
            places)
        out.update((q, given[cloth_mod.pair(*ab)]) for q, ab in lacking.items()
                   if cloth_mod.pair(*ab) in given)
    return out


# The addon version at or past which `vtmb_pinned` holds pv[:numfixed]. Before 2026-09-12 the
# import built that group from the mesh binding, which pins fewer -- 44 against 55 on
# `panel_cloth` -- so a pin set read off an older scene regenerates the object around the wrong
# pins, and the group existing before its meaning changed is what absence cannot separate.
CLOTH_PIN_VERSION = (0, 2, 51)

def cloth_flip_bits(obj, origins, nth=0):
    """The scene's cloth normal flip per output vertex, or None where the scene never said.

    Bit 15 of `mstudiomesh_t +0x34` negates that vertex's normal, and 63 of the 84 shipped
    meshes set it on some vertices and not others, so the import stamps it per vertex. A scene
    carrying neither the attribute nor the object key has said nothing and the file's own bit
    stands: `blender_scratch.flip_flags` answers True there, which is right for a sheet
    authored from nothing and would set every flip in the file on a donor. A vertex the import
    found on no cloth has no bit of its own, so its value is None until the user sets one, and
    one merged from several has the average of theirs until `number_joined_vertices` stamps it.
    """
    from . import blender_scratch as scratch_mod
    name = cloth_mod.nth_cloth_name("vtmb_cloth_flip", nth)
    if obj.data.attributes.get(name) is None and obj.get(name) is None:
        return None
    flips, side = scratch_mod.flip_flags(obj, origins, nth), scratch_mod.cloth_sides(obj, nth)
    if side is None or isinstance(flips, bool):
        return flips
    merged = scratch_mod.file_vertices_merged(obj, obj.data)
    return [None if vi in merged else flip or (None if not side[vi] else False)
            for flip, vi in zip(flips, origins)]


def cloth_flip_moves(cl, offsets, flips, col):
    """([(mesh, mesh-local vertex, the bit the scene wants)], [(mesh, vertices left alone)]).

    The binding's own entry is one owner byte and one ushort per mesh vertex -- low 15 bits
    the particle, bit 15 the flip. The owner byte is the COLUMN of the row-0 cloth object
    that drives the vertex, so 0xff is a vertex this model draws rigidly and any other
    column is a vertex a sibling object owns. The import stamps each object's flips under its
    own `cloth.nth_cloth_name`, and only where the owner byte is that object's column, so
    every other column reads False whatever the file holds and writing it would clear the
    file's own bits -- 293 of them on `tremere_female_armor_3`, the one shipped model of 60
    carrying two objects in row 0 (BUGS 154). Those are counted and left alone.

    `flips` is one answer per model vertex of the file being written for the object in the
    column `col`, and `offsets` each mesh's `vertexoffset` in it, which a geometry rebuild
    moves.
    """
    if flips is None:
        return [], []
    data, out, other = cl["data"], [], []
    for k in sorted(cl["meshes"]):
        (own_at, p34_at, _p38_at), n = cl["meshes"][k]
        off = offsets[k] if k < len(offsets) else 0
        skipped = 0
        for j in range(n):
            own = data[own_at + j]
            if own == 0xff:
                continue
            if own != col:
                skipped += 1
                continue
            raw = struct.unpack_from("<H", data, p34_at + j * 2)[0]
            want = flips if isinstance(flips, bool) else flips[off + j]
            if want is not None and want != bool(raw & 0x8000):
                out.append((k, j, want))
        if skipped:
            other.append((k, skipped))
    return out, other


def num_flips_on_other_cloths(cl, offsets, vertex, flips, col):
    """How many vertices of the scene have their bit in `flips`, `cloth_flip_bits`' for the cloth
    object in the column `col`, and are on others of the file's alone. `vertex` holds the scene's
    vertex per file vertex, and `offsets` is `cloth_flip_moves`'."""
    here, elsewhere = set(), set()
    for k, ((own_at, _p34_at, _p38_at), n) in (
            cl["meshes"].items() if isinstance(flips, list) else ()):
        off = offsets[k] if k < len(offsets) else 0
        for j, own in enumerate(cl["data"][own_at:own_at + n]):
            if own == col:
                here.add(vertex[off + j])
            elif own != 0xff and flips[off + j]:
                elsewhere.add(vertex[off + j])
    return len(elsewhere - here)


def cloth_pin_set(obj, pv, npart, nth=0):
    """(the particles the scene pins, the group members naming no particle), or None.

    The pin set is spelled by the particle ORDER -- [0, numfixed) is pinned and nothing else
    marks a pin -- so a scene changes it by naming a different set of anchor vertices, and
    `pv[p]` is a Blender vertex index because a Blender object is one mstudiomodel_t carrying
    every mesh of it with `vertexoffset` applied. None where the object names no such group,
    which is a scene that has never said and keeps the file's own pins.
    """
    from . import blender_scratch as scratch_mod
    name = str(obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_pin_group", nth))
               or cloth_mod.nth_cloth_name(scratch_mod.PIN_GROUP, nth))
    if obj.vertex_groups.get(name) is None:
        return None
    anchors = {}
    for q in range(min(npart, len(pv))):
        anchors.setdefault(pv[q], q)
    members = scratch_mod._pinned_vertices(obj, nth)
    # A seam's other copies of a pinned anchor stand where it does and pin nothing more.
    place = {v: tuple(round(c, 5) for c in obj.data.vertices[v].co) for v in members}
    at = set(place[v] for v in members if v in anchors)
    out = set(anchors[v] for v in members if v in anchors)
    others = sorted(v for v in members - set(anchors) if place[v] not in at)
    # A particle that an edit added has whichever copy was written first as its anchor, and
    # copies of one vertex are up to 2e-4 apart in the shipped files.
    vs, unread = obj.data.vertices, set(others)
    tree = scratch_mod.kdtree_of([vs[v].co for v in others])
    for v, q in anchors.items():
        near = {others[i] for _co, i, _d in tree.find_range(vs[v].co, 2e-4)} if v < len(vs) else ()
        if near:
            out.add(q)
            unread -= near
    # A pin's other vertices are up to 0.1 from its anchor in the shipped files.
    stamps = unread and scratch_mod.stamped_particles(obj, nth) or ()
    of_stamp = {stamps[v]: q for v, q in anchors.items() if v < len(stamps) and stamps[v]}
    on_particle = {v: of_stamp[stamps[v]] for v in unread if of_stamp and stamps[v] in of_stamp}
    return out | set(on_particle.values()), sorted(unread - on_particle.keys())


def _faces_wound_alike(windings):
    """One winding per triangle, of the one or two `windings` holds for it, chosen so that
    neighbouring triangles agree. A sheet drawn from both sides holds two."""
    by_edge, out = {}, {}
    for s in windings:
        for v in s:
            by_edge.setdefault(s - {v}, []).append(s)
    for start in sorted(windings, key=lambda s: len(windings[s])):
        if start in out:
            continue
        out[start] = windings[start][0]
        stack = [start]
        while stack:
            f = out[stack.pop()]
            for i in range(3):
                a, b = f[i], f[(i + 1) % 3]
                for s in by_edge[frozenset((a, b))]:
                    if s in out:
                        continue
                    out[s] = next((w for w in windings[s]
                                   if (b, a) in zip(w, w[1:] + w[:1])), windings[s][0])
                    stack.append(s)
    return out


def _outline(tris, of):
    """The directed edges, as position ids, that only one of `tris` has."""
    edges = set((of[t[i]], of[t[i - 2]]) for t in tris for i in range(3))
    return edges - set((b, a) for a, b in edges)


def _sides_split_alike(me, corners, vertex, of):
    """`corners` with each polygon that is another's back side split along that one's
    diagonals, since the faces of a sheet's two sides pair up by triangle. For the cloth's
    face list alone: the drawn triangles stay as they are."""
    me.calc_loop_triangles()
    polygon = {frozenset(t.vertices): t.polygon_index for t in me.loop_triangles}
    split = {}
    for t in corners:
        split.setdefault(polygon.get(frozenset(vertex[j] for j in t), t), []).append(t)
    fronts, swap = {}, {}
    # By polygon index, so that each caller takes the same side's diagonals.
    for _k, tris in sorted(split.items(), key=lambda x: (isinstance(x[0], tuple), x[0])):
        at = {of[j]: j for t in tris for j in t}
        front = fronts.setdefault(frozenset(at), tris)
        if len(tris) > 1 and _outline(tris, of) == set((b, a) for a, b in
                                                       _outline(front, of)):
            swap.update(zip(tris, (tuple(at[of[j]] for j in t[::-1]) for t in front)))
    return [swap.get(t, t) for t in corners]


def _ask_about_cloths_scene_lacks(obj):
    """Asks where the model `obj` was imported from has more cloths than the import stamped,
    which an older version of the addon did with every one after the first."""
    from . import blender_panel
    own, suffixes = obj.data.get(MODEL_ATTR), [
        key[len("vtmb_cloth_pin_group"):] for key in obj.keys()
        if key.startswith("vtmb_cloth_pin_group")]
    homes = [key for key in obj.keys() if key.startswith(HOME_PARTICLE_KEY)]
    # A later cloth that a join brought is none of that model's, and neither is the first once an
    # export made the model's own a later one. Older scenes have none of these keys.
    is_first_of_model = not homes or HOME_PARTICLE_KEY in homes
    num_stamped = sum(obj.get(SETTINGS_MODEL_KEY + x, own) == own if x else is_first_of_model
                      for x in suffixes)
    arm = blender_panel.owning_armature(obj)
    source = arm and arm.get("vtmb_source")
    if not num_stamped or not source or obj.get("vtmb_index") is None:
        return
    try:
        m = mdl_mod.Mdl(source)
    except (OSError, ValueError):
        return
    models = [mo for _bi, _mi, _bp, mo in mesh_mod.models_of(m)]
    if mdl_digest(m.d) != obj.get(DIGEST_KEY) or not 0 <= obj["vtmb_index"] < len(models):
        return
    num_cloths = sum(c.row == 0 for c in models[obj["vtmb_index"]].cloths)
    if num_cloths > num_stamped:
        ask("scene_lacks_a_cloth", obj.name,
            "%s: the model it was imported from has %d cloths and the scene has %d of them, as "
            "an older version of the addon imported it. Import the model again to have every "
            "cloth" % (obj.name, num_cloths, num_stamped),
            [("without", "Write it without the missing cloth",
              "the vertices of the cloth the scene lacks follow their bones as the rest of %s "
              "does, and the rest is written as the scene has it" % obj.name)])


def _written_vertices(rec):
    """The vertices of a model's record, as the file will hold them."""
    filetype = struct.unpack_from("<i", rec.raw, 0x9c)[0]
    return mdl_mod.decode_vertices(
        filetype, rec.extra["verts"], 0,
        len(rec.extra["verts"]) // mdl_mod.VERTEX_STRIDE[filetype],
        struct.unpack_from("<3f", rec.raw, 0xa0), struct.unpack_from("<3f", rec.raw, 0xac))


def _vertices_on_back(corners, vertex, of):
    """The Blender vertices in each connected part of the triangles `corners` that is the back
    of a part before it: it has a face of that one wound the other way, and none wound alike.
    `vertex` and `of` hold the Blender vertex and the particle of each corner."""
    parent = {vertex[j]: vertex[j] for t in corners for j in t}

    def root(vi):
        while parent[vi] != vi:
            parent[vi] = vi = parent[parent[vi]]
        return vi

    for t in corners:
        for j in t[1:]:
            parent[root(vertex[j])] = root(vertex[t[0]])
    parts, listed, back = {}, set(), set()
    for t in corners:
        parts.setdefault(root(vertex[t[0]]), set()).add(vtxr_mod._canon(of[j] for j in t))
    for r, faces in parts.items():
        turned = {(a, c, b) for a, b, c in faces}
        if turned & listed and not turned & faces:
            back.add(r)
            faces = turned
        listed |= faces
    return {vi for vi in parent if root(vi) in back}


def _find_by_position(at):
    """A function from a position to the value `at`, {position: value}, has within `HOME_TOL`
    of it, or None. Copies of one vertex are up to 2e-4 apart in the shipped files."""
    from . import blender_scratch as scratch_mod
    tree, values = mathutils.kdtree.KDTree(len(at)), list(at.values())
    for i, p in enumerate(at):
        tree.insert(p, i)
    tree.balance()

    def find(co):
        _co, i, d = tree.find(co)
        return None if i is None or d > scratch_mod.HOME_TOL else values[i]
    return find


def _particles_of_joined_vertices(obj, stamps, vertex, place, stamped_at, nth, pinned):
    """{vertex: the position or stamp that `author_cloth` tells its particle by} for the vertices
    in `vertex` on the `nth` cloth that a join brought with the numbers of another model. Copies
    of one vertex can be up to 2e-4 apart, so a position alone would make several particles.
    `stamped_particles` has 0 for a pin whose every face is rigid."""
    from . import blender_scratch as scratch_mod
    me, out, first_at, by_stamp, by_place = obj.data, {}, {}, {}, {}
    joined = scratch_mod.vertices_of_other_models(me)
    joined -= scratch_mod.vertices_with_averaged_tags(me).keys()
    if not stamps or not joined:
        return out
    models = scratch_mod._point_ints(me, MODEL_ATTR)
    own = scratch_mod._point_ints(me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
    pins = scratch_mod.particles_of_joined_pins(obj, nth, stamps, pinned,
                                                {vi: place[vi] for vi in vertex})
    for vi, at in pins.items():
        out[vi] = by_place[place[vi]] = at if isinstance(at, int) else (
            stamped_at(at) or by_place.get(at, at))
    for vi in sorted(joined.intersection(vertex) - pins.keys()):
        at, stamp = place[vi], (models[vi], own[vi])
        if not own[vi] or stamps[vi]:
            continue
        if math.dist(first_at.setdefault(stamp, at), at) <= scratch_mod.HOME_TOL:
            out[vi] = by_place[at] = by_stamp.setdefault(
                stamp, stamped_at(at) or by_place.get(at, at))
        elif stamps[vi] is None:
            out[vi] = stamped_at(at) or by_place.setdefault(at, at)
    return out


def author_cloth(d, bi, mi, obj, origins, tris, scale=1.0, nth=0):
    """The cloth object the scene's Cloth box asks for, put on a written model that has none.

    `origins` is the Blender vertex of each written vertex and `tris` the drawn triangles,
    mesh-local, both one list per written mesh. Vertices at one position share a particle,
    as on every shipped object, so the model's own vertices keep their order. A part of the
    mesh connected to no pinned vertex takes owner 0xff and is drawn rigidly. On an imported
    cloth the particles are the file's, as `stamped_particles` has them, and so is each cloth
    object after the first, `nth` being `cloth.nth_cloth_name`'s.

    {particles, pinned, rigid, ignored_pins, joined_by_face, meshes, numbers, models, flips},
    `rigid` counting that part's vertices, `ignored_pins` what `_num_ignored_pins` does,
    `joined_by_face` those of `unpinned_vertices_joined_by_face` with a particle, `meshes`
    the bound ones, `numbers` the `nth` of each cloth object made, `models` what
    `garments_with_other_settings` reads and `flips` the bit per Blender vertex of a
    two-sided sheet, whose sides take opposite ones whatever Flip normals says. None for an
    object with no vertex of the cloth left, or where the user answered to write an ordinary
    mesh.
    """
    from . import blender_scratch as scratch_mod
    params = scratch_mod.cloth_params(obj, nth)
    if params is None:
        return None
    if not nth:
        _ask_about_cloths_scene_lacks(obj)
    preset, sigma, slack, cscale, group = params
    vertex = [vi for run in origins for vi in run]
    co = [tuple(c / scale for c in v.co) for v in obj.data.vertices]
    # Five decimals, as `pin_first` reads the pin group's positions.
    place = [tuple(round(c, 5) for c in p) for p in cloth_mod.joined_places(co)]
    stamps = scratch_mod.stamped_particles(obj, nth)
    members = scratch_mod._pinned_vertices(obj, nth)
    has_next, all_pinned = scratch_mod.stamped_particles(obj, nth + 1) is not None, False
    on_it = {vi for vi, stamp in enumerate(stamps or ()) if stamp != 0}
    rigid_faces = (scratch_mod.vertices_on_rigid_faces(obj.data)
                   - scratch_mod.vertices_on_unstamped_cloth(obj, nth))
    if stamps and (on_it and on_it <= rigid_faces or not on_it and not members):
        # The cloth's faces were separated or deleted, and the object kept its keys. A rigid face
        # beside them can still have copies of the pins, whose own vertices left.
        return (author_cloth(d, bi, mi, obj, origins, tris, scale, nth + 1)
                if has_next else None)
    # On every shipped model the cloth binds each vertex at a free particle's place, but only
    # some of those at a pin's.
    pin_places = set(place[vi] for vi in members)
    not_free = {0, None, *(stamps[vi] for vi in members if stamps)}
    free_at = _find_by_position({
        place[vi]: stamps[vi] for vi in vertex
        if stamps and stamps[vi] not in not_free and place[vi] not in pin_places})
    on_cloth = scratch_mod.vertices_on_any_cloth(obj)
    stamped_at = _find_by_position({place[vi]: stamps[vi] for vi in vertex
                                    if stamps and stamps[vi]})

    joined = _particles_of_joined_vertices(obj, stamps, vertex, place, stamped_at, nth,
                                           members)

    def key_of(vi):
        stamp = stamps and stamps[vi]
        if vi in joined:
            return joined[vi]
        if stamp is None:
            return stamped_at(place[vi]) or place[vi]
        if stamp == 0 and vi not in on_cloth:
            stamp = free_at(place[vi]) or 0
        return stamp or ("rigid",) + place[vi]

    at = {}
    of = [at.setdefault(key_of(vi), len(at)) for vi in vertex]
    pinned = set(at.get(key_of(vi)) for vi in members)
    corners, base = [], 0
    for run, mesh_tris in zip(origins, tris):
        corners += [tuple(base + j for j in t) for t in mesh_tris]
        base += len(run)
    side = scratch_mod.cloth_sides(obj, nth)
    # A file face stays the cloth's when pins added in the scene hold all its corners: a bend
    # spring across it can still have a free end.
    in_file = set(p for vi, p in zip(vertex, of) if stamps and side and side[vi])
    if stamps:
        # On all 58 shipped models with a .dx80.vtx, a face is the cloth's when each corner is
        # a particle that is free or shares a face with a free one.
        rigid = set(p for k, p in at.items() if isinstance(k, tuple) and k[0] == "rigid")
        pin_at = _find_by_position({place[vi]: p for vi, p in zip(vertex, of)
                                    if p in pinned and p not in rigid})
        for t in corners:
            # A pin that had no free neighbour in the file can have unbound copies.
            if any(of[j] not in pinned and of[j] not in rigid for j in t):
                for j in t:
                    if of[j] in rigid and vertex[j] not in on_cloth:
                        p = pin_at(place[vertex[j]])
                        of[j] = of[j] if p is None else p
        corners = [t for t in corners if not any(of[j] in rigid for j in t)]
        moved = set(of[j] for t in corners if any(of[j] not in pinned for j in t) for j in t)
        # A cloth the user deleted can leave faces between pins that never moved anything.
        all_pinned = not moved and any(
            side is None or in_file.issuperset(of[j] for j in t) for t in corners)
        in_file = in_file if moved else set()
        moved |= in_file
        corners = [t for t in corners if all(of[j] in moved for j in t)]
    if all_pinned:
        scratch_mod.ask_about_pinned_cloth(obj, group, len(at) - len(rigid),
                                           bool(nth or has_next))
        if not (nth or has_next):
            return None
    if not corners and (nth or has_next):
        return (author_cloth(d, bi, mi, obj, origins, tris, scale, nth + 1)
                if has_next else None)
    drawn = corners
    corners = _sides_split_alike(obj.data, corners, vertex, of)
    flips = scratch_mod.flip_flags(obj, vertex, nth)
    whole = isinstance(flips, bool)
    if side:
        # A vertex the import found on no cloth has no side, so its flip bit decides.
        front = [side[vi] > 0 or not side[vi] and not whole and flips[j]
                 for j, vi in enumerate(vertex)]
    elif whole:
        back = _vertices_on_back(corners, vertex, of)
        front = [vi not in back for vi in vertex] if back else None
    else:
        front = flips
    windings, votes = {}, {}
    for t in corners:
        f = vtxr_mod._canon(of[j] for j in t)
        if len(set(f)) < 3:
            continue
        # The shipped face list holds the copy of a two-sided face whose corners had the flip
        # bit at import.
        vote = sum(1 if front[j] else 0 if side and not side[vertex[j]] else -1
                   for j in t) if front else 0
        both = [f, (f[0], f[2], f[1])]
        seen = windings.setdefault(frozenset(f), [])
        if vote and abs(vote) > votes.get(frozenset(f), 0):
            votes[frozenset(f)] = abs(vote)
            seen[:] = both[vote < 0:][:1]
        elif not votes.get(frozenset(f)):
            seen += [w for w in both[:1 + bool(front)] if w not in seen]
    kept = _faces_wound_alike(windings)
    listed, sides = set(kept.values()), {True: set(), False: set()}
    for t in corners:
        f = vtxr_mod._canon(of[j] for j in t)
        if len(set(f)) == 3:
            sides[f in listed].update(vertex[j] for j in t)
    # A sliver a subdivision leaves is drawn both ways too, but over one set of vertices.
    back = sides[False] - sides[True]
    two_sided = whole and bool(back)
    if two_sided:
        flips = [vi not in back for vi in vertex]
    elif whole:
        flips = [flips] * len(vertex)

    faces = [kept[s] for s in windings]
    used = set(p for f in faces for p in f)
    reached = cloth_mod.bfs(cloth_mod.adjacency(cloth_mod.tri_edges(faces), len(at)),
                            sorted(pinned & used))
    stamp_of = {p: k for k, p in at.items() if isinstance(k, int)}
    if reached:
        # 1496 of the shipped pins stand beside no free particle, so no face has them. Those of a
        # model with no free particle here are what a garment left on the body it was cut off.
        numbers = scratch_mod._point_ints(obj.data, MODEL_ATTR) or [0] * len(obj.data.vertices)
        moving = {numbers[vi] for vi, p in zip(vertex, of) if p in reached and p not in pinned}
        in_moving_model = {p for vi, p in zip(vertex, of) if numbers[vi] in moving}
        reached.update((p, 0) for p in {*stamp_of, *map(at.get, joined.values())}
                       if p in pinned and p in in_moving_model)
    # By distance from the pins, as every shipped particle array is ordered.
    parts = sorted(reached or used, key=lambda p: (reached.get(p, 0), p not in stamp_of,
                                                   stamp_of.get(p, p)))
    index = {p: i for i, p in enumerate(parts)}
    # A pin anchors on a member of the group, which is where `cloth_pin_set` looks for it, and
    # first on the one the file names.
    marks = scratch_mod._point_ints(obj.data, cloth_mod.nth_cloth_name(CLOTH_PIN_ATTR, nth))
    rank = [(1 + bool(marks and marks[vi] > 1)) * (vi in members) for vi in vertex]
    anchor = {}
    for j, p in enumerate(of):
        if p not in anchor or rank[j] > rank[anchor[p]]:
            anchor[p] = j
    got = scratch_mod.pin_first(obj, [(co[vertex[anchor[p]]],) for p in parts],
                                [tuple(index[p] for p in f) for f in faces if f[0] in index],
                                group, scale)
    if got is None:
        return None
    _verts, faces, npin, order = got
    index = {parts[o]: i for i, o in enumerate(order)}
    pv = [anchor[parts[o]] for o in order]
    per_edge = (None if sigma is not None
                else scratch_mod.sigma_edges(obj, vertex, corners, nth))
    if per_edge:
        per_edge = {cloth_mod.pair(index[of[a]], index[of[b]]): s
                    for (a, b), s in per_edge.items() if of[a] in index and of[b] in index}
        per_edge = cloth_mod.sigmas_of_cut_edges(per_edge, faces, [co[vertex[j]] for j in pv])
        if stamps and per_edge:
            # An edge a cut made has none, and takes the highest as in `cloth.rebuild`.
            highest = max(per_edge.values())
            per_edge = {e: per_edge.get(e, highest) for e in cloth_mod.tri_edges(faces)}
    c = cloth_mod.generate([co[vertex[j]] for j in pv], faces, npin, pv=pv, preset=preset,
                           sigma=sigma, slack=slack, scale=cscale,
                           bend_sigma=obj.get(cloth_mod.nth_cloth_name(
                               "vtmb_cloth_bend_sigma", nth)),
                           sigma0=per_edge)
    if side and not whole:
        # The import had no bit to stamp on an added vertex or one the file's cloth doesn't bind.
        # A merged vertex can need the bit in one of its copies and not in another.
        merged = scratch_mod.vertices_with_averaged_tags(obj.data).keys() | {
            vi for vi in vertex if stamps and stamps[vi] and not side[vi]}
        # A shipped cloth can have a bit against the normal, as tremere_female_armor_2 does.
        joined_with_bits = scratch_mod.vertices_joined_with_flip_bits(obj.data, nth)
        written = _written_vertices(d.bodyparts[bi].kids[mi])
        normals = cloth_mod.face_normals([written[j].pos for j in pv], faces)
        drawn_with = cloth_mod.summed_normals(vertex, [v.normal for v in written])
        flips = [cloth_mod.needs_flip_bit(
                     normals[index[p]], v.normal if vi in merged else drawn_with[vi])
                 if p in index and vi not in joined_with_bits and (
                     not side[vi] or stamps and stamps[vi] is None or vi in merged) else flip
                 for flip, vi, p, v in zip(flips, vertex, of, written)]
    # A pin beside no free particle stays unbound, as on the shipped objects, so a triangle
    # of pins alone keeps its strip group and the morphs that group draws.
    moved = set(index[p] for p in in_file if p in index)
    for t in drawn:
        f = [index.get(of[j], -1) for j in t]
        if max(f) >= npin:
            moved.update(f)
    bind, base = {}, 0
    for k, run in enumerate(origins):
        here = [index.get(p) for p in of[base:base + len(run)]]
        here = [q if q in moved else None for q in here]
        if any(q is not None for q in here):
            bind[k] = [None if q is None else (q, flips[base + j], q)
                       for j, q in enumerate(here)]
        base += len(run)
    models = _models_of_cloth(obj, nth, [
        vi for vi, p in zip(vertex, of) if index.get(p, -1) >= npin])
    _sigma, slack, cscale = cloth_mod.resolve(preset, sigma, slack, cscale)
    extra, cl = d.bodyparts[bi].kids[mi].extra, cloth_mod.region(
        cloth_mod.pack(c), c.numparticles, bind)
    extra["cloth"] = cloth_mod.with_column(extra["cloth"], cl) if nth and extra.get("cloth") else cl
    out = {"particles": c.numparticles, "pinned": npin, "meshes": sorted(bind), "numbers": [nth],
           "rigid": sum(1 for j in set(j for t in corners for j in t) if of[j] not in index),
           "ignored_pins": _num_ignored_pins(obj.data, stamps, members, place, {
               place[vi] for vi, p in zip(vertex, of) if p in index}),
           "joined_by_face": len(scratch_mod.unpinned_vertices_joined_by_face(obj, nth) & {
               vi for vi, p in zip(vertex, of) if p in index}),
           "models": [(nth, models, preset, cscale, slack, sigma, _bend_sigma(c))],
           "flips": dict(zip(vertex, flips)) if two_sided else None}
    more = (author_cloth(d, bi, mi, obj, origins, tris, scale, nth + 1)
            if has_next else None)
    if more is not None:
        out["meshes"] = sorted({*bind, *more["meshes"]})
        out.update((key, out[key] + more[key]) for key in (
            "particles", "pinned", "rigid", "ignored_pins", "joined_by_face", "numbers",
            "models"))
    return out


def _num_ignored_pins(me, stamps, members, place, particle_places):
    """How many of `members`, the vertices of a cloth's pin group, the file draws rigidly at no
    particle's place, beside a vertex that isn't in the group. A pin the import stamped has the
    number of its particle in `stamps`."""
    ignored = {vi for vi in members if stamps and stamps[vi] == 0}
    if not ignored:
        return 0
    beside_free = set()
    for a, b in (tuple(e.vertices) for e in me.edges):
        if (a in members) != (b in members):
            beside_free.update((a, b))
    is_at_particle = _find_by_position(dict.fromkeys(particle_places, True))
    return sum(vi in beside_free and not is_at_particle(place[vi]) for vi in ignored)


def _bend_sigma(c):
    """The highest sigma of the bend springs of the cloth `c`, which no mesh edge has."""
    return max([(w0 - w1) / 2.0 for _a, _b, w0, w1, _r in c.springs[c.ns0:]] or [1.0])


def _models_of_cloth(obj, nth, vertices):
    """The `model_number` of each model that some of `vertices`, those on the free particles of
    the `nth` cloth of `obj`, are from: several where garments of several models were joined."""
    from . import blender_scratch as scratch_mod
    me = obj.data
    numbers, stamps = (scratch_mod._point_ints(me, name) for name in (
        MODEL_ATTR, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth)))
    if stamps is None:
        return set()
    averaged = scratch_mod.vertices_with_averaged_tags(me)
    return {numbers[vi] if numbers else 0 for vi in vertices if stamps[vi] and vi not in averaged}


# On the scene, the path of each file imported into it. An object of one that was joined to
# another file's object can outlast its armature.
IMPORTED_FILES_KEY = "vtmb_imported_files"
# On the scene, {str(the `MODEL_ATTR` of a mesh): the `model_number` that its model with a cloth
# got in an export over its file without a donor, which leaves the mesh its number}.
NUMBERS_WITHOUT_DONOR_KEY = "vtmb_model_numbers_without_donor"


def _models_by_number(numbers, m=None):
    """{`model_number`: (file, model)} for those of `numbers` that a model of the donor `m` or of
    a file imported into a scene has."""
    out, left = {}, set(numbers) - {0}
    sources = dict.fromkeys(o["vtmb_source"] for o in bpy.data.objects
                            if o.type == "ARMATURE" and o.get("vtmb_source"))
    for scene in bpy.data.scenes:
        sources.update(dict.fromkeys(scene.get(IMPORTED_FILES_KEY) or ()))
    for source in (m, *sources):
        if source is None or not left:
            continue
        try:
            x = mdl_mod.Mdl(source) if isinstance(source, str) else source
        except (OSError, ValueError):
            continue
        digest = mdl_digest(x.d)
        for gi, (_bi, _mi, _bp, mo) in enumerate(mesh_mod.models_of(x)):
            number = model_number(digest, gi)
            if number in left:
                left.remove(number)
                out[number] = x, mo
    return out


def stamp_numbers_without_donor(d, digest, owners):
    """`NUMBERS_WITHOUT_DONOR_KEY` once `d` is written over its file with this SHA-256. `owners` is
    [(body part, model, object)]. A number that several meshes with cloth have is left out."""
    starts = [0, *itertools.accumulate(len(bp.kids) for bp in d.bodyparts)]
    indices = {}
    for bi, mi, obj in owners:
        if d.bodyparts[bi].kids[mi].extra.get("cloth"):
            indices.setdefault(_scene_mesh(obj).get(MODEL_ATTR), []).append(starts[bi] + mi)
    scene = bpy.context.scene
    numbers = _plain(scene.get(NUMBERS_WITHOUT_DONOR_KEY) or {})
    for number, of_number in indices.items():
        numbers.pop(str(number), None)
        if number and len(of_number) == 1:
            numbers[str(number)] = model_number(digest, of_number[0])
    if numbers:
        scene[NUMBERS_WITHOUT_DONOR_KEY] = numbers


def _models_with_cloth(numbers, m=None):
    """{`model_number`: (name, cloth objects of row 0, vertices)} of each of the models `numbers`
    that has a cloth. One that no file has is looked for as last written without a donor."""
    found, written, out = _models_by_number(numbers, m), {}, {}
    for scene in bpy.data.scenes:
        written.update(_plain(scene.get(NUMBERS_WITHOUT_DONOR_KEY) or {}))
    left = {number: written[str(number)] for number in numbers
            if number not in found and str(number) in written}
    found_as_written = _models_by_number(left.values(), m) if left else {}
    found.update((number, found_as_written[x]) for number, x in left.items()
                 if x in found_as_written)
    for number, (x, mo) in found.items():
        row0 = [c for c in mo.cloths if c.row == 0]
        if row0:
            out[number] = mo.name, row0, x.vertices(mo)
    return out


def _cloth_settings_text(preset, scale, slack, sigmas, bend_sigma):
    """`sigmas` is the lowest and highest where the object's own number replaces that of each
    edge, else None."""
    out = ["preset %s" % (preset or "None"), "scale %g" % scale]
    if slack is not None:
        out.append("slack %g" % slack)
    if sigmas is None:
        out.append("bending stiffness %g" % bend_sigma)
    else:
        low, high = ("%g" % x for x in sigmas)
        out.append("stiffness %s" % (low if low == high else "%s to %s" % (low, high)))
    return ", ".join(out)


def _model_of_settings(obj, nth):
    """The `model_number` of the model whose Cloth settings `obj` has for its `nth` cloth."""
    return obj.get(cloth_mod.nth_cloth_name(SETTINGS_MODEL_KEY, nth),
                   obj.get(SETTINGS_MODEL_KEY, obj.data.get(MODEL_ATTR) or 0))


def _file_cloth_of(row0, nth, stamps, tags, vertices):
    """The one of `row0`, a model's cloths, that `vertices` of that model are on: the one with the
    most particles that `stamps` numbers alike. `nth` is the number they are on in the scene."""
    num_alike = [sum(0 < stamps[vi] <= len(c.pv) and c.pv[stamps[vi] - 1] == tags[vi]
                     for vi in vertices) if tags else 0 for c in row0]
    most = max(num_alike)
    return row0[num_alike.index(most) if most else min(nth, len(row0) - 1)]


def _has_other_settings(c, verts, scale, slack, sigma, bend_sigma):
    """Whether the cloth `c` of a file has other settings than these. `sigma` is None where each
    edge has its own, which a join keeps."""
    from . import blender_import
    r = blender_import.stamp_cloth_settings({}, c, verts)
    pairs = [(r.scale, scale), (r.slack, slack)]
    if sigma is not None:
        pairs += [(r.sigma_min, sigma), (r.sigma, sigma)]
    elif len(c.springs) > c.ns0:
        pairs.append((_bend_sigma(c), bend_sigma))
    return any(None not in pair and abs(pair[0] - pair[1]) > CLOTH_TOL for pair in pairs)


def _settings_of_cloth(obj, nth):
    """(scale, slack, sigma, bend sigma) of the `nth` cloth of `obj`, for `_has_other_settings`."""
    preset, sigma, slack, scale, bend_sigma = (
        obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_" + key, nth))
        for key in ("preset", "sigma", "slack", "scale", "bend_sigma"))
    _sigma, slack, scale = cloth_mod.resolve(
        preset if preset in cloth_mod.PRESETS else None, None, slack, scale)
    return scale, slack, sigma, 1.0 if bend_sigma is None else bend_sigma


def _settings_in_file(me, c, verts, nth, vertices):
    """{key: value} of the Cloth settings of `c`, a cloth of a file, for the `nth` cloth of an
    object with the mesh `me`, where `c` is on `vertices`. The sigma is among them only where no
    edge between `vertices` has one, as on a garment made in Blender, and the preset has
    another."""
    from . import blender_import
    out = {}
    r = blender_import.stamp_cloth_settings(out, c, verts, nth)
    sigma, bend_sigma = (cloth_mod.nth_cloth_name("vtmb_cloth_" + key, nth)
                         for key in ("sigma", "bend_sigma"))
    att = me.attributes.get(sigma)
    on_edges = zip(me.edges, att.data) if att is not None and att.domain == "EDGE" else ()
    if r.uniform and not any(x.value != cloth_mod.SIGMA_UNSET
                             and all(vi in vertices for vi in e.vertices) for e, x in on_edges):
        out.pop(bend_sigma, None)
        if abs(cloth_mod.resolve(r.preset)[0] - r.sigma) > CLOTH_TOL:
            out[sigma] = r.sigma
    return out


def _give_settings_of_file(obj, nth, number, c, verts, vertices):
    """Puts the settings of `c`, a cloth of the model `number` that is on `vertices`, on `obj` for
    its `nth` cloth."""
    for key in CLOTH_SETTING_KEYS:
        obj.pop(cloth_mod.nth_cloth_name(key, nth), None)
    for key, value in _settings_in_file(obj.data, c, verts, nth, vertices).items():
        obj[key] = value
    obj[cloth_mod.nth_cloth_name(SETTINGS_MODEL_KEY, nth)] = number


def _cloth_numbers_on(obj, nth):
    """{key: value} of the preset and numbers `obj` has for its `nth` cloth, under the first's
    names."""
    return {key: obj[cloth_mod.nth_cloth_name(key, nth)] for key in CLOTH_NUMBER_KEYS
            if cloth_mod.nth_cloth_name(key, nth) in obj}


def stamp_exported_sigma(obj):
    """`EXPORTED_SIGMA_ATTR` for each cloth of `obj` once its file is written."""
    me = _scene_mesh(obj)
    for nth in itertools.count():
        if (me.library is not None
                or cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth) not in me.attributes):
            break
        sigma, exported = (cloth_mod.nth_cloth_name(name, nth)
                           for name in ("vtmb_cloth_sigma", EXPORTED_SIGMA_ATTR))
        if exported in me.attributes:
            me.attributes.remove(me.attributes[exported])
        value, att = obj.get(sigma), me.attributes.get(sigma)
        if (value is None or att is None or att.domain != "EDGE"
                or any(o.get(sigma) != value for o in _mesh_sharers(obj))):
            continue
        both = [value] * (2 * len(me.edges))
        both[1::2] = [x.value for x in att.data]
        me.attributes.new(exported, "FLOAT2", "EDGE").data.foreach_set("vector", both)


def _take_exported_sigma(me, c, nth, vertices):
    """Gives each edge between `vertices` the Sigma it has in `EXPORTED_SIGMA_ATTR`, where `c`,
    their cloth in the file, has it too. An edge whose own was changed since keeps that."""
    own, exported = (me.attributes.get(cloth_mod.nth_cloth_name(name, nth))
                     for name in ("vtmb_cloth_sigma", EXPORTED_SIGMA_ATTR))
    r = cloth_mod.recover(c.scale, c.springs, c.ns0)
    if own is None or exported is None or own.domain != "EDGE" or not r.uniform:
        return
    for e, x, both in zip(me.edges, own.data, exported.data):
        value, was = both.vector
        if (value != cloth_mod.SIGMA_UNSET and x.value == was
                and abs(value - r.sigma) <= CLOTH_TOL and all(vi in vertices for vi in e.vertices)):
            x.value = value


def stamp_settings_without_cloth(obj):
    """`SETTINGS_WITHOUT_CLOTH_KEY` as `obj` is now. A garment joined to it later has settings of
    its own, and these are the user's for it only if they were changed since."""
    from . import blender_scratch as scratch_mod
    me, left = _scene_mesh(obj), {}
    rigid = scratch_mod.vertices_on_rigid_faces(me)
    for nth in itertools.count():
        stamps = scratch_mod._point_ints(
            me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
        if stamps is None:
            break
        if not any(s and vi not in rigid for vi, s in enumerate(stamps)):
            left[str(nth)] = _cloth_numbers_on(obj, nth)
    if left:
        obj[SETTINGS_WITHOUT_CLOTH_KEY] = left
    else:
        obj.pop(SETTINGS_WITHOUT_CLOTH_KEY, None)


def _has_settings_from_before_join(obj, nth):
    """Whether `obj` has the settings for its `nth` cloth that it had when an export found no vertex
    on that cloth. They were then never set for what a join put on it since."""
    left = _plain(obj.get(SETTINGS_WITHOUT_CLOTH_KEY) or {})
    return left.get(str(nth)) == _cloth_numbers_on(obj, nth)


def _vertices_in_group(obj, name):
    vg = obj.vertex_groups.get(name)
    return set() if vg is None else {
        v.index for v in obj.data.vertices if any(g.group == vg.index for g in v.groups)}


def _move_cloth_marks(obj, vertices, nth, new_nth, of_model):
    """Moves the marks that the import put on `vertices` for the `nth` cloth of `obj`, and the
    sigma of the edges between them, to `new_nth`. The vertex `of_model` has their model's
    number."""
    from . import blender_scratch as scratch_mod
    me = obj.data
    stamps = scratch_mod._point_ints(me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
    is_made_here = not stamps or not any(stamps[vi] for vi in vertices)
    for name, data_type in () if is_made_here else (
            ("vtmb_cloth_particle", "INT"), ("vtmb_cloth_side", "INT"),
            ("vtmb_cloth_flip", "BOOLEAN"), (CLOTH_PIN_ATTR, "INT")):
        old, new = (cloth_mod.nth_cloth_name(name, x) for x in (nth, new_nth))
        values = scratch_mod._point_ints(me, old)
        if values is not None:
            if new not in me.attributes:
                me.attributes.new(new, data_type, "POINT")
            _set_points(me, new, "value", 1, {vi: vi for vi in vertices}, [[x] for x in values])
            _set_points(me, old, "value", 1, dict.fromkeys(vertices, 0), [[0]])
    for x in range(new_nth + 1):
        # `author_cloth` ends at the first number without the attribute.
        particle = cloth_mod.nth_cloth_name("vtmb_cloth_particle", x)
        if particle not in me.attributes:
            me.attributes.new(particle, "INT", "POINT")
    if is_made_here:
        return
    old, new = (cloth_mod.nth_cloth_name("vtmb_cloth_sigma", x) for x in (nth, new_nth))
    if old in me.attributes and me.attributes[old].domain == "EDGE":
        sigmas, moved = [0.0] * len(me.edges), [cloth_mod.SIGMA_UNSET] * len(me.edges)
        me.attributes[old].data.foreach_get("value", sigmas)
        for i, e in enumerate(me.edges):
            if vertices.issuperset(e.vertices):
                moved[i], sigmas[i] = sigmas[i], cloth_mod.SIGMA_UNSET
        if new not in me.attributes:
            me.attributes.new(new, "FLOAT", "EDGE")
        me.attributes[old].data.foreach_set("value", sigmas)
        me.attributes[new].data.foreach_set("value", moved)
    home, numbers = (cloth_mod.nth_cloth_name(HOME_PARTICLE_KEY, nth),
                     scratch_mod._point_ints(me, MODEL_ATTR))
    if home in obj and numbers and numbers[of_model] == me.get(MODEL_ATTR):
        obj[cloth_mod.nth_cloth_name(HOME_PARTICLE_KEY, new_nth)] = _plain(obj[home])
        del obj[home]


def _make_own_cloth(obj, vertices, nth, new_nth, of_model, group, pins):
    """`_move_cloth_marks`, with `pins` moved from the vertex group `group` to the new cloth's.
    (`_move_cloth_marks`' arguments after `obj`, `group`, {pin: its weight}, the vertices the new
    cloth's group had, or None where there was none)."""
    from . import blender_scratch as scratch_mod
    _move_cloth_marks(obj, vertices, nth, new_nth, of_model)
    groups, name = obj.vertex_groups, cloth_mod.nth_cloth_name(scratch_mod.PIN_GROUP, new_nth)
    had, active = _vertices_in_group(obj, name) if name in groups else None, groups.active_index
    if had is None:
        groups.new(name=name)
        groups.active_index = active
    weights = {vi: groups[group].weight(vi) for vi in sorted(pins)}
    groups[name].add(list(weights), 1.0, "REPLACE")
    if name != group:
        groups[group].remove(list(weights))
    return (vertices, nth, new_nth, of_model), group, weights, had


def _put_pins_of_garments_back():
    """Undoes what `_make_own_cloth` did to the vertex groups, which `_stamps` leaves out."""
    from . import blender_scratch as scratch_mod
    for obj, _settings, moves, *_rest in _garments_made_cloths:
        groups = obj.vertex_groups
        for (_vertices, _nth, new_nth, _vi), group, weights, had in reversed(moves):
            name = cloth_mod.nth_cloth_name(scratch_mod.PIN_GROUP, new_nth)
            for vi, weight in weights.items():
                groups[group].add([vi], weight, "REPLACE")
            if had is None:
                groups.remove(groups[name])
            elif name != group:
                groups[name].remove([vi for vi in weights if vi not in had])
    _garments_made_cloths.clear()


def _settings_per_cloth(obj):
    """{nth: ({key: value} of the Cloth settings of the `nth` cloth of `obj`, a vertex on it of the
    model that they are of, or None)}"""
    from . import blender_scratch as scratch_mod
    numbers, out = scratch_mod._point_ints(obj.data, MODEL_ATTR), {}
    for nth in scratch_mod.numbers_of_cloths(obj):
        stamps = scratch_mod._point_ints(
            obj.data, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth)) or ()
        keys, model = [cloth_mod.nth_cloth_name(key, nth) for key in (
            *CLOTH_SETTING_KEYS, "vtmb_cloth_flip")], _model_of_settings(obj, nth)
        out[nth] = {key: _plain(obj[key]) for key in keys if key in obj}, next(
            (vi for vi, stamp in enumerate(stamps) if stamp and numbers[vi] == model), None)
    return out


def _keep_own_cloths_of_garments():
    """Moves the marks of `_garments_made_cloths` again once `_put_stamps_back` undid that, since
    their pins stay in the groups of the new cloths. The panel then shows the settings of each."""
    from . import blender_scratch as scratch_mod
    for obj, settings, moves, sigma_args, recorded in _garments_made_cloths:
        for args in sigma_args:
            _take_exported_sigma(obj.data, *args)
        for marks, *_pins in moves:
            _move_cloth_marks(obj, *marks)
        if "vtmb_cloth" not in obj:
            obj["vtmb_cloth"] = 1
        numbers = scratch_mod._point_ints(obj.data, MODEL_ATTR)
        made = recorded.union(marks[2] for marks, *_pins in moves)
        for nth, (values, vi) in settings.items():
            keys = [cloth_mod.nth_cloth_name(key, nth) for key in CLOTH_SETTING_KEYS]
            if (nth in made or _has_settings_from_before_join(obj, nth)
                    or not any(key in obj for key in keys)):
                for key in keys:
                    obj.pop(key, None)
                for key, value in values.items():
                    obj[key] = value
            if numbers and vi is not None and numbers[vi] != _model_of_settings(obj, nth):
                # A copy of the file numbers its models otherwise.
                obj[cloth_mod.nth_cloth_name(SETTINGS_MODEL_KEY, nth)] = numbers[vi]
    _garments_made_cloths.clear()


def _cloth_record(obj, nth):
    """`CLOTH_RECORD_PREFIX` and the settings of the `nth` cloth of `obj` in 49 digits, as long a
    name as Edit Mode has room for."""
    from . import blender_scratch as scratch_mod
    preset, group, *numbers = (
        obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_" + key, nth))
        for key in ("preset", "pin_group", "sigma", "slack", "scale", "bend_sigma"))
    names = preset or "", group or cloth_mod.nth_cloth_name(scratch_mod.PIN_GROUP, nth)
    return "%s%d%s" % (
        CLOTH_RECORD_PREFIX,
        bool(obj.get("vtmb_cloth")) + 2 * scratch_mod.is_flip_normals_on(obj, nth),
        struct.pack(">2I4f", *(zlib.crc32(str(x).encode()) for x in names),
                    *(math.nan if x is None else x for x in numbers)).hex())


def _settings_in_record(obj, record):
    """({key: value or None} of the settings in `record`, under the first cloth's names, whether
    the Cloth box was ticked). The pin group is None where `obj` has none of that name."""
    at = len(CLOTH_RECORD_PREFIX)
    flags, (preset, group, *numbers) = int(record[at]), struct.unpack(
        ">2I4f", bytes.fromhex(record[at + 1:]))

    def named(names, checksum):
        return next((x for x in names if zlib.crc32(x.encode()) == checksum), None)

    return {"vtmb_cloth_preset": named(cloth_mod.PRESETS, preset),
            "vtmb_cloth_pin_group": named(obj.vertex_groups.keys(), group),
            **{"vtmb_cloth_" + key: None if math.isnan(x) else x for key, x in zip(
                ("sigma", "slack", "scale", "bend_sigma"), numbers)},
            "vtmb_cloth_flip": flags // 2}, bool(flags % 2)


def values_in_any_mode(me, name):
    """The integer or boolean attribute `name` of each vertex of `me`, or () without it. In Edit
    Mode only `bmesh` can read it."""
    from . import blender_scratch as scratch_mod
    if not me.is_editmode:
        return scratch_mod._point_ints(me, name) or ()
    verts = bmesh.from_edit_mesh(me).verts
    layer = verts.layers.int.get(name) or verts.layers.bool.get(name)
    return [v[layer] for v in verts] if layer is not None else ()


def _cloth_records(me):
    return [att.name for att in me.attributes if att.name.startswith(CLOTH_RECORD_PREFIX)]


def _recorded_vertices(obj):
    return {vi for name in _cloth_records(obj.data)
            for vi, x in enumerate(values_in_any_mode(obj.data, name)) if x}


def joined_cloth_records(obj):
    """{`_cloth_record`: its vertices} of the settings of the objects joined to `obj`."""
    out, taken = {}, set()
    for name in sorted(set(_cloth_records(obj.data)).difference(obj.get(CLOTH_RECORDS_KEY) or ())):
        vertices = {vi for vi, x in enumerate(values_in_any_mode(obj.data, name)) if x} - taken
        if vertices:
            out[name] = vertices
            taken |= vertices
    return out


def put_cloth_record(obj, nth, vertices=None, left_out=()):
    """Records the settings of the `nth` cloth of `obj` on `vertices`, or on the whole mesh, but
    not on those in `left_out`, in place of what was recorded there."""
    me, record = obj.data, _cloth_record(obj, nth)
    if left_out:
        num = len(bmesh.from_edit_mesh(me).verts if me.is_editmode else me.vertices)
        vertices = (set(range(num)) if vertices is None else vertices) - left_out
    sharers = _mesh_sharers(obj) if me.users > 1 else []
    if any(_cloth_record(o, nth) != record for o in sharers):
        record = RECORD_OF_SEVERAL_OBJECTS
    names = _cloth_records(me)
    if record not in names and names and vertices is None:
        me.attributes[names[0]].name = names[0] = record
    elif record not in names:
        me.attributes.new(record, "BOOLEAN", "POINT")
        names.append(record)
    for name in names:
        if vertices is None and name != record:
            pass
        elif me.is_editmode:
            verts = bmesh.from_edit_mesh(me).verts
            layer = verts.layers.bool[name]
            for vi, v in enumerate(verts):
                if vertices is None or vi in vertices:
                    v[layer] = name == record
        elif vertices is None:
            me.attributes[name].data.foreach_set("value", [True] * len(me.vertices))
        else:
            _set_points(me, name, "value", 1, dict.fromkeys(vertices, 0), [[name == record]])
        if name != record and (vertices is None or not any(values_in_any_mode(me, name))):
            me.attributes.remove(me.attributes[name])
    for o in (obj, *sharers):
        o[CLOTH_RECORDS_KEY] = [record, *(
            x for x in o.get(CLOTH_RECORDS_KEY) or () if x != record and x in _cloth_records(me))]


def _give_garments_recorded_settings(obj):
    """Gives each cloth of `obj` on which nothing but a joined garment is the settings that
    `put_cloth_record` left on the garment, and answers the numbers of those cloths.
    `garments_with_other_settings` names the garments on the others."""
    from . import blender_scratch as scratch_mod
    me, records, out = obj.data, joined_cloth_records(obj), set()
    records.pop(RECORD_OF_SEVERAL_OBJECTS, None)
    numbers, rigid = (scratch_mod._point_ints(me, MODEL_ATTR),
                      scratch_mod.vertices_on_rigid_faces(me)) if records else (None, None)
    for record, vertices in records.items():
        settings, is_box_on = _settings_in_record(obj, record)
        on_cloths = {nth: {vi for vi, stamp in enumerate(scratch_mod._point_ints(
            me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth)) or ()) if stamp} - rigid
                     | scratch_mod.vertices_on_unstamped_cloth(obj, nth)
                     for nth in scratch_mod.numbers_of_cloths(obj)}
        for nth, on_cloth in on_cloths.items():
            here, others = on_cloth & vertices, on_cloth - vertices
            if not here:
                continue
            if not is_box_on:
                if not others and len(on_cloths) == 1:
                    obj["vtmb_cloth"] = 0
                for name in ("vtmb_cloth_particle", "vtmb_cloth_side"):
                    _set_points(me, cloth_mod.nth_cloth_name(name, nth), "value", 1,
                                dict.fromkeys(here if len(on_cloths) > 1 or others else (), 0),
                                [[0]])
                continue
            if others and record != _cloth_record(obj, nth):
                continue
            if not others:
                out.add(nth)
                _put_settings_of_record(obj, nth, settings, here)
                obj[cloth_mod.nth_cloth_name(SETTINGS_MODEL_KEY, nth)] = (
                    numbers[min(here)] if numbers else 0)
            put_cloth_record(obj, nth, vertices)
    return out


def _put_settings_of_record(obj, nth, settings, vertices):
    """`settings`, `_settings_in_record`'s, on `obj` for its `nth` cloth, which `vertices` are on.
    `_make_own_cloth` moves their pins out of the group that the settings have."""
    from . import blender_scratch as scratch_mod
    for key, value in settings.items():
        is_group, key = key == "vtmb_cloth_pin_group", cloth_mod.nth_cloth_name(key, nth)
        if is_group:
            default = cloth_mod.nth_cloth_name(scratch_mod.PIN_GROUP, nth)
            if value and value != (obj.get(key) or default) and not vertices.isdisjoint(
                    _vertices_in_group(obj, value)):
                obj[key] = value
        elif value is not None:
            obj[key] = value
        else:
            obj.pop(key, None)


def _numbers_in_record(obj, record):
    """What a cloth with the settings in `record` is made with, its pins aside."""
    settings, is_box_on = _settings_in_record(obj, record)
    preset, _group, sigma, slack, scale, bend_sigma, flip = settings.values()
    of_preset, slack, scale = cloth_mod.resolve(preset, None, slack, scale)
    return is_box_on, of_preset if sigma is None else sigma, slack, scale, bend_sigma, flip


def _has_settings_of_record(obj, nth, record, vertices):
    """Whether the `nth` cloth of `obj` is made with the settings in `record` and has as pins
    those of `vertices` that the record's pin group holds."""
    from . import blender_scratch as scratch_mod
    group = _settings_in_record(obj, record)[0]["vtmb_cloth_pin_group"]
    pins = _vertices_in_group(obj, group) & vertices if group else set()
    return pins <= scratch_mod._pinned_vertices(obj, nth) and (
        _numbers_in_record(obj, record) == _numbers_in_record(obj, _cloth_record(obj, nth)))


def _garments_made_here(obj):
    """[(`_cloth_record`, its pins, its vertices)] of each garment that was made in Blender, had
    its Cloth box ticked and was joined to `obj`: the parts with a pin and a free vertex that no
    face or common place joins to anything else."""
    from . import blender_scratch as scratch_mod
    me, records, out = obj.data, joined_cloth_records(obj), []
    records.pop(RECORD_OF_SEVERAL_OBJECTS, None)
    if not records:
        return out
    of_file = scratch_mod.vertices_on_rigid_faces(me)
    for nth in itertools.count():
        stamps = scratch_mod._point_ints(
            me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
        if stamps is None:
            break
        of_file |= {vi for vi, stamp in enumerate(stamps) if stamp}
    every = set(range(len(me.vertices)))
    of_file = of_file.union(*(part for part in scratch_mod._connected_parts(me, every, False)
                              if not part.isdisjoint(of_file)))
    parts = scratch_mod._connected_parts(me, every - of_file, True)
    for record, vertices in records.items():
        settings, is_box_on = _settings_in_record(obj, record)
        pins = _vertices_in_group(obj, settings["vtmb_cloth_pin_group"] or "") & vertices
        garment = set().union(*(part for part in parts if part <= vertices
                                and not part.isdisjoint(pins) and not part <= pins))
        if garment and is_box_on:
            out.append((record, pins & garment, garment))
    return out


def _give_garments_made_here_own_cloths(obj, moves):
    """Makes each of `_garments_made_here` a cloth of its own where its settings aren't those of
    the cloth its pins are in, and ticks the Cloth box where the user never set it. It adds what
    `_make_own_cloth` answers to `moves`. On an object with no other cloth, the last garment is
    the first cloth."""
    from . import blender_scratch as scratch_mod
    me, garments = obj.data, _garments_made_here(obj)
    if garments and "vtmb_cloth" not in obj:
        obj["vtmb_cloth"] = 1
    if not obj.get("vtmb_cloth") or not joined_cloth_records(obj):
        return
    if "vtmb_cloth_particle" not in me.attributes:
        me.attributes.new("vtmb_cloth_particle", "INT", "POINT")
    for record, pins, garment in garments:
        in_use = scratch_mod.numbers_of_cloths(obj)
        settings, _is_box_on = _settings_in_record(obj, record)
        group = settings["vtmb_cloth_pin_group"]
        nth = next((x for x in in_use if pins <= scratch_mod._pinned_vertices(obj, x)), None)
        if nth is not None and _has_settings_of_record(obj, nth, record, garment):
            continue
        if (not any(scratch_mod._point_ints(me, "vtmb_cloth_particle"))
                and scratch_mod.vertices_on_unstamped_cloth(obj) <= garment):
            obj.pop("vtmb_cloth_pin_group", None)
            if group != scratch_mod.PIN_GROUP:
                obj["vtmb_cloth_pin_group"] = group
            continue
        if nth or len(in_use) >= MAX_CLOTHS_PER_MODEL:
            continue
        new_nth = next(x for x in itertools.count(1) if x not in in_use
                       and cloth_mod.nth_cloth_name(HOME_PARTICLE_KEY, x) not in obj)
        moves.append(_make_own_cloth(obj, garment, 0, new_nth, min(garment), group, pins))
        _put_settings_of_record(obj, new_nth, settings, garment)
        obj[cloth_mod.nth_cloth_name(SETTINGS_MODEL_KEY, new_nth)] = 0
        put_cloth_record(obj, new_nth, garment)


def _text_of_record(obj, record):
    """`_cloth_settings_text` of the settings in `record`, a `_cloth_record`."""
    settings, is_box_on = _settings_in_record(obj, record)
    preset, group, sigma, slack, scale, bend_sigma, _flip = settings.values()
    if not is_box_on:
        return "the Cloth box unticked"
    of_preset, slack, scale = cloth_mod.resolve(preset, None, slack, scale)
    sigma = of_preset if sigma is None else sigma
    return "%s, pin group %r" % (_cloth_settings_text(
        preset, scale, slack, (sigma, sigma), bend_sigma), str(group or ""))


def give_joined_garments_own_cloths(objs, m=None):
    """Makes each garment that a join brought to one of `objs` a cloth of its own there, with the
    settings of its file, where these differ from the object's: a join keeps the marks on the
    garment's vertices and drops its object's settings. One made in Blender gets those its object
    had, which the panel recorded. One stays where a face joins it to another or the object has
    `MAX_CLOTHS_PER_MODEL`. Answers [(object name, model name)] of those whose settings aren't the
    ones the object had."""
    rows = []
    for obj in objs:
        me = obj.data
        if obj.library is not None or me.library is not None or _mesh_sharers(obj):
            continue
        garments, moves, sigma_args = [], [], []
        _give_garments_made_here_own_cloths(obj, moves)
        if not obj.get("vtmb_cloth"):
            continue
        recorded = _give_garments_recorded_settings(obj)
        for nth in itertools.count() if MODEL_ATTR in me.attributes else ():
            if cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth) not in me.attributes:
                break
            garments += _give_garments_own_cloths(obj, nth, m, moves, sigma_args)
        rows += [(obj.name, name) for name, has_other_settings in garments if has_other_settings]
        recorded |= _give_garments_recorded_settings(obj) if garments else set()
        if garments or recorded or moves:
            _garments_made_cloths.append(
                (obj, _settings_per_cloth(obj), moves, sigma_args, recorded))
    return rows


def _give_garments_own_cloths(obj, nth, m, moves, sigma_args):
    """`give_joined_garments_own_cloths` for the `nth` cloth of `obj`. Answers [(model name, whether
    the object had other settings)], and puts `_make_own_cloth`'s of each cloth it makes into
    `moves` and `_take_exported_sigma`'s arguments after the mesh into `sigma_args`."""
    from . import blender_scratch as scratch_mod
    me, by_model, out = obj.data, {}, []
    numbers, stamps, tags = (scratch_mod._point_ints(me, name) for name in (
        MODEL_ATTR, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth), "vtmb_orig"))
    rigid = scratch_mod.vertices_on_rigid_faces(me)
    ignored = rigid | scratch_mod.vertices_with_averaged_tags(me).keys()
    own = _model_of_settings(obj, nth)
    # The panel's settings were set after the join for these, whatever model they are from.
    vertices_with_record = _recorded_vertices(obj)
    has_own_settings = vertices_with_record.difference(*joined_cloth_records(obj).values())
    for vi, stamp in enumerate(stamps if numbers and stamps else ()):
        if stamp and vi not in ignored and (numbers[vi] == own or vi not in has_own_settings):
            by_model.setdefault(numbers[vi], []).append(vi)
    if by_model.keys() <= {own}:
        return out
    found = _models_with_cloth({own, *by_model}, m)
    of_user = scratch_mod.vertices_on_unstamped_cloth(obj, nth)
    has_no_settings = needs_settings = nth > 0 and not any(
        cloth_mod.nth_cloth_name(key, nth) in obj for key in (
            HOME_PARTICLE_KEY, *CLOTH_SETTING_KEYS))
    for number in by_model:
        if number in found and (number != own or has_no_settings):
            c = _file_cloth_of(found[number][1], nth, stamps, tags, by_model[number])
            sigma_args.append((c, nth, {vi for vi, x in enumerate(numbers) if x == number}))
            _take_exported_sigma(me, *sigma_args[-1])
    if not needs_settings and own not in by_model and not of_user:
        _name, row0, verts = found.get(own, (None, (), ()))
        c = dict(zip(scratch_mod.numbers_of_file_cloths(obj, len(row0)), row0)).get(nth)
        needs_settings = _has_settings_from_before_join(obj, nth)
        # Settings other than those of the object's own file were set for what is on it now.
        if not needs_settings and (
                c is None or _has_other_settings(c, verts, *_settings_of_cloth(obj, nth))):
            own = max(by_model, key=lambda x: len(by_model[x]))
    # The object has no settings for its `nth` cloth, or those of one that left it.
    if needs_settings:
        own = next((x for x in by_model if x in found), own)
        if own in by_model and own in found:
            name, row0, verts = found[own]
            c = _file_cloth_of(row0, nth, stamps, tags, by_model[own])
            group_key = cloth_mod.nth_cloth_name("vtmb_cloth_pin_group", nth)
            group = obj.get(group_key)
            out.append((name, vertices_with_record.isdisjoint(by_model[own]) and (
                has_no_settings
                or _has_other_settings(c, verts, *_settings_of_cloth(obj, nth)))))
            _give_settings_of_file(obj, nth, own, c, verts, set(by_model[own]))
            if group and not _vertices_in_group(obj, group).isdisjoint(by_model[own]):
                obj[group_key] = group
    settings, default = _settings_of_cloth(obj, nth), cloth_mod.nth_cloth_name(
        scratch_mod.PIN_GROUP, nth)
    group = str(obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_pin_group", nth)) or default)
    parts = scratch_mod._connected_parts(me, set(range(len(me.vertices))) - rigid, False)
    of_user -= scratch_mod.unpinned_vertices_joined_by_face(obj, nth)
    records = joined_cloth_records(obj).items()
    for number, vertices in by_model.items():
        if number == own or number not in found:
            continue
        garment = set().union(*(part for part in parts if not part.isdisjoint(vertices)))
        if not garment.isdisjoint(of_user) or any(
                not garment.isdisjoint(vs) for x, vs in by_model.items() if x != number):
            continue
        pins, name_of_pins = _vertices_in_group(obj, group), group
        is_held = not pins.isdisjoint(garment)
        if not is_held:
            pins, name_of_pins = _vertices_in_group(obj, default), default
        name, row0, verts = found[number]
        c = _file_cloth_of(row0, nth, stamps, tags, vertices)
        record = next((x for x, vs in records if not vs.isdisjoint(vertices)), None)
        has_other_settings = _has_other_settings(c, verts, *settings) if record is None else (
            record != _cloth_record(obj, nth))
        if (pins.isdisjoint(garment) or garment <= pins or is_held and not has_other_settings):
            continue
        in_use, is_own = scratch_mod.numbers_of_cloths(obj), number == me.get(MODEL_ATTR)
        # `numbers_of_file_cloths` pairs several of one model with the file's by their order.
        if len(in_use) >= MAX_CLOTHS_PER_MODEL or is_own and sum(
                k.startswith(HOME_PARTICLE_KEY) for k in obj.keys()) > 1:
            continue
        new_nth = next(x for x in itertools.count(1) if x not in in_use
                       and cloth_mod.nth_cloth_name(HOME_PARTICLE_KEY, x) not in obj)
        # The model's rigid faces have copies of its pins.
        garment |= {vi for vi, x in enumerate(numbers) if x == number}
        moves.append(_make_own_cloth(
            obj, garment, nth, new_nth, vertices[0], name_of_pins, pins & garment))
        _give_settings_of_file(obj, new_nth, number, c, verts, garment)
        out.append((name, has_other_settings and record is None))
    return out


def garments_with_other_settings(obj, cloths, m=None):
    """[(number of garments, settings written, [(model name, its own settings)], whether a part of
    it was made in Blender)] for each of `cloths`, `author_cloth`'s "models", with a garment
    joined to `obj` that has other settings in its file, or with such a part beside a file's cloth.
    A model that `_models_with_cloth` finds in none is (None, None). The name is "" for the
    settings that a garment had as an object of its own, by `joined_cloth_records`."""
    from . import blender_import
    from . import blender_scratch as scratch_mod
    me, out = obj.data, []
    numbers, tags = (scratch_mod._point_ints(me, name) for name in (MODEL_ATTR, "vtmb_orig"))
    recorded, records = _recorded_vertices(obj), joined_cloth_records(obj)
    unrecorded = {x for vi, x in enumerate(numbers or [0] * len(me.vertices))
                  if vi not in recorded}
    for nth, models, preset, scale, slack, sigma, bend_sigma in cloths:
        own = _model_of_settings(obj, nth)
        # The settings of `obj` are the user's for the model it has them from.
        joined = (models - {own}) & unrecorded
        found = _models_with_cloth(joined, m)
        # A garment separated and exported without a donor keeps the number of its body's model.
        has_unread_garment = (own in models and own == (me.get(MODEL_ATTR) or 0)
                              and _has_settings_from_before_join(obj, nth))
        others = [(None, None)] * (len(joined - found.keys()) + has_unread_garment)
        stamps = scratch_mod._point_ints(me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
        on_it = scratch_mod.vertices_on_unstamped_cloth(obj, nth) | {
            vi for vi, stamp in enumerate(stamps or ()) if stamp}
        others += [(None, None) if record == RECORD_OF_SEVERAL_OBJECTS else
                   ("", _text_of_record(obj, record)) for record, vertices in records.items()
                   if not on_it.isdisjoint(vertices) and (
                       record == RECORD_OF_SEVERAL_OBJECTS
                       or not _has_settings_of_record(obj, nth, record, vertices))]
        for number, (name, row0, verts) in found.items():
            c = _file_cloth_of(row0, nth, stamps, tags, [
                vi for vi, x in enumerate(numbers) if x == number and stamps[vi]])
            if _has_other_settings(c, verts, scale, slack, sigma, bend_sigma):
                r = blender_import.stamp_cloth_settings({}, c, verts)
                others.append((name, _cloth_settings_text(
                    r.preset, r.scale, r.slack,
                    None if sigma is None else (r.sigma_min, r.sigma), _bend_sigma(c))))
        made_here = set() if own not in models or own != me.get(MODEL_ATTR) else (
            scratch_mod.vertices_on_unstamped_cloth(obj, nth)
            - scratch_mod.unpinned_vertices_joined_by_face(obj, nth) - recorded)
        has_part_made_here = bool(made_here) and any(
            not part.isdisjoint(made_here) and not any(stamps[vi] for vi in part)
            for part in scratch_mod._connected_parts(me, range(len(me.vertices)), False))
        if others or has_part_made_here:
            out.append((len(models), _cloth_settings_text(
                preset, scale, slack, None if sigma is None else (sigma, sigma), bend_sigma),
                others, has_part_made_here))
    return out


def leave_one_number_per_cloth_vertex(objs):
    """An export of an earlier version stamped a cloth separated from a mesh with several under
    the first one's names as well as its own. Those stamps, which are the file's, go to its own
    names, where its pin group and settings are."""
    from . import blender_scratch as scratch_mod
    for me in {_scene_mesh(obj) for obj in objs}:
        first = scratch_mod._point_ints(me, "vtmb_cloth_particle")
        models = scratch_mod._point_ints(me, MODEL_ATTR) or [0] * len(me.vertices)
        for nth in itertools.count(1) if first and me.library is None else ():
            own = scratch_mod._point_ints(me, cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
            if own is None:
                break
            is_only_first = {model for model, a, b in zip(models, first, own) if a and not b}
            both = {vi: vi for vi, (model, a, b) in enumerate(zip(models, first, own))
                    if a and b and model not in is_only_first}
            for name in ("vtmb_cloth_particle", "vtmb_cloth_side", "vtmb_cloth_flip"):
                values = scratch_mod._point_ints(me, name) if both else None
                if values is not None:
                    _set_points(me, cloth_mod.nth_cloth_name(name, nth), "value", 1, both,
                                [[x] for x in values])
                    _set_points(me, name, "value", 1, dict.fromkeys(both, 0), [[0]])


def tick_boxes_of_joined_cloth(objs):
    """Ticks the Cloth box an export unticked on each of `objs` that a pinned piece of cloth of
    another model was joined to since. A box the user unticked stays as it is, and so does this
    one where an export found the piece's own unticked by the user."""
    from . import blender_scratch as scratch_mod
    for obj in objs:
        me, att = _scene_mesh(obj), obj.data.attributes.get(BOX_OFF_ATTR)
        if CLOTH_UNTICKED_KEY in obj and not obj.get("vtmb_cloth"):
            off = {vi for vi, x in enumerate(att.data) if x.value} if att else set()
            if (scratch_mod.vertices_of_other_models(obj.data)
                    & scratch_mod.vertices_on_pinned_cloth(obj)) - off:
                obj["vtmb_cloth"] = 1
        elif me.library is None and scratch_mod.has_cloth_with_box_off(obj):
            att = me.attributes.get(BOX_OFF_ATTR) or me.attributes.new(
                BOX_OFF_ATTR, "BOOLEAN", "POINT")
            att.data.foreach_set("value", [True] * len(me.vertices))
        if obj.get("vtmb_cloth"):
            obj.pop(CLOTH_UNTICKED_KEY, None)
            if me.library is None and BOX_OFF_ATTR in me.attributes:
                me.attributes.remove(me.attributes[BOX_OFF_ATTR])


def needs_cloth(mo, obj):
    """Whether the Cloth box is ticked on the object of a file model that has no cloth."""
    return not mo.cloths and bool(obj.get("vtmb_cloth"))


def add_scene_cloth(d, m, source, numbering, revised, donor_faces, drops, appended, scale,
                    remade, kept_models):
    """`author_cloth` over every model the file gives no cloth, every one of `remade` and
    every appended one, after `drop_meshes`. ([{object, name, model, redeal, ...}],
    [(object name, why it got none)]), `redeal` naming the bound meshes by the donor's
    numbering. A model in `kept_models` has the file's mesh, so it gets none either."""
    jobs, left = [], []
    for (bi, mi), obj in sorted(model_objects_with_stale(m, source).items()):
        mo = m.bodyparts[bi].models[mi]
        # A rebuilt model's meshes of new slots follow the file's.
        meshes = numbering[(bi, mi)][0] if (bi, mi) in numbering else mo.meshes
        kept = [k for k in range(len(meshes)) if k not in drops.get((bi, mi), ())]
        if not (needs_cloth(mo, obj) or (bi, mi) in remade) or not kept:
            continue
        if (bi, mi) in kept_models:
            left.append((obj.name, "the model is written as the file has it, which has none"))
            continue
        if (bi, mi) in numbering:
            origins = [numbering[(bi, mi)][0][k] for k in kept]
            tris = [revised[(bi, mi, k)] for k in kept]
        elif len(obj.data.vertices) != mo.numvertices or mo.filetype in mdl_mod.QUANT_MAX:
            left.append((obj.name, "the file's own mesh was written in place of the scene's"))
            continue
        else:
            spans = [(mo.meshes[k].vertexoffset, mo.meshes[k].numvertices) for k in kept]
            origins = [range(o, o + n) for o, n in spans]
            drawn = list(donor_faces[(bi, mi)].elements()) if (bi, mi) in donor_faces else []
            tris = [[tuple(c - o for c in t) for t in drawn if o <= t[0] < o + n]
                    for o, n in spans]
        if not any(tris):
            left.append((obj.name, "no .dx80.vtx of this model says which triangles it draws"))
            continue
        jobs.append((bi, mi, obj, mo.name, origins, tris, kept, 1.0))
    for x in appended:
        bi, runs = x["bodypart"], range(len(x["origins"]))
        jobs.append((bi, 0, x["object"], x["object"].name + ".smd", x["origins"],
                     [revised[(bi, 0, k)] for k in runs], runs, scale))
    out = []
    for bi, mi, obj, model, origins, tris, kept, unit in jobs:
        got = author_cloth(d, bi, mi, obj, origins, tris, unit)
        if got is not None:
            out.append(dict(got, object=obj, name=obj.name, model=model,
                            other_settings=garments_with_other_settings(obj, got["models"], m),
                            redeal=set((bi, mi, kept[k]) for k in got["meshes"])))
    return out, left


def _triangle_places(obj, scale, points):
    """How many triangles of `obj` have their corners on each set of the `points`, a KDTree in
    the file's units, None standing for a corner on none. A lining lies on the faces it lines."""
    at = []
    for v in obj.data.vertices:
        point, _i, distance = points.find(v.co / scale)
        at.append(tuple(point) if distance <= build_mod.PLACED_POSITION_TOL else None)
    obj.data.calc_loop_triangles()
    return collections.Counter(frozenset(at[vi] for vi in t.vertices)
                               for t in obj.data.loop_triangles)


def is_placed_as_in_file(m, obj, scale):
    """Whether each vertex of the mesh object `obj` stands at a vertex of `m`."""
    from . import blender_scratch as scratch_mod
    at = [v.pos for _bi, _mi, _bp, mo in mesh_mod.models_of(m) for v in m.vertices(mo)]
    points = scratch_mod.kdtree_of(at)
    return bool(at) and all(
        points.find(v.co / scale)[2] <= build_mod.PLACED_POSITION_TOL for v in obj.data.vertices)


def faces_written_twice(m, source, kept_models, donor_faces, appended, scale):
    """[(object, other object, count)] for each model of `kept_models`, written as the file has
    it, that has faces `object` lacks and `other object`, of another bodypart, has in the same
    place. The engine draws one model of each bodypart."""
    found, out = mesh_objects(m, source), []
    others = [(key[0], obj, 1.0) for key, obj in sorted(found.items()) if key not in kept_models]
    others += [(None, x["object"], scale) for x in appended]
    for bi, mi in sorted(kept_models):
        obj, tris = found.get((bi, mi)), donor_faces.get((bi, mi))
        if obj is None or not tris:
            continue
        verts = m.vertices(m.bodyparts[bi].models[mi])
        points = mathutils.kdtree.KDTree(len(verts))
        for i, v in enumerate(verts):
            points.insert(v.pos, i)
        points.balance()
        at = [tuple(points.find(v.pos)[0]) for v in verts]
        gone = collections.Counter(frozenset(at[i] for i in t) for t in tris.elements())
        gone -= _triangle_places(obj, 1.0, points)
        for bodypart, other, unit in others if gone else ():
            n = 0 if bodypart == bi else sum(
                (gone & _triangle_places(other, unit, points)).values())
            if n:
                out.append((obj.name, other.name, n))
    return out


def needs_new_particles(obj, pv, nth):
    """True when a face edge runs from a pinned vertex to a free one and either end stands
    where no particle does, `pv` being each particle's Blender vertex and `nth` the number of
    their cloth in the scene."""
    from . import blender_scratch as scratch_mod
    place = cloth_mod.joined_places([tuple(v.co) for v in obj.data.vertices])
    stamps = scratch_mod.stamped_particles(obj, nth) or ()

    def places_of_particles(vs):
        own = {stamps[v] for v in vs if v < len(stamps) and stamps[v]}
        return {place[v] for v in vs} | {place[v] for v, x in enumerate(stamps) if x in own}

    pinned = places_of_particles(scratch_mod._pinned_vertices(obj, nth))
    held = places_of_particles(pv)
    return any((place[a] in pinned) != (place[b] in pinned)
               and not (place[a] in held and place[b] in held)
               for p in obj.data.polygons for a, b in p.edge_keys)


def _num_particles(cl):
    """The number of particles of each cloth object in row 0 of `cl`."""
    return [struct.unpack_from("<i", cl["data"], at + 4)[0] for _k, at in _cloth_slots(cl)]


def drop_generated_cloth(d, m, source, cloth_was, written):
    """Takes out each cloth object an export generated whose pin group has changed, and each one
    `has_pinned_part_file_lacks` is true for, and its entry out of `cloth_was`. ({(bodypart,
    model)} for `add_scene_cloth` to make again, {(bodypart, model, mesh)} it bound). Only models
    in `written` have the triangles for it, and one written with the file's mesh keeps its cloth.

    `cloth_repin` can pin only the file's own particles, and a part no pin reached before
    has none."""
    from . import blender_scratch as scratch_mod
    found, again, bound = mesh_objects(m, source), set(), set()
    models = {(b, i): mo for b, i, _bp, mo in mesh_mod.models_of(m)}
    for key in dict.fromkeys(e["key"] for e in cloth_was):
        obj, edits = found.get(key), [e for e in cloth_was if e["key"] == key]
        if (obj is None or key not in written or not obj.get("vtmb_cloth")
                or any(e["scene"] is None or e["kept"] for e in edits)):
            continue
        extra = d.bodyparts[key[0]].kids[key[1]].extra
        cl = extra["cloth"]
        pvs = [cloth_mod.unpack_object(cl["data"], at)["pv"] for _k, at in _cloth_slots(cl)]
        if not (obj.get("vtmb_cloth_generated") and any(
                    e["repin"] or needs_new_particles(
                        obj, [e["scene"][0][v] for v in pvs[e["index"]]], e["nth"])
                    for e in edits)
                or scratch_mod.has_pinned_part_file_lacks(obj, [
                    c.numparticles for c in models[key].cloths if c.row == 0])):
            continue
        bound |= set(key + (k,) for k in cl["meshes"])
        extra["cloth"] = None
        again.add(key)
        cloth_was[:] = [e for e in cloth_was if e["key"] != key]
    return again, bound


def stamp_added_cloth(added):
    """What an import stamps beside a cloth object: the addon version, which says how to read
    the pin group, and per vertex of a two-sided sheet the flip bit and the side. With them
    `vtmb_cloth_generated`, for `rebuild_cell`."""
    from . import blender_import
    for x in added:
        x["object"]["vtmb_addon_version"] = blender_import._addon_version()
        x["object"]["vtmb_cloth_generated"] = 1
        if x["flips"] is None:
            continue
        me = _scene_mesh(x["object"])
        att = me.attributes.new("vtmb_cloth_flip", "BOOLEAN", "POINT")
        flips = [x["flips"].get(vi, False) for vi in range(len(me.vertices))]
        att.data.foreach_set("value", flips)
        att = me.attributes.new("vtmb_cloth_side", "INT", "POINT")
        att.data.foreach_set("value", [1 if x else -1 for x in flips])


def cloth_pin_why(cl, pinned, npart):
    """Why this object's pin edit cannot be written, or None where it can. A scene older
    than `CLOTH_PIN_VERSION` never reaches it: `old_imports` refuses it."""
    slots = _cloth_slots(cl)
    if len(slots) > 1 and None in [build_mod._object_end(cl["data"], at) for _k, at in slots]:
        return "nothing tells where in the file the data of the model's other cloth ends"
    if not pinned:
        return "the pin group pins no particle, so every particle would be free"
    if len(pinned) >= npart:
        return "the pin group pins every one of the %d particles, so nothing would move" % npart
    return None


def cloth_scene(m, mo, me, cmap=None):
    """(Blender vertex per written vertex, rest position per written vertex, rest position
    per Blender vertex, each mesh's written `vertexoffset`), or None.

    `cmap` is `rebuild_cell`'s map for a model the geometry rebuild wrote. A carried vertex
    rests where the donor had it, so a particle the scene moved still reads as moved; an
    added vertex, or any vertex of a regenerated object, rests where it is written.
    """
    if cmap is None:
        if len(me.vertices) != mo.numvertices:
            return None
        pos = [v.pos for v in m.vertices(mo)]
        return (range(len(pos)), pos, pos, [ms.vertexoffset for ms in mo.meshes])
    vertex, rest = cmap["vertex"], list(cmap["written"])
    offsets, at = [], 0
    for n in cmap["runs"]:
        offsets.append(at)
        at += n
    carry = cmap["carry"]
    if carry is not None and not cmap["regenerated"]:
        donor = m.vertices(mo)
        for k, w0 in enumerate(offsets):
            if k >= len(mo.meshes):
                break
            ms, cm = mo.meshes[k], carry[k]
            for j in range(cmap["runs"][k]):
                o = j if cm is None else cm[j]
                if o is not None and o < ms.numvertices:
                    rest[w0 + j] = donor[ms.vertexoffset + o].pos
    rest_b = [tuple(v.co) for v in me.vertices]
    for x, vi in enumerate(vertex):
        rest_b[vi] = rest[x]
    return vertex, rest, rest_b, offsets


def kept_cloth_scene(m, mo, obj, by_tags):
    """`cloth_scene`'s answer for a model written with the file's mesh, whose object may hold
    other vertices, and the file vertices found in the object: by their tags, or by index
    where it carries none and as many vertices as the file. The others get an index past the
    object's last vertex and a position nothing else has."""
    from . import blender_scratch as scratch_mod
    me, pos = obj.data, [v.pos for v in m.vertices(mo)]
    ident = scratch_mod.identity_map(obj, me) if by_tags else {}
    if ident is None:
        ident = {v: v for v in range(len(pos))} if len(me.vertices) == len(pos) else {}
    n = len(me.vertices)
    vertex = [ident.get(v, n + v) for v in range(len(pos))]
    rest_b = [(1e9 + i, 0.0, 0.0) for i in range(n + len(pos))]
    for v, b in ident.items():
        if v < len(pos):
            rest_b[b] = pos[v]
    return (vertex, pos, rest_b, [ms.vertexoffset for ms in mo.meshes]), ident


def model_objects_with_stale(m, source):
    """`mesh_objects`, plus the object of each model whose object is ignored for its stale
    stamps. The Cloth box is a setting of the object, so it counts for these too."""
    found = mesh_objects(m, source)
    stale = {k: _one_model(objs) for k, objs in _model_claims(m, source).items()
             if k not in found}
    found.update((k, o) for k, o in stale.items()
                 if o is not None and o.as_pointer() in _ignored_stale_objects)
    return found


def remove_cloth(d, m, source):
    """Takes the cloth object off every model whose scene object has the Cloth box unticked.

    The import stamps `vtmb_cloth` 1 on a model carrying cloth and the box writes 0, and a
    scene imported before the stamp carries no key, which `old_imports` refuses. Only the
    cloth object goes -- the
    collision capsules and spheres name bones and no vertex, and the gather at
    `StudioRender 0x2c014a00` collides them with every cloth object of the model, so they
    stay where the file has them. With no cloth left the mesh binding arrays at
    `mstudiomesh_t +0x30..+0x38` emit zero and `studiohdr_t.flags` 0x400 clears.

    The box is a setting of the object, so it counts for a model written with the file's
    mesh too, one whose object is ignored for its stale stamps included.

    Answers one (object, model, objects, rows, meshes) per model whose cloth went.
    """
    found = model_objects_with_stale(m, source)
    out = []
    for bi, mi, _bp, mo in mesh_mod.models_of(m):
        rec = d.bodyparts[bi].kids[mi]
        cl = rec.extra.get("cloth")
        obj = found.get((bi, mi))
        if not cl or obj is None or obj.get("vtmb_cloth", 1):
            continue
        rec.extra["cloth"] = None
        out.append((obj.name, mo.name, len(cl["slots"]), cl["rows"], len(cl["meshes"])))
    return out


def cloth_bumpmaps(m, content):
    """The cloth-bound meshes of a written file whose material carries a `$bumpmap`.

    Answers (hits, unread). A hit is (model name, mesh index, bumped materials, own,
    records) over row 0's bound vertices: `own` counts those whose +0x38 names the
    particle's own normal, where the shader's tangent equals the normal and the bump map
    has no visible effect, and `records` those naming a blend record, which only a donor's
    own object carries and which draws the bump frame turned 90 degrees from the rigid
    vertices' (both seen in game, task-vtmb-cloth-blend-table.md). `unread` is every cloth
    material no content root resolves, so its `$bumpmap` is unknown. Every skin family is
    read, since a family swaps the material at runtime. Nothing is written differently for
    a hit -- the export generates no blend record (`cloth.one_to_one`).
    """
    fams = m.skins or [list(range(len(m.materials)))]
    hits, unread, bump = [], [], {}
    for _bi, _mi, _bp, mo in mesh_mod.models_of(m):
        size = {c.col: c.numparticles for c in mo.cloths if c.row == 0}
        for ms in mo.meshes:
            if not ms.clothbind or not ms.clothbind[0]:
                continue
            names = sorted({m.materials[f[ms.material]] for f in fams
                            if 0 <= ms.material < len(f)
                            and 0 <= f[ms.material] < len(m.materials)})
            for name in names:
                if name in bump:
                    continue
                blob = None
                for stem in paths_mod.material_stems(name, m.material_paths):
                    blob = content.read(stem + ".vmt")
                    if blob is not None:
                        break
                bump[name] = (None if blob is None
                              else paths_mod.vmt_value(blob, "$bumpmap") is not None)
                if blob is None:
                    unread.append(name)
            bumped = [n for n in names if bump[n]]
            if not bumped:
                continue
            nrm = (ms.clothnormal or [{}])[0]
            own = sum(1 for v, (col, _p, _f) in ms.clothbind[0].items()
                      if nrm.get(v, 0) < size.get(col, 0))
            hits.append((mo.name, ms.index, bumped, own, len(ms.clothbind[0]) - own))
    return hits, unread


def cloth_edits(m, source, d, rebuilt=None, kept=()):
    """What each cloth-bound model's scene says that its donor bytes do not.

    One entry per cloth object in row 0 of each model, "index" being its place there: which of
    the three authored numbers moved, how many particles sit somewhere else than the file
    compiled them at, and the reason the object cannot be spoken for at all. Where that reason
    is the whole model's, the model has one entry. Split from the write so the same comparison
    reports the narrowing when the write is off -- a cloth object left describing the geometry
    it was compiled against simulates the old garment, and nothing on screen says so.

    `rebuilt` is {(bodypart, model): `edits["cloth_map"]`} for every model this export's
    geometry rebuild wrote, whose cloth object names the written numbering. A model in `kept`
    is written with the file's mesh and cloth object, and gets an entry only where a setting
    of the cloth panel differs from that object's, or where `unmatched` says that no scene
    vertex is known to be one of the file's, so the per-edge sigmas, flips and pins can't be
    compared.
    """
    from . import blender_scratch as scratch_mod
    found = model_objects_with_stale(m, source)
    out = []
    for bi, mi, _bp, mo in mesh_mod.models_of(m):
        rec = d.bodyparts[bi].kids[mi]
        cl = rec.extra.get("cloth")
        if not cl:
            continue
        obj = found.get((bi, mi))
        e = {"key": (bi, mi), "model": mo.name, "object": obj.name if obj else None,
             "why": None, "scale": None, "sigma": None, "slack": None, "moved": 0,
             "springs": 0, "flattens": False, "sigma_edges": 0,
             "flips": [], "flips_other": [], "num_flips_on_others": 0,
             "pins": None, "pins_why": None,
             "repin": False, "scene": None, "nth": 0, "index": 0,
             "rebuilt": (bi, mi) in (rebuilt or {}), "kept": (bi, mi) in kept,
             "unmatched": False, "unpinned": 0}
        slots, ident = _cloth_slots(cl), None
        if obj is None:
            e["why"] = "no mesh object in the scene belongs to this model"
        elif not slots:
            e["why"] = "the file's cloth table names no object in row 0"
        elif not obj.get("vtmb_cloth", 1):
            # `remove_cloth` takes it out where Cloth from the scene is on, so this is
            # reached only with that option off.
            e["why"] = ("the Cloth box is off and Cloth from the scene is off, so the "
                        "file's cloth object stays")
        elif e["kept"]:
            e["scene"], ident = kept_cloth_scene(
                m, mo, obj, obj.as_pointer() not in _ignored_stale_objects)
        else:
            e["scene"] = cloth_scene(m, mo, obj.data, (rebuilt or {}).get((bi, mi)))
            if e["scene"] is None:
                e["why"] = ("the scene holds %d vertices where the file's model has %d and no "
                            "geometry rebuild wrote this model, so nothing says which scene "
                            "vertex a particle anchors on"
                            % (len(obj.data.vertices), mo.numvertices))
        if e["scene"] is None:
            out.append(e)
            continue
        numbers = scratch_mod.numbers_of_file_cloths(obj, len(slots))
        for index, (nth, slot) in enumerate(zip(numbers, slots)):
            out += _edits_of_cloth({**e, "index": index, "nth": nth}, obj, cl, slot, ident)
    return out


def _edits_of_cloth(e, obj, cl, slot, ident):
    """[`e`, `cloth_edits`' entry of the cloth object at `slot`, with what the scene says of it],
    or [] for one in a kept model that the scene has no edit of. `ident` is
    `kept_cloth_scene`'s."""
    from . import blender_scratch as scratch_mod
    me, nth, (slot_k, at) = obj.data, e["nth"], slot
    vertex, rest, rest_b, offsets = e["scene"]
    named = {key: obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_" + key, nth))
             for key in ("preset", "scale", "slack", "sigma", "pin_group")}
    scale_f, npart, nfix, ns0, _spoff, pv, springs = _cloth_header(cl["data"], at)
    if not springs or not pv:
        e["why"] = "the file's cloth object carries no springs or no particle map"
        return [e]
    if any(v >= len(vertex) for v in pv):
        e["why"] = ("the file's cloth object names a vertex past the %d this model "
                    "writes" % len(vertex))
        return [e]
    pv_b = [vertex[v] for v in pv]
    was = [rest[v] for v in pv]
    r = cloth_mod.recover(scale_f, springs, ns0, was)
    preset = str(named["preset"] or "") or None
    if preset is not None and preset not in cloth_mod.PRESETS:
        e["why"] = "the object names cloth preset %r, which is not one of the 17" % preset
        return [e]
    # The panel's own number first, then the preset it names, then the panel's fallbacks:
    # the import stamps numbers or a preset with the box. A preset's `sigma` is a mean over
    # a whole garment's objects and is not this object's number, so it is never a source here.
    # Older imports stamped a model's first cloth alone, and the others keep the file's.
    want_scale, want_slack = named["scale"], named["slack"]
    if preset or ("vtmb_cloth" in obj if not e["index"] else
                  any(x is not None for x in named.values())):
        _sigma, want_slack, want_scale = cloth_mod.resolve(preset, None, want_slack, want_scale)
    want_sigma = named["sigma"]
    if want_scale is not None and abs(float(want_scale) - scale_f) > CLOTH_TOL:
        e["scale"] = (scale_f, float(want_scale))
    if want_slack is not None and r.slack is not None \
            and abs(float(want_slack) - r.slack) > CLOTH_TOL:
        e["slack"] = (r.slack, float(want_slack))
    # Of a varying sigma, `r.sigma` is the highest.
    if want_sigma is not None and r.sigma is not None \
            and (not r.uniform or abs(float(want_sigma) - r.sigma) > CLOTH_TOL):
        e["sigma"] = (r.sigma, float(want_sigma))
        # 39 of the corpus's 150 objects carry a sigma that varies spring by spring and
        # the panel holds one number, so writing it replaces the variation.
        e["flattens"] = not r.uniform
    # The mesh's own per-edge sigma, which is what stops a re-export flattening the 28
    # of 59 shipped row-0 objects that vary it. A whole-object number set in the panel
    # wins over it and is what `flattens` reports.
    if want_sigma is None:
        e["sigma_edges"] = sum(
            1 for q, v in cloth_sigma_edges(obj, pv_b, springs, ns0, rest_b, nth).items()
            if abs(v - (springs[q][2] - springs[q][3]) / 2.0) > CLOTH_TOL)
    if e["kept"]:
        flips = (cloth_flip_bits(obj, [ident.get(v, 0) for v in range(len(vertex))], nth)
                 if ident else None)
        e["flips"] = [x for x in cloth_flip_moves(cl, offsets, flips, slot_k % cl["cols"])[0]
                      if offsets[x[0]] + x[1] in ident]
        pins = cloth_pin_set(obj, pv_b, npart, nth)
        e["repin"] = pins is not None and pins[0] != {q for q in range(nfix)
                                                      if q < len(pv) and pv[q] in ident}
        e["why"] = "the model is written as the file has it"
        pin_group = str(named["pin_group"]
                        or cloth_mod.nth_cloth_name(scratch_mod.PIN_GROUP, nth))
        # That holds for the model, so its first cloth alone says it.
        e["unmatched"] = not ident and not e["index"] and (
            obj.vertex_groups.get(pin_group) is not None
            or any(me.attributes.get(cloth_mod.nth_cloth_name(a, nth)) is not None
                   for a in ("vtmb_cloth_sigma", "vtmb_cloth_flip")))
        return [e] if (e["scale"] or e["slack"] or e["sigma"] or e["sigma_edges"] or e["flips"]
                       or e["repin"] or e["unmatched"]) else []
    e["moved"] = sum(1 for v, w in zip(pv_b, was)
                     if _d2(tuple(me.vertices[v].co), w) > CLOTH_MIN_D2)
    e["springs"] = len(springs)
    # The scene's flip and the scene's pin set, which are what the panel draws and what
    # the donor path read nowhere until now, both read through the written numbering.
    flips, col = cloth_flip_bits(obj, list(vertex), nth), slot_k % cl["cols"]
    e["flips"], e["flips_other"] = cloth_flip_moves(cl, offsets, flips, col)
    e["num_flips_on_others"] = num_flips_on_other_cloths(cl, offsets, vertex, flips, col)
    e["pins"] = cloth_pin_set(obj, pv_b, npart, nth)
    if e["pins"] is not None and e["pins"][0] != set(range(nfix)):
        e["pins_why"] = cloth_pin_why(cl, e["pins"][0], npart)
        e["repin"] = e["pins_why"] is None
    return [e]


def cloth_refit(moved, a, b, d2_was, d2_now):
    """Whether a spring's `rest2` is refitted: one of its particles moved, and it has a
    direction to carry.

    It keys off the particle set `cloth_edits` counts `moved` with and never off the
    spring's own separation. A squared displacement is quadratic in a position error where
    a difference of two squared separations is linear in it, so one absolute tolerance over
    both is two different sensitivities: on a filetype-1 donor, whose packed positions
    decode to a different float32 than the ones the file was authored from, the per-vertex
    test reads about 1e-12 and the per-spring one about 4e-6, and any cloth edit at all then
    refit 2340 of bilttablea's 2657 rest lengths against positions nothing wrote (BUGS 153).
    """
    return (a in moved or b in moved) and d2_was > CLOTH_MIN_D2


def apply_cloth(d, m, source, edits=None):
    """Each model's row-0 cloth objects rewritten in place from the scene.

    `scale` at +0x00, each spring's `w0`/`w1` from the panel's sigma with the file's own
    mass split kept, and `rest2` refitted on the springs whose own particles the scene
    moved -- and on no others, whatever the arithmetic says the separation is. Nothing
    outside the object's own bytes moves, so the region keeps its length and the second
    indirection stays as it was -- the table stores no count and every payload offset is
    object-relative (anomalies section B10).

    A spring's own `rest2 / d2` carries the group-1 slack and whatever else the compiler
    left in it, so that ratio is what a geometry refit multiplies. The panel's slack
    replaces it only where the user moved that number, so an unedited spring keeps its value.
    """
    if edits is None:
        edits = cloth_edits(m, source, d)
    found = mesh_objects(m, source)
    out = {"models": 0, "springs": 0, "scale": 0, "sigma": 0, "slack": 0, "refitted": 0,
           "sigma_edges": 0, "flattened": [], "flips": 0, "repinned": 0, "pinned": 0,
           "redeal": set()}
    models = set()
    for e in edits:
        if e["why"] is not None:
            continue
        if not (e["scale"] or e["sigma"] or e["slack"] or e["moved"]
                or e["sigma_edges"] or e["flips"] or e["repin"]):
            continue
        bi, mi = e["key"]
        cl = d.bodyparts[bi].kids[mi].extra["cloth"]
        _k, at = _cloth_slots(cl)[e["index"]]
        data = bytearray(cl["data"])
        _scale_f, _npart, _nfixed, ns0, spoff, pv, springs = _cloth_header(data, at)
        me = found[(bi, mi)].data
        vertex, rest, rest_b, _offsets = e["scene"]
        pv_b = [vertex[v] for v in pv]
        now = [tuple(me.vertices[v].co) for v in pv_b]
        was = [rest[v] for v in pv]
        moved = {p for p, (nw, wz) in enumerate(zip(now, was))
                 if _d2(nw, wz) > CLOTH_MIN_D2}
        if e["scale"]:
            struct.pack_into("<f", data, at, e["scale"][1])
            out["scale"] += 1
        sigma = e["sigma"][1] if e["sigma"] else None
        slack = e["slack"][1] if e["slack"] else None
        per_edge = ({} if sigma is not None
                    else cloth_sigma_edges(found[(bi, mi)], pv_b, springs, ns0, rest_b,
                                           e["nth"]))
        for q, (a, b, w0, w1, rest2) in enumerate(springs):
            # The panel's one number first, then the edge the spring sits on, then the
            # file's own. Rewriting a spring whose sigma did not move would re-round w0
            # through k0, so an untouched re-export is left alone rather than recomputed.
            s = sigma
            if (s is None and q in per_edge
                    and abs(per_edge[q] - (w0 - w1) / 2.0) > CLOTH_TOL):
                s = per_edge[q]
                out["sigma_edges"] += 1
            if s is not None and (w0 - w1) != 0.0:
                # k0 is w0 / (2*sigma), and 2*sigma is w0 - w1 whatever the mass split.
                k0 = w0 / (w0 - w1)
                w0, w1 = 2.0 * s * k0, -2.0 * s * (1.0 - k0)
            if a < len(now) and b < len(now):
                d2_was, d2_now = _d2(was[a], was[b]), _d2(now[a], now[b])
                if q >= ns0 and slack is not None:
                    rest2 = slack * d2_now
                elif cloth_refit(moved, a, b, d2_was, d2_now):
                    rest2 = (rest2 / d2_was) * d2_now if CLOTH_KEEP_RATIO else d2_now
                    out["refitted"] += 1
            struct.pack_into("<2H3f", data, at + spoff + q * 16, a, b, w0, w1, rest2)
            out["springs"] += 1
        for k, j, want in e["flips"]:
            (_own_at, p34_at, _p38_at), _n = cl["meshes"][k]
            raw = struct.unpack_from("<H", data, p34_at + j * 2)[0]
            struct.pack_into("<H", data, p34_at + j * 2,
                             (raw & 0x7fff) | (0x8000 if want else 0))
            out["flips"] += 1
        cl["data"] = bytes(data)
        if e["repin"]:
            # After the edits above, so the regeneration carries the sigma and the scale
            # this export just wrote rather than the ones the file came with.
            got = cloth_repin(d, m, found[(bi, mi)], e)
            if got is None:
                e["repin"], e["pins_why"] = False, "none of them is on a cloth face"
            else:
                out["repinned"] += 1
                out["pinned"] += got[0]
                e["unpinned"] = sum(got[1].values())
                out["redeal"].update(got[1], got[2])
        models.add(e["key"])
        out["models"] = len(models)
        out["sigma"] += 1 if sigma is not None else 0
        out["slack"] += 1 if slack is not None else 0
        if e["flattens"]:
            out["flattened"].append(e["object"])
    return out


def cloth_at_freed_pins(obj, co, keep, npin, scene, rec, bound, flips, on_others):
    """What the scene's mesh adds to the cloth object `co` where its pin group lost particles:
    (`keep` without the freed ones on no cloth face, `added` for `cloth.rebuild`).

    As on the shipped models, the cloth binds each vertex at a free particle's place, and its
    faces are those with each corner on a particle that is free or shares a face with a free
    one. `keep` holds its `npin` pins first, `rec` is the model's record, `bound` and `flips`
    are `cloth_repin`'s, and `on_others` has the (mesh, vertex) that its other cloths bind.
    """
    me, (vertex, _rest, _rest_b, offsets) = obj.data, scene
    place = cloth_mod.joined_places([tuple(v.co) for v in me.vertices])
    free, stands_on = set(keep[npin:]), {vertex[v]: q for q, v in enumerate(co["pv"])}
    stands_on.update((vertex[offsets[k] + j], q) for k, j, q, _flip, _n in bound)
    free_at = _find_by_position({place[vertex[co["pv"][q]]]: q for q in keep[npin:]})
    pin_at = _find_by_position({place[vertex[co["pv"][q]]]: q for q in keep[:npin]})
    written = [(k, j, vertex[offsets[k] + j]) for k, x in enumerate(rec.kids)
               for j in range(struct.unpack_from("<i", x.raw, 0x08)[0]) if (k, j) not in on_others]
    stands_on.update((vi, free_at(place[vi])) for _k, _j, vi in written if vi not in stands_on)
    others = {vertex[offsets[k] + j] for k, j in on_others}
    me.calc_loop_triangles()
    for t in me.loop_triangles:
        # A pin that had no free neighbour in the file can have unbound copies.
        if free.intersection(stands_on.get(vi) for vi in t.vertices):
            stands_on.update((vi, pin_at(place[vi])) for vi in t.vertices
                             if stands_on.get(vi) is None and vi not in others)
    on_front = {} if isinstance(flips, bool) else {
        vertex[offsets[k] + j]: 1 if flip else -1 for k, j, _q, flip, _n in bound}
    tris = []
    for corners in _sides_split_alike(me, [tuple(reversed(t.vertices)) for t in me.loop_triangles],
                                      range(len(place)), place):
        t = tuple(stands_on.get(vi) for vi in corners)
        if None in t or len(set(t)) < 3:
            continue
        most = sum(on_front.get(vi, 0) for vi in corners)
        # One drawn from the back is listed the way its neighbours are.
        tris += [vtxr_mod._canon(t)] * (most >= 0) + [vtxr_mod._canon(t[::-1])] * (most <= 0)
    moved = set(q for t in tris if free.intersection(t) for q in t)
    windings = {frozenset(f[2:5]): [vtxr_mod._canon(f[2:5])] for f in co["faces"]}
    in_file = set(windings)
    for t in tris:
        if moved.issuperset(t) and frozenset(t) not in in_file:
            seen = windings.setdefault(frozenset(t), [])
            if t not in seen:
                seen.append(t)
    wound = _faces_wound_alike(windings)
    on_face = set(q for f in windings for q in f)
    keep = [q for q in keep if q in on_face or q not in free]
    at = {q: i for i, q in enumerate(keep)}
    faces = [tuple(at[q] for q in wound[f]) for f in windings]
    in_model = _written_vertices(rec)
    normals = cloth_mod.face_normals([in_model[co["pv"][q]].pos for q in keep], faces)
    drawn_with = cloth_mod.summed_normals(vertex, [v.normal for v in in_model])
    have, new = set((k, j) for k, j, _q, _flip, _n in bound), []
    for k, j, vi in written:
        q = stands_on.get(vi)
        if (k, j) not in have and q in moved:
            flip = flips if isinstance(flips, bool) else (
                bool(flips and flips[offsets[k] + j])
                or cloth_mod.needs_flip_bit(normals[at[q]], drawn_with[vi]))
            new.append((k, j, at[q], flip))
    return keep, {"pv": [], "pos": [], "faces": faces, "bound": new}


def cloth_repin(d, m, obj, e):
    """The row-0 cloth object of the edit `e` regenerated around the pin set the scene names,
    with the model's other cloths as they are.

    The pinned set is spelled by the particle ORDER alone -- [0, numfixed) is pinned -- and
    `k0 = r0^2 / (r0^2 + r1^2)` for `r` the ring index from it, so every spring endpoint,
    every ring distance and the collision-triangle block are functions of the pin set and
    none of them can be written in place. `mdl_build._rebuild_cloth` is the same
    regeneration for a geometry edit; here nothing was deleted, so every particle survives
    but a freed one on no cloth face, and its model-local vertex is the one the file gave it.

    Returns (how many particles the written object pins, {(bodypart, model, mesh): bound
    vertices left out because no pin holds their part}, {(bodypart, model, mesh)} binding
    vertices the file didn't), or None where no pin holds a face.
    """
    bi, mi = e["key"]
    cl = d.bodyparts[bi].kids[mi].extra["cloth"]
    slots = _cloth_slots(cl)
    slot_k, at = slots[e["index"]]
    data = cl["data"]
    co = cloth_mod.unpack_object(data, at)
    npart = co[0x04]
    pinned = e["pins"][0]
    keep = ([q for q in range(npart) if q in pinned]
            + [q for q in range(npart) if q not in pinned])
    me = obj.data
    vertex, _rest, rest_b, offsets = e["scene"]
    flips = cloth_flip_bits(obj, list(vertex), e["nth"])
    # {slot: {mesh: `cloth.region`'s entry per vertex}} of the other cloths.
    bound, of_others = [], {k: {} for k, _at in slots if k != slot_k}
    for k in sorted(cl["meshes"]):
        (own_at, p34_at, p38_at), n = cl["meshes"][k]
        off = offsets[k] if k < len(offsets) else 0
        for j in range(n):
            own = data[own_at + j]
            # A byte that names no cloth of row 0 counts as 0xff, which is none.
            if own != slot_k and own not in of_others:
                continue
            raw, normal = (struct.unpack_from("<H", data, x + j * 2)[0] for x in (p34_at, p38_at))
            if own != slot_k:
                of_others[own].setdefault(k, [None] * n)[j] = (
                    raw & 0x7fff, bool(raw & 0x8000), normal)
                continue
            flip = flips[off + j] if isinstance(flips, list) else flips
            if flip is None:
                flip = bool(raw & 0x8000)
            bound.append((k, j, raw & 0x7fff, flip, normal))
    on_others = {(k, j) for binds in of_others.values() for k, ent in binds.items()
                 for j, x in enumerate(ent) if x is not None}
    counts = [struct.unpack_from("<i", x.raw, 0x08)[0] for x in d.bodyparts[bi].kids[mi].kids]
    added, sigmas = None, {}
    if any(q not in pinned for q in range(co[0x08])):
        keep, added = cloth_at_freed_pins(obj, co, keep, len(pinned), e["scene"],
                                          d.bodyparts[bi].kids[mi], bound, flips, on_others)
        if obj.get(cloth_mod.nth_cloth_name("vtmb_cloth_sigma", e["nth"])) is None:
            pairs = sorted(cloth_mod.tri_edges(added["faces"]))
            on_edges = cloth_sigma_edges(obj, [vertex[co["pv"][q]] for q in keep], pairs,
                                         len(pairs), rest_b, e["nth"])
            sigmas = {pairs[i]: s for i, s in on_edges.items()}
    pv_new = [co["pv"][q] for q in keep]
    pos = [tuple(me.vertices[vertex[v]].co) for v in pv_new]
    try:
        c, bind, _counts = cloth_mod.rebuild(co, keep, pv_new, pos, bound, npin=len(pinned),
                                             added=added, sigmas=sigmas)
    except cloth_mod.Refused:
        # Its one raise is a face list with no pin.
        return None
    full, unpinned = {}, {}
    new = [x[0] for x in added["bound"]] if added else []
    for k in sorted({*cl["meshes"], *new}):
        n = sum(1 for b in bound if b[0] == k) + new.count(k) - len(bind.get(k, {}))
        if n:
            unpinned[(bi, mi, k)] = n
        if k not in bind and (n or of_others):
            continue
        ent = [None] * counts[k]
        for v, rec in bind.get(k, {}).items():
            ent[v] = rec
        full[k] = ent
    regions = []
    for k, start in slots:
        if k == slot_k:
            regions.append(cloth_mod.region(cloth_mod.pack(c), c.numparticles, full))
            continue
        blob = bytearray(data[start:build_mod._object_end(data, start)])
        # Those two blocks of a seam bind it to a row that a region hasn't got.
        struct.pack_into("<2i", blob, 0x54, 0, 0)
        regions.append(cloth_mod.region(
            bytes(blob), struct.unpack_from("<i", blob, 0x04)[0], of_others[k]))
    d.bodyparts[bi].kids[mi].extra["cloth"] = functools.reduce(cloth_mod.with_column, regions)
    return len(pinned), unpinned, {(bi, mi, k) for k in new}


def apply_flex(d, m, arm_obj):
    """The flex controller and flex rule arrays, rebuilt from the armature's QC lines.

    (controllers, rules, added flexdescs). A rule line that does not parse asks, naming the
    line, rather than being dropped: a rule that silently vanishes takes a facial
    expression with it and nothing downstream can tell. Leave writes the other rules, and
    Keep the donor's rules on the scene's controllers. A controller line that does not
    parse, or two controllers with one name, asks to write the donor's controllers and
    rules, or none with no donor (`m` None), or the other controllers and the rules.

    `link` is written -1 the way studiomdl/write.cpp:943 does. The engine patches it in
    place on first use (client.dll 100c4351) from a process-global name table, so the
    value in the file is never read and the NAME is what identifies the controller.
    """
    lines = [str(x) for x in (arm_obj.get("vtmb_flexcontrollers") or ())]
    rules = [str(x) for x in (arm_obj.get("vtmb_flexrules") or ())]
    if "vtmb_flexcontrollers" not in arm_obj and "vtmb_flexrules" not in arm_obj:
        return 0, 0, 0

    ctls, unwritable = [], []
    for line in lines:
        try:
            t, lo, hi, name = flex_controller_fields(line)
        except ValueError as e:
            unwritable.append(("flex_controller_does_not_parse", line, str(e), (
                "leave", "Leave this controller out",
                "The line %r is not written, and the other controllers and the rules are. A "
                "rule naming its controller is asked about next" % line)))
            continue
        raw = bytearray(20)
        struct.pack_into("<iff", raw, 8, -1, lo, hi)
        ctls.append(build_mod.Rec(raw, name, None, {"type": t}))

    names = [c.name for c in ctls]
    # A rule resolves a controller by name, so a duplicate makes every rule naming it drive
    # the first silently. 0 of the 198 shipped models carry one.
    for dup in dict.fromkeys(n for k, n in enumerate(names) if n in names[:k]):
        unwritable.append(("flex_controllers_share_name", dup,
                           "two flex controllers are named %r, and a rule names a "
                           "controller by its name alone" % dup, (
                               "first", "Write the first %r alone" % dup,
                               "The later lines named %r are not written, every rule naming "
                               "%r reads the first one, and the rest as the scene has it"
                               % (dup, dup))))
    is_scene_set_left_out = False
    for site, instance, text, leave_out_choice in unwritable:
        if m is None:
            got = ask(site + "_without_donor", instance, text,
                      [("none", "Write no flex controllers or rules",
                        "The file carries no flex controllers and no flex rules, so nothing "
                        "drives the face flexes in game, and the rest as the scene has it"),
                       leave_out_choice])
        else:
            got = ask(site, instance, text,
                      [("keep", "Keep the file's flex controllers and rules",
                        "The flex controller and rule lines on the armature are ignored, the "
                        "file's own controllers and rules are written, and the rest as the "
                        "scene has it"),
                       leave_out_choice])
        is_scene_set_left_out = is_scene_set_left_out or got != leave_out_choice[0]
    if is_scene_set_left_out:
        return 0, 0, 0
    ctls = [c for k, c in enumerate(ctls) if c.name not in names[:k]]
    names = [c.name for c in ctls]
    added = 0
    recs = []
    had = len(d.flexdescs)
    # A rule the scene did not touch keeps the donor's own op bytes, so an unedited export
    # reproduces the uninitialised `d` the file carries instead of writing 0 over it.
    donor = {}
    for r in d.flexrules:
        donor.setdefault((struct.unpack_from("<i", r.raw, 0)[0],
                          _op_key(r.extra["ops"])), []).append(r.extra["ops"])
    for line in rules:
        if "=" not in line:
            if _ask_about_rule(d, m, "flex_rule_without_equals", line,
                               "flex rule %r is not `<flexdesc> = <expression>`"
                               % line) == "keep":
                return _keep_file_rules(d, ctls, had)
            continue
        target, expr = line.split("=", 1)
        target = target.strip()
        if not target:
            ask("flex_rule_names_no_flex", line, "flex rule %r names no flex" % line,
                [_leave_rule_out_choice(line)])
            continue
        before = len(d.flexdescs)
        flex = build_mod.flexdesc_index(d, target)
        try:
            ops = mdl_mod.parse_flex_expr(
                expr, [_Named(n) for n in names],
                [r.name or "" for r in d.flexdescs])
        except ValueError as e:
            if _ask_about_rule(d, m, "flex_rule_does_not_parse", line,
                               "flex rule %r: %s" % (line, e)) == "keep":
                return _keep_file_rules(d, ctls, had)
            del d.flexdescs[before:]
            continue
        added += len(d.flexdescs) - before
        raw = bytearray(12)
        struct.pack_into("<i", raw, 0, flex)
        blob = bytearray()
        for op, val in ops:
            blob += struct.pack("<2i", op, val)
        keep = donor.get((flex, _op_key(blob)))
        recs.append(build_mod.Rec(raw, None, None,
                                  {"ops": keep.pop(0) if keep else bytes(blob)}))

    d.flexcontrollers = ctls
    d.flexrules = recs
    return len(ctls), len(recs), added


def _leave_rule_out_choice(line):
    return ("leave", "Leave this rule out",
            "Rule %r is not written, and the other rules are. A flex no other rule drives "
            "is then driven by nothing" % line)


def _ask_about_rule(d, m, site, line, text):
    choices = [_leave_rule_out_choice(line)]
    if m is None:
        return ask(site + "_without_donor", line, text, choices)
    if d.flexrules:
        choices.append(("keep", "Keep the file's flex rules",
                        "Every rule line on the armature is ignored and the file's own rules "
                        "are written, with any controller they read that the armature has not "
                        "got. The controllers and the rest are as the scene has them"))
    return ask(site, line, text, choices)


def _keep_file_rules(d, ctls, had):
    """`apply_flex`'s answer with the donor's rules written on the controllers `ctls`. `had`
    is the flexdesc count before the scene's rules added any."""
    del d.flexdescs[had:]
    at = {c.name.lower(): k for k, c in enumerate(ctls)}
    for r in d.flexrules:
        ops = bytearray(r.extra["ops"])
        for o in range(0, len(ops), 8):
            op, k = struct.unpack_from("<2i", ops, o)
            if op != mdl_mod.STUDIO_FETCH1 or not 0 <= k < len(d.flexcontrollers):
                continue
            ctl = d.flexcontrollers[k]
            if ctl.name.lower() not in at:
                at[ctl.name.lower()] = len(ctls)
                ctls.append(ctl)
            struct.pack_into("<i", ops, o + 4, at[ctl.name.lower()])
        r.extra["ops"] = bytes(ops)
    d.flexcontrollers = ctls
    return len(ctls), len(d.flexrules), 0


def _op_key(blob):
    """The op stream with `d` dropped on the four binary opcodes.

    That field is uninitialised in every shipped file -- non-zero on 40 685 of 41 362 --
    and `client.dll 100c3de6/df9/e0c/e1c` read `+0x00` only, so two blocks agreeing
    everywhere else are the same rule.  Anomalies A10.
    """
    return tuple((op, 0 if 4 <= op <= 7 else val)
                 for op, val in struct.iter_unpack("<2i", bytes(blob)))


class _Named(object):
    """What `mdl.parse_flex_expr` reads off a controller, without an Mdl to read it from."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


def apply_face(d, m, arm_obj, scale, source=None, renamed=None, kept=(),
               has_file_triangles=True):
    """The eyeball records and the one mouth record, written only where they differ.

    Answers `{changed, materials, radius_keys, lid_targets, eye_empties, eye_records,
    eyes_added, eye_meshes}` -- the record count, the material names an eyeball put in the
    file, the eyeballs whose `vtmb_eyeball_radius` says something neither the sphere nor
    the file says, the eyeballs holding lid flexes without aim points or the other way
    round, the empties no record took as (name, model, index), the records no empty
    claimed as (model, index), which keep the donor's bytes, with the ones the user answered
    to keep in `eye_records_answered` instead, the records appended as
    (name, model, index, position, some mesh draws it), and the meshes whose eye fields
    were rewritten. `eyes_added_to_kept` holds the names of those on a model in `kept`.

    An empty naming a donor model and claiming an index past that model's records is
    appended, in index order, and its position is what an eye mesh's `materialparam`
    names. An empty naming no model edits records and never appends: the model it would
    land on is a guess. `source` is what finds the mesh objects whose `vtmb_eye_slots`
    point a mesh at its eyeball; without it no mesh is touched. `kept` holds the (bodypart,
    model) keys written with the file's mesh, whose eye meshes are the file's too.
    `has_file_triangles` is whether the donor's own `.vtx` was found, without which an eye's
    mesh cannot be kept.

    Every index a scene holds is a NAME here and is resolved against this file: the two
    materials against mstudiotexture_t, the eight lid flexes and the mouth's flex against
    mstudioflexdesc_t, the mouth's bone against the bone array. The corpus is why -- the
    mouth's flexdesc is 16 on 196 of 200 records and 0 on 4 that list `mouth` first, and
    the eyeball's own upperlidflexdesc is a genuine 0 on the right eye, so a stored index
    would say the wrong thing about either the moment a slot moves.

    zoffset (+0x14) and pitch/yaw (+0x7c, +0x84) are left at whatever the donor holds:
    they are 0 on 602 of 602 shipped records and the QC `eyeball` command has no token
    that sets them, so the scene draws neither.

    Asks about every lid target component at or past its eyeball's radius.
    """
    out = {"model": m, "changed": 0, "materials": [], "radius_keys": [], "lid_targets": [],
           "eye_empties": [], "eye_records": [], "eye_records_answered": [],
           "lid_past_radius": [], "eyes_added": [], "eye_meshes": 0, "mouth_added": False,
           "eyes_removed": [], "mouth_removed": False, "eye_gone": {}, "eye_at": {},
           "eyes_added_at": {}, "eye_meshes_from_file": {}}
    stray = stray_eyeballs(m, arm_obj)
    if stray:
        ask("eyeball_empty_unparented", None,
            "eyeball empty %s is not parented to a bone, so nothing says which bone it moves "
            "with. Parent it to one of the model's bones (Ctrl+P > Bone, or Object properties "
            "> Relations), or %s" % (listed(map(repr, stray)), _DELETE["eyeball"]),
            [("keep", "Keep the file's eyeball records",
              "Each eyeball whose empty has no bone is written as the file has it, and the "
              "empty's edits are not")])
    eyes_kept_from_file = {(str(bpy.data.objects[n].get("vtmb_eyeball_model") or ""),
                            int(bpy.data.objects[n]["vtmb_eyeball"])) for n in stray}
    eyes = eyeball_objects(arm_obj, renamed)
    used = set()
    at, added, gone = {}, [], {}
    bmap = None
    removal = bool(arm_obj.get("vtmb_eyeballs"))
    parts = (eye_mesh_parts(m, source, blanks_here(arm_obj, m), kept)
             if removal else {})
    # A model record carries no name of its own in the description, so the name comes off
    # the parsed file walked beside it -- same file, same order.
    for bi, (bp, dbp) in enumerate(zip(m.bodyparts, d.bodyparts)):
        for mi, (model, mr) in enumerate(zip(bp.models, dbp.kids)):
            recs = mr.extra.setdefault("eyes", [])
            named = eyes.get(model.name) or []
            drew = {x.materialparam for x in model.meshes if x.materialtype == 1}
            have = parts.get((bi, mi), {})
            keep = []
            for i, rec, obj in _eye_pairs(recs, named or eyes.get("") or []):
                if obj is None and (not removal or (model.name, i) in eyes_kept_from_file):
                    out["eye_records" if (model.name, i) not in eyes_kept_from_file else
                        "eye_records_answered"].append((model.name, i))
                    keep.append((i, rec, None))
                    continue
                if obj is None and i in have:
                    missing, spare = _eyeball_empty_of_missing_model(m, eyes, i) or ("", None)
                    choices = [("keep", "Keep the file's eyeball record",
                                "Eyeball %d is written as the file has it, as if its empty "
                                "were still there" % i)]
                    if spare is not None:
                        choices.append(("attach", "Use the empty %s for it" % spare.name,
                                        "Eyeball %d is written as %s has it, and the rest as "
                                        "the scene has it" % (i, spare.name)))
                    if ask("eyeball_empty_gone_mesh_left", "%s/%d" % (model.name, i),
                           "eyeball %d of model %r has no empty, and %s still draws it. %s%s"
                           % (i, model.name, listed(have[i]),
                              "Restore the empty" if (bi, mi) in kept else
                              "Delete the eye's faces as well to remove the eyeball, which "
                              "drops its mesh, or restore the empty",
                              "" if spare is None else
                              ". The empty %r is for eyeball %d of model %r, which the file "
                              "has not got" % (spare.name, i, missing)),
                           choices) == "keep":
                        out["eye_records_answered"].append((model.name, i))
                        keep.append((i, rec, None))
                        continue
                    eyes[missing].remove(spare)
                    # An export in place stamps the empty with it.
                    renamed[spare.name] = model.name
                    obj = spare
                # 4 of the 602 shipped records are drawn by no mesh, so only one the donor
                # drew has a mesh to lose.
                if obj is not None and removal and i in drew and i not in have:
                    choices = [("remove", "Remove the eyeball",
                                "Eyeball %d leaves the file as if %s were deleted too, and "
                                "the eyeballs after it move down" % (i, obj.name))]
                    if (has_file_triangles and not mr.extra.get("cloth")
                            and eye_mesh_drops(m, source, {(bi, mi): {i}})):
                        choices.append((
                            "keep", "Keep the eye's mesh from the file",
                            "The mesh drawing eyeball %d is written as the file has it, as if "
                            "its faces were still there, and the rest as the scene has it" % i))
                    if ask("eyeball_mesh_gone_empty_left", obj.name,
                           "eyeball %d of model %r still has its empty %r, and %s"
                           % (i, model.name, obj.name, _moved_eye_faces_text(
                               mesh_objects(m, source).get((bi, mi)), model, i)
                              or "no mesh draws it any more. Delete the empty as well to "
                                 "remove the eyeball, or restore the eye's faces"),
                           choices) == "keep":
                        out["eye_meshes_from_file"].setdefault((bi, mi), set()).add(i)
                    else:
                        used.add(obj.name)
                        obj = None
                if obj is None:
                    gone.setdefault((bi, mi), set()).add(i)
                    out["eyes_removed"].append((model.name, i))
                    continue
                keep.append((i, rec, obj))
            if (bi, mi) in gone:
                recs[:] = [rec for _i, rec, _o in keep]
                out["changed"] += 1
            pos = at[bi, mi] = {i: k for k, (i, _r, _o) in enumerate(keep)}
            for i, rec, obj in keep:
                if obj is None:
                    continue
                used.add(obj.name)
                if bmap is None:
                    bmap = bone_map(m, arm_obj)
                bone = _accessory_bone(obj, m, arm_obj, bmap, "eyeball",
                                       can_keep_file_record=True)
                if bone != "keep":
                    out["changed"] += _apply_eyeball(d, rec, obj, scale, out, bone)
            left = set()
            for obj in named:
                i = int(obj["vtmb_eyeball"])
                if i in pos or i in left or obj.name in used:
                    continue
                if bmap is None:
                    bmap = bone_map(m, arm_obj)
                bone = _accessory_bone(obj, m, arm_obj, bmap, "eyeball", can_leave_out=True)
                if bone == "leave":
                    left.add(i)
                    used.add(obj.name)
                    continue
                rec = build_mod.Rec(bytearray(140))
                struct.pack_into("<i", rec.raw, 0x04, bone)
                _apply_eyeball(d, rec, obj, scale, out)
                pos[i] = len(recs)
                recs.append(rec)
                used.add(obj.name)
                added.append((obj.name, model.name, i, bi, mi, pos[i]))
                out["changed"] += 1
    _lid_targets_refused(out["lid_past_radius"])
    out["eye_empties"] = [(obj.name, model, int(obj["vtmb_eyeball"]))
                          for model, objs in sorted(eyes.items()) for obj in objs
                          if obj.name not in used]
    meshed = set()
    out["eye_gone"], out["eye_at"] = gone, at
    if source is not None:
        out["eye_meshes"], meshed = _apply_eye_meshes(d, m, source, at,
                                                      gone if removal else None, kept)
    out["eyes_added"] = [(name, model, i, k, (bi, mi, k) in meshed)
                         for name, model, i, bi, mi, k in added]
    out["eyes_added_to_kept"] = {x[0] for x in added if (x[3], x[4]) in kept}
    out["eyes_added_at"] = {x[0]: (x[3], x[4]) for x in added}
    out["changed"] += _apply_mouth(d, m, arm_obj, out)
    return out


def undrawn_eye_text(obj, i, meshed=False):
    """Why no written face is drawn as eyeball `i`, which the `vtmb_eye_slots` of its model's
    `obj` gives a slot. Empty where it gives none, or where faces are on it and `meshed`
    says that a written mesh is that eye's."""
    moves, text = slot_moves(obj)[0] if obj is not None else None, ""
    for slot, param in obj.get("vtmb_eye_slots") or () if obj is not None else ():
        if int(param) != i:
            continue
        # A slot added since the import is in no stamp `slot_moves` reads.
        here = (moves or {}).get(int(slot), int(slot))
        if here is None or not 0 <= here < len(obj.data.materials):
            text = text or "%r no longer has the material slot of its eye mesh" % obj.name
            continue
        mat = obj.data.materials[here]
        label = "material slot %d%s of %r" % (here, " (%s)" % mat.name if mat else "", obj.name)
        if any(p.material_index == here for p in obj.data.polygons):
            return "" if meshed else ("the faces on %s are written as a mesh that is no eye"
                                      % label)
        text = text or "%s, which its eye mesh is on, has no faces" % label
    return text


def ask_about_eye_without_empty(name, mat, i):
    """Asks about the eye mesh of `mat` on object `name`, whose eyeball `i` no empty is for."""
    ask("eye_material_without_eyeball", "%s/%s" % (name, mat),
        "%s: material %r is drawn as eyeball %d, and no empty on its model is for that "
        "eyeball. Restore the empty to keep the eye" % (name, mat, i),
        [("ordinary", "Write it as an ordinary mesh",
          "%s's mesh of material %r is written as a mesh that is no eye, and the rest as the "
          "scene has it" % (name, mat))])


def apply_appended_eyes(d, m, arm_obj, scale, rows, renamed=None):
    """Eyeball records for the models this export appended, and their eye meshes' fields.

    `apply_face` runs before the append and walks the donor's models only, so an empty
    naming an appended object's model (`<object>.smd`) is written here: one record per
    eyeball index in index order, and each mesh its object's `vtmb_eye_slots` names set to
    `materialtype` 1 and the record's position. It asks about a mesh the stamp names whose
    eyeball no empty is for, as on a duplicate of an object with eyes. Answers apply_face's
    keys for what it wrote, plus `used`, the empties it took or the user left out.
    """
    from . import blender_scratch as scratch_mod
    out = {"model": m, "changed": 0, "materials": [], "radius_keys": [], "lid_targets": [],
           "lid_past_radius": [], "eyes_added": [], "eye_meshes": 0, "used": set(),
           "at": {}}
    eyes = eyeball_objects(arm_obj, renamed)
    bmap = None
    for row in rows:
        model = row["name"] + ".smd"
        named = sorted(eyes.get(model) or (), key=lambda o: (int(o["vtmb_eyeball"]), o.name))
        mr = d.bodyparts[row["bodypart"]].kids[0]
        recs = mr.extra.setdefault("eyes", [])
        pos, left = out["at"].setdefault(row["name"], {}), set()
        for obj in named:
            i = int(obj["vtmb_eyeball"])
            if i in pos or i in left:
                continue
            if bmap is None:
                bmap = bone_map(m, arm_obj)
            bone = _accessory_bone(obj, m, arm_obj, bmap, "eyeball", can_leave_out=True)
            if bone == "leave":
                left.add(i)
                out["used"].add(obj.name)
                continue
            rec = build_mod.Rec(bytearray(140))
            struct.pack_into("<i", rec.raw, 0x04, bone)
            _apply_eyeball(d, rec, obj, scale, out)
            pos[i] = len(recs)
            recs.append(rec)
            out["used"].add(obj.name)
        meshed = set()
        for _key, j, i, name, mat in scratch_mod.eye_slots(
                row["object"], row["bodypart"], 0, [s for s, _r, _n in row["slots"]]):
            if i in pos:
                struct.pack_into("<2i", mr.kids[j].raw, 0x18, 1, pos[i])
                out["eye_meshes"] += 1
                meshed.add(pos[i])
            elif i not in left:
                ask_about_eye_without_empty(name, mat, i)
        out["eyes_added"] += [(obj.name, model, int(obj["vtmb_eyeball"]),
                               pos[int(obj["vtmb_eyeball"])],
                               pos[int(obj["vtmb_eyeball"])] in meshed)
                              for obj in named if obj.name in out["used"]
                              and int(obj["vtmb_eyeball"]) not in left]
    _lid_targets_refused(out["lid_past_radius"])
    return out


def restamp_eyeballs(m, arm_obj, source, face, appended, appended_at):
    """Each eyeball empty and `vtmb_eye_slots` entry given the index its record has in the
    file written over `source`. An empty whose eyeball the user answered to remove loses
    `vtmb_eyeball`, or the next export would append it again. Answers those empties' names."""
    rows = [(mo.name, face["eye_at"].get((bi, mi), {}), face["eye_gone"].get((bi, mi), ()),
             mesh_objects(m, source).get((bi, mi)))
            for bi, mi, _bp, mo in mesh_mod.models_of(m)]
    rows += [(x["name"] + ".smd", appended_at.get(x["name"], {}), (), x["object"])
             for x in appended]
    eyes, unstamped = eyeball_objects(arm_obj), []
    for model, at, gone, mesh_obj in rows:
        if all(i == k for i, k in at.items()) and not gone:
            continue
        past = len(at)
        for obj in eyes.get(model) or ():
            i = int(obj["vtmb_eyeball"])
            if i in at:
                obj["vtmb_eyeball"] = at[i]
            elif i in gone:
                del obj["vtmb_eyeball"]
                unstamped.append(obj.name)
            else:
                obj["vtmb_eyeball"] = past
                past += 1
        stamp = mesh_obj.get("vtmb_eye_slots") if mesh_obj is not None else None
        if stamp:
            left = [[int(s), at.get(int(i), int(i))] for s, i in stamp if int(i) not in gone]
            if left:
                mesh_obj["vtmb_eye_slots"] = left
            else:
                del mesh_obj["vtmb_eye_slots"]
    return unstamped


def restamp_model_names(d, m, arm_obj, source, renamed):
    """The names the file written over `source` gives its models and bodyparts, put where the
    import put the old ones. `renamed` is `renamed_models`'. After every reader that pairs
    `m` with the eyeball empties by model name."""
    def written(bi, mi):
        return bytes(d.bodyparts[bi].kids[mi].raw[:128]).split(b"\x00")[0].decode("latin-1")

    names, twice = {}, set()
    for bi, mi, _bp, mo in mesh_mod.models_of(m):
        if not d.bodyparts[bi].kids[mi].extra.get("eyes"):
            continue
        twice |= {mo.name} & set(names)
        names[mo.name] = written(bi, mi)
    for (bi, mi), obj in mesh_objects(m, source).items():
        obj["vtmb_model"] = written(bi, mi)
        if (bi, mi) in renamed:
            me = _scene_mesh(obj)
            me["vtmb_model_name"], me["vtmb_model_label"] = written(bi, mi), me.name
    for obj in arm_obj.children_recursive:
        was = obj.get("vtmb_eyeball_model")
        # Which of two models of one name an empty is on, nothing says.
        if was in names and was not in twice and names[was] != was:
            obj["vtmb_eyeball_model"] = names[was]
    if arm_obj.get("vtmb_bodyparts") is not None:
        arm_obj["vtmb_bodyparts"] = [
            {"name": bp.name, "models": [written(bi, mi) for mi in range(len(bp.kids))]}
            for bi, bp in enumerate(d.bodyparts)]


def unstamp_lid_flexes(d, m, arm_obj, records):
    """Each eyeball empty whose record is in `records`, which the file written over the donor
    holds with no lid flexes, given none either, or the next export would ask about them.
    Answers their names. After `restamp_eyeballs`."""
    eyes, out = eyeball_objects(arm_obj), []
    for bi, mi, _bp, mo in mesh_mod.models_of(m) if records else ():
        for i, rec, eye in _eye_pairs(d.bodyparts[bi].kids[mi].extra.get("eyes") or [],
                                      eyes.get(mo.name) or []):
            if eye is not None and any(rec is x for x in records):
                eye["vtmb_eyeball_lidflexes"] = []
                eye["vtmb_eyeball_uppertarget"] = eye["vtmb_eyeball_lowertarget"] = [0.0] * 3
                out.append(eye.name)
    return out


def blanks_here(arm_obj, m):
    """Whether a model of `m` whose object is gone is written with no vertex: the scene's
    import made an object for every model of that same file, or of the one `m` is a copy of."""
    made = arm_obj.get("vtmb_mesh_models")
    return same_file(made, m.path) or (same_file(made, arm_obj.get("vtmb_source"))
                                       and is_own_copy(m))


def eye_mesh_drops(m, source, gone):
    """{(bodypart, model): {file mesh}}: the eye meshes of the eyeballs `apply_face`
    removed, by the `vtmb_eye_slots` entry naming each. `apply_face` refused any whose
    slot still holds a face, so these are written with no vertex and dropped."""
    out = {}
    for (bi, mi), obj in mesh_objects(m, source).items():
        stash, stamp = obj.get("vtmb_meshes") or (), obj.get("vtmb_eye_slots") or ()
        for slot, param in stamp:
            if int(param) not in gone.get((bi, mi), ()):
                continue
            for j, row in enumerate(stash):
                if int(row[0]) == int(slot):
                    out.setdefault((bi, mi), set()).add(j)
    return out


def eye_mesh_parts(m, source, blanks=False, kept=()):
    """{(bodypart, model): {eyeball index: [what draws it]}}: the eye meshes in the scene.

    A `vtmb_eye_slots` entry counts while its slot, resolved through `slot_moves`, still
    holds a face, so deleting an eye's faces is what takes its mesh away. A model no scene
    object supplies is carried as the file has it, so its file's eye meshes count -- unless
    `blanks`, where the export writes such a model with no vertex and so no eye. A model in
    `kept` is written with the file's mesh, so its file's eye meshes count too.
    """
    out = {}
    objs = mesh_objects(m, source) if source is not None else {}
    for bi, bp in enumerate(m.bodyparts):
        for mi, mo in enumerate(bp.models):
            at = out.setdefault((bi, mi), {})
            keep = (bi, mi) in kept
            obj = None if keep else objs.get((bi, mi))
            if obj is None and blanks and drawn_model(mo) and not keep:
                continue
            if obj is None:
                what = ("the kept file mesh %d of %r" if keep else
                        "file mesh %d of %r, which no object in the scene supplies")
                for j, x in enumerate(mo.meshes):
                    if x.materialtype == 1:
                        at.setdefault(x.materialparam, []).append(what % (j, mo.name))
                continue
            moves = slot_moves(obj)[0]
            faces = collections.Counter(p.material_index for p in obj.data.polygons)
            mats = obj.data.materials
            for slot, param in obj.get("vtmb_eye_slots") or ():
                here = int(slot) if moves is None else moves.get(int(slot))
                if here is not None and faces[here]:
                    mat = mats[here].name if here < len(mats) and mats[here] else "?"
                    at.setdefault(int(param), []).append(
                        "material slot %d (%s) of %r" % (here, mat, obj.name))
    return out


def _moved_eye_faces_text(obj, model, i):
    """Where the faces of eyeball `i`'s mesh in the file are now, with the way back, where
    `obj` still has them on a slot that does not draw the eyeball. Else empty."""
    from . import blender_scratch as scratch_mod
    tags = scratch_mod.stamped_tags(obj.data) if obj is not None else None
    if tags is None:
        return ""
    start, own = 0, set()
    for x in model.meshes:
        if x.materialtype == 1 and x.materialparam == i:
            own.update(range(start, start + x.numvertices))
        start += x.numvertices
    slots = collections.Counter(p.material_index for p in obj.data.polygons
                                if all(tags[v] in own for v in p.vertices))
    if not slots:
        return ""
    mats, moves = obj.data.materials, slot_moves(obj)[0]

    def label(slot):
        mat = mats[slot] if slot < len(mats) else None
        return "material slot %d%s" % (slot, " (%s)" % mat.name if mat else "")

    target = "the slot of the eye's material"
    names = [str(x) for x in obj.get("vtmb_slot_mats") or ()]
    for slot, param in obj.get("vtmb_eye_slots") or ():
        here = int(slot) if moves is None else moves.get(int(slot))
        if int(param) == i and here is not None:
            target = label(here)
        elif int(param) == i and int(slot) < len(names):
            target = "a new slot holding %s, since the eye's was deleted" % names[int(slot)]
    return ("its faces are on %s of %r, which does not draw the eyeball. Assign them to %s, "
            "or delete the empty as well to remove the eyeball"
            % (" and ".join(label(slot) for slot, _n in slots.most_common(3)), obj.name,
               target))


def _apply_eye_meshes(d, m, source, at, gone=None, kept=()):
    """Each mesh a `vtmb_eye_slots` stamp names, drawn as the eyeball it names.

    The stamp is [slot, eyeball index] per eye mesh, the slot being the one `vtmb_meshes`
    records for that file mesh, so it reads the same after a slot reorder. `at` is
    {(bodypart, model): {eyeball index: record position}}. A mesh no stamp names keeps
    the donor's fields, so an untouched import writes what it read. Answers (meshes
    rewritten, {(bodypart, model, record position) some mesh draws}).

    `gone` is {(bodypart, model): {eyeball index removed}}, given where the scene can
    remove an eyeball. Then every donor eye mesh is rewritten: an ordinary mesh, (0, 0) as
    on 9143 of 9143 shipped, where a scene object supplies the model, since its stamp says
    which are eyes, and its eyeball's new position where none does or `kept` holds the model.
    """
    objs = {k: o for k, o in mesh_objects(m, source).items() if k not in kept}
    want = {}
    if gone is not None:
        for bi, dbp in enumerate(d.bodyparts):
            for mi, mr in enumerate(dbp.kids):
                pos = at.get((bi, mi), {})
                for j, kid in enumerate(mr.kids):
                    kind, param = struct.unpack_from("<2i", kid.raw, 0x18)
                    if kind == 1 and (bi, mi) in objs:
                        want[bi, mi, j] = (0, 0)
                    elif kind == 1 and param in pos:
                        want[bi, mi, j] = (1, pos[param])
    for (bi, mi), obj in sorted(objs.items()):
        stash, stamp = obj.get("vtmb_meshes"), obj.get("vtmb_eye_slots")
        if not stash or not stamp:
            continue
        kids = d.bodyparts[bi].kids[mi].kids
        pos = at.get((bi, mi), {})
        for slot, param in stamp:
            # A removed eyeball's entry is one whose faces went, or `apply_face` refused.
            if gone is not None and int(param) in gone.get((bi, mi), ()):
                continue
            for j in range(min(len(stash), len(kids))):
                if int(stash[j][0]) != int(slot):
                    continue
                k = pos.get(int(param))
                if k is None:
                    ask("eye_mesh_without_eyeball", "%s/%d" % (obj.name, j),
                        "%s: file mesh %d is drawn as eyeball %d, which neither the file's "
                        "model nor an empty in the scene has. Restore the empty to keep the eye"
                        % (obj.name, j, int(param)),
                        [("ordinary", "Write it as an ordinary mesh",
                          "%s's file mesh %d is written as a mesh that is no eye, and the "
                          "rest as the scene has it" % (obj.name, j))])
                    want[bi, mi, j] = (0, 0)
                    continue
                want[bi, mi, j] = (1, k)
    changed, meshed = 0, set()
    for (bi, mi, j), v in sorted(want.items()):
        raw = d.bodyparts[bi].kids[mi].kids[j].raw
        if v[0] == 1:
            meshed.add((bi, mi, v[1]))
        if struct.unpack_from("<2i", raw, 0x18) != v:
            struct.pack_into("<2i", raw, 0x18, *v)
            changed += 1
    return changed, meshed


def _lid_targets_refused(bad):
    """Over [(eyeball empty, target component, value, radius, record, offset)], asks, then
    writes each component as the float32 next to the radius toward zero, with its sign.
    Refused where a radius is not positive, since no target lies inside it. Writing no
    lid flexes would not help: the game takes the asin for every eyeball
    (`r_studioflex.cpp:118`)."""
    if not bad:
        return
    text = ("an eyeball's Upper aim and Lower aim (VTMB eyeball panel) have to lie inside its "
            "radius, since past it the game has no angle to turn the lid to and Blender "
            "disables the lid driver: %s. Lower the number or enlarge the sphere"
            % listed(("%s %s is %g, radius %g" % x[:4] for x in bad), "; "))
    if any(write_mod.f32(x[3]) <= 0.0 for x in bad):
        raise build_mod.Refused(text)
    ask("lid_target_past_radius", None, text,
        [("clamp", "Clamp each number to just below the radius",
          "Each number named is written as the largest float below its eyeball's "
          "radius, keeping its sign, so the lid turns as far as the game can take it, and "
          "the rest is written as the scene has it. The scene keeps its numbers")])
    for _name, _component, t, radius, rec, at in bad:
        bits = struct.unpack("<I", struct.pack("<f", radius))[0]
        below = struct.unpack("<f", struct.pack("<I", bits - 1))[0]
        struct.pack_into("<f", rec.raw, at, math.copysign(below, t))


def _eye_pairs(recs, want):
    """[(index, record, empty or None)] over one model's eyeball records.

    Record i is the empty stamped `vtmb_eyeball` i, the first by name when a copy claims
    the same index; `want` comes sorted that way from `eyeball_objects`.
    """
    claim = {}
    for obj in want:
        claim.setdefault(int(obj["vtmb_eyeball"]), obj)
    return [(i, rec, claim.get(i)) for i, rec in enumerate(recs)]


def _mouth_bone(m, arm_obj, mouth, record_bone=None):
    """(the index in `m` of the bone the `vtmb_mouth` stash is on, or None, the 3x4 to that
    bone's space where a deleted bone's mouth passed to it, else None)."""
    bmap, moved = bone_map(m, arm_obj), None
    pb, was = stashed_bone(arm_obj, str(mouth["bone"]), mouth.get("bone_stamp"), record_bone)
    if pb is not None:
        name = {v: k for k, v in bmap.items()}.get(pb.name, pb.name)
    else:
        was = stamped_bones_in_file(m, arm_obj).get(was, was)
        name, at = _passed_to(m, bmap, was)
        moved = at if name != was else None
    return next((b.index for b in m.bones if b.name == name), None), moved


def _apply_mouth(d, m, arm_obj, out):
    """The one mstudiomouth_t, written only where the scene says something else.

    All three fields are the scene's to set.  Over the 200 shipped carriers the names are
    unanimous -- `Bip01 Head`, (0, -1, 0) and `mouth` on 200 of 200 -- but that is Troika's
    rig and not the format: those 200 span 113 distinct bone sets which are all one rig
    family, every one carrying the whole Biped core, and 504 models carry a `Bip01 Head`
    where only 200 carry a mouth.  R_MouthSetupVertexShader reads every one of the three.

    The bone and the flex are NAMES in the stash: the bone index is 6 on 187 carriers, 12
    on 8, 7 on 3 and 14 on 2, and the flexdesc index is 16 on 196 and 0 on 4, so a stored
    index would say the wrong thing the moment a slot moves.
    """
    mouth = arm_obj.get("vtmb_mouth")
    if not mouth:
        # Decision 21: on a scene the import stamped, no stash is a mouth removed. Nothing
        # indexes a mouth record, so the rest of the file stands.
        if d.mouths and arm_obj.get("vtmb_mouths"):
            del d.mouths[:]
            out["mouth_removed"] = True
            return 1
        return 0
    if not d.mouths:
        return _add_mouth(d, m, arm_obj, mouth, out)
    raw = d.mouths[0].raw
    have = struct.unpack_from("<i3fi", raw, 0)
    file_bone = m.bones[have[0]].name if 0 <= have[0] < len(m.bones) else None
    # A key absent means the scene never said, so the file's own value stands -- the rule
    # a spring bone's end bone and an out-of-range blend cell already follow.
    bone = str(mouth.get("bone") or "")
    bi, moved = have[0], None
    if bone:
        bi, moved = _mouth_bone(m, arm_obj, mouth,
                                imported_bone_names(m, arm_obj).get(file_bone))
        if bi is None:
            ask("mouth_bone_not_in_model", None,
                "the mouth is on bone %r, which is not one this model carries" % bone,
                [("keep", "Keep the file's mouth bone",
                  "The mouth stays on the bone the file gives it, and its direction and flex "
                  "are written as the scene has them")])
            bi = have[0]
    fwd = have[1:4]
    if mouth.get("forward") is not None:
        fwd = [float(c) for c in mouth["forward"]]
        if moved is not None:
            fwd = [sum(r[c] * fwd[c] for c in range(3)) for r in moved]
    flex = str(mouth.get("flex") or "")
    fi = build_mod.flexdesc_index(d, flex) if flex else have[4]
    if (have[0] != bi or have[4] != fi
            or not all(_same(a, b) for a, b in zip(have[1:4], fwd))):
        struct.pack_into("<i3fi", raw, 0, bi, fwd[0], fwd[1], fwd[2], fi)
        return 1
    return 0


def _add_mouth(d, m, arm_obj, mouth, out):
    """One mstudiomouth_t on a donor that carries none, off `vtmb_mouth` alone.

    No record holds a value to keep, so a field the stash lacks is refused, as the no-donor
    export refuses it. No mesh field marks a mouth's mesh on any shipped file, so the record
    is the whole of it.
    """
    bone = str(mouth.get("bone") or "")
    flex = str(mouth.get("flex") or "")
    fwd = mouth.get("forward")
    lack = [k for k, v in (("bone", bone), ("forward", fwd), ("flex", flex))
            if v is None or v == ""]
    if lack:
        ask("added_mouth_field_unset", None,
            "the armature's mouth carries no %s, and the donor has no mouth to keep a value "
            "from -- set it in the armature's VTMB eyeballs and mouth panel"
            % " and no ".join(lack), [leave_mouth_out_choice()])
        return 0
    bi, moved = _mouth_bone(m, arm_obj, mouth)
    if bi is None:
        ask("added_mouth_bone_not_in_model", None,
            "the mouth is on bone %r, which is not one this model carries" % bone,
            [leave_mouth_out_choice()])
        return 0
    fwd = [float(c) for c in fwd]
    if moved is not None:
        fwd = [sum(r[c] * fwd[c] for c in range(3)) for r in moved]
    raw = bytearray(20)
    struct.pack_into("<i3fi", raw, 0, bi, *fwd, build_mod.flexdesc_index(d, flex))
    d.mouths.append(build_mod.Rec(raw))
    out["mouth_added"] = True
    return 1


def leave_mouth_out_choice():
    return ("leave", "Leave the mouth out",
            "The file has no mouth record, as with no mouth set in the armature's VTMB "
            "eyeballs and mouth panel, and the rest is written as the scene has it")


EYE_MATERIAL_KEYS = ("vtmb_eyeball_iris", "vtmb_eyeball_glint")


def stamp_eye_materials(obj, textures=()):
    """Puts beside each of `EYE_MATERIAL_KEYS` on the eyeball empty `obj` the material it names, as
    `<key>_material`, and the name, as `<key>_name`. Where that material was renamed since, and is
    in `textures` or on the eye's mesh, the key itself gets the new name."""
    mesh_mat = obj.get(EYE_MESH_MATERIAL_KEY)
    for key in EYE_MATERIAL_KEYS if obj.library is None else ():
        name, was = str(obj.get(key) or ""), obj.get(key + "_name")
        # A name that differs from the stamped one was typed in the panel.
        mat = ((obj.get(key + "_material") if was == name else None)
               or bpy.data.materials.get(name)
               or (mesh_mat if mesh_mat and was is None and name in vmt_names(mesh_mat) else None))
        if not name or mat is None:
            continue
        if mat.name != name and (mat == mesh_mat or mat.name in textures):
            name = obj[key] = mat.name
        obj[key + "_material"], obj[key + "_name"] = mat, name


def _eye_material(d, raw, off, name, added):
    """The iris or glint index at `off`, resolved by name, or the record's own if none.

    The import stamps "" where the index names no texture: walkie_talki1 and sabbat_hand
    hold iris 8 and 10, glint 9, on 4 textures. Resolving "" appended a texture named "".
    """
    name, names = str(name or ""), {r.name for r in d.textures}
    if not name:
        return struct.unpack_from("<i", raw, off)[0]
    if name not in names:
        # The empty still has the name a material was renamed from.
        now = [mat.name for mat in bpy.data.materials if name in vmt_names(mat)]
        if len(now) == 1 and now[0] in names:
            name = now[0]
    return _material_index(d, name, added)


def lid_targets(obj, lids):
    """The two aim points an eyeball record holds: zero without lid flexes, as on the 210
    of 602 shipped records that have none."""
    if not (len(lids) == 8 and any(lids)):
        return [0.0] * 3, [0.0] * 3
    return tuple([float(c) for c in (obj.get(k) or (0.0, 0.0, 0.0))]
                 for k in ("vtmb_eyeball_uppertarget", "vtmb_eyeball_lowertarget"))


# On an eyeball empty, the six numbers of its Upper aim and Lower aim as a file had them.
IMPORTED_LID_TARGETS_KEY = "vtmb_eyeball_imported_targets"


def _num_lid_vertices(obj, models, lids):
    """{`MODEL_ATTR`: how many vertices of `obj` with it the flexes `lids` move}, by the file of
    each model in `models`, `_models_by_number`'s, and by the shape keys for any other. The flexes
    of 24 shipped eyes also move the mesh that draws the eyeball, which is left out."""
    from . import blender_scratch as scratch_mod
    own, others = vertices_by_model(obj)
    tags, out = scratch_mod._point_ints(obj.data, "vtmb_orig"), collections.Counter()
    for number, vertices in ((obj.data.get(MODEL_ATTR) or 0, own), *others.items()):
        if number in models:
            meshes = models[number][1].meshes
            starts = itertools.accumulate((x.numvertices for x in meshes), initial=0)
            moved = {start + v.index for start, x in zip(starts, meshes) if x.materialtype != 1
                     for f in x.flexes if f.name in lids for v in f.verts}
            out[number] += sum(tags[vi] in moved for vi in vertices)
        elif vertices and has_shape_keys(obj):
            base = [tuple(v.co) for v in obj.data.shape_keys.key_blocks[0].data]
            for name, (flexdesc, _targets) in stamped_flex_keys(obj).items():
                kb = obj.data.shape_keys.key_blocks.get(name)
                if kb is not None and str(flexdesc) in lids:
                    now = key_coordinates(obj, kb, base)
                    out[number] += sum(tuple(now[vi]) != base[vi] for vi in vertices)
    return +out


def give_eyes_lid_targets_of_joined_head(arm_obj, objs, m=None):
    """Gives each eyeball whose mesh has only another model's eyelids that model's Upper aim and
    Lower aim, unless the user changed the eyeball's. They are the heights where the ranges of a
    lid's two flexes meet, so they go with the lid's vertices. Answers [(eyeball empty, model
    name)]. `m` is the donor. Runs before the vertices get the numbers of the file written."""
    from . import blender_scratch as scratch_mod
    objs_by_model, numbers = collections.defaultdict(list), set()
    for obj in objs:
        own = obj.data.get(MODEL_ATTR) or 0
        found = set(scratch_mod._point_ints(obj.data, MODEL_ATTR) or ()) - {0}
        if found - {own}:
            objs_by_model[str(obj.get("vtmb_model") or obj.name + ".smd")].append(obj)
            numbers |= found | {own}
    eyes = [(eye, objs_by_model[model]) for model, eyes in eyeball_objects(arm_obj).items()
            for eye in eyes if model in objs_by_model and eye.library is None
            and any(eye.get("vtmb_eyeball_lidflexes") or ())]
    if not eyes:
        return []
    models = _models_by_number(numbers, m)
    targets = {number: {e.lidflexes[6:]: (*e.uppertarget, *e.lowertarget)
                        for e in mo.eyeballs if e.lidflexes} for number, (_x, mo) in models.items()}
    out = []
    for eye, own in eyes:
        lids = tuple(map(str, eye["vtmb_eyeball_lidflexes"]))[6:]
        now = tuple(float(c) for k in ("vtmb_eyeball_uppertarget", "vtmb_eyeball_lowertarget")
                    for c in eye.get(k) or (0.0, 0.0, 0.0))
        in_files = ([tuple(eye[IMPORTED_LID_TARGETS_KEY])] if IMPORTED_LID_TARGETS_KEY in eye
                    else [row for rows in targets.values() for row in rows.values()])
        num_moved = sum((_num_lid_vertices(o, models, lids) for o in own), collections.Counter())
        if not num_moved or now not in in_files:
            continue
        number = num_moved.most_common(1)[0][0]
        want = targets.get(number, {}).get(lids)
        if want is None or any(targets.get(x, {}).get(lids) == now for x in num_moved):
            continue
        eye["vtmb_eyeball_uppertarget"], eye["vtmb_eyeball_lowertarget"] = want[:3], want[3:]
        eye[IMPORTED_LID_TARGETS_KEY] = want
        out.append((eye.name, models[number][1].name))
    return out


def _lid_flex_ids(d, obj):
    """The eight flexdesc indices an eyeball empty's lid flexes name. A shipped record says
    "no lid flexes" by holding zero in all eight, never -1."""
    lids = [str(x) for x in (obj.get("vtmb_eyeball_lidflexes") or ())]
    if len(lids) != 8:
        return [0] * 8
    return [build_mod.flexdesc_index(d, x) if x else 0 for x in lids]


def _set_lid_flexes(raw, ids):
    struct.pack_into("<6i", raw, 0x44, *ids[:6])
    struct.pack_into("<2i", raw, 0x74, *ids[6:])


def _apply_eyeball(d, rec, obj, scale, out, bone=None, settle=None):
    """Rewrite one mstudioeyeball_t off its empty; 1 if any field moved. `bone`, where
    given, is the file bone index the empty is on, written to +0x04. `out["model"]`, where
    given, is the donor `record_space` reads. `settle` is the no-donor export's
    `_FileBones.settled`."""
    raw = rec.raw
    local = record_space(obj, out.get("model"), scale)
    org = tuple(local[r][3] / scale for r in range(3))
    sizes = [local.col[c].to_3d().length for c in range(3)]
    if max(abs(k - 1.0) for k in sizes) <= DIR_EPS:
        sizes = (1.0, 1.0, 1.0)
    up = tuple(c / (sizes[1] or 1.0) for c in local.col[1][:3])
    fw = tuple(c / (sizes[2] or 1.0) for c in local.col[2][:3])
    if settle is not None:
        got = settle(obj, org + up + fw)
        org, up, fw = got[:3], got[3:6], got[6:]
    radius = eyeball_radius(obj, scale, sizes)
    stamp_eye_materials(obj, {r.name for r in d.textures})
    iris, glint = (_eye_material(d, raw, at, obj.get(key), out["materials"])
                   for at, key in zip((0x38, 0x40), EYE_MATERIAL_KEYS))
    iscale = float(obj.get("vtmb_eyeball_iris_scale") or 0.0)
    lids = [str(x) for x in (obj.get("vtmb_eyeball_lidflexes") or ())]
    has_lids = len(lids) == 8 and any(lids)
    aims = [float(c) for k in ("vtmb_eyeball_uppertarget", "vtmb_eyeball_lowertarget")
            for c in (obj.get(k) or (0.0, 0.0, 0.0))]
    upt, lot = lid_targets(obj, lids)
    # Compared as the float32 the record stores, which is what the game divides.
    out["lid_past_radius"] += [
        (obj.name, "%s %s" % (nm, "XYZ"[k]), t, radius, rec, at + 4 * k)
        for nm, at, v in (("Upper aim", 0x5c, upt), ("Lower aim", 0x68, lot))
        for k, t in enumerate(v) if abs(write_mod.f32(t)) >= write_mod.f32(radius)]
    ids = _lid_flex_ids(d, obj)
    file_radius = struct.unpack_from("<f", raw, 0x18)[0]
    key = obj.get("vtmb_eyeball_radius")
    if key is not None:
        key = float(key)
        # The key is no longer the radius the export writes, so one that agrees with
        # neither the sphere nor the file was hand-edited and is being ignored. Said once
        # and then corrected, since a scene re-exported twice would otherwise hear it
        # about a radius it wrote itself.
        if not _same(key, radius) and not _same(key, file_radius):
            out["radius_keys"].append((obj.name, key, radius))
        if not _same(key, radius):
            obj["vtmb_eyeball_radius"] = radius
    # Lid flexes and the two aim points move together on all 602 shipped records -- 392
    # carry both and 210 carry neither -- so either alone is a state the format has never
    # held, and it is named rather than refused.
    if has_lids == all(c == 0.0 for c in aims):
        out["lid_targets"].append((obj.name, has_lids))
    have = (struct.unpack_from("<3f", raw, 0x08) + struct.unpack_from("<f", raw, 0x18)
            + struct.unpack_from("<3f", raw, 0x1c) + struct.unpack_from("<3f", raw, 0x28)
            + struct.unpack_from("<i", raw, 0x38) + struct.unpack_from("<f", raw, 0x3c)
            + struct.unpack_from("<i", raw, 0x40) + struct.unpack_from("<6i", raw, 0x44)
            + struct.unpack_from("<3f", raw, 0x5c) + struct.unpack_from("<3f", raw, 0x68)
            + struct.unpack_from("<2i", raw, 0x74))
    want = (org + (radius,) + up + fw + (iris, iscale, glint)
            + tuple(ids[:6]) + tuple(upt) + tuple(lot) + tuple(ids[6:]))
    # 0-2 org, 3 radius, 4-6 up, 7-9 forward, 10 iris, 11 iris_scale, 12 glint,
    # 13-18 the six lid flexes, 19-21 uppertarget, 22-24 lowertarget, 25-26 the two lids.
    ints = (10, 12, 13, 14, 15, 16, 17, 18, 25, 26)
    rebone = bone is not None and struct.unpack_from("<i", raw, 0x04)[0] != bone
    if not rebone and all((a == b) if i in ints else
                          (_same_dir(a, b) if 4 <= i <= 9 else _same(a, b))
                          for i, (a, b) in enumerate(zip(have, want))):
        return 0
    if bone is not None:
        struct.pack_into("<i", raw, 0x04, bone)
    struct.pack_into("<3f", raw, 0x08, *org)
    struct.pack_into("<f", raw, 0x18, radius)
    struct.pack_into("<3f", raw, 0x1c, *up)
    struct.pack_into("<3f", raw, 0x28, *fw)
    struct.pack_into("<ifi", raw, 0x38, iris, iscale, glint)
    _set_lid_flexes(raw, ids)
    struct.pack_into("<3f", raw, 0x5c, *upt)
    struct.pack_into("<3f", raw, 0x68, *lot)
    return 1


def apply_accessories(d, m, arm_obj, scale, kept_stray_empties=(), written=None):
    """Both record arrays back into the description, written only where they differ.

    Comparison is against the packed float32 and not the Python float, the way
    `apply_springbones` does it, so a record the user never touched cannot rewrite the
    bytes it came from. `written` collects "attachments" and "hitboxsets", the `written` of
    each reader.
    """
    changed = 0
    written = {} if written is None else written
    file_records = [(r.name,) + struct.unpack_from("<ii", r.raw, 4)
                    + (struct.unpack_from("<12f", r.raw, 12),) for r in d.attachments]
    want = read_attachments(m, arm_obj, scale, file_records, kept_stray_empties,
                            written.setdefault("attachments", []))
    if len(want) != len(d.attachments):
        d.attachments = d.attachments[:0]
        for name, kind, bone, local in want:
            build_mod.add_attachment(d, name, bone,
                                     (local[0:4], local[4:8], local[8:12]), kind)
        changed += len(want)
    else:
        for rec, (name, kind, bone, local) in zip(d.attachments, want):
            if rec.name != name:
                rec.name = name
                changed += 1
            have = struct.unpack_from("<ii", rec.raw, 4) + struct.unpack_from("<12f", rec.raw, 12)
            if (have[0], have[1]) != (kind, bone) or not _is_same_attachment(have[2:], local):
                struct.pack_into("<ii12f", rec.raw, 4, kind, bone, *local)
                changed += 1

    file_sets = [(r.name, [struct.unpack_from("<ii", x.raw, 0)
                           + (struct.unpack_from("<6f", x.raw, 8),) for x in r.kids])
                 for r in d.hitboxsets]
    want = read_hitboxsets(m, arm_obj, scale, file_sets, kept_stray_empties,
                           written.setdefault("hitboxsets", []))
    have = [(n, [(b, g) + v for b, g, v in recs]) for n, recs in file_sets]
    same = len(want) == len(have) and all(
        wn == hn and len(wb) == len(hb)
        and all((b, g) == (h[0], h[1]) and all(_same(x, y) for x, y in zip(v, h[2:]))
                for (b, g, v), h in zip(wb, hb))
        for (wn, wb), (hn, hb) in zip(want, have))
    if not same:
        d.hitboxsets = d.hitboxsets[:0]
        for name, recs in want:
            build_mod.add_hitbox(d, swap_reversed_hitbox_corners(
                [(b, g, v[0:3], v[3:6]) for b, g, v in recs], d, name), name)
        changed += sum(len(r) for _n, r in want) or 1
    if changed:
        build_mod.mark_bones_used(d)
    return changed


def restamp_accessories(arm_obj, written, volumes):
    """The ordinal stamps of the attachment, hitbox and cloth volume empties set to the places
    their records have in the file written over the armature's own. An empty that was left out
    names no record any more. `written` is `apply_accessories`' and `volumes`
    `apply_cloth_volumes`'."""
    sets = written.get("hitboxsets", ())
    set_at = {k: i for i, (k, _empties) in enumerate(sets)}
    at = {o: i for i, o in enumerate(written.get("attachments", ()))}
    at.update((o, i) for _k, empties in sets for i, o in enumerate(empties))
    for obj in {*arm_obj.children_recursive, *at} if written else ():
        if obj.get("vtmb_hitbox_group") is not None or obj.get("vtmb_hitboxset") is not None:
            k = int(obj.get("vtmb_hitboxset_index") or 0)
            obj["vtmb_hitboxset_index"] = set_at.get(k, k)
        for key, stamp in (("vtmb_attachment", "vtmb_attachment_index"),
                           ("vtmb_hitbox_group", "vtmb_hitbox_index")):
            if obj.get(key) is None:
                continue
            if obj in at:
                obj[stamp] = at[obj]
            else:
                obj.pop(stamp, None)
            break
    rows = {(gi, stamp): ordinals for gi, stamp, ordinals in volumes}
    left = {}
    for obj in sorted(arm_obj.children_recursive, key=lambda o: o.name):
        stamp = next((s for s in ("vtmb_cloth_capsule", "vtmb_cloth_sphere")
                      if obj.get(s) is not None), None)
        row = (obj.get("vtmb_cloth_volume_model"), stamp)
        if row not in rows or VOLUME_MESH_KEY in obj:
            continue
        k = int(obj[stamp])
        if k in rows[row]:
            obj[stamp] = rows[row].index(k)
            obj.pop("vtmb_cloth_added", None)
        else:
            # Both ends of a capsule keep one number, past every record of the file.
            past = left.setdefault(row, {})
            obj[stamp] = len(rows[row]) + past.setdefault(k, len(past))


# On a volume added to a mesh object no file holds yet: that object. The export numbers it.
VOLUME_MESH_KEY = "vtmb_cloth_volume_mesh"
# On a volume that an export without a donor numbered anew: the `MODEL_ATTR` and the tag of a
# vertex that only its mesh has, since a piece separated before has the numbers of the same model.
VOLUME_VERTEX_KEY = "vtmb_cloth_volume_vertex"


def volume_model_meshes(arm_obj):
    """({model number: the mesh object with it}, {the numbers of the imported file's models that
    no mesh object has}). A mesh under no armature counts too."""
    from . import blender_panel
    meshes = {int(o["vtmb_index"]): o for o in bpy.data.objects
              if o.type == "MESH" and o.users_scene and o.get("vtmb_index") is not None
              and blender_panel.owning_armature(o) in (arm_obj, None)}
    count = sum(len(row["models"]) for row in arm_obj.get("vtmb_bodyparts") or ())
    return meshes, set(range(count)) - set(meshes)


def numbered_vertices(me):
    """{(its `MODEL_ATTR`, its tag)} of each vertex of `me` that an import or export numbered."""
    from . import blender_scratch as scratch_mod
    models, tags = (scratch_mod._point_ints(me, name) for name in (MODEL_ATTR, "vtmb_orig"))
    checks = scratch_mod._point_vectors(me, TAG_CHECK_ATTR, 3)
    if models is None or tags is None or checks is None:
        return set()
    return {(model, tag) for model, tag, (check, *_first) in zip(models, tags, checks)
            if round(check) == tag_check(tag)}


def _attach_volumes(arm_obj, obj, volumes):
    """Puts `volumes`, cloth volume empties of one model, on the model of the mesh object `obj`,
    numbered past those it has."""
    from . import blender_panel
    model = obj.get("vtmb_index")
    for key in ("vtmb_cloth_capsule", "vtmb_cloth_sphere"):
        past = blender_panel._next_volume(arm_obj, model, obj, key)
        ordinals = sorted({int(o[key]) for o in volumes if o.get(key) is not None})
        for o in volumes:
            if o.get(key) is not None:
                o[key] = past + ordinals.index(int(o[key]))
    for o in volumes:
        if model is None:
            o[VOLUME_MESH_KEY] = obj
        else:
            o["vtmb_cloth_volume_model"] = model
            o.pop(VOLUME_MESH_KEY, None)
        o.pop(VOLUME_VERTEX_KEY, None)
        if VOLUME_SPACE_KEY in o:
            o["vtmb_cloth_added"] = True


def attach_joined_volumes(arm_obj, objs, digest=None):
    """Puts the cloth volumes of each model that no mesh object has on the one of `objs` with
    vertices of that model, as after the model's object was joined to that one. `digest` is the
    donor's."""
    from . import blender_scratch as scratch_mod
    meshes, volumes = volume_model_meshes(arm_obj)[0], collections.defaultdict(list)
    for o in arm_obj.children_recursive:
        gi = o.get("vtmb_cloth_volume_model")
        if gi is not None and gi not in meshes and VOLUME_MESH_KEY not in o and o.library is None:
            volumes[gi].append(o)
    if not volumes:
        return
    is_anew, joined = WRITTEN_ANEW_KEY in arm_obj, {}
    digests = {digest, *(o.get(DIGEST_KEY) for o in objs)} - {None}
    for obj in objs:
        numbers = scratch_mod._point_ints(obj.data, MODEL_ATTR)
        joined[obj] = numbered_vertices(obj.data) if is_anew else {
            numbers[vi] for vi in scratch_mod.vertices_of_other_models(obj.data)}
    for gi, of_model in sorted(volumes.items()):
        numbers = ({tuple(o[VOLUME_VERTEX_KEY]) for o in of_model if VOLUME_VERTEX_KEY in o}
                   if is_anew else {model_number(x, gi) for x in digests})
        found = [obj for obj in objs if joined[obj] & numbers]
        if len(found) == 1:
            _attach_volumes(arm_obj, found[0], of_model)


def vertices_by_model(obj):
    """({vertices of the model `obj` was imported as}, {`MODEL_ATTR` of each joined one: its
    vertices}), with 0 for the models an import before `MODEL_ATTR` made. A vertex that the user
    added, that an edit averaged from two models or that no face uses is in neither."""
    from . import blender_scratch as scratch_mod
    me = obj.data
    if scratch_mod._point_ints(me, "vtmb_orig") is None:
        return set(), {}
    own_number, by_number = me.get(MODEL_ATTR) or 0, collections.defaultdict(set)
    left_out = (scratch_mod.vertices_with_averaged_tags(me).keys()
                | scratch_mod.unstamped_vertices(me))
    drawn = {loop.vertex_index for loop in me.loops}
    for vi, x in enumerate(scratch_mod._point_ints(me, MODEL_ATTR) or [0] * len(me.vertices)):
        if vi in drawn and (x == own_number != 0 or vi not in left_out):
            by_number[x].add(vi)
    own = by_number.pop(own_number, set())
    if own and not own_number:
        ident = scratch_mod.identity_map(obj, me)
        # `identity_map` also has a tag past the file's last vertex, if one vertex alone has it.
        num_in_file = len(obj.get("vtmb_orig_co") or ()) // 3
        joined = own if obj.get("vtmb_index") is None else set() if ident is None else (
            own - {vi for j, vi in ident.items() if j < num_in_file}
            - scratch_mod.copied_vertices(obj, me).keys())
        if joined:
            own, by_number[0] = own - joined, joined
    return own, dict(by_number)


def _flex_rows(named):
    """`named`, `named_flex_keys`'s or `stamped_flex_keys`'s, with the targets in float32, so that
    two rows compare exactly."""
    return {name: (str(fd), build_mod.flex_target_key(t)) for name, (fd, t) in named.items()}


def _flex_row_text(rows, name):
    """The flex and window that the shape key `name` is written at, by `_flex_rows`'s `rows`."""
    fd, targets = rows.get(name, (name, build_mod.FLEX_TARGET))
    return "flex %s at window (%s)" % (fd, ", ".join("%g" % c for c in targets))


# The panel sets no window on a key it takes for the file's own.
SET_WINDOW_TEXT = ("To give a key other ones, copy it, use Set flex and window on the copy and "
                   "delete the original")


# The coordinates of each key in the panel's `FLEX_AUTHORED`, as `_key_checksum` has them, and the
# names of all keys in their order, both from when a flex and window was last set or exported.
FLEX_AUTHORED_CHECKSUMS = "vtmb_flex_authored_checksums"
FLEX_KEY_ORDER = "vtmb_flex_key_order"


def _key_checksum(kb):
    co = array.array("f", bytes(12 * len(kb.data)))
    kb.data.foreach_get("co", co)
    return "%08x" % zlib.crc32(co)


def renamed_authored_keys(obj):
    """{new name: (old name, flex, its four targets)} of the shape keys that the user renamed since
    the panel set a flex and window on them. A key with no stamp is such a one if it alone has the
    coordinates of a key that is gone, or stands between the two keys that were beside that one.
    A flex with the key's old name gets the new one, unless something else names the flex."""
    from . import blender_panel
    if not has_shape_keys(obj) or FLEX_KEY_ORDER not in obj:
        return {}
    blocks = obj.data.shape_keys.key_blocks
    names, stamped = [kb.name for kb in blocks], stamped_flex_keys(obj)
    new = [name for name in names[1:] if name not in stamped]
    checksums = {str(name): str(x) for name, x in zip(
        obj.get(blender_panel.FLEX_AUTHORED) or (), obj.get(FLEX_AUTHORED_CHECKSUMS) or ())
        if name not in names and name in stamped}
    if not new or not checksums:
        return {}
    order, now = [str(x) for x in obj[FLEX_KEY_ORDER]], {x: _key_checksum(blocks[x]) for x in new}
    # Many keys can move nothing.
    unmoved = _key_checksum(blocks[0])
    beside = {x: (names[i - 1], names[i + 1]) for i, x in enumerate(names[:-1]) if i}
    found = {}
    for old, checksum in checksums.items():
        same = [x for x in new if now[x] == checksum != unmoved]
        at = order.index(old) if old in order else 0
        if not same and 0 < at < len(order) - 1:
            same = [x for x in new if beside.get(x) == (order[at - 1], order[at + 1])]
        if len(same) == 1:
            found.setdefault(same[0], []).append(old)
    found = {name: old[0] for name, old in found.items() if len(old) == 1}
    if not found:
        return {}
    flexes = [str(stamped.get(x, (x,))[0]).lower() for x in names[1:] if x not in found]
    flexes += [str(stamped[old][0]).lower() for old in found.values()]
    named = _flexes_of_rules_and_lids(blender_panel.owning_armature(obj))
    out = {}
    for name, old in found.items():
        fd, targets = str(stamped[old][0]), stamped[old][1]
        if (fd == old and old.lower() not in named and flexes.count(old.lower()) == 1
                and name.lower() not in flexes
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)):
            fd = name
        out[name] = old, fd, tuple(float(c) for c in targets)
    return out


def _flexes_of_rules_and_lids(arm_obj):
    """The flexes, in lower case, that a flex rule or an eyelid of `arm_obj` writes or reads."""
    if arm_obj is None:
        return set()
    out = set()
    for line in arm_obj.get("vtmb_flexrules") or ():
        flex, _equals, expr = str(line).lower().partition("=")
        out |= {flex.strip(), *re.findall(r"%([a-z_][a-z0-9_]*)", expr)}
    for eyes in eyeball_objects(arm_obj).values():
        out |= {str(x).lower() for eye in eyes for x in eye.get("vtmb_eyeball_lidflexes") or ()}
    return out


def stamp_authored_key_places(obj):
    """Puts on `obj` what `renamed_authored_keys` knows a renamed key by. A key that is gone
    keeps the checksum it had."""
    from . import blender_panel
    authored = [str(x) for x in obj.get(blender_panel.FLEX_AUTHORED) or ()]
    if not authored or not has_shape_keys(obj) or obj.library is not None:
        return
    blocks = obj.data.shape_keys.key_blocks
    was = dict(zip(authored, [str(x) for x in obj.get(FLEX_AUTHORED_CHECKSUMS) or ()]))
    obj[FLEX_AUTHORED_CHECKSUMS] = [_key_checksum(blocks[x]) if x in blocks else was.get(x, "")
                                    for x in authored]
    obj[FLEX_KEY_ORDER] = [kb.name for kb in blocks]


def move_stamps_to_renamed_keys(obj):
    """Stamps each of `renamed_authored_keys` with its flex and window under its new name.
    [(old name, new name, `_flex_row_text`)]."""
    from . import blender_panel
    if obj.library is not None:
        return []
    renamed = renamed_authored_keys(obj)
    if renamed:
        new_name = {old: name for name, (old, _fd, _targets) in renamed.items()}
        for key in ("vtmb_flex_names", blender_panel.FLEX_AUTHORED):
            obj[key] = [new_name.get(x, x) for x in map(str, obj[key])]
        obj["vtmb_flex_descs"] = [renamed[x][1] if x in renamed else str(fd) for x, fd in zip(
            obj["vtmb_flex_names"], obj["vtmb_flex_descs"])]
    stamp_authored_key_places(obj)
    rows = _flex_rows(stamped_flex_keys(obj))
    return [(old, name, _flex_row_text(rows, name))
            for name, (old, _fd, _targets) in renamed.items()]


# {reason: {shape key name: its `_flex_row_text`, then in a clash what the other models have}}
UNSURE_FLEXES_KEY = "vtmb_unsure_flexes"


def _unsure_flexes(obj):
    """What `UNSURE_FLEXES_KEY` holds, without the keys since deleted or given another window."""
    rows, blocks = _flex_rows(stamped_flex_keys(obj)), obj.data.shape_keys.key_blocks
    unsure = obj.get(UNSURE_FLEXES_KEY)
    return {reason: {name: text for name, text in keys.items()
                     if name in blocks and text.startswith(_flex_row_text(rows, name))}
            for reason, keys in (unsure.to_dict() if unsure else {}).items()}


def take_unsure_flex_texts(obj):
    """The texts to warn the user with about the joined shape keys of `obj` that can have a wrong
    flex or window, once an export wrote them. This takes `UNSURE_FLEXES_KEY` off `obj`."""
    if UNSURE_FLEXES_KEY not in obj or not has_shape_keys(obj):
        return []
    unsure = _unsure_flexes(obj)
    del obj[UNSURE_FLEXES_KEY]
    clashes, unread, unnamed = (unsure.get(x) for x in ("clash", "unread", "unnamed"))
    texts = []
    if clashes:
        texts.append("%s: models joined in it have shape keys of one name that their files draw "
                     "at different windows, and a key has only one: %s. To keep both, copy the "
                     "key, undo in each of the two what it does to one model, and use Set flex "
                     "and window on the copy" % (obj.name, listed(
                         ["%s is written as %s" % x for x in clashes.items()], "; ")))
    if unread:
        texts.append("%s: the file of a model joined into it isn't known here, so the flex and "
                     "window of these shape keys can be wrong: %s. Import that model to see its "
                     "own. %s" % (obj.name, listed(unread), SET_WINDOW_TEXT))
    if unnamed:
        texts.append("%s: the file of the model joined into it has no shape keys of these names, "
                     "and a join drops the flex and window set in the panel: %s. %s"
                     % (obj.name, listed(["%s is written as %s" % x for x in unnamed.items()],
                                         "; "), SET_WINDOW_TEXT))
    return texts


# The `FLEX_KEY_STAMPS` of the object's own keys that got a joined model's flex and window.
OWN_FLEX_KEYS_KEY = "vtmb_own_flex_keys"


def _put_own_flex_keys_back(obj):
    """Gives the keys in `OWN_FLEX_KEYS_KEY` their own flex and window again, where the last export
    was cancelled or gave `obj` no new stamps. The joined model can have left `obj` since."""
    from . import blender_import
    if OWN_FLEX_KEYS_KEY in obj:
        rows = {**_flex_rows(stamped_flex_keys(obj)),
                **_flex_rows(stamped_flex_keys(obj[OWN_FLEX_KEYS_KEY]))}
        blender_import.stamp_flex_keys(obj, rows)
        del obj[OWN_FLEX_KEYS_KEY]


def _numbers_of_own_file(arm_obj, objs):
    """The `model_number` of each model in the file that the armature was imported from, by the
    hashes on those of `objs` that came with it."""
    digests = {o.get(DIGEST_KEY) for o in objs if not is_of_other_import(o, arm_obj)} - {None}
    num_models = sum(len(bp["models"]) for bp in arm_obj.get("vtmb_bodyparts") or ())
    return {model_number(digest, gi) for digest in digests for gi in range(num_models)}


def attach_joined_flex_keys(arm_obj, objs, m=None):
    """Puts on each of `objs` the flexdesc and the targets of the shape keys that a join gave it:
    those in the joined model's file, which can be the donor `m`, or else those the armature has
    of its own. A join makes one key of two with one name. All keys of a flex get what the model
    has whose vertices they move most, except one that the user set. Without a vertex of the
    object's own model, the stamps that `prestamp_flexes` finds go too. `UNSURE_FLEXES_KEY` gets
    the keys to warn the user about, and `OWN_FLEX_KEYS_KEY` what the changed ones had. An export
    in place without flexes numbers the joined vertices as the object's own, so a later one finds
    none."""
    from . import blender_import
    from . import blender_panel
    joined = {}
    for obj in objs:
        if has_shape_keys(obj) and obj.library is None:
            _put_own_flex_keys_back(obj)
            own, others = vertices_by_model(obj)
            if others and not (own and prestamp_flexes(obj)):
                joined[obj] = own, others
    models = _models_by_number({x for _own, others in joined.values() for x in others}, m)
    in_file = {x: _flex_rows(blender_import.named_flex_keys(mo)) for x, (_m, mo) in models.items()}
    of_armature = _flex_rows(stamped_flex_keys(arm_obj))
    for x in _numbers_of_own_file(arm_obj, objs) - in_file.keys():
        in_file[x] = of_armature
    # The game's files also move the hair beside a head by one step, about 0.03 units.
    min_distance = 1.5 * FLEX_POS_STEP * float(arm_obj.get("vtmb_scale", 1.0) or 1.0)
    for obj, (own, others) in joined.items():
        rows, unsure = _flex_rows(stamped_flex_keys(obj)), _unsure_flexes(obj)
        clashes, unread, unnamed = (unsure.setdefault(x, {})
                                    for x in ("clash", "unread", "unnamed"))
        was, authored = dict(rows), set(obj.get(blender_panel.FLEX_AUTHORED) or ())
        numbers = sorted(others, key=lambda x: -len(others[x]))
        blocks = obj.data.shape_keys.key_blocks
        base = [tuple(v.co) for v in blocks[0].data]
        # None is the object's own model.
        rows_of, vertices = {**in_file, None: was}, {None: own, **{x: others[x] for x in numbers}}
        flex_of_key = {name: row[0] for x in reversed(vertices)
                       for name, row in rows_of.get(x, {}).items()}
        distances, flex_distances = {}, collections.defaultdict(collections.Counter)
        for kb in blocks[1:]:
            moved = [math.dist(*x) for x in zip(key_coordinates(obj, kb, base), base)]
            distances[kb.name] = {x: sum(moved[vi] for vi in vis if moved[vi] > min_distance)
                                  for x, vis in vertices.items()}
            flex_distances[flex_of_key.get(kb.name, kb.name)].update(distances[kb.name])
        for name, of_key in distances.items():
            of_flex = flex_distances[flex_of_key.get(name, name)]
            moving, last_clash = [x for x in numbers if of_key[x]], clashes.get(name)
            for keys in unsure.values() if any(of_flex[x] for x in numbers) else ():
                keys.pop(name, None)
            known = [x for x in vertices if vertices[x] and name in rows_of.get(x, ())]
            known = [x for x in known if of_flex[x]] or ([] if moving else known)
            chosen = (None if None in known and name in authored
                      else max(known, key=of_flex.__getitem__, default=0))
            if chosen is not None and name in authored:
                continue
            if chosen != 0:
                rows[name] = rows_of[chosen][name]
            # Subdivided vertices of a mesh without a model number can count as joined, under 0.
            if not chosen and any(x not in models and name not in in_file.get(x, ()) for x in moving
                                  if x or obj.data.get(MODEL_ATTR) or not of_key[None]):
                if chosen == 0 and name in of_armature:
                    rows[name] = of_armature[name]
                unread[name] = _flex_row_text(rows, name)
            elif moving and chosen == 0 and not of_key[None]:
                copied = re.fullmatch(r"(.+)\.\d{3,}", name)
                taken = {row for key, row in rows.items() if key in blocks and key != name}
                left = [row for x in moving for key, row in in_file[x].items() if copied
                        and row[0] == copied[1] and key not in blocks and row not in taken]
                if left:
                    rows[name] = left[0]
                unnamed[name] = _flex_row_text(rows, name)
            differing = [row for row in dict.fromkeys(rows_of[x][name] for x in known if of_flex[x])
                         if row != rows[name]]
            if differing:
                clashes[name] = "%s, and another model has %s" % (
                    _flex_row_text(rows, name),
                    listed([_flex_row_text({name: row}, name) for row in differing]))
            # An export without flexes numbered that clash's other model as the object's own.
            elif last_clash and of_flex[None] and rows[name] == was.get(name):
                clashes[name] = last_clash
        for key in FLEX_KEY_STAMPS if prestamp_flexes(obj) else ():
            obj.pop(key, None)
        if rows != was:
            blender_import.stamp_flex_keys(obj, rows)
            changed, own_keys = {k: row for k, row in was.items() if rows[k] != row}, {}
            blender_import.stamp_flex_keys(own_keys, changed)
            if own_keys:
                obj[OWN_FLEX_KEYS_KEY] = own_keys
        if any(unsure.values()):
            obj[UNSURE_FLEXES_KEY] = unsure
        else:
            obj.pop(UNSURE_FLEXES_KEY, None)


def _numbers_of_deleted_volume_models(m, arm_obj):
    """The scene's model numbers of the cloth volumes whose mesh object is gone and whose number is
    another model's in the armature's own file `m`, an empty `null` one's included. An export
    without a donor by an older addon left them so. No shipped model without a vertex has a
    volume."""
    meshes = volume_model_meshes(arm_obj)[0]
    models = [mo for bp in m.bodyparts for mo in bp.models]
    names = [str(x) for bp in arm_obj.get("vtmb_bodyparts") or () for x in bp["models"]]
    numbers = {int(o["vtmb_cloth_volume_model"]) for o in arm_obj.children_recursive
               if o.get("vtmb_cloth_volume_model") is not None and VOLUME_MESH_KEY not in o}
    if arm_obj.get(WRITTEN_ANEW_KEY) == mdl_digest(m.d):
        return numbers - set(meshes)
    if not same_file(arm_obj.get("vtmb_source"), m.path):
        return set()
    return {gi for gi in numbers - set(meshes) if 0 <= gi < len(models) and (
        not models[gi].numvertices or gi < len(names) and models[gi].name != names[gi])}


def _ask_about_volumes_of_repeated_names(m, arm_obj):
    """The scene's numbers of the models whose cloth volumes the user answered to leave out: those
    with no mesh object and a name that several models had, where the armature's own file `m` is
    not the one that the scene's numbers are from. An export without a donor by an older addon
    left them so."""
    meshes, digest = volume_model_meshes(arm_obj)[0], mdl_digest(m.d)
    models = [mo.name for bp in m.bodyparts for mo in bp.models]
    names = [str(x) for bp in arm_obj.get("vtmb_bodyparts") or () for x in bp["models"]]
    if (WRITTEN_ANEW_KEY in arm_obj or not arm_obj.get("vtmb_cloth_volumes")
            or not same_file(arm_obj.get("vtmb_source"), m.path)
            or all(o.get(DIGEST_KEY) == digest for o in meshes.values())):
        return set()
    volumes, out = collections.defaultdict(list), set()
    for o in arm_obj.children_recursive:
        gi = o.get("vtmb_cloth_volume_model")
        if (gi is not None and VOLUME_MESH_KEY not in o and gi not in meshes
                and 0 <= gi < min(len(names), len(models)) and names[gi] == models[gi]
                and names.count(names[gi]) > 1):
            volumes[int(gi)].append(o.name)
    for gi, empties in sorted(volumes.items()):
        model, one = "model %d, %r" % (gi, names[gi]), len(empties) == 1
        if ask("cloth_volumes_of_repeated_model_name", str(gi),
               "cloth volume %s %s %s to a deleted mesh object. %d models had its name %r, and "
               "nothing says whether %s of the file is that one or another, since %s is not the "
               "file that the scene's numbers are from"
               % ("empty" if one else "empties", listed(map(repr, sorted(empties))),
                  "belongs" if one else "belong", names.count(names[gi]), names[gi], model,
                  os.path.basename(m.path)),
               [("leave", "Leave it out" if one else "Leave them out",
                 "%s has no cloth volume of the deleted object, and the rest is written as the "
                 "scene has it" % model),
                ("write", "Write it there" if one else "Write them there",
                 "%s has the cloth volumes of the deleted object, and the rest is written as the "
                 "scene has it" % model)]) == "leave":
            out.add(gi)
    return out


def _volume_models_by_name(m, arm_obj):
    """{model number in the scene: that in the armature's own file `m`} of the mesh objects whose
    number is another model's there and whose name one model has. `m` is then not the file that
    their numbers are from."""
    names, digest = [mo.name for bp in m.bodyparts for mo in bp.models], mdl_digest(m.d)
    if not same_file(arm_obj.get("vtmb_source"), m.path):
        return {}
    return {gi: names.index(o["vtmb_model"]) for gi, o in volume_model_meshes(arm_obj)[0].items()
            if o.get(DIGEST_KEY) != digest and names.count(o.get("vtmb_model")) == 1
            and names[gi:gi + 1] != [o["vtmb_model"]]}


def _models_written_anew(m, arm_obj):
    """{mesh object: flat index of its model in `m`, which an export without a donor wrote over
    the armature's own file}: by the number that export gave each mesh, else by name as
    `ask_about_models_written_anew` has it."""
    from . import blender_panel
    at = collections.defaultdict(list)
    names = [mo.name for bp in m.bodyparts for mo in bp.models]
    # An export by an older addon left the armature's list of models as it was.
    has_numbers_of_file = names == [
        str(x) for bp in arm_obj.get("vtmb_bodyparts") or () for x in bp["models"]]
    for gi, name in enumerate(names):
        at[name].append(gi)
    objs = [o for o in bpy.data.objects if o.type == "MESH" and o.users_scene
            and blender_panel.owning_armature(o) == arm_obj]
    out = {}
    for o in sorted(objs, key=lambda o: (o.get("vtmb_index", len(names) + len(objs)), o.name)):
        left = at[str(o.get("vtmb_model") or o.name + ".smd")]
        if has_numbers_of_file and o.get("vtmb_index") is not None:
            if o["vtmb_index"] in left:
                left.remove(o["vtmb_index"])
                out[o] = o["vtmb_index"]
        elif left:
            out[o] = left.pop(0)
    return out


def cloth_volume_objects(arm_obj, appended=None, renumbered=None, deleted=(), left_out=()):
    """({(model, capsule): {end: empty}}, {(model, sphere): empty}) off the import's stamps.

    The model is the flat index `vtmb_index` uses, since model names repeat and can be empty.
    A volume naming a mesh object has that object's index in `appended`,
    {object name: flat index}, or a negative number where it has none, as one of a model in
    `deleted` has. `renumbered` is {model number in the scene: the file's}. The volumes of the
    models in `left_out` are in neither. Where several empties claim one end or one sphere, asks
    which one is written.
    """
    cap_claims, sph_claims = {}, {}
    for obj in arm_obj.children_recursive:
        gi = obj.get("vtmb_cloth_volume_model")
        if gi is None:
            continue
        if VOLUME_MESH_KEY in obj:
            mesh = obj[VOLUME_MESH_KEY]
            gi = -1 - int(gi)
            if mesh is not None:
                gi = (appended or {}).get(mesh.name, gi)
        elif gi in left_out:
            continue
        elif gi in deleted:
            gi = -1 - int(gi)
        else:
            gi = (renumbered or {}).get(gi, gi)
        if obj.get("vtmb_cloth_capsule") is not None:
            key = (int(gi), int(obj["vtmb_cloth_capsule"]),
                   int(obj.get("vtmb_cloth_capsule_end") or 0))
            cap_claims.setdefault(key, []).append(obj)
        elif obj.get("vtmb_cloth_sphere") is not None:
            key = (int(gi), int(obj["vtmb_cloth_sphere"]))
            sph_claims.setdefault(key, []).append(obj)
    caps, sphs = {}, {}
    for (gi, k, end), objs in cap_claims.items():
        caps.setdefault((gi, k), {})[end] = objs[0] if len(objs) == 1 else _pick_volume_empty(
            "empties_claim_one_capsule_end", "%d/%d/%d" % (gi, k, end), objs,
            "end %d of cloth capsule %d on %s" % (end, k, volume_model_text(gi, objs[0])),
            "Add cloth capsule")
    for (gi, k), objs in sph_claims.items():
        sphs[(gi, k)] = objs[0] if len(objs) == 1 else _pick_volume_empty(
            "empties_claim_one_cloth_sphere", "%d/%d" % (gi, k), objs,
            "cloth sphere %d on %s" % (k, volume_model_text(gi, objs[0])), "Add cloth sphere")
    return caps, sphs


def volume_model_text(gi, obj):
    if gi >= 0 and VOLUME_MESH_KEY not in obj:
        return "model %d" % gi
    mesh = obj.get(VOLUME_MESH_KEY)
    return ("a mesh object that was joined to another or deleted" if mesh is None else
            "mesh object %r" % mesh.name if mesh.users_scene else
            "mesh object %r, which was joined to another or deleted" % mesh.name)


def ask_to_leave_out_volumes(caps, sphs, is_written, absent_text):
    """Asks to leave out the volumes whose model `is_written` says no to, once per model.
    `absent_text` ends the question for one naming a model by its number."""
    absent = {}
    for gi, o in ([(key[0], o) for key in sorted(caps)
                   for _e, o in sorted(caps[key].items())]
                  + [(key[0], sphs[key]) for key in sorted(sphs)]):
        if not is_written(gi):
            what = volume_model_text(gi, o)
            absent.setdefault(
                (str(gi), what + absent_text) if gi >= 0
                else (what, what + ", which this export does not write"), []).append(o.name)
    for (instance, what), names in absent.items():
        one = len(names) == 1
        ask("cloth_volume_model_not_in_file", instance,
            "cloth volume %s %s %s %s"
            % ("empty" if one else "empties", listed(map(repr, names)),
               "names" if one else "name", what),
            [("leave", "Leave it out" if one else "Leave them out",
              "%s %s not written, and the rest as the scene has it"
              % (listed(names), "is" if one else "are"))])


def _pick_volume_empty(site, instance, objs, what, add):
    """The one of `objs`, all claiming `what`, that the user picks to write as it."""
    names = [o.name for o in objs]
    if len(names) == 2:
        text = ("%r and %r both say they are %s; delete one, or add another with %s"
                % (names[0], names[1], what, add))
    else:
        text = ("%s all say they are %s; delete all but one, or add others with %s"
                % (listed(map(repr, names)), what, add))
    got = ask(site, instance, text,
              [(n, "Use %s" % n,
                "%s is written as %s, %s left out, and the rest as the scene has it"
                % (n, what, listed(x for x in names if x != n)
                   + (" is" if len(names) == 2 else " are")))
               for n in names[:3]])
    return objs[names.index(got)]


def cloth_volume_radius(obj, scale, donor=True, file_radius=None):
    """A volume's radius in model units: the SPHERE empty's display size times its scale.

    None where the user answered to leave the volume out. An uneven scale asks which axis
    gives the radius. A radius that is not positive asks whether to leave the volume out,
    or on the donor export, where `file_radius` is the file's record of it, to keep that.
    """
    pick = _radius_scale("cloth_volume_scaled_unevenly", "cloth volume", obj,
                         [abs(c) for c in obj.scale], obj.empty_display_size / (scale or 1.0))
    r = obj.empty_display_size * pick / (scale or 1.0)
    if not math.isfinite(r) or r <= 0.0:
        choices = [("leave", "Leave this volume out",
                    "%s is not written, nor the capsule's other end where it is one, and "
                    "the rest as the scene has it" % obj.name)]
        if donor and file_radius is not None:
            choices.append(("keep", "Keep the file's radius",
                            "%s is written with the file's radius %.6g, and the rest as the "
                            "scene has it" % (obj.name, file_radius)))
        got = ask("cloth_volume_radius_not_positive" + ("" if donor else "_without_donor"),
                  obj.name,
                  "cloth volume %r has radius %r, and a collision radius has to be positive"
                  % (obj.name, r), choices)
        return None if got == "leave" else file_radius
    return r


# "model" on a cloth volume empty that this version placed, by a point in model space. An older
# version placed an imported one at that point's numbers in its bone's space, with no stamp.
VOLUME_SPACE_KEY = "vtmb_cloth_volume_space"


class VolumeCentres(object):
    """The centre each cloth volume empty has in its record in `d`, a point in model space at
    the rest pose.

    `m` is the donor or `blender_scratch._FileBones`, `file` the donor or imported `Mdl`, None
    where there is none, and `names` {bone index in `d`: its name in `file`}. `unread` is why
    the import's file could not be read, "" where it was.

    `unstamped` holds (empty, its centre in its bone's space by the file's record, or None
    where the scene's stands) of each volume with no `VOLUME_SPACE_KEY`. `kept` and `moved` are
    the names of those an older version placed: `kept` stood where it put them, and `moved`
    did not.
    """

    def __init__(self, d, m, file, names, scale, unread=""):
        self.d, self.m, self.names, self.scale, self.unread = d, m, names, scale or 1.0, unread
        self.unstamped, self.kept, self.moved = [], [], []
        # {bone name: [(a volume's centre in the bone's space, and as the file has it)]}
        self.in_file = collections.defaultdict(list)
        for mo in [] if file is None else [mo for bp in file.bodyparts for mo in bp.models]:
            for bone, p in [x for c in mo.clothcapsules
                            for x in ((c.bone0, c.p0), (c.bone1, c.p1))] + [
                                (c.bone, c.centre) for c in mo.clothspheres]:
                if 0 <= bone < len(file.bones):
                    b = file.bones[bone]
                    self.in_file[b.name].append((mdl_mod.mat_point(b.posetobone, p), p))

    def _file_centre(self, at, bone, key):
        """The pair of `in_file` whose item `key` is `at` but for float32 rounding, or None."""
        return next((x for x in self.in_file.get(bone, ()) if all(
            abs(a - b) <= max(DIR_EPS, ACC_EPS * max(map(abs, x[1])))
            for a, b in zip(at, x[key]))), None)

    def centre(self, obj, b):
        """The centre of `obj`, whose record goes on bone `b` of `d`: the file's own where the
        empty has not moved in its bone nor the bone in the model."""
        local = bone_space(obj)
        at = tuple(local[r][3] / self.scale for r in range(3))
        deleted = _deleted_parent(obj, self.m)
        name = self.names.get(b) if deleted is None else deleted
        got, rest = self._file_centre(at, name, 0), bone_rest(self.d, b)
        if VOLUME_SPACE_KEY not in obj:
            is_older = not obj.get("vtmb_cloth_added") and obj.parent.get("vtmb_source")
            by_file = None
            if is_older and self.unread:
                if self._ask_where_older() == "imported":
                    self.kept.append(obj.name)
                    self.unstamped.append(
                        (obj, mdl_mod.mat_point(mdl_mod.mat_inverse(rest), at)))
                    return at
            elif is_older and got is None:
                got = self._file_centre(at, name, 1)
                if got is None:
                    self.moved.append(obj.name)
                else:
                    at = by_file = got[0]
                    self.kept.append(obj.name)
            self.unstamped.append((obj, by_file))
        if deleted is not None and deleted in getattr(self.m, "gone", {}):
            at = mdl_mod.mat_point(
                _passed_to(self.m, _surviving_bones(self.m, obj.parent), deleted)[1], at)
        now = mdl_mod.mat_point(rest, at)
        if got is not None and all(abs(x - y) <= REST_POS_EPS for x, y in zip(now, got[1])):
            return got[1]
        return now

    def _ask_where_older(self):
        return ask("cloth_volumes_of_unread_file", None,
                   "an older version of this addon imported this scene's cloth volumes and drew "
                   "them in the wrong place. Nothing says which were moved since, because the "
                   "imported file can't be read: %s" % self.unread,
                   [("imported", "As they were imported",
                     "Each is written at the imported file's place, which is right for one "
                     "nobody moved since, and the rest as the scene has it"),
                    ("drawn", "Where the scene shows them",
                     "Each is written where the scene draws it, which is right for one placed "
                     "by hand since, and the rest as the scene has it")])

    def place_unstamped(self):
        """After an export in place: puts each empty an older version placed where the game has
        its record, and stamps them all."""
        for obj, at in self.unstamped:
            if at is not None:
                by = mathutils.Vector([x * self.scale for x in at]) - bone_space(obj).translation
                obj.location += obj.matrix_parent_inverse.to_3x3().inverted_safe() @ by
            obj[VOLUME_SPACE_KEY] = "model"

    def report(self, is_in_place):
        return {"kept": self.kept, "moved": self.moved, "is_in_place": is_in_place}


def _capsule_radius(ends, gi, k, scale, donor=True, file_radius=None):
    """One capsule's radius off its two ends: the end whose size moved from the file's wins.
    None where the user answered to leave the capsule out."""
    r = []
    for o in ends:
        r.append(cloth_volume_radius(o, scale, donor, file_radius))
        if r[-1] is None:
            return None
    if _same(r[0], r[1]):
        return r[0]
    was = [float(o.get("vtmb_cloth_radius", math.nan)) for o in ends]
    if _same(r[0], was[0]):
        return r[1]
    if _same(r[1], was[1]):
        return r[0]
    got = ask("cloth_capsule_ends_differ", ends[0].name,
              "cloth capsule %d on model %d has radius %.6g at %r and %.6g at %r, and a "
              "capsule has one radius; make the two ends the same size"
              % (k, gi, r[0], ends[0].name, r[1], ends[1].name),
              [("first_end", "Use %s's radius" % ends[0].name,
                "The capsule is written with radius %.6g, and the rest as the scene has it"
                % r[0]),
               ("second_end", "Use %s's radius" % ends[1].name,
                "The capsule is written with radius %.6g, and the rest as the scene has it"
                % r[1])])
    return r[0] if got == "first_end" else r[1]


def _capsule_end_gone(ends, gi, k, donor=True, file_capsule=False):
    """Asks about a capsule of which only one end is left: "leave" writes none of it, and
    "keep", offered on the donor export where the file has the capsule, writes the file's."""
    names = [o.name for o in ends.values()]
    choices = [("leave", "Leave the remaining end out too",
                "%s is not written, so the file holds no capsule %d on model %d, and the "
                "rest as the scene has it" % (" and ".join(names), k, gi))]
    if donor and file_capsule:
        choices.append(("keep", "Keep the file's capsule",
                        "Capsule %d on model %d is written as the donor has it, so the "
                        "deletion is not written, and the rest as the scene has it"
                        % (k, gi)))
    return ask("cloth_capsule_end_gone" + ("" if donor else "_without_donor"), names[0],
               "%s of cloth capsule %d on model %d and the other end is gone; delete it "
               "too, or add a capsule with Add cloth capsule"
               % ("%r is end %d" % (names[0], next(iter(ends))) if len(names) == 1
                  else "%s are ends %s" % (" and ".join(repr(n) for n in names),
                                           " and ".join(str(e) for e in ends)),
                  k, gi), choices)


def _volume_blob(recs, was, fmt, nint):
    """(bytes, records differing from the file's), keeping the file's value in every field
    that agrees, so an edit to one end of a capsule leaves the other end's bytes alone."""
    out, n = [], max(0, len(was) - len(recs))
    for i, r in enumerate(recs):
        f = was[i] if i < len(was) else None
        if f is None:
            out.append(struct.pack(fmt, *r))
            n += 1
            continue
        keep = [a == b if k < nint else _same(a, b) for k, (a, b) in enumerate(zip(f, r))]
        out.append(struct.pack(fmt, *[a if s else b for a, b, s in zip(f, r, keep)]))
        n += not all(keep)
    return b"".join(out), n


def apply_cloth_volumes(d, m, arm_obj, scale, deleted=()):
    """Every model's cloth collision capsules and spheres, rebuilt from the scene's empties.

    `deleted` holds the flat index of each model written with no vertex because its mesh object
    is deleted. Its volumes are asked about.

    Answers `{changed, unread, two_bone, written, deleted}`, `written` being (model, ordinal
    stamp, [its value on the empties of each record written]) and `deleted` the scene's numbers
    of the models whose volumes were left out. An armature without `vtmb_cloth_volumes` was
    imported before volumes were drawn or lacks a volume's bone, so its file keeps its own
    and any volume empty on it is `unread`. `two_bone` is every capsule written with its
    ends on two bones, `(model, capsule, bone name, bone name)`: 0x2c014a00 moves each end
    by its own bone, and none of the 227 shipped capsules does it. `centres` is the
    `VolumeCentres` that took them.
    """
    # `append_models` names each bodypart it adds after its object.
    appended = {d.bodyparts[bi].name: _flat_index(d, bi)
                for bi in range(len(m.bodyparts), len(d.bodyparts))}
    renumbered = {}
    gone = _numbers_of_deleted_volume_models(m, arm_obj)
    if arm_obj.get(WRITTEN_ANEW_KEY) == mdl_digest(m.d):
        # The numbers in `deleted` are the file's, and the scene's can be others.
        at, deleted = _models_written_anew(m, arm_obj), gone
        meshes = volume_model_meshes(arm_obj)[0]
        appended.update((o.name, gi) for o, gi in at.items() if o.get("vtmb_index") is None)
        renumbered = {k: at[o] for k, o in meshes.items() if o in at}
    else:
        deleted = {*deleted, *gone}
        renumbered = _volume_models_by_name(m, arm_obj)
    left_out = _ask_about_volumes_of_repeated_names(m, arm_obj)
    caps, sphs = cloth_volume_objects(arm_obj, appended, renumbered, deleted, left_out)
    deleted = {*deleted, *left_out}
    if not arm_obj.get("vtmb_cloth_volumes"):
        return {"changed": 0, "unread": sum(len(e) for e in caps.values()) + len(sphs),
                "two_bone": []}
    flat = [mr for dbp in d.bodyparts for mr in dbp.kids]
    ask_to_leave_out_volumes(caps, sphs, lambda gi: 0 <= gi < len(flat),
                             ", and the file has %d" % len(flat))
    bmap = bone_map(m, arm_obj)
    file = m
    while isinstance(file, _EditedBones):
        file = file._m
    centres = VolumeCentres(d, m, file, {k: b.name for k, b in enumerate(m.bones)}, scale)
    changed, two, written = 0, [], []
    for gi, mr in enumerate(flat):
        old = mr.extra.get("clothcollide") or b""
        was = [struct.unpack_from("<2i7f", old, i * 36) for i in range(len(old) // 36)]
        recs, ordinals = [], []
        for key in sorted(k for k in caps if k[0] == gi):
            # An end Add Cloth Capsule made can hold the ordinal of a deleted file capsule.
            added = any(o.get("vtmb_cloth_added") for o in caps[key].values())
            file_rec = was[key[1]] if 0 <= key[1] < len(was) and not added else None
            if set(caps[key]) != {0, 1}:
                if _capsule_end_gone(caps[key], gi, key[1], True,
                                     file_rec is not None) == "keep":
                    recs.append(file_rec)
                    ordinals.append(key[1])
                continue
            ends = (caps[key][0], caps[key][1])
            radius = _capsule_radius(ends, gi, key[1], scale, True,
                                     None if file_rec is None else file_rec[2])
            if radius is None:
                continue
            b = []
            for o in ends:
                try:
                    b.append(_accessory_bone(o, m, arm_obj, bmap, "cloth capsule end",
                                             file_rec is not None, True))
                except Question as q:
                    # Leave drops the other end too, which _ask_about_empty's text omits.
                    q.choices = [(v, label, "Neither end of capsule %d on model %d is "
                                  "written, and the rest as the scene has it" % (key[1], gi)
                                  if v == "leave" else text) for v, label, text in q.choices]
                    raise
                if b[-1] in ("keep", "leave"):
                    break
            if b[-1] == "keep":
                recs.append(file_rec)
                ordinals.append(key[1])
            if b[-1] in ("keep", "leave"):
                continue
            if b[0] != b[1]:
                two.append((gi, key[1], ends[0].parent_bone, ends[1].parent_bone))
            p = [centres.centre(o, bi) for o, bi in zip(ends, b)]
            recs.append((b[0], b[1], radius) + p[0] + p[1])
            ordinals.append(key[1])
        written.append((gi, "vtmb_cloth_capsule", ordinals))
        blob, n = _volume_blob(recs, was, "<2i7f", 2)
        if blob != old:
            mr.extra["clothcollide"] = blob
            changed += n
        old = mr.extra.get("clothsphere") or b""
        was = [struct.unpack_from("<if3f", old, i * 20) for i in range(len(old) // 20)]
        recs, ordinals = [], []
        for key in sorted(k for k in sphs if k[0] == gi):
            obj = sphs[key]
            file_rec = (was[key[1]] if 0 <= key[1] < len(was)
                        and not obj.get("vtmb_cloth_added") else None)
            radius = cloth_volume_radius(obj, scale, True,
                                         None if file_rec is None else file_rec[1])
            if radius is None:
                continue
            bi = _accessory_bone(obj, m, arm_obj, bmap, "cloth sphere", file_rec is not None,
                                 True)
            if bi == "keep":
                recs.append(file_rec)
                ordinals.append(key[1])
            if bi in ("keep", "leave"):
                continue
            recs.append((bi, radius) + centres.centre(obj, bi))
            ordinals.append(key[1])
        written.append((gi, "vtmb_cloth_sphere", ordinals))
        blob, n = _volume_blob(recs, was, "<if3f", 1)
        if blob != old:
            mr.extra["clothsphere"] = blob
            changed += n
    in_scene = {gi: k for k, gi in renumbered.items()}
    return {"changed": changed, "unread": 0, "two_bone": two, "deleted": deleted,
            "centres": centres,
            "written": [(in_scene.get(gi, gi), *row) for gi, *row in written]}


def _apply_params(rec, params, names, where):
    """One sequence's paramindex/paramstart/paramend, resolved back from names.

    The resolve and its refusal live in `mdl_build` beside the rest of the record
    layout, so a check can reach them without Blender. A name the file does not carry asks
    first whether to write that axis with none.
    """
    if params is None:
        return 0
    params = list(params)
    for k, p in enumerate(params[:2]):
        name = str(p.get("name") or "")
        if name and name not in names:
            ask("pose_parameter_not_in_file", "%s/%d" % (where, k),
                "sequence %r: pose parameter %r on axis %d is not one the file carries -- "
                "it has %s" % (where, name, k, listed(n for n in names if n) or "none"),
                [("none", "Write the axis with no pose parameter",
                  "Axis %d of sequence %r is written naming no pose parameter, as both axes "
                  "of most shipped sequences are, and the rest as the scene has it"
                  % (k, where))])
            params[k] = {}
    idx, start, end = build_mod.encode_params(params, names, "sequence %r: " % where)
    was = (struct.unpack_from("<2i", rec.raw, mdl_mod.SEQ_PARAMINDEX),
           struct.unpack_from("<2f", rec.raw, mdl_mod.SEQ_PARAMSTART),
           struct.unpack_from("<2f", rec.raw, mdl_mod.SEQ_PARAMEND))
    struct.pack_into("<2i", rec.raw, mdl_mod.SEQ_PARAMINDEX, *idx)
    struct.pack_into("<2f", rec.raw, mdl_mod.SEQ_PARAMSTART, *start)
    struct.pack_into("<2f", rec.raw, mdl_mod.SEQ_PARAMEND, *end)
    return 1 if was != (tuple(idx), tuple(start), tuple(end)) else 0


def sequence_actions(anim_names, source, arm_obj, actions=None, added=None):
    """{animation index: action} for reading Loops and Activity off, the export's map last.

    `match_indices` is what decides which action speaks for which animation everywhere
    else, ties dropped and all, so it decides it here too rather than a second rule
    picking one of three copies by `bpy.data.actions` order. The wider scan is what makes
    the panel's two fields reach the file on an export that replaces no animation at all;
    an action the export is writing wins over one merely stamped from the same file.
    """
    out = dict(match_indices(anim_names, source, arm_obj, added)[0])
    out.update({int(k): v for k, v in (actions or {}).items()})
    return out


# Cleared by blend-index-check.py's `refuse` control, which puts the raise back on a cell
# the stash holds as "" -- the form that failed every export of the four models that ship
# one.
BLEND_KEEP_INDEX = True


def seq_tombstones(arm_obj):
    """[(label, src or None)] for each removal `vtmb_seqs_removed` holds, in the order made.

    An entry is a bare label where a scene before 2026-10-27 wrote it, else {label, src}:
    `src` is the removed entry's and outlives a rename of it, which the label does not. It
    stays after the export in place that answers it, for an older file can still have the
    sequence.
    """
    return [(x, None) if isinstance(x, str) else (str(x.get("label") or ""), x.get("src"))
            for x in arm_obj.get("vtmb_seqs_removed") or ()]


def is_removal_pending(arm_obj, src):
    """Whether the armature's own file still has the removed sequence `src`."""
    labels = file_sequence_labels(arm_obj)
    return src is None or not labels or str(src) in labels


def is_sequence_in_copy(arm_obj, src):
    """Whether an export wrote the sequence of the entry `src` to a copy."""
    return any(str(src) in map(str, row["names"]) for row in arm_obj.get(COPY_SEQS_KEY) or ())


def apply_sequences(d, m, arm_obj, anim_names, actions=None, spans=None, renumbered=None,
                    field_actions=None):
    """Label, activity, group size and the blend grid out of `arm_obj["vtmb_sequences"]`.

    `match_sequences` finds the file's sequence for each entry. An entry the file has none for
    is written anew, and a sequence of the file that the scene doesn't know of stays or goes as
    the user answers. Blends are stored as animation names because an index means nothing once
    the file is re-emitted, so they resolve back through `anim_names`.

    `actions` is {animation index: action}. Two fields are the action's rather than the
    armature's -- the flags word at +0x08, whose bit 0 is Loops, and the activity -- since
    those are the two the panel puts on an Action and the stash is written once at import
    and never again. An action reaches its sequence through the animation its first blend
    names, which is the pairing the import stamps both properties through.

    A blend cell the stash holds as `""` is one whose index named no animation of the file
    -- 8 of the 14012 shipped sequences, over 4 models -- so there is no name to resolve
    and the word the file already carries stands, the rule a knockback record on a deleted
    bone follows.

    The list itself is the scene's as well. `vtmb_seqs_removed` names what a removal
    tombstoned, by `src` where it carries one and else by label, `src` on an entry is its own
    for good, and a trailing entry marked `new` is one the scene authored, which
    `add_sequence` appends, or which is written over the sequence that `match_sequences` or
    `_sequence_already_in_file` finds. A stash with no `src` is one an import before it made,
    which `old_imports` refuses.

    `spans` is {animation index: (first, last)}, the action's frames each animation written
    by this export holds. One an export in place wrote before has them in its sequence's
    `event_range`, where they are not all of the action's.

    `renumbered` is {action name: animation index} for each action written without Blender's
    number and each of `added_slots`, which the stash names by its action.

    Returns (what moved, those cells, what the list edits did).
    """
    stamp_added_sequences(arm_obj)
    stash = list(arm_obj.get("vtmb_sequences") or ())
    moves = {"added": [], "removed": [], "reordered": 0, "orphans": [],
             "autolayers_lost": [], "dangling": [], "missing": [], "twice": [],
             "scene_label": {}, "event_ranges": {}, "events_outside": [], "waiting": [],
             "already_in_file": [], "src_of": None, "without_animation": []}
    index = {**(renumbered or {}), **{n: k for k, n in enumerate(anim_names)}}
    seen, carried_twice = set(), set()
    for name in anim_names:
        (carried_twice if name in seen else seen).add(name)
    n = 0
    # The donor's own: 39 of the 4445 shipped models play an animation from two sequences
    # and 19 carry one no sequence plays, so only what this export changes is reported.
    was_cited = _cited_counts(d)
    was_orphan = {anim_names[k] for k in range(len(anim_names)) if k not in was_cited}

    fresh = 0
    while fresh < len(stash) and stash[len(stash) - 1 - fresh].get("new"):
        fresh += 1
    head = stash[:len(stash) - fresh]
    late = next((k for k, x in enumerate(head) if x.get("new")), None)
    if late is not None:
        ask("added_sequence_before_file_sequence", None,
            "the armature's sequence %d of %d is one the scene added, and an added sequence "
            "is appended, so it has to be the last" % (late, len(stash)),
            [("append", "Write the added sequences last",
              "The sequences the scene added are appended after the file's, in the order "
              "the armature lists them, so the file orders them differently from the "
              "scene, and the rest is written as the scene has it")])
        stash = ([x for x in stash if not x.get("new")]
                 + [x for x in stash if x.get("new")])
        head = [x for x in stash if not x.get("new")]
    removals = seq_tombstones(arm_obj)
    recs, removed, unclaimed, unlisted, of_new = match_sequences(
        d, m, arm_obj, stash, removals, anim_names, renumbered or {}, actions or {})
    recs, recs_of_new = recs[:len(head)], recs[len(head):]
    numbers = [str(x["src"]) for x in head if x.get("src") is not None]
    is_twice = len(set(numbers)) < len(numbers)
    # Before any removal, so a Keep answer leaves the file's list as it was.
    if is_twice or (head and is_of_other_file(m, arm_obj)
                    and not any(r is not None for r in recs)):
        ask("sequences_past_file", None,
            "the armature carries %d sequence%s the file is supposed to already have, %d of "
            "them marked as added, and the file has %d%s"
            % (len(head), "" if len(head) == 1 else "s", fresh, len(d.seqs),
               "" if is_twice else " under other labels"),
            [("keep", "Keep the file's sequence list",
              "The file's sequences are written as it has them, and every sequence edit in "
              "the scene is not")])
        return 0, [], moves

    def remove(rec, label):
        """Takes `rec` out of the file. `label` is what the scene calls it."""
        at = next(k for k, r in enumerate(d.seqs) if r is rec)
        was, lost, orphans, naming = build_mod.remove_sequence(d, at)
        moves["removed"].append(was)
        if label and label != was:
            moves["scene_label"][was] = label
        moves["autolayers_lost"] += lost
        moves["dangling"] += naming
        moves["orphans"] = [a for a in orphans if a not in was_orphan]
        return 1

    is_recorded = _row_of_copy(m, arm_obj, COPY_SEQS_KEY) is not None
    for (label, src), rec in zip(removals, removed):
        if rec is not None:
            n += remove(rec, label)
        elif not is_recorded and is_removal_pending(arm_obj, src):
            # Reported and not refused: an export to another path leaves the mark standing, and
            # the next one removes the sequence off the donor again.
            moves["missing"].append(label)

    added = []
    for x, rec in zip(stash[len(head):], recs_of_new):
        cells = [list(col) for col in x.get("blends") or ()]
        first = str(cells[0][0]) if cells and cells[0] else ""
        label = str(x.get("label") or first)
        lacking = [str(v) for col in cells for v in col if str(v) not in index]
        if first in lacking and "action" in x and x["action"] is None:
            # Its action was deleted before any export wrote it.
            continue
        if lacking and all(_has_action(v) for v in lacking):
            moves["waiting"].append((label, lacking[0]))
            continue
        if first not in index:
            ask("added_sequence_animation_not_in_file", label,
                "the sequence the scene added blends animation %r, which the file does not "
                "have" % first,
                [("leave", "Leave this sequence out",
                  "Sequence %r is not added, and the rest is written as the scene has it"
                  % label)])
            continue
        rec = rec or _sequence_already_in_file(unclaimed, anim_names, label, first, index[first],
                                               index[first] in (renumbered or {}).values())
        if rec is not None:
            unclaimed = [r for r in unclaimed if r is not rec]
            moves["already_in_file"].append(rec.name or "")
            added.append((rec, x))
            continue
        k = build_mod.add_sequence(d, label, index[first], str(x.get("activity") or ""),
                                   int(x.get("flags") or 0))
        moves["added"].append(label)
        added.append((d.seqs[k], x))
        n += 1
    is_any_new = False
    for k, x in enumerate(head):
        if recs[k] is None:
            recs[k], is_new = _sequence_for_entry(d, m, arm_obj, x, unclaimed, anim_names,
                                                  index, moves)
            unclaimed = [r for r in unclaimed if r is not recs[k]]
            is_any_new, n = is_any_new or is_new, n + is_new
    if moves["without_animation"]:
        names = listed([repr(label) for label in moves["without_animation"]])
        them = "it" if len(moves["without_animation"]) == 1 else "them"
        ask("sequence_animations_not_in_file", None,
            "the scene's list of sequences has %s, and the file has neither %s nor an animation "
            "for %s to play" % (names, them, them),
            [("leave", "Leave %s out" % them,
              "The file is written without %s, and the rest as the scene has it" % names)])
    pairs = [(r, x) for r, x in zip(recs, head) if r is not None] + added
    # An armature with no stash says nothing of the file's own sequences.
    if stash or removals:
        without = {k for k, act in (actions or {}).items()
                   if act is not None and has_sequence_removed(arm_obj, act)}
        for rec in _sequences_not_in_scene(pairs, unclaimed, unlisted, anim_names, renumbered,
                                           without):
            n += remove(rec, "")
        moves["src_of"] = of_new + [
            (r, str(x["src"])) for r, x in pairs if x.get("src") is not None]
    at = {id(r): k for k, r in enumerate(d.seqs)}
    want = [at[id(r)] for r in recs if r is not None]
    if any(x.get("moved") for _r, x in added):
        want += [at[id(r)] for r, _x in added]
    if is_any_new or want != sorted(want):
        moves["reordered"] = build_mod.reorder_sequences(
            d, want + [k for k in range(len(d.seqs)) if k not in want])
        n += moves["reordered"]

    if not pairs:
        # Nothing to match, and the two-value early return this used to take made every
        # caller unpack an int -- BUGS 136.
        return n, [], moves
    pp = [r.name or "" for r in getattr(d, "poseparams", [])]
    # Taken from the STASH, not from the file: a scene that renamed a sequence has to be
    # able to name it in another sequence's autolayer list under the new name.
    labels = {}
    at = {id(rec): k for k, rec in enumerate(d.seqs)}
    for rec, s in pairs:
        labels.setdefault(s.get("label") or (rec.name or ""), at[id(rec)])
    for k, rec in enumerate(d.seqs):
        labels.setdefault(rec.name or "", k)
    bones = knockback_bones(d, m, arm_obj)
    out_of_range = []
    for rec, s in pairs:
        label = s.get("label")
        if label and rec.name != label:
            rec.name, n = label, n + 1
        activity = s.get("activity")
        if activity is not None:
            # `""` is written as an empty string and not as a zero word: 2433 of the 14012
            # shipped sequences carry a pointer to one and none carries a zero, so that is
            # what "this sequence claims no activity" looks like in the file.
            activity = str(activity)
            if rec.extra.get("activity") != activity:
                rec.extra["activity"], n = activity, n + 1
        blends = [list(col) for col in s.get("blends") or []]
        hint = [list(col) for col in s.get("blend_index") or []]
        gx, gy = len(blends), max((len(c) for c in blends), default=0)
        # The grid sits inside the 764-byte record at a 0x20 stride, so one that would run
        # past it is left alone rather than written over the fields behind it.
        if not gx or mdl_mod.SEQ_ANIM + (gx - 1) * 0x20 + gy * 2 > len(rec.raw):
            continue
        old_cells = build_mod._seq_anims(rec.raw)
        was = struct.unpack_from("<ii", rec.raw, mdl_mod.SEQ_GROUPSIZE)
        struct.pack_into("<ii", rec.raw, mdl_mod.SEQ_GROUPSIZE, gx, gy)
        if was != (gx, gy):
            n += 1
        for x, col in enumerate(blends):
            for y, name in enumerate(col):
                at = mdl_mod.SEQ_ANIM + x * 0x20 + y * 2
                if not name and BLEND_KEEP_INDEX:
                    # `sequence_stash` writes "" where the file's own index named no
                    # animation, so the word the file carries stands and is reported.
                    out_of_range.append((rec.name or "", x, y,
                                         struct.unpack_from("<h", rec.raw, at)[0]))
                    continue
                a = index.get(name, -1)
                if a < 0:
                    ask("blend_animation_not_in_file", "%s/%s" % (rec.name, name),
                        "sequence %r blends animation %r, which the file does not have"
                        % (rec.name, name),
                        [("keep", "Keep the file's animation in that cell",
                          "The cell keeps the animation the file gives it, and the sequence's "
                          "other edits are written")])
                    continue
                if name in carried_twice:
                    # The name cannot say which copy, and `index` holds the last: the
                    # stash's own index where it still names this animation, else the
                    # word the record carries.
                    h = hint[x][y] if x < len(hint) and y < len(hint[x]) else None
                    w = struct.unpack_from("<h", rec.raw, at)[0]
                    if (h is not None and 0 <= int(h) < len(anim_names)
                            and anim_names[int(h)] == name):
                        a = int(h)
                    elif 0 <= w < len(anim_names) and anim_names[w] == name:
                        a = w
                    else:
                        copies = [k for k, nm in enumerate(anim_names) if nm == name][:3]
                        a = int(ask(
                            "blend_animation_carried_twice", "%s/%d/%d" % (rec.name, x, y),
                            "sequence %r blends animation %r, which the file carries %d "
                            "times, and neither the scene nor the file says which"
                            % (rec.name, name, anim_names.count(name)),
                            [(str(k), "Use animation %d" % k,
                              "Cell %d, %d of sequence %r draws animation %d, one of the "
                              "file's animations called %r, and the rest is written as the "
                              "scene has it" % (x, y, rec.name, k, name))
                             for k in copies]))
                if struct.unpack_from("<h", rec.raw, at)[0] != a:
                    n += 1
                struct.pack_into("<h", rec.raw, at, a)
        now_cells = set(build_mod._seq_anims(rec.raw))
        if not now_cells.issubset(old_cells):
            rec.extra["has_old_cell"] = not now_cells.isdisjoint(old_cells)
        events = s.get("events")
        a = struct.unpack_from("<h", rec.raw, mdl_mod.SEQ_ANIM)[0]
        act, span = (actions or {}).get(a), (spans or {}).get(a)
        if events and act is not None and (span or s.get("event_range")):
            if span:
                moves["event_ranges"][rec.name] = (
                    None if span == action_frames(act) else list(span))
            events, outside = events_over(act, events, *(span or s["event_range"]))
            moves["events_outside"] += outside_event_names(rec, act, outside)
        n += _apply_events(rec, events)
        n += _apply_params(rec, s.get("params"), pp, rec.name)
        n += _apply_seq_tail(rec, s, labels, bones)
    # After the grid, not inside the loop: which animation a sequence names is what picks
    # the action, and the stash has just rewritten it.
    for k, acts in _first_citers(d, actions if field_actions is None
                                 else field_actions).items():
        n += _apply_seq_action(arm_obj, d.seqs[k], acts)
    # Last, off the grid the stash has just written: `_action_seq` reaches only the
    # earlier of two sequences playing one animation.
    moves["twice"] = [anim_names[a] if 0 <= a < len(anim_names) else "animation %d" % a
                      for a, c in sorted(_cited_counts(d).items())
                      if c > 1 and was_cited.get(a, 0) < 2]
    return n, out_of_range, moves


def label_in_file(label):
    """The lower-case label a file has for the scene's `label`, with its plain letters."""
    return (plain_text(label) or label).lower()


def _sequence_already_in_file(unclaimed, anim_names, label, anim, index, is_added):
    """The record of `unclaimed` that an earlier export made of the scene's added sequence
    `label` of the animation `anim` at `index`, or None. Asks where only one of the two agrees,
    unless the scene added the animation too (`is_added`), so that its sequence is no other's.
    One that stays by the answer leaves `unclaimed`."""
    def played(rec):
        a = struct.unpack_from("<h", rec.raw, mdl_mod.SEQ_ANIM)[0]
        return anim if a == index else anim_names[a] if 0 <= a < len(anim_names) else None

    agree = [((r.name or "").lower() == label_in_file(label), played(r) == anim)
             for r in unclaimed]
    for known in [(True, True)] + [(False, True)] * is_added:
        if known in agree:
            return unclaimed[agree.index(known)]
    rec = next((r for r, both in zip(unclaimed, agree) if any(both)), None)
    if rec is None:
        return None
    was = "%r, which plays %r" % (rec.name, played(rec))
    got = ask("added_sequence_may_be_in_file", label,
              "the scene adds the sequence %r, which plays %r. The file has a sequence that the "
              "scene does not know of, %s, and an earlier export of this scene could have made "
              "it" % (label, anim, was),
              [("replace", "Write it over the file's",
                "%s becomes %r with the scene's animation, events and settings, and the file "
                "gets no other sequence for it" % (was, label)),
               ("add", "Add it as another sequence",
                "%s stays as the file has it, and %r is written as a new sequence after it"
                % (was, label))])
    if got != "replace":
        unclaimed.remove(rec)
        return None
    return rec


def is_of_other_file(m, arm_obj):
    """Whether the donor `m` is neither the armature's own file nor a copy for which an export
    recorded the sequences."""
    return (not same_file(arm_obj.get("vtmb_source"), m.path)
            and _row_of_copy(m, arm_obj, COPY_SEQS_KEY) is None)


def _has_action(name):
    """Whether the blend has an action called `name` or imported from an animation called so."""
    return any(name in (a.name, a.get("vtmb_anim_name")) for a in bpy.data.actions)


def _first_animation(rec, anim_names):
    """The name of the animation in the first cell of a sequence record, or None."""
    a = struct.unpack_from("<h", rec.raw, mdl_mod.SEQ_ANIM)[0]
    return anim_names[a] if 0 <= a < len(anim_names) else None


def _first_cell(entry):
    """The name of the animation in the first cell of an entry of `vtmb_sequences`, or ""."""
    cells = [list(col) for col in entry.get("blends") or ()]
    return str(cells[0][0]) if cells and cells[0] else ""


def match_sequences(d, m, arm_obj, stash, removals, anim_names, renumbered, actions):
    """(the record of `d.seqs` for each entry of `stash`, that for each of `removals`, the
    records of no known `src`, those whose entry is neither listed nor removed, (record, `src`)
    for each of `srcs_of_new_sequences` the file has). A record is None where the file has none.

    `COPY_SEQS_KEY` has the `src` of each sequence of the files that this scene read or wrote,
    and another file with the labels and animations of the scene's own has them in its order. A
    sequence without one is found by its label and its animation, then by its label alone where
    the file has as many of that label as are sought. A removal is so only in a file without a
    record: a "" in one is a sequence that the scene had no entry for as the file was written.
    A `src` that is neither listed nor removed can be that of an action deleted since: an entry
    or new action with the same label and animation has taken its place."""
    seqs, names = list(d.seqs), [(r.name or "").lower() for r in d.seqs]
    own = {src: label.lower() for src, label in file_sequence_labels(arm_obj).items()}
    sought = [(str(x.get("src")), str(x.get("label") or ""), x) for x in stash]
    sought += [(str(src), label, None) for label, src in removals]
    in_scene = [label_in_file(label) for _src, label, _x in sought]
    in_file = [own.get(src, label) for (src, _l, _x), label in zip(sought, in_scene)]

    def plays_entry(r, x):
        return x is not None and _first_animation(r, anim_names) == _first_cell(x)

    srcs = _names_in_copy(m, arm_obj, COPY_SEQS_KEY)
    is_recorded = srcs is not None
    if not is_recorded:
        srcs = list(own) or [str(k) for k in range(len(seqs))]
        at = {src: r for src, r in zip(srcs, seqs)}
        placed = [(at[src], label, x) for (src, _l, x), label in zip(sought, in_file)
                  if src in at]
        if own:
            is_alike = list(own.values()) == names and all(
                x is None or plays_entry(r, x) for r, _label, x in placed)
        else:
            is_alike = len({id(r) for r, _label, _x in placed}) == len(seqs) and all(
                (r.name or "").lower() == label or plays_entry(r, x) for r, label, x in placed)
        if not is_alike:
            srcs = [""] * len(seqs)
    by_src = {src: r for src, r in zip(srcs, seqs) if src}
    src_of = {id(r): src for src, r in zip(srcs, seqs)}
    found = [by_src.get(src) for src, _label, _x in sought]

    # An older version of the addon wrote the file, or an export that Ctrl+Z undid.
    rank = {src: k for k, src in enumerate(own)}
    lost = sorted((k for k, (src, _label, x) in enumerate(sought) if found[k] is None and (
        not x.get("new") if x is not None
        else not is_recorded and (src == "None" or is_removal_pending(arm_obj, src)))),
        key=lambda k: rank.get(sought[k][0], len(rank)))

    def free_records(k):
        """[(record, label)] of those that the entry or removal `k` can be."""
        taken, (src, _label, x) = {id(r) for r in found}, sought[k]
        is_unplaced = src == "None" or x is not None and src not in own
        return [(r, name) for r, name in zip(seqs, names)
                if id(r) not in taken and (is_unplaced or not src_of[id(r)])]

    for labels in (in_file, in_scene):
        for k in lost:
            if found[k] is None:
                found[k] = next((r for r, name in free_records(k)
                                 if name == labels[k] and plays_entry(r, sought[k][2])), None)
    for labels in (in_file, in_scene):
        wanted = collections.defaultdict(list)
        for k in lost:
            if found[k] is None:
                wanted[labels[k]].append(k)
        for label, ks in wanted.items():
            same = [r for r, name in free_records(ks[0]) if name == label]
            if len(same) == len(ks):
                for k, r in zip(ks, same):
                    found[k] = r
    # An export gave an added action without a sequence one, before the list had an entry for it.
    for k in lost:
        i = renumbered.get(_first_cell(sought[k][2] or {}))
        if found[k] is None and i is not None:
            found[k] = next((r for r, _name in free_records(k) if struct.unpack_from(
                "<h", r.raw, mdl_mod.SEQ_ANIM)[0] == i), None)

    new_srcs, taken = srcs_of_new_sequences(arm_obj), {id(r) for r in found}
    for k, (_src, _label, x) in enumerate(sought):
        if found[k] is None and x is not None:
            found[k] = next((r for r, name in zip(seqs, names)
                             if id(r) not in taken and src_of[id(r)] not in ("", *new_srcs.values())
                             and name in (in_file[k], in_scene[k]) and plays_entry(r, x)), None)
            taken.add(id(found[k]))
    left, of_new = [r for r in seqs if id(r) not in taken], []
    for act, src in new_srcs.items():
        i = renumbered.get(act.name)
        rec = next((r for r in left if src_of[id(r)] == src or not src_of[id(r)] and (
            _first_animation(r, anim_names) == act.name
            or struct.unpack_from("<h", r.raw, mdl_mod.SEQ_ANIM)[0] == i)), None)
        if rec is not None:
            of_new.append((rec, src))
            left = [r for r in left if r is not rec]
    in_list = {_first_cell(x) for x in stash}
    for r in [r for r in left if src_of[id(r)]]:
        name = _first_animation(r, anim_names)
        act = actions.get(struct.unpack_from("<h", r.raw, mdl_mod.SEQ_ANIM)[0])
        if (act is not None and not act.get("vtmb_source") and act.name not in in_list
                and (r.name or "").lower() in map(label_in_file, (name, act.name))
                and not has_sequence_removed(arm_obj, act)):
            of_new.append((r, src_of_new_sequence(arm_obj, act, src_of[id(r)])))
            left = [x for x in left if x is not r]
    return (found[:len(stash)], found[len(stash):], [r for r in left if not src_of[id(r)]],
            [r for r in left if src_of[id(r)]], of_new)


def _sequence_for_entry(d, m, arm_obj, x, unclaimed, anim_names, index, moves):
    """(the record for an entry `x` of the scene's list whose sequence the file lacks, whether
    this added it). (None, False) where the entry is left out. One of `unclaimed` that stays by
    the answer leaves it."""
    label, first = str(x.get("label") or ""), _first_cell(x)
    lacking = [str(v) for col in x.get("blends") or () for v in col if v and str(v) not in index]
    if lacking and all(_has_action(v) for v in lacking):
        moves["waiting"].append((label, lacking[0]))
        return None, False
    if first not in index:
        moves["without_animation"].append(label)
        return None, False
    leave = ("leave", "Leave this sequence out",
             "The file is written without %r, and the rest as the scene has it" % label)
    said = "the scene's list of sequences has %r, which the file does not have" % label
    rec = next((r for r in unclaimed if _first_animation(r, anim_names) == first), None)
    if rec is not None or is_of_other_file(m, arm_obj):
        choices = [("add", "Add it to the file",
                    "%r is written as a new sequence%s, and the rest as the scene has it"
                    % (label, "" if rec is None else ", %r stays" % rec.name)), leave]
        if rec is not None:
            said += (". The file has %r, which plays the same animation and which the scene does "
                     "not know of" % rec.name)
            choices.insert(0, ("replace", "Write it over the file's",
                               "%r becomes %r with the scene's settings and events, and the "
                               "rest is written as the scene has it" % (rec.name, label)))
        got = ask("sequence_not_in_file", label, said, choices)
        if got == "add" and rec is not None:
            unclaimed.remove(rec)
        if got != "add":
            return (rec if got == "replace" else None), False
    rec = d.seqs[build_mod.add_sequence(d, label, index[first])]
    grid = [list(col) for col in x["blends"]]
    struct.pack_into("<ii", rec.raw, mdl_mod.SEQ_GROUPSIZE, len(grid), len(grid[0]))
    struct.pack_into("<i", rec.raw, mdl_mod.SEQ_NUMBLENDS, len(grid) * len(grid[0]))
    for i, col in enumerate(grid):
        for j, name in enumerate(col):
            struct.pack_into("<h", rec.raw, mdl_mod.SEQ_ANIM + i * 0x20 + j * 2,
                             index.get(str(name), index[first]))
    struct.pack_into("<i", rec.raw, mdl_mod.SEQ_ACTWEIGHT, int(x.get("weight", 1)))
    if x.get("box"):
        struct.pack_into("<6f", rec.raw, mdl_mod.SEQ_BBMIN, *x["box"])
    kbs = x.get("knockbacks") or ()
    if all(kb.get("raw") for kb in kbs):
        rec.extra["knockbacks"] = [build_mod.knockback_record(kb["raw"]) for kb in kbs]
    moves["added"].append(label)
    return rec, True


def _sequences_not_in_scene(pairs, unclaimed, unlisted, anim_names, renumbered, without):
    """The records of `unclaimed` and `unlisted` to take out of the file, after asking about
    each that the scene does not know of. It knows of the one that an export gave an added
    action, unless the animation is one of `without`, whose sequence the user removed."""
    in_list = {a for r, _x in pairs for a in build_mod._seq_anims(r.raw)}
    of_added = set((renumbered or {}).values()) | {
        k for k, name in enumerate(anim_names)
        if name in bpy.data.actions and not bpy.data.actions[name].get("vtmb_source")}
    of_added -= without
    played = [struct.unpack_from("<h", r.raw, mdl_mod.SEQ_ANIM)[0] for r in unclaimed]
    unknown = [r for r, a in zip(unclaimed, played) if a not in of_added or a in in_list]
    unknown += unlisted
    if not unknown:
        return []
    names, is_one = listed([repr(r.name or "") for r in unknown]), len(unknown) == 1
    it = "it" if is_one else "them"
    got = ask("sequences_not_in_scene", None,
              "the file has %d sequence%s that the scene %s: %s%s"
              % (len(unknown), "" if is_one else "s",
                 "doesn't list any more" if unlisted else "does not know of", names,
                 "" if unlisted else ". An export that Ctrl+Z undid, or one from another "
                 ".blend, can have written %s" % it),
              [("keep", "Keep %s" % it,
                "%s stay%s as the file has %s, and the rest is written as the scene has it"
                % (names, "s" if is_one else "", it)),
               ("remove", "Remove %s" % it,
                "The file is written without %s. The animations stay in it" % names)])
    return unknown if got == "remove" else []


def _cited_counts(d):
    """{animation index: how many sequences play it}."""
    cited = {}
    for rec in d.seqs:
        for a in set(build_mod._seq_anims(rec.raw)):
            cited[a] = cited.get(a, 0) + 1
    return cited


def _first_citers(d, actions):
    """{sequence index: [action, ...]}, each animation going to the first sequence that has it
    as its first blend, else to the first naming it.

    The import stamps `vtmb_seq_flags` and `vtmb_activity` from that sequence, so it is the
    one an action can be read back into. A grid's sequence gets the actions of all its cells
    that no sequence starts with: eight on andrei's `run`, 591 animations over 23 models.
    """
    if not actions:
        return {}
    first, others, out = {}, {}, {}
    for k, rec in enumerate(d.seqs):
        # A grid keeps its cells column by column, as the stash and `Seq.blends` do.
        for cell, a in enumerate(build_mod._seq_anims(rec.raw)):
            (others if cell else first).setdefault(a, k)
    for a, k in {**others, **first}.items():
        if a in actions:
            out.setdefault(k, []).append(actions[a])
    return out


def _seq_action_value(arm_obj, rec, acts, key, have, conv, edited=None):
    """The one value `acts` set `key` to where it differs from `have`, else `have`.

    Every action of one sequence was stamped with the same value, so the one that differs
    is the edit. Two that differ from the file and from each other cannot both be written,
    and ask which to write. `edited` is for an included model, which another scene or another
    character may have written since the import: {action: its `edited_sequence_fields`}.
    """
    got = {}
    if edited is not None:
        acts = [act for act in acts if key in edited[act]]
        if key == "vtmb_seq_flags":
            now = have
            for act in acts:
                now = with_sequence_edit(key, edited[act][key],
                                         action_field(arm_obj, act, key), now)
            return now
    for act in acts:
        v = action_field(arm_obj, act, key)
        if v is not None and conv(v) != have:
            got.setdefault(conv(v), []).append(act.name)
    if len(got) > 1:
        field, text = {"vtmb_seq_flags": ("the sequence flags", "0x%04x")}.get(
            key, ("the activity", "%r"))
        ids = {"%s=%s" % (key, v): v for v in list(got)[:3]}
        pick = ask("actions_set_sequence_field_apart", "%s/%s" % (rec.name, key),
                   "sequence %r is the first to play %s, which set %s to %s; a sequence "
                   "holds one" % (rec.name, listed(sorted(n for names in got.values()
                                                          for n in names)),
                                  field, listed(text % v for v in got)),
                   [(i, "Write %s" % (text % v),
                     "Sequence %r is written with %s %s, as %s set it, and the rest as the "
                     "scene has it" % (rec.name, field, text % v, listed(got[v])))
                    for i, v in ids.items()])
        return ids[pick]
    return next(iter(got), have)


def _apply_seq_action(arm_obj, rec, acts, edited=None):
    """The two sequence fields the panel puts on an Action, after the stash has had its
    say. Returns what moved. `edited` is `_seq_action_value`'s.

    An action carrying neither key says nothing and the stash stands; `vtmb_activity`
    present and empty is a sequence with no activity, which is the only way a donor's own
    comes off.
    """
    n = 0
    have = struct.unpack_from("<i", rec.raw, mdl_mod.SEQ_FLAGS)[0]
    flags = _seq_action_value(arm_obj, rec, acts, "vtmb_seq_flags", have, int, edited)
    if flags != have:
        struct.pack_into("<i", rec.raw, mdl_mod.SEQ_FLAGS, flags)
        n += 1
    have = rec.extra.get("activity")
    activity = _seq_action_value(arm_obj, rec, acts, "vtmb_activity", have, str, edited)
    if activity != have:
        rec.extra["activity"], n = activity, n + 1
    return n


_SEQ_SCALARS = (("flags", "<i", mdl_mod.SEQ_FLAGS),
                ("statrequired", "<i", mdl_mod.SEQ_STATREQUIRED),
                ("seqselectmask", "<i", mdl_mod.SEQ_SEQSELECTMASK),
                ("fadeouttime", "<3f", mdl_mod.SEQ_FADEOUTTIME),
                ("node", "<3i", mdl_mod.SEQ_ENTRYNODE),
                ("phase", "<2f", mdl_mod.SEQ_ENTRYPHASE),
                ("meleerange", "<2f", mdl_mod.SEQ_MELEERANGE),
                ("cyclewindow", "<3f", mdl_mod.SEQ_CYCLEWINDOW))


def _apply_seq_tail(rec, s, labels, bones):
    """The sequence record past the blend grid, out of the stash. Returns what moved.

    The four string fields and the three arrays go through `rec.extra`, which is where
    `mdl_build` re-emits them from; the scalars are packed straight into the 764-byte
    record, whose pointer words `mdl_build` zeroes and re-patches on its own. A scalar
    holding the wrong count of numbers asks whether to leave the record's value as it is.
    """
    n = 0
    for key, fmt, at in _SEQ_SCALARS:
        v = s.get(key)
        if v is None:
            continue
        # a Blender ID property array is neither a list nor a tuple
        v = list(v) if hasattr(v, "__len__") and not isinstance(v, (str, bytes)) else [v]
        if len(v) != struct.calcsize(fmt) // 4:
            ask("sequence_field_wrong_count", "%s/%s" % (rec.name, key),
                "sequence %r: %s in the armature's custom property vtmb_sequences takes %d "
                "number(s), and the scene has %d. Importing the model again sets it back"
                % (rec.name, key, struct.calcsize(fmt) // 4, len(v)),
                [("unset", "Write %s as if the scene did not set it" % key,
                  "Sequence %r's %s keeps the file's value, or on an export without a donor "
                  "the default, and the rest is written as the scene has it"
                  % (rec.name, key))])
            continue
        v = [int(x) if fmt.endswith("i") else float(x) for x in v]
        if list(struct.unpack_from(fmt, rec.raw, at)) != v:
            n += 1
        struct.pack_into(fmt, rec.raw, at, *v)

    for key, extra in (("dodge", "dodge"), ("block", "block"),
                       ("name2e8", "seq2e8"), ("name2ec", "seq2ec")):
        v = s.get(key)
        if v is None:
            continue
        v = str(v) or None
        if rec.extra.get(extra) != v:
            rec.extra[extra], n = v, n + 1

    al = s.get("autolayers")
    if al is not None:
        out = []
        for name in al:
            if str(name) not in labels:
                ask("autolayer_label_not_in_file", "%s/%s" % (rec.name, name),
                    "sequence %r auto-layers %r, which the file has no sequence called"
                    % (rec.name, str(name)),
                    [("leave", "Leave that entry out",
                      "Sequence %r's auto-layer list is written without %r, and the rest "
                      "as the scene has it" % (rec.name, str(name)))])
                continue
            out.append(labels[str(name)])
        if list(rec.extra.get("autolayers") or []) != out:
            rec.extra["autolayers"], n = out, n + 1

    hv = s.get("hitvolumes")
    if hv is not None:
        blob = bytearray()
        for h in hv:
            blob += struct.pack("<6f", *(list(h["bbmin"]) + list(h["bbmax"])))
        if bytes(rec.extra.get("hitvolumes") or b"") != bytes(blob):
            rec.extra["hitvolumes"], n = bytes(blob), n + 1

    n += _apply_knockbacks(rec, s.get("knockbacks"), bones)
    return n


def _apply_knockbacks(rec, kbs, bones):
    """Bone, cycle end and the 4x4 activity grid, into the donor's own 188-byte records.

    The other 170 bytes have no scene representation, so a stash whose count differs from
    the file's is refused rather than half-written -- a new record would go out as zeroes
    and the engine walks it unconditionally.

    `bones` is `knockback_bones`, keyed by the names the stash holds.
    """
    if kbs is None:
        return 0
    have = rec.extra.get("knockbacks") or []
    if len(kbs) != len(have):
        ask("knockback_count_changed", rec.name,
            "sequence %r carries %d knockback record(s) in the scene and %d in the file; "
            "the rest of each record is not in the scene, so the count cannot change"
            % (rec.name, len(kbs), len(have)),
            [("keep", "Keep the file's knockback records",
              "This sequence's knockback records are written as the file has them")])
        return 0
    n = 0
    for k, (src, dst) in enumerate(zip(kbs, have)):
        name = str(src.get("bone") or "")
        at = bones.get(name)
        if name not in bones:
            ask("knockback_bone_not_in_file", "%s/%d" % (rec.name, k),
                "knockback %d of sequence %r drives bone %r, which the file has not got and "
                "the scene did not delete. A sequence keeps the names the imported file gave "
                "its bones, so this comes from another model's sequence, or from a bone renamed "
                "and then deleted"
                % (k, rec.name, name),
                [("keep", "Keep the file's knockback bone",
                  "The record keeps the bone the file gives it, and its cycle end and "
                  "activities are written as the scene has them")])
        # `remove_bone` has passed on a record the file had on the deleted bone. One the scene
        # put there stands elsewhere, its trail in the deleted bone's space.
        if isinstance(at, tuple):
            at, rest = at
            if at is not None and struct.unpack_from("<i", dst.raw, 0x08)[0] != at:
                build_mod._into_parent(dst.raw, rest, points=(0x0c, 0x18))
        if at is not None:
            if struct.unpack_from("<i", dst.raw, 0x08)[0] != at:
                n += 1
            struct.pack_into("<i", dst.raw, 0x08, at)
        ce = float(src.get("cycleend", 0.0))
        if struct.unpack_from("<f", dst.raw, 0x04)[0] != ce:
            n += 1
        struct.pack_into("<f", dst.raw, 0x04, ce)
        counts = struct.unpack_from("<4i", dst.raw, 0x28)
        flat = list(dst.extra.get("names") or [None] * 16)
        for g, row in enumerate(src.get("activities") or []):
            for t, txt in enumerate(row):
                at = g * 4 + t
                allowed = t < min(abs(counts[g]), 4)
                if bool(txt) and not allowed:
                    ask("knockback_activity_past_count", "%s/%d/%d" % (rec.name, k, at),
                        "knockback %d of sequence %r names activity %r in slot %d of group "
                        "%d, which its own count of %d does not reach"
                        % (k, rec.name, str(txt), t, g, counts[g]),
                        [("leave", "Leave out that name",
                          "The slot is written with no name, which the game never reads, "
                          "and the rest as the scene has it")])
                v = str(txt) or None if allowed else None
                if flat[at] != v:
                    n += 1
                flat[at] = v
        dst.extra["names"] = flat
    return n


def _events_within_field(events, label, in_file=()):
    """`events`, each whose options are past the 63 bytes `mstudioevent_t.options` holds
    with its terminator cut to them, or have `letters_outside`, after asking. `in_file` are
    the records the sequence has in the file."""
    limit = mdl_mod.EVENT_OPTIONS_LEN - 1
    was = _event_options(in_file)
    out = []
    for k, e in enumerate(events):
        event, text = int(e.get("event") or 0), str(e.get("options") or "")
        new = text
        if event in _EVENTS_NAMING_A_BONE:
            new = ";".join(_plain_texts.get(x, x) for x in text.split(";"))
        is_file_name = event in EVENTS_NAMING_A_FILE
        if letters_outside(new, is_file_name):
            plain = plain_text(new, is_file_name)
            if plain is not None and (event, plain) in names_in_base_file("event"):
                new = plain
        if (event, new) not in was:
            new = in_file_letters(
                "sequence %r: event %d's options" % (label, event), new,
                was[k][1] if len(was) == len(events) and was[k][0] == event else None,
                is_file_name=is_file_name,
                leave=("leave_event", "Leave the event out",
                       "The sequence is written without the event"))
        if new is None:
            continue
        if new != text:
            e = {"cycle": e.get("cycle"), "event": event, "type": e.get("type"), "options": new}
        opt = new.encode("latin1")
        if len(opt) > limit:
            cut = opt[:limit].decode("latin1")
            ask("event_options_too_long", "%s/%d" % (label, k),
                "sequence %r: event %d options is %d bytes and the field holds %d plus a "
                "terminator" % (label, int(e.get("event") or 0), len(opt), limit),
                [("cut", "Write the options cut to %d bytes" % limit,
                  "The event's options are written as %r, which the game reads as they "
                  "stand, and the rest as the scene has it" % cut)])
            e = {"cycle": e.get("cycle"), "event": e.get("event"), "type": e.get("type"),
                 "options": cut}
        out.append(e)
    return out


def _apply_events(rec, events):
    """Rewrite one sequence's mstudioevent_t array from the stash. Returns what moved.

    The encoding lives in `mdl_build` beside the rest of the record layout, so a check
    can reach it without Blender.
    """
    if events is None:
        return 0
    out = build_mod.encode_events(_events_within_field(events, rec.name,
                                                       rec.extra.get("events") or ()),
                                  "sequence %r: " % rec.name)
    if out == list(rec.extra.get("events") or []):
        return 0
    rec.extra["events"] = out
    return 1


def verify_writer(src, path="<donor>"):
    """The writer must reproduce this donor before anything from the scene is fed in.

    Grades the relayout alone, which is what makes the differences that follow attributable
    to the scene: an edit is an intended difference and would drown the check, so the
    comparison is `emit(from_bytes(x))` against `x` and never against the edited output.
    Where parts are left out as answered, the file without them stands in for `src`.
    `path` is the file a `mdl.UnreadableFile` names where `src` is damaged.
    """
    with mdl_mod.raising_unreadable_file(path, "model"):
        d = build_mod.from_bytes(src)
    drop = leave_out_parts_not_carried(d)
    plain = build_mod.emit(d, drop=drop)
    if drop:
        src, plain = plain, build_mod.emit(build_mod.from_bytes(plain))
    bad, _n = rebuild_mod.verify(src, plain)
    return bad


# The two flavour strings Mod_LoadVtxFile_vtmb builds a path from, .dx80 first. The
# engine asks for .dx7_2bone only under -dxlevel 70.
VTX_FLAVOURS = ("dx80", "dx7_2bone")


def vtx_path(path, flavour="dx80"):
    """The .vtx beside a .mdl."""
    stem = path[:-4] if path.lower().endswith(".mdl") else path
    return "%s.%s.vtx" % (stem, flavour)


_found_vtx = {}
_found_dir = []


def _source_key(source):
    return os.path.normcase(os.path.abspath(source)) if source else ""


def write_files(files):
    """`paths.write_files`, the file it could not write stopping the export."""
    try:
        paths_mod.write_files(files)
    except paths_mod.FileNotWritten as exc:
        left = ", ".join(exc.not_restored)
        raise SceneRefused(
            "%s could not be written: %s. %s" % (
                exc.path, exc.reason,
                "%s could not be given back what %s held either, so export again once the "
                "cause is gone, or copy %s back from a backup"
                % (left, *(("it", "it") if len(exc.not_restored) == 1 else ("they", "them")))
                if left else "The file and every other one of this export are as they were")
        ) from exc
    if _has_written_files:
        _has_written_files[0] = True


def _keep_unwritten(path, data):
    _unwritten_files[_source_key(path)] = path, bytes(data)


def _export_has_file(path):
    """Whether the running export made the file at `path`, or it is on disk."""
    return _source_key(path) in _unwritten_files or os.path.exists(path)


def _export_file_bytes(path):
    """The file at `path` as the running export leaves it."""
    if _source_key(path) in _unwritten_files:
        return _unwritten_files[_source_key(path)][1]
    with open(path, "rb") as f:
        return f.read()


def donor_vtx(source, flavour="dx80"):
    """The donor's .vtx as the import found it: beside the source, else where
    `find_donor_vtx` found it. The beside path when there is none."""
    beside = vtx_path(source, flavour)
    if os.path.exists(beside):
        return beside
    return _found_vtx.get((_source_key(source), flavour), beside)


def flexed_cloth_vertices(d, dest, data):
    """`build_mod.flexed_cloth_vertices` off the .vtx of `dest`, whose .mdl is `data`. Empty
    where that .vtx is not one of this .mdl."""
    path = vtx_path(dest)
    if (not os.path.exists(path)
            or not any(mr.extra.get("cloth") for bp in d.bodyparts for mr in bp.kids)
            or vtxw_mod.vtx_fault(mdl_mod.Mdl("<written>", data=data), dest, path)):
        return []
    reader = vtx_mod.Vtx(path)
    if reader.checksum & 0xffffffff != struct.unpack_from("<I", data, 8)[0]:
        return []
    return build_mod.flexed_cloth_vertices(d, reader)


def find_donor_vtx(source, content):
    """Looks up each flavour with no .vtx beside `source` the way the import does, on every
    content root and in its packs. A packed one is copied to a temporary file."""
    key = _source_key(source)
    for flavour in VTX_FLAVOURS:
        _found_vtx.pop((key, flavour), None)
    if not source or content is None:
        return
    for flavour in VTX_FLAVOURS:
        if os.path.exists(vtx_path(source, flavour)):
            continue
        path, blob = content.companion(types.SimpleNamespace(path=source),
                                       (".%s.vtx" % flavour,))
        if path is None:
            continue
        if blob is not None:
            if not _found_dir:
                _found_dir.append(tempfile.mkdtemp(prefix="vtmb-packed-vtx-"))
                atexit.register(shutil.rmtree, _found_dir[0], True)
            path = os.path.join(_found_dir[0], "%08x.%s.vtx" % (abs(hash(key)), flavour))
            with open(path, "wb") as f:
                f.write(blob)
        _found_vtx[(key, flavour)] = path


def _header_u32(path, at):
    with mdl_mod.raising_unreadable_file(path, os.path.splitext(path)[1]), open(path, "rb") as f:
        head = f.read(at + 4)
    return struct.unpack_from("<I", head, at)[0] if len(head) >= at + 4 else None


def mismatched_vtx_files(source):
    """[(flavour, path, .vtx checksum, .mdl checksum)] for each `VTX_FLAVOURS` file of
    `source` (`donor_vtx`) whose checksum at +0x10 is not the .mdl's at +8. StudioRender
    draws no geometry from such a pair (`0x2c014660`, recon 32), and the import reads no
    faces from it."""
    if not source or not os.path.exists(source):
        return []
    want = _header_u32(source, 8)
    out = []
    for flavour in VTX_FLAVOURS:
        p = donor_vtx(source, flavour)
        if os.path.exists(p):
            got = _header_u32(p, 0x10)
            if got != want:
                out.append((flavour, p, got, want))
    return out


def vtx_faults(m, source, mismatched):
    """{flavour: `vtx_write.vtx_fault`} of the .vtx files of `source`, whose .mdl is `m`,
    that cannot belong to it, outside the rows of `mismatched`. Beside `VTX_FLAVOURS`, which
    the game opens, a `.dx90.vtx` or `.sw.vtx` next to the source counts."""
    named = {row[0] for row in mismatched}
    out = {}
    for flavour in (*VTX_FLAVOURS, "dx90", "sw"):
        path = donor_vtx(source, flavour)
        if flavour not in named and os.path.exists(path):
            why = vtxw_mod.vtx_fault(m, os.path.basename(source), path)
            if why:
                out[flavour] = why
    return out


def mismatched_vtx_line(path, got, want):
    """What is wrong with a `mismatched_vtx_files` row, as a sentence. `got` is None for a file
    that is cut off before its checksum."""
    if got is None:
        return "%s is cut off before its checksum." % os.path.basename(path)
    return ("%s is another model's: its checksum is %#x and the .mdl's %#x."
            % (os.path.basename(path), got, want))


def _checksums_text(rows):
    return ("the .mdl's checksum is %#x, and %s"
            % (rows[0][3],
               listed("%s %s" % (os.path.basename(p), "is cut off before its own" if got is None
                                 else "has %#x" % got)
                      for _f, p, got, _want in rows)))


def mismatched_vtx_text(rows, source):
    return ("%s: %s. The game draws no geometry from such a pair and the import read no faces "
            "from it. Put the model's own .vtx beside it and import it again to export the whole "
            "model" % (os.path.basename(source), _checksums_text(rows)))


def mismatched_dx7_text(rows, source):
    return ("%s: %s. The .dx80.vtx is the model's own, and the game opens the .dx7_2bone.vtx "
            "only under -dxlevel 70, where it draws no geometry from this pair"
            % (os.path.basename(source), _checksums_text(rows)))


def meshed_models(m, source):
    """Names of the models with a vertex that a scene object supplies."""
    found = mesh_objects(m, source)
    return [mo.name or "model %d of bodypart %d" % (mi, bi)
            for bi, mi, _bp, mo in mesh_mod.models_of(m)
            if mo.numvertices and (bi, mi) in found]


def unmeshed_models(m, source):
    """Names of the models with a vertex that no scene object supplies."""
    found = mesh_objects(m, source)
    return [mo.name or "model %d of bodypart %d" % (mi, bi)
            for bi, mi, _bp, mo in mesh_mod.models_of(m)
            if mo.numvertices and (bi, mi) not in found]


def unmeshed_text(source, missing=False):
    if missing:
        return ("%s: no .dx80.vtx of it was found beside it, on a content root or in a pack, "
                "and the scene holds no mesh of any of its models, so a new .vtx would draw "
                "nothing. Export without a .vtx, or put the model's own .vtx beside it and "
                "import it again" % os.path.basename(source))
    return ("%s: the .vtx beside it does not have its checksum, and the scene holds no mesh of "
            "any of its models, so a new .vtx would draw nothing. Export the animations only, or "
            "put the model's own .vtx beside it and import it again"
            % os.path.basename(source))


def missing_vtx_text(source):
    return ("%s: no .dx80.vtx of it was found beside it, on a content root or in a pack, and "
            "the game draws no geometry for a model without one" % os.path.basename(source))


REWRITE_VTX_CHOICE = ("rewrite", "Write a new .vtx from the scene's meshes",
                      "Every model is rebuilt from the scene, and a model the scene has no "
                      "mesh of is written with no mesh")
ANIMATIONS_ONLY_CHOICE = ("animations_only", "Export the animations only",
                          "Only the armature's bones and the animations are written. The .vtx "
                          "is copied as it is, so the game still draws no geometry for this "
                          "model")
REMAKE_DX7_CHOICE = ("remake", "Remake the .dx7_2bone.vtx (recommended)",
                     "It is written again from the triangles of the .dx80.vtx")
KEEP_DX7_CHOICE = ("keep", "Keep it as it is",
                   "Under -dxlevel 70 the game draws no geometry for this model")
NO_VTX_CHOICE = ("keep", "Export without a .vtx", "The game draws no geometry for this model")


def ask_about_vtx_faults(m, source, faults, missing):
    """The answer for a `.dx80.vtx` in `faults`, `vtx_faults`' result: "rewrite" or
    "animations_only". Else that for a `.dx7_2bone.vtx` in it, "remake" or "keep", and "keep"
    for the flavours the game never opens. None with no fault."""
    if not faults:
        return None
    text = listed_by_reason((os.path.basename(vtx_path(source, f)), why)
                            for f, why in faults.items()) + ". "
    keep = "It is neither rewritten nor copied to another folder"
    if "dx80" in faults:
        return ask(
            "vtx_not_of_this_mdl", None,
            text + "Put back the .vtx that goes with this .mdl, or the .mdl that goes with this "
            ".vtx, and import the model again",
            ([("rewrite", REWRITE_VTX_CHOICE[1],
               REWRITE_VTX_CHOICE[2] + ". Only for a scene whose faces look right: one "
               "imported from these two files by an earlier version of the addon has wrong ones")]
             if meshed_models(m, source) else [])
            + [("animations_only", "Export the animations only",
                "Only the armature's bones and the animations are written, and that .vtx is not "
                "copied. The model is complete once its own .vtx is put beside the .mdl")])
    if "dx7_2bone" in faults:
        return ask(
            "dx7_vtx_not_of_this_mdl", None,
            text + "The game opens the .dx7_2bone.vtx only under -dxlevel 70",
            ([] if missing else [REMAKE_DX7_CHOICE])
            + [("keep", KEEP_DX7_CHOICE[1],
                keep + ", and under -dxlevel 70 the game takes this model's triangles from it")])
    return ask("unused_vtx_not_of_this_mdl", None,
               text + "The game opens neither a .dx90.vtx nor a .sw.vtx",
               [("keep", KEEP_DX7_CHOICE[1], keep)])


def scratch_vtx(dest, data, revised, flavours, drop, replaced):
    """Every flavour written from nothing off the model as written, in place of a `.vtx`
    that was another model's. `revised` is keyed by the donor's mesh numbering, which
    `drop` maps to the written one as `vtx_rebuild.revise` does."""
    written = mdl_mod.Mdl("<written>", data=data)
    faces = []
    for i, bp in enumerate(written.bodyparts):
        faces.append([])
        for j, mo in enumerate(bp.models):
            gone = sorted((drop or {}).get((i, j)) or ())
            kept = [k for k in range(len(mo.meshes) + len(gone)) if k not in gone]
            faces[i].append([list(revised.get((i, j, k), ())) for k in kept])
            unfed = [k for k, e in zip(kept, mo.meshes) if e.numvertices
                     and (i, j, k) not in revised]
            if unfed:
                raise ValueError("model %d of bodypart %d: mesh%s %s carry vertices and no "
                                 "triangles from the scene" % (j, i, "es" if len(unfed) > 1
                                                               else "", unfed))
    out = []
    for flavour in flavours:
        blob, st = vtxr_mod.scratch(written, faces, written.checksum, flavour)
        path = vtx_path(dest, flavour)
        _keep_unwritten(path, blob)
        st.update(path=path, bytes=len(blob), flavour=flavour,
                  replaced=replaced.get(flavour))
        out.append(st)
    return out



def vtx_faces(written, path):
    """faces[bodypart][model][mesh]: the LOD-0 triangles of the .vtx at `path`, as indices
    into each mesh's own vertices, which is what `vtx_rebuild.scratch` takes."""
    reader = vtx_mod.Vtx(path, _export_file_bytes(path))
    models = mesh_mod.models_of(written)
    faces = [[[[] for _e in mo.meshes] for mo in bp.models] for bp in written.bodyparts]
    for sg in reader.groups:
        if sg.lod:
            continue
        bi, mi, _bp, _mo = models[sg.model]
        ids = reader.orig_vert_ids(sg)
        faces[bi][mi][sg.mesh].extend(tuple(ids[x] for x in t) for t in reader.triangles(sg))
    return faces


def remake_vtx(dest, data, at, flavours, replaced):
    """Each flavour written from nothing off the triangles of the `.dx80.vtx` at `at`, in
    place of one that was another model's."""
    written = mdl_mod.Mdl("<written>", data=data)
    faces = vtx_faces(written, at)
    out = []
    for flavour in flavours:
        blob, st = vtxr_mod.scratch(written, faces, written.checksum, flavour)
        path = vtx_path(dest, flavour)
        _keep_unwritten(path, blob)
        st.update(path=path, bytes=len(blob), flavour=flavour,
                  replaced=replaced.get(flavour))
        out.append(st)
    return out


def stale_flavours(dest, data, written=("dx80",), dx7_elsewhere=None):
    """Each .vtx flavour not in `written` of the .mdl at `dest`, which holds `data`, that draws
    other triangles than its .dx80.vtx or binds them to other bones, with where it is.
    `dx7_elsewhere` is the .dx7_2bone.vtx the game finds with none beside `dest`.

    The engine opens one flavour, by dx level: `.dx80.vtx` at the default, `.dx7_2bone.vtx`
    alone under `-dxlevel 70`, and never `.dx90` or `.sw`. So this is a warning, which matters
    only under `-dxlevel 70`.
    """
    left = [p for p in (vtx_path(dest, f) for f in ("dx7_2bone", "dx90", "sw") if f not in written)
            if os.path.exists(p)]
    beside = vtx_path(dest, "dx7_2bone")
    if (dx7_elsewhere and "dx7_2bone" not in written and not os.path.exists(beside)
            and os.path.exists(dx7_elsewhere)):
        left.append(dx7_elsewhere)
    if left and os.path.exists(vtx_path(dest)):
        now = mdl_mod.Mdl("<written>", data=data)
        faces = {(i, j, k): tris for i, bp in enumerate(vtx_faces(now, vtx_path(dest)))
                 for j, model in enumerate(bp) for k, tris in enumerate(model)}
        left = [p for p in left if not vtxr_mod.is_current(now, p, faces)]
    return ["%s %s" % ((os.path.basename(p), "beside the model") if p != dx7_elsewhere else
                       (os.path.basename(beside), "in " + (
                           "a pack" if os.path.dirname(p) in _found_dir else os.path.dirname(p))))
            for p in left]


def foreign_companions(dest, data, but):
    """[(suffix, `mismatched_vtx_line`)] of each file the game opens with the .mdl at `dest`,
    which the running export gives the bytes `data`, that has another model's checksum. The
    suffixes `but` are left out."""
    want, out = struct.unpack_from("<I", data, 8)[0], []
    for suffix, at in ((".dx80.vtx", 0x10), (".dx7_2bone.vtx", 0x10), (".phy", 0x0C)):
        path = os.path.splitext(phy_path(dest))[0] + suffix
        if suffix in but or not _export_has_file(path):
            continue
        try:
            head = _export_file_bytes(path)[at:at + 4]
        except OSError:
            continue
        got = struct.unpack("<I", head)[0] if len(head) == 4 else None
        if got != want:
            out.append((suffix, mismatched_vtx_line(path, got, want)))
    return out


def cut_vtx_lods(source, dest, written=(), carry=True):
    """Every `.vtx` beside the written model turned down to one LOD. One row per file.

    Every export runs it: the addon writes LOD 0 and nothing else. The LOD 1..n payload
    leaves the file -- `vtx_write.cut_lods` re-lays the bytes rather than patching the two
    counts -- so `bytes` is what the file lost. A file already at one LOD re-lays byte for
    byte and is not rewritten in place.

    Every flavour beside `dest` is cut, not only the ones the geometry pass rewrote: the
    engine picks by `-dxlevel` and a flavour left at seven LODs still swaps to a coarse
    mesh. A flavour missing there is copied across from the donor only under `carry`, which
    the caller clears once any `.vtx` was rewritten: a flavour that pass did not write still
    describes the donor's geometry, and copying it would put a stale file beside a new model.
    """
    out = []
    for flavour in VTX_FLAVOURS:
        if flavour in _vtx_left_alone:
            continue
        src_p, dst_p = donor_vtx(source, flavour), vtx_path(dest, flavour)
        at = dst_p if flavour in written else src_p if carry else dst_p
        found = at == src_p and os.path.normcase(os.path.abspath(
            vtx_path(source, flavour))) == os.path.normcase(os.path.abspath(dst_p))
        if not _export_has_file(at):
            continue
        data = _export_file_bytes(at)
        try:
            cut, was, dropped = vtxw_mod.cut_lods(data)
        except (ValueError, IndexError, struct.error) as exc:
            out.append({"flavour": flavour, "file": os.path.basename(dst_p), "was": None,
                        "dropped": [], "why": mdl_mod.why_unreadable(exc)})
            continue
        if cut != data or (at != dst_p and not found):
            _keep_unwritten(dst_p, cut)
        out.append({"flavour": flavour, "file": os.path.basename(dst_p), "was": was,
                    "dropped": dropped, "why": None,
                    "bytes": len(data) - len(cut)})
    return out


def vtx_eye_flags(d, dest):
    """MESH_IS_EYES re-derived from each written mesh's `materialtype` in every `.vtx`
    beside `dest`: [(flavour, mesh headers changed)] per file rewritten.

    The donor's `.vtx` is rewritten only when geometry moved, so a mesh an added eyeball
    made an eye would otherwise keep the donor's 0 there. A file a writer could not walk
    is left alone: `cut_vtx_lods` has already reported it.
    """
    eyed = {(i, j, k) for i, bp in enumerate(d.bodyparts) for j, mr in enumerate(bp.kids)
            for k, mesh in enumerate(mr.kids)
            if struct.unpack_from("<i", mesh.raw, 0x18)[0] == 1}
    out = []
    for flavour in VTX_FLAVOURS:
        p = vtx_path(dest, flavour)
        if flavour in _vtx_left_alone or not _export_has_file(p):
            continue
        data = _export_file_bytes(p)
        try:
            new, n = vtxw_mod.set_eye_flags(data, eyed)
        except struct.error:
            continue
        if n:
            _keep_unwritten(p, new)
            out.append((flavour, n))
    return out


def phy_path(p):
    return (p[:-4] if p[-4:].lower() == ".mdl" else p) + ".phy"


def donor_phy(source, content=None):
    """(where, bytes) of the donor's `.phy`, or (None, None) when it has none.

    Beside the donor first, then with `content` the same relative path on every root and in
    its packs, as the engine finds it: 102 of the 505 loose models in the shipped install
    keep their `.phy` only in a pack or under another root.
    """
    src = phy_path(source)
    if not os.path.isfile(src):
        if content is None:
            return None, None
        src, blob = content.companion(types.SimpleNamespace(path=source), (".phy",))
        if src is None:
            return None, None
        if blob is not None:
            return src, blob
    with mdl_mod.raising_unreadable_file(src, "collision file"), open(src, "rb") as f:
        return src, f.read()


def phy_bone_names(path, names, data=None):
    """Which of `names` the sibling `.phy` cites, or None when there is no `.phy`. `data` is
    that file's bytes when they were read elsewhere, from a pack.

    Collision and ragdoll live in that file, which nothing here writes but `rewrite_phy`'s
    bone rename. It references the model by bone name and by nothing else -- over 2929
    shipped files no key names a vertex, a face, a mesh or a bone index -- so a moved
    vertex leaves collision merely wrong, while a renamed or deleted bone leaves
    `CRagdollProp::CreateObjects` unable to look the solid up at all. Anomalies I.9.

    Matching every quoted value rather than a key list means a key some other tool added
    cannot hide a reference from this.
    """
    ph = phy_path(path)
    if data is None and not os.path.exists(ph):
        return None
    try:
        if data is None:
            with open(ph, "rb") as f:
                data = f.read()
        b = data
        size, _, nsolid, _ = struct.unpack_from("<4i", b, 0)
        o = size
        for _ in range(nsolid):
            o += 4 + struct.unpack_from("<i", b, o)[0]
        text = b[o:].decode("ascii", "replace")
    except (OSError, struct.error, IndexError):
        # A file this cannot read is one to warn about rather than to fail the export on.
        return set(names)
    quoted = set(text.split('"')[1::2])
    return set(n for n in names if n in quoted)


def phy_moves(d, m, donor_pose):
    """`phy.drop_solids`' `moves` for the bones this export removed: {removed bone: (the
    parent it is followed up to, the first that survives; the 3x4 from the removed bone's
    donor space to that bone's space as written; that bone's rest transform in model space)},
    file names throughout. `donor_pose` is every donor bone's `posetobone`, read before the
    removal restamped `d`'s."""
    at = {b.name: k for k, b in enumerate(m.bones)}
    out = {}
    for b in getattr(m, "gone", {}):
        p = m.gone[b]
        while p in m.gone:
            p = m.gone[p]
        # A copy lacks the bones an earlier export took out.
        if p not in at or b not in donor_pose:
            continue
        flat = struct.unpack_from("<12f", d.bones[at[p]].raw, 0x58)
        p2b = [list(flat[0:4]), list(flat[4:8]), list(flat[8:12])]
        out[b] = (p, mdl_mod.mat_mul(p2b, mdl_mod.mat_inverse(donor_pose[b])),
                  mdl_mod.mat_inverse(p2b))
    return out


# Each `solid` key a hull object carries as `vtmb_phy_<key>`, and the joint limits on a
# joint's child. `volume` is not one: the export takes it off the hull it writes.
HULL_KEYS = (("mass", float), ("surfaceprop", str), ("damping", float),
             ("rotdamping", float), ("inertia", float), ("massbias", float))
JOINT_KEYS = tuple(a + k for a in "xyz" for k in ("min", "max", "friction"))
# `editparams`' totalmass when the armature carries no `vtmb_phy_totalmass`: studiomdl's
# (source-2003 `collisionmodel.cpp:237`). 345 of the 2605 shipped one-solid `.phy` carry it
# and none of the 324 with more than one solid, whose median is 90.
PHY_TOTALMASS = 1.0


def _child_of_armature(obj):
    """`obj` or the nearest object above it that is parented to an armature, or None."""
    while obj is not None and (obj.parent is None or obj.parent.type != "ARMATURE"):
        obj = obj.parent
    return obj


def hull_objects(arm_obj):
    """The armature's collision hulls: the meshes with `vtmb_phy_hull` parented to it, or to
    an object below it."""
    return sorted((o for o in arm_obj.children_recursive
                   if o.type == "MESH" and o.get("vtmb_phy_hull")
                   and _child_of_armature(o).parent == arm_obj), key=lambda o: o.name)


def hull_bone(obj):
    """The name of the bone a hull's solid is on, or None: the one it is parented to. A hull
    parented to another object keeps the bone of the solid it was imported as, and one with
    no such bone has that of the nearest object above it that is on one."""
    top = _child_of_armature(obj)
    if top is None:
        return None
    solid = "" if top == obj else str(obj.get("vtmb_phy_name") or "").lower()
    own = next((pb.name for pb in top.parent.pose.bones if solid
                and str(pb.get("vtmb_bone_name") or pb.name).lower() == solid), None)
    return top.parent_bone if own is None and top.parent_type == "BONE" else own


def hull_matrix(obj):
    """A hull's matrix into the rest space of its `hull_bone`, else the armature's. A bone
    child's is read as `bone_space` reads an empty."""
    from . import blender_scratch as scratch_mod
    top, out = _child_of_armature(obj), mathutils.Matrix()
    up = obj
    while top is not None and up != top:
        out, up = up.matrix_parent_inverse @ up.matrix_basis @ out, up.parent
    out = (bone_space(up) if up.parent_type == "BONE"
           else up.matrix_parent_inverse @ up.matrix_basis) @ out
    name, on = hull_bone(obj), up.parent_bone if up.parent_type == "BONE" else None
    if up == obj:
        return out
    bones = up.parent.data.bones
    if name != on:
        if on is not None and on in bones:
            out = bones[on].matrix_local @ out
        out = bones[name].matrix_local.inverted() @ out
    # Each parent's product rounds to single precision, which is no move of the hull.
    co = _mesh_co(obj.data)
    is_moved = any(abs(a - b) > scratch_mod.HOME_TOL for a, b in zip(_moved_points(out, co), co))
    return out if is_moved else mathutils.Matrix()


def _hull_place_text(obj):
    """Where a hull on no bone is, to follow "is a collision hull "."""
    return ("on the armature itself" if obj.parent.type == "ARMATURE" else
            "parented to %r, which is on no bone" % obj.parent.name)


def loose_parts(mesh):
    """Each loose part's vertex indices, ascending, the parts in order of their first."""
    up = list(range(len(mesh.vertices)))

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i

    def join(a, b):
        a, b = find(a), find(b)
        if a != b:
            up[max(a, b)] = min(a, b)

    ev = array.array("i", [0]) * (2 * len(mesh.edges))
    mesh.edges.foreach_get("vertices", ev)
    for a, b in zip(ev[0::2], ev[1::2]):
        join(a, b)
    for p in mesh.polygons:
        vs = p.vertices
        for a in vs[1:]:
            join(vs[0], a)
    parts = {}
    for i in range(len(up)):
        parts.setdefault(find(i), []).append(i)
    return [parts[k] for k in sorted(parts)]


def _mesh_co(mesh):
    co = array.array("f", [0.0]) * (3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", co)
    return co


def hull_unchanged(obj, s, scale):
    """Whether `obj` is still what `blender_import.build_hulls` made of surface `s`: the
    same vertices to the bit, in the same loose parts, and no transform."""
    verts, _faces, starts = phy_mod.ledge_mesh(s, scale)
    me = obj.data
    if len(me.vertices) != len(verts) or hull_matrix(obj) != mathutils.Matrix.Identity(4):
        return False
    if _mesh_co(me) != array.array("f", [c for v in verts for c in v]):
        return False
    ends = starts[1:] + [len(verts)]
    return loose_parts(me) == [list(range(a, b)) for a, b in zip(starts, ends)]


def _hull_positions(obj):
    """`obj`'s vertex positions in its solid's space, in scene units, x, y, z in turn."""
    return _moved_points(hull_matrix(obj), _mesh_co(obj.data))


def stamp_hull_positions(arm_obj):
    """`vtmb_phy_orig_co` on each hull: where its vertices are now, which the file holds."""
    for o in hull_objects(arm_obj):
        o["vtmb_phy_orig_co"] = _hull_positions(o)


def is_hull_as_stamped(obj):
    """Whether `obj`'s vertices are where `stamp_hull_positions` last saw them, False for a
    hull it never saw: one made in the scene, or by an import of an older addon."""
    from . import blender_scratch as scratch_mod
    was, now = obj.get("vtmb_phy_orig_co"), _hull_positions(obj)
    return (was is not None and len(was) == len(now)
            and all(abs(a - b) <= scratch_mod.HOME_TOL for a, b in zip(was, now)))


def has_moved_geometry(arm_obj, obj):
    """Whether the mesh `obj` has a vertex where the import did not put it, or has gained or
    lost one. False for a mesh that no import stamped."""
    from . import blender_scratch as scratch_mod
    tags, home = scratch_mod.stamped_tags(obj.data), obj.get("vtmb_orig_co")
    if tags is None or home is None:
        return False
    if -1 in tags or len(set(tags)) * 3 != len(home):
        return True
    held, rel = obj.get(PLACEMENT_KEY), placement_on(arm_obj, obj)
    if held is not None:
        home = _moved_points(mathutils.Matrix([held[i:i + 4] for i in range(0, 16, 4)]),
                             list(home))
    rel = _placement_in_file_units(obj, rel, home, float(arm_obj.get("vtmb_scale", 1.0) or 1.0))
    co = _mesh_co(obj.data)
    if rel is not None:
        co = _moved_points(rel, co)
    return any(abs(home[tag * 3 + k] - co[i * 3 + k]) > scratch_mod.HOME_TOL
               for i, tag in enumerate(tags) for k in range(3))


class _HullsNotWritten(SceneRefused):
    """The user answered that no hull edit is written: the donor's `.phy` stays as the file
    has it, or with no donor none is written."""


def _keep_phy_choice():
    return ("keep", "Keep the file's .phy",
            "The .phy is written as the file has it, and no hull edit is")


def _no_file_phy_site_end(phy_choice):
    return "" if phy_choice is None or phy_choice[0] == "keep" else "_without_file_phy"


def hull_ledges(obj, scale, with_dents_filled=False, phy_choice=None, move=None):
    """`obj`'s loose parts, each part's convex hull one ledge, the points taken through
    `move`, a 3x4 in HL inches, and rounded to the floats the file holds before they are
    hulled: ([ledge], [(part, vertices inside its hull)]). A part with a vertex deeper inside
    its hull than `phy.DENT_TOL` of its size is one the ledge would fill, and stays out
    unless `with_dents_filled`. A dent has to be in the points before they are rounded too:
    rounding tilts a thin triangle, so a convex hull shows one that the scene has not got.

    A part that makes no convex piece raises `SceneRefused` when `phy_choice` is None.
    Otherwise the export asks, offering to leave the part out while another part makes a
    piece, and `phy_choice` (`_keep_phy_choice()` or `_no_phy_choice()`), whose answer raises
    `_HullsNotWritten`."""
    me = obj.data
    co = _mesh_co(me)
    m = [list(r) for r in hull_matrix(obj)]
    parts = loose_parts(me)
    at = {}
    for n, part in enumerate(parts):
        for j, i in enumerate(part):
            at[i] = (n, j)
    faces = [[] for _ in parts]
    me.calc_loop_triangles()
    for t in me.loop_triangles:
        n = at[t.vertices[0]][0]
        faces[n].append(tuple(at[i][1] for i in t.vertices))
    ledges, dents, no_piece = [], [], []
    for n, part in enumerate(parts):
        exact = []
        for i in part:
            x, y, z = co[3 * i:3 * i + 3]
            hl = [(r[0] * x + r[1] * y + r[2] * z + r[3]) / scale for r in m[:3]]
            if move is not None:
                hl = [r[0] * hl[0] + r[1] * hl[1] + r[2] * hl[2] + r[3] for r in move]
            exact.append(phy_mod.hl_to_ivp(hl))
        pts = [tuple(phy_mod._f32(c) for c in p) for p in exact]
        try:
            tris, deep = phy_mod.part_hull(pts, faces[n])
            if deep:
                deep = sorted(set(deep) & set(phy_mod.part_hull(exact, faces[n])[1]))
        except phy_mod.PhyError as e:
            if phy_choice is None:
                raise SceneRefused("%s: loose part %d makes no convex piece (%s). Nothing "
                                   "was written" % (obj.name, n, e)) from None
            no_piece.append((n, e))
            continue
        if deep:
            dents.append((n, len(deep)))
            if not with_dents_filled:
                continue
        ledges.append([tuple(pts[i] for i in t)
                       for t in phy_mod.without_needles(pts, tris)])
    if no_piece:
        def parts_text(nums):
            return "loose part%s %s" % ("" if len(nums) == 1 else "s", listed(map(str, nums)))

        choices, parts = [], collections.defaultdict(list)
        for n, e in no_piece:
            parts[str(e)].append(n)
        if ledges:
            choices.append(("leave", "Leave the part%s out" % ("" if len(no_piece) == 1
                                                                else "s"),
                            "%s is written without %s, and the rest as the scene has it"
                            % (obj.name, parts_text([n for n, _e in no_piece]))))
        if ask("hull_part_makes_no_convex_piece" + _no_file_phy_site_end(phy_choice), obj.name,
               "%s: %s"
               % (obj.name, listed(("%s make%s no convex piece (%s)"
                                    % (parts_text(nums), "s" if len(nums) == 1 else "", e)
                                    for e, nums in parts.items()), "; ")),
               choices + [phy_choice]) != "leave":
            raise _HullsNotWritten(obj.name)
    return ledges, dents


def _no_surface_text(obj, owners, ledges, error):
    """Why `ledges` make no surface for the hull `obj`. `owners` has the name of the object that
    each ledge is a loose part of."""
    if isinstance(error, phy_mod.LedgeTooBig):
        return ("%s: the convex hull of a loose part has %d triangles, and one convex piece can "
                "have at most %d. In Edit Mode, reduce the part with Mesh > Clean Up > Decimate "
                "Geometry, or cut it into several loose parts"
                % (owners[error.ledge], len(ledges[error.ledge]), phy_mod.MAX_TRIANGLES))
    points = len({p for l in ledges for t in l for p in t})
    if points > phy_mod.MAX_POINTS:
        return ("%s: the convex hulls of its loose parts have %d vertices together, and one solid "
                "can have at most %d. In Edit Mode, reduce them with Mesh > Clean Up > Decimate "
                "Geometry, or delete some of the parts"
                % (obj.name, points, phy_mod.MAX_POINTS))
    return "%s: %s" % (obj.name, error)


def hull_surface(obj, scale, tag=phy_mod.IVPS, with_dents_filled=False, phy_choice=None,
                 move=None, pieces=()):
    """(`obj`'s `hull_ledges` and `_piece_ledges`' `pieces` as one surface, the dents). Ledges
    that make no surface raise `SceneRefused` when `phy_choice` is None, else the export asks."""
    ledges, dents = hull_ledges(obj, scale, with_dents_filled, phy_choice, move)
    owners = [obj.name] * len(ledges) + [name for name, _l in pieces]
    ledges = ledges + [l for _name, l in pieces]
    if (dents and not with_dents_filled) or not ledges:
        return None, dents
    try:
        return phy_mod.build_surface(ledges, tag), dents
    except phy_mod.PhyError as e:
        text = _no_surface_text(obj, owners, ledges, e)
        if phy_choice is None:
            raise SceneRefused(text + ". Nothing was written") from None
    ask("hull_makes_no_surface" + _no_file_phy_site_end(phy_choice), obj.name, text,
        [phy_choice])
    raise _HullsNotWritten(obj.name)


def _ask_to_switch_spring_on(k):
    """Asks whether spring bone chain `k`, 32 or later and switched off in the scene, is
    written switched on."""
    ask("spring_chain_off_past_mask", str(k),
        "spring bone chain %d cannot start switched off: the game can switch off chains 0 to "
        "%d only, and would switch off chain %d for it"
        % (k, SPRING_MASK_BITS - 1, k % SPRING_MASK_BITS),
        [("on", "Write the chain switched on",
          "Chain %d starts running in game, as a chain the scene never switched off does, "
          "and the rest is written as the scene has it" % k)])


def _mesh_local_choice(obj):
    return ("local", "Write it without its Object-mode transform",
            "%s is written where its mesh data puts it, as if it were never moved, turned or "
            "scaled in Object mode, and the rest as the scene has it" % obj.name)


def _pick_hull_on_bone(hulls):
    """The one of `hulls`, all on one bone, that the user picks to write as its solid."""
    names = [h.name for h in hulls]
    bone = hull_bone(hulls[0])
    if len(names) == 2:
        text = ("%s and %s are both collision hulls on bone %r, and the game uses only the "
                "first solid the .phy has for a bone: delete one of the two"
                % (names[0], names[1], bone))
    else:
        text = ("%s are all collision hulls on bone %r, and the game uses only the first "
                "solid the .phy has for a bone: delete all but one"
                % (listed(names), bone))
    got = ask("hulls_on_one_bone", bone, text,
              [(n, "Use %s" % n,
                "%s is written as bone %r's solid, %s left out of the .phy, and the rest as "
                "the scene has it" % (n, bone, listed(x for x in names if x != n)
                                      + (" is" if len(names) == 2 else " are")))
               for n in names[:3]])
    _leave_out(h for h in hulls if h.name != got)
    return hulls[names.index(got)]


def _no_phy_choice():
    return ("no_phy", "Write the model with no .phy",
            "No .phy is written, so the game has no collision or ragdoll for the model. A "
            ".phy already beside the output is left as it is")


def _convex_hull_choice():
    return ("convex", "Write each concave part as its convex hull",
            "The dents are filled in: each loose part named is written as the convex hull of "
            "its vertices, and the rest as the scene has it")


def _leave_hull_out_choice(obj):
    return ("leave", "Leave it out", "%s is left out of the .phy, as deleting it would, and "
            "the rest is written as the scene has it" % obj.name)


def _leave_out(objs):
    _hulls_left_out.update(o.name for o in objs)


def _without_left_out(objs, obj_of=lambda x: x):
    """`objs` less those an earlier export in place left out, or all of them when it left out
    every one: the hull it wrote is gone, so the question is open again."""
    used = [x for x in objs if not obj_of(x).get("vtmb_phy_left_out")]
    if not used:
        return objs
    _leave_out(obj_of(x) for x in objs if obj_of(x).get("vtmb_phy_left_out"))
    return used


def _ask_about_hull(site, obj, text, choices=()):
    """`ask` about `obj` with Leave it out among the choices, which is the answer without
    asking where an earlier export in place had it."""
    got = ("leave" if obj.get("vtmb_phy_left_out") else
           ask(site, obj.name, text, list(choices) + [_leave_hull_out_choice(obj)]))
    if got == "leave":
        _leave_out([obj])
    return got


def no_vertices_text(obj):
    return ("%s is a collision hull with no vertices, so it makes no solid: give it a mesh again, "
            "or delete it" % obj.name)


def _ask_about_emptied_hull(obj, choices=()):
    return _ask_about_hull("hull_without_vertices", obj, no_vertices_text(obj), choices)


NO_SOLID_TEXT = "that part of the body has no collision and no ragdoll segment of its own"


def _ask_hull_bone_missing(obj, bones_gone):
    """Asks about a hull on a bone the armature has not got. `bones_gone` are the deleted
    bones, by the file's names, which an import names a hull for in `vtmb_phy_name`."""
    imported, bone = str(obj.get("vtmb_phy_name") or "").lower(), hull_bone(obj)
    deleted = (bone in bones_gone or imported == bone.lower()
               or imported in {b.lower() for b in bones_gone})
    _ask_about_hull(
        "hull_bone_not_in_armature", obj,
        "%s is a collision hull on bone %r, %s. A solid is named for its bone: parent the "
        "hull to one (Ctrl+P > Bone) to keep it. Without it %s"
        % (obj.name, bone, "which was deleted in the scene" if deleted else
           "which the armature has not got", NO_SOLID_TEXT))


def stamp_answered_hulls(arm_obj):
    """`vtmb_phy_left_out` on each hull this export in place left out by an answer and
    `vtmb_phy_piece` on each it wrote as a piece of the body, so the next one does not ask
    again, and off every other. A hull with no vertices gets no `vtmb_phy_left_out`: it would
    stay left out once it has a mesh again."""
    for o in hull_objects(arm_obj):
        for key, names in (("vtmb_phy_left_out", _hulls_left_out),
                           ("vtmb_phy_piece", _hull_pieces)):
            if o.name not in names:
                o.pop(key, None)
            elif key != "vtmb_phy_left_out" or o.data.vertices:
                o[key] = True


def _box_error(a, b):
    return max(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q))


def first_frame_moves(source, solid=None):
    """{bone: the 3x4 that takes model space at rest to where the donor's first sequence has
    the bone in its first frame}, HL inches, {} with no file or sequence. With `solid`, a prop's one
    Surface, {} too where the mesh at rest fits its box within 5% and closer than the posed
    mesh does."""
    if not source or not os.path.isfile(source):
        return {}
    was = mdl_mod.Mdl(source)
    k = was.seqs[0].blends[0][0] if was.seqs else -1
    if not 0 <= k < len(was.anims):
        return {}
    moves = [mdl_mod.mat_mul(w, b.posetobone) for b, w in
             zip(was.bones, was.world_matrices(was.local_pose(was.anims[k], 0)))]
    rest, posed = [], []
    for v in () if solid is None else (
            v for bp in was.bodyparts for mo in bp.models for v in was.vertices(mo)):
        x, y, z = v.pos
        rest.append((x, y, z))
        at = [0.0, 0.0, 0.0]
        for b, w in zip(v.bones, v.weights):
            if w and 0 <= b < len(moves):
                for r, row in enumerate(moves[b]):
                    at[r] += w * (row[0] * x + row[1] * y + row[2] * z + row[3])
        posed.append(at)
    if rest:
        want, r, p = ([(min(c), max(c)) for c in zip(*pts)] for pts in (
            [phy_mod.ivp_to_hl(q) for q in solid.points], rest, posed))
        size = max(hi - lo for lo, hi in r)
        if _box_error(want, r) < min(_box_error(want, p), 0.05 * size):
            return {}
    return {b.name: x for b, x in zip(was.bones, moves)}


def is_prop(arm_obj, content=None):
    """Whether the `.phy` of the armature's import is a prop's: one solid, named for no bone."""
    source = arm_obj.get("vtmb_source")
    if not source or not arm_obj.get("vtmb_phy_solids"):
        return False
    try:
        _where, data = donor_phy(source, content)
        labels = [] if data is None else phy_mod.solid_names(data)
        return len(labels) == 1 and labels[0].lower() not in {
            b.name.lower() for b in mdl_mod.Mdl(source).bones}
    except (OSError, ValueError, struct.error, phy_mod.PhyError):
        return False


def first_frame_pose(source, d, m):
    """{file bone name: the 3x4 from the space of the bone `d` holds to model space as the
    donor's first sequence poses it in its first frame}, at rest with no sequence. A bone the
    donor has not got follows its nearest ancestor that it has. A prop's one solid is in the
    space of that pose: of the 195 shipped props posed unlike their rest, the mesh as posed
    fits the solid's box within 5% on 143, the mesh at rest on 16. Those 16 are not told
    apart here, since an export in place replaces the solid they would be told by."""
    rests = bone_rests(d, m)
    posed = first_frame_moves(source)
    out = {}
    for b in m.bones:
        up = b
        while up.name not in posed and up.parent >= 0:
            up = m.bones[up.parent]
        out[b.name] = (mdl_mod.mat_mul(posed[up.name], rests[b.name]) if up.name in posed
                       else rests[b.name])
    return out


def _piece_ledges(pieces, scale, pose, phy_choice):
    """([(object name, ledge)], [(object name, part, vertices inside its hull)]) of `pieces`,
    [(hull object, its file bone or None)], in a prop's solid's space, `pose` being
    `first_frame_pose`'s."""
    out, dents = [], []
    for o, fb in pieces:
        got, bad = hull_ledges(o, scale, True, phy_choice, pose.get(fb))
        out += [(o.name, l) for l in got]
        dents += [(o.name, n, c) for n, c in bad]
    return out, dents


def _float_changed(value, text):
    try:
        return phy_mod._f32(float(value)) != phy_mod._f32(float(text))
    except (TypeError, ValueError):
        return True


def hull_ordinals(arm_obj, m, labels, names):
    """({hull object's name: the ordinal of its solid in a `.phy` whose solids are `labels`, or
    None where the file has none}, [hulls that several solids may be of]) over the hulls an
    import or an export numbered. `names` is {armature bone name: file bone name}.

    A `.phy` written over the donor's since the scene was saved, or before Ctrl+Z, has its
    solids in another order, and so has a no-donor copy, so a hull's solid is the one named for
    its bone. The number decides where the file has no such name. A hull that another
    armature's import made has the number and name of a solid of that file, so it is a new one."""
    labels = [n.lower() for n in labels]
    gone = {n.lower() for n in getattr(m, "gone", ())}
    in_file, imported = {}, {was.lower(): {name.lower()} for name, was in
                             imported_bone_names(m, arm_obj).items() if name.lower() in gone}
    for bone, (was, had) in bone_name_history(arm_obj).items():
        if bone in names:
            for n in had:
                in_file.setdefault(n.lower(), set()).add(names[bone].lower())
            if was is not None:
                imported[was.lower()] = {names[bone].lower()}
    in_file.update(imported)
    out, unmatched, unsure = {}, [], []
    for o in hull_objects(arm_obj):
        k = o.get("vtmb_phy_solid")
        if not isinstance(k, int) or is_of_other_import(o, arm_obj):
            continue
        k = k if 0 <= k < len(labels) else None
        own = str(o.get("vtmb_phy_name") or "").lower()
        at = [j for j, n in enumerate(labels) if own and n in in_file.get(own, (own,))] or [
            j for j, n in enumerate(labels) if own and n == own]
        if k in at or len(at) == 1:
            out[o.name] = k if k in at else at[0]
        elif at:
            unsure.append(o)
        else:
            unmatched.append((o, k))
    named = set(out.values())
    out.update((o.name, None if k in named else k) for o, k in unmatched)
    return out, unsure


def read_hulls(arm_obj, m, data, scale, names, source, d, moves=None):
    """What the armature's collision hulls change in the donor's `.phy` bytes `data`, or
    None when the import did not give every solid its object (`vtmb_phy_solids`), or when no
    solid of the file is left: each one's hull is deleted or on another bone, or its bone is
    gone and `moves` (`phy_moves`) has no other for it.

    `names` is {armature bone name: file bone name} over the bones being written. A hull
    on a bone the armature lost is left to `drop_solids`, or asks where it is no solid of the
    file yet. A part that makes no convex piece asks to leave it out or keep the donor's
    `.phy`. Objects claiming one solid ask which to write, or to add those on other bones as
    solids of their own. A new hull on no bone or on a bone that has a solid asks, and leaving
    it out writes the rest. A new hull on a prop that has its one solid asks whether to write
    it as another piece of that solid or leave it out. A dent asks, and {} is the user keeping
    the donor's `.phy`.

    A new hull where the solid's own hull was deleted takes that solid over: its values and
    limits stay the file's where the hull sets none, and nine zero limits, what Hull from
    weights stamps, set none. The one solid of a prop is in model space and named for no
    bone, so a hull on any bone takes it over, its points moved by `first_frame_pose`.
    Several such hulls ask which.

    A hull with no vertices asks to leave it out, or, where it is still the hull of a solid of
    the file, to keep that solid's surface. The surface kept for a prop has the hulls that carry
    `vtmb_phy_piece` in it already, so they are not added.

    {"surfaces": {ordinal: rebuilt Surface}, "values": {ordinal: {key: text}}, "joints":
    {child ordinal: {key: text}}, "drop": [solid names], "add": [(file bone, Surface,
    object)], "taken": {name of a hull object that took a solid over: its ordinal},
    "deleted": [the names in "drop" whose hull object is gone from the scene], "hull_bones":
    {name in "drop" whose hull is on another bone: that file bone}, "limits":
    {solid name in lower case: the nine joint limits its hull carries}, "renumbered": {name of
    a hull object whose stamp is not its solid's ordinal: that ordinal}, "dropped_hulls":
    {ordinal of a solid in "drop": the name of its hull object, left out or on another bone},
    "rebuilt": [(solid, volume was, volume now)], "edited": [(solid, key, was, now)]}, keys
    as `phy.edit_solids` takes them."""
    if not arm_obj.get("vtmb_phy_solids"):
        return None
    f = phy_mod.Phy(data)
    solids, joints, _edit = phy_mod.text_values(data)
    low = {}
    for b in m.bones:
        low.setdefault(b.name.lower(), b.name)
    claims, new, emptied, gone_bone = {}, [], [], set()
    ordinals, unsure = hull_ordinals(arm_obj, m, [kv.get("name", "") for kv in solids], names)
    if unsure:
        ask("hull_solids_unknown", None,
            "solids of the file's ragdoll (.phy) were removed or put in another order since this "
            "scene was made, and nothing tells which of them %s %s. Re-import the model to edit it"
            % (_quoted([o.name for o in unsure]), "is" if len(unsure) == 1 else "are"),
            [("keep", "Keep the file's .phy",
              "The .phy, the ragdoll with its joints, is written as the file has it, and the "
              "changes made to the hull objects are not")])
        return {}
    prop = (len(solids) == 1 and low.get(solids[0].get("name", "").lower()) is None
            and solids[0].get("name", "").lower() not in
            {b.lower() for b in getattr(m, "gone", ())})
    for o in hull_objects(arm_obj):
        bone = hull_bone(o)
        fb, k = names.get(bone), ordinals.get(o.name)
        if bone is not None and fb is None:
            if k is not None:
                gone_bone.add(k)
            else:
                _ask_hull_bone_missing(o, getattr(m, "gone", ()))
            continue
        if k is not None:
            claims.setdefault(k, []).append((o, fb))
        elif o.data.vertices:
            new.append((o, fb))
        else:
            emptied.append(o)
    new.sort(key=lambda x: bool(x[0].get("vtmb_phy_left_out")))
    kept, dropped_hulls = set(), {}
    for k, objs in sorted(claims.items()):
        objs = _without_left_out(objs, lambda x: x[0])
        used = [x for x in objs if x[0].data.vertices] or objs[:1]
        for x in objs:
            if x not in used:
                _ask_about_emptied_hull(x[0])
        claims[k] = objs = used
        if len(objs) > 1:
            names_k = [o.name for o, _ in objs]
            own = low.get(solids[k].get("name", "").lower())
            on_own = [o.name for o, fb in objs if fb is not None and fb == own]
            add_others = []
            if len(on_own) == 1 and all(fb is not None for _o, fb in objs):
                add_others.append((
                    "add_others", "Use %s and add %s" % (
                        on_own[0], "the other" if len(objs) == 2 else "the others"),
                    "%s, on the solid's bone, is written as solid %d. %s added as the solid of "
                    "the bone it is on, and the rest is written as the scene has it"
                    % (on_own[0], k, listed(n for n in names_k if n != on_own[0])
                       + (" is" if len(objs) == 2 else " are each"))))

            def pick_text(name, fb):
                label = solids[k].get("name", "")
                if prop or fb == own:
                    said = "%s is written as solid %d" % (name, k)
                elif fb is None or any(at == fb and low.get(
                        solids[j].get("name", "").lower()) == fb
                        for j in claims if j != k for _o, at in claims[j]):
                    said = ("%s is on %s, so another question leaves it out too, and solid %d, "
                            "%r, is dropped" % (name, "no bone" if fb is None else
                                                "bone %r, which has a solid" % fb, k, label))
                else:
                    said = ("%s is added as the solid of its bone %r, and solid %d, %r, is "
                            "dropped" % (name, fb, k, label))
                left = [x for x in names_k if x != name]
                return ("%s. %s left out of the .phy, and the rest is written as the scene has "
                        "it" % (said, listed(left) + (" is" if len(left) == 1 else " are")))

            got = ask("hulls_claim_one_solid", str(k),
                      "%s are copies of one imported hull, solid %d of the file's .phy, which "
                      "is that of %r. Delete the copies, or %s"
                      % (listed(map(repr, names_k)), k, solids[k].get("name", ""),
                         "join them into one object (Ctrl+J), each loose part a piece of the "
                         "prop's body" if prop else
                         "parent each to a bone with no hull (Ctrl+P > Bone) and delete "
                         "vtmb_phy_solid from its Object properties > Custom Properties to add "
                         "it as that bone's solid"),
                      [(o.name, "Use %s" % o.name, pick_text(o.name, fb))
                       for o, fb in objs[:3]] + add_others)
            if got == "add_others":
                got = on_own[0]
                new += [x for x in objs if x[0].name != got]
            else:
                _leave_out(o for o, _ in objs if o.name != got)
            claims[k] = [objs[names_k.index(got)]]
        o, fb = claims[k][0]
        if not o.data.vertices:
            label = solids[k].get("name", "")
            held = [x.name for x in hull_objects(arm_obj)
                    if prop and x != o and x.get("vtmb_phy_piece")]
            if _ask_about_emptied_hull(o, [
                    ("keep", "Keep the file's solid",
                     "Solid %r has the hull that the file has, with the mass and values %s has%s, "
                     "and the rest is written as the scene has it"
                     % (label, o.name, "" if not held else
                        ". It holds %s already, so changes to %s are not written"
                        % (listed(held), "that hull" if len(held) == 1 else "those hulls")))]
                    if prop or fb == low.get(label.lower()) else ()) == "keep":
                kept.add(k)
            else:
                dropped_hulls[k] = o.name
                del claims[k]
    for o in emptied:
        if prop and kept and o.get("vtmb_phy_piece"):
            _hull_pieces.add(o.name)
        else:
            _ask_about_emptied_hull(o)
    out = {"surfaces": {}, "values": {}, "joints": {}, "drop": [], "add": [], "taken": {},
           "deleted": [], "hull_bones": {}, "limits": {}, "rebuilt": [], "edited": [],
           "renumbered": {name: k for name, k in ordinals.items()
                          if k != bpy.data.objects[name]["vtmb_phy_solid"]},
           "dropped_hulls": {}}
    pieces = []
    if prop and 0 in claims:
        # vampire.dll's PhysModelCreate (0x1002e3a0) takes `solids[0]` whatever the count.
        body = claims[0][0][0].name
        for o, fb in new:
            if kept and o.get("vtmb_phy_piece"):
                _hull_pieces.add(o.name)
            elif o.get("vtmb_phy_piece") or _ask_about_hull(
                    "second_hull_on_prop", o,
                    "%s would be a second solid, and the game makes a prop's body from its "
                    ".phy's first solid alone, which is %s"
                    % (o.name, body),
                    [("piece", "Write it as another piece of the body's solid",
                      "The .phy's one solid holds %s and, as another convex piece, %s, with the "
                      "mass and values %s has, and the rest as the scene has it"
                      % (body, o.name, body))]) == "piece":
                pieces.append((o, fb))
                _hull_pieces.add(o.name)
        new = []
    if prop and new and 0 not in claims:
        new = _without_left_out(new, lambda x: x[0])
        names_k = [o.name for o, _ in new]
        got = names_k[0] if len(new) == 1 else ask(
            "several_hulls_for_one_solid", arm_obj.name,
            "%s are all new collision hulls, and the file's .phy is a single-body prop's, "
            "with one solid: join them into one object (Ctrl+J), each loose part a piece of "
            "the body, or delete all but one" % _quoted(names_k),
            [(n, "Use %s" % n,
              "%s is written as the prop's one solid, the others left out of the .phy, and "
              "the rest as the scene has it" % n) for n in names_k[:3]])
        claims[0] = [new[names_k.index(got)]]
        _leave_out(o for o, _ in new if o.name != got)
        out["taken"][got] = 0
        new = []
    free = {}
    for k, kv in enumerate(solids):
        if k not in claims and k not in gone_bone:
            free.setdefault(low.get(kv.get("name", "").lower()), k)
    for o, fb in list(new):
        k = free.pop(fb, None)
        if k is not None:
            claims[k] = [(o, fb)]
            out["taken"][o.name] = k
            new.remove((o, fb))
    labels = [kv.get("name", "") for kv in solids]
    off = [n for k, n in enumerate(labels) if k not in gone_bone
           and (k not in claims or not prop and claims[k][0][1] != low.get(n.lower()))]
    if len(off) + len(gone_bone) == len(solids):
        unhulled = {n.lower() for k, n in enumerate(labels)
                    if k not in claims and k not in gone_bone}
        try:
            phy_mod.drop_solids(data, list(getattr(m, "gone", ())) + off, {
                b: v for b, v in (moves or {}).items() if b.lower() not in unhulled})
        except phy_mod.RagdollSplit:
            pass
        except phy_mod.NoSolidLeft:
            return None
    dents = []
    for k, (s, kv) in enumerate(zip(f.solids, solids)):
        if k in gone_bone:
            continue
        label = kv.get("name", "")
        if k not in claims:
            out["drop"].append(label)
            out["deleted"].append(label)
            if k in dropped_hulls:
                out["dropped_hulls"][k] = dropped_hulls[k]
            continue
        o, fb = claims[k][0]
        moved = prop and fb is not None
        if fb != low.get(label.lower()) and not moved:
            out["drop"].append(label)
            out["hull_bones"][label] = fb
            out["dropped_hulls"][k] = o.name
            new.append((o, fb))
            continue
        if any(o.get("vtmb_phy_" + key) for key in JOINT_KEYS):
            out["limits"][label.lower()] = [float(o.get("vtmb_phy_" + key) or 0.0)
                                            for key in JOINT_KEYS]
        vals = {}
        for key, kind in HULL_KEYS:
            v = o.get("vtmb_phy_" + key)
            if v is None:
                continue
            if key not in kv:
                # Only massbias is missing from a shipped solid, on 4855 of 7353; the import
                # stamps none there, so the object carries it only once it is set.
                vals[key] = phy_mod.float_text(float(v)) if kind is float else str(v)
            elif kind is float and _float_changed(v, kv[key]):
                vals[key] = phy_mod.float_text(float(v))
            elif kind is str and str(v) != kv[key]:
                vals[key] = str(v)
        if k in joints and (o.name not in out["taken"]
                            or any(o.get("vtmb_phy_" + key) for key in JOINT_KEYS)):
            jv = {}
            for key in JOINT_KEYS:
                v = o.get("vtmb_phy_" + key)
                if v is not None and key in joints[k] and _float_changed(v, joints[k][key]):
                    jv[key] = phy_mod.float_text(float(v))
            if jv:
                out["joints"][k] = jv
                out["edited"] += [(label, key, joints[k][key], t) for key, t in jv.items()]
        if pieces or k not in kept and (moved or not hull_unchanged(o, s, scale)):
            pose = first_frame_pose(source, d, m) if prop else {}
            # The donor's tag; `rewrite_phy` tags every solid of a file with more than one.
            try:
                more, bad = _piece_ledges(pieces, scale, pose, _keep_phy_choice())
                dents += [("%s (solid %r)" % (name, label), n, c) for name, n, c in bad]
                if k in kept:
                    more += [(o.name, [tuple(s.points[i][:3] for i in t)
                                       for t in phy_mod.ledge_triangles(l)]) for l in s.ledges]
                surf, bad = hull_surface(o, scale, s.dummy[8:], with_dents_filled=True,
                                         phy_choice=_keep_phy_choice(),
                                         move=pose[fb] if moved else None, pieces=more)
            except _HullsNotWritten:
                return {}
            dents += [("%s (solid %r)" % (o.name, label), n, c) for n, c in bad]
            if surf is not None and phy_mod.surface_bytes(surf) != phy_mod.surface_bytes(s):
                out["surfaces"][k] = surf
                if "volume" in kv and "volume" not in vals:
                    vals["volume"] = phy_mod.float_text(phy_mod.surface_volume(surf))
                    out["rebuilt"].append((label, kv["volume"], vals["volume"]))
        if vals:
            out["values"][k] = vals
            out["edited"] += [(label, key, kv.get(key), t) for key, t in vals.items()
                              if key != "volume" or k not in out["surfaces"]]
    taken = {n.lower() for n in (solids[k].get("name", "") for k in range(len(solids)))}
    taken -= {n.lower() for n in out["drop"]}
    for o, fb in new:
        if fb is None:
            _ask_about_hull(
                "hull_not_parented_to_bone", o,
                "%s is a collision hull %s, and a solid is named for its bone: parent it to "
                "one (Ctrl+P > Bone)" % (o.name, _hull_place_text(o)))
            continue
        if fb.lower() in taken:
            _ask_about_hull(
                "second_solid_on_bone", o,
                "%s would be a second solid on bone %r, and the game uses only the first solid "
                "the .phy has for a bone: delete one of the two hulls"
                % (o.name, fb))
            continue
        taken.add(fb.lower())
        try:
            surf, bad = hull_surface(o, scale, with_dents_filled=True,
                                     phy_choice=_keep_phy_choice())
        except _HullsNotWritten:
            return {}
        dents += [("%s (solid %r)" % (o.name, fb), n, c) for n, c in bad]
        if surf is not None:
            out["add"].append((fb, surf, o))
    if dents and ask("hull_part_concave", None, _dents_text(dents),
                     [_convex_hull_choice(), _keep_phy_choice()]) == "keep":
        return {}
    return out


def add_hull_solids(data, adds, m, rest, limits=None):
    """`data` with a solid added for each of `adds`, `read_hulls`' (file bone, surface,
    object), in bone order: its parent the solid of the bone's nearest ancestor that owns one,
    a joint to
    it with the object's nine limits (0 each unless set, rigid), and the `solid` values
    off the object where it carries them, else studiomdl's: the mass `phy.masses` gives
    it among the file's, the first solid's surfaceprop, damping 0, rotdamping 0, inertia
    1, and no massbias. `rest` is {file bone: its rest transform, a 3x4 in model space}, written as
    `origin`/`angles` when the file's solids carry them. A solid under the bone that was jointed
    to the same parent is jointed to the added one with the limits it has, and stands after it:
    the engine places the solids in file order, each from its parent's matrix.

    Where no ancestor owns a solid it asks. A bone above the ragdoll's root becomes the root,
    put first, with every solid under it that has no hull on an ancestor bone jointed to it:
    4750 of the 4757 shipped solids named for a bone hang from the nearest ancestor's solid.
    A former root's joint takes its hull's limits from `limits` (`read_hulls`), else 0. Any
    other bone's solid is jointed to the root.

    ([solid names], bytes, [the ordinal now of each solid of `data`], {solid name: ("root" or
    "between", [solids now jointed to it]) or ("joined", the root)} for those that joints moved
    to and those asked about)."""
    at = {b.name: k for k, b in enumerate(m.bones)}
    low = {}
    for k, b in enumerate(m.bones):
        low.setdefault(b.name.lower(), k)

    def above(k):
        k = m.bones[k].parent
        while k >= 0:
            yield k
            k = m.bones[k].parent

    added, placed = [], {}
    ordinals = list(range(len(phy_mod.solid_names(data))))
    for fb, surf, o in sorted(adds, key=lambda x: at[x[0]]):
        solids, joints, edit = phy_mod.text_values(data)
        own = {}
        for k, kv in enumerate(solids):
            own.setdefault(kv.get("name", "").lower(), k)
        up = m.bones[at[fb]].parent
        while up >= 0 and m.bones[up].name.lower() not in own:
            up = m.bones[up].parent
        names = [kv.get("name", "") for kv in solids]
        bones = [low.get(n.lower()) for n in names]
        parent, under = None, [
            k for k, b in enumerate(bones) if b is not None and at[fb] in above(b)
            and next((p for p in above(b) if m.bones[p].name.lower() in own), -1) == up]
        if up >= 0:
            parent = own[m.bones[up].name.lower()]
        else:
            roots = [k for k, kv in enumerate(solids) if bones[k] is not None
                     and kv.get("parent", "").lower() not in own]
            choices = []
            if any(k in roots for k in under):
                placed[fb] = ("root", [names[k] for k in under])
                choices.append((
                    "join", "Make it the ragdoll's root",
                    "%s is written as the first solid, and %s, whose bones are under %r, "
                    "jointed to it with the limits each has, 0 (rigid) where it has none"
                    % (o.name, _quoted(placed[fb][1]), fb)))
            elif roots:
                parent = roots[0]
                placed[fb] = ("joined", names[parent])
                choices.append((
                    "join", "Joint it to %r, the ragdoll's root" % names[parent],
                    "%s is written as a solid jointed to that of %r with the limits the hull "
                    "carries, 0 (rigid) where it has none, and the rest is written as the "
                    "scene has it" % (o.name, names[parent])))
            if _ask_about_hull(
                    "hull_with_no_ancestor_solid", o,
                    "%s on bone %r would be a solid with no parent solid, a ragdoll in pieces: "
                    "%s"
                    % (o.name, fb, "give one of the bones above it a hull first"
                       if m.bones[at[fb]].parent >= 0 else
                       "it is a root bone, so there is no bone above it to give a hull"),
                    choices) == "leave":
                placed.pop(fb, None)
                continue
        vol = phy_mod.surface_volume(surf)

        def num(key, default):
            v = o.get("vtmb_phy_" + key)
            return float(v) if v is not None else default

        def text(kv, key, default):
            try:
                return float(kv.get(key, default))
            except ValueError:
                return default

        if o.get("vtmb_phy_mass") is not None:
            mass = float(o["vtmb_phy_mass"])
        else:
            mass = phy_mod.masses([text(kv, "volume", 0.0) for kv in solids] + [vol],
                                  [text(kv, "massbias", 1.0) for kv in solids]
                                  + [num("massbias", 1.0)],
                                  text(edit, "totalmass", 1.0))[-1]
        pairs = [("name", fb)]
        if parent is not None:
            pairs.append(("parent", solids[parent].get("name", "")))
        if any("origin" in kv for kv in solids) and fb in rest:
            r = rest[fb]
            pairs += [("origin", " ".join(phy_mod.float_text(x[3]) for x in r)),
                      ("angles", " ".join(phy_mod.float_text(a)
                                          for a in phy_mod.matrix_angles(r)))]
        pairs += [("mass", phy_mod.float_text(mass)),
                  ("surfaceprop", _text_prop(o, "surfaceprop",
                                             solids[0].get("surfaceprop", "default"))),
                  ("damping", phy_mod.float_text(num("damping", 0.0))),
                  ("rotdamping", phy_mod.float_text(num("rotdamping", 0.0))),
                  ("inertia", phy_mod.float_text(num("inertia", 1.0))),
                  ("volume", phy_mod.float_text(vol))]
        if o.get("vtmb_phy_massbias") is not None:
            pairs.append(("massbias", phy_mod.float_text(num("massbias", 1.0))))
        added.append(fb)
        if parent is None:
            data = phy_mod.insert_solid(data, surf, pairs, 0, {
                k: (limits or {}).get(names[k].lower(), [0.0] * 9) for k in under})
            ordinals = [k + 1 for k in ordinals]
            continue
        joint = [(key, phy_mod.float_text(num(key, 0.0))) for key in JOINT_KEYS]
        under = [k for k in under if joints.get(k, {}).get("parent") == str(parent)]
        if not under:
            data, _k = phy_mod.add_solid(data, surf, pairs, [
                ("parent", str(parent)), ("child", str(len(solids)))] + joint)
            continue
        placed.setdefault(fb, ("between", [names[k] for k in under]))
        data = phy_mod.insert_solid(data, surf, pairs, under[0], dict.fromkeys(under),
                                    (parent, joint))
        ordinals = [k + (k >= under[0]) for k in ordinals]
    return added, data, ordinals, placed


def _text_prop(o, key, default):
    """The object's `vtmb_phy_<key>`, an empty one included: 1309 of the 7353 shipped solids
    carry `"surfaceprop" ""`."""
    v = o.get("vtmb_phy_" + key)
    return default if v is None else str(v)


def _dents_text(dents):
    """The question over [(hull, loose part, vertices in a dent)]."""
    return ("every loose part of a collision hull is written as its convex hull, which fills "
            "in the dent where a part is concave at a vertex: %s. Move those vertices back "
            "out, or cut the part into convex pieces, each a loose part of the same object"
            % listed("%s loose part %d (%d %s)"
                     % (hull, n, c, "vertex" if c == 1 else "vertices") for hull, n, c in dents))


def collision_crc(s):
    """What the import stamps on the collision text's Text as `vtmb_phy_crc`, or None for
    text with no latin-1 form, which no import made."""
    try:
        return "%08x" % zlib.crc32(s.encode("latin-1"))
    except UnicodeEncodeError:
        return None


def scene_collision_text(arm_obj, source=None, content=None):
    """The text to write after `editparams`, out of the Text the import put on the armature
    as `vtmb_phy_collisiontext` (`phy.collision_text`, the `break` blocks): its bytes, b""
    when that Text was deleted, or None when the import made none, which keeps the donor's.
    Asks when text that is neither the import's nor, with `source`, the donor `.phy`'s
    fails `phy.check_collision_text`; text as shipped is never checked, and two shipped
    files fail it."""
    if "vtmb_phy_collisiontext" not in arm_obj:
        return None
    t = arm_obj["vtmb_phy_collisiontext"]
    if not isinstance(t, bpy.types.Text):
        return b""
    s = t.as_string()
    was = None
    if source is not None:
        try:
            _where, data = donor_phy(source, content)
            was = phy_mod.collision_text(data) if data is not None else None
        except phy_mod.PhyError:
            pass
    crc = collision_crc(s)
    if s != was and (crc is None or t.get("vtmb_phy_crc") != crc):
        errs = phy_mod.check_collision_text(s)
        if errs:
            choices = [("leave", "Leave the collision text out",
                        "No break blocks are written after editparams, as deleting the Text "
                        "does, and the rest is written as the scene has it")]
            if was is not None:
                choices.append(("keep", "Keep the file's collision text",
                                "The .phy keeps the break blocks the file has, and the rest "
                                "is written as the scene has it"))
            got = ask("collision_text_with_errors", t.name,
                      "the collision text %r, the break blocks written after editparams: %s. "
                      "Fix it in the Text Editor, or delete the Text to write none"
                      % (t.name, listed(errs, "; ")), choices)
            return None if got == "keep" else b""
    return s.encode("latin-1")


def hull_mass_share(arm_obj, obj, scale=1.0):
    """The mass `hulls_phy` gives `obj` while it carries no `vtmb_phy_mass`: its share of
    the armature's total mass by volume times massbias among the armature's hulls, the
    order theirs by bone. None when a hull with vertices, or `obj`, makes no surface."""
    objs = [o for o in hull_objects(arm_obj)
            if o == obj or o.data.vertices and not o.get("vtmb_phy_left_out")]
    total = float(arm_obj.get("vtmb_phy_totalmass", PHY_TOTALMASS))
    try:
        if hull_bone(obj) is None:
            vol = phy_mod.surface_volume(hull_surface(obj, scale)[0])
            return phy_mod.masses([vol], [1.0], total)[0]
        at = {b.name: k for k, b in enumerate(arm_obj.data.bones)}
        bone = sorted((at.get(hull_bone(o), -1), o) for o in objs
                      if hull_bone(o) is not None)
        vols = [phy_mod.surface_volume(hull_surface(o, scale)[0]) for _k, o in bone]
    except (SceneRefused, phy_mod.PhyError, AttributeError):
        return None
    bias = [float(o.get("vtmb_phy_massbias", 1.0)) for _k, o in bone]
    share = phy_mod.masses(vols, bias, total)
    return next((m for (_k, o), m in zip(bone, share) if o == obj), None)


def hulls_phy(arm_obj, d, scale, stem, source=None, content=None, bones_gone=()):
    """A `.phy` of the armature's collision hulls alone, for a model with no donor, or a
    donor with no `.phy`, as studiomdl writes one (source-2003 `collisionmodel.cpp:2100`),
    or None when it has no hull. A hull parented to a bone of `d`, named as Blender names
    it, is a solid named for it; the solids go in bone order, each one's parent the solid of
    its bone's nearest ancestor that owns one, with a joint carrying the object's nine
    limits, 0 (rigid) where unset, and `origin`/`angles` the bone's rest transform, as on
    7297 of the 7321 shipped solids. A hull parented to the armature is a single-body prop's
    one solid, in model space, `origin`/`angles` zero as on 2535 of the 2564 shipped, named
    `vtmb_phy_name` or else `<stem>_phy`, the name 1082 of the 2605 shipped single-solid
    files carry. The `solid` values come off the object, else studiomdl's: a share of the
    armature's `vtmb_phy_totalmass` (1.0, its default) by volume, damping 0, rotdamping 0,
    inertia 1, and the surfaceprop of the solid's bone record, or the header's for the
    prop's solid, since studiomdl writes all three from one `GetSurfaceProp`
    (`write.cpp:195`): 4727 of the 4757 shipped solids named for a bone carry their bone's,
    and 2268 of the 2564 others the header's. `scene_collision_text` goes after
    `editparams`. Raises `SceneRefused` on collision text that fails its check. Several
    hulls on the armature with none on a bone ask which is the prop's solid, or no `.phy`.
    A hull on a bone the armature has not got asks, `bones_gone` being the deleted ones, and
    leaving it out writes the rest, or no `.phy` when no hull is left. A hull on the armature
    beside others and several hulls on one bone ask which to write. A dent asks to write the
    part's convex hull or no `.phy`, a loose part that makes no convex piece, or a hull with no
    vertices, to leave it out or write no `.phy`, and more than one solid with no parent whether
    to joint them to the heaviest, which goes first, or write no `.phy`.

    With `source`, a donor whose `.phy` has no solid left, its collision text and `totalmass`
    stand in for ones the armature does not carry. Its `jointmerge` pairs name solids that are
    gone, so none is written. A `rootname` naming a renamed bone follows it, and one naming a
    bone or a solid that has no solid now is written empty, as on 2905 of the 2929 shipped.

    {"surfaces": [Surface], "text": bytes, "solids": [bone names], "joints": count,
    "totalmass": float, "parts": loose parts written, "breaks": `break` blocks written that
    VTMB makes a piece of, "joined": (root solid, [solids joined to it]) or None,
    "objects": [each solid's hull object's name], "gone": [the donor `.phy`'s solids]}"""
    objs = _without_left_out(hull_objects(arm_obj))
    used = [o for o in objs if o.data.vertices]
    for o in objs:
        # `read_hulls` has asked about one that it left out.
        if o in used or o.name in _hulls_left_out:
            continue
        if ask("hull_without_vertices_without_file_phy", o.name, no_vertices_text(o),
               ([_leave_hull_out_choice(o)] if used else []) + [_no_phy_choice()]) == "no_phy":
            return None
        _leave_out([o])
    objs = used
    if not objs:
        return None
    bones = {o: hull_bone(o) for o in objs}
    where, data = donor_phy(source, content) if source else (None, None)
    gone, edit = [], {}
    if data is not None:
        with mdl_mod.raising_unreadable_file(where, "collision file"):
            gone, edit = phy_mod.solid_names(data), phy_mod.text_values(data)[2]
    tail = scene_collision_text(arm_obj, source, content)
    if tail is None:
        tail = phy_mod.collision_text(data).encode("latin-1") if data is not None else b""
    totalmass = float(arm_obj.get("vtmb_phy_totalmass", edit.get("totalmass", PHY_TOTALMASS)))
    rootname = str(arm_obj.get("vtmb_phy_rootname", ""))

    def root_of(written):
        key = rootname.lower()
        if key in {n.lower() for n in written}:
            return rootname
        now = next((pb.name for pb in arm_obj.pose.bones
                    if str(pb.get("vtmb_bone_name") or "").lower() == key), None)
        if now in written:
            return now
        lost = now is not None or key in {n.lower() for n in (*gone, *bones_gone)}
        return "" if lost else rootname

    at = {r.name: k for k, r in enumerate(d.bones)}
    pieces = [o for o in objs if o.get("vtmb_phy_piece")]
    body = [o for o in objs if o not in pieces]
    # The one hull of an imported prop is its body on a bone too, as `read_hulls` has it.
    on_bone = len(body) == 1 and bones[body[0]] in at and is_prop(arm_obj, content)
    if pieces and len(body) == 1 and (on_bone or bones[body[0]] is None):
        _hull_pieces.update(o.name for o in pieces)
        objs = body
    else:
        pieces = []
    whole = objs if on_bone and len(objs) == 1 else [o for o in objs if bones[o] is None]
    if len(whole) > 1 and len(whole) == len(objs):
        names = [o.name for o in whole]
        got = ask("several_hulls_on_armature", arm_obj.name,
                  "%s are collision hulls on %s, and a single-body prop's .phy has one solid: "
                  "parent them to bones (Ctrl+P > Bone), or delete all but one"
                  % (listed(names), "the armature itself" if all(
                      o.parent == arm_obj for o in whole) else "no bone"),
                  [(n, "Write %s as the prop's one solid" % n,
                    "%s is written as the .phy's one solid, %s left out of the .phy but kept "
                    "in the scene, and the rest as the scene has it"
                    % (n, listed(x for x in names if x != n)
                       + (" is" if len(names) == 2 else " are")))
                   for n in names[:3]] + [_no_phy_choice()])
        if got == "no_phy":
            return None
        _leave_out(o for o in whole if o.name != got)
        objs = whole = [whole[names.index(got)]]
    if whole and len(objs) > 1:
        text = ("%s is a collision hull %s, a single-body prop's one solid, beside %d other "
                "hull%s: parent it to a bone (Ctrl+P > Bone), or delete the others"
                % (whole[0].name, _hull_place_text(whole[0]), len(objs) - 1,
                   "" if len(objs) == 2 else "s"))
        on_bones = [o for o in objs if bones[o] is not None]
        choices = []
        if len(whole) == 1:
            choices.append(("armature_hull", "Write the armature's hull alone",
                            "%s is written as a single-body prop's one solid, and the hulls "
                            "on bones are left out" % whole[0].name))
        if on_bones:
            choices.append(("bone_hulls", "Write the hulls on bones",
                            "The hulls on no bone are left out, and the hulls on bones are "
                            "written as the ragdoll's solids"))
        if ask("hull_on_armature_beside_others", whole[0].name, text,
               choices) == "armature_hull":
            _leave_out(on_bones)
            objs = whole
        else:
            _leave_out(whole)
            objs, whole = on_bones, []
    if whole:
        o = whole[0]
        pose = (first_frame_pose(source or arm_obj.get("vtmb_source"), d, build_mod._skeleton(d))
                if pieces or on_bone else {})
        try:
            more, dents = _piece_ledges(
                [(p, bones[p]) for p in pieces], scale, pose, _no_phy_choice())
            surf, bad = hull_surface(o, scale, with_dents_filled=True,
                                     phy_choice=_no_phy_choice(),
                                     move=pose[bones[o]] if on_bone else None, pieces=more)
        except _HullsNotWritten:
            return None
        dents += [(o.name, n, c) for n, c in bad]
        if dents and ask("hull_part_concave_without_file_phy", None, _dents_text(dents),
                       [_convex_hull_choice(), _no_phy_choice()]) == "no_phy":
            return None
        vol = phy_mod.surface_volume(surf)

        def num1(key, default):
            v = o.get("vtmb_phy_" + key)
            return float(v) if v is not None else default

        name = str(o.get("vtmb_phy_name") or "%s_phy" % (plain_text(stem, True) or "model"))
        solid = {"name": name, "origin": (0.0, 0.0, 0.0), "angles": (0.0, 0.0, 0.0),
                 "mass": num1("mass", phy_mod.masses([vol], [1.0], totalmass)[0]),
                 "surfaceprop": _text_prop(o, "surfaceprop", d.surfaceprop or ""),
                 "damping": num1("damping", 0.0), "rotdamping": num1("rotdamping", 0.0),
                 "inertia": num1("inertia", 1.0), "volume": vol,
                 "massbias": (None if o.get("vtmb_phy_massbias") is None
                              else num1("massbias", 1.0))}
        text = phy_mod.text_half([solid], (), root_of([name]), totalmass,
                                 concave=len(surf.ledges) > 1)
        return {"surfaces": [surf], "text": text[:-1] + tail + b"\0", "solids": [name],
                "joints": 0, "totalmass": totalmass, "parts": len(surf.ledges),
                "breaks": phy_mod.break_count(tail), "joined": None,
                "objects": [o.name], "gone": gone}
    on_bone = {}
    for o in objs:
        k = at.get(bones[o])
        if k is None:
            _ask_hull_bone_missing(o, bones_gone)
            continue
        on_bone.setdefault(k, []).append(o)
    owner, dents = {}, []
    for k, hulls in on_bone.items():
        o = hulls[0]
        if len(hulls) > 1:
            o = _pick_hull_on_bone(hulls)
        try:
            surf, bad = hull_surface(o, scale, with_dents_filled=True,
                                     phy_choice=_no_phy_choice())
        except _HullsNotWritten:
            return None
        dents += [(o.name, n, c) for n, c in bad]
        owner[k] = (o, surf)
    if dents and ask("hull_part_concave_without_file_phy", None, _dents_text(dents),
                     [_convex_hull_choice(), _no_phy_choice()]) == "no_phy":
        return None
    if not owner:
        return None
    order = sorted(owner)

    def parent_of(k):
        p = struct.unpack_from("<i", d.bones[k].raw, 0x04)[0]
        while p >= 0 and p not in owner:
            p = struct.unpack_from("<i", d.bones[p].raw, 0x04)[0]
        return p

    vols = {k: phy_mod.surface_volume(owner[k][1]) for k in order}

    def num(o, key, default):
        v = o.get("vtmb_phy_" + key)
        return float(v) if v is not None else default

    bias = {k: num(owner[k][0], "massbias", 1.0) for k in order}
    share = phy_mod.masses(list(vols.values()), list(bias.values()), totalmass)
    mass = {k: num(owner[k][0], "mass", x) for k, x in zip(order, share)}
    up = {k: parent_of(k) for k in order}
    roots = [k for k in order if up[k] < 0]
    joined = None
    if len(roots) > 1:
        root = max(roots, key=lambda k: (mass[k], -k))
        others = [k for k in roots if k != root]
        joined = (d.bones[root].name, [d.bones[k].name for k in others])
        if ask("ragdoll_in_pieces", None,
               "the collision hulls on %s each have no hull on any ancestor bone, so the "
               "ragdoll would be in %d pieces: give a bone above them all a hull"
               % (listed(repr(d.bones[k].name) for k in roots), len(roots)),
               [("join", "Join the pieces to %r" % joined[0],
                 "The .phy is written with the hull on %r, the heaviest of them, as the "
                 "ragdoll's root, and %s jointed to it with the limits each hull carries, 0 "
                 "(rigid) where it has none" % (joined[0], _quoted(joined[1]))),
                _no_phy_choice()]) == "no_phy":
            return None
        up.update((k, root) for k in others)
        # The engine places the solids in file order, each from its parent's matrix.
        order.remove(root)
        order.insert(0, root)
    ordinal = {k: i for i, k in enumerate(order)}
    solids, joints = [], []
    for i, k in enumerate(order):
        o = owner[k][0]
        flat = struct.unpack_from("<12f", d.bones[k].raw, 0x58)
        rest = mdl_mod.mat_inverse([list(flat[0:4]), list(flat[4:8]), list(flat[8:12])])
        p = up[k]
        solids.append({"name": d.bones[k].name,
                       "parent": d.bones[p].name if p >= 0 else None,
                       "origin": [r[3] for r in rest],
                       "angles": phy_mod.matrix_angles(rest),
                       "mass": mass[k],
                       "surfaceprop": _text_prop(
                           o, "surfaceprop",
                           d.bones[k].extra.get("surfaceprop") or d.surfaceprop or ""),
                       "damping": num(o, "damping", 0.0),
                       "rotdamping": num(o, "rotdamping", 0.0),
                       "inertia": num(o, "inertia", 1.0),
                       "volume": vols[k],
                       "massbias": (None if o.get("vtmb_phy_massbias") is None
                                    else bias[k])})
        if p >= 0:
            joints.append((ordinal[p], i, [num(o, key, 0.0) for key in JOINT_KEYS]))
    surfaces = [owner[k][1] for k in order]
    parts = sum(len(s.ledges) for s in surfaces)
    text = phy_mod.text_half(solids, joints, root_of([s["name"] for s in solids]), totalmass,
                             concave=parts > len(surfaces))
    return {"surfaces": surfaces, "text": text[:-1] + tail + b"\0",
            "solids": [s["name"] for s in solids], "joints": len(joints),
            "totalmass": totalmass, "parts": parts, "breaks": phy_mod.break_count(tail),
            "joined": joined, "objects": [owner[k][0].name for k in order],
            "gone": gone}


def scene_hulls(arm_obj, m, source, content, scale, d, moves=None):
    """`read_hulls` over the donor's `.phy`, or None when the armature has no hull object,
    the donor no `.phy`, or none of its solids is left, and `hulls_phy` then makes one from
    the hull objects. An import that did not give every solid its object, so that no hull can
    be matched to its solid, asks while a solid is left. {} where the user kept the donor's
    `.phy`, which is also the only answer when the import made the hulls and every one is
    gone or has no vertices. With no hull object and every solid's bone deleted no `.phy` can be
    written, and that answer raises `_HullsNotWritten`."""
    objs = hull_objects(arm_obj)
    where, data = donor_phy(source, content)
    if data is None:
        return None
    has_hull_with_vertices = any(o.data.vertices for o in objs)
    if not has_hull_with_vertices or not arm_obj.get("vtmb_phy_solids"):
        try:
            # A lone solid named for no bone is a prop's; several are what an export in place
            # that wrote no `.phy` left beside the model.
            labels, low = phy_mod.solid_names(data), {b.name.lower() for b in m.bones}
            phy_mod.drop_solids(data, list(getattr(m, "gone", ())) + [
                n for n in labels if len(labels) > 1 and n.lower() not in low], moves)
        except phy_mod.NoSolidLeft:
            if objs:
                return None
            ask("no_hull_and_no_solid_left", None,
                "the armature has no collision hull object, and every bone that a solid of the "
                "file's .phy is named for was deleted, so no solid is left to write. Hull from "
                "weights makes a hull on a bone that is left",
                [_no_phy_choice()])
            raise _HullsNotWritten from None
        except phy_mod.PhyError:
            pass
    if not has_hull_with_vertices and arm_obj.get("vtmb_phy_solids"):
        ask("all_hull_objects_deleted", None,
            ("no collision hull object with vertices is left (%s), and a .phy of no solid is not "
             "something this export writes: give one hull a mesh again"
             % listed("%s has none" % o.name for o in objs) if objs else
             "every collision hull object the import made is gone, and a .phy of no solid "
             "is not something this export writes: undo the deletion, or keep one hull"),
            [("keep", "Keep the file's .phy",
              "The .phy is written as the file has it, and the %s of the hull objects is not"
              % ("change" if objs else "deletion"))])
        return {}
    if not objs:
        return None
    if not arm_obj.get("vtmb_phy_solids"):
        ask("hulls_without_solids", None,
            "the armature has %d collision hull object%s and its import did not make one "
            "per solid of the file's .phy (Collision was off, the .phy could not be read, or a "
            "solid names a bone the armature has not got), so none can be matched to its solid. "
            "Re-import with "
            "Collision on, or delete the hull objects to keep the .phy as it is"
            % (len(objs), "" if len(objs) == 1 else "s"),
            [("keep", "Keep the file's .phy",
              "The .phy is written as the file has it and the hull objects are ignored, as "
              "deleting them would do")])
        return {}
    names = {v: k for k, v in bone_map(m, arm_obj).items()}
    with mdl_mod.raising_unreadable_file(where, "collision file"):
        phy_mod.Phy(data)
    return read_hulls(arm_obj, m, data, scale, names, source, d, moves)


def bone_rest(d, k):
    """The rest transform of bone `k` in model space, the inverse of the `posetobone` `d`
    holds."""
    flat = struct.unpack_from("<12f", d.bones[k].raw, 0x58)
    return mdl_mod.mat_inverse([list(flat[0:4]), list(flat[4:8]), list(flat[8:12])])


def bone_rests(d, m):
    """{file bone name: its `bone_rest`}."""
    return {b.name: bone_rest(d, k) for k, b in enumerate(m.bones)}


def _quoted(names):
    return listed(map(repr, names))


def drop_solids_or_ask(data, removed, h, moves, m, pairs):
    """`phy.drop_solids` over the solids of the bones in `removed` and of the hulls
    `read_hulls` found taken away (`h`), asking where that leaves the ragdoll in more pieces
    than the file had: join them, or keep the solids of the hulls whose bones are still in
    `m`, where that alone holds the pieces together. A removed bone's solid whose hull
    object is gone too is dropped, whatever `moves` has for it. (`drop_solids`' four values,
    (root, [solids joined to it]) or None), names as in the file."""
    removed, hulls = list(removed), list(h.get("drop", ()))
    deleted = {n.lower() for n in h.get("deleted", ())}
    moves = {b: v for b, v in (moves or {}).items() if b.lower() not in deleted}
    try:
        return phy_mod.drop_solids(data, removed + hulls, moves) + (None,)
    except phy_mod.RagdollSplit as e:
        split = e
    now = dict(pairs)

    def shown(names):
        return _quoted([now.get(n, n) for n in names])

    in_model = {b.name.lower() for b in m.bones} if m is not None else set()
    replaced = {fb.lower() for fb, _surf, _o in h.get("add", ())}
    taken_off = {n.lower() for n in hulls} & in_model
    keep = [n for n in split.above if n.lower() in taken_off - replaced]
    kept = None
    if keep:
        try:
            kept = phy_mod.drop_solids(data, removed + [n for n in hulls if n not in keep],
                                       moves)
        except phy_mod.RagdollSplit:
            pass
    others = [n for n in split.loose if n != split.root]
    choices = [("join", "Join the pieces to %s" % shown([split.root]),
                "The .phy is written with %s, the heaviest of them, as the ragdoll's root, "
                "and %s jointed to it with the limits each joint had. %s and the joints that "
                "held the pieces together there are left out, and the rest is written as the "
                "scene has it" % (shown([split.root]), shown(others),
                                  "The solid of %s" % shown(split.above)
                                  if len(split.above) == 1
                                  else "The solids of %s" % shown(split.above)))]
    if kept is not None:
        choices.append(("keep", "Keep the file's solid of %s" % shown(keep),
                        "The .phy keeps the hull and the joints the file has there, as if the "
                        "hull object were still in the scene, and the rest is written as the "
                        "scene has it"))
    bones = [n for n in split.above if n.lower() not in taken_off | deleted]
    both = [n for n in split.above if n.lower() in deleted - taken_off]
    hulled = [n for n in split.above if n.lower() in taken_off]
    what = " and ".join(
        (["the bone%s %s" % ("" if len(bones) == 1 else "s", shown(bones))] if bones else [])
        + (["the bone%s %s and %s" % ("" if len(both) == 1 else "s", shown(both),
                                       "its collision hull" if len(both) == 1
                                       else "their collision hulls")] if both else [])
        + (["the collision hull%s of %s" % ("" if len(hulled) == 1 else "s", shown(hulled))]
           if hulled else []))
    got = ask("ragdoll_split_by_deletion", shown(split.above),
              "with %s gone, the collision solids of %s have no parent solid, so the ragdoll "
              "would fall apart into %d pieces"
              % (what, shown(split.loose), len(split.loose)), choices)
    if got == "keep":
        return kept + (None,)
    return (phy_mod.drop_solids(data, removed + hulls, moves, join=True)
            + ((split.root, others),))


def _placements_of_moved_solids(data, rest, donor_pose):
    """{ordinal: {"origin", "angles"}} of the rest of each solid's bone that is elsewhere than
    in the donor. `rest` is `bone_rests`', and `donor_pose` {file bone: its `posetobone`}."""
    rest, out = {name.lower(): x for name, x in rest.items()}, {}
    donor_pose = {name.lower(): x for name, x in donor_pose.items()}
    for k, kv in enumerate(phy_mod.text_values(data)[0]):
        bone = kv.get("name", "").lower()
        if not {"origin", "angles"} <= kv.keys() or bone not in rest or bone not in donor_pose:
            continue
        move = mdl_mod.mat_mul(donor_pose[bone], rest[bone])
        if any(abs(x - (i == j)) > 1e-3 for i, row in enumerate(move) for j, x in enumerate(row)):
            for key, x in (("origin", [row[3] for row in rest[bone]]),
                           ("angles", phy_mod.matrix_angles(rest[bone]))):
                out.setdefault(k, {})[key] = " ".join(map(phy_mod.float_text, x))
    return out


def rewrite_phy(source, dest, pairs, content=None, removed=(), moves=None, hulls=None,
                m=None, rest=None, collision=None, totalmass=None, donor_pose=None):
    """The donor's `.phy` as this export leaves it: the edits `read_hulls` found in the
    hulls (`hulls`) and `totalmass`, the armature's `vtmb_phy_totalmass`, written into
    `editparams` where it differs from the file's, then every solid named for a bone in
    `removed` or dropped by a hull taken away dropped (the user, 2026-10-29), or moved by
    `moves` when it has no parent and
    more than one child solid (the user, the same day), then a solid added for each new
    hull (`add_hull_solids`, with `m` and `rest`), then the `origin` and `angles` of each
    solid whose bone was moved off `donor_pose`, then its bone names following `pairs`,
    every remaining bone's (file name, name now) in file order, then `collision`, bytes from
    `scene_collision_text`, as its `phy.collision_text` where it differs, then `IVPS` on
    every solid of a file with more than one (`phy.tag_solids`). The export puts it beside
    `dest` with the `.mdl`.

    It is written when it changed, and on a save-as whether or not it did: the new model has
    no collision and no ragdoll without it (the user, 2026-10-29). None when the donor has
    no `.phy`, or an export in place changes nothing in it; else {"data": the bytes, None on
    an error, "renamed": [(old, new)], "dropped": [solid names], "moved": [(solid name, bone
    now)], "added": [bones], "rebuilt": [(solid, volume was, volume now)], "edited":
    [(solid, key, was, now)], "collision": (`break` blocks was, now) when `collision` was
    written, "copied": where it came from when nothing changed, "tagged": solids that
    lacked the tag, "joined": (root solid, [solids joined to it]) or None, "hull_bones":
    {dropped solid whose hull is on another bone: the bone its solid was added on}, "placed": what
    `add_hull_solids` asked about or put between two others, "ordinals": what
    `restamp_hulls` takes, "error"}.
    A drop that would leave the ragdoll in pieces asks (`drop_solids_or_ask`).
    """
    h = hulls or {}
    try:
        where, data = donor_phy(source, content)
        if data is None:
            return None
        params, was_mass = None, None
        if totalmass is not None:
            was_mass = phy_mod.text_values(data)[2].get("totalmass")
            if _float_changed(totalmass, was_mass):
                params = {"totalmass": phy_mod.float_text(float(totalmass))}
        out = phy_mod.edit_solids(data, h.get("surfaces"), h.get("values"), h.get("joints"),
                                  params)
        out, remap, dropped, moved, joined = drop_solids_or_ask(out, removed, h, moves, m,
                                                                pairs)
        added, placed = [], {}
        stamped = {o: remap.get(k) for o, k in (*h.get("renumbered", {}).items(),
                                                *h.get("taken", {}).items())}
        if h.get("add"):
            added, out, now, placed = add_hull_solids(out, h["add"], m, rest or {},
                                                      h["limits"])
            remap = {k: None if v is None else now[v] for k, v in remap.items()}
            stamped = {o: None if v is None else now[v] for o, v in stamped.items()}
            at = {n: k for k, n in enumerate(phy_mod.solid_names(out))}
            stamped.update((o.name, at[fb]) for fb, _surf, o in h["add"] if fb in added)
        # `drop_solids_or_ask` may have kept the solid of a hull left out before it asked.
        _hulls_left_out.difference_update(
            name for k, name in h.get("dropped_hulls", {}).items() if remap.get(k) is not None)
        if h.get("surfaces") or added:
            # Every shipped file with a solid in several pieces has it.
            edit = phy_mod.text_values(out)[2]
            if edit and "concave" not in edit and any(
                    len(s.ledges) > 1 for s in phy_mod.Phy(out).solids):
                out = phy_mod.edit_solids(out, editparams={"concave": "1"})
        placements = _placements_of_moved_solids(out, rest or {}, donor_pose or {})
        if placements:
            out = phy_mod.edit_solids(out, values=placements)
        out, changed = (phy_mod.rename_bones(out, pairs) if any(a != b for a, b in pairs)
                        else (out, []))
        retext = None
        if collision is not None:
            was = phy_mod.collision_text(out).encode("latin-1")
            if collision != was:
                out = phy_mod.with_collision_text(out, collision)
                retext = (phy_mod.break_count(was), phy_mod.break_count(collision))
        out, tagged = phy_mod.tag_solids(out)
    except phy_mod.PhyError as e:
        return {"data": None, "renamed": [], "dropped": [], "moved": [], "added": [],
                "rebuilt": [], "edited": [], "collision": None, "copied": None,
                "joined": None, "placed": {},
                "tagged": 0, "error": str(e)}
    edited = bool(h.get("surfaces") or h.get("values") or h.get("joints") or params)
    touched = (changed or dropped or moved or added or edited or retext or tagged
               or placements)
    if not touched and same_file(source, dest):
        return None
    return {"data": out, "renamed": sorted(set(changed)), "dropped": dropped,
            "moved": moved, "added": added, "rebuilt": list(h.get("rebuilt", ())),
            "edited": list(h.get("edited", ())) + (
                [("editparams", "totalmass", was_mass, params["totalmass"])]
                if params else []),
            "collision": retext,
            "copied": None if touched else where, "tagged": tagged, "joined": joined,
            "placed": placed, "ordinals": (remap, stamped), "error": None,
            "hull_bones": {n: fb for n, fb in h.get("hull_bones", {}).items()
                           if n in dropped and fb in added}}


def built_phy(checksum, built):
    """`rewrite_phy`'s result for a `.phy` `hulls_phy` made, the donor having none or none
    of its solids being left."""
    return {"data": phy_mod.phy_file(checksum, built["surfaces"], built["text"]),
            "renamed": [], "dropped": [], "moved": [], "added": [], "rebuilt": [],
            "edited": [], "collision": None, "copied": None, "joined": built["joined"],
            "placed": {}, "error": None,
            "ordinals": ({}, {n: k for k, n in enumerate(built["objects"])}),
            "built": {k: built[k] for k in ("solids", "joints", "totalmass", "parts",
                                            "breaks", "gone")}}


def restamp_hulls(arm_obj, data, ordinals):
    """Each hull's `vtmb_phy_solid` as an import of `data`, the `.phy` just written over the
    donor's, would set it: `ordinals` is ({ordinal in the donor: ordinal now or None}, {name
    of a hull object with no stamp yet: its ordinal}). A hull stamped here first gets its
    joint's limits as written, any other only those it lacks, and one with no solid loses the
    stamp. One of another import that got a solid is the armature's own from now on. Answers the
    hulls that lost the stamp on a bone the armature has not got."""
    from . import blender_import
    remap, stamped = ordinals
    solids, joints, _edit = phy_mod.text_values(data)
    dropped = []
    for o in hull_objects(arm_obj):
        k = stamped.get(o.name, None if is_of_other_import(o, arm_obj)
                        else remap.get(o.get("vtmb_phy_solid")))
        if k is not None:
            o["vtmb_phy_solid"] = k
            if is_of_other_import(o, arm_obj):
                o[blender_import.IMPORT] = arm_obj[blender_import.IMPORT]
        elif "vtmb_phy_solid" in o:
            del o["vtmb_phy_solid"]
            if hull_bone(o) not in (None, *arm_obj.data.bones.keys()):
                dropped.append(o)
        if k is not None and k < len(solids) and (
                o.name in stamped or not o.get("vtmb_phy_name")):
            o["vtmb_phy_name"] = solids[k].get("name", "")
        o.pop("vtmb_phy_replaces", None)
        for key in JOINT_KEYS if k in joints else ():
            if key in joints[k] and (o.name in stamped or o.get("vtmb_phy_" + key) is None):
                o["vtmb_phy_" + key] = float(joints[k][key])
    return dropped


def phy_left_out(arm_obj, source, dest, content):
    """What an answer that leaves every hull out of the export left: {"left_out": how many
    hull objects the scene has, "stale": the `.phy` the engine still loads or None}."""
    stale = phy_path(dest)
    if not os.path.isfile(stale):
        stale = donor_phy(source, content)[0] if same_file(source, dest) else None
    return {"left_out": len(hull_objects(arm_obj)), "stale": stale}


def phy_report(source, dest, removed, renamed, geometry_moved, rewrite=None, content=None):
    """What the `.phy` the engine will load for `dest` no longer describes, or None when
    there is nothing to say.

    `rewrite` is `rewrite_phy`'s result. Once it is written, the renames are its to report:
    a swap of two names leaves each old name cited in the file, now for the other bone. With
    nothing beside `dest`, the donor's `.phy` out of a pack is the one in force."""
    done = rewrite is not None and rewrite["error"] is None
    extra = {"rewritten": rewrite["renamed"] if done else [],
             "dropped": rewrite["dropped"] if done else [],
             "hull_bones": rewrite.get("hull_bones", {}) if done else {},
             "moved": rewrite["moved"] if done else [],
             "joined": rewrite["joined"] if done else None,
             "added": rewrite["added"] if done else [],
             "placed": rewrite.get("placed", {}) if done else {},
             "rebuilt": rewrite["rebuilt"] if done else [],
             "edited": rewrite["edited"] if done else [],
             "collision": rewrite.get("collision") if done else None,
             "copied": rewrite["copied"] if done else None,
             "built": rewrite.get("built") if done else None,
             "tagged": rewrite.get("tagged", 0) if done else 0,
             "error": rewrite["error"] if rewrite is not None else None}
    if done:
        renamed = []
    old_names = [g["name"] for g in removed or ()] + [a for a, _ in renamed or ()]
    cited = phy_bone_names(dest, old_names)
    if cited is None and same_file(source, dest):
        _where, data = donor_phy(source, content)
        if data is not None:
            cited = phy_bone_names(dest, old_names, data)
    if cited is None:
        if extra["error"]:
            return dict({"file": os.path.basename(phy_path(dest)), "removed": [],
                         "renamed": [], "geometry": geometry_moved}, **extra)
        return None
    gone = sorted(g["name"] for g in removed or () if g["name"] in cited)
    moved = sorted((a, b) for a, b in renamed or () if a in cited)
    if not (gone or moved or geometry_moved or extra["rewritten"] or extra["dropped"]
            or extra["moved"] or extra["added"] or extra["rebuilt"] or extra["edited"]
            or extra["collision"] or extra["copied"] or extra["built"] or extra["error"]):
        return None
    return dict({"file": os.path.basename(phy_path(dest)), "removed": gone, "renamed": moved,
                 "geometry": geometry_moved}, **extra)


def revise_vtx(source, dest, data, revised, flavours=("dx80",), drop=None,
               meshes_to_redeal=None):
    """Rewrite the .vtx for a model whose geometry moved, whose flex records name a vertex
    the donor draws unmorphed (`unflexed_records`), or whose meshes `meshes_to_redeal` names,
    and return what each cost.

    The donor's own file supplies every strip group the edit did not touch, so a change to
    one mesh leaves the others byte for byte as the compiler emitted them. Each flavour is
    revised from its own donor: the two files cap bones per triangle at 9 and at 2, so
    they do not share a strip-group partition and neither can be derived from the other.

    LOD 0 alone is revised. The lower LODs are left as read, naming vertices by the donor's
    numbering, and `cut_vtx_lods` drops them right after.

    A flavour asked for but absent beside the source is skipped. A donor with no
    `.dx80.vtx` at all gets none written, and the export says so.
    """
    written = mdl_mod.Mdl("<written>", data=data)
    out = []
    for flavour in flavours:
        src = donor_vtx(source, flavour)
        if not os.path.exists(src):
            continue
        blob, st = vtxr_mod.revise(written, src, revised, lod0_only=True, drop=drop,
                                   meshes_to_redeal=meshes_to_redeal)
        path = vtx_path(dest, flavour)
        _keep_unwritten(path, blob)
        st["path"] = path
        st["bytes"] = len(blob)
        st["flavour"] = flavour
        out.append(st)
    return out


def unflexed_records(source, data, flavours=("dx80",), drop=None):
    """Whether a flex record of the model as written names a vertex that the donor's `.vtx`
    draws in a strip group the engine does not morph, in any flavour asked for."""
    written = None
    for flavour in flavours:
        src = donor_vtx(source, flavour)
        if not os.path.exists(src):
            continue
        if written is None:
            written = mdl_mod.Mdl("<written>", data=data)
        if vtxr_mod.unflexed_meshes(written, src, drop):
            return True
    return False


def _export_actions(context, arm_obj, source, dest, actions, scale=1.0,
                   frame_start=None, frame_end=None, fps=None, root_motion_in_keys=True,
                   root_motion="keep", mesh_fields=(), verify=True, add=(), drop="",
                   model_name="", hull=None, cdtexture=None, includes=None,
                   write_flexes=False,
                   write_cloth=True, vtx_flavours=("dx80",), placed=None,
                   before_write=None, content=None, mismatched_vtx="stop",
                   mismatched_dx7="stop", missing_vtx="keep"):
    """Author `source` again with `actions`, an {animation index: action} map, applied.

    `add` is actions appended as new animations rather than replacing one, each with a
    sequence of the same name -- the engine reaches an animation only through a sequence,
    so one with none is dead weight. Appending renumbers nothing, every stored index
    pointing below the insertion point, and `emit` requantises the animations already in
    the file when the new pose widens the file-wide `mstudiobone_t` scales.

    `root_motion` is one of the four writes forced on every action, or `per_action`, which
    reads each action's own stamp -- see `root_motion_mode`.

    `drop` is one animation of the file, by name, to remove. It is taken last, so every
    index above is one the caller stated against the file as it was; removing it takes the
    sequences it leaves with nothing to play, which is why the caller has to restamp
    `arm_obj["vtmb_sequences"]` from what came back.

    The file is always rebuilt from its own decoded records -- every count from a `len()`,
    every offset from where its target landed -- so an empty map is meaningful and re-emits
    the model unchanged rather than copying it.

    The skeleton, the material names and the sequence table come from the scene too, and
    unconditionally: each is compared against what the file already says and written only
    where it differs.

    `placed` is {object name: the 4x4 `placed` baked into it}, which turns the donor's
    tangents with the object rather than recomputing every one.

    `mesh_fields` says which per-vertex fields a model that still has the file's own
    triangles takes from the scene. It does not decide whether the geometry is read: a
    changed triangle set rebuilds the model from the scene whatever it says, triangles
    living in the .vtx alone and no field naming one. A rebuild writes the scene's
    positions and skinning as well, an original keeping what was imported only for the
    fields `mesh_fields` leaves out.

    `includes` is the chained models to write. None writes the armature's Animation chain into
    its own file or a copy of it, and keeps the chain of another model's file.

    `before_write(d, added)` runs on the finished model before the `.vtx` or the `.mdl` is
    written, so a caller that refuses over what the edit produced leaves nothing on disk.
    `added` is the material names the export added, the list the `.vmt` writer reads.

    `content` is a `blender_import.Content` over the donor's roots, where `donor_phy` looks
    for a `.phy` that is not beside it.

    `mismatched_vtx` says what the export does when the `.dx80.vtx` beside the source has
    another checksum than the .mdl's: "stop" takes the answer `ask` finds for
    "mismatched_vtx", and with none refuses before anything is written. "rewrite"
    rebuilds every model from the scene and writes every flavour that sat beside the source
    from nothing, a model with no scene mesh written with no mesh; it refuses when no model
    has one. "animations_only" writes the armature's bones and the animations and nothing
    else of the scene, and copies every `.vtx` and the `.phy` as they are, so the game still
    draws no geometry for the model.

    `missing_vtx` says what it does when no `.dx80.vtx` of the source is found beside it, on
    a content root or in a pack: "keep" writes the .mdl with no .vtx and reports it, "rewrite"
    rebuilds every model as "rewrite" above does, and "ask" takes the answer for "missing_vtx"
    as "stop" does.

    `mismatched_dx7` does the same for a `.dx7_2bone.vtx` with another checksum beside a
    `.dx80.vtx` that is the model's own: "stop", asking under "mismatched_dx7", "remake" from
    the `.dx80.vtx` written, or "keep" it as it is.

    A `.vtx` with the right checksum that still cannot belong to the .mdl (`vtx_faults`) has no
    parameter: `ask_about_vtx_faults` asks, and with no answer nothing is written.
    """
    from . import blender_scratch as scratch_mod
    if mismatched_vtx not in ("stop", "rewrite", "animations_only"):
        raise ValueError("mismatched_vtx=%r" % (mismatched_vtx,))
    if mismatched_dx7 not in ("stop", "remake", "keep"):
        raise ValueError("mismatched_dx7=%r" % (mismatched_dx7,))
    if missing_vtx not in ("keep", "rewrite", "ask"):
        raise ValueError("missing_vtx=%r" % (missing_vtx,))
    m = read_donor(source, arm_obj)
    find_donor_vtx(source, content)
    mismatched = mismatched_vtx_files(source)
    foreign = mismatched if any(f == "dx80" for f, *_r in mismatched) else []
    faults = vtx_faults(m, source, mismatched)
    dx7 = ([] if foreign or "dx80" in faults
           else [r for r in mismatched if r[0] == "dx7_2bone"])
    missing = not os.path.exists(donor_vtx(source))
    if foreign and mismatched_vtx == "stop":
        mismatched_vtx = ask(
            "mismatched_vtx", None, mismatched_vtx_text(foreign, source),
            ([REWRITE_VTX_CHOICE] if meshed_models(m, source) else []) + [ANIMATIONS_ONLY_CHOICE])
    if dx7 and mismatched_dx7 == "stop":
        mismatched_dx7 = ask("mismatched_dx7", None, mismatched_dx7_text(dx7, source),
                             ([] if missing else [REMAKE_DX7_CHOICE]) + [KEEP_DX7_CHOICE])
    if missing and missing_vtx == "ask":
        missing_vtx = ask(
            "missing_vtx", None, missing_vtx_text(source),
            ([REWRITE_VTX_CHOICE] if meshed_models(m, source) else []) + [NO_VTX_CHOICE])
    rewrite = ((bool(foreign) and mismatched_vtx == "rewrite")
               or (missing and missing_vtx == "rewrite"))
    if rewrite and not meshed_models(m, source):
        if missing:
            missing_vtx = ask("new_vtx_without_scene_mesh", None,
                              unmeshed_text(source, missing=True), [NO_VTX_CHOICE])
        else:
            mismatched_vtx = ask("new_vtx_without_scene_mesh", None, unmeshed_text(source),
                                 [ANIMATIONS_ONLY_CHOICE])
        rewrite = False
    fault_answer = None if foreign or rewrite else ask_about_vtx_faults(
        m, source, faults, missing)
    rewrite = rewrite or fault_answer == "rewrite"
    anim_only = (bool(foreign) and mismatched_vtx == "animations_only"
                 or fault_answer == "animations_only")
    if anim_only:
        mesh_fields, write_flexes, write_cloth = (), False, False
        model_name, hull, cdtexture, includes = "", None, None, None
    if dx7 and mismatched_dx7 == "remake" and missing:
        mismatched_dx7 = ask(
            "dx7_remake_without_dx80", None,
            "%s: no .dx80.vtx was found beside it to remake the .dx7_2bone.vtx from"
            % os.path.basename(source), [KEEP_DX7_CHOICE])
    if verify:
        bad = verify_writer(bytes(m.d), source)
        if bad:
            raise SceneRefused("the writer does not reproduce %s, so nothing was written: %s"
                               % (os.path.basename(source), listed(bad, "; ")))
    old = old_imports(m, source, arm_obj)
    if old:
        raise build_mod.Refused(_old_import_text(old))
    stale, numbers, answer, unpaired = stale_stamps(m, source), {}, None, set()
    if is_other_than_written(m, source, arm_obj):
        numbers = numbers_by_name(m, source, arm_obj, content)
    if stale or numbers is None or any(o.get(key, -1) != n for (o, key), n in numbers.items()):
        answer = ask_about_stale_stamps(m, source, arm_obj, stale, numbers, rewrite)
    if answer == "without_donor":
        raise ExportWithoutDonor("the answer is to export without a donor")
    if answer == "by_name":
        renumber_by_name(m, source, arm_obj, numbers)
    elif answer == "keep":
        names = {n for n, _why in stale}
        if not arm_obj.get(WRITTEN_ANEW_KEY):
            unpaired = models_without_object(m, source)
            for (obj, key), n in solids_by_name(source, arm_obj, content).items():
                obj[key] = n
        _ignored_stale_objects.update(o.as_pointer() for o in mesh_objects(m, source).values()
                                      if o.name in names)
    stray = stray_accessories(arm_obj)
    kept_stray_empties, accessories_written, volumes_written = [], {}, ()
    volume_models_deleted, volume_centres = (), None
    keepable = {k for k, _n in stray} <= {"attachment", "hitbox", "hitbox set"}
    if stray and ask("stray_accessories", None, stray_text(stray),
                     ([("keep", "Keep the file's records",
                        "Each empty named is written as the file has it, as if it were still "
                        "under the armature, and one the scene added is left out")]
                      if keepable else [])
                     + [LEAVE_STRAY_OBJECTS_CHOICE]) == "keep":
        # An older import stamped none of them with its id, so one whose record this
        # armature's own empties still hold belongs to another armature.
        own = {_record_ordinal(o) for o in arm_obj.children_recursive} | {None}
        kept_stray_empties = [o for o in (bpy.data.objects[n] for _k, n in stray)
                              if _record_ordinal(o) not in own]
    # Before anything is read off the scene: Shift+D copies the stamps, so two objects can
    # claim one model and the file has one mesh per model to put them in. A copy the export
    # can tell apart is dropped and reported; one it cannot asks which to write, since
    # taking either discards the other's edits whole.
    pick_model_claimants(m, source)
    dup_models, dup_clash = duplicate_models(m, source)
    if dup_clash:
        raise build_mod.Refused(_shared_model_text(*dup_clash[0]))
    ownerless = ownerless_models(m)
    if ownerless and not anim_only and (rewrite or blanks_here(arm_obj, m)):
        ask("mesh_under_no_armature", None, stray_text([("mesh", n) for n in ownerless]),
            [LEAVE_STRAY_OBJECTS_CHOICE])
    faceless_emptied, kept_models = ((set(), set()) if anim_only else
                                     ask_about_faceless_meshes(
                                         m, source, rewrite or blanks_here(arm_obj, m)))
    if not rewrite:
        kept_models |= ignored_stale_models(m, source) | unpaired
    # Before `bone_map` raises on an unresolvable one, and before the appends make each copy
    # a bone of the file in its own right.
    dup_bones = duplicate_bones(m, arm_obj)
    anew = new_model_objects(m, source, arm_obj)
    new_objs, already_written = ([], ()) if anim_only else ask_about_models_written_anew(
        m, arm_obj, anew,
        [] if rewrite else [o for o in arm_obj.children_recursive
                            if o.as_pointer() in _ignored_stale_objects])
    # One of `anew` is appended or was asked about, so only the others are left out in silence.
    dup_models = [x for x in dup_models if x[0] not in {o.name for o in anew}]
    picked = {o["vtmb_index"]: o for o in bpy.data.objects
              if o.as_pointer() in picked_model_objects}
    copies_of_picked = {}
    for name, _label in dup_models:
        obj = bpy.data.objects[name]
        got = picked.get(obj["vtmb_index"])
        if got is not None:
            copies_of_picked[name] = got.name, _scene_mesh(got) == _scene_mesh(obj)
    kept_models |= set(already_written)
    if not anim_only:
        models = {o: m.bodyparts[bi].models[mi].name
                  for (bi, mi), o in mesh_objects(m, source).items()}
        models.update((o, str(o.get("vtmb_model") or o.name + ".smd")) for o in new_objs)
        attach_joined_eyes(arm_obj, models, {
            mo.name: len(mo.eyeballs) for bp in m.bodyparts for mo in bp.models})
    eye_models = resolve_eyeball_models(m, arm_obj, new_objs, source)
    # Before the first reader: `read_poses` and `read_bones` both walk the FILE's bone list
    # and refuse by name on one the armature does not have, so a bone deleted in Blender has
    # to leave the description here or it never reaches the writer.
    d = build_mod.from_bytes(bytes(m.d))
    donor_pose = {b.name: b.posetobone for b in m.bones}
    removed, deleted_bones_kept = drop_missing_bones(d, m, arm_obj)
    if removed or deleted_bones_kept:
        m = _EditedBones(m, d, deleted_bones_kept, *deleted_bone_names(
            m, arm_obj, [x["name"] for x in removed] + deleted_bones_kept))
    # After the removal and before the rename: an index is stated against the bone list
    # that will be written, and a bone added here has no stash, so its file name is its
    # Blender name and `renamed_bones` has nothing to say about it.
    added_bones = add_surplus_bones(d, m, arm_obj, scale)
    if added_bones:
        m = _EditedBones(m, d, added_names={x["name_in_file"]: x["name"] for x in added_bones})
    # After the removal, so an index is stated against the bone list that will be written.
    # `m.bones` keeps the file's own names, which is what every reader here resolves
    # through `bone_map`, so renaming the record does not move the scene out from under it.
    renamed = renamed_bones(m, arm_obj)
    for k, name in renamed.items():
        d.bones[k].name = name
    # Every bone, renamed or not: a `.phy` name follows the first bone it matches.
    bone_pairs = [(b.name, d.bones[k].name) for k, b in enumerate(m.bones)]
    added_at = {x["index"] for x in added_bones}
    renamed = [(m.bones[k].name, name) for k, name in sorted(renamed.items())
               if k not in added_at]

    # Both names are `char name[128]` inline, so writing either moves nothing.
    remodelled = {} if anim_only else renamed_models(m, source)
    models_named_anew = []
    for (bi, mi), name in sorted(remodelled.items()):
        written = _model_name_within_field(name, m.bodyparts[bi].models[mi].name)
        build_mod.set_model_name(d, bi, mi, written)
        if written != m.bodyparts[bi].models[mi].name:
            models_named_anew.append((written, (bi, mi)))
    # A bodypart's name is a string-table offset, and `mdl_build.emit` lays the table out.
    rebodied = {} if anim_only else renamed_bodyparts(m, source)
    for bi, name in sorted(rebodied.items()):
        d.bodyparts[bi].name = name
    if model_name and model_name != d.name:
        d.name = model_name
    else:
        model_name = ""
    # @180/@192 is the .qc's $bbox, which Mod_GetBounds starts from and +0x1c/+0x28 only
    # widen. GetRenderBounds reads that sequence box alone, so a zero one draws only while
    # the entity origin is on screen, and costs the collision radius vampire.dll takes off
    # the same floats. Neither follows a mesh edit: a donor keeps the boxes it shipped, which
    # after a geometry change describe where the vertices used to be.
    if hull is not None:
        struct.pack_into("<3f", d.hdr, 180, *hull[0])
        struct.pack_into("<3f", d.hdr, 192, *hull[1])
        d.refit_boxes = True
    # Compared as the f32 bytes, so an unedited stamp writes nothing. A typed hull moves no
    # vertex and leaves the sequence boxes alone; Fit hull, when ticked, wins over it.
    typed = {} if anim_only else header_vectors(arm_obj, scale)
    header = {}
    for off, v in sorted(typed.items()):
        if hull is not None and off != mdl_mod.HDR_EYEPOSITION:
            continue
        if struct.pack("<3f", *v) != bytes(d.hdr[off:off + 12]):
            struct.pack_into("<3f", d.hdr, off, *v)
            header[off] = v
    surfaceprop = None if anim_only else arm_obj.get("vtmb_surfaceprop")
    if surfaceprop is not None and surfaceprop != (d.surfaceprop or ""):
        surfaceprop = build_mod.set_surfaceprop(d, surfaceprop)
    else:
        surfaceprop = None
    typed_hull = hull is None and bool({mdl_mod.HDR_HULL_MIN, mdl_mod.HDR_HULL_MAX} & set(header))
    if typed_hull:
        hull = (struct.unpack_from("<3f", d.hdr, mdl_mod.HDR_HULL_MIN),
                struct.unpack_from("<3f", d.hdr, mdl_mod.HDR_HULL_MAX))

    # Compared normalised and written only where the lists differ, because normalising is
    # not free: separators and repeats fold on 106 of 4445 models, which resolve the same
    # either way but would lose the file's own spelling if this rewrote them anyway.
    cdtex = None
    if cdtexture is not None:
        want = paths_mod.cdtexture_list(cdtexture)
        if paths_mod.engine_paths(want) != paths_mod.engine_paths(d.cdtextures):
            cdtex = (list(d.cdtextures), build_mod.set_cdtextures(d, want))
    chain, chain_left_out, chain_lost, is_chain_taken = None, None, [], False
    if not anim_only:
        want, file_chain = includes, [r.name for r in d.includes]
        if want is None:
            want = chain_to_write(arm_obj, m)
            if want is not None and not is_own_file_or_copy(m, arm_obj):
                want, chain_left_out = None, want
        if want is not None and not paths_mod.is_same_chain(want, file_chain):
            known = {p.lower() for p in paths_mod.engine_paths(
                [*want, *arm_obj.get(FILE_CHAIN, file_chain)])}
            if is_own_file_or_copy(m, arm_obj):
                chain_lost = [p for p in paths_mod.engine_paths(file_chain)
                              if p.lower() not in known]
            chain = (file_chain, build_mod.set_includes(d, want))
        if chain_left_out and paths_mod.is_same_chain(chain_left_out, file_chain):
            chain_left_out = None

    blind_bones = []
    rests = read_bones(m, arm_obj, scale, blind_bones)
    posed = _ReparentedBones(m, {k: v[3] for k, v in rests.items() if v[3] is not None})
    edits, wrote, pending, unfitted, unkeepable, spans = {}, [], [], [], [], {}
    with ActionSampler(context, arm_obj) as sampler:
        for index, action in sorted(actions.items()):
            mode = root_motion_mode(action, root_motion)
            if mode is None or not sampler.assign(action):
                continue
            anim = m.anims[index]
            first, last = action_frames(action)
            a = first if frame_start is None else frame_start
            b = last if frame_end is None else frame_end
            frames = list(range(a, b + 1))
            if not frames:
                raise SceneRefused("%s: empty frame range" % action.name)

            poses, movements = replacing_poses(context, arm_obj, posed, frames, scale, anim,
                                               action, mode, sampler, root_motion_in_keys)
            if poses is None:
                continue
            if mode == "extract" and lost_travel(action, movements):
                unfitted.append(action.name)
            edits[index] = {"poses": poses, "movements": movements,
                            "fps": fps if fps else stored_rate(action),
                            "flags": action.get("vtmb_flags"), "is_edited": is_edited(action)}
            spans[index] = (a, b)
            wrote.append((index, anim.name, action.name, len(frames),
                          len(anim.movements if movements is None else movements)))

        for action in add:
            # No donor animation behind this one, so there is no root motion to take back
            # out and nothing for "keep" to keep: an appended animation either has the
            # blocks fitted here or has none.
            mode = root_motion_mode(action, root_motion, donor=False, default="extract")
            if mode is None or not sampler.assign(action):
                continue
            first, last = action_frames(action)
            a = first if frame_start is None else frame_start
            b = last if frame_end is None else frame_end
            frames = list(range(a, b + 1))
            if not frames:
                raise SceneRefused("%s: empty frame range" % action.name)
            poses = read_poses(context, arm_obj, posed, frames, scale,
                               object_motion=sampler.object_motion)
            if poses is None:
                continue
            movements = ()
            if mode == "extract":
                movements, poses = write_mod.extract_root_motion(posed, poses)
                if lost_travel(action, movements):
                    unfitted.append(action.name)
            elif mode == "in_place":
                _mv, poses = write_mod.extract_root_motion(posed, poses)
            elif mode == "keep" and action.get("vtmb_movements"):
                # Only a forced "keep" reaches this: a stamped one became "extract" above.
                unkeepable.append(action.name)
            pending.append((action, poses, tuple(movements), len(frames), (a, b)))

    d = build_mod.apply_anims(d, edits, source)
    texts_in_file = texts_of_file(d)

    scene = {"bones": 0, "materials": 0, "sequences": 0, "springs": 0,
             "spring_ends": 0, "spring_switched": 0, "spring_unclaimed": [],
             "spring_added": [], "spring_removed": [], "spring_stamps": {},
             "spring_gone": [], "spring_over_mask": 0,
             "stale": 0,
             "accessories": 0, "hitboxsets": 0,
             "rebased": 0, "requantised": [], "root_turned": [], "reparented": [],
             "renamed_materials": [], "added_materials": [], "eye_record_materials": [],
             "skin_families": 0,
             "slots_moved": 0, "slots_gone": [], "names_maybe_renamed": set(),
             "renamed_anims": [], "names_by_renamed_index": {},
             "seqlist": {},
             "dup_models": dup_models, "copies_of_picked": copies_of_picked,
             "dup_bones": dup_bones,
             "blind_bones": blind_bones}
    if rests:
        # Translation decodes additively over the record's own `pos`, so a bind that only
        # moved carries every animation with it for nothing. A bind that TURNED does not:
        # a rotation channel is `int16 * rotscale` with no bind base at all, so an
        # animation nobody re-exported would keep pointing where the old bind put it.
        # Those are re-encoded here and not left for a later export -- one file answering
        # the same edit two ways, the re-exported animations following the bone and the
        # carried ones not, is the defect and an option would be a second way to produce it.
        scene["reparented"] = [(m.bones[k].name,
                                m.bones[v[3]].name if v[3] >= 0 else "nothing")
                               for k, v in sorted(rests.items()) if v[3] is not None]
        rebase = build_mod.set_bone_poses(d, rests)
        # The scene's flags can be older than a hitbox or attachment the file has, and a new
        # parent can lack its child's. 4 shipped models lack a box's, so only on a change.
        if any(parent is not None or flags not in (None, m.bones[k].flags)
               for k, (_pos, _quat, flags, parent) in rests.items()):
            build_mod.mark_bones_used(d)
        scene["bones"] = len(rests)
        scene["rests_changed"] = [d.bones[k].name for k in rebase["moved"]]
        scene["rebased"] = rebase["anims"]
        scene["requantised"] = rebase["widened"]
        scene["root_turned"] = [d.bones[k].name for k in rebase["root_turned"]]
    # The table before the renames, so a slot showing a record a cell added reads through
    # the row that names it.
    family = None
    if anim_only:
        face = {"eye_gone": {}, "eye_at": {}, "eyes_added_at": {}, "materials": [],
                "eye_meshes_from_file": {}}
        eye_names = []
        scene.update({"spring_end_renamed": [], "cloth_volumes": 0, "cloth_volumes_unread": 0,
                      "cloth_two_bone": [], "face": 0, "eyes_added": [], "mouth_added": False,
                      "mouth_removed": False, "eye_meshes": 0, "eye_radius_keys": [],
                      "eye_lid_targets": [], "eye_empties": [], "eye_records": [],
                      "eyes_removed": [], "flex": (0, 0, 0)})
    else:
        if len(skin_table(arm_obj)[0]) > 1:
            sync_skin_table(arm_obj, armature_meshes(context.scene, arm_obj), bpy.data.materials)
        family = skin_family(m, arm_obj)
        resolved_skin = (resolve_skin_table(d, arm_obj)
                         if skin_edited(arm_obj) and family is not None else None)
        if resolved_skin is not None:
            d.skin, added = resolved_skin
            scene["skin_families"] = len(d.skin)
            scene["added_materials"] += added
            named, scene["slots_moved"], scene["slots_gone"] = read_materials(
                m, source, family, rows=d.skin)
            named.update(skin_renames(d, arm_obj, set(named), is_own_copy(m)))
        elif skin_edited(arm_obj) or family is None:
            # The slots show a row of the armature's table. Read through the file's table,
            # their names would rename other records.
            named, scene["slots_moved"], scene["slots_gone"] = {}, 0, []
        else:
            named, scene["slots_moved"], scene["slots_gone"] = read_materials(
                m, source, family)
            named.update(skin_renames(d, arm_obj, set(named), is_own_copy(m)))
        if scene["slots_gone"]:
            scene["names_maybe_renamed"] = names_maybe_renamed(m, source)
        for ref, name in sorted(named.items()):
            if 0 <= ref < len(d.textures) and d.textures[ref].name != name:
                scene["renamed_materials"].append((d.textures[ref].name, name))
                d.textures[ref].name = name
                scene["materials"] += 1
        sp = apply_springbones(d, m, arm_obj)
        scene["springs"] = sp["changed"]
        for key in ("ends", "switched", "unclaimed", "added", "removed", "stamps",
                    "gone", "over_mask", "end_renamed"):
            scene["spring_" + key] = sp[key]
        scene["accessories"] = apply_accessories(d, m, arm_obj, scale, kept_stray_empties,
                                                 accessories_written)
        # Deleting every box empty writes numhitboxsets 0, which nothing else would say.
        scene["hitboxsets"] = len(d.hitboxsets)
        if arm_obj.get("vtmb_eyeballs"):
            kept_models |= kept_models_missing_an_eye(
                d, m, arm_obj, source, mesh_fields, write_cloth, placed,
                kept_models | faceless_emptied, eye_models, write_flexes)
        face = apply_face(d, m, arm_obj, scale, source, eye_models, kept_models,
                          has_file_triangles=not (rewrite or missing))
        scene["face"] = face["changed"]
        scene["eyes_added"] = face["eyes_added"]
        scene["eyes_added_to_kept"] = face["eyes_added_to_kept"]
        scene["mouth_added"] = face["mouth_added"]
        scene["mouth_removed"] = face["mouth_removed"]
        scene["eye_meshes"] = face["eye_meshes"]
        scene["eye_radius_keys"] = face["radius_keys"]
        scene["eye_lid_targets"] = face["lid_targets"]
        scene["eye_empties"] = face["eye_empties"]
        scene["eye_records"] = face["eye_records"]
        scene["eye_records_answered"] = face["eye_records_answered"]
        scene["eyes_removed"] = face["eyes_removed"]
        # After the mesh pass above rather than beside it: an eyeball is the one thing that
        # names a material the meshes do not, and the `.vmt` and `.tth` writers read this list.
        eye_names = list(face["materials"])
        for name in face["materials"]:
            if name not in scene["added_materials"]:
                scene["added_materials"].append(name)
        num_flexes = len(d.flexcontrollers), len(d.flexrules)
        scene["flex"] = apply_flex(d, m, arm_obj)
        if any(num_flexes) and not d.flexcontrollers and not d.flexrules:
            scene["flexes_removed"] = num_flexes
    # Before the append, not after: apply_sequences refuses outright when the armature's
    # stash and the file disagree on how many sequences there are.
    was_names, anim_names = stamped_anim_names(m), imported_anim_names(m)
    is_copy = was_names is not None
    imported_names = {id(r): n for r, n in zip(d.anims, was_names if is_copy else anim_names)}
    # Collected here and applied at the end: `apply_sequences` resolves every blend cell of
    # the stash by animation NAME, so renaming first makes it refuse the file it is about
    # to write. The records are held by object rather than by index because a drop below
    # renumbers the list.
    slots = added_slots(m)
    renames = renamed_anims(anim_names, source, arm_obj, slots)
    scene["anim_names"], scene["is_donor_a_copy"] = anim_names, is_copy
    pending_renames = [(d.anims[i], i, n) for i, n in sorted(renames.items())]
    donor_anims = list(d.anims)
    played_by = sequence_actions(anim_names, source, arm_obj, actions, slots)
    matched = match_indices(anim_names, source, arm_obj, slots)[0]
    # Replace put these over another action's animation, whose sequences keep their Activity.
    over = {i: matched.get(i) for i, act in (actions or {}).items()
            if matched.get(i) != act and slot_in_donor(m, act) not in (None, i)}
    of_added = {id(d.anims[i]): act for i, act in
                (match_actions(m, source, arm_obj)[0] if is_copy else {}).items()}

    added, added_recs, new_actions = [], [], {}
    renumbered = {act.name: i for act, i in (slots or {}).items()}
    # The name an export in place gave it, by which the stash of that file's sequences has it.
    renumbered.update({act["vtmb_anim_name"]: i for act, i in (slots or {}).items()
                       if act.get("vtmb_anim_name")})
    added_names = appended_names(anim_names, [p[0] for p in pending])
    for action, poses, movements, nframes, span in pending:
        rate = float(fps or stored_rate(action) or scene_rate(context.scene))
        i = build_mod.add_animation(d, added_names[action], poses, rate,
                                    int(action.get("vtmb_flags") or 0), movements)
        added.append((i, added_names[action], nframes, len(movements)))
        added_recs.append(d.anims[i])
        new_actions[i] = of_added[id(d.anims[i])] = action
        spans[i] = span
        if added_names[action] != action.name:
            renumbered[action.name] = i
        if is_copy and action.get("vtmb_anim_name"):
            renumbered[action["vtmb_anim_name"]] = i
    scene["sequences"], scene["blends_out_of_range"], scene["seqlist"] = apply_sequences(
        d, m, arm_obj, anim_names + [r.name for r in d.anims[len(anim_names):]],
        {**played_by, **new_actions}, spans, renumbered,
        {i: act for i, act in {**played_by, **new_actions, **over}.items() if act is not None})
    cited = _cited_counts(d)
    unplayed = [i for i, act in new_actions.items()
                if i not in cited and not has_sequence_removed(arm_obj, act)]
    scene["seqlist"]["orphans"] += [added_names[act] for i, act in new_actions.items()
                                    if i not in cited and i not in unplayed]
    src_of = scene["seqlist"].pop("src_of")
    for i in unplayed:
        action = new_actions[i]
        label = added_names[action]
        if any(r.name == label for r in d.seqs):
            label = action.name
        k = build_mod.add_sequence(d, label, i, str(action.get("vtmb_activity") or ""),
                                   int(action.get("vtmb_seq_flags") or 0))
        if src_of is not None:
            src_of.append((d.seqs[k], src_of_new_sequence(arm_obj, action)))
    scene["seqlist"]["appended"] = len(unplayed)
    # The removals were counted before the added sequences were there.
    cited = _cited_counts(d)
    not_played = {r.name for i, r in enumerate(d.anims) if i not in cited}
    scene["seqlist"]["orphans"] = [
        name for name in scene["seqlist"]["orphans"] if name in not_played]

    dropped = {"anim": "", "seqs": []}
    if drop:
        names = [r.name for r in d.anims]
        if drop not in names:
            raise SceneRefused("%s has no animation %r to remove"
                               % (os.path.basename(source), drop))
        stop = build_mod.animation_removal_stop(d, names.index(drop))
        if stop is not None:
            ask("removed_animation_in_blend", drop, stop,
                [("keep", "Keep the animation",
                  "%r stays in the file, and the rest is written as the scene has it" % drop)])
        else:
            seqs, _left = build_mod.remove_animation(d, names.index(drop))
            dropped = {"anim": drop, "seqs": seqs}

    # Last, so `drop` resolves against the name the file still carried and every blend cell
    # has already been written as an index. A renamed animation the same export dropped is
    # simply gone.
    live = {id(r) for r in d.anims}
    for rec, name in zip(donor_anims, anim_names):
        rec.name = name
    for rec, _i, now in pending_renames:
        if id(rec) not in live:
            continue
        build_mod.rename_animation(d, d.anims.index(rec), now)
    # None where the scene's list was not written.
    scene["seqlist"]["srcs"] = None if src_of is None else [
        next((src for rec, src in src_of if rec is r), "") for r in d.seqs]
    imported_names = [imported_names.get(id(r), "") for r in d.anims]
    of_added = {i: of_added[id(r)] for i, r in enumerate(d.anims) if id(r) in of_added}

    # Before the geometry, so a rebuilt model regenerates no cloth the scene removed.
    cloth_removed = remove_cloth(d, m, source) if write_cloth else []
    mesh = {"fields": tuple(mesh_fields), "verts": 0, "models": 0,
            "missing": [], "unsupported": [], "normals": 0, "rebuilt": [], "in_place": [],
            "unskinned": 0, "renumbered": 0, "crowded": [], "blind_normals": 0,
            "rebuilt_uvs": 0, "rebuilt_added": 0, "added_in_scene": 0, "rebuilt_deleted": 0,
            "blanked": [],
            "flex_dropped": 0, "flex_emptied": 0, "uv_spare": [], "tangents": 0,
            "cloth_rebuilt": [], "cloth_renumbered": [], "cloth_carried": [],
            "cloth_promoted": [], "cloth_rigid": [], "left_out_on_rebuild": [],
            "flexes": 0, "flex_records": 0, "flex_skipped": 0, "flex_refused": [],
            "flex_carried": [], "flex_gone": [], "flex_unkeyed": [], "flex_written": [],
            "unsure_flexes": [],
            "flex_recomputed": [],
            "stray_groups": [], "stray_text": [], "bound_to_neighbours": 0,
            "dequantised": [], "rebased": [], "unstamped": [],
            "unmeshed": [], "new_meshes": [], "flex_copies": [],
            "left_out_meshes": [], "edits_left_out": [], "turned_normals": [],
            "normals_past_limit": [], "turned_with_mesh": [], "other_normals": [],
            "placed_as_in_file": []}
    revised, meshes_to_redeal = {}, set()
    placed = placed or {}
    scene_objs = mesh_objects(m, source)
    place_of = {(bi, mi): p for (bi, mi), o in scene_objs.items()
                for p in [_move_since_file(o, placed.get(o.name), m,
                                           m.bodyparts[bi].models[mi])]
                if p is not None}
    # Only with Positions ticked: without it the file keeps its old placement, box and all.
    boxes = {k: b for k, p in place_of.items() if "positions" in mesh_fields
             for b in [rebased_box(m.bodyparts[k[0]].models[k[1]], p)] if b is not None}
    held_of = {} if "positions" in mesh_fields else {
        k: None if p == placed.get(scene_objs[k].name) else list(scene_objs[k][PLACEMENT_KEY])
        for k, p in place_of.items()}
    # Whatever the four checkboxes say. Triangles live in the .vtx alone, so a face
    # added, deleted or re-wound moves no .mdl byte and no checkbox names one -- and a
    # mesh the scene changed is rebuilt from the scene rather than from the file, which
    # is what leaves the written model independent of the donor's own geometry.
    blanks = () if anim_only else blanks_here(arm_obj, m)
    # Under "rewrite" a model the scene has no mesh of leaves the file as a deleted one
    # does: its triangles were in another model's .vtx, so nothing of it can be drawn.
    blank, past_limit = [] if blanks or rewrite else None, {}
    cells, rebuild, mesh["missing"], mesh["unsupported"], mesh["normals"], \
        mesh["crowded"], mesh["blind_normals"], mesh["uv_spare"], donor_faces, \
        mesh["unskinned"], mesh["stray_groups"], mesh["turned_normals"] = read_meshes(
            m, source, mesh_fields, boxes, blank, rebuild_all=rewrite,
            write_cloth=write_cloth, held_of=held_of, arm_obj=arm_obj, past_limit=past_limit)
    if anim_only:
        cells, rebuild, past_limit = {}, {}, {}
    if (mesh_fields and not cells and not rebuild and not mesh["missing"] and not blank
            and not ignored_stale_models(m, source)
            and any(drawn_model(mo, donor_faces, bi, mi)
                    for bi, mi, _bp, mo in mesh_mod.models_of(m))):
        # Only where a field was asked for: with none, an untouched scene reaches neither
        # list and that is the whole of a default export rather than a scene that belongs
        # to another file. A file of no vertex at all, null.mdl's form, has nothing to
        # supply.
        ask("no_scene_mesh_of_file", None,
            "the ticked mesh fields (%s) write nothing to %s: no scene mesh belongs to it, "
            "or the vertex format of its models holds none of those fields"
            % (", ".join(mesh_fields), os.path.basename(source)),
            [("carry", "Write it with no mesh field ticked",
              "Every model is carried from the file as unticking Positions, Normals, UVs and "
              "Weights would, and the animations and other edits are written")])
        mesh_fields = ()
    # Decision 21: a removed eyeball's mesh and a deleted object's model leave the file.
    # Dropped just before the emit, so every pass above walks the donor's mesh numbering.
    drops = {}
    eye_drops = eye_mesh_drops(m, source, face["eye_gone"])
    eyes_from_file = eye_mesh_drops(m, source, face["eye_meshes_from_file"])
    for key, obj in mesh_objects(m, source).items() if eye_drops or eyes_from_file else ():
        if key in eye_drops or key in eyes_from_file:
            cells.pop(key, None)
            rebuild[key] = obj
    for key in faceless_emptied | kept_models:
        cells.pop(key, None)
        rebuild.pop(key, None)
    flexed = {} if anim_only else flexed_models(d, m)
    for (bi, mi), obj in sorted(scene_objs.items()) if not anim_only else ():
        if (bi, mi) in faceless_emptied | kept_models:
            continue
        held, place = None, place_of.get((bi, mi))
        if obj.as_pointer() in _scene_mesh_by_object and obj.name in placed:
            held = None if place and place == placed.get(obj.name) else obj.get(PLACEMENT_KEY)
        elif place and (obj.name in placed or "positions" in mesh_fields or (bi, mi) in rebuild):
            # The file gets the move with the vertices, so it is taken off the mesh.
            held = [x for row in mathutils.Matrix(place).inverted_safe() for x in row]
        # `placed` leaves the mesh of a file's model in the file's units, as below.
        left = edits_left_out(d, m, bi, mi, obj, mesh_fields, write_flexes, held, arm_obj,
                              1.0, (bi, mi) in rebuild,
                              {*eye_drops.get((bi, mi), ()), *eyes_from_file.get((bi, mi), ())},
                              flexed)
        if left:
            mesh["edits_left_out"].append((obj.name, left))
    for bi, mi, name in blank or ():
        if (bi, mi) in kept_models:
            continue
        drops[(bi, mi)] = set(range(len(d.bodyparts[bi].kids[mi].kids)))
        mesh["blanked" if blanks else "unmeshed"].append(name)
    moved_models = set()
    for (bi, mi), verts in sorted(cells.items()):
        rec = d.bodyparts[bi].kids[mi]
        mo = m.bodyparts[bi].models[mi]
        if "positions" in mesh_fields and has_moved_vertex(m.vertices(mo), verts):
            moved_models.add((bi, mi))
        was_vb = rec.extra["verts"]
        place = place_of.get((bi, mi)) if "positions" in mesh_fields else None
        if place is not None:
            build_mod.turn_flexes(rec, place)
        box = boxes.get((bi, mi))
        if box is not None:
            # In the moved box nothing moved, so the tangents need no turning either.
            mo = copy.copy(mo)
            mo.quant_offset, mo.quant_scale = box
            struct.pack_into("<3f", rec.raw, 0xa0, *box[0])
            struct.pack_into("<3f", rec.raw, 0xac, *box[1])
            mesh["rebased"].append((scene_objs[(bi, mi)].name, mo.filetype))
            place = None
        if (bi, mi) in past_limit:
            mesh["normals_past_limit"].append((scene_objs[bi, mi].name, past_limit[bi, mi]))
        written = [f for f in mesh_fields if f != "normals" or (bi, mi) not in past_limit]
        if (place is not None and "normals" not in written
                and not _has_file_axes(place, _APPLIED_MOVE_TOL)):
            # The scene's normals aren't written, and the file's turn as its vertices do.
            nor = _turned_normals(mathutils.Matrix(place),
                                  [c for v in m.vertices(mo) for c in v.normal])
            for i, v in enumerate(verts):
                v.normal = tuple(nor[i * 3:i * 3 + 3])
            written.append("normals")
            mesh["turned_with_mesh"].append(scene_objs[bi, mi].name)
        if "positions" in mesh_fields and "normals" not in mesh_fields:
            num = _num_other_normals(scene_objs[bi, mi], mo, [
                x.normal or v.normal for x, v in zip(verts, m.vertices(mo))])
            if num:
                mesh["other_normals"].append((scene_objs[bi, mi].name, num))
        rec.extra["verts"], n = mesh_mod.pack_model(mo, verts, written, was_vb)
        if "weights" in mesh_fields and mo.filetype not in mdl_mod.QUANT_MAX:
            meshes_to_redeal |= set(
                (bi, mi, k) for k in meshes_with_changed_bindings(mo, m.vertices(mo), verts))
        # _must_rebuild sends every changed triangle set to the rebuild, so on this
        # path the donor's triangles are still the written vertices' own.
        tri = donor_faces.get((bi, mi))
        tb = rec.extra.get("tangents") or b""
        rec.extra["tangents"], t = build_mod.retangent_block(
            mo.filetype, was_vb, rec.extra["verts"],
            tb if place is None else build_mod.turn_tangents(tb, place),
            tri.elements() if tri else (), mo.quant_offset, mo.quant_scale, place=place)
        mesh["verts"] += n
        mesh["tangents"] += t
    mesh["models"] = len(cells)
    mesh["in_place"] = [scene_objs[key].name for key in sorted(cells)]
    # An export without a donor may have put them where they stand before this one kept them.
    mesh["placed_as_in_file"] = [
        o.name for o in map(bpy.data.objects.get, placed)
        if (o in anew and o not in new_objs or o.as_pointer() in _ignored_stale_objects)
        and is_placed_as_in_file(m, o, scale)]
    bone_index = bone_indices(m, arm_obj)
    cloth_maps, numbering, flexes_left_out, remade_cloth = {}, {}, set(), set()
    flex_sources = {}
    # The eyeball records whose lid morphs went with a rebuild the user answered.
    lids_dropped = []
    flexes_by_origin, lost_numberings = [], {}
    # A family past the written table falls to row 0 in `_skin_ref`, as the engine draws it.
    if family is None:
        family = int(arm_obj.get("vtmb_skin_family") or 0)
    shown = {} if anim_only else _shown_skin_refs(d, m, source)
    # The models whose weights are the scene's: a rebuild writes them whatever is ticked.
    reskinned = set(cells) if "weights" in mesh_fields else set()
    for (bi, mi), obj in sorted(rebuild.items()):
        mo = m.bodyparts[bi].models[mi]
        was = mo.numvertices
        if mo.filetype in mdl_mod.QUANT_MAX:
            mesh["dequantised"].append((obj.name, mo.filetype,
                                        outside_box(obj.data, mo, boxes.get((bi, mi))),
                                        off_bone0(obj, mo, bone_index)
                                        if "weights" in mesh_fields else 0))
        tri = donor_faces.get((bi, mi))
        rewritten = is_every_flex_rewritten(obj, write_flexes)
        rebuilt = rebuild_cell(
            d, obj, bi, mi, bone_index, mesh_fields,
            list(tri.elements()) if tri else None, place=place_of.get((bi, mi)),
            empty=eye_drops.get((bi, mi), set()) | eyes_from_file.get((bi, mi), set()),
            remake_cloth=write_cloth, meshes_from_file=eyes_from_file.get((bi, mi), ()),
            are_flexes_rewritten=rewritten)
        if rebuilt is None:
            kept_models.add((bi, mi))
            continue
        faces, unskinned, kept, edits = rebuilt
        if (bi, mi) in eye_drops or edits["without"]:
            drops[(bi, mi)] = {*eye_drops.get((bi, mi), ()), *edits["without"]}
        for k, tris in enumerate(faces):
            revised[(bi, mi, k)] = tris
        new = add_new_meshes(d, obj, bi, mi, edits, family, scene["added_materials"],
                             shown)
        for k, _slot, ref, material, tris, on_cloth in new:
            revised[(bi, mi, k)] = tris
            mesh["new_meshes"].append((obj.name, material, len(tris),
                                       _skin_ref_text(d, ref)))
            if on_cloth:
                mesh["cloth_rigid"].append((obj.name, on_cloth, [
                    (NEW_MESH_WITHOUT_CLOTH % material, on_cloth)]))
        marked = mark_added_eye_meshes(d, obj, bi, mi, new, face["eye_at"].get((bi, mi), {}))
        scene["eye_meshes"] += len(marked)
        scene["eyes_added"] = [
            (name, model, i, k, meshed or k in marked
             and face["eyes_added_at"].get(name) == (bi, mi))
            for name, model, i, k, meshed in scene["eyes_added"]]
        for k in edits["without"]:
            mesh["left_out_meshes"].append((obj.name, k))
        if edits["num_past_limit"]:
            mesh["normals_past_limit"].append((obj.name, edits["num_past_limit"]))
        now = sum(struct.unpack_from("<i", x.raw, 0x08)[0]
                  for x in d.bodyparts[bi].kids[mi].kids)
        mesh["rebuilt"].append((obj.name, was, now))
        reskinned.add((bi, mi))
        mesh["unskinned"] += unskinned if skin_counted(mo) else 0
        # A model with the scene's numbering loses only what a question names.
        if not kept and ("left_out" in edits or not (rewritten or has_scene_numbering(obj))):
            mesh["renumbered"] += 1
        # Same meaning as the in-place path's, so they share the report line.
        mesh["normals"] += edits["normals"]
        mesh["blind_normals"] += edits["blind"]
        mesh["rebuilt_uvs"] += edits["uvs"]
        mesh["rebuilt_added"] += edits["added"]
        # `_carry_with_copies` can take one of these off "added" again.
        mesh["added_in_scene"] += min(edits["added_in_scene"], edits["added"])
        mesh["rebuilt_deleted"] += edits["deleted"]
        mesh["flex_dropped"] += max(0, edits["flex_dropped"] - _num_deltas_elsewhere(
            obj, [*scene_objs.values(), *new_objs], flexed, edits["carry"]))
        mesh["flex_emptied"] += edits["flex_emptied"]
        mesh["tangents"] += edits["tangents"]
        if "cloth_map" in edits:
            cloth_maps[(bi, mi)] = edits["cloth_map"]
        numbering[(bi, mi)] = (edits["origins"], edits["carry"], [x[1:3] for x in new])
        of_joined = flexes_of_other_models(obj.data, flexed, 1.0, obj.data.get(MODEL_ATTR))
        edits["emptied_flexes"] += of_joined
        flex_sources[(bi, mi)] = (edits["carry"], edits["copied"], edits["emptied_flexes"])
        if rewritten and all(x is None for x in edits["carry"]):
            flexes_by_origin.append((obj, bi, mi, edits["origins"]))
            mesh["flex_gone"].extend((obj.name,) + g for g in _steps_without_key(
                d, edits["flex_groups"], edits["emptied_flexes"], obj))
            lost_numberings[bi, mi] = edits.get("numbering_lost", ("", ()))
        # With no key to write, `shape_key_flexes` leaves the records as they are here.
        elif not write_flexes or not has_shape_keys(obj) or prestamp_flexes(obj):
            copied, unmatched = build_mod.copy_flexes(
                d, bi, mi, edits["origins"],
                edits["carry"] if kept or not of_joined
                else [[None] * len(run) for run in edits["origins"]],
                edits["copied"], edits["emptied_flexes"])
            unmatched = len(moved_by_shape_keys(obj, unmatched))
            if copied or unmatched:
                mesh["flex_copies"].append((obj.name, copied, unmatched,
                                            not write_flexes and has_shape_keys(obj)))
        if edits["remake_cloth"]:
            remade_cloth.add((bi, mi))
        if "left_out" in edits:
            lost, asked, flexes_gone = edits["left_out"]
            mesh["left_out_on_rebuild"].append((obj.name, lost, asked))
            if flexes_gone:
                flexes_left_out.add((bi, mi))
                lids_dropped += edits["lids_dropped"]
        ce = edits.get("cloth")
        if ce and ce.get("rigid"):
            mesh["cloth_rigid"].append((obj.name, ce["rigid"], ce["why"]))
        if edits["rigid_copies"]:
            mesh["cloth_rigid"].append((obj.name, edits["rigid_copies"], [
                ("on another mesh's material slot, and " + (
                    "the import of this scene did not record the cloth's vertices, which "
                    "importing the model again does" if write_cloth
                    else "Cloth from the scene is off"), edits["rigid_copies"])]))
        for has_pin, n in edits["rigid_moved_copies"].items():
            mesh["cloth_rigid"].append((obj.name, n, [
                ("in a copy of the cloth, and Cloth from the scene is off" if has_pin else
                 "in a copy of the cloth with no pin. Add one of them to the pin group to have "
                 "the copy simulated", n)]))
        if ce and ce.get("promoted"):
            mesh["cloth_promoted"].append((obj.name, ce))
        elif ce and ce.get("carried"):
            mesh["cloth_carried"].append((obj.name, ce))
        elif ce and "renumbered" in ce:
            if ce["renumbered"]:
                mesh["cloth_renumbered"].append((obj.name, ce["renumbered"]))
        elif ce:
            mesh["cloth_rebuilt"].append((obj.name, ce))

    # After the questions, since a kept model draws nothing of a slot the scene added.
    # `cdtexture` is in d.cdtextures already, and None leaves that list alone.
    have = {t.name for t in d.textures}
    for name in () if anim_only else new_materials(m, source, kept_models):
        if name not in have:
            build_mod.add_material(d, name, None)
            have.add(name)
            scene["added_materials"].append(name)
    # After the donor's own models, so every stamped `vtmb_index` keeps its model.
    appended, add_faces, mesh["not_appended"] = append_models(
        d, new_objs, bone_index, family, scene["added_materials"], scale, shown)
    revised.update(add_faces)
    mesh["appended_without_flexes"] = [
        (x["name"], n) for x in appended if not write_flexes or not has_shape_keys(x["object"])
        for n in [_give_file_flexes(d, x, flexed, scale)] if n]
    if not anim_only:
        # After the append, so a volume can name an appended model.
        vol = apply_cloth_volumes(d, m, arm_obj, scale, {
            sum(len(bp.models) for bp in m.bodyparts[:bi]) + mi
            for bi, mi, _name in blank or () if blanks and (bi, mi) not in kept_models})
        scene["cloth_volumes"], scene["cloth_volumes_unread"] = vol["changed"], vol["unread"]
        scene["cloth_two_bone"] = vol.get("two_bone") or []
        volumes_written = vol.get("written") or ()
        volume_models_deleted = set(vol.get("deleted") or ()) - {
            bpy.data.objects[n]["vtmb_index"] for n in ownerless}
        volume_centres = vol.get("centres")
    eyes = apply_appended_eyes(d, m, arm_obj, scale, appended, eye_models)
    if eyes["used"]:
        scene["eyes_added"] = scene["eyes_added"] + eyes["eyes_added"]
        scene["eye_meshes"] += eyes["eye_meshes"]
        scene["eye_empties"] = [x for x in scene["eye_empties"] if x[0] not in eyes["used"]]
        scene["eye_radius_keys"] = scene["eye_radius_keys"] + eyes["radius_keys"]
        scene["eye_lid_targets"] = scene["eye_lid_targets"] + eyes["lid_targets"]
        eye_names += eyes["materials"]
        for name in eyes["materials"]:
            if name not in scene["added_materials"]:
                scene["added_materials"].append(name)
    odd_groups, mesh["stray_groups"] = dict(mesh["stray_groups"]), []
    for bi, mi in sorted(reskinned):
        obj = scene_objs[bi, mi]
        if obj.name in odd_groups:
            odd = odd_groups[obj.name]
            mesh["stray_groups"].append((obj.name, odd))
            mesh["stray_text"].append(stray_groups_text(obj.name, odd, obj, bone_index))
            if skin_counted(m.bodyparts[bi].models[mi]):
                mesh["bound_to_neighbours"] += num_bound_to_neighbours(obj, bone_index)
    models = {x["name"] + ".smd": x["object"] for x in appended}
    for (bi, mi), obj in mesh_objects(m, source).items():
        models.setdefault(m.bodyparts[bi].models[mi].name, obj)
    scene["eyes_undrawn"] = {
        name: undrawn_eye_text(models.get(model), i, meshed)
        for name, model, i, _k, meshed in scene["eyes_added"]
        if not (meshed and face["eyes_added_at"].get(name) in kept_models)}
    scene["eyes_added"] = [(name, model, i, k, meshed and not scene["eyes_undrawn"].get(name))
                           for name, model, i, k, meshed in scene["eyes_added"]]
    for x in appended:
        mesh["unskinned"] += x["unskinned"]
        if x["num_past_limit"]:
            mesh["normals_past_limit"].append((x["name"], x["num_past_limit"]))
        over = crowded_vertices(x["object"], bone_index)
        if over:
            mesh["crowded"].append((x["name"], over))
        odd = stray_groups(x["object"], bone_index)
        if odd:
            mesh["stray_groups"].append((x["name"], odd))
            mesh["stray_text"].append(stray_groups_text(x["name"], odd, x["object"], bone_index))
            mesh["bound_to_neighbours"] += num_bound_to_neighbours(x["object"], bone_index)

    if rewrite:
        faceless_emptied |= ask_to_empty_kept_models(d, kept_models)
    # Before the flexes, since add_flex stops first on a mesh past 32767 vertices.
    emptied = models_past_vertex_limit(d) | faceless_emptied
    emptied_names = set()
    for bi, mi in emptied:
        mr = d.bodyparts[bi].kids[mi]
        drops[(bi, mi)] = set(range(len(mr.kids)))
        mr.extra["eyes"] = []
        emptied_names.add(_model_name(mr))
    scene["eyes_added"] = [x for x in scene["eyes_added"] if x[1] not in emptied_names]
    for key in ("eye_records", "eye_records_answered"):
        scene[key] = [x for x in scene.get(key) or () if x[0] not in emptied_names]
    appended = [x for x in appended if (x["bodypart"], 0) not in emptied]
    mesh["written_twice"] = faces_written_twice(m, source, kept_models - emptied, donor_faces,
                                                appended, scale)
    if write_flexes:
        # After the geometry, because add_flex bounds every key against the mesh's
        # numvertices as written and a rebuild has just changed it.
        found = mesh_objects(m, source)
        for (bi, mi, _bp, _mo) in mesh_mod.models_of(m):
            obj = found.get((bi, mi))
            if obj is None or (bi, mi) in flexes_left_out | emptied | kept_models:
                continue
            if any(row[1:3] == (bi, mi) for row in flexes_by_origin):
                continue
            if (has_scene_numbering(obj) and has_shape_keys(obj)
                    and (bi, mi) not in numbering and (bi, mi) not in held_of):
                mesh["flex_gone"].extend((obj.name,) + g for g in _steps_without_key(
                    d, build_mod.flex_groups(d, bi, mi),
                    flexes_of_other_models(obj.data, flexed, 1.0, obj.data.get(MODEL_ATTR)), obj))
                build_mod.clear_flexes(d, bi, mi)
                ends = list(itertools.accumulate(struct.unpack_from("<i", x.raw, 0x08)[0]
                                                 for x in d.bodyparts[bi].kids[mi].kids))
                flexes_by_origin.append((obj, bi, mi, list(map(range, [0] + ends, ends))))
                continue
            with (_mesh_at_file_placement(obj, held_of[bi, mi])
                  if (bi, mi) in held_of and (bi, mi) in cells else contextlib.nullcontext()):
                k, r, skipped, why, two = shape_key_flexes(
                    d, obj, bi, mi, 1.0, numbering.get((bi, mi), ((),))[0],
                    set(drops.get((bi, mi), ())) | eyes_from_file.get((bi, mi), set()),
                    *flex_sources.get((bi, mi), ()))
            mesh["flex_carried"].extend(two["carried"])
            mesh["flex_gone"].extend((obj.name,) + g for g in two["gone"])
            if two["unkeyed"]:
                mesh["flex_unkeyed"].append((obj.name, two["unkeyed"]))
            mesh["flexes"] += k
            mesh["flex_records"] += r
            mesh["flex_skipped"] += skipped
            if why:
                mesh["flex_refused"].append((obj.name, why))
            else:
                mesh["flex_written"].append(obj.name)
        for x in appended:
            obj = x["object"]
            if has_shape_keys(obj) and not prestamp_flexes(obj):
                mesh["flex_gone"].extend((obj.name,) + g for g in _steps_without_key(
                    d, {}, flexes_of_other_models(obj.data, flexed, scale), obj))
        for obj, bi, mi, origins, unit in [(*x, 1.0) for x in flexes_by_origin] + [
                (x["object"], x["bodypart"], 0, x["origins"], scale) for x in appended]:
            if (bi, mi) not in emptied:
                k, r, carried, encoded = scratch_mod.add_mesh_flexes(
                    d, obj, bi, origins, unit, mi,
                    flexes_of_other_models(obj.data, flexed, unit))
                mesh["flex_carried"].extend(carried)
                mesh["flex_written"].append(obj.name)
                why, in_file = lost_numberings.get((bi, mi), ("", ()))
                recomputed = [name for name in encoded if name in in_file]
                if recomputed:
                    mesh["flex_recomputed"].append((obj.name, why, recomputed))
                mesh["flexes"] += k
                mesh["flex_records"] += r
    # A dropped mesh's morphs leave with it, so nothing below may count on them.
    lidded = _take_dropped_flexes(d, drops)
    # Whether or not the keys were written: a rule deleted in the panel leaves its flex
    # undriven just the same.
    mesh["flex_undriven"] = build_mod.undriven_flexes(d)
    # After the keys and the rules, which come later here than the face pass and can make a
    # name a face record appended.
    if lids_dropped:
        _clear_lid_flexes(d, lids_dropped, [
            i for e in lids_dropped for i in (*struct.unpack_from("<6i", e.raw, 0x44),
                                              *struct.unpack_from("<2i", e.raw, 0x74))])
    face_flexes_refused(d)
    lids_dropped += [e for e in lidded if not any(struct.unpack_from("<2i", e.raw, 0x74))]

    pins_taken_out = scratch_mod.pins_with_vertex_taken_out([
        *model_objects_with_stale(m, source).values(), *(x["object"] for x in appended)]
        if write_cloth and not anim_only else ())
    # After the geometry: a rest length is refitted against where the vertex now sits, and
    # a rebuilt model has just moved them.
    # A model with no object in the scene is in `drops` when its meshes and cloth leave the file.
    cloth_was = [e for e in cloth_edits(m, source, d, cloth_maps, kept_models)
                 if e["object"] is not None or e["key"] not in drops]
    scene["eyes_on_file_mesh"] = {name for name, key in face["eyes_added_at"].items()
                                  if key in kept_models}
    if write_cloth:
        again, bound = drop_generated_cloth(d, m, source, cloth_was,
                                            set(numbering) | set(donor_faces))
        remade_cloth |= again
        meshes_to_redeal |= bound
    cloth = apply_cloth(d, m, source, cloth_was) if write_cloth else None
    if cloth is not None:
        meshes_to_redeal |= cloth["redeal"]

    for (bi, mi), ks in sorted(drops.items()):
        build_mod.drop_meshes(d, bi, mi, ks)
    # After the drops, so the binding counts each model's meshes as they are written.
    cloth_added, cloth_not_added = add_scene_cloth(
        d, m, source, numbering, revised, donor_faces, drops, appended,
        scale, remade_cloth, kept_models) if write_cloth else ([], [])
    for x in cloth_added:
        meshes_to_redeal |= x["redeal"]
    if not write_cloth and not anim_only:
        ticked = [o for (bi, mi), o in sorted(model_objects_with_stale(m, source).items())
                  if needs_cloth(m.bodyparts[bi].models[mi], o)]
        cloth_not_added = [(o.name, "Cloth from the scene is off") for o in ticked
                           + [x["object"] for x in appended if x["object"].get("vtmb_cloth")]]
    without_cloth = {name for name, *_row in cloth_removed}
    cloth_box_off = [] if anim_only else [
        obj.name for obj, rec in [
            (o, d.bodyparts[bi].kids[mi])
            for (bi, mi), o in sorted(model_objects_with_stale(m, source).items())]
        + [(x["object"], d.bodyparts[x["bodypart"]].kids[0]) for x in appended]
        if not rec.extra.get("cloth") and obj.name not in without_cloth
        and scratch_mod.has_cloth_with_box_off(obj)]
    put_in_file_letters(d, texts_in_file)
    # The scene's own name may have letters the file can't hold.
    for i, (rec, was) in enumerate(zip(donor_anims, anim_names)):
        if id(rec) in live and rec.name != was:
            scene["names_by_renamed_index"][i] = rec.name
            if not is_copy:
                scene["renamed_anims"].append((was, rec.name))
    if is_copy:
        scene["renamed_anims"] += [(m.anims[i].name, r.name) for i, r in enumerate(donor_anims)
                                   if id(r) in live and r.name != m.anims[i].name]
    added = [(i, rec.name, *row) for (i, _name, *row), rec in zip(added, added_recs)]
    # Before `before_write`, which writes `.vmt` files: Cancel in a question about the hulls
    # or the `.phy` writes nothing.
    hulls = built = collision = None
    hulls_alone = False
    moves = phy_moves(d, m, donor_pose)
    if not anim_only:
        try:
            hulls = scene_hulls(arm_obj, m, source, content, scale, d, moves)
            # A donor with no `.phy`, or with none of its solids left: the hull objects are
            # the whole of it (the user, 2026-10-29).
            hulls_alone = hulls is None and bool(hull_objects(arm_obj))
        except _HullsNotWritten:
            hulls_alone = True
        if hulls_alone:
            built = hulls_phy(arm_obj, d, scale, os.path.splitext(os.path.basename(dest))[0],
                              source, content, getattr(m, "gone", ()))
        else:
            collision = scene_collision_text(arm_obj, source, content)
    drawn = drawn_names(d)
    scene["eye_record_materials"] = [n for n in dict.fromkeys(eye_names) if n not in drawn]
    phy_rewrite = None if hulls_alone else rewrite_phy(
        source, dest, bone_pairs, content, [g["name"] for g in removed], moves, hulls, m,
        bone_rests(d, m), collision,
        None if anim_only else arm_obj.get("vtmb_phy_totalmass"), donor_pose)
    if phy_rewrite is not None and (phy_rewrite["dropped"] or phy_rewrite["moved"]
                                    or phy_rewrite["added"]):
        build_mod.set_physicsbones(d, phy_mod.solid_names(phy_rewrite["data"]))
    if built is not None:
        build_mod.set_physicsbones(d, built["solids"])
        phy_rewrite = built_phy(d.checksum, built)
    if before_write is not None:
        before_write(d, scene["added_materials"])
    leave_out_knockbacks_past_limit(d)
    # Before the volumes are counted, which only a model with cloth has to pass.
    drop = leave_out_parts_not_carried(d)
    leave_out_cloth_volumes_past_limit(d)
    # The donor checksum is kept whether or not the .vtx is rewritten: the pair only
    # has to agree with each other, and the engine draws nothing when it does not.
    data = build_mod.emit(d, checksum=d.checksum, drop=drop)
    # A bone removal or an append moves no vertex and no triangle, so `revised` is empty --
    # and the .vtx still has to be rewritten, because every strip group's bone data is bound
    # to the .mdl's numbering, and a group without flag 0x02 carries the bone id per vertex.
    # `vtx_rebuild.revise` rebinds all of them off the model as written whether or not a cell
    # was named, so an empty face map is the whole of what either needs.
    replaced = {f: (os.path.basename(p), "beside the source, "
                    + ("which was cut off before its checksum" if got is None
                       else "whose checksum %#x was another model's" % got))
                for f, p, got, _w in mismatched}
    replaced.update((f, (os.path.basename(vtx_path(source, f)),
                         "beside the source, which did not go with this .mdl")) for f in faults)
    own = [f for f in vtx_flavours if f not in replaced]
    if rewrite:
        flavours = [f for f in VTX_FLAVOURS
                    if f == "dx80" or f in vtx_flavours or os.path.exists(donor_vtx(source, f))]
        touched = scratch_vtx(dest, data, revised, flavours, drops, replaced)
    elif foreign or "dx80" in faults:
        touched = []
    else:
        touched = (revise_vtx(source, dest, data, revised, own, drops, meshes_to_redeal)
                   if (revised or removed or added_bones or cloth_removed or drops
                       or meshes_to_redeal or unflexed_records(source, data, own, drops))
                   else [])
    remade, dx7_not_written = [], None
    is_over_source = same_file(source, dest)
    source_dx7 = donor_vtx(source, "dx7_2bone")
    dx7_at = source_dx7 if is_over_source else vtx_path(dest, "dx7_2bone")
    if (dx7 and mismatched_dx7 == "remake") or fault_answer == "remake":
        at = next((x["path"] for x in touched if x["flavour"] == "dx80"), donor_vtx(source))
        remade = remake_vtx(dest, data, at, ["dx7_2bone"], replaced)
    elif [x["flavour"] for x in touched] == ["dx80"] and "dx7_2bone" not in replaced:
        if os.path.exists(dx7_at) and vtxw_mod.vtx_fault(
                mdl_mod.Mdl("<written>", data=data), dest, dx7_at) is not None:
            # Left as it is, it would be another model's to the next import and export.
            replaced["dx7_2bone"] = (
                os.path.basename(dx7_at),
                "beside the source, since a model now has another number of meshes and the old "
                "file no longer goes with this .mdl" if is_over_source else
                "that was there, which no longer goes with this .mdl")
        elif removed and is_over_source and os.path.exists(dx7_at):
            replaced["dx7_2bone"] = (
                os.path.basename(dx7_at),
                "beside the source, which has the bones' numbers from before some were deleted")
        if "dx7_2bone" in replaced or not is_over_source and (
                os.path.exists(source_dx7) or os.path.exists(dx7_at)):
            # Its two-bone strips can pass a limit the .dx80.vtx keeps.
            try:
                remade = remake_vtx(dest, data, touched[0]["path"], ["dx7_2bone"], replaced)
            except ValueError as exc:
                dx7_not_written = str(exc)
    _vtx_left_alone.update(set(faults) - {x["flavour"] for x in touched + remade})
    vtx = next((x for x in touched if x["flavour"] == "dx80"), None)
    # After the geometry pass, which writes whole .vtx files: the cut re-lays what that pass
    # wrote.
    lods = cut_vtx_lods(source, dest, [x["flavour"] for x in touched + remade],
                        carry=not touched)
    eye_flags = vtx_eye_flags(d, dest)
    no_vtx = missing and not _export_has_file(vtx_path(dest))
    is_phy_left_out = hulls_alone and built is None
    if phy_rewrite is not None and phy_rewrite["data"] is not None:
        _keep_unwritten(phy_path(dest), phy_rewrite["data"])
    foreign_beside = [] if is_over_source else foreign_companions(
        dest, data, {".%s.vtx" % f for f, *_r in mismatched}
        | ({".phy"} if is_phy_left_out or _source_key(phy_path(dest)) in _unwritten_files
           else set()))
    replaced = replaced_own_file(arm_obj, dest)
    write_files([*_unwritten_files.values(), (dest, data)])
    stamp_replaced_anims(arm_obj, replaced, data)
    deleted_groups = groups_of_deleted_bones(
        [scene_objs[k] for k in sorted(reskinned)] + [x["object"] for x in appended],
        m, bone_map(m, arm_obj))
    is_in_place, is_own_file = (same_file(source, dest),
                                same_file(arm_obj.get("vtmb_source"), dest))
    # Whether the donor's models are the armature's, and whether `scene_stamps` puts back the
    # stamps from before once it has kept those made here.
    is_own = bool(_written_copy) or same_file(arm_obj.get("vtmb_source"), source)
    is_written_elsewhere = bool(_written_copy) and not is_own_file
    if not (is_own_file and (is_in_place or _written_copy)):
        stamp_copy_bones(d, m, arm_obj, data)
    if not is_own_file and (is_copy or same_file(arm_obj.get("vtmb_source"), source)):
        stamp_copy_anims(arm_obj, data, imported_names, of_added)
    if not is_own_file and scene["seqlist"]["srcs"] is not None:
        _stamp_names_in_copy(arm_obj, COPY_SEQS_KEY, data, scene["seqlist"]["srcs"])
    scene["seqlist"]["labels"] = [r.name or "" for r in d.seqs]
    hulls_dropped = []
    if is_in_place or _written_copy:
        if phy_rewrite is not None and phy_rewrite["data"] is not None:
            hulls_dropped = [o for o in restamp_hulls(arm_obj, phy_rewrite["data"],
                                                      phy_rewrite["ordinals"])
                             if o.name not in _hulls_left_out]
            stamp_hull_positions(arm_obj)
            if built is not None:
                arm_obj["vtmb_phy_solids"] = 1
        if hulls or built is not None:
            stamp_answered_hulls(arm_obj)
        for o in hulls_dropped:
            o["vtmb_phy_left_out"] = True
        if not is_written_elsewhere:
            if volume_centres is not None:
                volume_centres.place_unstamped()
            follow_deleted_bones(m, arm_obj, scale, bone_map(m, arm_obj))
        for name, model in eye_models.items() if is_own else ():
            bpy.data.objects[name]["vtmb_eyeball_model"] = model
        # The meshes added to another model's file are numbered by the armature's own.
        stamp_appended(d, appended if is_own else (), arm_obj)
        stamp_added_cloth(cloth_added if is_own else ())
        # Written without its cloth as answered: a box left ticked would add one next time.
        for (bi, mi), o in mesh_objects(m, source).items():
            if (m.bodyparts[bi].models[mi].cloths and o.get("vtmb_cloth")
                    and not d.bodyparts[bi].kids[mi].extra.get("cloth")):
                o["vtmb_cloth"], o[CLOTH_UNTICKED_KEY] = 0, 1
        if mesh["new_meshes"]:
            widen_skin_table(d, arm_obj)
        mesh["unstamped"] = stamp_written(data, m, source, numbering, drops, cells,
                                          mesh_fields, appended, scale, placed,
                                          faceless_emptied, kept_models - faceless_emptied,
                                          ownerless, past_limit, cloth_added, write_cloth,
                                          is_written_elsewhere)
        if not anim_only:
            scene["eyes_unstamped"] = restamp_eyeballs(
                m, arm_obj, source, face, appended if is_own else (), eyes["at"])
            scene["lids_unstamped"] = unstamp_lid_flexes(d, m, arm_obj, lids_dropped)
        # Last, since `bone_map` pairs `m` by the stamps this replaces. An include's records
        # are not what the armature's stashes describe.
        if is_written_elsewhere or is_own_file:
            if not is_written_elsewhere:
                restamp_bones(d, m, arm_obj, scene, anim_only)
            restamp_accessories(arm_obj, accessories_written, volumes_written)
            for o in arm_obj.children_recursive:
                if (o.get("vtmb_cloth_volume_model") in volume_models_deleted
                        and VOLUME_MESH_KEY not in o):
                    o[VOLUME_MESH_KEY] = None
            adopt_objects(arm_obj, [x["object"] for x in appended] + [
                o for objs in _model_claims(m, source).values() for o in objs])
            if WRITTEN_ANEW_KEY in arm_obj:
                arm_obj[WRITTEN_ANEW_KEY] = mdl_digest(data)
            if not anim_only:
                now = [r.name for r in d.includes]
                if (is_own_file and "vtmb_includes" in arm_obj and not chain_left_out
                        and not is_chain_edited(arm_obj)):
                    is_chain_taken = not paths_mod.is_same_chain(now, arm_obj["vtmb_includes"])
                    arm_obj["vtmb_includes"] = now
                if is_own_file or is_chain_edited(arm_obj):
                    arm_obj[FILE_CHAIN] = now
                restamp_model_names(d, m, arm_obj, source, remodelled)
        if _written_copy:
            names = {b.name: x.name for b, x in zip(m.bones, d.bones)}
            imported, gone_bones = imported_bone_names(m, arm_obj), {}
            for name, left in bones_left_for_deleted(m, bone_map(m, arm_obj)).items():
                if name not in names:
                    # By the stamps' name too, which a stashed record keeps for the bone.
                    gone_bones[name] = gone_bones[imported.get(name) or name] = {
                        "to": names[left],
                        "at": [float(c) for row in _passed_to(m, names, name)[1] for c in row]}
            _written_copy[0] = {"digest": mdl_digest(data), "path": os.path.abspath(dest),
                                "gone_bones": gone_bones}
        if is_written_elsewhere and not is_in_place:
            # The scene goes on describing the file it came from, where none of this changed.
            mesh["unstamped"], hulls_dropped = [], []
            scene["eyes_unstamped"], scene["lids_unstamped"] = [], []
            for x in appended:
                x["stamped"] = False
        if is_own_file:
            forget_copies(arm_obj)
    if volume_centres is not None:
        scene["cloth_volumes_of_older_version"] = volume_centres.report(
            (is_in_place or bool(_written_copy)) and not is_written_elsewhere)
    # Taken before `scene_stamps` puts the old properties back.
    mesh["unsure_flexes"] = [text for name in mesh["flex_written"]
                             for text in take_unsure_flex_texts(bpy.data.objects[name])]
    mesh["appended"] = [dict((k, v) for k, v in x.items()
                             if k not in ("object", "origins", "carry"))
                        for x in appended]
    return {"wrote": wrote, "added": added, "dropped": dropped, "unfitted": unfitted,
            "added_from": {row[1]: new_actions[row[0]].name for row in added},
            "unkeepable": unkeepable, "unkeyed_pose": sampler.unkeyed_pose,
            "moving_object": sampler.moving_object, "unwritable": sampler.unwritable,
            "scaling_object": sampler.scaling_object, "scaled_motion": sampler.scaled_motion,
            "lost_curves": sampler.lost_curves, "unsure_curves": sampler.unsure_curves,
            "file_travel": sampler.file_travel, "bones": len(m.bones),
            "mesh": mesh, "scene": scene, "bytes": len(data), "was": len(m.d),
            "anims": len(m.anims), "sequences": len(d.seqs),
            "vtx": vtx, "removed": removed, "added_bones": added_bones,
            "vtx_more": [x for x in touched + remade if x["flavour"] != "dx80"],
            "dx7_not_written": dx7_not_written,
            "vtx_foreign": (mismatched_vtx, [(os.path.basename(p), got, want)
                                             for _f, p, got, want in foreign])
            if foreign else None,
            "vtx_from_scene": rewrite, "only_animations": anim_only,
            "vtx_left_alone": [(os.path.basename(vtx_path(source, f)), why)
                               for f, why in faults.items() if f in _vtx_left_alone],
            "renamed": renamed, "deleted_names": getattr(m, "deleted_names", {}),
            "deleted_groups": deleted_groups,
            "model_name": model_name, "hull": hull, "cdtexture": cdtex,
            "surfaceprop": surfaceprop,
            "boxes": (d.refit_count, len(d.seqs)) if hull is not None and not typed_hull
            else None,
            "eyeposition": header.get(mdl_mod.HDR_EYEPOSITION),
            "hull_inverted": inverted_axes(d),
            # One scale set serves every animation in the file and `fit_scales` never
            # narrows, so a pose this export authored can widen a bone for every animation
            # already in it. `emit` is what runs the fit, so this is read after it.
            "requant_bones": d.requant_bones, "requant_carried": d.requant_carried,
            "remodelled": sorted(models_named_anew),
            "rebodied": sorted((v, k) for k, v in rebodied.items()),
            "includes": [r.name for r in d.includes], "chain": chain,
            "chain_left_out": chain_left_out, "chain_lost": chain_lost,
            "is_chain_taken": is_chain_taken,
            # `drops` with the rest: a model or eye mesh written with no mesh moves every
            # flavour's tree, so a .vtx this pass did not rewrite no longer matches.
            "foreign_beside": foreign_beside,
            "stale": (stale_flavours(dest, data, [x["flavour"] for x in touched + remade],
                                     source_dx7 if is_over_source else None)
                      if (revised or removed or added_bones or cloth_removed or drops
                          or meshes_to_redeal) else []),
            "cloth": cloth, "cloth_edits": cloth_was, "cloth_removed": cloth_removed,
            "cloth_flexed": flexed_cloth_vertices(d, dest, data),
            "cloth_added": [(x["name"], x["model"], x["particles"], x["pinned"], x["rigid"])
                            for x in cloth_added], "cloth_not_added": cloth_not_added,
            "joined_garments": [(x["name"], *row) for x in cloth_added
                                for row in x["other_settings"]],
            "ignored_pins": [(x["name"], x["ignored_pins"]) for x in cloth_added],
            "joined_by_face": [(x["name"], x["joined_by_face"]) for x in cloth_added],
            "pins_with_vertex_taken_out": pins_taken_out,
            "cloth_box_off": cloth_box_off,
            "lods": lods, "no_vtx": no_vtx, "vtx_eye_flags": eye_flags,
            "hulls_left_out": sorted(_hulls_left_out) if hulls or built is not None else [],
            "hulls_dropped": sorted(o.name for o in hulls_dropped),
            "hull_pieces": sorted(_hull_pieces) if hulls or built is not None else [],
            "phy": phy_left_out(arm_obj, source, dest, content) if is_phy_left_out
            else None if ".phy" in dict(foreign_beside) and not (phy_rewrite or {}).get("error")
            else phy_report(source, dest, removed, renamed, bool(revised or moved_models),
                            phy_rewrite, content)}


@functools.wraps(_export_actions)
def export_actions(context, arm_obj, source, dest, *args, **kwargs):
    _hulls_left_out.clear()
    _hull_pieces.clear()
    _vtx_left_alone.clear()
    _unwritten_files.clear()
    # The operator enters it outside `placed`, inside which the stamps are moved with the meshes.
    stamps = (contextlib.nullcontext() if _written_copy or kwargs.get("placed")
              else scene_stamps(source, arm_obj, dest))
    try:
        with stamps:
            return _export_actions(context, arm_obj, source, dest, *args, **kwargs)
    finally:
        _unwritten_files.clear()
        _ignored_stale_objects.clear()
        _faceless_objects_left_out.clear()
        armatures_added_to_donor.clear()
        picked_model_objects.clear()


def export_action(context, arm_obj, source, dest, anim_name="", **kw):
    """One active action into one animation. Kept because it is what the round-trip and
    self-check scripts drive."""
    ad = arm_obj.animation_data
    action = ad.action if ad else None
    if action is None:
        raise SceneRefused("%s has no action assigned" % arm_obj.name)
    index = resolve_target(mdl_mod.Mdl(source), action, anim_name)
    r = export_actions(context, arm_obj, source, dest, {index: action}, **kw)
    i, name, _, frames, movements = r["wrote"][0]
    r.update(anim=name, index=i, frames=frames, movements=movements)
    return r

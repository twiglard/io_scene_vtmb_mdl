"""The armature's fields in Properties > Object Data -- the two path lists, the pose
parameter array and the skin family picker -- and the per-action fields in the Action
editor's sidebar.

They are the plain custom properties the rest of the addon already reads -- an import
stamps them, a bone-set template writes `vtmb_includes` -- so this edits those keys rather
than shadowing them in a PropertyGroup. The path lists are not reachable from a mesh or a
material: the `.mdl` binds them to the model, not to anything the scene has one of per
material.
"""

import collections
import functools
import operator
import os
import re
import struct
import zlib

import bpy
import mathutils

from . import blender_dialogs
from . import blender_export
from . import blender_flex_preview as preview_mod
from . import blender_import
from . import blender_scratch
from . import mdl as mdl_mod
from . import mdl_build as build_mod
from . import paths as paths_mod
from . import phy as phy_mod

INCLUDES = "vtmb_includes"
CHAIN = "vtmb_chain"
CDTEXTURE = "vtmb_cdtexture"


def _text(obj, key):
    return ";".join(paths_mod.engine_paths(obj.get(key)))


def _store(obj, key, value):
    out = paths_mod.engine_paths(str(value).split(";"))
    # An emptied Animation chain is an edit, and without the key an export keeps the file's.
    if out or key == INCLUDES:
        obj[key] = out
    elif obj.get(key) is not None:
        del obj[key]


MODE_ITEMS = (
    ("unset", "Not set",
     "Leave it to the export dialog, which falls back to the animation this action came "
     "from: the file's own blocks where it had one, nothing where it did not"),
    ("keep", "Engine carries the character, as the file has it",
     "Reuse the movement blocks the file already has, unchanged. A from-scratch export, "
     "and an action added to the file as a new animation, have no blocks to keep and fit "
     "them from the keys instead"),
    ("extract", "Engine carries the character",
     "Fit new movement blocks to the root bone's path in the scene, replacing whatever "
     "the file had"),
    ("none", "Skeleton moves, engine does not",
     "Write no movement blocks and leave the motion in the keys, so the skeleton itself "
     "walks away from the origin. 1344 of the game's own animations do this"),
    ("in_place", "Nothing moves",
     "Write no movement blocks and take the net ground distance back out of the keys. "
     "The bob and sway stay, so a run cycle still runs -- on the spot"),
)


def _mode_get(action):
    v = action.get(blender_export.MODE_ATTR)
    for i, item in enumerate(MODE_ITEMS):
        if item[0] == v:
            return i
    return 0


def _mode_set(action, index):
    if index <= 0:
        if action.get(blender_export.MODE_ATTR) is not None:
            del action[blender_export.MODE_ATTR]
    else:
        action[blender_export.MODE_ATTR] = MODE_ITEMS[index][0]


def _shown_field(action, key):
    """The action's Activity or flags as the armature that the panel shows it for has them."""
    if any(o.get(blender_export.OWN_FIELDS_KEY) for o in bpy.data.objects):
        arm_obj = _active_owner(bpy.context, action) or _action_armature(bpy.context, action)
        if arm_obj is not None:
            return blender_export.action_field(arm_obj, action, key)
    return action.get(key)


def _set_shown_field(action, key, value):
    """Set it for that armature and those that share the action, less each whose sequence of it
    `_write_changed_order` made another one."""
    arm_obj = _active_owner(bpy.context, action) or _action_armature(bpy.context, action)
    if arm_obj is None:
        action[key] = value
        return
    seq = _first_sequences(arm_obj, arm_obj.get("vtmb_sequences") or (), (action,))[action]
    has_own = blender_export.own_field(arm_obj, action, key) is not None
    blender_export.set_action_field(arm_obj, action, key, value, [
        o for o, is_same in _armatures_sharing_first(arm_obj, action, seq)
        if not is_same and (has_own or blender_export.own_field(o, action, key) is not None)])


def _seq_flags(action):
    """The action's own sequence flags, else those the export keeps for it: the flags of the
    first sequence that plays its animation."""
    flags = _shown_field(action, "vtmb_seq_flags")
    if flags is not None:
        return int(flags)
    owner = _active_owner(bpy.context, action)
    arms = [o for o in ([owner] if owner is not None else bpy.data.objects)
            if o.type == "ARMATURE" and o.get("vtmb_sequences")]
    first = _action_armature(bpy.context, action)
    arms.sort(key=lambda o: (o != first, action not in blender_export.armature_actions(o)))
    for arm_obj in arms:
        name = _stash_name(arm_obj, action)
        for seq in arm_obj["vtmb_sequences"]:
            if (seq["action"] == action if seq.get("action") is not None
                    else name is not None and any(name in col for col in seq.get("blends") or ())):
                return int(seq.get("flags") or 0)
    return 0


def _loops_get(action):
    return bool(_seq_flags(action) & 1)


def _loops_set(action, value):
    flags = _seq_flags(action)
    _set_shown_field(action, "vtmb_seq_flags", (flags | 1) if value else (flags & ~1))


# The sequence-flag bits some game code reads, beside Loops. Autoplay, 0x0008, is read too and
# stays in the leftover number: this engine plays it frozen at cycle 0.
SEQ_FLAG_BITS = (
    ("vtmb_seq_snap", 0x0002, "Snap",
     "Bit 1 of the sequence flags. The blend-out timer, client.dll 1008de30, returns 0 when "
     "the sequence being switched to carries it, so switching into this one cuts with no "
     "blend. 3202 of 14012 shipped sequences set it"),
    ("vtmb_seq_delta", 0x0004, "Delta",
     "Bit 2: SlerpBones (client.dll 10088efc, engine.dll 20008670) adds this sequence's "
     "rotations and positions to the pose under it, where without it the pose is blended "
     "toward them. Only an animation authored as a difference from a base pose plays right "
     "this way, and the export cannot tell one from the other. 118 shipped sequences set "
     "it, all in the two move_and_ranged.mdl"),
    ("vtmb_seq_post", 0x0010, "Post",
     "Bit 4, read only when Delta is set: the added rotation goes on the right of the base "
     "pose's (QuaternionMA, engine.dll 20008670), where clear puts it on the left "
     "(QuaternionSM). Positions add the same either way. All 118 shipped Delta sequences "
     "set it"),
    ("vtmb_seq_not_player", 0x0100, "Not for the player",
     "Bit 8: GetSequencesForActivity (vampire.dll 10427df0, client.dll 100797e0) leaves "
     "the sequence out when the player's entity asks for one for an activity. No shipped "
     "sequence sets it"),
    ("vtmb_seq_not_npc", 0x0200, "Not for NPCs",
     "Bit 9: the same lookup leaves the sequence out when an NPC asks. The 8 shipped "
     "sequences carrying it are the knife attacks of the two knife.mdl, which only the "
     "player plays"),
    ("vtmb_seq_blend_min", 0x0400, "Blend in by the shorter time",
     "Bit 10, read off the sequence being switched to at client.dll 1008df01: set, the "
     "outgoing sequence blends out over the shorter of its own curve and this sequence's "
     "first fade-out value; clear, the longer. Seen in game 2026-08-26. No shipped "
     "sequence sets it"),
)
SEQ_FLAGS_DRAWN = 0x0001 | sum(bit for _a, bit, _n, _d in SEQ_FLAG_BITS)


def _seq_bit_get(action, bit):
    return bool(_seq_flags(action) & bit)


def _seq_bit_set(action, bit, value):
    flags = _seq_flags(action)
    _set_shown_field(action, "vtmb_seq_flags", (flags | bit) if value else (flags & ~bit))


def _seq_other_get(action):
    return _seq_flags(action) & ~SEQ_FLAGS_DRAWN


def _seq_other_set(action, value):
    flags = _seq_flags(action)
    _set_shown_field(action, "vtmb_seq_flags",
                     (flags & SEQ_FLAGS_DRAWN) | (int(value) & ~SEQ_FLAGS_DRAWN))


# What an absent key shows when no imported file can be read either, and what the no-donor
# export writes for it.
HDR_SHOWN = {"vtmb_eyeposition": (0.0, 0.0, 0.0),
             "vtmb_hull_min": blender_scratch.HULL_DEFAULT[0],
             "vtmb_hull_max": blender_scratch.HULL_DEFAULT[1]}


def _hdr_get(obj, key):
    """The key, else the imported file's value, which is what the export writes for an
    absent key, so Blender's set of all three after a one-component edit keeps the other
    two."""
    v = obj.get(key)
    if v is not None:
        return tuple(float(c) for c in v)
    got = blender_export.source_vectors(obj.get("vtmb_source")).get(
        dict(blender_export.HDR_VECTORS)[key])
    if got is None:
        return HDR_SHOWN[key]
    scale = float(obj.get("vtmb_scale", 1.0) or 1.0)
    return tuple(c * scale for c in got)


def _hdr_set(obj, key, value):
    obj[key] = [float(c) for c in value]


def _activity_get(action):
    return str(_shown_field(action, "vtmb_activity") or "")


def _activity_set(action, value):
    # Emptying the box stores the empty string rather than dropping the key: absent means
    # the scene never stated one and the sequence keeps whatever the file says, so
    # deleting it here would make clearing a donor's activity impossible.
    _set_shown_field(action, "vtmb_activity", str(value).strip())


def _activity_search(self, context, edit_text):
    """The activities this model's own sequences already claim.

    Offered rather than a table of the game's, so no list of names read out of Troika's
    files ships in the addon at all. `SUGGESTION` is what keeps the field a free string,
    which it has to stay: the format stores a name and the engine resolves it, so an
    activity no shipped model uses is still legal.
    """
    arm = _action_armature(context, self)
    if arm is None:
        obj = getattr(context, "object", None)
        arm = obj if obj is not None and obj.type == "ARMATURE" else None
    got = set()
    for seq in (arm.get("vtmb_sequences") if arm is not None else None) or ():
        name = str(seq.get("activity") or "")
        if name and (not edit_text or edit_text.lower() in name.lower()):
            got.add(name)
    return sorted(got)


def panel_action(context):
    """The action a sidebar panel is about: the Action editor's, else the object's."""
    act = getattr(context.space_data, "action", None)
    if act is not None:
        return act
    ad = context.object.animation_data if context.object is not None else None
    return ad.action if ad is not None else None


def poll_action_panel(context):
    """The sidebar panels show for an action that is VTMB's (`is_vtmb_action`)."""
    act = panel_action(context)
    return act is not None and is_vtmb_action(context, act)


MARK = "vtmb_mark"


def owning_armature(obj):
    """The armature an object belongs to, as both exports resolve it: itself, its parent when
    that is an armature, else for a mesh its first Armature modifier's object, else the one
    that the object it is parented to belongs to.  None for anything else."""
    if obj is None or obj.type == "ARMATURE":
        return obj
    if obj.parent is not None and obj.parent.type == "ARMATURE":
        return obj.parent
    if obj.type != "MESH":
        return None
    while obj is not None:
        if obj.parent is not None and obj.parent.type == "ARMATURE":
            return obj.parent
        for mo in obj.modifiers:
            if mo.type == "ARMATURE" and mo.object is not None and mo.object.type == "ARMATURE":
                return mo.object
        obj = obj.parent
    return None


def is_vtmb_armature(arm):
    """Whether the addon's panels show on this armature: its `vtmb_mark` when set, else
    whether it was imported (`vtmb_source`) or carries an Add > VTMB bone set
    (`vtmb_templates`).  Polls run on every redraw, so this stays a few lookups."""
    if arm is None or arm.type != "ARMATURE":
        return False
    mark = arm.get(MARK)
    if mark is not None:
        return bool(mark)
    return arm.get("vtmb_source") is not None or arm.get("vtmb_templates") is not None


def is_vtmb_object(obj):
    """A mesh or empty passes when its owning armature does, since neither export can write
    one that has none."""
    return is_vtmb_armature(owning_armature(obj))


def is_vtmb_action(context, act):
    return act.get("vtmb_anim_name") is not None or is_vtmb_object(context.object)


class VTMB_OT_mark_armature(bpy.types.Operator):
    """Show the VTMB panels on this armature, or hide them, whatever it carries"""
    bl_idname = "vtmb.mark_armature"
    bl_label = "Mark as a VTMB model"
    bl_options = {"REGISTER", "UNDO"}

    value: bpy.props.BoolProperty(default=True)

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE"

    def execute(self, context):
        context.object[MARK] = bool(self.value)
        self.report({"INFO"}, "%s %s a VTMB model" % (context.object.name,
                                                      "is marked" if self.value else
                                                      "is no longer marked"))
        return {"FINISHED"}


def _append(obj, key, path):
    out = paths_mod.engine_paths(list(obj.get(key) or ()) + [path])
    obj[key] = out
    return out


def _prefs(context):
    # Deferred: the package module imports this one, so at import time it is half-built.
    from . import _prefs as f
    return f(context)


def _content(context, obj):
    game_root, mods, extra = _prefs(context)
    roots = paths_mod.roots(obj.get("vtmb_source") or "", game_root, mods, extra)
    return blender_import.Content(roots) if roots else None


def arm_meshes(context, arm_obj):
    """`blender_export.armature_meshes` of the context's scene."""
    return blender_export.armature_meshes(context.scene, arm_obj)


def material_lines(context, obj, mat):
    """[(text, icon)]: where `mat` resolves, or every path tried where it resolves nowhere.

    The engine tries each of the model's material directories for each material name and
    takes the first hit, so a name no directory holds draws as the purple checkerboard.
    Only the active slot is looked up, since this runs on every redraw.
    """
    arm = owning_armature(obj)
    if arm is None:
        return [("no armature owns this mesh, so no material directories apply", "INFO")]
    name = blender_export.materials_with_imported_name(
        context, arm_meshes(context, arm), arm).get(mat, mat.name)
    stems = paths_mod.material_stems(name, blender_scratch.scene_cdtextures(arm))
    tried = [("    %s.vmt" % st, "NONE") for st in stems]
    content = _content(context, arm)
    if content is None:
        return [("no content root: set Game root in the add-on preferences", "ERROR")] + tried
    for st in stems:
        hit = content.where(st + ".vmt")
        if hit is not None:
            return [("%r resolves to %s.vmt" % (name, st), "CHECKMARK"),
                    ("    found at %s" % hit, "NONE")]
    return [("%r resolves against nothing, so the game draws it as the purple "
             "checkerboard" % name, "ERROR")] + tried


def scene_material_names(context, arm_obj):
    """Every material name an export writes for the meshes this armature owns, first-seen
    order."""
    out, meshes = [], arm_meshes(context, arm_obj)
    imported = blender_export.materials_with_imported_name(context, meshes, arm_obj)
    for o in meshes:
        for m in o.data.materials:
            if m is not None and imported.get(m, m.name) not in out:
                out.append(imported.get(m, m.name))
    return out


def skin_rows(arm_obj):
    """The skin table as rows, back out of the flattened `vtmb_skin_table` stamp."""
    return blender_export.skin_table(arm_obj)[0]


def skin_family_names(arm_obj, family):
    """The material name each skinref selects under `family`, in skinref order."""
    rows = skin_rows(arm_obj)
    mats = list(arm_obj.get("vtmb_skin_materials") or ())
    if not 0 <= family < len(rows):
        return []
    return [str(mats[r]) if 0 <= r < len(mats) else "" for r in rows[family]]


def skin_slots(context, arm_obj):
    """[(object, slot it is in now, skinref)] for every slot an import or export stamped."""
    return blender_export.skin_slots(arm_meshes(context, arm_obj), arm_obj)


def sync_skin_names(context, arm_obj):
    """`blender_export.sync_skin_table` over this armature's meshes."""
    meshes = arm_meshes(context, arm_obj)
    with blender_export.imported_material_names(context, meshes, arm_obj):
        return blender_export.sync_skin_table(arm_obj, meshes, bpy.data.materials)


def show_skin_family(context, arm_obj, family):
    """Point every stamped slot at `family`'s material. (slots moved, [names not found])."""
    with blender_export.imported_material_names(context, arm_meshes(context, arm_obj),
                                                arm_obj):
        return _show_skin_family(context, arm_obj, family)


def _show_skin_family(context, arm_obj, family):
    """`show_skin_family` under the names an export writes the materials by.

    Nothing moves when a name is not found: a slot left on another family's material
    would be read back by the export as this family's record renamed.
    """
    rows = skin_rows(arm_obj)
    mats = [str(x) for x in arm_obj.get("vtmb_skin_materials") or ()]
    plan, missing = [], []
    # Read before any slot is re-pointed, since a slot with no face is found by its name.
    moves = {o.name: blender_export.slot_moves(o)[0] for o in arm_meshes(context, arm_obj)}
    _load_family_materials(context, arm_obj, rows[family], mats)
    # Every mesh in one pass: the export inverts one row for the whole model, so a
    # half-switched scene names one texture record two ways and is refused outright.
    for o, at, r in skin_slots(context, arm_obj):
        ref = rows[family][r] if 0 <= r < len(rows[family]) else r
        name = str(mats[ref]) if 0 <= ref < len(mats) else ""
        mat = bpy.data.materials.get(name) if name else None
        if mat is None:
            missing.append(name or "record %d" % ref)
        else:
            plan.append((o, at, mat))
    if missing:
        return 0, sorted(set(missing))
    moved = 0
    for o, at, mat in plan:
        if o.data.materials[at] is not mat:
            o.data.materials[at] = mat
            moved += 1
    # Re-stamped because this is the one thing that replaces a slot's material on
    # purpose: leaving the old stamp would make the next export read every slot as renamed.
    for o in {id(o): o for o, _at, _m in plan}.values():
        blender_export.stamp_slots(o, moves.get(o.name))
    if moved:
        # A write to Mesh.materials sends no notifier, so a 3D view, the Outliner or a
        # Properties editor would go on drawing the old material until something redrew it.
        for win in context.window_manager.windows:
            for area in win.screen.areas:
                area.tag_redraw()
    arm_obj["vtmb_skin_family"] = family
    # A scene imported before the import kept them has none a slot does not show.
    blender_import.keep_skin_materials(arm_obj)
    return moved, []


def _load_family_materials(context, arm_obj, row, names):
    """The names in `row` the blend still has no material of, after loading those whose
    texture the game folders hold: Blender drops a material with no user on save."""
    gone = {names[r] for r in row if 0 <= r < len(names) and names[r]
            and bpy.data.materials.get(names[r]) is None}
    if not gone:
        return []
    return blender_import.load_skin_materials(arm_obj, gone, _content(context, arm_obj))


def _missing_text(family, missing):
    more = " and %d more" % (len(missing) - 3) if len(missing) > 3 else ""
    return ("family %d names a material the blend does not have: %s%s, and its texture is not "
            "under the game folders either. Nothing was moved. Set Game root in the addon "
            "preferences and try again, which loads it from the game, or add a material of "
            "that name" % (family, ", ".join(missing[:3]), more))


def _skin_armature(op, context):
    arm_obj = context.object
    if arm_obj is None or arm_obj.type != "ARMATURE":
        op.report({"ERROR"}, "select the model's armature")
        return None
    return arm_obj


def _write_skin_rows(arm_obj, rows, names=None):
    blender_export.write_skin_table(arm_obj, rows, names)
    blender_import.keep_skin_materials(arm_obj)


class VTMB_OT_set_skin_family(bpy.types.Operator):
    bl_idname = "vtmb.set_skin_family"
    bl_label = "Show skin family"
    bl_description = ("Point every mesh's material slots at one row of the model's skin "
                      "table. The engine picks the same row from CBaseAnimating.m_nSkin, "
                      "and 488 entities across 51 of the 108 shipped maps set a non-zero "
                      "one. The export writes texture names back through whichever row is "
                      "showing, so this is what the file records, not only what is drawn")
    bl_options = {"REGISTER", "UNDO"}

    family: bpy.props.IntProperty(name="Skin family", default=0, min=0)

    def execute(self, context):
        arm_obj = _skin_armature(self, context)
        if arm_obj is None:
            return {"CANCELLED"}
        rows = skin_rows(arm_obj)
        if not 0 <= self.family < len(rows):
            self.report({"ERROR"}, "this model carries %d skin famil%s, so there is no "
                                   "family %d" % (len(rows),
                                                  "y" if len(rows) == 1 else "ies",
                                                  self.family))
            return {"CANCELLED"}
        sync_skin_names(context, arm_obj)
        moved, missing = show_skin_family(context, arm_obj, self.family)
        if missing:
            self.report({"ERROR"}, _missing_text(self.family, missing))
            return {"CANCELLED"}
        self.report({"INFO"}, "skin family %d, %d slot(s) moved" % (self.family, moved))
        return {"FINISHED"}


def new_skin_table(context, arm_obj):
    """A one-family table over the scene's own materials, for an armature no import gave
    one. Each slot is stamped with its position, which is what the family switch reads."""
    names = []
    for o in arm_meshes(context, arm_obj):
        for m in o.data.materials:
            if m is not None and m.name not in names:
                names.append(m.name)
    for o in arm_meshes(context, arm_obj):
        if all(m is not None for m in o.data.materials):
            o["vtmb_skinrefs"] = [names.index(m.name) for m in o.data.materials]
            blender_export.stamp_slots(o)
    arm_obj["vtmb_skin_refs"] = len(names)
    arm_obj["vtmb_skin_textures"] = 0
    arm_obj["vtmb_skin_family"] = 0
    return [list(range(len(names)))], names


class VTMB_OT_add_skin_family(bpy.types.Operator):
    bl_idname = "vtmb.add_skin_family"
    bl_label = "Add skin family"
    bl_description = ("Append a skin family copied from the one showing, and show it. "
                      "Pick a material per texture position below to make it differ; a map "
                      "selects it by number, through the entity's skin key")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm_obj = _skin_armature(self, context)
        if arm_obj is None:
            return {"CANCELLED"}
        rows = skin_rows(arm_obj)
        names = None
        if not rows:
            if arm_obj.get("vtmb_skin_materials"):
                self.report({"ERROR"}, "the import stamped materials but no skin table; "
                                       "re-import the model")
                return {"CANCELLED"}
            rows, names = new_skin_table(context, arm_obj)
            if not names:
                self.report({"ERROR"}, "no mesh of this armature has a material")
                return {"CANCELLED"}
        else:
            sync_skin_names(context, arm_obj)
        fam = int(arm_obj.get("vtmb_skin_family") or 0)
        fam = fam if 0 <= fam < len(rows) else 0
        rows.append(list(rows[fam]))
        _write_skin_rows(arm_obj, rows, names)
        arm_obj["vtmb_skin_family"] = len(rows) - 1
        self.report({"INFO"}, "skin family %d added, a copy of family %d"
                              % (len(rows) - 1, fam))
        return {"FINISHED"}


class VTMB_OT_remove_skin_family(bpy.types.Operator):
    bl_idname = "vtmb.remove_skin_family"
    bl_label = "Remove skin family"
    bl_description = ("Remove one skin family. Every later family's number drops by one, "
                      "so a map entity that selected one of them now shows the family "
                      "after the one it chose, and one that selected the last falls back "
                      "to family 0")
    bl_options = {"REGISTER", "UNDO"}

    family: bpy.props.IntProperty(name="Skin family", default=0, min=0)

    def execute(self, context):
        arm_obj = _skin_armature(self, context)
        if arm_obj is None:
            return {"CANCELLED"}
        rows = skin_rows(arm_obj)
        if len(rows) < 2 or not 0 <= self.family < len(rows):
            self.report({"ERROR"}, "this model carries %d skin famil%s, and the last one "
                                   "cannot be removed" % (len(rows),
                                                          "y" if len(rows) == 1 else "ies"))
            return {"CANCELLED"}
        sync_skin_names(context, arm_obj)
        fam = int(arm_obj.get("vtmb_skin_family") or 0)
        rows.pop(self.family)
        show = fam - 1 if fam > self.family else fam
        if fam == self.family:
            show = max(0, fam - 1)
            names = [str(x) for x in arm_obj.get("vtmb_skin_materials") or ()]
            gone = _load_family_materials(context, arm_obj, rows[show], names)
            if gone:
                self.report({"ERROR"}, _missing_text(show, gone))
                return {"CANCELLED"}
        _write_skin_rows(arm_obj, rows)
        arm_obj["vtmb_skin_family"] = show
        if fam == self.family:
            show_skin_family(context, arm_obj, show)
        self.report({"INFO"}, "skin family %d removed, showing %d" % (self.family, show))
        return {"FINISHED"}


_SKIN_MATERIAL_ITEMS = []


def _skin_material_items(self, context):
    # Kept in a module list: Blender reads the strings after this returns.
    _SKIN_MATERIAL_ITEMS[:] = [(m.name, m.name, "") for m in bpy.data.materials]
    return _SKIN_MATERIAL_ITEMS


class VTMB_OT_set_skin_cell(bpy.types.Operator):
    bl_idname = "vtmb.set_skin_cell"
    bl_label = "Set skin family material"
    bl_description = ("Pick the material one skin family draws at this texture position. "
                      "Only this family changes; renaming a material in a mesh slot "
                      "instead renames it in every family that draws it")
    bl_options = {"REGISTER", "UNDO"}
    bl_property = "material"

    family: bpy.props.IntProperty(name="Skin family", default=0, min=0)
    ref: bpy.props.IntProperty(name="Texture position", default=0, min=0)
    material: bpy.props.EnumProperty(name="Material", items=_skin_material_items)

    def invoke(self, context, event):
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        arm_obj = _skin_armature(self, context)
        if arm_obj is None:
            return {"CANCELLED"}
        rows = skin_rows(arm_obj)
        if not 0 <= self.family < len(rows) or not 0 <= self.ref < len(rows[self.family]):
            self.report({"ERROR"}, "no skin family %d with a texture position %d"
                        % (self.family, self.ref))
            return {"CANCELLED"}
        if not self.material or bpy.data.materials.get(self.material) is None:
            self.report({"ERROR"}, "no material named %r" % self.material)
            return {"CANCELLED"}
        sync_skin_names(context, arm_obj)
        rows, names, _nfile = blender_export.skin_table(arm_obj)
        rec = next((k for k, n in enumerate(names) if n == self.material), None)
        if rec is None:
            rec = len(names)
            names.append(self.material)
        was = rows[self.family][self.ref]
        rows[self.family][self.ref] = rec
        _write_skin_rows(arm_obj, rows, names)
        if self.family == int(arm_obj.get("vtmb_skin_family") or 0):
            show_skin_family(context, arm_obj, self.family)
        self.report({"INFO"}, "skin family %d draws %s at position %d, was %s"
                              % (self.family, self.material, self.ref,
                                 names[was] if 0 <= was < len(names) else "nothing"))
        return {"FINISHED"}


def _ref_users(context, arm_obj):
    """{skinref: [object name]} for the slots that show each position."""
    out = {}
    for o, _at, r in skin_slots(context, arm_obj):
        if o.name not in out.setdefault(r, []):
            out[r].append(o.name)
    return out


def draw_skin_families(lay, arm_obj, context=None):
    """One row per skin family with the one on screen marked, then the shown family's
    material at each position a mesh draws, each a picker. A position no mesh shows is
    left out: on temple_guard skinrefs 9 to 11 are in every row and no mesh uses one.
    """
    rows = skin_rows(arm_obj)
    active = int(arm_obj.get("vtmb_skin_family") or 0)
    if not rows:
        lay.label(text="no skin table yet; Add skin family makes one from the materials",
                  icon="INFO")
        lay.operator("vtmb.add_skin_family", icon="ADD")
        return
    box = lay.box()
    for f in range(len(rows)):
        row = box.row(align=True)
        op = row.operator("vtmb.set_skin_family", text="",
                          icon="RADIOBUT_ON" if f == active else "RADIOBUT_OFF")
        op.family = f
        row.label(text="skin %d" % f)
        row.label(text=", ".join(n for n in skin_family_names(arm_obj, f) if n)[:64])
        if len(rows) > 1:
            op = row.operator("vtmb.remove_skin_family", text="", icon="X")
            op.family = f
    if context is not None and 0 <= active < len(rows):
        users = _ref_users(context, arm_obj)
        named = len({n for v in users.values() for n in v}) > 1
        names = skin_family_names(arm_obj, active)
        col = lay.box().column(align=True)
        col.label(text="skin %d draws" % active)
        for r in sorted(users):
            if not 0 <= r < len(names):
                continue
            row = col.row(align=True)
            op = row.operator("vtmb.set_skin_cell", text=names[r] or "(none)",
                              icon="MATERIAL")
            op.family = active
            op.ref = r
            if named:
                row.label(text=", ".join(users[r])[:48])
    lay.operator("vtmb.add_skin_family", icon="ADD")


class VTMB_PT_skin_families(bpy.types.Panel):
    bl_label = "VTMB skin families"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return is_vtmb_armature(context.object)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_skin_families(self.layout, context.object, context)


CLOTH = "vtmb_cloth"
CLOTH_NUMBERS = (
    ("sigma", "Sigma", 0.0, 1000.0,
     "The stiffness the solver divides by. It is the one number the corpus gives no rule "
     "for -- 118654 of 118654 springs fix the mass split and both spring groups follow "
     "from the faces, so a preset supplies this and nothing derives it"),
    ("slack", "Slack", 0.0, 4.0,
     "The rest length as a fraction of the measured distance. Below 1 the sheet is pulled "
     "taut, above 1 it hangs"),
    ("scale", "Scale", 0.0, 1000.0,
     "The object's own +0x00 float, which the solver multiplies its step by"),
)
CLOTH_CAP = 8192                # counting group members is O(verts) and draw() runs per redraw


def _record_cloth_settings(setter, is_box=False):
    """`setter`, a property's, that also records the settings it changed on the vertices of the
    cloth the panel shows. The Cloth box is that of every garment on the object, and a garment
    that a join brought keeps its settings when it is clicked. Those of a joined garment's file
    stay always."""
    @functools.wraps(setter)
    def set_and_record(obj, value):
        record_cloth_settings_set_by_script(obj)
        setter(obj, value)
        if obj.type == "MESH" and obj.library is None and obj.data.library is None:
            blender_export.mark_as_cut_from_rigid_faces(obj)
            if is_box:
                put_box_in_cloth_records(obj)
                _put_cloth_records(obj, _numbers_of_cloths(obj), True)
            else:
                _put_cloth_records(obj, [_shown_cloth(obj)], False)
    return set_and_record


def put_box_in_cloth_records(obj):
    """Gives each record on the mesh of `obj` the state of its Cloth box. Where there are several,
    one with settings that no cloth of `obj` has stays as a joined garment's."""
    me, is_on = obj.data, _cloth_get(obj, CLOTH)
    own = list(obj.get(blender_export.CLOTH_RECORDS_KEY) or ())
    at = len(blender_export.CLOTH_RECORD_PREFIX)
    for name in blender_export._cloth_records(me) if me.users == 1 else ():
        new = "%s%d%s" % (name[:at], int(name[at]) // 2 * 2 + is_on, name[at + 1:])
        if name == blender_export.RECORD_OF_UNTICKED_GARMENT and is_on:
            me.attributes.remove(me.attributes[name])
            own = [x for x in own if x != name]
        elif name not in (new, blender_export.RECORD_OF_SEVERAL_OBJECTS):
            if new in me.attributes:
                blender_export.put_cloth_record(obj, 0, {vi for vi, x in enumerate(
                    blender_export.values_in_any_mode(me, name)) if x}, (), new)
            else:
                me.attributes[name].name = new
            own = [new if x == name else x for x in own]
    if len(blender_export._cloth_records(me)) > 1:
        now = {blender_export._cloth_record(obj, nth) for nth in _numbers_of_cloths(obj)}
        own = [x for x in own if x in now]
    if blender_export.CLOTH_RECORDS_KEY in obj:
        obj[blender_export.CLOTH_RECORDS_KEY] = list(dict.fromkeys(own))


def record_cloth_settings_set_by_script(obj):
    """Records the Cloth box and settings of `obj` as the panel does where they were set without
    it. A garment joined to `obj` since the last record keeps its own, since the script can have
    run before the join."""
    if (blender_export.RECORDED_SETTINGS_KEY not in obj or obj.type != "MESH"
            or obj.library is not None or obj.data.library is not None):
        return
    was = blender_export._plain(obj[blender_export.RECORDED_SETTINGS_KEY])
    now = blender_export.cloth_settings(obj)
    if was == now:
        return
    blender_export.mark_as_cut_from_rigid_faces(obj)
    numbers = _numbers_of_cloths(obj)
    new_garments = set(blender_export.names_of_garments(obj)).difference(
        obj[blender_export.RECORDED_GARMENTS_KEY])
    if new_garments:
        models = blender_export.values_in_any_mode(obj.data, blender_export.MODEL_ATTR)
        kept = {vi for vi, number in enumerate(models) if str(number) in new_garments}.union(
            *blender_export.joined_cloth_records(obj).values())
        for nth in numbers:
            blender_export.put_cloth_record(obj, nth, _vertices_of_cloth(obj, nth), kept)
        records = {blender_export._cloth_record(obj, nth) for nth in numbers}
        obj[blender_export.CLOTH_RECORDS_KEY] = [
            x for x in obj[blender_export.CLOTH_RECORDS_KEY] if x in records]
        return
    changed = {k for k in was.keys() | now.keys() if was.get(k) != now.get(k)}
    for nth in numbers:
        if any(blender_scratch.cloth_mod.nth_cloth_name(name, nth) in changed for name in (
                *blender_export.CLOTH_SETTING_KEYS, "vtmb_cloth_flip")):
            _put_cloth_records(obj, [nth], False)
    if CLOTH in changed:
        put_box_in_cloth_records(obj)
        _put_cloth_records(obj, numbers, True)
    # Nothing was recorded where a setting is that of a cloth `obj` lacks.
    blender_export.keep_records_of_cloth_settings([obj])


def _vertices_joined_garments_keep(obj, nth):
    """The vertices of the garments joined to `obj` that aren't on its `nth` cloth as the panel
    shows it: all of them where `obj` has a cloth of its own there, and otherwise those of the
    garments that no pin or particle of that cloth is on."""
    joined = blender_export.joined_cloth_records(obj).values()
    if not joined:
        return set()
    every = set().union(*joined)
    stamps = blender_export.values_in_any_mode(
        obj.data, blender_scratch.cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
    stamped = {vi for vi, stamp in enumerate(stamps) if stamp}
    pinned = blender_scratch.pins_and_vertices_they_join(obj, nth)[0]
    own_pins, held = blender_scratch.pins_and_vertices_they_join(obj, nth, every | stamped)
    if held - own_pins or stamped - pinned - every:
        return every
    return set().union(*(vs for vs in joined if vs.isdisjoint(pinned | stamped)))


def _put_cloth_records(obj, numbers, is_kept_on_joined):
    """Records the settings of the cloths `numbers` of `obj` on their vertices, but not on those of
    a joined garment that has its file's settings, nor on one with a record of its own that the
    panel doesn't show, or with `is_kept_on_joined` on any."""
    me = obj.data
    models = blender_export.values_in_any_mode(me, blender_export.MODEL_ATTR)
    joined = set().union(*blender_export.joined_cloth_records(obj).values())
    for nth in numbers:
        kept = joined if is_kept_on_joined else _vertices_joined_garments_keep(obj, nth)
        own = 0, me.get(blender_export.MODEL_ATTR), blender_export._model_of_settings(obj, nth)
        others = {vi for vi, number in enumerate(models) if number not in own}
        blender_export.put_cloth_record(obj, nth, _vertices_of_cloth(obj, nth), kept | (
            others and others - blender_export._recorded_vertices(obj)))
        unrecorded = (others and not obj.get(CLOTH)
                      and others - blender_export._recorded_vertices(obj))
        if unrecorded:
            blender_export.put_cloth_record(obj, nth, unrecorded, (),
                                            blender_export.RECORD_OF_UNTICKED_GARMENT)


@bpy.app.handlers.persistent
def record_cloth_settings_of_selected(_scene, depsgraph):
    """Selecting an object to join it comes here first, and the join drops what a script set. The
    join comes here too, so that what a script sets later is for the joined garments as well."""
    if blender_export.is_export_running():
        return
    is_mesh_updated = depsgraph.id_type_updated("MESH")
    for obj in bpy.context.view_layer.objects.selected:
        record_cloth_settings_set_by_script(obj)
        if is_mesh_updated and obj.mode == "OBJECT":
            blender_export.keep_records_of_cloth_settings([obj])


@bpy.app.handlers.persistent
def record_cloth_settings_after_load(*_args):
    """Records the settings that an earlier version of the add-on left on objects alone. An
    imported object without a pin group lacks settings, which the export takes from the file."""
    named = blender_scratch.cloth_mod.nth_cloth_name
    for obj in bpy.data.objects:
        if (obj.type != "MESH" or CLOTH not in obj or blender_export.CLOTH_RECORDS_KEY in obj
                or obj.library is not None or obj.data.library is not None):
            continue
        is_imported = "vtmb_cloth_particle" in obj.data.attributes
        numbers = [nth for nth in blender_scratch.numbers_of_cloths(obj)
                   if (not is_imported or named("vtmb_cloth_pin_group", nth) in obj)
                   and not blender_export._has_settings_from_before_join(obj, nth)]
        _put_cloth_records(obj, numbers, True)


@bpy.app.handlers.persistent
def record_cloth_settings_after_undo(*_args):
    """Undo in Edit Mode takes the record off the mesh and leaves the object's settings."""
    obj = bpy.context.view_layer.objects.active
    names = obj.get(blender_export.CLOTH_RECORDS_KEY) if obj and obj.mode == "EDIT" else None
    if names and names[0] not in obj.data.attributes:
        _put_cloth_records(obj, _numbers_of_cloths(obj), False)


def _cloth_get(obj, key):
    return bool(obj.get(key))


def _cloth_on_set(obj, value):
    """Stores 0 rather than deleting the key: absent is a scene imported before the import
    stamped it, which the export refuses, and 0 is the box unticked, which removes it.
    Ticking also takes off the attribute an export marked the unticked cloth's vertices with."""
    obj[CLOTH] = 1 if value else 0
    obj.pop(blender_export.CLOTH_UNTICKED_KEY, None)
    me, name = obj.data, blender_export.BOX_OFF_ATTR
    if value and obj.type == "MESH" and me.library is None and name in me.attributes:
        me.attributes.remove(me.attributes[name])


_PRESET_ITEMS = []              # Blender frees a dynamic items list it does not own


def _preset_names():
    return [""] + sorted(blender_scratch.cloth_mod.PRESETS)


def _cloth_preset_items(self, context):
    del _PRESET_ITEMS[:]
    # An item with an empty identifier is drawn as a heading, which can't be picked.
    _PRESET_ITEMS.append(("NONE", "None", "The three numbers come from the overrides below. "
                                          "Without them they are 1, 0.5 and 1"))
    _PRESET_ITEMS.extend((k, k, "") for k in sorted(blender_scratch.cloth_mod.PRESETS))
    return _PRESET_ITEMS


SHOWN_CLOTH_KEY = "vtmb_shown_cloth"
_SHOWN_CLOTH_ITEMS = []         # as `_PRESET_ITEMS`
# (`_cloth_numbers_key`'s, the numbers of the cloths) of the object the panel was last drawn for.
_drawn_cloth_numbers = [None, None]


def _cloth_numbers_key(obj):
    me = obj.data
    return (obj.as_pointer(), me.as_pointer(), obj.mode, len(me.vertices), len(me.attributes),
            len(obj.vertex_groups), len(obj.keys()))


def _numbers_of_cloths(obj):
    """`blender_scratch.numbers_of_cloths`, which reads every vertex, as the last draw has it.
    Blender reads the panel's properties after the draw too."""
    if _drawn_cloth_numbers[0] == _cloth_numbers_key(obj):
        return _drawn_cloth_numbers[1]
    return blender_scratch.numbers_of_cloths(obj)


def _shown_cloth(obj):
    """The `nth` of `cloth.nth_cloth_name` of the cloth the panel shows of `obj`."""
    numbers = _numbers_of_cloths(obj)
    nth = obj.get(SHOWN_CLOTH_KEY)
    return nth if nth in numbers else numbers[0]


def _shown_cloth_items(self, context):
    named = blender_scratch.cloth_mod.nth_cloth_name
    _SHOWN_CLOTH_ITEMS[:] = [
        (str(nth), "Cloth %d" % (i + 1), "The cloth whose pins are in the vertex group %r" % str(
            self.get(named("vtmb_cloth_pin_group", nth))
            or named(blender_scratch.PIN_GROUP, nth)), nth)
        for i, nth in enumerate(_numbers_of_cloths(self))]
    return _SHOWN_CLOTH_ITEMS


def _vertices_of_cloth(obj, nth):
    """The vertices of the `nth` cloth of `obj`, or None where that has one cloth. One made in
    Blender has those that edges join to its pins."""
    if len(_numbers_of_cloths(obj)) == 1:
        return None
    stamps = blender_export.values_in_any_mode(
        obj.data, blender_scratch.cloth_mod.nth_cloth_name("vtmb_cloth_particle", nth))
    return {vi for vi, stamp in enumerate(stamps) if stamp} or (
        blender_scratch.pins_and_vertices_they_join(obj, nth)[1])


def _cloth_name(obj, name):
    """`name`, a key, attribute or vertex group of the cloth the panel shows of `obj`."""
    return blender_scratch.cloth_mod.nth_cloth_name(name, _shown_cloth(obj))


def _cloth_pin_group(obj):
    return str(obj.get(_cloth_name(obj, "vtmb_cloth_pin_group"))
               or _cloth_name(obj, blender_scratch.PIN_GROUP))


def _preset_get(obj):
    names = _preset_names()
    v = str(obj.get(_cloth_name(obj, "vtmb_cloth_preset")) or "")
    return names.index(v) if v in names else 0


def _preset_set(obj, value):
    names = _preset_names()
    v = names[value] if 0 <= value < len(names) else ""
    key = _cloth_name(obj, "vtmb_cloth_preset")
    if v:
        obj[key] = v
    elif key in obj:
        del obj[key]


def _cloth_pin_group_set(obj, value):
    value, key = value.strip(), _cloth_name(obj, "vtmb_cloth_pin_group")
    if value and value != _cloth_name(obj, blender_scratch.PIN_GROUP):
        obj[key] = value
    elif key in obj:
        del obj[key]


def _cloth_num_on(obj, k, value):
    key = _cloth_name(obj, "vtmb_cloth_%s" % k)
    if not value:
        if key in obj:
            del obj[key]
        return
    if key in obj:
        return
    # Turning an override on seeds it with what the preset was already resolving to, so
    # the number never jumps when the checkbox is ticked.
    numbers = cloth_numbers(obj)[0]
    at = [n[0] for n in CLOTH_NUMBERS].index(k)
    obj[key] = float(numbers[at]) if numbers else 0.0


def cloth_numbers(obj):
    """(sigma, slack, scale) as the export will resolve them, and which of the three are
    overridden on this object."""
    keys = [_cloth_name(obj, "vtmb_cloth_%s" % k) for k, _l, _lo, _hi, _d in CLOTH_NUMBERS]
    over = tuple(key in obj for key in keys)
    preset = str(obj.get(_cloth_name(obj, "vtmb_cloth_preset")) or "") or None
    if preset is not None and preset not in blender_scratch.cloth_mod.PRESETS:
        return None, over
    return blender_scratch.cloth_mod.resolve(preset, *map(obj.get, keys)), over


def cloth_flips(obj):
    """(vertices the flip attribute sets, total), or None where the object's flag covers
    the whole mesh. Bit 15 of `+0x34` negates that vertex's normal and 63 of the 84
    shipped meshes set it on some vertices and not others, so the import stamps it per
    vertex; Blender's own attribute editing is what edits one."""
    me = obj.data
    att = me.attributes.get(_cloth_name(obj, "vtmb_cloth_flip"))
    if att is None or len(att.data) != len(me.vertices):
        return None
    buf = [0] * len(me.vertices)
    att.data.foreach_get("value", buf)
    on_it = _vertices_of_cloth(obj, _shown_cloth(obj))
    if on_it is not None:
        buf = [buf[vi] for vi in on_it]
    return sum(1 for v in buf if v), len(buf)


def cloth_sigmas(obj):
    """(lowest, highest, edges) the per-edge sigma attribute holds, or None where the
    object has none. 28 of the 59 shipped row-0 objects vary sigma spring by spring, and
    group 0 is the face list's edge set, so the import stamps one float per edge; the
    number below is the whole-object override and writing it flattens them."""
    me = obj.data
    att = me.attributes.get(_cloth_name(obj, "vtmb_cloth_sigma"))
    if (att is None or att.domain != "EDGE" or len(att.data) != len(me.edges)
            or not len(me.edges)):
        return None
    buf = [0.0] * len(me.edges)
    att.data.foreach_get("value", buf)
    if len(_numbers_of_cloths(obj)) > 1:
        # The edges of the others have no value under this one's name.
        buf = [x for x in buf if x != blender_scratch.cloth_mod.SIGMA_UNSET]
    return (min(buf), max(buf), len(buf)) if buf else None


def _settings_of_joined_garments(obj):
    """`blender_export._settings_in_record`'s of each garment that a join brought to `obj`."""
    own = obj.get(blender_export.CLOTH_RECORDS_KEY) or ()
    return [blender_export._settings_in_record(obj, x)
            for x in blender_export._cloth_records(obj.data)
            if x not in own and x != blender_export.RECORD_OF_SEVERAL_OBJECTS]


def _pin_count_inputs(obj, nth, pinned):
    """What the count of pins is made from, for comparison at the next redraw."""
    me = obj.data
    groups = {settings["vtmb_cloth_pin_group"]
              for settings, _is_box_on in _settings_of_joined_garments(obj)}
    groups -= {None, _cloth_pin_group(obj)}
    in_file = map(obj.get, (
        "vtmb_orig_co", blender_export.HOME_UV_KEY,
        blender_scratch.cloth_mod.nth_cloth_name(blender_export.HOME_PARTICLE_KEY, nth)))
    marked_group = blender_scratch.cloth_mod.nth_cloth_name(blender_export.MARKED_GROUP_KEY, nth)
    # The settings say which joined garment gets a cloth, and nothing on a mesh without one.
    has_joined = bool(blender_export.joined_cloth_records(obj) or {
        *(blender_scratch._point_ints(me, blender_export.MODEL_ATTR) or ())}
                      - {0, me.get(blender_export.MODEL_ATTR)})
    return (nth, pinned, _cloth_pin_group(obj), obj.get(marked_group), len(me.polygons),
            len(me.edges), len(_numbers_of_cloths(obj)),
            me.get(blender_export.MODEL_ATTR), bool(obj.get(CLOTH)), {
                k: v for k, v in obj.items() if has_joined and k.startswith("vtmb_cloth")
                and isinstance(v, (int, float, str))},
            [(x, blender_export._vertices_in_group(obj, x)) for x in sorted(groups)],
            [bytes(memoryview(x)) if x else None for x in in_file],
            # The name of a record holds the settings.
            [(att.name if has_joined or not att.name.startswith(blender_export.CLOTH_RECORD_PREFIX)
              else "", blender_export._read_attribute(att)[2].tobytes())
             for att in me.attributes
             if att.name.startswith(("vtmb_", "position", ".corner_vert"))
             and att.data_type in blender_export._ATTRIBUTE_FIELDS])


# The last inputs and their count, so that a redraw with nothing changed doesn't count again.
_last_pin_count = [None, None]


def cloth_pins(obj):
    """(the particles that the next export pins, those and the vertices that pin nothing, the pins
    with a vertex taken out of the group, those on joined garments that get a cloth of their own),
    (None, vertices, 0, 0) on a mesh over CLOTH_CAP or in Edit Mode, or None where the object has
    no such group."""
    me = obj.data
    if obj.vertex_groups.get(_cloth_pin_group(obj)) is None:
        return None
    if len(me.vertices) > CLOTH_CAP or obj.mode == "EDIT":
        return None, len(me.vertices), 0, 0
    nth = _shown_cloth(obj)
    pinned = blender_scratch._pinned_vertices(obj, nth)
    inputs = _pin_count_inputs(obj, nth, pinned)
    if _last_pin_count[0] != inputs:
        left_out, leaving = blender_export.pins_left_out_of_cloth(obj, nth, pinned)
        on_it = _vertices_of_cloth(obj, nth)
        _last_pin_count[:] = inputs, (
            *blender_scratch.num_pinned_particles(obj, nth, pinned, left_out),
            blender_scratch.num_pinned_particles(obj, nth, pinned, pinned - leaving)[0],
            len(me.vertices) - len(pinned) if on_it is None else len(on_it - pinned))
    n, num_taken_out, num_leaving, num_free = _last_pin_count[1]
    return n, n + num_free, num_taken_out, num_leaving


def draw_cloth(lay, obj):
    lay.prop(obj, "vtmb_cloth_on")
    if CLOTH in obj and not obj[CLOTH]:
        lay.label(text="the export writes the cloth of a joined garment that had its box ticked"
                  if any(is_box_on for _settings, is_box_on in _settings_of_joined_garments(obj))
                  else "no cloth written; an imported model's cloth object is removed")
    if not obj.get(CLOTH):
        return
    _drawn_cloth_numbers[:] = _cloth_numbers_key(obj), blender_scratch.numbers_of_cloths(obj)
    if len(_drawn_cloth_numbers[1]) > 1:
        lay.prop(obj, "vtmb_cloth_shown")
    if obj.data.library is not None:
        lay.label(text="linked mesh: these settings are lost if you join it", icon="INFO")
    lay.prop(obj, "vtmb_cloth_preset_name")
    lay.prop_search(obj, "vtmb_cloth_pin_text", obj, "vertex_groups")
    flips = cloth_flips(obj)
    if flips is None:
        lay.prop(obj, "vtmb_cloth_flip_on")
    else:
        lay.label(text="Flip normals: %d of %d vertices" % flips)
        lay.label(text="edited per vertex, in the %s attribute"
                       % _cloth_name(obj, "vtmb_cloth_flip"))
    numbers, over = cloth_numbers(obj)
    if numbers is None:
        lay.label(text="preset %r is not one of the %d"
                       % (str(obj.get(_cloth_name(obj, "vtmb_cloth_preset"))),
                          len(blender_scratch.cloth_mod.PRESETS)), icon="ERROR")
        return
    sigmas = cloth_sigmas(obj)
    if sigmas is not None:
        lay.label(text="Sigma: %g to %g over %d edges" % sigmas)
        lay.label(text="edited per edge, in the %s attribute; the number "
                       "below overrides all of them" % _cloth_name(obj, "vtmb_cloth_sigma"))
    for i, (k, label, _lo, _hi, _desc) in enumerate(CLOTH_NUMBERS):
        row = lay.row(align=True)
        row.prop(obj, "vtmb_cloth_%s_on" % k, text="")
        if over[i]:
            row.prop(obj, "vtmb_cloth_%s_num" % k, text=label)
        else:
            sub = row.row()
            sub.enabled = False
            sub.label(text="%s  per edge, whatever the preset" % label
                      if k == "sigma" and sigmas is not None
                      else "%s  %g" % (label, numbers[i]))
    group = _cloth_pin_group(obj)
    pins = cloth_pins(obj)
    if pins is None:
        lay.label(text="no vertex group %r" % group, icon="ERROR")
    elif pins[0] is None:
        lay.label(text="%r is not counted in Edit Mode" % group if obj.mode == "EDIT" else
                  "%r is not counted on a mesh over %d vertices" % (group, CLOTH_CAP))
    elif pins[0] == 0 and blender_scratch._pinned_vertices(obj, _shown_cloth(obj)):
        lay.label(text="%r pins nothing that moves, so this cloth isn't written" % group,
                  icon="ERROR")
    elif pins[0] == 0:
        lay.label(text="%r is empty -- every particle would be free" % group, icon="ERROR")
    elif pins[0] == pins[1]:
        lay.label(text="%r pins all %d -- nothing would move" % (group, pins[1]),
                  icon="ERROR")
    else:
        lay.label(text="%d pinned, %d free" % (pins[0], pins[1] - pins[0]))
        if pins[2]:
            lay.label(text="%d still pinned by one vertex with others out" % pins[2],
                      icon="ERROR")
            lay.label(text="a pin's vertices can lie up to 0.1 units apart")
        lay.label(text="a changed pin set regenerates the springs and the mass split")
    if pins and pins[3]:
        lay.label(text="%d more on joined garments, which get a cloth each at the export" % pins[3])


class VTMB_PT_cloth(bpy.types.Panel):
    bl_label = "VTMB cloth"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        o = context.object
        return (o is not None and o.type == "MESH" and not o.get("vtmb_phy_hull")
                and is_vtmb_object(o))

    def draw(self, context):
        self.layout.use_property_split = False
        draw_cloth(self.layout, context.object)


def accessories_of(arm_obj):
    """(attachment empties, {set ordinal: [box empties]}, {set ordinal: name}) for drawing.

    The export's own grouping, so what the panel counts is what the file will carry.
    """
    return blender_export.accessory_objects(arm_obj)


class VTMB_OT_add_attachment(bpy.types.Operator):
    bl_idname = "vtmb.add_attachment"
    bl_label = "Add attachment"
    bl_description = ("Mount point on the active bone. 495 shipped characters carry theirs "
                      "as attachment '0' on Bip01 R Hand")
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty(name="Name", default="0")

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "ARMATURE"
                and context.active_bone is not None)

    def execute(self, context):
        arm_obj, bone = context.object, context.active_bone
        obj = bpy.data.objects.new("%s.%s" % (arm_obj.name, self.name), None)
        obj.empty_display_type = "ARROWS"
        obj.empty_display_size = 1.0
        _link_beside(arm_obj, obj)
        obj.parent = arm_obj
        obj.parent_type = "BONE"
        obj.parent_bone = bone.name
        obj.matrix_parent_inverse = mathutils.Matrix.Translation((0.0, -bone.length, 0.0))
        obj.matrix_basis = mathutils.Matrix.Identity(4)
        obj["vtmb_attachment"] = self.name
        obj["vtmb_attachment_type"] = 0
        return {"FINISHED"}


class VTMB_OT_add_hitbox(bpy.types.Operator):
    bl_idname = "vtmb.add_hitbox"
    bl_label = "Add hitbox"
    bl_description = ("Axis-aligned box on the active bone, in the named set. Group is the "
                      "Source hit group and nothing in the file derives it")
    bl_options = {"REGISTER", "UNDO"}

    # An enum over the eight groups both reference trees name and the corpus uses. 8 and 9
    # ship on `mingxiao.mdl` alone and have no name anywhere, so they are reachable by
    # typing the number into the box's own panel and not from here.
    group: bpy.props.EnumProperty(
        name="Group", default="0",
        items=[(str(g), "%d -- %s" % (g, mdl_mod.hitgroup_name(g)), "") for g in range(8)])
    set_index: bpy.props.IntProperty(name="Set", default=0, min=0)
    set_name: bpy.props.StringProperty(
        name="Set name", default="default",
        description="Only used where the set does not exist yet. 4444 of the 4445 shipped "
                    "models call theirs 'default'; mingxiao.mdl is the one with seven")

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "ARMATURE"
                and context.active_bone is not None)

    def execute(self, context):
        arm_obj, bone = context.object, context.active_bone
        _attach, boxes, names = accessories_of(arm_obj)
        if self.set_index not in names:
            root = bpy.data.objects.new("%s.%s" % (arm_obj.name, self.set_name), None)
            root.empty_display_type = "PLAIN_AXES"
            _link_beside(arm_obj, root)
            root.parent = arm_obj
            root["vtmb_hitboxset"] = self.set_name
            root["vtmb_hitboxset_index"] = self.set_index
        group = int(self.group)
        obj = bpy.data.objects.new(
            "%s.%s" % (arm_obj.name, mdl_mod.hitgroup_name(group)), None)
        obj.empty_display_type = "CUBE"
        obj.empty_display_size = 1.0
        _link_beside(arm_obj, obj)
        obj.parent = arm_obj
        obj.parent_type = "BONE"
        obj.parent_bone = bone.name
        obj.matrix_parent_inverse = mathutils.Matrix.Translation((0.0, -bone.length, 0.0))
        # Half the bone's own length, so a new box is visible without being the whole model.
        h = max(bone.length, 1e-4) * 0.5
        obj.matrix_basis = mathutils.Matrix.Diagonal((h, h, h, 1.0))
        obj["vtmb_hitbox_group"] = group
        obj["vtmb_hitboxset_index"] = self.set_index
        return {"FINISHED"}


def _volume_target(context, op):
    """(armature, bone, scale) the two cloth-volume operators act on, or None, reported.

    A donor armature without `vtmb_cloth_volumes` has its file's volumes carried, so an
    empty added there would be read by no export.
    """
    arm_obj = context.object
    if arm_obj.get("vtmb_source") and not arm_obj.get("vtmb_cloth_volumes"):
        op.report({"ERROR"}, "this armature was imported before cloth volumes were drawn, "
                             "or one names a bone it has not got, so the export carries the "
                             "file's own volumes and would not read a new one. Import the "
                             "file again")
        return None
    bone = arm_obj.data.bones.get(context.active_bone.name)
    if bone is None:
        op.report({"ERROR"}, "bone %r is not in the armature yet; leave Edit mode first"
                  % context.active_bone.name)
        return None
    return arm_obj, bone, float(arm_obj.get("vtmb_scale", 1.0) or 1.0)


def _volume_mesh(arm_obj, model):
    """The mesh object an export would append as model `model`, None for a model of the file."""
    m = _source_mdl(arm_obj)
    if m is None:
        return None
    objs = blender_export.new_model_objects(m, arm_obj["vtmb_source"], arm_obj)
    past = model - sum(len(bp.models) for bp in m.bodyparts)
    return objs[past] if 0 <= past < len(objs) else None


def _draw_volume_op(op, context):
    lay = op.layout
    lay.prop(op, "model")
    mesh = _volume_mesh(context.object, op.model)
    if mesh is not None:
        lay.label(text="mesh object %s" % mesh.name, icon="MESH_DATA")
    lay.prop(op, "radius")


def _next_volume(arm_obj, model, mesh, key):
    """One past the highest `key` ordinal on that model, so a new volume never shares a slot."""
    used = [int(o[key]) for o in arm_obj.children_recursive if o.get(key) is not None
            and (o.get("vtmb_cloth_volume_model") == model or mesh is not None
                 and o.get(blender_export.VOLUME_MESH_KEY) == mesh)]
    return max(used, default=-1) + 1


def _volume_empty(arm_obj, bone, label, radius, scale, model, mesh, at):
    obj = bpy.data.objects.new(label, None)
    obj.empty_display_type = "SPHERE"
    obj.empty_display_size = radius * scale
    _link_beside(arm_obj, obj)
    obj.parent = arm_obj
    obj.parent_type = "BONE"
    obj.parent_bone = bone.name
    obj.matrix_parent_inverse = mathutils.Matrix.Translation((0.0, -bone.length, 0.0))
    obj.matrix_basis = mathutils.Matrix.Translation(at)
    obj["vtmb_cloth_volume_model"] = model
    obj["vtmb_cloth_radius"] = radius
    obj["vtmb_cloth_added"] = True
    obj[blender_export.VOLUME_SPACE_KEY] = "model"
    if mesh is not None:
        obj[blender_export.VOLUME_MESH_KEY] = mesh
    return obj


_VOLUME_MODEL = ("The flat model index, which is the vtmb_index of that model's object. New "
                 "mesh objects take the indices after the file's last model, by name, and "
                 "the volume follows the one it is added to. A volume collides with every "
                 "cloth object of the whole file, whichever model carries it")


class VTMB_OT_add_cloth_capsule(bpy.types.Operator):
    bl_idname = "vtmb.add_cloth_capsule"
    bl_label = "Add cloth capsule"
    bl_description = ("Cloth collision capsule along the active bone, as two sphere "
                      "empties, one per end. Every shipped capsule has both ends on one bone")
    bl_options = {"REGISTER", "UNDO"}

    model: bpy.props.IntProperty(name="Model", default=0, min=0, description=_VOLUME_MODEL)
    radius: bpy.props.FloatProperty(
        name="Radius", default=3.43, min=1e-3,
        description="In model units. The median over the 227 shipped capsules is 3.43")

    def draw(self, context):
        _draw_volume_op(self, context)

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "ARMATURE"
                and context.active_bone is not None)

    def execute(self, context):
        got = _volume_target(context, self)
        if got is None:
            return {"CANCELLED"}
        arm_obj, bone, scale = got
        mesh = _volume_mesh(arm_obj, self.model)
        on = "m%d" % self.model if mesh is None else mesh.name
        k = _next_volume(arm_obj, self.model, mesh, "vtmb_cloth_capsule")
        for end, y in enumerate((0.0, bone.length)):
            obj = _volume_empty(arm_obj, bone, "%s.%s.capsule%d.%d"
                                % (arm_obj.name, on, k, end),
                                self.radius, scale, self.model, mesh, (0.0, y, 0.0))
            obj["vtmb_cloth_capsule"] = k
            obj["vtmb_cloth_capsule_end"] = end
        return {"FINISHED"}


class VTMB_OT_add_cloth_sphere(bpy.types.Operator):
    bl_idname = "vtmb.add_cloth_sphere"
    bl_label = "Add cloth sphere"
    bl_description = "Cloth collision sphere at the active bone's head"
    bl_options = {"REGISTER", "UNDO"}

    model: bpy.props.IntProperty(name="Model", default=0, min=0, description=_VOLUME_MODEL)
    radius: bpy.props.FloatProperty(
        name="Radius", default=4.40, min=1e-3,
        description="In model units. The median over the 30 shipped spheres is 4.40")

    def draw(self, context):
        _draw_volume_op(self, context)

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "ARMATURE"
                and context.active_bone is not None)

    def execute(self, context):
        got = _volume_target(context, self)
        if got is None:
            return {"CANCELLED"}
        arm_obj, bone, scale = got
        mesh = _volume_mesh(arm_obj, self.model)
        on = "m%d" % self.model if mesh is None else mesh.name
        k = _next_volume(arm_obj, self.model, mesh, "vtmb_cloth_sphere")
        obj = _volume_empty(arm_obj, bone, "%s.%s.sphere%d" % (arm_obj.name, on, k),
                            self.radius, scale, self.model, mesh, (0.0, 0.0, 0.0))
        obj["vtmb_cloth_sphere"] = k
        return {"FINISHED"}


def _first_frame_moves(context, arm_obj, always=False):
    """`blender_export.first_frame_moves` of the import's file as {armature bone: Matrix} in
    the scene's units, {} with no file or no `.phy` to read. A bone the file has not got takes
    its nearest ancestor's. With `always`, posed also where the file's solid fits the mesh at
    rest, as `blender_export.first_frame_pose` moves a hull on a bone."""
    source = arm_obj.get("vtmb_source")
    if not source:
        return {}
    try:
        _where, data = blender_export.donor_phy(source, _content(context, arm_obj))
        if data is None:
            return {}
        moves = blender_export.first_frame_moves(
            source, None if always else phy_mod.Phy(data).solids[0])
        names = blender_export.bone_map(mdl_mod.Mdl(source), arm_obj)
    except (OSError, ValueError, struct.error, phy_mod.PhyError):
        return {}
    scale = float(arm_obj.get("vtmb_scale", 1.0) or 1.0)
    out = {}
    for name, rows in moves.items():
        if name in names:
            out[names[name]] = mathutils.Matrix(
                [list(r[:3]) + [r[3] * scale] for r in rows] + [[0.0, 0.0, 0.0, 1.0]])
    for b in arm_obj.data.bones:
        up = b
        while up is not None and up.name not in out:
            up = up.parent
        if up is not None:
            out[b.name] = out[up.name]
    return out


def _hull_points(context, arm_obj, bone, whole):
    """The rest-pose points studiomdl hulls for `bone`, in its space: every vertex of every
    face of the armature's meshes with a vertex weighted to it (`CopyFaceVertsByBone`,
    source-2003 `collisionmodel.cpp:835`), a weight on a descendant bone with no hull of
    its own counting for it, as `RemapBone` maps one to the nearest ancestor with a
    joint. With `whole`, every vertex. With no bone, in the armature's space where a prop's
    solid is (`blender_export.first_frame_moves`). For a bone of a prop, each vertex is posed
    by its own weights so too, then taken back through the bone's pose, which the export
    applies to the whole hull."""
    hulled = {blender_export.hull_bone(o) for o in blender_export.hull_objects(arm_obj)}
    mine = None
    if not whole:
        mine, todo = set(), [bone]
        while todo:
            b = todo.pop()
            mine.add(b.name)
            todo += [c for c in b.children if c.name not in hulled]
    to_arm = arm_obj.matrix_world.inverted()
    to_bone = bone.matrix_local.inverted() if bone is not None else mathutils.Matrix()
    moves = {}
    if bone is None or blender_export.is_prop(arm_obj, _content(context, arm_obj)):
        moves = _first_frame_moves(context, arm_obj)
        pose = (_first_frame_moves(context, arm_obj, always=True).get(bone.name)
                if bone is not None else None)
        if pose is not None:
            to_bone = (pose @ bone.matrix_local).inverted()
    out = []
    for obj in blender_export.armature_meshes(context.scene, arm_obj):
        m = to_arm @ obj.matrix_world
        me = obj.data
        by_group = {g.index: moves[g.name] for g in obj.vertex_groups if g.name in moves}

        def place(v):
            co, on = m @ v.co, [(by_group[x.group], x.weight) for x in v.groups
                                if x.group in by_group and x.weight > 0]
            total = sum(w for _x, w in on)
            return tuple(to_bone @ (sum(((x @ co) * (w / total) for x, w in on),
                                        mathutils.Vector()) if on else co))

        if mine is None:
            out += [place(v) for v in me.vertices]
            continue
        groups = {g.index for g in obj.vertex_groups if g.name in mine}
        on = [any(x.group in groups and x.weight > 0 for x in v.groups) for v in me.vertices]
        used = set()
        for p in me.polygons:
            if any(on[i] for i in p.vertices):
                used.update(p.vertices)
        out += [place(me.vertices[i]) for i in sorted(used)]
    return out


# On a hull the operator wrote for one bone: a CRC of what it wrote, so that a later hull
# lower in the chain can tell whether that hull is still the operator's output.
HULL_STAMP = "vtmb_hull_from_weights"


def _hull_stamp(obj):
    """CRC-32 of the hull's vertices, faces and transform under its bone, as 8 hex digits
    (an ID property int is 32 bits signed, which a CRC overflows)."""
    me = obj.data
    co = [0.0] * (3 * len(me.vertices))
    me.vertices.foreach_get("co", co)
    loops = [0] * len(me.loops)
    me.loops.foreach_get("vertex_index", loops)
    m = [x for mat in (obj.matrix_basis, obj.matrix_parent_inverse) for row in mat for x in row]
    return "%08x" % zlib.crc32(struct.pack("<%dfi%di%df" % (len(co), len(loops), len(m)),
                                           *co, len(me.polygons), *loops, *m))


def _hull_mesh(pts, label):
    """A mesh of the convex hull of `pts`, or the error `convex_hull` raised."""
    try:
        tris = phy_mod.convex_hull(pts)
    except phy_mod.PhyError as e:
        return None, 0, "%d points make no hull: %s" % (len(pts), e)
    keep = sorted({i for t in tris for i in t})
    at = {i: k for k, i in enumerate(keep)}
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata([pts[i] for i in keep], [], [tuple(at[i] for i in t) for t in tris])
    mesh.update()
    return mesh, len(keep), None


def _swap_mesh(obj, mesh, label):
    """Gives the hull `obj` the mesh `mesh`, whose points are in its solid's space."""
    mesh.transform(blender_export.hull_matrix(obj).inverted_safe())
    was, obj.data = obj.data, mesh
    if was.users == 0:
        bpy.data.meshes.remove(was)
        mesh.name = label


def _hulled_ancestor(arm_obj, bone):
    """The hull object of `bone`'s nearest ancestor that has one, else None."""
    by_bone = {blender_export.hull_bone(o): o for o in blender_export.hull_objects(arm_obj)}
    b = bone.parent
    while b is not None and b.name not in by_bone:
        b = b.parent
    return None if b is None else by_bone[b.name]


def _solid_without_hull(context, arm_obj, bone):
    """(ordinal, `solid` values, joint or None) of the file solid whose hull was deleted and
    which a new hull on `bone` takes over, as `read_hulls` decides it: the bone's own, or a
    prop's only one, named for no bone. None when there is none."""
    source = arm_obj.get("vtmb_source")
    if not source or not arm_obj.get("vtmb_phy_solids"):
        return None
    try:
        _where, data = blender_export.donor_phy(source, _content(context, arm_obj))
        if data is None:
            return None
        solids, joints, _edit = phy_mod.text_values(data)
        m = mdl_mod.Mdl(source)
        names = {v: k for k, v in blender_export.bone_map(m, arm_obj).items()}
    except (OSError, ValueError, struct.error, phy_mod.PhyError):
        return None
    labels = [kv.get("name", "").lower() for kv in solids]
    of = {k for k, label in enumerate(labels)
          if blender_import.hull_owner(m, arm_obj, label) == bone}
    if of:
        k = min(of)
    elif len(solids) == 1 and labels[0] not in {b.name.lower() for b in m.bones} and not any(
            blender_export.hull_bone(o) is not None
            for o in blender_export.hull_objects(arm_obj)):
        k = 0
    else:
        return None
    if k in blender_export.hull_ordinals(arm_obj, m, labels, names)[0].values():
        return None
    return k, solids[k], joints.get(k)


class VTMB_OT_add_hull_from_weights(bpy.types.Operator):
    bl_idname = "vtmb.add_hull_from_weights"
    bl_label = "Hull from weights"
    bl_description = ("A collision hull for the active bone as studiomdl builds one: the "
                      "convex hull of every face with a vertex weighted to the bone, or to "
                      "a child bone with no hull of its own. Replaces the bone's hull, and "
                      "takes the faces it now covers out of the nearest ancestor's hull "
                      "where this operator made that hull and it was not edited since")
    bl_options = {"REGISTER", "UNDO"}

    whole: bpy.props.BoolProperty(
        name="Whole model", default=False,
        description="The hull of every vertex of the armature's meshes, weighted or not: "
                    "a single-body prop's hull on the armature where it has one, else on "
                    "the active bone")

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "ARMATURE"
                and (context.active_bone is not None))

    def execute(self, context):
        arm_obj = context.object
        bone = arm_obj.data.bones.get(context.active_bone.name)
        if bone is None:
            self.report({"ERROR"}, "bone %r is not in the armature yet; leave Edit mode "
                                   "first" % context.active_bone.name)
            return {"CANCELLED"}
        prop = next((o for o in blender_export.hull_objects(arm_obj)
                     if blender_export.hull_bone(o) is None), None) if self.whole else None
        pts = _hull_points(context, arm_obj, None if prop else bone, self.whole)
        old = prop or next((o for o in blender_export.hull_objects(arm_obj)
                            if blender_export.hull_bone(o) == bone.name), None)
        label = old.data.name if prop else "%s.collision.%s" % (arm_obj.name, bone.name)
        mesh, n, err = _hull_mesh(pts, label)
        if mesh is None:
            self.report({"ERROR"}, err)
            return {"CANCELLED"}
        if old is not None:
            _swap_mesh(old, mesh, label)
            obj = old
        else:
            theirs = _solid_without_hull(context, arm_obj, bone)
            obj = bpy.data.objects.new(label, mesh)
            obj.display_type = "WIRE"
            obj.hide_render = True
            _link_beside(arm_obj, obj)
            blender_import._bone_child(obj, arm_obj, bone)
            obj["vtmb_phy_hull"] = 1
            if theirs is not None:
                blender_import.stamp_solid(obj, *theirs)
                obj["vtmb_phy_replaces"] = 1
            else:
                # Written as the joint to the parent solid; a root solid has none.
                for key in blender_export.JOINT_KEYS:
                    obj["vtmb_phy_" + key] = 0.0
        if prop is None and not self.whole:
            obj[HULL_STAMP] = _hull_stamp(obj)
        elif HULL_STAMP in obj:
            del obj[HULL_STAMP]
        self.report({"INFO"}, "%s: a hull of %d points over %d" % (obj.name, n, len(pts)))
        if prop is None and old is None:
            self._refit_ancestor(context, arm_obj, bone)
        return {"FINISHED"}

    def _refit_ancestor(self, context, arm_obj, bone):
        """A new hull on `bone` takes its faces from the nearest hulled ancestor, which held
        them while `bone` had none: refit that hull where it is still what this operator
        wrote, so building parents first gives the hulls building children first does."""
        up = _hulled_ancestor(arm_obj, bone)
        if up is None:
            return
        name = blender_export.hull_bone(up)
        stamp = up.get(HULL_STAMP)
        if stamp is None or stamp != _hull_stamp(up):
            self.report({"WARNING"}, "%s still holds the faces of %s, which now has a hull of "
                                     "its own: it was %s, so it is left as it is; run Hull "
                                     "from weights on %s to refit it"
                        % (up.name, bone.name, "edited since this operator made it"
                           if stamp is not None else "not made by this operator", name))
            return
        pts = _hull_points(context, arm_obj, arm_obj.data.bones[name], False)
        mesh, n, err = _hull_mesh(pts, up.data.name)
        if mesh is None:
            self.report({"WARNING"}, "%s left holding the faces of %s: %s"
                        % (up.name, bone.name, err))
            return
        _swap_mesh(up, mesh, up.data.name)
        up[HULL_STAMP] = _hull_stamp(up)
        self.report({"INFO"}, "%s refitted without %s: a hull of %d points over %d"
                    % (up.name, bone.name, n, len(pts)))


class VTMB_OT_check_hull(bpy.types.Operator):
    bl_idname = "vtmb.check_hull"
    bl_label = "Check for dents"
    bl_description = ("Whether the export would write this hull as it is drawn: each loose "
                      "part must be convex, and the export asks about a concave one")
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and obj.type == "MESH" and obj.get("vtmb_phy_hull")

    def execute(self, context):
        obj = context.object
        if obj.mode == "EDIT":
            obj.update_from_editmode()
        if not obj.data.vertices:
            self.report({"ERROR"}, blender_export.no_vertices_text(obj))
            return {"CANCELLED"}
        scale = float((owning_armature(obj) or obj).get("vtmb_scale", 1.0) or 1.0)
        try:
            surf, dents = blender_export.hull_surface(obj, scale)
        except blender_export.SceneRefused as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if dents:
            self.report({"WARNING"}, "; ".join(
                "loose part %d is concave at %d %s" % (n, c, "vertex" if c == 1
                                                         else "vertices")
                for n, c in dents))
        else:
            self.report({"INFO"}, "%d loose part%s, every one convex"
                        % (len(surf.ledges), "" if len(surf.ledges) == 1 else "s"))
        return {"FINISHED"}


# The `solid` values the hull panel sets and unsets; surfaceprop is a string and has no
# button.
HULL_SETTABLE = ("mass", "damping", "rotdamping", "inertia", "massbias")
HULL_SEEDS = {"damping": 0.0, "rotdamping": 0.0, "inertia": 1.0, "massbias": 1.0}


def _phy_value_owner(context, key):
    """The object `key`'s `vtmb_phy_` property goes on, or None: the armature for
    `totalmass`, a collision hull for the `solid` values."""
    obj = context.object
    if obj is None:
        return None
    if key == "totalmass" and obj.type == "ARMATURE":
        return obj
    if key in HULL_SETTABLE and obj.type == "MESH" and obj.get("vtmb_phy_hull"):
        return obj
    return None


def phy_value_default(obj, key):
    """studiomdl's value for `key`, which the export writes while `obj` does not carry it,
    unless `obj`'s solid comes from a donor `.phy`, whose own value it keeps."""
    if key == "totalmass":
        return blender_export.PHY_TOTALMASS
    if key == "mass":
        arm = owning_armature(obj)
        share = None if arm is None else blender_export.hull_mass_share(
            arm, obj, float(arm.get("vtmb_scale", 1.0) or 1.0))
        return 1.0 if share is None else share
    return HULL_SEEDS[key]


class VTMB_OT_set_phy_value(bpy.types.Operator):
    bl_idname = "vtmb.set_phy_value"
    bl_label = "Set"
    bl_description = ("Give this .phy value a field of its own, starting at studiomdl's: "
                      "what the export writes while it has none, except where a donor .phy "
                      "holds the value, which is then kept")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    key: bpy.props.StringProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.object is not None

    def execute(self, context):
        obj = _phy_value_owner(context, self.key)
        if obj is None:
            self.report({"ERROR"}, "%r is no .phy value of %s" % (self.key, context.object.name))
            return {"CANCELLED"}
        obj["vtmb_phy_" + self.key] = float(phy_value_default(obj, self.key))
        return {"FINISHED"}


class VTMB_OT_unset_phy_value(bpy.types.Operator):
    bl_idname = "vtmb.unset_phy_value"
    bl_label = "Unset"
    bl_description = ("Remove this .phy value's field: the export writes studiomdl's value "
                      "again, or the donor .phy's where it holds one")
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    key: bpy.props.StringProperty(options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.object is not None

    def execute(self, context):
        obj = _phy_value_owner(context, self.key)
        if obj is None:
            self.report({"ERROR"}, "%r is no .phy value of %s" % (self.key, context.object.name))
            return {"CANCELLED"}
        obj.pop("vtmb_phy_" + self.key, None)
        return {"FINISHED"}


# Keys VTMB's `CBreakParser::ParseKeyValue` (vampire.dll `10191e90`) reads beside `model`, with
# their values when unset: health 1, offset 0 0 0, fadetime 0, bodyindex 0, which sets bodygroup
# 0 of the piece. Source-2003's burst and debris are not among them.
BREAK_BLOCK = 'break {\n"model" ""\n"health" "1"\n}\n'


class VTMB_OT_add_break(bpy.types.Operator):
    bl_idname = "vtmb.add_break"
    bl_label = "Add break piece"
    bl_description = ("A break block in the armature's collision text, the Text written into "
                      "the .phy after editparams: one model the prop breaks into, its path "
                      "under models/ to be filled in. The export asks about an empty one")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and obj.type == "ARMATURE"

    def execute(self, context):
        arm_obj = context.object
        t = arm_obj.get("vtmb_phy_collisiontext")
        if not isinstance(t, bpy.types.Text):
            t = bpy.data.texts.new("%s.collisiontext" % arm_obj.name)
            arm_obj["vtmb_phy_collisiontext"] = t
        s = t.as_string()
        t.from_string(s + ("\n" if s and not s.endswith("\n") else "") + BREAK_BLOCK)
        shown = 0
        for area in context.screen.areas if context.screen else ():
            if area.type == "TEXT_EDITOR":
                area.spaces.active.text = t
                shown += 1
        self.report({"INFO"}, "a break block added to %s: %s fill in its model" % (
            t.name, "in the Text Editor," if shown else "open it in a Text Editor and"))
        return {"FINISHED"}


def break_line(arm_obj):
    """What the panel says of the armature's collision text."""
    if "vtmb_phy_collisiontext" not in arm_obj:
        return "no break piece"
    t = arm_obj["vtmb_phy_collisiontext"]
    if not isinstance(t, bpy.types.Text):
        return "no break piece: its Text was deleted, so the export writes none"
    n = phy_mod.break_count(t.as_string().encode("latin-1", "replace"))
    return "%d break piece%s, in %s" % (n, "" if n == 1 else "s", t.name)


# What the export writes for a `solid` value the object does not carry: studiomdl's
# (source-2003 `collisionmodel.cpp:246`, `:523`), or the file's where it edits one.
HULL_DEFAULTS = {"mass": "a share of the total mass by volume", "surfaceprop": "the model's",
                 "damping": "0", "rotdamping": "0", "inertia": "1", "massbias": "1"}


def draw_hull(lay, obj):
    """A collision hull's solid: its bone, its `solid` values and, on a joint's child, the
    joint's nine limits, in degrees about the child bone's own axes."""
    arm_obj = owning_armature(obj)
    is_new = arm_obj is not None and blender_export.is_of_other_import(obj, arm_obj)
    k = None if is_new else obj.get("vtmb_phy_solid")
    lay.label(text="%s on %s" % ("solid %d" % k if k is not None else "new solid",
                                 blender_export.hull_bone(obj)
                                 or "the armature, model space"), icon="BONE_DATA")
    if k is not None and obj.get("vtmb_phy_replaces"):
        lay.label(text="replaces the file's hull of %r, deleted; its values are kept"
                  % obj.get("vtmb_phy_name", ""), icon="INFO")
    # Unticked, the next export asks again.
    for key, text in (("vtmb_phy_left_out", "Left out of the .phy, as answered or with its bone"),
                      ("vtmb_phy_piece", "A piece of the body's solid, as answered")):
        if obj.get(key) is not None:
            lay.prop(obj, '["%s"]' % key, text=text)
    n = len(blender_export.loose_parts(obj.data))
    lay.label(text="%d loose part%s, each written as its convex hull"
              % (n, "" if n == 1 else "s"), icon="MESH_ICOSPHERE")
    lay.operator("vtmb.check_hull", icon="CHECKMARK")
    col = lay.column(align=True)
    donor = k is not None
    for key, _kind in blender_export.HULL_KEYS:
        row = col.row(align=True)
        if obj.get("vtmb_phy_" + key) is not None:
            row.prop(obj, '["vtmb_phy_%s"]' % key, text=key)
            if key in HULL_SETTABLE:
                row.operator("vtmb.unset_phy_value", text="", icon="X").key = key
        else:
            row.label(text="%s: %s" % (key, "the file's" if donor else HULL_DEFAULTS[key]))
            if key in HULL_SETTABLE:
                row.operator("vtmb.set_phy_value", text="Set").key = key
    if all(obj.get("vtmb_phy_" + key) is not None for key in blender_export.JOINT_KEYS):
        lay.label(text="joint to the parent solid, degrees:")
        grid = lay.grid_flow(columns=3, align=True)
        for key in blender_export.JOINT_KEYS:
            grid.prop(obj, '["vtmb_phy_%s"]' % key, text=key)


class VTMB_PT_hull(bpy.types.Panel):
    bl_label = "VTMB collision hull"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and bool(context.object.get("vtmb_phy_hull"))

    def draw(self, context):
        self.layout.use_property_split = False
        draw_hull(self.layout, context.object)


def _link_beside(arm_obj, obj):
    for c in bpy.data.collections:
        if arm_obj.name in c.objects:
            c.objects.link(obj)
            return
    bpy.context.scene.collection.objects.link(obj)


def cloth_volume_worst(arm_obj, caps, sphs):
    """(capsules, spheres) drawn at once at most: per bodypart the model carrying the most,
    summed, which is what `mdl_build` refuses on.  A model no imported object names is a
    bodypart of its own."""
    bp = {}
    for obj in arm_obj.children_recursive:
        if obj.get("vtmb_index") is not None and obj.get("vtmb_bodypart") is not None:
            bp.setdefault(int(obj["vtmb_index"]), str(obj["vtmb_bodypart"]))

    def worst(keys):
        per = {}
        for gi, _ in keys:
            n = per.setdefault(bp.get(gi, gi), {})
            n[gi] = n.get(gi, 0) + 1
        return sum(max(n.values()) for n in per.values())
    return worst(caps), worst(sphs)


def cloth_volume_line(arm_obj):
    """What the panel says about the cloth collision volumes: the counts against what collide
    has room for, or why none is read, plus a second line where a count is past it.

    Removing one is deleting its empties -- both ends, for a capsule.
    """
    try:
        caps, sphs = blender_export.cloth_volume_objects(arm_obj)
    except build_mod.Refused as exc:
        return str(exc), None
    if arm_obj.get("vtmb_source") and not arm_obj.get("vtmb_cloth_volumes"):
        return "cloth volumes: the file's own are carried -- import it again to edit them", None
    nc, ns = cloth_volume_worst(arm_obj, caps, sphs)
    line = "cloth volumes: %d of %d capsules, %d of %d spheres%s; delete the empties to " \
           "remove one" % (nc, build_mod.CLOTH_CAPSULES_MAX, ns, build_mod.CLOTH_SPHERES_MAX,
                           "" if (nc, ns) == (len(caps), len(sphs)) else
                           " drawn at once, %d and %d over every model, which the no-donor "
                           "export draws together" % (len(caps), len(sphs)))
    over = [w for w, n, lim in (("capsules", nc, build_mod.CLOTH_CAPSULES_MAX),
                                ("spheres", ns, build_mod.CLOTH_SPHERES_MAX)) if n > lim]
    return line, None if not over else (
        "too many %s for cloth collision; an export of a model with cloth asks to leave the "
        "last ones out"
        % " and ".join(over))


def cloth_volume_meshes(arm_obj):
    """["mesh object 'x': n capsules, n spheres"], for the volumes naming a mesh object the
    export appends or no longer has."""
    counts = {}
    for obj in arm_obj.children_recursive:
        if blender_export.VOLUME_MESH_KEY not in obj:
            continue
        n = counts.setdefault(blender_export.volume_model_text(-1, obj), [0, 0])
        if obj.get("vtmb_cloth_sphere") is not None:
            n[1] += 1
        elif not obj.get("vtmb_cloth_capsule_end"):
            n[0] += 1
    return ["%s: %s" % (what, ", ".join("%d %s%s" % (n, kind, "" if n == 1 else "s")
                                        for n, kind in zip(ns, ("capsule", "sphere")) if n))
            for what, ns in sorted(counts.items())]


def draw_accessories(lay, context, arm_obj):
    attach, boxes, names = accessories_of(arm_obj)
    row = lay.row(align=True)
    row.operator("vtmb.add_attachment", icon="EMPTY_ARROWS")
    row.operator("vtmb.add_hitbox", icon="MESH_CUBE")
    row = lay.row(align=True)
    row.operator("vtmb.add_cloth_capsule", icon="SPHERE")
    row.operator("vtmb.add_cloth_sphere", icon="MESH_UVSPHERE")
    row = lay.row(align=True)
    row.operator("vtmb.add_hull_from_weights", icon="MESH_ICOSPHERE").whole = False
    row.operator("vtmb.add_hull_from_weights", text="Hull of whole model",
                 icon="MESH_ICOSPHERE").whole = True
    hulls = blender_export.hull_objects(arm_obj)
    lay.label(text="%d collision hull%s" % (len(hulls), "" if len(hulls) == 1 else "s"),
              icon="INFO")
    row = lay.row(align=True)
    if arm_obj.get("vtmb_phy_totalmass") is not None:
        row.prop(arm_obj, '["vtmb_phy_totalmass"]', text="Total mass, kg")
        row.operator("vtmb.unset_phy_value", text="", icon="X").key = "totalmass"
    else:
        row.label(text=("total mass: the file's, or %g kg" if arm_obj.get("vtmb_phy_solids")
                        else "total mass %g kg, studiomdl's default")
                  % blender_export.PHY_TOTALMASS)
        row.operator("vtmb.set_phy_value", text="Set").key = "totalmass"
    row = lay.row(align=True)
    row.operator("vtmb.add_break", icon="MOD_EXPLODE")
    row.label(text=break_line(arm_obj))
    line, over = cloth_volume_line(arm_obj)
    lay.label(text=line, icon="INFO")
    for text in cloth_volume_meshes(arm_obj):
        lay.label(text="    " + text, icon="MESH_DATA")
    if over:
        lay.label(text=over, icon="ERROR")
    if not attach and not boxes:
        lay.label(text="no attachment and no hitbox", icon="INFO")
        return
    for obj in attach:
        lay.label(text="%s on %s" % (obj.get("vtmb_attachment") or obj.name,
                                     obj.parent_bone or "no bone"), icon="EMPTY_ARROWS")
    for k in sorted(set(boxes) | set(names)):
        kids = boxes.get(k, ())
        lay.label(text="%s: %d box%s" % (names.get(k, "default"), len(kids),
                                         "" if len(kids) == 1 else "es"),
                  icon="MESH_CUBE")
        for obj in kids:
            lay.label(text="    %s on %s"
                      % (mdl_mod.hitgroup_name(obj.get("vtmb_hitbox_group") or 0),
                         obj.parent_bone or "no bone"))


_SOURCE_MDL = {}


def _source_mdl(arm_obj):
    """The armature's source file parsed, cached on its mtime and size, or None."""
    path = arm_obj.get("vtmb_source")
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    got = _SOURCE_MDL.get(path)
    if got is None or got[0] != stamp:
        try:
            got = stamp, mdl_mod.Mdl(path)
        except Exception:
            return None
        _SOURCE_MDL.clear()
        _SOURCE_MDL[path] = got
    got[1].exported_armature = arm_obj
    return got[1]


def appended_eyes(arm_obj):
    """(names of the objects the donor export appends, `resolve_eyeball_models`' answer),
    off the armature's source file."""
    m = _source_mdl(arm_obj)
    if m is None:
        return set(), {}
    objs = blender_export.new_model_objects(m, arm_obj["vtmb_source"], arm_obj)
    try:
        renamed = blender_export.resolve_eyeball_models(m, arm_obj, objs,
                                                        arm_obj["vtmb_source"])
    except blender_export.build_mod.Refused:
        renamed = {}
    return {o.name for o in objs}, renamed


def eye_mesh_choices(context, arm_obj):
    """[(object, stamp slot, material name, model name)] per mesh that can be an eye.

    The stamp slot is what `vtmb_eye_slots` holds: the slot the import stamped where the
    object came from a file, since both exports map it through `slot_moves`, and the slot
    itself on a mesh made in Blender. A slot added after the import is left out -- it is
    no file mesh on a donor export -- and so is a mesh already an eye.
    """
    out = []
    appended = appended_eyes(arm_obj)[0]
    for obj in arm_meshes(context, arm_obj):
        mats = obj.data.materials
        taken = {int(s) for s, _p in obj.get("vtmb_eye_slots") or ()}
        model = obj.name + ".smd"
        if obj.name not in appended:
            model = str(obj.get("vtmb_model") or model)
        moves = blender_export.slot_moves(obj)[0]
        if moves is None:
            slots = [(j, j) for j in range(len(mats))]
        else:
            slots = sorted((here, s) for s, here in moves.items() if here is not None)
        for here, s in slots:
            if s in taken or not 0 <= here < len(mats) or mats[here] is None:
                continue
            out.append((obj, s, mats[here].name, model))
    return out


# Blender keeps no copy of the strings an enum callback returns, so they are held here.
_EYE_MESH_ITEMS = []


def _eye_mesh_items(self, context):
    _EYE_MESH_ITEMS[:] = [("%s\t%d" % (obj.name, s), "%s: %s" % (obj.name, mat),
                           "model %r, material slot %d" % (model, s))
                          for obj, s, mat, model in eye_mesh_choices(context, context.object)]
    return _EYE_MESH_ITEMS or [("", "no mesh", "")]


class VTMB_OT_add_eyeball(bpy.types.Operator):
    bl_idname = "vtmb.add_eyeball"
    bl_label = "Add eyeball"
    bl_description = ("Eyeball on the active bone, drawn by the chosen mesh. Every shipped "
                      "model with eyes carries two, 301 of them")
    bl_options = {"REGISTER", "UNDO"}

    mesh: bpy.props.EnumProperty(
        name="Eye mesh", items=_eye_mesh_items,
        description="The material slot whose mesh the game draws as this eyeball. Its "
                    "material is also the iris, as on 160 of the 602 shipped records")
    radius: bpy.props.FloatProperty(
        name="Radius", default=0.5, min=1e-3,
        description="In model units. 568 of the 602 shipped records hold 0.5")
    iris_scale: bpy.props.FloatProperty(
        name="Iris scale", default=1.0 / 0.55, min=1e-3,
        description="294 of the 602 shipped records hold 1/0.55 and 172 hold 2")

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "ARMATURE"
                and context.active_bone is not None)

    def invoke(self, context, event):
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm_obj = context.object
        bone = arm_obj.data.bones.get(context.active_bone.name)
        if bone is None:
            self.report({"ERROR"}, "bone %r is not in the armature yet; leave Edit mode first"
                        % context.active_bone.name)
            return {"CANCELLED"}
        pick = next((x for x in eye_mesh_choices(context, arm_obj)
                     if "%s\t%d" % (x[0].name, x[1]) == self.mesh), None)
        if pick is None:
            self.report({"ERROR"}, "no mesh of this armature has a material slot that is "
                                   "not an eye already")
            return {"CANCELLED"}
        mesh_obj, slot, mat, model = pick
        scale = float(arm_obj.get("vtmb_scale", 1.0) or 1.0)
        mine = blender_export.eyeball_objects(arm_obj, appended_eyes(arm_obj)[1]).get(
            model) or []
        index = max((int(o["vtmb_eyeball"]) for o in mine), default=-1) + 1
        obj = bpy.data.objects.new("%s.eye%d" % (arm_obj.name, index), None)
        obj.empty_display_type = "SPHERE"
        obj.empty_display_size = self.radius * scale
        _link_beside(arm_obj, obj)
        obj.parent = arm_obj
        obj.parent_type = "BONE"
        obj.parent_bone = bone.name
        obj.matrix_parent_inverse = mathutils.Matrix.Translation((0.0, -bone.length, 0.0))
        # `up` is model +Z and `forward` model +Y on 602 of 602 shipped records, both
        # rotated into the bone, which is what 2003 studiomdl writes (studiomdl.cpp:2538).
        inv = bone.matrix_local.to_3x3().normalized().transposed()
        up = inv @ mathutils.Vector((0.0, 0.0, 1.0))
        fw = inv @ mathutils.Vector((0.0, 1.0, 0.0))
        obj.matrix_basis = mathutils.Matrix((up.cross(fw), up, fw)).transposed().to_4x4()
        obj["vtmb_eyeball"] = index
        obj["vtmb_eyeball_model"] = model
        obj["vtmb_eyeball_radius"] = self.radius
        obj["vtmb_eyeball_iris_scale"] = self.iris_scale
        obj["vtmb_eyeball_iris"] = mat
        # "" writes 0. StudioRender reads no glint index, and "glint" on a donor without
        # that texture would append one.
        obj["vtmb_eyeball_glint"] = ""
        blender_export.stamp_eye_materials(obj)
        obj["vtmb_eyeball_uppertarget"] = [0.0, 0.0, 0.0]
        obj["vtmb_eyeball_lowertarget"] = [0.0, 0.0, 0.0]
        obj["vtmb_eyeball_lidflexes"] = []
        stamp = [list(x) for x in mesh_obj.get("vtmb_eye_slots") or ()]
        mesh_obj["vtmb_eye_slots"] = stamp + [[slot, index]]
        return {"FINISHED"}


class VTMB_OT_add_mouth(bpy.types.Operator):
    bl_idname = "vtmb.add_mouth"
    bl_label = "Add mouth"
    bl_description = ("Mouth on the active bone, forward (0, -1, 0), weighted by the flex "
                      "'mouth'. All 200 shipped mouths hold those two, on Bip01 Head. "
                      "Until a flex rule writes 'mouth', the export asks to leave the mouth "
                      "out")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "ARMATURE"
                and context.active_bone is not None and not obj.get("vtmb_mouth"))

    def execute(self, context):
        bone = context.active_bone.name
        mouth = {"bone": bone, "forward": [0.0, -1.0, 0.0], "flex": "mouth"}
        blender_export.set_bone_stamp(mouth, "bone_stamp",
                                      blender_export.bone_stamp(context.object, bone))
        context.object["vtmb_mouth"] = mouth
        return {"FINISHED"}


class VTMB_OT_remove_mouth(bpy.types.Operator):
    bl_idname = "vtmb.remove_mouth"
    bl_label = "Remove mouth"
    bl_description = ("Drop the armature's mouth. The export then writes no mouth record, "
                      "the donor's included. Add mouth puts one back")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and obj.type == "ARMATURE" and "vtmb_mouth" in obj

    def execute(self, context):
        del context.object["vtmb_mouth"]
        return {"FINISHED"}


def draw_face(lay, context, arm_obj):
    """The one mouth record as properties, and the eyeballs named rather than indexed.

    The mouth's bone and flex live in the `vtmb_mouth` stash as NAMES and never as indices:
    over the 200 shipped carriers the bone index is 6 on 187, 12 on 8, 7 on 3 and 14 on 2
    and the flexdesc index is 16 on 196 and 0 on 4, while the names are `Bip01 Head` and
    `mouth` on 200 of 200 and forward is (0, -1, 0) on 200 of 200.

    That unanimity is Troika's rig and not the format, which is why all three are drawn:
    the 200 carriers span 113 distinct bone sets but every one holds the whole Biped core,
    504 models carry a `Bip01 Head` and only 200 carry a mouth, and
    CStudioRender::R_MouthSetupVertexShader reads all three -- the bone as an index into
    m_BoneToWorld, forward rotated by that matrix into the material's $forward, the flex as
    an index into m_FlexWeights -- so a rig that is not a Biped needs every one of them.

    The eyeball's own numbers are on the eyeball, which VTMB_PT_eyeball draws.
    """
    mouth = arm_obj.get("vtmb_mouth")
    if not mouth:
        lay.label(text="no mouth", icon="INFO")
        lay.operator("vtmb.add_mouth", icon="ADD")
    else:
        box = lay.box()
        box.label(text="mouth", icon="USER")
        # Registered properties over the stash: 5.2.2 draws nothing for a nested
        # id-property path such as `["vtmb_mouth"]["bone"]`, though path_resolve reads it.
        # A key missing is an older .blend, since only the import stamps these.
        if mouth.get("bone") is None:
            box.label(text="bone: not stashed", icon="INFO")
        else:
            box.prop_search(arm_obj, "vtmb_mouth_bone", *bone_search(arm_obj), text="Bone")
        for k, label in (("forward", "Forward"), ("flex", "Jaw flex")):
            if mouth.get(k) is None:
                box.label(text="%s: not stashed" % label, icon="INFO")
            else:
                box.prop(arm_obj, "vtmb_mouth_%s" % k, text=label)
        box.label(text="the export asks about a jaw flex no flex rule writes", icon="INFO")
        box.operator("vtmb.remove_mouth", icon="X")
    lay.operator("vtmb.add_eyeball", icon="HIDE_OFF")
    eyes = blender_export.eyeball_objects(arm_obj)
    n = sum(len(v) for v in eyes.values())
    if not n:
        lay.label(text="no eyeball", icon="INFO")
        return
    for model in sorted(eyes):
        for obj in eyes[model]:
            lids = list(obj.get("vtmb_eyeball_lidflexes") or ())
            side = ("left" if any("_left" in str(x) for x in lids)
                    else "right" if any("_right" in str(x) for x in lids)
                    else "no lid flexes")
            lay.label(text="eye %d on %s: %s, iris %s"
                           % (int(obj.get("vtmb_eyeball") or 0),
                              obj.parent_bone or "no bone", side,
                              str(obj.get("vtmb_eyeball_iris") or "?")),
                      icon="HIDE_OFF")


class VTMB_PT_face(bpy.types.Panel):
    bl_label = "VTMB eyeballs and mouth"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return is_vtmb_armature(context.object)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_face(self.layout, context, context.object)


EYE_LID_LABELS = ("upper lowerer", "upper neutral", "upper raiser",
                  "lower lowerer", "lower neutral", "lower raiser",
                  "upper lid", "lower lid")


def eyeball_scale(obj):
    """The model scale the eyeball's own armature carries, 1.0 where it carries none."""
    arm = obj.parent
    return float((arm.get("vtmb_scale", 1.0) if arm is not None else 1.0) or 1.0)


def draw_eyeball(lay, obj):
    """One eyeball record, every field the format varies drawn as a property.

    The radius is the empty's own display size and never `vtmb_eyeball_radius`: the import
    draws the record as a SPHERE of exactly that size, so resizing the sphere is the edit a
    person makes, and a key that won would make the viewport lie about the number written.
    The key is what the file held and is shown beside it where the two disagree.

    zoffset, the texture slot and the two pitch/yaw pairs get one label and no widget,
    each being 0 on all 602 shipped records with the export writing zero -- the reason
    `mstudioattachment_t.type` got none either.
    """
    lay.label(text="eyeball %d of model %r"
                   % (int(obj.get("vtmb_eyeball") or 0),
                      str(obj.get("vtmb_eyeball_model") or "")), icon="HIDE_OFF")
    lay.label(text="bone: %s" % (obj.parent_bone or "not parented to a bone"))
    scale = eyeball_scale(obj)
    lay.prop(obj, "empty_display_size", text="Radius")
    key = obj.get("vtmb_eyeball_radius")
    radius = obj.empty_display_size * max(map(abs, obj.scale)) / scale
    if key is not None and abs(float(key) - radius) > 1e-6:
        lay.label(text="the file held %.4f; the sphere is what gets written"
                       % float(key), icon="INFO")
    # `lay.prop` on an absent ID key raises inside draw(), and every one of these is
    # stamped by the import and by `vtmb.add_eyeball`, so a key missing is an older
    # .blend and gets the value as a label instead. The two aim points are
    # 3-float ID-property arrays and `["key"]` is the right path for one: it is what
    # Blender's own Custom Properties panel uses, rna_prop_ui.py:228, and its MAX_DISPLAY_ROWS
    # cutout at 8 elements is well above three.
    for k, label in (("vtmb_eyeball_iris", "Iris material"),
                     ("vtmb_eyeball_iris_scale", "Iris scale"),
                     ("vtmb_eyeball_glint", "Glint material"),
                     ("vtmb_eyeball_uppertarget", "Upper aim"),
                     ("vtmb_eyeball_lowertarget", "Lower aim")):
        if obj.get(k) is None:
            lay.label(text="%s: not stashed" % label, icon="INFO")
        else:
            lay.prop(obj, '["%s"]' % k, text=label)
    lay.label(text="a material name this file has not got is added to it, and the export "
                   "says so", icon="INFO")
    lay.label(text="an empty one keeps the file's, and the game reads neither", icon="INFO")
    lay.prop(obj, "vtmb_eyeball_lids", text="Lid flexes")
    lids = [str(x) for x in (obj.get("vtmb_eyeball_lidflexes") or ())]
    if not lids:
        lay.label(text="no lid flexes, which 210 of 602 shipped records also have",
                  icon="INFO")
        return
    box = lay.box()
    box.label(text="lid flexes")
    for label, name in zip(EYE_LID_LABELS, lids):
        box.label(text="%s: %s" % (label, name or "-"))


def _lid_side(obj):
    """"none", "right", "left", or "other" for a set matching no shipped one."""
    lids = tuple(str(x) for x in (obj.get("vtmb_eyeball_lidflexes") or ()))
    if not any(lids):
        return "none"
    for side, names in blender_export.EYE_LID_FLEXES.items():
        if lids == names:
            return side
    return "other"


def _name_now(arm_obj, name, stamp):
    """What Blender calls the bone a stash calls `name` now, or `name` where it has none."""
    pb, _was = blender_export.stashed_bone(arm_obj, name, stamp)
    return name if pb is None else pb.name


# The bone picker of each chain on a bone, as `SpringChain.nth` counts them from 1.
SPRING_END_PROPS = tuple("vtmb_spring_end_bone" + ("" if n == 1 else "_%d" % n)
                         for n in range(1, blender_export.SPRING_MASK_BITS + 1))


def _spring_end_get(nth):
    def get(self):
        chain = blender_export.SpringChain(self, nth)
        end = str(chain.get("vtmb_spring_end") or "")
        return end and _name_now(self.id_data, end, chain.get("vtmb_spring_end_stamp"))
    return get


def _spring_end_set(nth):
    def put(self, v):
        chain = blender_export.SpringChain(self, nth)
        chain["vtmb_spring_end"] = v
        blender_export.set_bone_stamp(chain, "vtmb_spring_end_stamp",
                                      blender_export.bone_stamp(self.id_data, v))
    return put


def _mouth_get(key):
    def get(self):
        m = self.get("vtmb_mouth")
        v = m.get(key) if m else None
        if key == "forward":
            return tuple(float(x) for x in v) if v is not None and len(v) == 3 else (0.0,) * 3
        if key == "bone" and v:
            return _name_now(self, str(v), m.get("bone_stamp"))
        return str(v or "")
    return get


def _mouth_set(key):
    def put(self, v):
        m = self.get("vtmb_mouth")
        if not m:
            return
        # A copy, not the group: every reassignment of the key frees what it held.
        d = m.to_dict()
        d[key] = [float(x) for x in v] if key == "forward" else str(v)
        if key == "bone":
            blender_export.set_bone_stamp(d, "bone_stamp", blender_export.bone_stamp(self, v))
        self["vtmb_mouth"] = d
    return put


def _lids_get(self):
    return ("none", "right", "left", "other").index(_lid_side(self))


def _lids_set(self, v):
    # "other" writes nothing: it is what an unrecognised set reads back as, and a scene
    # holding one has said something this panel cannot restate.
    side = ("none", "right", "left", "other")[int(v)]
    if side == "other":
        return
    self["vtmb_eyeball_lidflexes"] = list(
        blender_export.EYE_LID_FLEXES.get(side) or ())


def draw_hitbox(lay, obj):
    """One hitbox empty's own two numbers.

    `vtmb_hitbox_group` is what `accessory_objects` classifies an empty as a box by, so the
    poll below and the exporter agree by construction and the key must not be removed.
    The group's meaning is Source's, `mdl.HITGROUPS` off both reference trees, and the
    name is drawn beside the number so the field says which body part it is.  Nothing in
    the format caps it: `mingxiao.mdl` ships 8 and 9, which neither tree names, so those
    read back as their number.
    """
    lay.label(text="bone: %s" % (obj.parent_bone or "no bone"), icon="BONE_DATA")
    row = lay.row(align=True)
    row.prop(obj, '["vtmb_hitbox_group"]', text="Hit group")
    row.label(text=mdl_mod.hitgroup_name(obj.get("vtmb_hitbox_group") or 0))
    # Both creation paths stamp the ordinal -- the importer at blender_import.py:674 and the
    # add operator at :528 -- but `lay.prop` on an absent key raises inside draw(), and
    # `accessory_objects` reads it with a `or 0` default, so a box without one is legal.
    if obj.get("vtmb_hitboxset_index") is None:
        lay.label(text="set 0, no ordinal stamped", icon="MESH_CUBE")
        return
    lay.prop(obj, '["vtmb_hitboxset_index"]', text="Set")
    k = int(obj.get("vtmb_hitboxset_index") or 0)
    arm_obj = obj.parent
    name = None
    if arm_obj is not None:
        for sib in arm_obj.children_recursive:
            if (sib.get("vtmb_hitboxset") is not None
                    and int(sib.get("vtmb_hitboxset_index") or 0) == k):
                name = str(sib["vtmb_hitboxset"])
                break
    lay.label(text="set %d: %s" % (k, name or "default, unnamed"), icon="MESH_CUBE")
    lay.label(text="%s -- Source's own HITGROUP names, which the corpus agrees with; "
                   "nothing in this format says so" % ", ".join(
                       "%d %s" % (g, mdl_mod.HITGROUPS[g]) for g in range(8)),
              icon="INFO")


class VTMB_PT_hitbox(bpy.types.Panel):
    bl_label = "VTMB hitbox"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return (context.object is not None
                and context.object.get("vtmb_hitbox_group") is not None)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_hitbox(self.layout, context.object)


_MODEL_COUNTS = {}


def _model_counts(path):
    """[models per bodypart] off the file at `path`, cached on its mtime and size, since the
    panel asks on every redraw."""
    st = os.stat(path)
    stamp = (st.st_mtime_ns, st.st_size)
    got = _MODEL_COUNTS.get(path)
    if got is None or got[0] != stamp:
        got = stamp, [len(bp.models) for bp in mdl_mod.Mdl(path).bodyparts]
        _MODEL_COUNTS[path] = got
    return got[1]


def bodypart_objects(obj):
    """`obj` and every object of its bodypart, which the export reads one name off.

    The bodypart is found off the armature's `vtmb_source`, whose model counts turn each
    `vtmb_index` into a bodypart index; a name is no key, since two shipped files repeat
    one. Where that file cannot be read, the armature's meshes sharing `obj`'s current name.
    """
    par = owning_armature(obj)
    kids = [o for o in (blender_export.owned_meshes(par) if par is not None else (obj,))
            if o.get("vtmb_index") is not None]
    if obj not in kids:
        return [obj]
    try:
        counts = _model_counts(par["vtmb_source"])
    except (KeyError, OSError, TypeError, ValueError, struct.error):
        name = obj.get("vtmb_bodypart")
        return [o for o in kids if o.get("vtmb_bodypart") == name]

    def part(gi):
        for bi, n in enumerate(counts):
            if gi < n:
                return bi
            gi -= n
        return None
    bi = part(int(obj["vtmb_index"]))
    if bi is None:
        return [obj]
    return [o for o in kids if part(int(o["vtmb_index"])) == bi]


def _bodypart_set(obj, value):
    for o in bodypart_objects(obj):
        o["vtmb_bodypart"] = value


def draw_bodypart(layout, obj):
    """The bodypart name, editable where the export finds the object by `vtmb_index`."""
    if obj.get("vtmb_index") is None:
        layout.label(text="bodypart %r: this import is too old for the export -- import the "
                          "model again"
                          % str(obj["vtmb_bodypart"]), icon="ERROR")
        return
    layout.prop(obj, "vtmb_bodypart_text")
    n = len(bodypart_objects(obj))
    if n > 1:
        layout.label(text="renames the bodypart on all %d of its objects" % n)
    layout.operator("vtmb.move_by_bone_rest", icon="BONE_DATA")


_SOURCE_ARMATURES = []


def _source_armatures(self, context):
    own = owning_armature(context.object)
    _SOURCE_ARMATURES[:] = [(o.name, o.name, "") for o in bpy.data.objects
                            if o.type == "ARMATURE" and o is not own]
    return _SOURCE_ARMATURES or [("", "no other armature", "")]


class VTMB_OT_move_by_bone_rest(bpy.types.Operator):
    bl_idname = "vtmb.move_by_bone_rest"
    bl_label = "Move onto this armature's bone"
    bl_description = ("Move the mesh by the bone's rest matrix in its own armature times the "
                      "inverse of the same bone's in the armature it was copied from, so an "
                      "eye copied from another model sits on this head as it sat on that one")
    bl_options = {"REGISTER", "UNDO"}

    source: bpy.props.EnumProperty(name="Copied from", items=_source_armatures)
    bone: bpy.props.StringProperty(name="Bone", default="Bip01 Head")

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and obj.type == "MESH" and owning_armature(obj) is not None

    def invoke(self, context, event):
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.object
        dst, src = owning_armature(obj), bpy.data.objects.get(self.source)
        if src is None or src.type != "ARMATURE":
            self.report({"ERROR"}, "no armature %r to move the mesh from" % self.source)
            return {"CANCELLED"}
        lack = [a.name for a in (src, dst) if self.bone not in a.data.bones]
        if lack:
            self.report({"ERROR"}, "%s has no bone %r" % (" and ".join(lack), self.bone))
            return {"CANCELLED"}
        rest = [a.matrix_world @ a.data.bones[self.bone].matrix_local for a in (src, dst)]
        obj.matrix_world = rest[1] @ rest[0].inverted() @ obj.matrix_world
        return {"FINISHED"}


class VTMB_PT_bodypart(bpy.types.Panel):
    bl_label = "VTMB bodypart"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return (context.object is not None and context.object.type == "MESH"
                and context.object.get("vtmb_bodypart") is not None)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_bodypart(self.layout, context.object)


class VTMB_PT_eyeball(bpy.types.Panel):
    bl_label = "VTMB eyeball"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return (context.object is not None
                and context.object.get("vtmb_eyeball") is not None)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_eyeball(self.layout, context.object)


FLEX_KEYS = {"CONTROLLER": "vtmb_flexcontrollers", "RULE": "vtmb_flexrules"}
FLEX_KIND_ITEMS = [
    ("CONTROLLER", "Flex controller", "`<type> [range <min> <max>] <name>`"),
    ("RULE", "Flex rule", "`<flexdesc> = <expression>`"),
]


def _flex_lines(arm_obj, kind):
    return [str(x) for x in (arm_obj.get(FLEX_KEYS[kind]) or ())]


def _write_flex(arm_obj, kind, lines):
    """Reassign the whole list, which is the only write a string ID property takes.

    Reading one back hands over a plain Python copy, so `arm[key][0] = x` writes into the
    copy and is discarded -- Blender's own Custom Properties list cannot edit one either.
    A running preview is rebuilt; the message is why it stopped, if it did.
    """
    arm_obj[FLEX_KEYS[kind]] = list(lines)
    return preview_mod.refresh(arm_obj)


def _flex_type_search(self, context, edit_text):
    return blender_export.FLEX_TYPES


def _flex_compose(kind, ctype, name, expr, rng=(0.0, 1.0)):
    """The line these fields spell, or ValueError saying what is wrong with them."""
    if kind == "CONTROLLER":
        line = blender_export.flex_controller_line(ctype.strip(), rng[0], rng[1],
                                                   name.strip())
        blender_export.flex_controller_fields(line)
        return line
    if not name.strip():
        raise ValueError("a flex rule names the flex it drives, and this one names none")
    if "=" in name:
        raise ValueError("a flex name cannot carry `=`")
    if not expr.strip():
        raise ValueError("flex rule %r has no expression" % name.strip())
    return "%s = %s" % (name.strip(), expr.strip())


def _flex_cited(arm_obj, name):
    """The first flex rule reading this controller, or None. `%name` in a rule is a flex."""
    pat = re.compile(r"(?<![%%\w])%s(?!\w)" % re.escape(name), re.IGNORECASE)
    return next((r for r in _flex_lines(arm_obj, "RULE")
                 if pat.search(r.split("=", 1)[-1])), None)


def _flex_refuse(arm_obj, index, line):
    """Why this controller line cannot stand at `index`, or None.

    A rule resolves a controller by NAME and by nothing else -- the engine patches `link`
    at load from a process-global name table -- so a duplicate drives the first silently
    and a rename leaves every rule that cited the old name driving nothing.
    """
    lines = _flex_lines(arm_obj, "CONTROLLER")
    try:
        name = blender_export.flex_controller_fields(line)[3]
    except ValueError as e:
        return str(e)
    for k, other in enumerate(lines):
        if k == index:
            continue
        try:
            if blender_export.flex_controller_fields(other)[3] == name:
                return ("another flex controller is already named %r, and a rule names a "
                        "controller by its name alone" % name)
        except ValueError:
            pass
    if 0 <= index < len(lines):
        was = blender_export.flex_controller_fields(lines[index])[3]
        cited = _flex_cited(arm_obj, was) if was != name else None
        if cited is not None:
            return ("flex rule %r names %r, so renaming it to %r would leave that rule "
                    "driving nothing" % (cited, was, name))
    return None


def _flex_armature(context):
    obj = getattr(context, "object", None)
    return obj if obj is not None and obj.type == "ARMATURE" else None


_FLEX_RANGE = ("A rule reads the controller in these units: the server normalises a value "
               "to (v - min) / (max - min) and the client maps it back to "
               "w * (max - min) + min before the rules run. 0..1 on all 8649 shipped "
               "controllers")


def _draw_flex_dialog(self, context):
    col = self.layout.column()
    if self.kind == "CONTROLLER":
        col.prop(self, "ctype")
        col.prop(self, "name")
        row = col.row(align=True)
        row.prop(self, "lo")
        row.prop(self, "hi")
        col.label(text="a rule reads this controller in min..max units", icon="INFO")
    else:
        col.prop(self, "name", text="Flex")
        col.prop(self, "expr")


class VTMB_OT_edit_flex_line(bpy.types.Operator):
    bl_idname = "vtmb.edit_flex_line"
    bl_label = "Edit flex line"
    bl_description = "Rewrite one flex controller or flex rule"
    bl_options = {"REGISTER", "UNDO"}

    kind: bpy.props.EnumProperty(name="Array", items=FLEX_KIND_ITEMS,
                                 default="CONTROLLER")
    index: bpy.props.IntProperty(name="Line", default=0, min=0)
    ctype: bpy.props.StringProperty(
        name="Type", default="mouth", search=_flex_type_search,
        search_options={"SORT", "SUGGESTION"},
        description="One of the seven words the corpus carries, or any other -- the "
                    "field is a string in the file and not an enum")
    name: bpy.props.StringProperty(
        name="Name", default="",
        description="A controller's name, or the flex a rule drives. That name is the "
                    "only identity either has")
    expr: bpy.props.StringProperty(name="Expression", default="")
    lo: bpy.props.FloatProperty(name="Min", default=0.0, description=_FLEX_RANGE)
    hi: bpy.props.FloatProperty(name="Max", default=1.0, description=_FLEX_RANGE)

    @classmethod
    def poll(cls, context):
        return _flex_armature(context) is not None

    def invoke(self, context, event):
        lines = _flex_lines(_flex_armature(context), self.kind)
        if 0 <= self.index < len(lines):
            line = lines[self.index]
            if self.kind == "CONTROLLER":
                try:
                    fields = blender_export.flex_controller_fields(line)
                    self.ctype, self.name = fields[0], fields[3]
                    self.lo, self.hi = fields[1], fields[2]
                except ValueError:
                    self.name = line
            elif "=" in line:
                self.name, self.expr = (x.strip() for x in line.split("=", 1))
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    draw = _draw_flex_dialog

    def execute(self, context):
        arm_obj = _flex_armature(context)
        lines = _flex_lines(arm_obj, self.kind)
        if not 0 <= self.index < len(lines):
            self.report({"ERROR"}, "there is no %s line %d"
                        % (self.kind.lower(), self.index))
            return {"CANCELLED"}
        rng = [0.0, 1.0]
        if self.kind == "CONTROLLER":
            try:
                fields = blender_export.flex_controller_fields(lines[self.index])
                rng = [fields[1], fields[2]]
            except ValueError:
                pass
            # Run without the dialog, a field the caller did not set keeps the line's own.
            for k, key in enumerate(("lo", "hi")):
                if self.properties.is_property_set(key):
                    rng[k] = getattr(self, key)
        try:
            line = _flex_compose(self.kind, self.ctype, self.name, self.expr, rng)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if self.kind == "CONTROLLER":
            why = _flex_refuse(arm_obj, self.index, line)
            if why:
                self.report({"ERROR"}, why)
                return {"CANCELLED"}
        lines[self.index] = line
        why = _write_flex(arm_obj, self.kind, lines)
        self.report({"INFO"}, "line %d is now %r" % (self.index, line))
        if why:
            self.report({"WARNING"}, why)
        return {"FINISHED"}


class VTMB_OT_add_flex_line(bpy.types.Operator):
    bl_idname = "vtmb.add_flex_line"
    bl_label = "Add flex line"
    bl_description = "Append a flex controller or a flex rule"
    bl_options = {"REGISTER", "UNDO"}

    kind: bpy.props.EnumProperty(name="Array", items=FLEX_KIND_ITEMS,
                                 default="CONTROLLER")
    ctype: bpy.props.StringProperty(
        name="Type", default="mouth", search=_flex_type_search,
        search_options={"SORT", "SUGGESTION"})
    name: bpy.props.StringProperty(name="Name", default="")
    expr: bpy.props.StringProperty(name="Expression", default="")
    lo: bpy.props.FloatProperty(name="Min", default=0.0, description=_FLEX_RANGE)
    hi: bpy.props.FloatProperty(name="Max", default=1.0, description=_FLEX_RANGE)

    @classmethod
    def poll(cls, context):
        return _flex_armature(context) is not None

    def invoke(self, context, event):
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    draw = _draw_flex_dialog

    def execute(self, context):
        arm_obj = _flex_armature(context)
        lines = _flex_lines(arm_obj, self.kind)
        try:
            line = _flex_compose(self.kind, self.ctype, self.name, self.expr,
                                 (self.lo, self.hi))
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if self.kind == "CONTROLLER":
            why = _flex_refuse(arm_obj, len(lines), line)
            if why:
                self.report({"ERROR"}, why)
                return {"CANCELLED"}
        why = _write_flex(arm_obj, self.kind, lines + [line])
        self.report({"INFO"}, "appended %r" % line)
        if why:
            self.report({"WARNING"}, why)
        return {"FINISHED"}


class VTMB_OT_remove_flex_line(bpy.types.Operator):
    bl_idname = "vtmb.remove_flex_line"
    bl_label = "Remove flex line"
    bl_description = "Drop one flex controller or flex rule"
    bl_options = {"REGISTER", "UNDO"}

    kind: bpy.props.EnumProperty(name="Array", items=FLEX_KIND_ITEMS,
                                 default="CONTROLLER")
    index: bpy.props.IntProperty(name="Line", default=0, min=0)

    @classmethod
    def poll(cls, context):
        return _flex_armature(context) is not None

    def execute(self, context):
        arm_obj = _flex_armature(context)
        lines = _flex_lines(arm_obj, self.kind)
        if not 0 <= self.index < len(lines):
            self.report({"ERROR"}, "there is no %s line %d"
                        % (self.kind.lower(), self.index))
            return {"CANCELLED"}
        if self.kind == "CONTROLLER":
            try:
                was = blender_export.flex_controller_fields(lines[self.index])[3]
            except ValueError:
                was = None
            cited = _flex_cited(arm_obj, was) if was else None
            if cited is not None:
                self.report({"ERROR"}, "flex rule %r names %r, so dropping that controller "
                                       "would leave the rule driving nothing" % (cited, was))
                return {"CANCELLED"}
        gone = lines.pop(self.index)
        why = _write_flex(arm_obj, self.kind, lines)
        self.report({"INFO"}, "dropped %r" % gone)
        if why:
            self.report({"WARNING"}, why)
        return {"FINISHED"}


def draw_flex(lay, arm_obj):
    """The flex controllers and the flex rules, as the QC lines they are.

    Both are stored as text because studiomdl's own syntax is the only syntax either has
    -- Option_Flexcontroller and Option_Flexrule, studiomdl.cpp:2875 and :2914. A string
    list in an ID property cannot be edited in place, so every write here reassigns the
    whole list through `_write_flex` and the three operators are what reach it.
    """
    ctls = _flex_lines(arm_obj, "CONTROLLER")
    rules = _flex_lines(arm_obj, "RULE")
    box = lay.box()
    box.label(text="%d flex controller(s)" % len(ctls), icon="DRIVER")
    by_type = {}
    for line in ctls:
        by_type.setdefault(line.split(None, 1)[0] if line else "?", []).append(line)
    if by_type:
        box.label(text=", ".join("%s %d" % (t, len(by_type[t])) for t in sorted(by_type)))
    for k, line in enumerate(ctls):
        row = box.row(align=True)
        row.label(text=line)
        op = row.operator("vtmb.edit_flex_line", text="", icon="GREASEPENCIL")
        op.kind, op.index = "CONTROLLER", k
        op = row.operator("vtmb.remove_flex_line", text="", icon="X")
        op.kind, op.index = "CONTROLLER", k
    box.operator("vtmb.add_flex_line", text="Add controller",
                 icon="ADD").kind = "CONTROLLER"
    box.label(text="every shipped controller ranges 0..1; Add and Edit set another, which "
                   "a rule reads in those units", icon="INFO")

    box = lay.box()
    box.label(text="%d flex rule(s)" % len(rules), icon="SHAPEKEY_DATA")
    for k, line in enumerate(rules):
        row = box.row(align=True)
        row.label(text=line)
        op = row.operator("vtmb.edit_flex_line", text="", icon="GREASEPENCIL")
        op.kind, op.index = "RULE", k
        op = row.operator("vtmb.remove_flex_line", text="", icon="X")
        op.kind, op.index = "RULE", k
    box.operator("vtmb.add_flex_line", text="Add rule", icon="ADD").kind = "RULE"


class VTMB_PT_flex(bpy.types.Panel):
    bl_label = "VTMB flex controllers"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return is_vtmb_armature(context.object)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_flex(self.layout, context.object)


class VTMB_OT_flex_preview(bpy.types.Operator):
    bl_idname = "vtmb.flex_preview"
    bl_label = "Preview rules"
    bl_description = ("Drive every shape key from the flex rules: a slider per controller, a "
                      "driven weight per flex and the renderer's window on each key. Run "
                      "again after a shape key or eyeball edit")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _flex_armature(context) is not None

    def execute(self, context):
        arm_obj = _flex_armature(context)
        try:
            n = preview_mod.start(arm_obj)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, "%d controller(s), %d driven flex weight(s), %d undriven, "
                              "%d shape key(s) driven" % n)
        return {"FINISHED"}


class VTMB_OT_flex_preview_stop(bpy.types.Operator):
    bl_idname = "vtmb.flex_preview_stop"
    bl_label = "Stop preview"
    bl_description = ("Remove the preview's drivers and properties and put each shape key's "
                      "value back")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm_obj = _flex_armature(context)
        return arm_obj is not None and bool(arm_obj.get(preview_mod.ON))

    def execute(self, context):
        preview_mod.stop(_flex_armature(context))
        self.report({"INFO"}, "the rule preview is off")
        return {"FINISHED"}


def draw_flex_preview(lay, arm_obj):
    """The preview's buttons and, while it runs, a slider per controller and per flex
    nothing drives."""
    on = bool(arm_obj.get(preview_mod.ON))
    row = lay.row(align=True)
    row.operator("vtmb.flex_preview", text="Rebuild preview" if on else "Preview rules",
                 icon="DRIVER")
    if not on:
        lay.label(text="drives each shape key from the rules; the export reads no key's "
                       "value", icon="INFO")
        return
    row.operator("vtmb.flex_preview_stop", text="Stop preview", icon="X")
    lay.label(text="lids drawn for a gaze straight ahead; a driven key cannot be dragged",
              icon="INFO")
    col = lay.column(align=True)
    for line in _flex_lines(arm_obj, "CONTROLLER"):
        try:
            name = blender_export.flex_controller_fields(line)[3]
        except ValueError:
            continue
        if preview_mod.CTL + name in arm_obj:
            col.prop(arm_obj, '["%s%s"]' % (preview_mod.CTL, name), text=name, slider=True)
    ad = arm_obj.animation_data
    driven = {fc.data_path for fc in ad.drivers} if ad is not None else set()
    free = sorted(k for k in arm_obj.keys() if k.startswith(preview_mod.FLEX)
                  and '["%s"]' % k not in driven)
    if free:
        lay.label(text="%d flex(es) nothing in the file drives" % len(free))
        col = lay.column(align=True)
        for k in free:
            col.prop(arm_obj, '["%s"]' % k, text=k[len(preview_mod.FLEX):], slider=True)


class VTMB_PT_flex_preview(bpy.types.Panel):
    bl_label = "Preview"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_parent_id = "VTMB_PT_flex"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return is_vtmb_armature(context.object)

    def draw(self, context):
        draw_flex_preview(self.layout, context.object)


FLEX_AUTHORED = "vtmb_flex_authored"


def _key_stamp(obj, k, renamed=None):
    """(flexdesc, window, in the file) for shape key k, off the stamps by key name.

    A key `vtmb.set_key_window` stamped is listed in `vtmb_flex_authored` and is not the
    file's, though both exports read its stamp the same way. `renamed` is
    `blender_export.renamed_authored_keys`'s for `obj`, where the caller has it."""
    name = obj.data.shape_keys.key_blocks[k].name
    # The next export moves the stamp, which drawing a panel can't.
    if renamed is None:
        renamed = blender_export.renamed_authored_keys(obj)
    if name in renamed:
        return (*renamed[name][1:], False)
    names = list(obj.get("vtmb_flex_names") or [])
    fd, t = blender_export.key_flex(name, names, obj.get("vtmb_flex_descs"),
                                    obj.get("vtmb_flex_targets") or [])
    mine = [str(x) for x in obj.get(FLEX_AUTHORED) or ()]
    return (fd, tuple(t if t is not None else build_mod.FLEX_TARGET),
            t is not None and name not in mine)


def _flex_writer(arm_obj, fd):
    """What writes a flexdesc's weight in the game, as a line of text, or None."""
    if arm_obj is None:
        return None
    for line in arm_obj.get("vtmb_flexrules") or ():
        line = str(line)
        if "=" in line and line.split("=", 1)[0].strip() == fd:
            return "weight written by flex rule %s" % line
    for objs in blender_export.eyeball_objects(arm_obj).values():
        for e in objs:
            lids = [str(x) for x in (e.get("vtmb_eyeball_lidflexes") or ())]
            if len(lids) == 8 and fd in lids[6:]:
                return "weight written by eyeball %s's %s lid" % (
                    e.name, "upper" if lids[6] == fd else "lower")
    return None


def draw_shape_key(lay, obj):
    """The active shape key as the file has it: its flex, its window, which step of that flex
    it is along the weight, and what writes the flex's weight."""
    key = obj.data.shape_keys
    k = obj.active_shape_key_index
    if key is None or not 0 <= k < len(key.key_blocks):
        return
    if k == 0:
        lay.label(text="the rest shape, which no flex record holds")
        return
    if blender_export.prestamp_flexes(obj):
        lay.label(text="imported before 2026-10-15, so nothing says which flex this key is; "
                       "re-import the model", icon="ERROR")
        return
    renamed = blender_export.renamed_authored_keys(obj)
    fd, t, filed = _key_stamp(obj, k, renamed)
    win = "(%s)" % ", ".join("%g" % c for c in t)
    col = lay.column(align=True)
    if filed:
        col.label(text="flex %s, window %s" % (fd, win))
    else:
        col.label(text="not in the file: written as flex %s, window %s" % (fd, win))
        col.label(text="an export from a donor writes it only with Shape keys as flexes on")
        col.operator("vtmb.set_key_window", text="Set flex and window", icon="PREFERENCES")
    stamps = [_key_stamp(obj, j, renamed) for j in range(1, len(key.key_blocks))]
    steps = sorted((stamp[1], kb.name) for kb, stamp in zip(key.key_blocks[1:], stamps)
                   if stamp[0] == fd)
    at = steps.index((t, key.key_blocks[k].name)) + 1
    col.label(text="step %d of %d of flex %s along its weight" % (at, len(steps), fd))
    arm_obj = owning_armature(obj)
    writer = _flex_writer(arm_obj, fd)
    if writer:
        col.label(text=writer)
    else:
        col.label(text="nothing writes its weight, so the game holds it at 0, where this "
                       "window draws %g" % preview_mod.window(t, 0.0), icon="ERROR")


def key_window_refused(obj, k, fd, t):
    """Why shape key k cannot be stamped flex `fd` at window `t`, or None."""
    if blender_export.prestamp_flexes(obj):
        return blender_export._summed_keys(obj.name)
    renamed = blender_export.renamed_authored_keys(obj)
    if _key_stamp(obj, k, renamed)[2]:
        return ("key %r is the file's own; a new window would drop the file's record. Copy "
                "the key and give the copy its window" % obj.data.shape_keys.key_blocks[k].name)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", fd):
        return ("a flex rule reads a flex as %%name, the name a letter or _ and then letters, "
                "digits and _, so no rule could read %r" % fd)
    win = ", ".join("%g" % c for c in t)
    if not t[0] < t[3]:
        return ("window (%s) draws nothing: the renderer skips every weight at or under the "
                "first and at or over the last" % win)
    t = build_mod.flex_target_key(t)
    for j in range(1, len(obj.data.shape_keys.key_blocks)):
        fj, tj, _filed = _key_stamp(obj, j, renamed)
        if j != k and (fj, build_mod.flex_target_key(tj)) == (fd, t):
            return ("key %r is already flex %s at that window, and two keys on one window "
                    "would come back as one" % (obj.data.shape_keys.key_blocks[j].name, fd))
    return None


def move_stamps_to_renamed_keys(op, objs):
    """Runs `blender_export.move_stamps_to_renamed_keys` on `objs` and reports what it moved."""
    for obj in objs:
        for old, new, text in blender_export.move_stamps_to_renamed_keys(obj):
            op.report({"INFO"}, "%s: the shape key %s was called %s when its flex and window were "
                                "set in the panel, and is written as %s"
                      % (obj.name, new, old, text))


class VTMB_OT_set_key_window(bpy.types.Operator):
    bl_idname = "vtmb.set_key_window"
    bl_label = "Set flex and window"
    bl_description = ("Give a shape key the file did not carry the flex it is a step of and "
                      "the window the renderer ramps it over")
    bl_options = {"REGISTER", "UNDO"}

    flex: bpy.props.StringProperty(
        name="Flex", default="",
        description="The flex this key is a step of: its own name for a new flex, or another "
                    "key's flex to make this one its next step")
    window: bpy.props.FloatVectorProperty(
        name="Window", size=4, default=build_mod.FLEX_TARGET,
        description="t0..t3: the key ramps in from t0 to t1, holds to t2 and ramps out to t3 "
                    "over the flex's weight. (0, 1, 10, 11) is studiomdl's default")

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "MESH" and obj.data.shape_keys is not None
                and 0 < obj.active_shape_key_index < len(obj.data.shape_keys.key_blocks)
                and not _key_stamp(obj, obj.active_shape_key_index)[2])

    def invoke(self, context, event):
        obj = context.object
        fd, t, _filed = _key_stamp(obj, obj.active_shape_key_index)
        self.flex, self.window = fd, t
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.object
        k = obj.active_shape_key_index
        name = obj.data.shape_keys.key_blocks[k].name
        fd = self.flex.strip() or name
        t = tuple(float(c) for c in self.window)
        why = key_window_refused(obj, k, fd, t)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        move_stamps_to_renamed_keys(self, [obj])
        names = [str(x) for x in obj.get("vtmb_flex_names") or ()]
        descs = [str(x) for x in obj.get("vtmb_flex_descs") or ()]
        targets = [[float(c) for c in x] for x in obj.get("vtmb_flex_targets") or ()]
        mine = [str(x) for x in obj.get(FLEX_AUTHORED) or ()]
        if name in names:
            at = names.index(name)
            descs[at], targets[at] = fd, list(t)
        else:
            names.append(name)
            descs.append(fd)
            targets.append(list(t))
        if name not in mine:
            mine.append(name)
        obj["vtmb_flex_names"], obj["vtmb_flex_descs"] = names, descs
        obj["vtmb_flex_targets"], obj[FLEX_AUTHORED] = targets, mine
        blender_export.stamp_authored_key_places(obj)
        self.report({"INFO"}, "key %s is flex %s at window (%s)"
                    % (name, fd, ", ".join("%g" % c for c in t)))
        arm_obj = owning_armature(obj)
        why = preview_mod.refresh(arm_obj) if arm_obj is not None else None
        if why:
            self.report({"WARNING"}, why)
        return {"FINISHED"}


class VTMB_PT_shape_key(bpy.types.Panel):
    bl_label = "VTMB flex"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_parent_id = "DATA_PT_shape_keys"

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "MESH" and obj.data.shape_keys is not None
                and (obj.get("vtmb_flex_names") is not None or is_vtmb_object(obj)))

    def draw(self, context):
        draw_shape_key(self.layout, context.object)


class VTMB_PT_accessories(bpy.types.Panel):
    bl_label = "VTMB attachments and hitboxes"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return is_vtmb_armature(context.object)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_accessories(self.layout, context, context.object)


class VTMB_OT_add_cdtexture(bpy.types.Operator):
    bl_idname = "object.vtmb_add_cdtexture"
    bl_label = "Add material directory"
    bl_description = ("Pick a .vmt, or the directory holding them, and add where it sits "
                      "under materials/")
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN"})
    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"HIDDEN"})
    filter_glob: bpy.props.StringProperty(default="*.vmt", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE"

    def invoke(self, context, event):
        game_root, mods, _extra = _prefs(context)
        for m in mods:
            start = os.path.join(game_root, m, paths_mod.MATERIALS_DIR)
            if game_root and os.path.isdir(start):
                self.directory = start + os.sep
                break
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        pick = self.filepath or self.directory
        if not pick:
            return {"CANCELLED"}
        name = None
        if os.path.isfile(pick):
            name = os.path.splitext(os.path.basename(pick))[0]
            pick = os.path.dirname(pick)
        rel = paths_mod.content_relative(pick, paths_mod.MATERIALS_DIR)
        if rel is None:
            self.report({"ERROR"}, "%s is not under a materials/ directory, so there is no "
                                   "engine path for it" % pick)
            return {"CANCELLED"}
        out = _append(context.object, CDTEXTURE, rel + "/")
        if name:
            self.report({"INFO"}, "added %s/ -- a material slot named %r resolves through "
                                  "it now (%d director%s)"
                        % (rel, name, len(out), "y" if len(out) == 1 else "ies"))
        else:
            self.report({"INFO"}, "added %s/ (%d director%s)"
                        % (rel, len(out), "y" if len(out) == 1 else "ies"))
        return {"FINISHED"}


class VTMB_OT_add_include(bpy.types.Operator):
    bl_idname = "object.vtmb_add_include"
    bl_label = "Add chained model"
    bl_description = ("Pick a .mdl whose animations this one should read, and add where it "
                      "sits under models/")
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN"})
    filter_glob: bpy.props.StringProperty(default="*.mdl", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE"

    def invoke(self, context, event):
        game_root, mods, _extra = _prefs(context)
        for m in mods:
            start = os.path.join(game_root, m, paths_mod.MODELS_DIR)
            if game_root and os.path.isdir(start):
                self.filepath = start + os.sep
                break
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        rel = paths_mod.content_relative(self.filepath, paths_mod.MODELS_DIR)
        if rel is None:
            self.report({"ERROR"}, "%s is not under a models/ directory, so there is no "
                                   "engine path for it" % self.filepath)
            return {"CANCELLED"}
        out = _append(context.object, INCLUDES, paths_mod.MODELS_DIR + "/" + rel)
        self.report({"INFO"}, "added %s/%s (%d chained)"
                    % (paths_mod.MODELS_DIR, rel, len(out)))
        return {"FINISHED"}


class VTMB_OT_check_paths(bpy.types.Operator):
    bl_idname = "object.vtmb_check_paths"
    bl_label = "Check paths"
    bl_description = ("Resolve every chained model, and every material slot name against "
                      "the directories above, using Game root")
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE"

    def execute(self, context):
        obj = context.object
        content = _content(context, obj)
        if content is None:
            self.report({"ERROR"}, "no content root: set Game root in the add-on "
                                   "preferences, or open a model from an install")
            return {"CANCELLED"}
        names = scene_material_names(context, obj)
        bad = blender_import.missing_paths(
            content, blender_scratch.scene_includes(obj),
            blender_scratch.scene_cdtextures(obj), names)
        for kind in ("includes", "materials"):
            if bad[kind]:
                self.report({"WARNING"}, "%d %s resolve against nothing: %s"
                            % (len(bad[kind]), kind, ", ".join(bad[kind][:4])))
        if not bad["includes"] and not bad["materials"]:
            self.report({"INFO"}, "all %d chained and all %d material slots resolve"
                        % (len(blender_scratch.scene_includes(obj)), len(names)))
        return {"FINISHED"}


class VTMB_PT_armature(bpy.types.Panel):
    bl_label = "VTMB"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE"

    def draw(self, context):
        obj = context.object
        lay = self.layout
        lay.use_property_split = False
        if not is_vtmb_armature(obj):
            lay.label(text="Not imported and no VTMB bone set, so the VTMB panels are hidden",
                      icon="INFO")
            lay.operator(VTMB_OT_mark_armature.bl_idname, icon="CHECKMARK").value = True
            return
        lay.operator(VTMB_OT_mark_armature.bl_idname, text="Unmark: hide the VTMB panels",
                     icon="X").value = False

        col = lay.column(align=True)
        col.label(text="Material directories, under materials/", icon="MATERIAL")
        row = col.row(align=True)
        row.prop(obj, "vtmb_cdtexture_text", text="")
        row.operator(VTMB_OT_add_cdtexture.bl_idname, text="", icon="FILEBROWSER")
        for p in blender_scratch.scene_cdtextures(obj)[:6]:
            col.label(text="    materials/" + p)

        col = lay.column(align=True)
        col.prop(obj, "vtmb_surfaceprop_text")
        if obj.get("vtmb_surfaceprop") is None:
            col.label(text="unset: a donor export keeps the donor's, and an export with no "
                           "donor asks in its dialog", icon="INFO")

        col = lay.column(align=True)
        col.label(text="Animation chain, joined by bone name", icon="ACTION")
        row = col.row(align=True)
        row.prop(obj, "vtmb_includes_text", text="")
        row.operator(VTMB_OT_add_include.bl_idname, text="", icon="FILEBROWSER")
        for p in blender_scratch.scene_includes(obj)[:6]:
            col.label(text="    " + p)

        lay.operator(VTMB_OT_check_paths.bl_idname, icon="VIEWZOOM")
        lay.operator("object.vtmb_merge_skeleton", text="Add bones from a .mdl",
                     icon="ARMATURE_DATA")

        col = lay.column(align=True)
        col.label(text="Model header, in the armature's space", icon="OBJECT_ORIGIN")
        for key, _off in blender_export.HDR_VECTORS:
            col.prop(obj, key + "_xyz")
        if any(obj.get(key) is None for key, _off in blender_export.HDR_VECTORS):
            if blender_export.source_vectors(obj.get("vtmb_source")):
                col.label(text="an unset one is read off the imported file", icon="INFO")
            else:
                col.label(text="an unset one is not in any file this armature names: what "
                               "is shown is what the no-donor export writes", icon="ERROR")
                col.label(text="a donor export keeps the donor's, until one component is "
                               "edited, which sets all three")


_FILE_RATES = {}


def _file_rate(action):
    """The frame rate of the animation `action` replaces in its armature's file, which an
    export into that file keeps where the action has no rate of its own. Else None."""
    obj = bpy.context.object
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"
            and (o == obj or action in blender_export.armature_actions(o))]
    for arm_obj in sorted(arms, key=lambda o: o != obj):
        path = str(arm_obj.get("vtmb_source") or "")
        try:
            key = (path, os.path.getmtime(path))
            if key not in _FILE_RATES:
                m = mdl_mod.Mdl(path)
                _FILE_RATES.clear()
                _FILE_RATES[key] = [(a.name, a.fps) for a in m.anims]
        except (OSError, ValueError, struct.error):
            continue
        rates = _FILE_RATES[key]
        found = blender_export.match_indices([n for n, _r in rates], path, arm_obj)[0]
        for i, act in found.items():
            if act == action:
                return rates[i][1]
    return None


def _frame_rate_get(action):
    return (blender_export.stored_rate(action) or _file_rate(action)
            or blender_export.scene_rate(bpy.context.scene))


def _frame_rate_set(action, value):
    # Blender applies the property's `min` to a typed value and not to a script's.
    action["vtmb_fps"] = max(0.01, value)


def draw_action_fields(lay, act, arm_obj=None):
    """The per-action fields, wherever they are hosted.

    Two panels draw them -- the Action editor's sidebar, which is about the action on
    screen, and the Object Data tab's list, which is about the model's whole set -- and
    `operator-check.py` reads the `.prop(act, ...)` calls out of this one function, so a
    field added here is a field both hosts get and the check counts.

    `arm_obj` is only what `_activity_line` resolves the sequence stash through. The Action
    editor has no armature in its context and passes what `_active_owner` or else
    `_action_armature` finds, None where no armature has the action.
    """
    col = lay.column(align=True)
    col.prop(act, "vtmb_root_motion_choice", text="")
    if act.get(blender_export.MODE_ATTR) is None:
        col.label(text="    → " + _fallback_line(act))

    col = lay.column(align=True)
    col.prop(act, "vtmb_frame_rate")
    if act.get("vtmb_fps") is None:
        file_rate, scene_rate = _file_rate(act), blender_export.scene_rate(bpy.context.scene)
        if file_rate:
            col.label(text="    → written with a donor: %.4g, the file's rate" % file_rate)
        col.label(text="    → written with no donor: %.4g, the scene's rate" % scene_rate
                  if file_rate else "    → the scene's rate")

    col = lay.column(align=True)
    col.prop(act, "vtmb_loops")
    delta = _seq_bit_get(act, 0x0004)
    for attr, bit, _name, _desc in SEQ_FLAG_BITS:
        row = col.row()
        row.active = delta or bit != 0x0010
        row.prop(act, attr)
    col.prop(act, "vtmb_seq_flags_other")
    if act.get("vtmb_flags"):
        col.label(text="animation flags 0x%04x, carried as they are: no reachable game "
                       "code reads them" % int(act["vtmb_flags"]))
    col.prop(act, "vtmb_activity_text")
    if _shown_field(act, "vtmb_activity") is None:
        col.label(text="    → " + _activity_line(arm_obj, act))

    nmv = act.get("vtmb_movements")
    if nmv is not None:
        col = lay.column(align=True)
        col.label(text="came from an animation with %d movement block%s"
                       % (nmv, "" if nmv == 1 else "s"), icon="INFO")
        col.label(text="keys %s the travel"
                       % ("carry" if act.get("vtmb_root_motion") else "do not carry"))


# `keep` and `extract` differ only after the comma in MODE_ITEMS, so a truncation of
# those labels cannot tell them apart in one list column.
SHORT_MODES = {
    "keep": "engine carries, as the file has it",
    "extract": "engine carries, fitted to the keys",
    "none": "skeleton moves",
    "in_place": "nothing moves",
}


def _mode_label(act):
    """The short name of the mode this action writes, stamped or fallen back to."""
    try:
        mode = blender_export.root_motion_mode(act, blender_export.PER_ACTION)
    except ValueError:
        return "bad value"
    return SHORT_MODES.get(mode, mode)


def listed_action(obj):
    """The action `VTMB_PT_actions` is editing, or None.

    The index is into all of `bpy.data.actions` rather than into the filtered view, which
    is what `template_list` stores, so deleting an action leaves it past the end. It is
    an RNA property and not a key, so `obj.get` does not see it.
    """
    if obj is None:
        return None
    acts = bpy.data.actions
    i = int(getattr(obj, "vtmb_action_index", 0))
    return acts[i] if 0 <= i < len(acts) else None


def chain_paths(obj):
    """The set of `.mdl` an import read into this armature, ready to compare against an
    action's `vtmb_source`.

    Compared as normalised strings and not with `os.path.samefile`: a model served out of
    a `.vpk` has no file to stat, so `samefile` raises there and would cost a syscall per
    action per redraw where it does not. Both sides of the compare are written by one
    import from one loader, so the strings are identical by construction.
    """
    got = obj.get(CHAIN) if obj is not None else None
    if not got:
        return None
    return {os.path.normcase(os.path.normpath(p)) for p in got if p}


class VTMB_OT_copy_action(bpy.types.Operator):
    bl_idname = "vtmb.copy_action"
    bl_label = "Copy into this model"
    bl_description = ("Copy this action, which came from another file such as an include, "
                      "so that an export of this model with Add the rest as new appends it "
                      "as a new animation. The copy keeps the keys, frame rate, activity "
                      "and root motion, and becomes the assigned action")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        act = listed_action(obj)
        return (act is not None and obj.type == "ARMATURE" and bool(obj.get("vtmb_source"))
                and blender_export.from_another_file(act, obj["vtmb_source"]))

    def execute(self, context):
        obj = context.object
        act = listed_action(obj)
        try:
            taken = {a.name for a in mdl_mod.Mdl(obj["vtmb_source"]).anims}
        except Exception as exc:
            self.report({"ERROR"}, "cannot read %s: %s"
                        % (obj.get("vtmb_source"), getattr(exc, "reason", exc)))
            return {"CANCELLED"}
        # A name the file already has would replace that animation instead of appending.
        base = str(act.get("vtmb_anim_name") or act.name.rpartition("|")[2])
        name, n = base, 0
        while name in taken or name in bpy.data.actions:
            n += 1
            name = "%s.%03d" % (base, n)
        new = act.copy()
        new.name = name
        new.use_fake_user = True
        for key in ("vtmb_source", "vtmb_anim_index", "vtmb_anim_name",
                    blender_import.IMPORT, blender_export.FILE_DIGEST,
                    blender_export.FILE_SEQUENCE_FIELDS, blender_export.FILE_RATE,
                    blender_export.INCLUDE_DIGEST, blender_export.INCLUDE_HAS_KEYS):
            if key in new:
                del new[key]
        new[blender_export.COPY_OF] = base
        ad = obj.animation_data or obj.animation_data_create()
        ad.action = new
        blender_import._bind_slot(obj, new)
        obj.vtmb_action_index = bpy.data.actions.find(new.name)
        self.report({"INFO"}, "%s copied as %s, which an export of %s appends"
                    % (act.name, new.name, os.path.basename(obj["vtmb_source"])))
        return {"FINISHED"}


class VTMB_UL_actions(bpy.types.UIList):
    """Every action in the blend that could be this model's, and the mode each writes.

    An action stamped for a model this import never read is dropped; one with no stamp is
    kept, because that is what an action authored in the scene looks like and dropping it
    would hide exactly the ones a user made. The comparison is against every file the
    import opened -- `vtmb_chain` -- and not against the armature's own `vtmb_source`,
    because on a default import almost every action comes from an include and matches the
    armature's source nowhere. An armature carrying no `vtmb_chain` filters nothing: that
    is a blend written before the key existed, and an unfiltered list loses none of it.
    """

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon="ACTION")
        sub = row.row()
        sub.alignment = "RIGHT"
        # Dimmed where the mode is the import's fallback and not a stamp, so the list
        # never shows a derived value looking like a decision someone made.
        sub.active = item.get(blender_export.MODE_ATTR) is not None
        sub.label(text=_mode_label(item))

    def filter_items(self, context, data, propname):
        acts = getattr(data, propname)
        mine = chain_paths(context.object)
        played = blender_export.armature_actions(context.object)
        bit = self.bitflag_filter_item
        flt = [bit] * len(acts)
        if mine:
            for i, a in enumerate(acts):
                own = a.get("vtmb_source")
                if own and os.path.normcase(os.path.normpath(own)) not in mine \
                        and a not in played:
                    flt[i] = 0
        helper = bpy.types.UI_UL_list
        if self.filter_name:
            named = helper.filter_items_by_name(self.filter_name, bit, acts, "name")
            flt = [f & n for f, n in zip(flt, named)]
        order = []
        if self.use_filter_sort_alpha:
            order = helper.sort_items_by_name(acts, "name")
        return flt, order


class VTMB_PT_actions(bpy.types.Panel):
    bl_label = "VTMB animations"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return is_vtmb_armature(context.object)

    def draw(self, context):
        obj = context.object
        lay = self.layout
        lay.use_property_split = False
        lay.template_list("VTMB_UL_actions", "", bpy.data, "actions",
                          obj, "vtmb_action_index", rows=6)
        act = listed_action(obj)
        if act is None:
            lay.label(text="the blend holds no action", icon="INFO")
            return
        draw_action_fields(lay, act, obj)
        if VTMB_OT_copy_action.poll(context):
            lay.label(text="from %s, so an export of this model does not write it"
                      % os.path.basename(act["vtmb_source"]), icon="INFO")
            lay.operator("vtmb.copy_action", icon="DUPLICATE")
        ad = obj.animation_data
        if ad is None or ad.action is not act:
            lay.label(text="not the assigned action -- an export with target Active "
                           "writes %s" % (ad.action.name if ad and ad.action
                                          else "nothing"), icon="INFO")


class VTMB_PT_action(bpy.types.Panel):
    bl_label = "VTMB"
    bl_space_type = "DOPESHEET_EDITOR"
    bl_region_type = "UI"
    bl_category = "VTMB"

    @classmethod
    def poll(cls, context):
        return poll_action_panel(context)

    def draw(self, context):
        act = panel_action(context)
        lay = self.layout
        lay.use_property_split = False
        lay.label(text=act.name, icon="ACTION")
        draw_action_fields(lay, act,
                           _active_owner(context, act) or _action_armature(context, act))


# Only the ids whose handler carries its own name: HandleAnimEvent's third arm, 4005,
# reaches entity+0x6f0, and the other 33 the corpus ships have no located handler at all.
EVENT_HANDLERS = {
    2070: "TurnOffPhysicsChain",
    2071: "TurnOnPhysicsChain",
}


def _stash_name(arm_obj, act):
    """The name that the sequences of `arm_obj` have for `act`'s animation, or None for an
    action that another import made and this armature does not play.

    An action imported with the armature has its animation's name, also after a rename or
    where Blender had to call it "run_0.001". A copy made of it since has its own.
    """
    is_own = blender_export.same_file(arm_obj.get("vtmb_source"), act.get("vtmb_source"))
    was = blender_export.name_in_own_file(arm_obj, act)
    if was is None:
        return act.name
    if (is_own and act.get(blender_import.IMPORT) != arm_obj.get(blender_import.IMPORT)
            and act not in blender_export.armature_actions(arm_obj)):
        return None
    if act.name == was or any(str(col[0]) == act.name
                              for seq in arm_obj.get("vtmb_sequences") or ()
                              for col in list(seq.get("blends") or ())[:1] if len(col)):
        return act.name
    if not is_own:
        return str(was)
    keys = ("vtmb_anim_name", "vtmb_anim_index", "vtmb_source", blender_import.IMPORT)
    alike = [a for a in bpy.data.actions if all(a.get(k) == act.get(k) for k in keys)]
    return str(was) if blender_export.first_of_copies(alike, was) == act else act.name


def _action_seqs(arm_obj, act):
    """[(stash index, sequence)] whose first blend is this action. A sequence that the scene
    added holds the action itself, which a rename does not lose."""
    if arm_obj is None or not arm_obj.get("vtmb_sequences"):
        return []
    name, out, exact = _stash_name(arm_obj, act), [], []
    own = blender_export.same_file(arm_obj.get("vtmb_source"), act.get("vtmb_source"))
    for k, seq in enumerate(arm_obj.get("vtmb_sequences")):
        blends = seq.get("blends") or []
        if seq.get("action") is not None:
            if seq["action"] == act:
                out.append((k, seq))
        elif name is not None and blends and blends[0] and blends[0][0] == name:
            out.append((k, seq))
            # Three shipped models have two animations of one name.
            cells = seq.get("blend_index") or []
            if own and cells and cells[0] and cells[0][0] == act.get("vtmb_anim_index"):
                exact.append((k, seq))
    return exact or out


def _action_seq(arm_obj, act):
    """The first of `_action_seqs`, else (None, None)."""
    return (_action_seqs(arm_obj, act) or [(None, None)])[0]


def _active_owner(context, act):
    """The active armature, or that of the active mesh, where the action is one of its own,
    with or without a sequence. Else None."""
    obj = owning_armature(context.object)
    return obj if can_have_new_sequence(obj, act) and (
        _is_sharing(obj, act) or blender_export.has_sequence_removed(obj, act)) else None


def _action_armature(context, act):
    """The armature whose sequences of this action the panels show and edit: `_active_owner`,
    or None where that has none, else `_armature_with_sequence`."""
    obj = _active_owner(context, act)
    if obj is not None:
        return obj if _action_seqs(obj, act) else None
    return _armature_with_sequence(context, act)


def _armature_with_sequence(context, act):
    """The armature whose sequences name this action: the active one where it plays the
    action or was imported with it, else one imported with it, else any."""
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE" and _action_seqs(o, act)]
    own = [o for o in arms if o.get(blender_import.IMPORT) == act.get(blender_import.IMPORT)
           and blender_export.same_file(o.get("vtmb_source"), act.get("vtmb_source"))]
    obj = owning_armature(context.object)
    if obj in arms and (not own or obj in own or act in blender_export.armature_actions(obj)):
        return obj
    return (own or arms or [None])[0]


def can_have_new_sequence(arm_obj, act):
    """Whether an action with no sequence can be given one on `arm_obj`: all but an include's
    action, whose sequences the include has, unless an export wrote it into the own file."""
    return (is_vtmb_armature(arm_obj) and _stash_name(arm_obj, act) is not None
            and (blender_export.name_in_own_file(arm_obj, act) is not None
                 or not blender_export.is_imported_for(act, arm_obj)
                 or not blender_export.from_another_file(act, arm_obj.get("vtmb_source"))))


def _new_sequence_armature(context, act):
    """The active armature where an action with no sequence yet can be given one, or None."""
    arm_obj = owning_armature(context.object)
    return arm_obj if can_have_new_sequence(arm_obj, act) else None


def _free_label(arm_obj, name):
    taken = {str(x.get("label") or "") for x in arm_obj.get("vtmb_sequences") or ()}
    label, n = name, 1
    while label in taken:
        n += 1
        label = "%s_%d" % (name, n)
    return label


def _first_label(arm_obj, act):
    """A free label for the first sequence of an action: its animation's name, without a
    number Blender added."""
    name = _stash_name(arm_obj, act)
    # A copy in the file the action came from keeps its number: the original has the name.
    if name == act.name and not blender_export.same_file(arm_obj.get("vtmb_source"),
                                                         act.get("vtmb_source")):
        name = blender_export.written_names([act])[act]
    return _free_label(arm_obj, name)


def _events_of_animation(stash, act):
    """The events of the sequences in `stash` whose first animation is the one that `act` was
    imported from, or None where there is no such sequence."""
    alike, exact, is_played = [], [], False
    for seq in stash:
        name, index = ([str(x) for col in list(seq.get(key) or ())[:1] for x in col[:1]]
                       for key in ("blends", "blend_index"))
        if name == [act.get("vtmb_anim_name")]:
            is_played = True
            alike += (dict(e) for e in seq.get("events") or ())
            if index == [str(act.get("vtmb_anim_index"))]:
                exact += (dict(e) for e in seq.get("events") or ())
    return exact or alike if is_played else None


def _file_events(act):
    """`_events_of_animation` in the file that `act` was imported from."""
    try:
        m = mdl_mod.Mdl(str(act.get("vtmb_source")))
    except (OSError, mdl_mod.UnreadableFile):
        return None
    return _events_of_animation(blender_import.sequence_stash(m), act)


def _has_markers_of_0_2_52(act):
    """Whether version 0.2.52 of the addon imported the action, or the one it is a copy of, and
    put the event markers on it, which it kept no record of."""
    return bool(_markers(act)) and "vtmb_numframes" in act and not any(
        key in act for key in (blender_import.IMPORT, blender_export.COPY_OF, EVENT_MARKERS,
                               EVENT_FRAMES))


def _stamp_markers_of_0_2_52(arm_obj, act):
    """Stamp the markers of a copied action as the original's events that they stand for.
    Returns the ids of the markers whose events neither the scene nor the file has."""
    in_scene = _events_of_animation(arm_obj.get("vtmb_sequences") or (), act)
    ids = {int(mk.name[6:]) for mk in _markers(act)}
    events = in_scene or []
    lacking = ids - {int(e.get("event") or 0) for e in events}
    in_file = _file_events(act) if lacking else None
    events += [e for e in in_file or () if in_scene is None or int(e.get("event") or 0) in lacking]
    if not events:
        return sorted(ids) if in_scene is None and in_file is None else []
    # As that version placed them.
    span = [0, max(1, int(act["vtmb_numframes"]) - 1)]
    act[EVENT_MARKERS] = span + [x for e in events for x in (
        int(e.get("event") or 0), blender_export.frame_at(span, float(e.get("cycle") or 0.0)), 1)]
    act[MARKED_EVENTS] = events
    return []


def _copied_events(arm_obj, act, file_events=()):
    """The events of an action with no sequence: those the addon's markers on it stood for
    when it was copied."""
    # A .blend that an earlier version of the addon saved has them on the armature alone.
    left = ([dict(e) for e in act.get(MARKED_EVENTS) or ()]
            or _events_of_animation(arm_obj.get("vtmb_sequences") or (), act)
            or list(file_events or ()))
    span, rows = _stamped_markers(act)
    out = []
    for eid, frame, is_addons, _mk in rows:
        if not is_addons:
            continue
        length = float(max(1, span[1] - span[0]))
        cycle = min(1.0, max(0.0, (frame - span[0]) / length))
        got = min((k for k, e in enumerate(left) if int(e.get("event") or 0) == eid),
                  key=lambda k: abs(float(left[k].get("cycle") or 0.0) - cycle), default=None)
        e = {"type": 0, "options": ""} if got is None else left.pop(got)
        if got is None or blender_export.frame_at(span, float(e.get("cycle") or 0.0)) != frame:
            e["cycle"] = cycle
        e["event"] = eid
        # Two sequences of the original that have this event gave it two markers.
        num_in_sequence = max((sum(_event_key(x) == _event_key(e) for x in seq.get("events") or ())
                               for seq in arm_obj.get("vtmb_sequences") or ()), default=1)
        if sum(_event_key(x) == _event_key(e) for x in out) < max(1, num_in_sequence):
            out.append(e)
    return out


def _add_first_sequence(arm_obj, act, label=None):
    """Give an action with no sequence one in the stash, which the export appends, with the
    events a copy took along. With no activity or flags here, they are the action's own or the
    export's. Returns the ids of the copied events whose type and options nothing has."""
    unknown = _stamp_markers_of_0_2_52(arm_obj, act) if _has_markers_of_0_2_52(act) else []
    had = [int(mk.name[6:]) for mk in _markers(act)
           if act.get(EVENT_FRAMES) and not act.get(MARKED_EVENTS)]
    known = had and _events_of_animation(arm_obj.get("vtmb_sequences") or (), act)
    file_events = _file_events(act) if had and not known else []
    name = _stash_name(arm_obj, act)
    stash = [dict(x) for x in arm_obj.get("vtmb_sequences") or ()]
    stash.append({"new": 1, "src": blender_export.take_src_of_new_sequence(arm_obj, act),
                  "action": act, "label": label or _first_label(arm_obj, act),
                  "groupsize": [1, 1], "blends": [[name]], "params": [], "autolayers": [],
                  "events": _copied_events(arm_obj, act, file_events)})
    _write_stash(arm_obj, stash)
    blender_export.set_sequence_removed(arm_obj, [act], False)
    known = {int(e.get("event") or 0) for e in known or file_events or ()}
    return unknown + [eid for eid in dict.fromkeys(had) if eid not in known]


def _follow_renamed_actions(arm_obj):
    """Name the added sequences' animations, and the labels taken from them, after what
    their actions are called now."""
    for seq in arm_obj.get("vtmb_sequences") or ():
        act = seq.get("action")
        if act is None:
            continue
        now, was = _stash_name(arm_obj, act), str(seq["blends"][0][0])
        if now is None or now == was:
            continue
        seq["blends"] = [[now if str(v) == was else str(v) for v in col]
                         for col in seq["blends"]]
        if str(seq.get("label") or "") in (was, re.sub(r"\.\d{3,}$", "", was)):
            seq["label"] = _first_label(arm_obj, act)


def _write_events(arm_obj, index, events):
    """Replace one sequence's event list in the stash.

    An ID-property list is not mutable in place, so the whole stash is rebuilt -- which is
    also what keeps the sequence order the export matches by position.
    """
    stash = [dict(x) for x in arm_obj.get("vtmb_sequences") or ()]
    stash[index]["events"] = events
    arm_obj["vtmb_sequences"] = stash


# On an action: its first and last frame, then (event id, frame, 1 where the addon put it
# there) of each event marker, as they stood after the last sync.
EVENT_MARKERS = "vtmb_event_markers"
# On an action: the events those markers stand for, which a copy of the action takes along.
MARKED_EVENTS = "vtmb_marked_events"
# On an action that an earlier version of the addon saved, instead of the two above: its first
# and last frame, then the frame of each event marker. It had none of the user's.
EVENT_FRAMES = "vtmb_event_frames"
# On an action: 1 once an armature had it assigned with the addon's markers on it.
MARKERS_SHOWN = "vtmb_event_markers_shown"
# On an armature: the events whose markers the user deleted, until an export names them.
DELETED_EVENTS = "vtmb_deleted_events"


def _markers(act):
    return [mk for mk in act.pose_markers if re.fullmatch(r"event -?\d+", mk.name)]


def _marker_state(act):
    return list(blender_export.action_frames(act)), [(int(mk.name[6:]), mk.frame)
                                                     for mk in _markers(act)]


def _event_stamp(act):
    """What `EVENT_MARKERS` holds, made of `EVENT_FRAMES` where an action has that alone."""
    stamp, frames = list(act.get(EVENT_MARKERS) or ()), list(act.get(EVENT_FRAMES) or ())
    marks, had = _markers(act), frames[2:]
    if stamp or not had or not marks:
        return stamp
    if len(marks) < len(had):
        # Nothing says which one was deleted.
        had = [mk.frame for mk in marks]
    k = max(range(len(marks) - len(had) + 1),
            key=lambda k: sum(mk.frame == frame for mk, frame in zip(marks[k:], had)))
    return frames[:2] + [x for mk, frame in zip(marks[k:], had)
                         for x in (int(mk.name[6:]), frame, 1)]


def _marker_distance(row, mk):
    """0 to 3.6: how much a marker differs from a stamped one. `_stamped_markers` counts 2 for
    a deleted marker and 2 for an added one."""
    moved = min(900, abs(mk.frame - row[1])) / 10000.0
    if int(mk.name[6:]) == row[0]:
        return 1.1 + moved if moved else 0.0
    return 3.5 + moved if moved else 1.2


def _stamped_markers(act):
    """([first, last], [(event id, frame, is the addon's, marker now or None)]) as last synced.
    A marker the user moved or renamed is still the same one."""
    stamp = _event_stamp(act)
    rows = [tuple(stamp[i:i + 3]) for i in range(2, len(stamp), 3)]
    marks = _markers(act)
    if [row[0] for row in rows] == [int(mk.name[6:]) for mk in marks]:
        return stamp[:2], [row + (mk,) for row, mk in zip(rows, marks)]
    # Blender's Shift+D puts the copies before the other markers and M adds a marker after
    # them, so the stamped ones stay in order. This is the edit distance of the two lists.
    best = [[(2.0 * k, "added") for k in range(len(marks) + 1)]]
    for n, row in enumerate(rows):
        best.append([(2.0 * (n + 1), "deleted")])
        for k, mk in enumerate(marks):
            best[-1].append(min((best[n][k][0] + _marker_distance(row, mk), "same"),
                                (best[n + 1][k][0] + 2.0, "added"),
                                (best[n][k + 1][0] + 2.0, "deleted"), key=lambda x: x[0]))
    now, n, k = [None] * len(rows), len(rows), len(marks)
    while n and k:
        change = best[n][k][1]
        if change == "same":
            now[n - 1] = marks[k - 1]
        n -= change != "added"
        k -= change != "deleted"
    return stamp[:2], [row + (mk,) for row, mk in zip(rows, now)]


def _is_shown(act):
    """Whether an armature has the action assigned, or had with the addon's markers on it."""
    return bool(act.get(MARKERS_SHOWN)) or any(
        o.type == "ARMATURE" and o.animation_data and o.animation_data.action == act
        for o in bpy.data.objects)


def _stamp_shown(act):
    if (act.library is None and act.get(EVENT_MARKERS) and not act.get(MARKERS_SHOWN)
            and _is_shown(act)):
        act[MARKERS_SHOWN] = 1


def _marked_events(act, events, outside=None):
    """Each event as its marker has it now, or None where the user deleted the marker. A moved
    or renamed marker changes its event. Every other event keeps its share of the action's
    length when the keys are retimed. `outside` gets (event id, frame) of each marker moved
    off the action's frames."""
    out = [dict(e) for e in events]
    span, rows = _stamped_markers(act)
    rows = [row for row in rows if row[2]]
    first, last = blender_export.action_frames(act)
    # Blender's Sync Markers retimes the markers too, up to a frame of rounding away.
    slack = 1 if span != [first, last] else 0
    ats = [(int(e.get("event") or 0), blender_export.frame_at(span, float(e.get("cycle") or 0.0)))
           for e in out]
    for k, at in enumerate(ats):
        same = [n for n, row in enumerate(rows) if row[:2] == at]
        # A copied action can have more markers than events there: a moved or renamed one
        # counts first and a deleted one last.
        if len(same) > ats[k:].count(at):
            same.sort(key=lambda n: 2 if rows[n][3] is None
                      else (int(rows[n][3].name[6:]), rows[n][3].frame) == at)
        if not same:
            continue
        mk, e = rows.pop(same[0])[3], out[k]
        if mk is None:
            out[k] = None if _is_shown(act) else e
            continue
        if int(mk.name[6:]) != at[0]:
            e["event"] = int(mk.name[6:])
        if mk.frame != at[1] and slack < abs(
                mk.frame - blender_export.event_frame(act, float(e.get("cycle") or 0.0))):
            e["cycle"] = min(1.0, max(0.0, (mk.frame - first) / float(max(1, last - first))))
            if outside is not None and not first <= mk.frame <= last:
                outside.append((int(mk.name[6:]), mk.frame))
    return out


def _sync_markers(act, event_lists):
    """Put a marker on the frame of each event. An event in several of the lists, which are
    those of the armatures sharing the action, gets one marker. The user's own stay."""
    if act.library is not None:
        return
    want, marked = collections.Counter(), []
    for events in event_lists:
        had, want_here = want.copy(), collections.Counter()
        for e in events:
            at = ("event %d" % int(e.get("event") or 0),
                  blender_export.event_frame(act, float(e.get("cycle") or 0.0)))
            want_here[at] += 1
            if want_here[at] > had[at]:
                marked.append(dict(e))
        want |= want_here
    span, rows = _stamped_markers(act)
    if span:
        ours = [row[3] for row in rows if row[2] and row[3] is not None]
    else:
        ours = _markers(act) if act.get("vtmb_source") else []
    users = [mk for mk in _markers(act) if mk not in ours]
    placed, moved = set(), []
    for name, frame in want.elements():
        found = next(((marks, mk) for marks in (ours, users) for mk in marks
                      if (mk.name, mk.frame) == (name, frame)), None)
        if found is None:
            moved.append((name, frame))
        else:
            found[0].remove(found[1])
            placed.add(found[1].as_pointer())
    for name, frame in moved:
        mk = next((mk for mk in ours if mk.name == name), None)
        if mk is None:
            mk = act.pose_markers.new(name)
        else:
            ours.remove(mk)
        mk.frame = frame
        placed.add(mk.as_pointer())
    for mk in ours if span else ():
        act.pose_markers.remove(mk)
    stamp = list(blender_export.action_frames(act)) if placed else []
    for mk in _markers(act) if placed else ():
        stamp += [int(mk.name[6:]), mk.frame, int(mk.as_pointer() in placed)]
    if list(act.get(EVENT_MARKERS) or ()) != stamp:
        if stamp:
            act[EVENT_MARKERS] = stamp
        else:
            del act[EVENT_MARKERS]
    _stamp_shown(act)
    if EVENT_FRAMES in act:
        del act[EVENT_FRAMES]
    if [dict(e) for e in act.get(MARKED_EVENTS) or ()] != marked:
        if marked:
            act[MARKED_EVENTS] = marked
        else:
            del act[MARKED_EVENTS]


def _is_sharing(o, act):
    """Whether `act` was imported with the armature `o` or made for it, or `o` plays it."""
    return (act in blender_export.armature_actions(o)
            or (o.get(blender_import.IMPORT) == act.get(blender_import.IMPORT)
                and blender_export.same_file(o.get("vtmb_source"), act.get("vtmb_source")))
            or any(seq.get("action") == act for seq in o.get("vtmb_sequences") or ()))


def _sharing_armatures(act, arm_obj=None):
    """`arm_obj`, and each armature `_is_sharing` the action, where a sequence of its own names
    it. An edit of an event reaches them all."""
    return [o for o in bpy.data.objects if o.type == "ARMATURE"
            and (o == arm_obj or _is_sharing(o, act)) and _action_seqs(o, act)]


def _sync_events(arm_obj, act, outside=None):
    """Move, renumber and delete the events as the user did their markers, then put every
    marker on its event's frame."""
    owners = [(o, [(k, str(seq.get("label") or ""), e) for k, seq in _action_seqs(o, act)
                   for e in seq.get("events") or ()]) for o in _sharing_armatures(act, arm_obj)]
    if not any(rows for _o, rows in owners) and not _markers(act):
        return
    lists = []
    for o, rows in owners:
        left, deleted = [], []
        for (k, label, e), new in zip(rows, _marked_events(act, [row[2] for row in rows],
                                                           outside)):
            if new is None:
                deleted.append((k, {"label": label, "event": int(e.get("event") or 0),
                                    "options": str(e.get("options") or "")}))
                continue
            left.append((k, new))
            for key in ("event", "cycle"):
                if key in new and e.get(key) != new[key]:
                    e[key] = new[key]
        for index in dict.fromkeys(k for k, _e in deleted):
            _write_events(o, index, [e for k, e in left if k == index])
        if deleted:
            o[DELETED_EVENTS] = [*(dict(e) for e in o.get(DELETED_EVENTS) or ()),
                                 *(e for _k, e in deleted)]
        lists.append([e for _k, e in left])
    _sync_markers(act, lists)


def _add_marker_events(arm_obj, act, outside):
    """Add an event for each marker the user put on the action and named like one, with the
    type and options of the nearest event of its id, which a duplicated marker had."""
    events = {row[3].as_pointer() for row in _stamped_markers(act)[1]
              if row[2] and row[3] is not None}
    marks = [mk for mk in _markers(act) if mk.as_pointer() not in events]
    if not marks:
        return
    first, last = blender_export.action_frames(act)
    cycles = [min(1.0, max(0.0, (mk.frame - first) / float(max(1, last - first))))
              for mk in marks]
    for o in _sharing_armatures(act, arm_obj):
        seqs = _action_seqs(o, act)
        known, added = [dict(e) for _k, seq in seqs for e in seq.get("events") or ()], []
        for mk, cycle in zip(marks, cycles):
            eid = int(mk.name[6:])
            like = min((e for e in known if int(e.get("event") or 0) == eid),
                       key=lambda e: abs(float(e.get("cycle") or 0.0) - cycle),
                       default={"type": 0, "options": ""})
            added.append({**like, "event": eid, "cycle": cycle})
        k, seq = seqs[0]
        _write_events(o, k, [dict(e) for e in seq.get("events") or ()] + added)
    for mk, cycle in zip(marks, cycles):
        if not first <= mk.frame <= last:
            outside.append((int(mk.name[6:]), mk.frame))
            mk.frame = blender_export.event_frame(act, cycle)
    _sync_events(arm_obj, act)


def _share_new_sequences(arm_obj):
    """Give `arm_obj` the events that an action made here, which it plays, got on another
    armature."""
    for act in blender_export.armature_actions(arm_obj):
        if (_action_seqs(arm_obj, act) or not can_have_new_sequence(arm_obj, act)
                or blender_export.has_sequence_removed(arm_obj, act)):
            continue
        events = next((list(seq.get("events") or ()) for o in _sharing_armatures(act)
                       for _k, seq in _action_seqs(o, act) if seq.get("action") == act), ())
        if events:
            _add_first_sequence(arm_obj, act)
            _write_events(arm_obj, _action_seqs(arm_obj, act)[0][0], [dict(e) for e in events])


def _give_marked_actions_sequences(arm_obj, with_new):
    """Give each action of `arm_obj` that has event markers and no sequence one, those that no
    animation of its file has only with `with_new`. An imported action with the addon's own
    markers had a sequence, which the user removed. Returns [(action, event id)] for each
    `_add_first_sequence` returns."""
    own, unknown = arm_obj.get(blender_import.IMPORT), []
    for act in [*blender_export.actions_made_here(arm_obj)[0],
                *(a for a in bpy.data.actions if a.get("vtmb_source")
                  and a.get(blender_import.IMPORT) == own)]:
        if ((_markers(act) or act.get(EVENT_MARKERS)) and not _action_seqs(arm_obj, act)
                and can_have_new_sequence(arm_obj, act)
                and not blender_export.has_sequence_removed(arm_obj, act)
                and (not _event_stamp(act) and not _has_markers_of_0_2_52(act)
                     if _stash_name(arm_obj, act) == act.get("vtmb_anim_name") else with_new)):
            unknown += [(act, eid) for eid in _add_first_sequence(arm_obj, act)]
    return unknown


def sync_armature_events(arm_obj, with_new):
    """Bring the events `arm_obj` holds and their markers together, for an export, which with
    `with_new` adds the actions no animation of the file has. ([(action, event id, frame)] of
    each marker that was off its action's frames, whose event is on the nearest of them,
    [(action, event id)] of each copied event whose type and options nothing has)."""
    _follow_renamed_actions(arm_obj)
    _share_new_sequences(arm_obj)
    unknown = _give_marked_actions_sequences(arm_obj, with_new)
    out = []
    names = {str(seq["blends"][0][0]) for seq in arm_obj.get("vtmb_sequences") or ()
             if seq.get("events") and seq.get("blends") and seq["blends"][0]}
    for act in bpy.data.actions:
        if ((_markers(act) or names & {act.name, act.get("vtmb_anim_name")})
                and _action_seqs(arm_obj, act)
                and arm_obj in _sharing_armatures(
                    act, _armature_with_sequence(bpy.context, act))):
            outside = []
            _sync_events(arm_obj, act, outside)
            _add_marker_events(arm_obj, act, outside)
            out += [(act, *at) for at in dict.fromkeys(outside)]
    return out, unknown


def include_event_markers(arm_obj):
    """[(action, its event markers)] for the actions of an include that have markers the user
    put there. Their sequences are the include's, so no export of this model writes them."""
    own, played = arm_obj.get(blender_import.IMPORT), blender_export.armature_actions(arm_obj)
    return [(a, _markers(a)) for a in bpy.data.actions
            if a.get("vtmb_source") and _markers(a) and not a.get(EVENT_MARKERS)
            and (a in played or a.get(blender_import.IMPORT) == own)
            and blender_export.is_imported_for(a, arm_obj)
            and blender_export.from_another_file(a, arm_obj.get("vtmb_source"))
            and not can_have_new_sequence(arm_obj, a) and not _action_seqs(arm_obj, a)]


def markers_without_sequence(arm_obj, with_new):
    """[(action, the event markers the user put there)] for the actions an export writes whose
    sequence the user removed: with `with_new`, those made here too."""
    own, out = arm_obj.get(blender_import.IMPORT), []
    acts = blender_export.actions_made_here(arm_obj)[0] if with_new else []
    acts += [a for a in bpy.data.actions if a not in acts and a.get("vtmb_source")
             and a.get(blender_import.IMPORT) == own]
    for act in acts:
        if (not _markers(act) or _action_seqs(arm_obj, act)
                or not can_have_new_sequence(arm_obj, act)):
            continue
        if _has_markers_of_0_2_52(act):
            _stamp_markers_of_0_2_52(arm_obj, act)
        imported = {row[3].as_pointer() for row in _stamped_markers(act)[1]
                    if row[2] and row[3] is not None}
        marks = [mk for mk in _markers(act) if mk.as_pointer() not in imported]
        if marks:
            out.append((act, marks))
    return out


@bpy.app.handlers.persistent
def sync_edited_events(_scene, depsgraph):
    """Move the event markers of an action whose keys were edited, or that an object now
    plays and that was edited while none did."""
    if not (depsgraph.id_type_updated("ACTION") or depsgraph.id_type_updated("OBJECT")):
        return
    # A transform moves the markers itself as it ends where Sync Markers is on.
    if any(op.bl_idname.startswith("TRANSFORM_OT_")
           for win in bpy.context.window_manager.windows for op in win.modal_operators):
        return
    acts = []
    for u in depsgraph.updates:
        if isinstance(u.id, bpy.types.Action):
            acts.append(u.id.original)
        elif isinstance(u.id, bpy.types.Object) and u.id.type == "ARMATURE":
            acts += blender_export.armature_actions(u.id.original)[:1]
    for act in dict.fromkeys(acts):
        _stamp_shown(act)
        span, marks = _marker_state(act)
        stamp = list(act.get(EVENT_MARKERS) or ())
        if (not (marks or stamp)
                or (stamp[:2], list(zip(stamp[2::3], stamp[3::3]))) == (span, marks)):
            continue
        arm_obj = _armature_with_sequence(bpy.context, act)
        if arm_obj is not None:
            _sync_events(arm_obj, act)


@bpy.app.handlers.persistent
def drop_copied_uids(*_args):
    """Before a save, since Blender gives everything a new session_uid as it opens a file. A
    copied material keeps a 0."""
    for act in bpy.data.actions:
        if (blender_export.OWN_UID in act and act.library is None
                and not blender_export.has_own_uid(act)):
            del act[blender_export.OWN_UID]
    for mat in bpy.data.materials:
        if (blender_export.OWN_UID in mat and mat.library is None
                and not blender_export.has_own_uid(mat)):
            mat[blender_export.OWN_UID] = 0


@bpy.app.handlers.persistent
def drop_new_copies_uids(_scene, depsgraph):
    """As `drop_copied_uids`, as soon as an action is copied. An autosave runs no save handler,
    and `renew_own_uids` cannot tell the copy from the original in a file recovered from one."""
    if not (depsgraph.id_type_updated("ACTION") or depsgraph.id_type_updated("OBJECT")):
        return
    stamps = [(act, act.get(blender_export.OWN_UID)) for act in bpy.data.actions]
    originals = {uid for act, uid in stamps if uid == act.session_uid}
    for act, uid in stamps:
        if uid in originals and uid != act.session_uid and act.library is None:
            del act[blender_export.OWN_UID]


def _records_with_action(obj):
    """[(the keys that lead to it, record)] of `COPY_ANIMS_KEY`, `OTHER_FILES_ANIMS_KEY`,
    `NO_SEQUENCE_KEY`, `SRCS_OF_NEW_KEY` and `OWN_FIELDS_KEY` on `obj` that have an action."""
    lists = [((blender_export.COPY_ANIMS_KEY, i, "added"), row.get("added") or ())
             for i, row in enumerate(obj.get(blender_export.COPY_ANIMS_KEY) or ())]
    lists += [((key,), obj.get(key) or ()) for key in (
        blender_export.OTHER_FILES_ANIMS_KEY, blender_export.NO_SEQUENCE_KEY,
        blender_export.SRCS_OF_NEW_KEY, blender_export.OWN_FIELDS_KEY)]
    return [((*keys, j), x) for keys, rows in lists for j, x in enumerate(rows)
            if x.get("action")]


# (object, the keys to a record, its action) of those `drop_unused_added_actions` took out.
_dropped_actions = []


@bpy.app.handlers.persistent
def drop_unused_added_actions(*_args):
    """Before a save, for Blender to discard an action that only `_records_with_action` still
    use, as it does one that nothing uses."""
    records = [(obj, *at) for obj in bpy.data.objects if obj.library is None
               for at in _records_with_action(obj)]
    num_uses = collections.Counter(x["action"] for _obj, _keys, x in records)
    _dropped_actions[:] = [(obj, keys, x["action"]) for obj, keys, x in records
                           if x["action"].users <= num_uses[x["action"]]]
    for obj, keys, _act in _dropped_actions:
        del functools.reduce(operator.getitem, keys, obj)["action"]


@bpy.app.handlers.persistent
def restore_unused_added_actions(*_args):
    """After the save, since the scene that is still open has those actions."""
    for obj, keys, act in _dropped_actions:
        functools.reduce(operator.getitem, keys, obj)["action"] = act
    _dropped_actions.clear()


@bpy.app.handlers.persistent
def renew_own_uids(*_args):
    """After a file is opened, for each action and material that `drop_copied_uids` left its
    uid."""
    for x in [*bpy.data.actions, *bpy.data.materials]:
        if x.get(blender_export.OWN_UID) and x.library is None:
            blender_export.stamp_own_uid(x)


HANDLERS = (("depsgraph_update_post", sync_edited_events),
            ("depsgraph_update_post", drop_new_copies_uids),
            ("depsgraph_update_post", record_cloth_settings_of_selected),
            ("save_pre", drop_copied_uids),
            ("save_pre", drop_unused_added_actions),
            ("save_post", restore_unused_added_actions),
            ("save_post_fail", restore_unused_added_actions), ("load_post", renew_own_uids),
            ("load_post", record_cloth_settings_after_load),
            ("undo_post", record_cloth_settings_after_undo),
            ("redo_post", record_cloth_settings_after_undo))


def _add_handlers():
    _remove_handlers()
    for event, handler in HANDLERS:
        getattr(bpy.app.handlers, event).append(handler)


def _remove_handlers():
    for event, handler in HANDLERS:
        handlers = getattr(bpy.app.handlers, event)
        for h in [h for h in handlers if getattr(h, "__name__", "") == handler.__name__]:
            handlers.remove(h)


class VTMB_OT_add_event(bpy.types.Operator):
    bl_idname = "vtmb.add_event"
    bl_label = "Add animation event"
    bl_description = ("Append an mstudioevent_t to the sequence this action drives, at "
                      "the current frame. The id is the number the game switches on")
    bl_options = {"REGISTER", "UNDO"}

    event_id: bpy.props.IntProperty(name="Event id", default=2050, min=0)
    options: bpy.props.StringProperty(
        name="Options", default="",
        description="The event's options[64] string, 63 bytes at most. What it holds "
                    "depends on the id. A number: 1003 the OnScriptEvent output 1-8, 2022 "
                    "degrees of yaw, 5101 and 5102 a bodygroup index, 6013 a clip type 0-5. "
                    "Several fields: 2060 \"expression fade-in hold fade-out\", 6001-6004 "
                    "\"shell-type count\". A name: 2070 and 2071 the spring bone chain's root "
                    "bone, 1005 a sentence group, 4020 a discipline, 4050 a camera shot "
                    "prefix, 4100 a model path without .mdl, 4102 a path stem that gets "
                    "_male.mdl or _female.mdl, 4150, 4151, 4154 and 4155 a wav under "
                    "Interesting_places/, 5005 a wav under Disciplines/, 5105 an activity, "
                    "5111-5120 a particle emitter (5118: bone;emitter). Every other shipped "
                    "id ignores it")

    def execute(self, context):
        act = panel_action(context)
        arm_obj = _action_armature(context, act) if act else None
        added_to = _new_sequence_armature(context, act) if act and arm_obj is None else None
        if arm_obj is None and added_to is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        is_file_name = self.event_id in blender_export.EVENTS_NAMING_A_FILE
        over = blender_export.letters_outside(self.options, is_file_name)
        if over:
            self.report({"ERROR"}, "options %r: %s" % (
                self.options, blender_export.letters_text(over, is_file_name)))
            return {"CANCELLED"}
        if len(self.options) > 63:
            self.report({"ERROR"}, "options is over 63 bytes and the field holds 63 "
                                   "plus a terminator")
            return {"CANCELLED"}
        if arm_obj is None:
            arm_obj = added_to
            _add_first_sequence(arm_obj, act)
        _sync_events(arm_obj, act)
        first, last = blender_export.action_frames(act)
        cycle = min(1.0, max(0.0, (context.scene.frame_current - first)
                             / float(max(1, last - first))))
        for o in _sharing_armatures(act, arm_obj):
            k, seq = _action_seqs(o, act)[0]
            _write_events(o, k, [dict(x) for x in seq.get("events") or ()] + [
                {"cycle": cycle, "event": self.event_id, "type": 0, "options": self.options}])
        _sync_events(arm_obj, act)
        self.report({"INFO"}, "event %d at cycle %.4f, %d on this sequence"
                              % (self.event_id, cycle,
                                 len(_action_seqs(arm_obj, act)[0][1]["events"])))
        return {"FINISHED"}

    def invoke(self, context, event):
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)


def _event_key(e):
    return int(e.get("event") or 0), float(e.get("cycle") or 0.0), str(e.get("options") or "")


def _drop_event(arm_obj, index, at):
    events = [dict(x) for x in arm_obj["vtmb_sequences"][index]["events"]]
    del events[at]
    _write_events(arm_obj, index, events)


class VTMB_OT_remove_event(bpy.types.Operator):
    bl_idname = "vtmb.remove_event"
    bl_label = "Remove animation event"
    bl_description = "Drop one mstudioevent_t from the sequence this action drives"
    bl_options = {"REGISTER", "UNDO"}

    index: bpy.props.IntProperty(name="Index", default=0, min=0)

    def execute(self, context):
        act = panel_action(context)
        arm_obj = _action_armature(context, act) if act else None
        added_to = _new_sequence_armature(context, act) if act and arm_obj is None else None
        if added_to is not None and _copied_events(added_to, act):
            _add_first_sequence(added_to, act)
            arm_obj = added_to
        if act is None or arm_obj is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        _sync_events(arm_obj, act)
        rows = [(k, i) for k, seq in _action_seqs(arm_obj, act)
                for i in range(len(seq.get("events") or ()))]
        if not 0 <= self.index < len(rows):
            self.report({"ERROR"}, "no event %d on this sequence" % self.index)
            return {"CANCELLED"}
        k, i = rows[self.index]
        gone = _event_key(arm_obj["vtmb_sequences"][k]["events"][i])
        _drop_event(arm_obj, k, i)
        for o in _sharing_armatures(act, arm_obj):
            at = [(k2, i2) for k2, seq in _action_seqs(o, act)
                  for i2, e in enumerate(seq.get("events") or ()) if _event_key(e) == gone]
            if o != arm_obj and at:
                _drop_event(o, *at[0])
        _sync_events(arm_obj, act)
        self.report({"INFO"}, "dropped event %d, %d left"
                              % (gone[0], len(arm_obj["vtmb_sequences"][k]["events"])))
        return {"FINISHED"}


def draw_action_events(lay, context, act):
    """The sequence's mstudioevent_t array, one row each.

    Drawn from `vtmb_sequences`: a marker carries a name and a frame, so the stash is the
    only thing that can say what an event's options string was. The frame is the marker's.
    """
    arm_obj = _action_armature(context, act)
    seqs = [seq for _k, seq in _action_seqs(arm_obj, act)]
    if arm_obj is None:
        added_to = _new_sequence_armature(context, act)
        if added_to is None:
            lay.label(text="no imported sequence names this action", icon="INFO")
            return
        seqs = [{"events": _copied_events(added_to, act)}]
        lay.label(text="no sequence, so its events are not written: Add sequence gives it one"
                  if blender_export.has_sequence_removed(added_to, act) else
                  "no sequence yet: an export that adds this action gives it one"
                  if seqs[0]["events"] else
                  "no sequence yet: the first event gives this action one", icon="INFO")
    events = [e for seq in seqs for e in seq.get("events") or ()]
    labels = [str(seq.get("label") or "") for seq in seqs for _e in seq.get("events") or ()]
    events = [(e, label) for e, label in zip(_marked_events(act, events), labels)
              if e is not None]
    first, last = blender_export.action_frames(act)
    was, now = act.get("vtmb_numframes"), last - first + 1
    if not events:
        lay.label(text="no events", icon="INFO")
    elif was and int(was) != now:
        lay.label(text="%d frames at import, %d now: each event keeps its share of the length"
                       % (int(was), now), icon="INFO")
    box = lay.box() if events else None
    for i, (e, label) in enumerate(events):
        eid = int(e.get("event") or 0)
        row = box.row(align=True)
        named = EVENT_HANDLERS.get(eid)
        row.label(text="%d%s" % (eid, "  " + named if named else ""))
        row.label(text="frame %d" % blender_export.event_frame(
            act, float(e.get("cycle") or 0.0)))
        opt = str(e.get("options") or "")
        row.label(text=opt if opt else "-")
        if len(set(labels)) > 1:
            row.label(text=label)
        row.operator("vtmb.remove_event", text="", icon="X").index = i
    lay.operator("vtmb.add_event", icon="ADD")


FLT_MAX = 3.4028234663852886e+38


def _melee_text(lo, hi):
    """`(FLT_MIN, FLT_MAX)` is the unbounded default, on 13431 of 14012 sequences."""
    if hi >= FLT_MAX:
        return "unbounded"
    return "%g .. %g" % (lo, hi)


def draw_action_seqtail(lay, context, act):
    """The sequence record past the blend grid: what drags along, what melee reads, and
    the four activity/sequence names the load-time fixup resolves.

    Read-only. Every field here is an authored number with no default a scene can supply,
    so the panel says what the file holds and the export writes it back unchanged.
    """
    arm_obj = _action_armature(context, act)
    if arm_obj is None:
        lay.label(text="no imported sequence names this action", icon="INFO")
        return
    _k, seq = _action_seq(arm_obj, act)

    al = [str(x) for x in seq.get("autolayers") or ()]
    box = lay.box()
    box.label(text="auto-layers: %d" % len(al))
    for name in al:
        box.label(text=name, icon="ACTION")

    node = [int(x) for x in seq.get("node") or (0, 0, 0)]
    phase = [float(x) for x in seq.get("phase") or (0.0, 0.0)]
    box = lay.box()
    box.label(text="transition node %d → %d, flags %d" % tuple(node))
    box.label(text="phase %g .. %g" % tuple(phase))

    box = lay.box()
    mr = [float(x) for x in seq.get("meleerange") or (0.0, 0.0)]
    box.label(text="melee range: %s" % _melee_text(*mr))
    mask = int(seq.get("seqselectmask", -1))
    box.label(text="select mask: %s" % ("never" if mask == -1 else "0x%x" % mask))
    st = int(seq.get("statrequired", -1))
    box.label(text="stat required: %s" % ("none" if st < 0 else str(st)))
    cw = [float(x) for x in seq.get("cyclewindow") or (0.0, 1.0, 1.0)]
    box.label(text="cycle window %g .. %g, threshold %g" % tuple(cw))

    names = [(k, str(seq.get(k) or "")) for k in ("dodge", "block", "name2e8", "name2ec")]
    if any(v for _k2, v in names):
        box = lay.box()
        for key, v in names:
            if v:
                box.label(text="%s: %s" % (key, v))

    kbs = list(seq.get("knockbacks") or ())
    hvs = list(seq.get("hitvolumes") or ())
    box = lay.box()
    box.label(text="%d knockback(s), %d hit volume(s)" % (len(kbs), len(hvs)))
    for i, k in enumerate(kbs):
        acts = [str(x) for row in (k.get("activities") or ()) for x in row if x]
        box.label(text="%d  %s  end %g  %s"
                       % (i, str(k.get("bone") or "?"), float(k.get("cycleend") or 0.0),
                          ", ".join(acts) if acts else "-"))


class VTMB_PT_action_seqtail(bpy.types.Panel):
    bl_label = "VTMB sequence tail"
    bl_space_type = "DOPESHEET_EDITOR"
    bl_region_type = "UI"
    bl_category = "VTMB"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return poll_action_panel(context)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_action_seqtail(self.layout, context, panel_action(context))


class VTMB_PT_action_events(bpy.types.Panel):
    bl_label = "VTMB events"
    bl_space_type = "DOPESHEET_EDITOR"
    bl_region_type = "UI"
    bl_category = "VTMB"

    @classmethod
    def poll(cls, context):
        return poll_action_panel(context)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_action_events(self.layout, context, panel_action(context))


def _param_names(arm_obj):
    return [str(p.get("name") or "") for p in arm_obj.get("vtmb_poseparams") or ()]


def _param_rec(arm_obj, name):
    for p in arm_obj.get("vtmb_poseparams") or ():
        if str(p.get("name") or "") == name:
            return dict(p)
    return None


def _write_params(arm_obj, index, params):
    stash = [dict(x) for x in arm_obj.get("vtmb_sequences") or ()]
    stash[index]["params"] = params
    arm_obj["vtmb_sequences"] = stash


class VTMB_OT_set_param(bpy.types.Operator):
    bl_idname = "vtmb.set_param"
    bl_label = "Set blend axis pose parameter"
    bl_description = ("Name the pose parameter that drives one blend axis of the sequence "
                      "this action belongs to. An empty name writes -1, which is what "
                      "13724 of the 14012 shipped sequences carry")
    bl_options = {"REGISTER", "UNDO"}

    axis: bpy.props.IntProperty(name="Axis", default=0, min=0, max=1)
    name: bpy.props.StringProperty(name="Pose parameter", default="")

    def execute(self, context):
        act = panel_action(context)
        arm_obj = _action_armature(context, act) if act else None
        if act is None or arm_obj is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        names = _param_names(arm_obj)
        if self.name and self.name not in names:
            self.report({"ERROR"}, "no pose parameter %r on this model -- it has %s"
                        % (self.name, ", ".join(n for n in names if n) or "none"))
            return {"CANCELLED"}
        k, seq = _action_seq(arm_obj, act)
        params = [dict(x) for x in seq.get("params") or ()]
        while len(params) < 2:
            params.append({"name": "", "start": 0.0, "end": 0.0})
        rec = _param_rec(arm_obj, self.name) if self.name else None
        # The sequence's range equals the parameter's own on all 288 shipped sequences
        # that name one, so that is the default rather than zero.
        params[self.axis] = {"name": self.name,
                             "start": float(rec.get("start") or 0.0) if rec else 0.0,
                             "end": float(rec.get("end") or 0.0) if rec else 0.0}
        _write_params(arm_obj, k, params)
        self.report({"INFO"}, "blend axis %d is driven by %s"
                              % (self.axis, self.name or "nothing"))
        return {"FINISHED"}


def draw_action_params(lay, context, act):
    """Which pose parameter drives each blend axis of this action's sequence.

    Only an axis with more than one blend is drawn: a 1-wide axis has nothing to blend
    between, and 13715 of the 14012 shipped sequences are (1, 1).
    """
    arm_obj = _action_armature(context, act)
    if arm_obj is None:
        lay.label(text="no imported sequence names this action", icon="INFO")
        return
    _k, seq = _action_seq(arm_obj, act)
    names = [n for n in _param_names(arm_obj) if n]
    if not names:
        lay.label(text="this model carries no pose parameter", icon="INFO")
        return
    gs = [int(x) for x in seq.get("groupsize") or (1, 1)]
    params = list(seq.get("params") or ())
    drawn = 0
    for axis in range(2):
        if axis >= len(gs) or gs[axis] <= 1:
            continue
        drawn += 1
        cur = dict(params[axis]) if axis < len(params) else {}
        cur_name = str(cur.get("name") or "")
        box = lay.box()
        box.label(text="axis %d, %d blends" % (axis, gs[axis]))
        row = box.row(align=True)
        for name in [""] + names:
            op = row.operator("vtmb.set_param", text=name or "none",
                              depress=(name == cur_name))
            op.axis = axis
            op.name = name
        if cur_name:
            box.label(text="%s over %.1f to %.1f"
                           % (cur_name, float(cur.get("start") or 0.0),
                              float(cur.get("end") or 0.0)))
    if not drawn:
        lay.label(text="every blend axis is 1 wide, so no pose parameter drives this",
                  icon="INFO")


class VTMB_PT_action_params(bpy.types.Panel):
    bl_label = "VTMB pose parameters"
    bl_space_type = "DOPESHEET_EDITOR"
    bl_region_type = "UI"
    bl_category = "VTMB"

    @classmethod
    def poll(cls, context):
        return poll_action_panel(context)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_action_params(self.layout, context, panel_action(context))


def draw_armature_params(lay, arm_obj):
    """The model's mstudioposeparamdesc_t array, which no export authors.

    What reads `move_yaw` and `hit_yaw` at runtime is not located, so a name invented here
    would drive nothing -- the array is displayed and carried, never written.
    """
    pps = list(arm_obj.get("vtmb_poseparams") or ())
    if not pps:
        lay.label(text="no pose parameters", icon="INFO")
        return
    box = lay.box()
    for pp in pps:
        row = box.row(align=True)
        row.label(text=str(pp.get("name") or ""))
        row.label(text="%.1f to %.1f" % (float(pp.get("start") or 0.0),
                                         float(pp.get("end") or 0.0)))
        row.label(text="loop %g" % float(pp.get("loop") or 0.0))


class VTMB_PT_poseparams(bpy.types.Panel):
    bl_label = "VTMB pose parameters"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return is_vtmb_armature(context.object)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_armature_params(self.layout, context.object)


FLAGS_ATTR = "vtmb_bone_flags"

BONE_ALWAYS_PROCEDURAL = mdl_mod.BONE_ALWAYS_PROCEDURAL
USED_BY_MASK = 0xFFFC


def _bone_flags(pb):
    f = pb.get(FLAGS_ATTR) if pb is not None else None
    return None if f is None else int(f)


def _from_root_get(pb):
    f = _bone_flags(pb)
    return bool(f is not None and f & mdl_mod.BONE_ROTATION_FROM_ROOT)


def _from_root_set(pb, value):
    f = _bone_flags(pb)
    if f is None:
        return
    bit = mdl_mod.BONE_ROTATION_FROM_ROOT
    pb[FLAGS_ATTR] = (f | bit) if value else (f & ~bit)


def _root_bones(arm_obj):
    """Every parentless bone. The export fits movement blocks from bone 0's path and
    nothing checks that bone 0 is the only root, so a second one is worth naming."""
    return [b.name for b in arm_obj.data.bones if b.parent is None]


class VTMB_PT_bone_flags(bpy.types.Panel):
    bl_label = "VTMB bone"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "bone"

    @classmethod
    def poll(cls, context):
        pb = _spring_bone(context)
        return pb is not None and (pb.get(FLAGS_ATTR) is not None
                                   or pb.get("vtmb_bone_name") is not None)

    def draw(self, context):
        pb = _spring_bone(context)
        obj = context.object
        lay = self.layout
        lay.use_property_split = False

        name = pb.get("vtmb_bone_name")
        if name and name != pb.name:
            _bone_pair(lay, "named in the file", str(name))

        roots = _root_bones(obj)
        if pb.name in roots:
            col = lay.column(align=True)
            col.label(text="no parent -- root motion is fitted from this bone's path",
                      icon="ORIENTATION_GIMBAL")
            if len(roots) > 1:
                col.label(text="%d bones have no parent, and only the first is read: %s"
                               % (len(roots), ", ".join(roots[:3])), icon="ERROR")

        f = _bone_flags(pb)
        col = lay.column(align=True)
        if f is None:
            col.label(text="no flags stashed -- an export keeps the file's own",
                      icon="INFO")
            return
        col.prop(pb, '["%s"]' % FLAGS_ATTR, text="flags")
        col.prop(pb, "vtmb_from_root")
        if not f & USED_BY_MASK:
            col.label(text="no bit of the 0xfffc used-by mask: this bone gets no matrix "
                           "and anything skinned to it draws nothing", icon="ERROR")
        if f & BONE_ALWAYS_PROCEDURAL:
            col.label(text="always procedural, so the file carries a proctype record "
                           "this addon neither reads nor writes", icon="INFO")

        g = pb.get("vtmb_hitgroup")
        col = lay.column(align=True)
        if g is None:
            col.label(text="hit group by name, from the bone's own name", icon="INFO")
        else:
            col.prop(pb, '["vtmb_hitgroup"]', text="Hit group")
            col.label(text="only an export without a donor reads it, for Fit hitboxes, and "
                           "only with no hitbox in the scene: edit the hitboxes instead",
                      icon="INFO")


def _bone_pair(lay, key, value):
    row = lay.row()
    row.label(text=key)
    row.label(text=value)


def bone_search(arm_obj):
    """The collection a bone picker on this armature searches, as (owner, property name).

    In Edit mode the live bones are `edit_bones`; `armature.bones` is still populated but
    frozen at the last Object-mode state, so a picker aimed at it offers a name a rename has
    already taken away and omits the one it gave. Outside Edit mode `edit_bones` is empty.
    The bone panels draw in Edit mode the way Blender's own do, so the mode decides.
    """
    arm = arm_obj.data
    return arm, ("edit_bones" if arm_obj.mode == "EDIT" else "bones")


SPRING_FIELDS = (
    ("vtmb_spring_gravity", "Gravity", "3 on 202 of the corpus's 600 records, 0 on 187, "
     "1 on 168. Subtracted as gravity*dt from each node's z every substep"),
    ("vtmb_spring_damping", "Damping", "0.9 on 351 of 600. Velocity kept from one Verlet "
     "step to the next, so 1.0 never settles and 0.0 is dead weight"),
    ("vtmb_spring_exp", "Spring", "0.3 on 326 of 600. The solver takes pow(10.0, -this), "
     "so 0.0 is the stiffest setting and larger is slacker"),
    ("vtmb_spring_maxangle", "Max angle", "Degrees, 30 on 259 of 600. How far a node may "
     "leave the pose the animation put it in"),
)


def spring_unk08_line(pb):
    """What the panel says about record `+0x08`, or None where the bone carries no chain.

    Drawn and not edited, and the reason is a measurement rather than caution: no code in
    any of the four modules reads it. `ref/2531/studio-verified.h` carries the sweep --
    24 341 candidate `[reg+0x8]` sites narrowed to ten by requiring a `+0x18c` operand and
    a 0x1c stride nearby, all ten refuted by hand, and a disp32 scan over every other PE in
    the install finding no walker either. The corpus writes 60.0 on 539 of its 600 records,
    9.0 on 41 and 30.0 on 20.

    The word is *carried* and never *refused*: `apply_springbones` retunes all five of
    `blender_export.SPRING_KEYS`, so a value set by hand or by a script does reach the file.
    """
    val = pb.get("vtmb_spring_unk08")
    if val is None:
        return None
    return ("unk08 %g, carried unchanged -- nothing in the game reads record +0x08"
            % float(val))


class VTMB_OT_add_spring_bone(bpy.types.Operator):
    bl_idname = "vtmb.add_spring_bone"
    bl_label = "Add spring bone chain"
    bl_description = ("Author a spring bone chain starting at this bone. It runs "
                      "first-child to the leaf, and the five fields start at the most "
                      "common value the shipped models carry for each. The export appends "
                      "the record; the no-donor path writes it too")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _spring_bone(context) is not None

    def execute(self, context):
        pb = _spring_bone(context)
        taken = [c.nth for c in blender_export.bone_spring_chains(pb)]
        chain = blender_export.SpringChain(
            pb, next(n for n in range(1, len(taken) + 2) if n not in taken))
        chain.clear()
        for key, value in blender_export.spring_defaults().items():
            chain[key] = value
        chain["vtmb_spring_end"] = ""
        chain["vtmb_spring_disabled"] = False
        chain["vtmb_spring_new"] = True
        self.report({"INFO"}, "spring bone chain authored on %r, and appended to the file "
                              "by the next export" % pb.name)
        return {"FINISHED"}


class VTMB_OT_remove_spring_bone(bpy.types.Operator):
    bl_idname = "vtmb.remove_spring_bone"
    bl_label = "Remove spring bone chain"
    bl_description = ("Drop this chain. One the file carries is marked here and removed by "
                      "the next export, which renumbers every later chain; one this scene "
                      "authored and has not written yet is taken off the bone outright")
    bl_options = {"REGISTER", "UNDO"}

    nth: bpy.props.IntProperty(
        name="Chain", description="Which chain of the bone, 0 being the first not yet removed",
        default=0, min=0)

    @staticmethod
    def _left(pb):
        return [c for c in blender_export.bone_spring_chains(pb)
                if c.get("vtmb_spring_removed") is None] if pb is not None else []

    @classmethod
    def poll(cls, context):
        return bool(cls._left(_spring_bone(context)))

    def execute(self, context):
        pb = _spring_bone(context)
        chain = next((c for c in self._left(pb) if self.nth in (0, c.nth)), None)
        if chain is None:
            self.report({"ERROR"}, "bone %r has no chain %d to remove" % (pb.name, self.nth))
            return {"CANCELLED"}
        if chain.get("vtmb_spring_index") is None:
            # Nothing in the file answers to this one, so there is no record to tombstone.
            chain.clear()
            self.report({"INFO"}, "the chain authored on %r is gone. Nothing was written, "
                                  "so the file has nothing to drop" % pb.name)
            return {"FINISHED"}
        chain["vtmb_spring_removed"] = True
        self.report({"INFO"}, "chain %d is marked for removal. Untick the box to keep it"
                    % int(chain["vtmb_spring_index"]))
        return {"FINISHED"}


class VTMB_PT_bone(bpy.types.Panel):
    bl_label = "VTMB spring bone"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "bone"

    @classmethod
    def poll(cls, context):
        pb = _spring_bone(context)
        return pb is not None and (blender_export.bone_spring_chains(pb)
                                   or pb.get(FLAGS_ATTR) is not None
                                   or pb.get("vtmb_bone_name") is not None)

    def draw(self, context):
        pb = _spring_bone(context)
        lay = self.layout
        lay.use_property_split = True

        chains = blender_export.bone_spring_chains(pb)
        if not chains:
            col = lay.column(align=True)
            col.operator(VTMB_OT_add_spring_bone.bl_idname, icon="ADD")
            col.label(text="no chain starts at this bone", icon="INFO")
            return
        for chain in chains:
            box = lay.box() if len(chains) > 1 else lay
            col = box.column(align=True)
            k = chain.get("vtmb_spring_index")
            if k is not None:
                col.label(text="chain %d" % int(k), icon="PHYSICS")
            elif chain.get("vtmb_spring_new"):
                col.label(text="a new chain -- the export appends it", icon="PHYSICS")
            else:
                # The fields are here and no record answers to them, which is what deleting the
                # ordinal leaves. The export carries that record as the file has it.
                col.label(text="no record claims this bone -- these fields reach no file",
                          icon="ERROR")
            rm = chain.get("vtmb_spring_removed")
            if rm is None:
                col.operator(VTMB_OT_remove_spring_bone.bl_idname, icon="X").nth = chain.nth
            else:
                col.prop(chain.bone, chain.path("vtmb_spring_removed"), text="Remove on export")
                if rm:
                    col.label(text="dropped on export, and every later chain renumbers, so "
                                   "the ordinals here move with it", icon="ERROR")
            if chain.get("vtmb_spring_end") is None:
                # Absent is a third state and prop_search cannot draw a key that is not there:
                # the export carries the file's own end bone rather than repointing the chain,
                # so saying so beats an empty box that reads as "no end bone".
                col.label(text="ends where the file says -- this scene has never named a bone")
            else:
                picker = (SPRING_END_PROPS[chain.nth - 1] if chain.nth <= len(SPRING_END_PROPS)
                          else chain.path("vtmb_spring_end"))
                col.prop_search(chain.bone, picker, *bone_search(context.object),
                                text="Ends at")
                end = str(chain["vtmb_spring_end"])
                now = _name_now(context.object, end, chain.get("vtmb_spring_end_stamp"))
                if end and now != end:
                    col.label(text="%r is now called %r, which the export writes"
                                   % (end, now), icon="INFO")
                col.label(text="empty runs the chain first-child to the leaf")
            off = chain.get("vtmb_spring_disabled")
            if off is None:
                # The third state again, and no widget can draw it: the export carries the
                # file's own switch rather than deciding one.
                col.label(text="switched on or off where the file says -- this scene has "
                               "never said")
            else:
                col.prop(chain.bone, chain.path("vtmb_spring_disabled"),
                         text="Starts switched off")
                if off:
                    col.label(text="and nothing in the game switches it back on: the chain "
                                   "is looked up by the raw start bone, which is negative "
                                   "here", icon="ERROR")

            col = box.column(align=True)
            for key, name, _desc in SPRING_FIELDS:
                if chain.get(key) is not None:
                    col.prop(chain.bone, chain.path(key), text=name)
            line = spring_unk08_line(chain)
            if line is not None:
                col.label(text=line)

        col = lay.column(align=True)
        col.label(text="bc_override 1 retunes these live, without a re-export", icon="INFO")
        col.operator(VTMB_OT_add_spring_bone.bl_idname, text="Add another chain here",
                     icon="ADD")


def _spring_bone(context):
    """The pose bone behind the Bone tab's active bone, or None.

    Edit mode leaves `context.bone` None and puts the active bone in `context.edit_bone`,
    which is why Blender's own bone panels poll `context.bone or context.edit_bone`
    (`bl_ui/properties_data_bone.py:19`). A bone added in Edit mode has no pose bone until
    the mode is left, so that case still returns None and the panel stays away from a bone
    with nothing stashed.
    """
    obj = getattr(context, "object", None)
    bone = getattr(context, "bone", None) or getattr(context, "edit_bone", None)
    if obj is None or bone is None or obj.type != "ARMATURE":
        return None
    return obj.pose.bones.get(bone.name)


def _activity_line(arm_obj, act):
    """What an Activity box the scene has never filled in resolves to.

    Absent and empty are different states -- `_activity_set` stores `""` for "no activity"
    and only an action the panel has never written has no key at all -- and the box draws
    both as empty. So the absent one says what the file holds instead.
    """
    if arm_obj is None:
        return "no armature here names this action"
    seq = _action_seq(arm_obj, act)[1]
    if seq is None:
        return "no sequence of this file names this action"
    if seq.get("new") and seq.get("activity") is None:
        return "no activity. An export with no donor writes its own Activity"
    return str(seq.get("activity") or "") or "no activity"


def _fallback_line(act):
    """What Not set resolves to, so the field is never silently a guess."""
    try:
        mode = blender_export.root_motion_mode(act, blender_export.PER_ACTION)
    except ValueError as exc:
        return str(exc)
    for item in MODE_ITEMS:
        if item[0] == mode:
            return item[1]
    return mode


def _blend_out_get(action):
    arm_obj = _action_armature(bpy.context, action)
    seq = _action_seq(arm_obj, action)[1] if arm_obj is not None else {}
    return [float(x) for x in seq.get("fadeouttime") or build_mod.FADEOUTTIME]


def _blend_out_set(action, value):
    arm_obj = _action_armature(bpy.context, action)
    if arm_obj is None:
        return
    for o in _sharing_armatures(action, arm_obj):
        stash = [dict(x) for x in o["vtmb_sequences"]]
        stash[_action_seq(o, action)[0]]["fadeouttime"] = [max(0.0, x) for x in value]
        _write_stash(o, stash)


def _write_stash(arm_obj, stash):
    """Replace the whole sequence stash. An ID-property list is not mutable in place."""
    arm_obj["vtmb_sequences"] = [dict(x) for x in stash]


def _first_sequences(arm_obj, stash, acts=None):
    """{action: the entry of `stash` whose flags and activity it holds, else None}: the first
    that plays it as its first blend, else the first with it in the grid, as an export has it.
    For all of the scene's own actions, or for `acts`."""
    of_action, of_name, of_index = {}, {}, {}
    for k, seq in enumerate(stash):
        names = [str(v) for col in seq.get("blends") or () for v in col]
        indices = [v for col in seq.get("blend_index") or () for v in col]
        for cell, name in enumerate(names):
            rank = (cell > 0, k)
            if not cell and seq.get("action") is not None:
                of_action[seq["action"]] = rank
                continue
            of_name[name] = min(rank, of_name.get(name, rank))
            if cell < len(indices):
                at = name, indices[cell]
                of_index[at] = min(rank, of_index.get(at, rank))
    acts = [act for act in bpy.data.actions if act.library is None] if acts is None else acts
    own = {act for act in acts
           if blender_export.same_file(arm_obj.get("vtmb_source"), act.get("vtmb_source"))}
    out = {}
    for act in acts:
        name, ranks = _stash_name(arm_obj, act), [of_action.get(act)]
        if act in own or not act.get("vtmb_source"):
            # Three shipped models have two animations of one name.
            exact = of_index.get((name, act.get("vtmb_anim_index"))) if act in own else None
            ranks.append(exact or of_name.get(name))
        ranks = [rank for rank in ranks if rank is not None]
        out[act] = stash[min(ranks)[1]] if ranks else None
    return out


def _armatures_sharing_first(arm_obj, act, seq):
    """[(another armature that has or had a sequence of `act`, whether its first is `seq`)]."""
    out = []
    for o in bpy.data.objects:
        if o.type != "ARMATURE" or o == arm_obj:
            continue
        had = blender_export.has_sequence_removed(o, act)
        if had or _is_sharing(o, act):
            first = _first_sequences(o, o.get("vtmb_sequences") or (), (act,))[act]
            if had or first is not None:
                out.append((o, None not in (seq, first)
                            and str(first.get("src")) == str(seq.get("src"))
                            and o.get("vtmb_source") == arm_obj.get("vtmb_source")))
    return out


def _write_changed_order(arm_obj, stash, was_first):
    """Write `stash` after a sequence was moved, removed or given another animation.
    `was_first` is `_first_sequences` before that. An action whose sequence is another one now
    leaves its flags and activity with the old one and gets those of the new. One that has none
    now keeps them, apart from the other armatures'."""
    def set_field(act, key, value):
        blender_export.set_action_field(arm_obj, act, key, value, [
            o for o, is_same in _armatures_sharing_first(arm_obj, act, is_first[act])
            if not is_same])

    is_first = _first_sequences(arm_obj, stash)
    keys = (("vtmb_seq_flags", "flags"), ("vtmb_activity", "activity"))
    moved = [(act, was, is_first[act]) for act, was in was_first.items()
             if is_first[act] is not was]
    for act, was, _now in moved:
        for key, field in keys if was is not None else ():
            had, has = was.get(field), blender_export.action_field(arm_obj, act, key)
            if has is None or has == had:
                continue
            was[field] = has
            for other, seq in is_first.items():
                if seq is was and blender_export.action_field(arm_obj, other, key) == had:
                    set_field(other, key, has)
    for act, _was, now in moved:
        for key, _field in keys if now is None else ():
            set_field(act, key, blender_export.action_field(arm_obj, act, key))
        # An edit made for another armature with the same sequence is in the action alone.
        same = [o for o, is_same in _armatures_sharing_first(arm_obj, act, now) if is_same]
        for key, field in keys if now is not None else ():
            value = blender_export.action_field(same[0], act, key) if same else None
            value = now.get(field) if value is None else value
            if value is not None:
                set_field(act, key, value)
    _write_stash(arm_obj, stash)


def _file_anims(arm_obj):
    """The animation names the file carries, as a blend cell has to spell them.

    `vtmb_anim_name` and not the action's own name: Blender deduplicates, so two animations
    called the same thing are `walk` and `walk.001` in the scene, and a cell written under
    the suffixed name would name an animation the file has not got. The stamp is what the
    record was called and `_restamp_renamed_anims` carries it forward over a rename.
    """
    src = arm_obj.get("vtmb_source")
    out = []
    for act in bpy.data.actions:
        if act.get("vtmb_source") != src or act.get("vtmb_anim_index") is None:
            continue
        out.append(str(act.get("vtmb_anim_name") or act.name))
    # Those the next export adds.
    out += [a.name for a in blender_export.actions_made_here(arm_obj)[0]
            if a.get("vtmb_source") is None]
    out += [str(x["blends"][0][0]) for x in arm_obj.get("vtmb_sequences") or ()
            if x.get("action") is not None]
    return sorted(set(out))


def _blend_indices(arm_obj, seq, x, y, name):
    """`blend_index` of `seq` with the file's index of the animation `name` at `x`, `y`, and
    -1 for a cell with no index known."""
    out = [[-1] * len(col) for col in seq["blends"]]
    for col, had in zip(out, seq.get("blend_index") or ()):
        col[:len(had)] = list(had)[:len(col)]
    out[x][y] = min((act["vtmb_anim_index"] for act in bpy.data.actions
                     if act.get("vtmb_source") == arm_obj.get("vtmb_source")
                     and act.get("vtmb_anim_index") is not None
                     and (act.get("vtmb_anim_name") or act.name) == name), default=-1)
    return out


def _anim_items(self, context):
    """The enum behind a blend cell: every animation of the armature's own file."""
    act = panel_action(context)
    arm_obj = _action_armature(context, act) if act is not None else None
    names = _file_anims(arm_obj) if arm_obj is not None else []
    # `~none` and not "": an enum identifier has to be non-empty, and the same spelling is
    # what the export dialog's own dropdowns use for "nothing".
    return [(n, n, "") for n in names] or [("~none", "no animation of this file", "")]


def _seq_here(context):
    """(armature, stash index, the stash) for the panel's action, else (None, None, None)."""
    act = panel_action(context)
    if act is None:
        return None, None, None
    arm_obj = _action_armature(context, act)
    if arm_obj is None:
        return None, None, None
    k, _seq = _action_seq(arm_obj, act)
    if k is None:
        return None, None, None
    return arm_obj, k, [dict(x) for x in arm_obj.get("vtmb_sequences") or ()]


class VTMB_OT_rename_sequence(bpy.types.Operator):
    bl_idname = "vtmb.rename_sequence"
    bl_label = "Rename sequence"
    bl_description = ("Give this action's sequence another label. The name is what the "
                      "engine looks a sequence up by and what another sequence's "
                      "auto-layer, dodge and block fields name, so those follow it")
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty(name="Label")

    def invoke(self, context, event):
        _arm, k, stash = _seq_here(context)
        if k is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        self.name = str(stash[k].get("label") or "")
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm_obj, k, stash = _seq_here(context)
        if k is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        name = self.name.strip()
        if not name:
            self.report({"ERROR"}, "a sequence label cannot be empty")
            return {"CANCELLED"}
        for j, x in enumerate(stash):
            if j != k and str(x.get("label") or "") == name:
                self.report({"ERROR"}, "sequence %d is already called %r, and the engine "
                                       "looks one up by name" % (j, name))
                return {"CANCELLED"}
        was = str(stash[k].get("label") or "")
        stash[k]["label"] = name
        for x in stash:
            x["autolayers"] = [name if str(v) == was else str(v)
                               for v in x.get("autolayers") or ()]
            for key in ("dodge", "block", "name2e8", "name2ec"):
                if str(x.get(key) or "") == was:
                    x[key] = name
        _write_stash(arm_obj, stash)
        self.report({"INFO"}, "sequence %d: %s -> %s" % (k, was, name))
        return {"FINISHED"}


class VTMB_OT_add_sequence(bpy.types.Operator):
    bl_idname = "vtmb.add_sequence"
    bl_label = "Add sequence"
    bl_description = ("Give an action made here its sequence before the first export, or "
                      "append a second sequence playing this action's animation. 39 of the "
                      "4445 shipped models carry an animation two sequences cite, and the "
                      "panels here reach the earlier of the two")
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty(name="Label")

    def invoke(self, context, event):
        _arm, k, stash = _seq_here(context)
        act = panel_action(context)
        added_to = _new_sequence_armature(context, act) if k is None and act else None
        if k is None and added_to is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        self.name = (_first_label(added_to, act) if k is None
                     else "%s_2" % str(stash[k].get("label") or "sequence"))
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm_obj, k, stash = _seq_here(context)
        act = panel_action(context)
        if k is None:
            arm_obj = _new_sequence_armature(context, act) if act else None
            if arm_obj is None:
                self.report({"ERROR"}, "no imported sequence names this action")
                return {"CANCELLED"}
        name = self.name.strip()
        if not name or _free_label(arm_obj, name) != name:
            self.report({"ERROR"}, "%r is empty or already a sequence of this file"
                        % self.name)
            return {"CANCELLED"}
        if k is None:
            _add_first_sequence(arm_obj, act, name)
            self.report({"INFO"}, "%s has a sequence, %r, which the export appends"
                        % (act.name, name))
            return {"FINISHED"}
        anim = str(stash[k]["blends"][0][0])
        # Three shipped models have two animations of one name.
        index = (act.get("vtmb_anim_index") if act.get("vtmb_anim_name") == anim
                 and blender_export.same_file(arm_obj.get("vtmb_source"), act.get("vtmb_source"))
                 else None)
        # `new` is the mark `apply_sequences` appends on, and an added sequence has to be
        # last in the stash because `add_sequence` appends the record.
        # A tail field left out is one `_apply_seq_tail` skips on a None, so
        # `add_sequence`'s own template stands.
        stash.append({"new": 1, "src": blender_export.new_sequence_src(), "action": act,
                      "label": name, "activity": "", "flags": _seq_flags(act),
                      "groupsize": [1, 1], "blends": [[anim]],
                      **({} if index is None else {"blend_index": [[index]]}),
                      "events": [], "params": [], "autolayers": []})
        _write_stash(arm_obj, stash)
        self.report({"INFO"}, "sequence %d appended, %r, blending %s"
                    % (len(stash) - 1, name, anim))
        return {"FINISHED"}


class VTMB_OT_remove_sequence(bpy.types.Operator):
    bl_idname = "vtmb.remove_sequence"
    bl_label = "Remove sequence"
    bl_description = ("Drop this action's sequence from the file. Its animation stays, and "
                      "nothing plays it unless another sequence does -- 19 of the 4445 "
                      "shipped models carry one no sequence cites")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm_obj, k, stash = _seq_here(context)
        if k is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        was_first = _first_sequences(arm_obj, stash)
        gone = stash.pop(k)
        # Those that only this sequence played.
        lone = ({str(v) for col in gone.get("blends") or () for v in col}
                - {str(v) for x in stash for col in x.get("blends") or () for v in col})
        blender_export.set_sequence_removed(arm_obj, [
            a for a in bpy.data.actions
            if lone and (a == gone.get("action") or lone & {a.name, a.get("vtmb_anim_name")}
                         and _stash_name(arm_obj, a) in lone)], True)
        label, src = str(gone.get("label") or ""), gone.get("src")
        if not gone.get("new") or blender_export.is_sequence_in_copy(arm_obj, src):
            arm_obj["vtmb_seqs_removed"] = [
                {"label": t} if s is None else {"label": t, "src": s}
                for t, s in blender_export.seq_tombstones(arm_obj) + [(label, src)]]
        if gone.get("new"):
            _write_changed_order(arm_obj, stash, was_first)
            self.report({"INFO"}, "dropped %r, which this scene had added" % label)
            return {"FINISHED"}
        for x in stash:
            x["autolayers"] = [str(v) for v in x.get("autolayers") or ()
                               if str(v) != label]
        _write_changed_order(arm_obj, stash, was_first)
        self.report({"INFO"}, "sequence %d, %r, marked for removal on the next export"
                    % (k, label))
        return {"FINISHED"}


class VTMB_OT_move_sequence(bpy.types.Operator):
    bl_idname = "vtmb.move_sequence"
    bl_label = "Move sequence"
    bl_description = ("Swap this action's sequence with its neighbour. Order is what an "
                      "auto-layer resolves to an index, and those follow the move")
    bl_options = {"REGISTER", "UNDO"}

    up: bpy.props.BoolProperty(default=True)

    def execute(self, context):
        arm_obj, k, stash = _seq_here(context)
        if k is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        j = k - 1 if self.up else k + 1
        if not 0 <= j < len(stash):
            self.report({"ERROR"}, "sequence %d is already %s of %d"
                        % (k, "first" if self.up else "last", len(stash)))
            return {"CANCELLED"}
        if bool(stash[k].get("new")) != bool(stash[j].get("new")):
            self.report({"ERROR"}, "a sequence the scene added is appended by the export, "
                                   "so it cannot be moved before one the file has")
            return {"CANCELLED"}
        was_first = _first_sequences(arm_obj, stash)
        if stash[k].get("new"):
            # An export without a donor orders added sequences by their animations otherwise.
            stash[k]["moved"] = stash[j]["moved"] = 1
        stash[k], stash[j] = stash[j], stash[k]
        _write_changed_order(arm_obj, stash, was_first)
        self.report({"INFO"}, "sequence %r is now %d of %d"
                    % (str(stash[j].get("label") or ""), j, len(stash)))
        return {"FINISHED"}


class VTMB_OT_set_blend(bpy.types.Operator):
    bl_idname = "vtmb.set_blend"
    bl_label = "Set blend cell"
    bl_description = ("Name the animation one cell of this sequence's blend grid plays. "
                      "The file holds an index and the stash a name, because an index "
                      "means nothing once the file is re-emitted")
    bl_options = {"REGISTER", "UNDO"}

    x: bpy.props.IntProperty(default=0)
    y: bpy.props.IntProperty(default=0)
    anim: bpy.props.EnumProperty(name="Animation", items=_anim_items)

    def invoke(self, context, event):
        arm_obj, k, stash = _seq_here(context)
        if k is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        cells = [list(c) for c in stash[k].get("blends") or ()]
        if self.x < len(cells) and self.y < len(cells[self.x]):
            was = str(cells[self.x][self.y])
            if was in _file_anims(arm_obj):
                self.anim = was
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm_obj, k, stash = _seq_here(context)
        if k is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        cells = [[str(v) for v in col] for col in stash[k].get("blends") or ()]
        if not (0 <= self.x < len(cells) and 0 <= self.y < len(cells[self.x])):
            self.report({"ERROR"}, "this sequence has no blend cell %d, %d"
                        % (self.x, self.y))
            return {"CANCELLED"}
        if not self.anim or self.anim == "~none":
            self.report({"ERROR"}, "no animation of this file to name")
            return {"CANCELLED"}
        was_first = _first_sequences(arm_obj, stash)
        # The write below changes the list that the enum's own value is looked up in.
        now = str(self.anim)
        was, cells[self.x][self.y] = cells[self.x][self.y], now
        stash[k]["blends"] = cells
        stash[k]["blend_index"] = _blend_indices(arm_obj, stash[k], self.x, self.y, now)
        _write_changed_order(arm_obj, stash, was_first)
        self.report({"INFO"}, "blend %d, %d: %s -> %s"
                    % (self.x, self.y, was or "(kept)", now))
        return {"FINISHED"}


class VTMB_OT_resize_blends(bpy.types.Operator):
    bl_idname = "vtmb.resize_blends"
    bl_label = "Resize blend grid"
    bl_description = ("How many blends this sequence has along each axis. 13715 of the "
                      "14012 shipped sequences are 1x1; the grid sits inside the 764-byte "
                      "record at a 0x20 stride, so 16 by 16 is the most it holds")
    bl_options = {"REGISTER", "UNDO"}

    gx: bpy.props.IntProperty(name="Blends along X", default=1, min=1, max=16)
    gy: bpy.props.IntProperty(name="Blends along Y", default=1, min=1, max=16)

    def invoke(self, context, event):
        _arm, k, stash = _seq_here(context)
        if k is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        cells = [list(c) for c in stash[k].get("blends") or ()]
        self.gx = max(1, len(cells))
        self.gy = max(1, max((len(c) for c in cells), default=1))
        if blender_dialogs.skip_dialogs:
            return blender_dialogs.answer(self, context)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm_obj, k, stash = _seq_here(context)
        if k is None:
            self.report({"ERROR"}, "no imported sequence names this action")
            return {"CANCELLED"}
        cells = [[str(v) for v in col] for col in stash[k].get("blends") or ()]
        fill = cells[0][0] if cells and cells[0] else ""
        if not fill:
            self.report({"ERROR"}, "this sequence's first blend names no animation, so a "
                                   "new cell has nothing to copy")
            return {"CANCELLED"}
        was_first = _first_sequences(arm_obj, stash)
        was = sum(min(len(c), self.gy) for c in cells[:self.gx])
        out = []
        for x in range(self.gx):
            col = list(cells[x]) if x < len(cells) else []
            col = (col + [fill] * self.gy)[:self.gy]
            out.append([c or fill for c in col])
        stash[k]["blends"] = out
        stash[k]["groupsize"] = [self.gx, self.gy]
        _write_changed_order(arm_obj, stash, was_first)
        self.report({"INFO"}, "sequence %d blends %d x %d, %d cell(s) filled with %s"
                    % (k, self.gx, self.gy, self.gx * self.gy - was, fill))
        return {"FINISHED"}


def _draw_tombstones(lay, arm_obj):
    tomb = [t for t, src in blender_export.seq_tombstones(arm_obj)
            if blender_export.is_removal_pending(arm_obj, src)]
    if tomb:
        lay.label(text="%d removal%s pending: %s"
                       % (len(tomb), "" if len(tomb) == 1 else "s", ", ".join(tomb[:3])),
                  icon="TRASH")


def draw_action_sequence(lay, context, act):
    """The sequence list itself: which record this action drives, its label, its blend grid
    and where it sits among the others.

    Every cross-reference in the stash is a NAME -- a blend cell an animation's, an
    auto-layer and the four tail fields a sequence's -- so a rename, a removal and a move
    cost the stash nothing but their own entry. The export resolves them and renumbers the
    autolayer array, which is the one index the record itself keeps.
    """
    arm_obj = _action_armature(context, act)
    if arm_obj is None:
        added_to = _new_sequence_armature(context, act)
        if added_to is None:
            lay.label(text="no imported sequence names this action", icon="INFO")
        else:
            has_none = (blender_export.has_sequence_removed(added_to, act)
                        or blender_export.same_file(act.get("vtmb_source"),
                                                    added_to.get("vtmb_source")))
            lay.label(text="no sequence plays this animation" if has_none else
                      "no sequence yet: an export that adds this action gives it one",
                      icon="INFO")
            lay.operator("vtmb.add_sequence", icon="ADD")
        obj = owning_armature(context.object)
        if obj is not None:
            _draw_tombstones(lay, obj)
        return
    k, seq = _action_seq(arm_obj, act)
    stash = list(arm_obj.get("vtmb_sequences") or ())
    anim = str(act.get("vtmb_anim_name") or act.name)
    also = [j for j, x in enumerate(stash)
            if j != k and any(str(v) == anim for col in x.get("blends") or ()
                              for v in col)]

    row = lay.row(align=True)
    row.label(text="%s  (%d of %d)" % (str(seq.get("label") or ""), k, len(stash)),
              icon="ACTION")
    row.operator("vtmb.rename_sequence", text="", icon="GREASEPENCIL")
    row = lay.row(align=True)
    row.operator("vtmb.move_sequence", text="Up", icon="TRIA_UP").up = True
    row.operator("vtmb.move_sequence", text="Down", icon="TRIA_DOWN").up = False
    row.operator("vtmb.remove_sequence", text="", icon="X")
    lay.operator("vtmb.add_sequence", icon="ADD")
    if seq.get("new"):
        lay.label(text="added here, appended on the next export", icon="INFO")
    _draw_tombstones(lay, arm_obj)
    if also:
        # `_action_seq` takes the first entry whose first blend names this action, so the
        # others are reachable from no panel.
        lay.label(text="%d other sequence%s play%s %s, and this panel does not reach %s"
                       % (len(also), "" if len(also) == 1 else "s",
                          "s" if len(also) == 1 else "", anim,
                          "it" if len(also) == 1 else "them"),
                  icon="ERROR")

    col = lay.column(align=True)
    col.label(text="blend-out seconds, by when the next sequence starts")
    if seq.get("fadeouttime") or seq.get("new"):
        row = col.row(align=True)
        for i, text in enumerate(("Start", "Middle", "End")):
            row.prop(act, "vtmb_blend_out", index=i, text=text)
    else:
        col.label(text="    → the file's, %g with no donor. Import again to edit them"
                       % build_mod.FADEOUTTIME[0])

    cells = [[str(v) for v in col] for col in seq.get("blends") or ()]
    gy = max((len(c) for c in cells), default=0)
    box = lay.box()
    row = box.row(align=True)
    row.label(text="blends %d x %d" % (len(cells), gy))
    row.operator("vtmb.resize_blends", text="", icon="MOD_ARRAY")
    for x, col in enumerate(cells):
        for y, name in enumerate(col):
            r = box.row(align=True)
            r.label(text="%d, %d" % (x, y))
            op = r.operator("vtmb.set_blend", text=name or "(kept)")
            op.x, op.y = x, y


class VTMB_PT_action_sequence(bpy.types.Panel):
    bl_label = "VTMB sequence"
    bl_space_type = "DOPESHEET_EDITOR"
    bl_region_type = "UI"
    bl_category = "VTMB"

    @classmethod
    def poll(cls, context):
        return poll_action_panel(context)

    def draw(self, context):
        self.layout.use_property_split = False
        draw_action_sequence(self.layout, context, panel_action(context))


class VTMB_PT_material(bpy.types.Panel):
    bl_label = "VTMB material"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "MESH"
                and getattr(context, "material", None) is not None and is_vtmb_object(obj))

    def draw(self, context):
        for text, icon in material_lines(context, context.object, context.material):
            self.layout.label(text=text, icon=icon)


CLASSES = [VTMB_OT_mark_armature, VTMB_OT_add_cdtexture, VTMB_OT_add_include, VTMB_OT_check_paths,
           VTMB_OT_add_event, VTMB_OT_remove_event, VTMB_OT_set_param,
           VTMB_OT_copy_action, VTMB_UL_actions,
           VTMB_OT_set_skin_family, VTMB_OT_add_skin_family, VTMB_OT_remove_skin_family,
           VTMB_OT_set_skin_cell, VTMB_PT_skin_families,
           VTMB_PT_cloth, VTMB_PT_material,
           VTMB_OT_add_attachment, VTMB_OT_add_hitbox, VTMB_OT_add_cloth_capsule,
           VTMB_OT_add_cloth_sphere, VTMB_PT_accessories,
           VTMB_OT_add_hull_from_weights, VTMB_OT_check_hull, VTMB_OT_set_phy_value,
           VTMB_OT_unset_phy_value, VTMB_OT_add_break, VTMB_PT_hull,
           VTMB_OT_add_spring_bone, VTMB_OT_remove_spring_bone,
           VTMB_OT_edit_flex_line, VTMB_OT_add_flex_line,
           VTMB_OT_remove_flex_line, VTMB_OT_add_eyeball, VTMB_OT_add_mouth,
           VTMB_OT_move_by_bone_rest,
           VTMB_OT_remove_mouth,
           VTMB_PT_face, VTMB_PT_eyeball, VTMB_PT_hitbox, VTMB_PT_bodypart, VTMB_PT_flex,
           VTMB_OT_flex_preview, VTMB_OT_flex_preview_stop, VTMB_PT_flex_preview,
           VTMB_OT_set_key_window, VTMB_PT_shape_key,
           VTMB_PT_armature, VTMB_PT_poseparams, VTMB_PT_actions, VTMB_PT_action,
           VTMB_OT_rename_sequence, VTMB_OT_add_sequence, VTMB_OT_remove_sequence,
           VTMB_OT_move_sequence, VTMB_OT_set_blend, VTMB_OT_resize_blends,
           VTMB_PT_action_sequence,
           VTMB_PT_action_events, VTMB_PT_action_params, VTMB_PT_action_seqtail,
           VTMB_PT_bone_flags, VTMB_PT_bone]

_PROPS = (
    ("vtmb_cdtexture_text", CDTEXTURE, "Material dirs",
     "The directories under materials/ a material name is tried against, ; separated and "
     "in order. A slot named Andrei with models/character/monster/andrei/ here resolves "
     "as materials/models/character/monster/andrei/Andrei.vmt. Nothing binds a directory "
     "to a particular material, so this is the whole of what the .mdl says about where "
     "its images live"),
    ("vtmb_includes_text", INCLUDES, "Animation chain",
     "The models this one reads its animations through, ; separated and in engine order, "
     "e.g. models/character/shared/male/npc_allsequences.mdl. The engine joins them by "
     "bone name and is case-insensitive, so a renamed bone silently stops animating"),
)


HDR_PROPS = (
    ("vtmb_eyeposition", "Eye position",
     "studiohdr_t eyeposition, relative to the model's origin. vampire.dll reads it in "
     "GetEyePosition, 10428310; 326 of 4445 shipped models set it, and (0, 0, 0) is the "
     "origin. Which game code asks for it is not established"),
    ("vtmb_hull_min", "Hull min",
     "studiohdr_t hull_min, the .qc's $bbox: the box the engine starts the model's bounds "
     "from, which the playing sequence's box only widens. The export dialog's fit option "
     "overrides it"),
    ("vtmb_hull_max", "Hull max",
     "studiohdr_t hull_max, the other corner of the same box"),
)


def register_props():
    _add_handlers()
    for attr, key, name, desc in _PROPS:
        setattr(bpy.types.Object, attr, bpy.props.StringProperty(
            name=name, description=desc,
            get=(lambda k: lambda self: _text(self, k))(key),
            set=(lambda k: lambda self, v: _store(self, k, v))(key)))
    bpy.types.Object.vtmb_cloth_on = bpy.props.BoolProperty(
        name="Cloth", description="Export this mesh as a cloth object -- the model's "
                                  "whole particle array. Every part joined by faces to a "
                                  "pinned vertex moves as cloth, across materials too, and "
                                  "the rest is drawn rigidly. On a model imported with "
                                  "cloth, the file's own cloth vertices do. "
                                  "Unticked on a model imported with cloth, the export "
                                  "removes that model's cloth object from the file",
        get=lambda self: _cloth_get(self, CLOTH),
        set=_record_cloth_settings(_cloth_on_set, is_box=True))
    bpy.types.Object.vtmb_cloth_flip_on = bpy.props.BoolProperty(
        name="Flip normals", description="Bit 15 of every particle index, which flips the "
                                         "cloth normal the solver hands the draw path. On "
                                         "until changed, as on the game's own one-sided "
                                         "sheets. A two-sided sheet has it on one side "
                                         "whatever this says",
        get=lambda self: blender_scratch.is_flip_normals_on(self, _shown_cloth(self)),
        set=_record_cloth_settings(lambda self, v: self.__setitem__(
            _cloth_name(self, "vtmb_cloth_flip"), int(v))))
    bpy.types.Object.vtmb_cloth_shown = bpy.props.EnumProperty(
        name="Show", items=_shown_cloth_items,
        description="Which of this mesh's cloths the settings below belong to. Each is written "
                    "with its own",
        get=_shown_cloth,
        set=lambda self, v: self.__setitem__(SHOWN_CLOTH_KEY, v))
    bpy.types.Object.vtmb_cloth_preset_name = bpy.props.EnumProperty(
        name="Preset", items=_cloth_preset_items,
        description="One of the 17 (scale, s) pairs the shipped objects use. It supplies "
                    "whichever of the three numbers is not overridden below",
        get=lambda self: _preset_get(self),
        set=_record_cloth_settings(_preset_set))
    bpy.types.Object.vtmb_cloth_pin_text = bpy.props.StringProperty(
        name="Pin group", description="The vertex group that holds the cloth to its bones. A "
                                      "pin can have several vertices, up to 0.1 units "
                                      "apart, and holds while any of them is in the group, "
                                      "at any weight. To free it, take them all out: select "
                                      "them with Box Select and X-Ray on",
        get=_cloth_pin_group,
        set=_record_cloth_settings(_cloth_pin_group_set))
    for _k, _label, _lo, _hi, _desc in CLOTH_NUMBERS:
        setattr(bpy.types.Object, "vtmb_cloth_%s_on" % _k, bpy.props.BoolProperty(
            name=_label, description="Override the preset's %s" % _k,
            get=(lambda k: lambda self: _cloth_name(self, "vtmb_cloth_%s" % k) in self)(_k),
            set=_record_cloth_settings(
                (lambda k: lambda self, v: _cloth_num_on(self, k, v))(_k))))
        setattr(bpy.types.Object, "vtmb_cloth_%s_num" % _k, bpy.props.FloatProperty(
            name=_label, description=_desc, min=_lo, max=_hi,
            get=(lambda k: lambda self: float(
                self.get(_cloth_name(self, "vtmb_cloth_%s" % k)) or 0.0))(_k),
            set=_record_cloth_settings((lambda k: lambda self, v: self.__setitem__(
                _cloth_name(self, "vtmb_cloth_%s" % k), float(v)))(_k))))
    bpy.types.Object.vtmb_mouth_bone = bpy.props.StringProperty(
        name="Bone", description="The bone the mouth's forward vector turns with",
        get=_mouth_get("bone"), set=_mouth_set("bone"))
    bpy.types.Object.vtmb_mouth_forward = bpy.props.FloatVectorProperty(
        name="Forward", size=3, subtype="XYZ",
        description="The mouth's forward vector in its bone's space, (0, -1, 0) on all 200 "
                    "shipped mouths",
        get=_mouth_get("forward"), set=_mouth_set("forward"))
    bpy.types.Object.vtmb_mouth_flex = bpy.props.StringProperty(
        name="Jaw flex", description="The flex whose weight opens the mouth, 'mouth' on all "
                                     "200 shipped mouths",
        get=_mouth_get("flex"), set=_mouth_set("flex"))
    bpy.types.Object.vtmb_eyeball_lids = bpy.props.EnumProperty(
        name="Lid flexes", get=_lids_get, set=_lids_set,
        items=(("none", "None", "All eight flexdesc indices zero, which is how 210 of "
                                "the 602 shipped records say the eye has no lids"),
               ("right", "Right eye", "upper_right_lowerer / _neutral / _raiser, the "
                                      "three lower_right ones, then upper_right and "
                                      "lower_right"),
               ("left", "Left eye", "The same eight names with _left, which 196 shipped "
                                    "records carry"),
               ("other", "Other", "A set matching neither shipped one. Selecting it "
                                  "writes nothing")),
        description="The eight lid flexes as one choice. They are written as a matched "
                    "set because no shipped record is partly written -- all eight are "
                    "names on 392 records and all eight are absent on 210 -- and because "
                    "an index the file has not got is appended rather than refused")
    for key, name, desc in HDR_PROPS:
        setattr(bpy.types.Object, key + "_xyz", bpy.props.FloatVectorProperty(
            name=name, description=desc, size=3, subtype="XYZ",
            get=(lambda k: lambda self: _hdr_get(self, k))(key),
            set=(lambda k: lambda self, v: _hdr_set(self, k, v))(key)))
    bpy.types.Object.vtmb_surfaceprop_text = bpy.props.StringProperty(
        name="Surface", description="What the model sounds like and behaves like when hit: "
                                    "flesh, metal, wood, plaster. The engine looks it up in "
                                    "scripts/surfaceproperties.txt",
        get=lambda self: str(self.get("vtmb_surfaceprop") or ""),
        set=lambda self, v: self.__setitem__("vtmb_surfaceprop", v))
    bpy.types.Object.vtmb_bodypart_text = bpy.props.StringProperty(
        name="Bodypart",
        description="mstudiobodyparts_t's name, which the export writes for this mesh's "
                    "bodypart. Every object of the bodypart takes the edit. vampire.dll "
                    "carries the string FindBodygroupByName, but no shipped script, map, "
                    "config or animation event names a bodypart",
        get=lambda self: str(self.get("vtmb_bodypart") or ""), set=_bodypart_set)
    bpy.types.Object.vtmb_action_index = bpy.props.IntProperty(
        name="Action", default=0, min=0,
        description="Which of the blend's actions the VTMB animations list is on. It "
                    "indexes bpy.data.actions and not the filtered view, which is what "
                    "template_list stores")
    bpy.types.Action.vtmb_root_motion_choice = bpy.props.EnumProperty(
        name="Root motion", items=MODE_ITEMS, get=_mode_get, set=_mode_set,
        description="What a re-export does with this action's travel. Not set leaves it "
                    "to the export dialog, which reads the animation this action came "
                    "from -- a block in the file means the engine carries it")
    for _n, _attr in enumerate(SPRING_END_PROPS, 1):
        setattr(bpy.types.PoseBone, _attr, bpy.props.StringProperty(
            name="Ends at", description="The last bone of the chain, which has to be below "
                                        "the bone it starts at",
            get=_spring_end_get(_n), set=_spring_end_set(_n)))
    bpy.types.PoseBone.vtmb_from_root = bpy.props.BoolProperty(
        name="Rotation from root", get=_from_root_get, set=_from_root_set,
        description="Bit 0x2 of the bone flags. The engine composes this bone's world "
                    "rotation from the root's rather than from its parent's, so its "
                    "translation still follows the chain while its orientation does "
                    "not. 525 bones over 4268 shipped models carry it and every one is "
                    "named <bip> Spine1 -- but 251 of 776 Spine1s do not, so this is "
                    "the flag and never the name. Off where no flags are stashed")
    bpy.types.Action.vtmb_frame_rate = bpy.props.FloatProperty(
        name="Frame rate", get=_frame_rate_get, set=_frame_rate_set, min=0.01, soft_max=60.0,
        description="Frames per second the game plays this animation at. An import sets it "
                    "from the file, and the scene's frame rate does not change it")
    bpy.types.Action.vtmb_blend_out = bpy.props.FloatVectorProperty(
        name="Blend out", size=3, get=_blend_out_get, set=_blend_out_set,
        min=0.0, soft_max=2.0, precision=3,
        description="Seconds the game takes to blend from this sequence into the next one, "
                    "by how far into this one the next one starts: at its start, its middle "
                    "and its end, and in between by the two around it. On a looping sequence "
                    "End counts at both ends. The next sequence's own Start is the "
                    "least the blend takes, and Snap on it cuts with no blend. All three "
                    "are equal on 14010 of 14012 shipped sequences, 0.2 on most; with Start "
                    "and End apart the game's time jumps at the middle")
    bpy.types.Action.vtmb_loops = bpy.props.BoolProperty(
        name="Loops", get=_loops_get, set=_loops_set,
        description="Bit 0 of the sequence flags, which is what the engine reads to play "
                    "this animation round again rather than holding its last frame. "
                    "mstudioanimdesc_t has its own flags field and the engine does not "
                    "read looping from it")
    for attr, bit, name, desc in SEQ_FLAG_BITS:
        setattr(bpy.types.Action, attr, bpy.props.BoolProperty(
            name=name, description=desc,
            get=(lambda b: lambda self: _seq_bit_get(self, b))(bit),
            set=(lambda b: lambda self, v: _seq_bit_set(self, b, v))(bit)))
    bpy.types.Action.vtmb_seq_flags_other = bpy.props.IntProperty(
        name="Other flag bits", get=_seq_other_get, set=_seq_other_set,
        description="The sequence-flag bits with no checkbox, as one number, kept as they "
                    "are unless changed here. Among them is Autoplay, 0x0008: engine.dll "
                    "CalcAutoplaySequences (2000a180) plays such a sequence at cycle 0 for "
                    "ever, and only on a model whose studiohdr_t flags carry 0x200, which "
                    "no shipped model does. No shipped sequence sets any bit counted here")
    bpy.types.Action.vtmb_activity_text = bpy.props.StringProperty(
        name="Activity", get=_activity_get, set=_activity_set,
        search=_activity_search, search_options={"SORT", "SUGGESTION"},
        description="The activity the sequence written for this action claims, e.g. "
                    "ACT_IDLE. Emptying it writes a sequence with no activity; an action "
                    "that has never carried one instead keeps whatever the donor says, "
                    "and on the no-donor export takes the dialog's. The picker offers the "
                    "activities this model's own sequences claim and still accepts any "
                    "other name, the engine resolving the string rather than an index")


def unregister_props():
    _remove_handlers()
    for attr, _key, _name, _desc in _PROPS:
        if hasattr(bpy.types.Object, attr):
            delattr(bpy.types.Object, attr)
    if hasattr(bpy.types.Object, "vtmb_action_index"):
        del bpy.types.Object.vtmb_action_index
    for key, _name, _desc in HDR_PROPS:
        if hasattr(bpy.types.Object, key + "_xyz"):
            delattr(bpy.types.Object, key + "_xyz")
    names = ["vtmb_cloth_on", "vtmb_cloth_flip_on", "vtmb_cloth_shown", "vtmb_cloth_preset_name",
             "vtmb_cloth_pin_text", "vtmb_eyeball_lids", "vtmb_bodypart_text",
             "vtmb_surfaceprop_text",
             "vtmb_mouth_bone", "vtmb_mouth_forward", "vtmb_mouth_flex"]
    for k, _l, _lo, _hi, _d in CLOTH_NUMBERS:
        names += ["vtmb_cloth_%s_on" % k, "vtmb_cloth_%s_num" % k]
    for attr in names:
        if hasattr(bpy.types.Object, attr):
            delattr(bpy.types.Object, attr)
    for attr in ("vtmb_root_motion_choice", "vtmb_loops", "vtmb_activity_text",
                 "vtmb_seq_flags_other", "vtmb_frame_rate", "vtmb_blend_out",
                 *(a for a, _b, _n, _d in SEQ_FLAG_BITS)):
        if hasattr(bpy.types.Action, attr):
            delattr(bpy.types.Action, attr)
    for attr in (*SPRING_END_PROPS, "vtmb_from_root"):
        if hasattr(bpy.types.PoseBone, attr):
            delattr(bpy.types.PoseBone, attr)

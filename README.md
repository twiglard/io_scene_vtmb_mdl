# io_scene_vtmb_mdl

A Blender importer and exporter for **Vampire: The Masquerade — Bloodlines** models,
`.mdl` format version **2531**.

Clean-room: written from the game's own binaries and shipped files, with no existing
model tool consulted. It ships no game content of any kind — everything it reads comes
from your own installation.

**Prerelease.** No build is released. `0.2.52` and `master` have not yet had their next major
test in Blender, so no `.zip` is built from them until then and the add-on list shows a warning.
To try it, put this directory under Blender's `scripts/addons/` as `io_scene_vtmb_mdl`.

## What it does

### Import

*File > Import > VTMB Model (.mdl)*, or drag a `.mdl` into the 3D view. It reads:

- the skeleton, meshes, UVs, vertex weights, materials and textures
- animations and sequences, with their events, blend grids and root motion
- flexes, as shape keys, with the flex controllers and rules that drive them
- collision and ragdoll from the `.phy`, one wire mesh object per solid
- eyeballs, mouths, attachments, hitboxes, spring bones, cloth and skin families

It reads the game's `.vpk` archives directly and decodes `.tth`/`.ttz` textures itself, so a
plain GOG install with the Unofficial Patch works with no extraction step.

Most of a character's animations are in other models, which its `.mdl` includes. *Chained
models* imports those too. A player character has well over a thousand of them and takes a
while, so use *Name filter* or turn *Chained models* off when you need only a few.

### Export onto an existing file

*File > Export > VTMB Model (.mdl)* starts from the file the model was imported from, called the
donor. What you changed in the scene is written, and the rest of the file is carried over. Take
this one to edit a shipped model.

- The skeleton, materials and sequences follow the scene where it differs from the file. Bones
  can be added, renamed, moved, reparented and deleted.
- Animations are written from the actions. *Add the rest as new* appends the actions the file
  has no animation for, and *Delete* removes one animation from the file.
- The *Animation chain*, the list of included models in *Object Data > VTMB*, is written where
  you changed it. An edited action of a model you took off the list is written nowhere, and the
  report names it.
- *Positions*, *Normals*, *UVs* and *Weights* are off by default, and so is *Shape keys as
  flexes*. Tick what you edited; the report after the export warns about edits whose option was
  off. A changed set of triangles is always written, so vertex and face counts may change.
- The file's morphs stay with the file's vertices, also when you separate a piece of a mesh or join
  it back. For a vertex you added that is no copy of one of the file's, tick *Shape keys as
  flexes*, or no morph moves it; the export warns about such vertices. With it ticked, a shape key
  you didn't edit is still written as the file has it. A step of a flex whose shape key you deleted
  is left out, and the export names it, also on a head joined into a mesh made in Blender. The
  export without a donor names it too, and the steps of a mesh whose shape keys you deleted all.
- A new mesh object on the armature is added to the model as a bodypart of its own.
- *Write .vmt for new materials* and *Write .tth/.ttz for new materials* write the files a new
  material needs. A material or texture file that no export of the scene wrote is never
  overwritten.
- Blender drops the alpha channel of an imported texture, which holds its specular mask, at *Image >
  Pack* and *Image > Save*. The `.tth` gets the channel of the texture the import read, unless
  *Image > Save* overwrote that file, which the export says. In a scene imported by version 0.2.52
  or older it can say so only where the game's own texture of that name has the channel.
- The `.dx80.vtx` and, where the model has collision, the `.phy` are written beside the `.mdl`.
  The `.dx7_2bone.vtx`, which the game opens only under `-dxlevel 70`, is remade when the edit
  requires it or when you tick *Also rewrite .dx7_2bone.vtx*.

An edited action of an included model belongs to that other file. The export asks whether to
skip it or to write it there, which changes the animation for every model that includes the file.
Only what you edited is written there: the keys, the frame rate, the Activity or the sequence
flags.
*Copy into this model*, under *Object Data > VTMB animations*, makes a copy that goes into the
model you are exporting.

### Export without a donor

*File > Export > VTMB Model, no donor (.mdl)* writes the `.mdl`, `.dx80.vtx`, `.dx7_2bone.vtx`
and, if the scene has collision hulls, the `.phy` from the scene alone. Take this one for a model
made in Blender.

It writes the same things as the list under *Import*, and every action of the armature becomes an
animation. It also has options to fit a collision hull to the mesh and hitboxes to the skin, and
to write a `.vmt` and `.tth` for every material.

An imported model can be exported this way too, but it loses what the scene doesn't hold:
procedural bones, IK chains and bone controllers. A shape key holds no normals, so the export
computes those of every morph from the moved mesh. The vertices are numbered anew. If you write
over the file you imported, import it again before exporting onto it. In a scene that version
0.2.52 or older exported this way, with one of two meshes of the same name deleted, the export with
a donor asks what to do with the deleted one's cloth capsules and spheres. Where it can't tell
which of several models of one name a remaining mesh is, it asks the same about that mesh's own.

### Questions during an export

When the scene holds something that can't be written as it stands, a message box says what it is
and offers the possible ways to go on. Cancelling writes no file. Tick *Remember* to have the
same answer given next time. Remembered answers are saved in the `.blend`; the *Questions*
section of the export dialog lists them and has *Forget the remembered answers*.

An export started from a Python script opens no message box. It stops, and the error lists the
answers it accepts.

### Editing in Blender

The panels are named **VTMB** and appear in these places once a model is imported, or once *Mark
as a VTMB model* is pressed on your own armature:

- **Object Data of the armature**: material directories, surface property and chained models;
  skin families; collision, with *Hull from weights*, *Check for dents*, mass, joint limits and
  the pieces a prop breaks into; attachments and hitboxes; cloth capsules and spheres; eyeballs
  and mouth; flex controllers and rules, with a preview in the viewport.
- **Object properties of a mesh**: cloth, bodypart, eyeball, hitbox and collision hull.
- **Object Data of a mesh**: the flex that a shape key belongs to, and its window.
- **Bone properties**: bone settings and spring bone chains.
- **Material properties**: material settings.
- **Dope Sheet sidebar, VTMB tab**: root motion, frame rate, looping and activity; adding,
  renaming, moving and removing sequences; blend grids; events, which are markers of the action.

Eyelids joined into a mesh from another model's head bring that model's *Upper aim* and *Lower aim*
to the eyeballs that were kept. The export says so, and leaves the numbers you typed as they are.
Where neither that model's file nor windows you set on the lids' shape keys give them, it warns
that the old head's are written.

### Cloth

*VTMB cloth*, in the *Object properties* of a mesh, has the *Cloth* box, a preset with its numbers,
and the *Pin group*, the vertex group that holds the cloth to its bones. A part of the mesh needs
both a pinned and a free vertex to move as cloth. The panel counts the pins that the next export
writes in the cloth shown, and names those on joined garments, which get a cloth each.

- An import puts every vertex of a pin into the group. A pin can have several vertices, up to 0.1
  units apart, and holds while any of them is in the group. To free it, take them all out: select
  them with Box Select and X-Ray on. The export warns when one is left, unless you chose another pin
  group since the import or the last export over the file.
- You can separate a garment from its body, and join it back or into another model's mesh. The
  pinned vertices along the cut stay on the body, and another garment joined to it doesn't get them.
  A join drops the cloth settings of the object you join in. The export then gives that garment the
  ones its file has, and warns where they differ from those of the object it is joined to. Settings
  that you change in the panel stay on the garment's vertices too, so the garment has them after the
  join. Settings that you change after the join go to the cloth the panel shows. That is the
  object's own one, and with none, the garments whose pins are in its pin group. They are lost with
  a linked mesh, and where several objects use the garment's mesh with other settings each, which
  the export warns about. A join made with an earlier version of the add-on has lost them too. Once
  an export without a donor has written over the file, a garment joined back to its body gets the
  settings that the body still has, and the export warns about that.
- A mesh can have up to 8 cloths, each with its own settings and pin group. A joined garment with
  other settings becomes one at the first export after the join, and *Show* then picks the cloth
  whose settings the panel has. A garment that a face joins to another, or that is one too many, is
  written with the settings of the cloth it is in, and the export warns about it.
- A cloth made in Blender can be joined with an imported garment. A joined part with no pin stays
  rigid, unless a face or a merged vertex connects it to the imported cloth, which the export warns
  about. Two cloths made in Blender stay two when joined, each with its own settings and pins,
  unless their settings are the same, a face connects them, or the mesh has 8 cloths already. The
  export warns about the last two.
- A join keeps what the *Cloth* box of each garment said. One with its box off is written rigid on
  a mesh with it on, and one with its box on is simulated on a mesh with it off, whose box the
  export then ticks. Clicking the box after the join counts for every garment on the mesh. A garment
  that has pins and whose box you never ticked is written rigid, and the export warns about it. It
  warns too about pinned vertices that you add in Edit Mode, until you untick the box and tick it
  again.
- Faces that the file draws rigidly stay rigid when you pin a vertex on them. To have them move,
  separate them from the cloth into an object of their own. To join them to the body again as
  cloth, untick their object's *Cloth* box and tick it first.

### Bone sets

*Add > VTMB > Bone set...* puts a skeleton into the scene, or merges one onto the armature
already there. Merging is by bone name and applying twice adds nothing, so `human-core`,
`human-hands` and `human-hair` can be combined, and `wing-pair` goes on either `human-core` or
`quadruped`. *Add > VTMB > Bones from a .mdl...* does the same with the bones of a model file.

The two `anims-human-*` templates carry no bones, only the chain of included models a character
reads its animations through. The engine matches those **by bone name, ignoring case**, so a
generated skeleton with the right names plays the game's own animations at its own limb lengths.
A bone you rename no longer gets them.

A template is a small `.json` file under `templates/` holding bone names, hierarchy and the name
of a proportion generator. None of them has a coordinate copied out of a shipped model. To add
your own, put a file in that directory.

## Requirements

Blender, and a Bloodlines installation to read content from. Development and testing has
been done on Blender 5.2 against GOG + Unofficial Patch; `bl_info` claims a lower minimum
than has actually been exercised, so older versions may load and then fail rather than
refuse cleanly.

## Setup

Put this directory under `scripts/addons/` as described above, enable **VTMB Model (MDL v2531)**
in *Edit > Preferences > Add-ons*, and check the fields in its preferences:

- **Game root**: the directory holding `Vampire/` and the mod directories. Set this one.
- **Mod dirs**: the directories to search, separated by semicolons. The default is
  `Unofficial_Patch;Vampire`. The first one listed wins, and within each directory loose files
  win over packed ones.
- **Extracted content**: optional, a directory with `models/` and `materials/` that is searched
  last.

## Limits

### Of the game and the format

- 20 000 vertices per model. The renderer draws nothing for a model with more. A vertex on a UV
  seam or a hard edge is written once per UV or normal, so the count in the file is higher than
  the one Blender shows. The export asks what to do with a model past the limit.
- 350 bones per model.
- Four bone weights per vertex. The heaviest four are kept.
- One UV map per mesh.
- Textures with sides that are powers of two.
- A collision solid is made of convex pieces, one for each loose part of the hull. A piece with a
  dent in it can't be written, and the export offers to fill the dent. A prop uses only its first
  solid.
- Hitboxes have no rotation. Eyeballs and cloth spheres and capsules have a single radius.
- 15 cloth capsules and 16 cloth spheres drawn at once.
- 20 knockbacks per sequence, and blend grids of up to 16 by 16.
- Names in Latin letters.

About a third of the game's models use a compact vertex layout with no room for bone weights. When
the vertex count of such a mesh changes, it is written in the full layout, which has weights.

### Of the addon

- **Only the most detailed LOD is read and written.** Every export cuts the `.vtx` files to it, so
  the model draws its full mesh at every distance. The lower LODs and the shadow LOD are lost.
- Modifiers other than Armature are not applied. Apply them before the export.
- The scale of the armature object is not written. Apply it first.
- Each action is written as it is keyed. NLA strip settings such as repeat, reverse and trim are
  ignored.
- Procedural bones, IK chains and bone controllers can't be edited. An export onto an existing
  file carries them over.
- Pose parameters can't be added. A sequence can use any the model has.
- Auto-layers, transition nodes, melee ranges, knockbacks and hit volumes of a sequence are shown
  and written, but have no buttons to edit them.
- A bump map has no visible effect on cloth made with the addon.
- When exporting onto an existing file, a bone can't become the child of a bone that comes later
  in that file's bone order. The export asks, and the bone keeps its old parent.

### Not tested in the game yet

Models from both exports have been loaded in the game, with new animations, collision, and
ragdolls. These are written, but nobody has seen them work there yet:

- new or edited flexes, that is shape keys moving a face
- `.tth`/`.ttz` textures written by the export
- animation events added in Blender
- cloth capsules and spheres added in Blender, and cloth edited after it was made. A capsule with
  its ends on two different bones occurs in no shipped model, and the export warns about it.
- a ragdoll left in several pieces, by a deleted hull for example, that the export joined into one
- a new set of triangles on a mesh that the file splits over several strip groups

It is also unknown which hitbox set the game picks when a model has several.

## Licence

See [`COPYING`](COPYING).

## Credits

`mstudiobonecontroller_t` corrected to 24 bytes, and the phoneme filter defaulted, by
João Amaro Lagedo ([#2](https://github.com/twiglard/io_scene_vtmb_mdl/pull/2)).

Bloodlines is Troika Games' and Activision's. This project is not affiliated with either,
and redistributes nothing of theirs.

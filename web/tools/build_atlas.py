"""Build the web anatomy atlas (GLB + metadata) from BodyParts3D STL meshes.

BodyParts3D, (c) The Database Center for Life Science, licensed under CC BY-SA 2.1 Japan.
Source mirror: https://github.com/Kevin-Mattheus-Moerman/BodyParts3D

    python web/tools/build_atlas.py --stl-dir <BodyParts3D>/assets/BodyParts3D_data/stl \
        --selection selected.json --out web/assets

Each structure is decimated (quadric edge collapse) to a face budget proportional to the
square root of its surface area, assigned to a body region, and written as a named node in
one GLB. Then compress and embed for the browser (any static host can serve a .json):

    gltf-transform copy web/assets/atlas_raw.glb /tmp/atlas.gltf
    gltf-transform meshopt /tmp/atlas.gltf /tmp/c/atlas.gltf
    python web/tools/build_atlas.py --embed /tmp/c/atlas.gltf --out web/assets   # -> atlas_gltf.json
"""
import argparse
import json
import os
import re

import fast_simplification
import numpy as np
import trimesh

R = {  # region rules: first match wins (order matters)
    "column": [r"vertebra", r"\batlas\b", r"\baxis\b", r"sacrum", r"intervertebral"],
    "back": [r"iliocostalis", r"longissimus", r"spinalis", r"semispinalis", r"multifidus", r"rotator",
             r"interspinales", r"intertransvers", r"levatores costarum", r"splenius", r"trapezius",
             r"latissimus", r"rhomboid", r"serratus posterior", r"levator scapulae",
             r"rectus capitis posterior", r"obliquus capitis"],
    "head": [r"frontal bone", r"occipital bone", r"sphenoid", r"temporal bone", r"ethmoid", r"mandible",
             r"hyoid", r"parietal bone", r"zygomatic", r"lacrimal", r"nasal bone", r"maxilla", r"palatine",
             r"nasal concha", r"vomer", r"frontalis", r"occipitalis", r"temporoparietalis", r"orbicularis",
             r"corrugator", r"levator labii", r"zygomaticus", r"depressor", r"levator anguli", r"mentalis",
             r"buccinator", r"risorius", r"masseter", r"temporalis", r"pterygoid", r"nasalis", r"procerus",
             r"digastric", r"mylohyoid", r"geniohyoid", r"stylohyoid", r"sternohyoid", r"omohyoid",
             r"sternothyroid", r"thyrohyoid", r"scalenus", r"sternocleidomastoid", r"platysma",
             r"longus colli", r"longus capitis", r"rectus capitis"],
    "thorax": [r"\brib\b", r"costal cartilage", r"manubrium", r"body of sternum", r"xiphoid", r"intercostal",
               r"transversus thoracis", r"pectoralis", r"serratus anterior", r"subclavius", r"diaphragm"],
    "abdomen": [r"oblique$", r"external oblique", r"internal oblique", r"transversus abdominis",
                r"rectus abdominis", r"pyramidalis", r"quadratus lumborum", r"psoas", r"iliacus"],
    "pelvis": [r"hip bone", r"pubococcygeus", r"puborectalis", r"iliococcygeus", r"coccygeus", r"anal sphincter",
               r"obturator", r"gemellus", r"piriformis", r"quadratus femoris", r"gluteus"],
    "upper": [r"clavicle", r"scapula", r"humerus", r"radius", r"\bulna\b", r"scaphoid", r"lunate", r"triquetral",
              r"pisiform", r"trapezium", r"trapezoid", r"capitate", r"hamate", r"metacarpal", r"finger", r"thumb",
              r"deltoid", r"spinatus", r"teres", r"subscapularis", r"coracobrachialis", r"brachi", r"anconeus",
              r"carpi", r"pronator", r"supinator", r"palmaris", r"pollicis", r"indicis", r"of right hand",
              r"of left hand", r"digitorum superficialis", r"digitorum profundus", r"extensor digitorum$",
              r"extensor digiti minimi"],
    "lower": [r"femur", r"tibia", r"fibula", r"patella", r"talus", r"calcaneus", r"navicular", r"cuneiform",
              r"cuboid", r"metatarsal", r"toe", r"sesamoid", r"sartorius", r"semitendinosus", r"semimembranosus",
              r"tensor fasciae", r"pectineus", r"adductor (brevis|longus|magnus|minimus)", r"gracilis", r"vastus",
              r"rectus femoris", r"biceps femoris", r"tibialis", r"fibularis", r"hallucis", r"soleus",
              r"plantaris", r"popliteus", r"gastrocnemius", r"of right foot", r"of left foot",
              r"extensor digitorum (longus|brevis)", r"flexor digitorum (longus|brevis)", r"flexor accessorius"],
}

# Short original study notes, matched by keyword (first match wins).
NOTES = [
    (r"\batlas\b", "C1. A ring of bone with no vertebral body that carries the skull; nodding movements happen at the atlanto-occipital joint."),
    (r"\baxis\b", "C2. Its odontoid process (dens) projects up into the atlas and is the pivot for most head rotation."),
    (r"cervical vertebra", "Cervical vertebra: small body, bifid spinous process and foramina transversaria that carry the vertebral arteries."),
    (r"thoracic vertebra", "Thoracic vertebra: heart-shaped body with costal facets for the ribs and a long, downward-sloping spinous process."),
    (r"lumbar vertebra", "Lumbar vertebra: large, kidney-shaped body built to carry body weight; the commonest level for disc herniation is L4–L5 / L5–S1."),
    (r"sacrum", "Five fused vertebrae forming the back of the pelvis; articulates with the hip bones at the sacroiliac joints."),
    (r"intervertebral", "Fibrocartilage disc (annulus fibrosus around a gel-like nucleus pulposus) that absorbs load between vertebral bodies."),
    (r"iliocostalis|longissimus|spinalis thoracis|spinalis cervicis", "Part of the erector spinae group: extends the vertebral column and bends it to the same side."),
    (r"semispinalis|multifidus|rotator", "Transversospinalis group: short, deep muscles that stabilise individual spinal segments and rotate the spine."),
    (r"interspinales|intertransvers", "Minor deep back muscles between adjacent spinous or transverse processes; mainly provide proprioceptive feedback."),
    (r"splenius", "Superficial deep-back muscle of the neck; extends and rotates the head and neck."),
    (r"trapezius", "Large superficial back muscle (accessory nerve, CN XI); elevates, retracts and rotates the scapula."),
    (r"latissimus", "Broad back muscle (thoracodorsal nerve); extends, adducts and medially rotates the arm."),
    (r"rhomboid", "Retracts and elevates the scapula, holding it against the thoracic wall (dorsal scapular nerve)."),
    (r"levator scapulae", "Elevates the scapula and tilts its glenoid cavity downward."),
    (r"serratus posterior", "Thin respiratory muscle of the intermediate back layer, attaching to the ribs."),
    (r"longus colli|longus capitis|rectus capitis anterior|rectus capitis lateralis", "Prevertebral neck muscle that flexes the head and neck."),
    (r"rectus capitis posterior|obliquus capitis", "Suboccipital muscle: fine control of head extension and rotation; borders the suboccipital triangle."),
    (r"levatores costarum", "Small muscles that elevate the ribs, assisting inspiration."),
    (r"\brib\b", "Rib: ribs 1–7 are true ribs (joined to the sternum directly), 8–10 false ribs, 11–12 floating ribs."),
    (r"costal cartilage", "Hyaline cartilage joining a rib to the sternum; gives the thoracic cage its elasticity for breathing."),
    (r"manubrium|body of sternum|xiphoid", "Part of the sternum. The manubriosternal joint (sternal angle) marks the level of the 2nd rib, a key clinical landmark."),
    (r"intercostal", "Intercostal muscles fill the rib spaces and move the ribs during breathing."),
    (r"diaphragm", "Main muscle of inspiration (phrenic nerve, C3–C5); separates the thoracic and abdominal cavities."),
    (r"pectoralis major", "Adducts and medially rotates the arm; the clavicular head also flexes it."),
    (r"pectoralis minor", "Stabilises the scapula by pulling it forward and down against the thorax."),
    (r"serratus anterior", "Protracts the scapula and holds it to the chest wall; paralysis causes a 'winged scapula' (long thoracic nerve)."),
    (r"rectus abdominis", "Flexes the trunk; its tendinous intersections create the 'six-pack' appearance."),
    (r"oblique|transversus abdominis", "Layer of the anterolateral abdominal wall; flexes and rotates the trunk and raises intra-abdominal pressure."),
    (r"quadratus lumborum", "Lateral flexor of the lumbar spine; fixes the 12th rib during inspiration."),
    (r"psoas|iliacus", "Iliopsoas: the strongest hip flexor; psoas arises directly from the lumbar vertebrae."),
    (r"hip bone", "Ilium, ischium and pubis fused at the acetabulum, the socket of the hip joint."),
    (r"gluteus maximus", "Powerful hip extensor used when climbing or rising from sitting (inferior gluteal nerve)."),
    (r"gluteus medius|gluteus minimus", "Hip abductors that keep the pelvis level when walking; weakness gives a Trendelenburg gait."),
    (r"piriformis|gemellus|obturator|quadratus femoris", "Deep lateral rotator of the hip."),
    (r"pubococcygeus|puborectalis|iliococcygeus|coccygeus", "Pelvic floor (levator ani) muscle supporting the pelvic organs."),
    (r"clavicle", "S-shaped strut between sternum and scapula; the most commonly fractured bone in the body."),
    (r"scapula", "Shoulder blade; its glenoid cavity forms the socket of the shoulder joint."),
    (r"supraspinatus|infraspinatus|teres minor|subscapularis", "Rotator cuff muscle (SITS) stabilising the humeral head in the glenoid."),
    (r"deltoid", "Main abductor of the arm beyond the first 15° (axillary nerve)."),
    (r"biceps brachii", "Flexes the elbow and is the strongest supinator of the forearm."),
    (r"triceps", "Main extensor of the elbow (radial nerve)."),
    (r"humerus", "Bone of the arm; the radial nerve runs in a groove along its shaft."),
    (r"\bradius\b|\bulna\b", "Forearm bone; radius and ulna rotate around each other during pronation and supination."),
    (r"scaphoid|lunate|triquetral|pisiform|trapezium|trapezoid|capitate|hamate", "Carpal bone of the wrist. The scaphoid is the most frequently fractured carpal bone."),
    (r"\bfemur\b", "Longest and strongest bone in the body; its neck is a common fracture site in older adults."),
    (r"patella", "Largest sesamoid bone, embedded in the quadriceps tendon; improves the leverage of knee extension."),
    (r"\btibia\b", "Main weight-bearing bone of the leg."),
    (r"\bfibula\b", "Slender lateral leg bone; mainly a site of muscle attachment and part of the ankle joint."),
    (r"rectus femoris|vastus", "Quadriceps femoris: extends the knee (femoral nerve)."),
    (r"biceps femoris|semitendinosus|semimembranosus", "Hamstring: extends the hip and flexes the knee (sciatic nerve)."),
    (r"gastrocnemius|soleus", "Calf muscle (triceps surae); plantarflexes the foot via the calcaneal (Achilles) tendon."),
    (r"tibialis anterior", "Dorsiflexes and inverts the foot (deep fibular nerve); weakness causes foot drop."),
    (r"tibialis posterior", "Main inverter of the foot; supports the medial longitudinal arch."),
    (r"fibularis", "Fibular (peroneal) muscle: everts the foot."),
    (r"sartorius", "Longest muscle in the body; flexes, abducts and laterally rotates the hip (the 'tailor's' position)."),
    (r"tensor fasciae", "Tenses the iliotibial band and helps stabilise the hip and knee."),
    (r"brachialis", "The main flexor of the elbow, whatever the position of the forearm."),
    (r"brachioradialis", "Flexes the elbow, strongest with the forearm mid-way between pronation and supination."),
    (r"flexor carpi|flexor digitorum superficialis|flexor digitorum profundus|palmaris|pronator", "Anterior forearm muscle: flexes the wrist or fingers, or pronates the forearm (mostly median nerve)."),
    (r"extensor carpi|extensor digitorum$|extensor digiti minimi|extensor indicis|supinator|pollicis longus|pollicis brevis$", "Posterior forearm muscle: extends the wrist or digits, or supinates (radial nerve)."),
    (r"adductor|gracilis|pectineus", "Medial thigh muscle that adducts the hip."),
    (r"talus|calcaneus|navicular|cuneiform|cuboid", "Tarsal bone of the foot. The talus transmits body weight from the tibia to the foot."),
    (r"phalanx|metacarpal|metatarsal", "Long bone of the hand or foot skeleton."),
    (r"masseter|temporalis|pterygoid", "Muscle of mastication (mandibular nerve, CN V3)."),
    (r"sternocleidomastoid", "Turns the head to the opposite side and flexes the neck; divides the neck into anterior and posterior triangles."),
    (r"scalenus", "Scalene muscle: flexes the neck and raises the first two ribs; the brachial plexus passes between the anterior and middle scalenes."),
    (r"hyoid|digastric", "Supra- or infrahyoid structure moving the hyoid bone and larynx during swallowing and speech."),
    (r"mandible", "The only movable bone of the skull; forms the temporomandibular joint."),
    (r"bone$|ethmoid|vomer|maxilla|concha", "Bone of the skull."),
    (r"orbicularis|zygomaticus|levator|depressor|risorius|buccinator|mentalis|nasalis|procerus|corrugator|frontalis|occipitalis", "Muscle of facial expression (facial nerve, CN VII)."),
]

REGION_LABELS = {"column": "Vertebral column", "back": "Back muscles", "head": "Head & neck", "thorax": "Thorax",
                 "abdomen": "Abdomen", "pelvis": "Pelvis & hip", "upper": "Upper limb", "lower": "Lower limb"}


def region_of(name: str):
    n = name.lower()
    for reg, pats in R.items():
        if any(re.search(p, n) for p in pats):
            return reg
    return None


def note_of(name: str) -> str:
    n = name.lower()
    for pat, txt in NOTES:
        if re.search(pat, n):
            return txt
    return ""


FALLBACK = {"upper": "Muscle of the upper limb.", "lower": "Muscle of the lower limb.", "head": "Structure of the head and neck.",
            "thorax": "Structure of the thoracic wall.", "abdomen": "Muscle of the abdominal wall.",
            "pelvis": "Structure of the pelvis and hip.", "back": "Muscle of the back.", "column": "Part of the vertebral column."}


def side_of(name: str) -> str:
    n = f" {name.lower()} "
    return "right" if " right " in n else ("left" if " left " in n else "midline")


def pretty(name: str) -> str:
    n = re.sub(r",\s*nsn", "", name)
    n = n.replace("set of ", "")
    return n[0].upper() + n[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stl-dir")
    ap.add_argument("--selection")
    ap.add_argument("--embed", help="meshopt .gltf to embed into atlas_gltf.json")
    ap.add_argument("--out", default="web/assets")
    ap.add_argument("--face-scale", type=float, default=7.0, help="faces per sqrt(mm^2) of area")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.embed:
        import base64
        g = json.load(open(args.embed))
        for b in g["buffers"]:
            if "uri" in b:
                raw = open(os.path.join(os.path.dirname(args.embed), b["uri"]), "rb").read()
                b["uri"] = "data:application/octet-stream;base64," + base64.b64encode(raw).decode()
        json.dump(g, open(os.path.join(args.out, "atlas_gltf.json"), "w"), separators=(",", ":"))
        return

    sel = json.load(open(args.selection))
    scene = trimesh.Scene()
    meta, unassigned, total = [], [], 0
    rot = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])  # BodyParts3D Z-up -> glTF Y-up
    for fname, name, kind in sel:
        reg = region_of(name)
        if reg is None:
            unassigned.append(name)
            continue
        m = trimesh.load(os.path.join(args.stl_dir, fname), force="mesh")
        m.merge_vertices()
        target = int(np.clip(args.face_scale * np.sqrt(m.area), 900, 6000 if kind == "bone" else 4000))
        if len(m.faces) > target:
            v, f = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32),
                                                target_reduction=1 - target / len(m.faces))
            m = trimesh.Trimesh(v, f, process=True)
            # drop sliver faces that bridge distant parts of the surface (decimation artefacts)
            el = np.linalg.norm(m.vertices[m.faces] - m.vertices[np.roll(m.faces, 1, axis=1)], axis=2).max(1)
            keep = el < max(12 * np.median(el), 1e-9)
            if (~keep).any():
                m.update_faces(keep)
                m.remove_unreferenced_vertices()
        m.apply_transform(rot)
        m.apply_scale(0.001)  # mm -> m
        m.fix_normals()
        node = fname[:-4]
        scene.add_geometry(m, node_name=node, geom_name=node)
        total += len(m.faces)
        c = m.bounds.mean(0)
        meta.append({"id": node, "name": pretty(name), "kind": kind, "region": reg, "side": side_of(name),
                     "note": note_of(name) or FALLBACK[reg], "center": [round(float(x), 4) for x in c]})
    out_glb = os.path.join(args.out, "atlas_raw.glb")
    scene.export(out_glb)
    json.dump({"regions": REGION_LABELS, "structures": meta,
               "credit": "BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 Japan"},
              open(os.path.join(args.out, "atlas.json"), "w"), indent=0)
    print(f"{len(meta)} structures, {total} faces -> {out_glb}; unassigned: {unassigned}")


if __name__ == "__main__":
    main()

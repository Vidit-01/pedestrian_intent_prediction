"""Own minimal parsers for PIE / JAAD annotations (XML only, no dataset code is executed)."""
import os, pickle, glob, sys
import xml.etree.ElementTree as ET
import numpy as np

ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"
PIE_ROOT = os.path.join(ROOT, "data_pie", "repo", "annotations")
JAAD_ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Siddhesh\data\JAAD"
WORK = os.path.join(ROOT, "work")
OCC = {"none": 0, "part": 1, "full": 2}
PIE_CROSS = {"not-crossing": 0, "crossing": 1, "crossing-irrelevant": -1}
PIE_ACT = {"standing": 0, "walking": 1}


def parse_pie():
    tracks = []
    for annt in sorted(glob.glob(os.path.join(PIE_ROOT, "annotations", "set*", "video_*_annt.xml"))):
        sid = os.path.basename(os.path.dirname(annt)); vid = os.path.basename(annt).split("_annt")[0]
        tree = ET.parse(annt)
        nfr = int(tree.find("./meta/task/size").text)
        W = int(tree.find("./meta/task/original_size/width").text); H = int(tree.find("./meta/task/original_size/height").text)
        # ego
        veh = os.path.join(PIE_ROOT, "annotations_vehicle", sid, vid + "_obd.xml")
        spd = np.full(nfr + 1, np.nan, dtype=np.float32); obd = np.full(nfr + 1, np.nan, dtype=np.float32)
        for f in ET.parse(veh).getroot().findall("frame"):
            i = int(f.get("id"))
            if i <= nfr:
                spd[i] = float(f.get("GPS_speed")); obd[i] = float(f.get("OBD_speed"))
        # attrs
        att = {}
        for p in ET.parse(os.path.join(PIE_ROOT, "annotations_attributes", sid, vid + "_attributes.xml")).getroot().findall("pedestrian"):
            att[p.get("id")] = dict(crossing=int(p.get("crossing")), crossing_point=int(p.get("crossing_point")),
                                    critical_point=int(p.get("critical_point")), exp_start=int(p.get("exp_start_point")),
                                    intention=float(p.get("intention_prob")))
        for t in tree.findall("./track"):
            if t.get("label") != "pedestrian":
                continue
            boxes = t.findall("./box")
            pid = boxes[0].find("./attribute[@name='id']").text
            fr, bb, oc, ac, cr = [], [], [], [], []
            for b in boxes:
                if int(b.get("outside")) == 1:
                    continue
                fr.append(int(b.get("frame"))); bb.append([float(b.get("xtl")), float(b.get("ytl")), float(b.get("xbr")), float(b.get("ybr"))])
                oc.append(OCC[b.find("./attribute[@name='occlusion']").text])
                ac.append(PIE_ACT[b.find("./attribute[@name='action']").text]); cr.append(PIE_CROSS[b.find("./attribute[@name='cross']").text])
            if not fr:
                continue
            a = att[pid]
            tracks.append(dict(ds="pie", set=sid, video=vid, pid=pid, frames=np.array(fr), bbox=np.array(bb, np.float32), occ=np.array(oc),
                               action=np.array(ac), cross_f=np.array(cr), W=W, H=H, nframes=nfr, speed=spd, obd=obd, **a))
    return tracks


JAAD_VEH = {"stopped": 0, "moving_slow": 1, "moving_fast": 2, "decelerating": 3, "accelerating": 4}


def parse_jaad():
    tracks = []
    for annt in sorted(glob.glob(os.path.join(JAAD_ROOT, "annotations", "video_*.xml"))):
        vid = os.path.basename(annt)[:-4]
        tree = ET.parse(annt)
        nfr = int(tree.find("./meta/task/size").text)
        W = int(tree.find("./meta/task/original_size/width").text); H = int(tree.find("./meta/task/original_size/height").text)
        att = {}
        pa = os.path.join(JAAD_ROOT, "annotations_attributes", vid + "_attributes.xml")
        for p in ET.parse(pa).getroot().findall("pedestrian"):
            att[p.get("id")] = dict(crossing=int(p.get("crossing")), crossing_point=int(p.get("crossing_point")))
        veh = np.full(nfr + 1, -1, dtype=np.int8)
        for f in ET.parse(os.path.join(JAAD_ROOT, "annotations_vehicle", vid + "_vehicle.xml")).getroot().findall("frame"):
            i = int(f.get("id"))
            if i <= nfr:
                veh[i] = JAAD_VEH.get(f.get("action"), -1)
        for t in tree.findall("./track"):
            boxes = t.findall("./box")
            if not boxes:
                continue
            pid = boxes[0].find("./attribute[@name='id']").text
            old = boxes[0].find("./attribute[@name='old_id']").text
            if "p" in pid and "pedestrian" not in old:   # jaad_data skips 'people' groups (id contains 'p')
                continue
            if t.get("label") == "people":
                continue
            fr, bb, oc, cr = [], [], [], []
            for b in boxes:
                fr.append(int(b.get("frame"))); bb.append([float(b.get("xtl")), float(b.get("ytl")), float(b.get("xbr")), float(b.get("ybr"))])
                oc.append(OCC[b.find("./attribute[@name='occlusion']").text])
                c = b.find("./attribute[@name='cross']")
                cr.append({"not-crossing": 0, "crossing": 1, "irrelevant": -1}.get(c.text, 0) if c is not None else -9)
            beh = "b" in pid
            a = att.get(pid, dict(crossing=-9, crossing_point=-1))
            tracks.append(dict(ds="jaad", set="", video=vid, pid=pid, beh=beh, frames=np.array(fr), bbox=np.array(bb, np.float32), occ=np.array(oc),
                               cross_f=np.array(cr), W=W, H=H, nframes=nfr, veh=veh, **a))
    return tracks


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    pie = parse_pie(); print("PIE tracks", len(pie))
    jaad = parse_jaad(); print("JAAD tracks", len(jaad))
    pickle.dump(dict(pie=pie, jaad=jaad), open(os.path.join(WORK, "tracks.pkl"), "wb"))

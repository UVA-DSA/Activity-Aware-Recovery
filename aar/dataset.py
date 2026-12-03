"""COMPASS dV data pipeline (Peg-Transfer and Suturing).

Loads kinematics (K11 per arm), MP transcripts, gesture labels, builds
per-frame delta command packets, LOSO splits and per-axis normalization
maxima used by the adaptive switching timer.

The active task is selected by the AAR_TASK environment variable
("Peg_Transfer", the default, or "Suturing"). Everything downstream reads
MP_CLASSES / N_CLASSES / DATA_ROOT / the *_DIR path helpers from here, so a
task switch needs no changes anywhere else.
"""
import os
import glob
import numpy as np
import pandas as pd

from . import quat

_HERE = os.path.dirname(__file__)
_ROOT = os.path.join(_HERE, "..")

TASK = os.environ.get("AAR_TASK", "Peg_Transfer")

FS = 30.0            # sampling rate (Hz)
DT = 1.0 / FS


# --------------------------------------------------------------------------
# Task registry
# --------------------------------------------------------------------------
# mp_classes    : the task's MP vocabulary, in workflow order. Raw COMPASS
#                 labels are canonicalized (L/R -> Grasper, Fabric/Tissue ->
#                 Tissue); anything outside this list becomes idle/other.
# cycle_start /
# cycle_end     : gesture labels delimiting one repeating task cycle (a peg
#                 transfer / a suture stitch). A new cycle opens at the first
#                 cycle_start gesture seen after any cycle_end gesture.
# expertise_off : subject-id offset from the DESK/JIGSAWS numbering used in
#                 subject_expertise.txt to this task's COMPASS numbering.
# views         : video filename suffixes, preferred view first.
TASKS = {
    "Peg_Transfer": dict(
        data_root=os.path.join(_ROOT, "external", "COMPASS", "Datasets", "dV",
                               "Peg_Transfer"),
        mp_classes=[
            "Touch(Grasper, Peg)",
            "Grasp(Grasper, Peg)",
            "Untouch(Peg, Pole)",
            "Touch(Peg, Pole)",
            "Release(Grasper, Peg)",
            "Untouch(Grasper, Peg)",
        ],
        cycle_start="S1",
        cycle_end=None,          # every S1 opens a transfer
        cycle_name="transfer",
        # MPs whose defining action is the gripper aperture itself
        grip_mps=["Grasp(Grasper, Peg)", "Release(Grasper, Peg)"],
        expertise_off=1,
        views=("right", "left"),
        has_success=True,
    ),
    "Suturing": dict(
        data_root=os.path.join(_ROOT, "Suturing"),
        # The 10 classes with adequate support (>= 50 segments, >= 1% of
        # frames); together 95.3% of all labelled frames. The four remaining
        # COMPASS suturing labels are rare (Untouch(Grasper, Tissue) 37 segs,
        # Grasp/Release(Grasper, Thread) 19 each, Untouch(Needle, Tissue) 11)
        # and fold into idle/other, as COMPASS's own Idle frames do.
        mp_classes=[
            "Touch(Grasper, Needle)",
            "Grasp(Grasper, Needle)",
            "Untouch(Grasper, Needle)",
            "Release(Grasper, Needle)",
            "Touch(Needle, Tissue)",
            "Push(Needle, Tissue)",
            "Pull(Grasper, Needle)",
            "Touch(Grasper, Tissue)",
            "Touch(Grasper, Thread)",
            "Untouch(Grasper, Thread)",
        ],
        # one stitch = position needle (G2) through pull/transfer
        # (G6 pull suture, G4 hand needle over, G11 drop suture)
        cycle_start="G2",
        cycle_end={"G4", "G6", "G11"},
        cycle_name="stitch",
        grip_mps=["Grasp(Grasper, Needle)", "Release(Grasper, Needle)"],
        expertise_off=0,         # COMPASS Suturing keeps JIGSAWS S02..S09
        views=("Right", "right", "Left", "left"),
        has_success=False,       # COMPASS suturing gestures carry no flag
    ),
}

if TASK not in TASKS:
    raise ValueError(f"unknown AAR_TASK {TASK!r}; expected one of {list(TASKS)}")

_CFG = TASKS[TASK]

DATA_ROOT = _CFG["data_root"]
if not os.path.isdir(DATA_ROOT):        # fall back to the other copy
    alt = (os.path.join(_ROOT, TASK) if "COMPASS" in DATA_ROOT else
           os.path.join(_ROOT, "external", "COMPASS", "Datasets", "dV", TASK))
    if os.path.isdir(alt):
        DATA_ROOT = alt

MP_CLASSES = list(_CFG["mp_classes"])
MP_TO_IDX = {m: i for i, m in enumerate(MP_CLASSES)}
IDLE_IDX = len(MP_CLASSES)          # index for idle/uncovered frames
N_CLASSES = len(MP_CLASSES) + 1
CYCLE_NAME = _CFG["cycle_name"]
VIEWS = _CFG["views"]
GRIP_MPS = _CFG["grip_mps"]            # gripper-critical MP classes


# --------------------------------------------------------------------------
# Task-namespaced cache locations
# --------------------------------------------------------------------------
# Peg-Transfer uses the unsuffixed paths; other tasks get their own namespace.
SUFFIX = "" if TASK == "Peg_Transfer" else "_" + TASK.lower()


def _p(*parts):
    return os.path.normpath(os.path.join(_ROOT, *parts))


CACHE_DIR = _p("cache")
VIDEO_FEATS_DIR = _p("cache", "video_feats" + SUFFIX)
VIDEO_FEATS_DINO_DIR = _p("cache", "video_feats_dinov2" + SUFFIX)
MASKS_DIR = _p("cache", "masks64" + SUFFIX)
LOSS_MODELS = _p("cache", "loss_models_final.json")  # network model: task-free


def _n_folds():
    """LOSO fold count = number of distinct trial indices in the dataset."""
    pat = os.path.join(DATA_ROOT, "kinematics", "*.csv")
    return len({os.path.basename(f)[:-4].split("_")[-1] for f in glob.glob(pat)})


N_FOLDS = _n_folds()


ARM_COLS = {
    "L": dict(pos=["PSML_position_x", "PSML_position_y", "PSML_position_z"],
              vel=["PSML_velocity_x", "PSML_velocity_y", "PSML_velocity_z"],
              ori=["PSML_orientation_x", "PSML_orientation_y",
                   "PSML_orientation_z", "PSML_orientation_w"],
              grip=["PSML_gripper_angle"]),
    "R": dict(pos=["PSMR_position_x", "PSMR_position_y", "PSMR_position_z"],
              vel=["PSMR_velocity_x", "PSMR_velocity_y", "PSMR_velocity_z"],
              ori=["PSMR_orientation_x", "PSMR_orientation_y",
                   "PSMR_orientation_z", "PSMR_orientation_w"],
              grip=["PSMR_gripper_angle"]),
}

# raw-argument aliases used when canonicalizing labels
_OBJ_ALIAS = {"Ball/Block/Sleeve": "Peg", "Fabric/Tissue": "Tissue"}


def map_mp_label(raw):
    """Map a raw COMPASS MP string to (class_name, arm_hint) or None.

    Canonicalization is task-independent: the acting tool L/R becomes the
    generic "Grasper", object aliases are normalized, and a label outside the
    active task's MP_CLASSES is treated as idle/other.
    """
    raw = raw.strip()
    if not raw or raw.startswith("Idle"):
        return None
    # combined labels like "Grasp(L, ...) Release(R, ...)": take the first
    if ") " in raw:
        raw = raw.split(") ")[0] + ")"
    if "(" not in raw or ")" not in raw:
        return None
    verb = raw.split("(")[0]
    args = [s.strip() for s in raw[raw.index("(") + 1:raw.rindex(")")].split(",")]
    if len(args) < 2:
        return None
    arm = args[0] if args[0] in ("L", "R") else None
    a0 = "Grasper" if arm else _OBJ_ALIAS.get(args[0], args[0])
    a1 = _OBJ_ALIAS.get(args[1], args[1])
    name = f"{verb}({a0}, {a1})"
    if name not in MP_TO_IDX:
        return None
    return name, arm


class Trial:
    """One trial with kinematics, packets, and labels."""

    def __init__(self, subject, trial, kin, mp_segments, gestures,
                 arm_segments=None):
        self.subject = subject          # e.g. "S01"
        self.trial = trial              # e.g. "T01"
        self.name = f"{subject}_{trial}"
        self.kin = kin                  # dict per arm: pos (n,3), ori (n,4), grip (n,), vel (n,3)
        self.n = len(kin["L"]["pos"])
        self.mp_segments = mp_segments  # list of dicts: start, stop, mp, mp_idx, arm
        self.gestures = gestures        # list of dicts: start, stop, gesture, success
        # per-arm MP chains from the COMPASS motion_primitives_L / _R
        # transcripts (the baseline transcript above names ONE acting arm
        # per MP; these give each arm its own sequence, used by the
        # bimanual recovery horizon)
        self.arm_segments = arm_segments or {"L": [], "R": []}
        self.frame_mp = self._frame_labels()
        self.commands = self._build_commands()

    def _frame_labels(self):
        lab = np.full(self.n, IDLE_IDX, dtype=int)
        for seg in self.mp_segments:
            lab[seg["start"]:seg["stop"] + 1] = seg["mp_idx"]
        return lab

    def _build_commands(self):
        """Per-frame delta commands u_s = (dp3, dq4, dg1) per arm -> (n-1, 16)."""
        cmds = {}
        for arm in ("L", "R"):
            p = self.kin[arm]["pos"]
            q = self.kin[arm]["ori"]
            g = self.kin[arm]["grip"]
            dp = np.diff(p, axis=0)
            dq = quat.delta(q[1:], q[:-1])
            dg = np.diff(g)[:, None]
            cmds[arm] = np.concatenate([dp, dq, dg], axis=1)  # (n-1, 8)
        return np.concatenate([cmds["L"], cmds["R"]], axis=1)  # (n-1, 16)

    def k11(self, arm):
        k = self.kin[arm]
        return np.concatenate([k["pos"], k["ori"], k["grip"][:, None], k["vel"]], axis=1)

    def k22(self):
        return np.concatenate([self.k11("L"), self.k11("R")], axis=1)

    def transfers(self):
        """Group MP segments into task cycles (peg transfers / suture stitches).

        A cycle opens at the first cycle_start gesture seen after any
        cycle_end gesture (for Peg-Transfer cycle_end is None, so every S1
        opens one). Returns a list of cycles, each a list of mp_segment dicts.
        """
        start_lab, end_labs = _CFG["cycle_start"], _CFG["cycle_end"]
        bounds, armed = [], True
        for g in self.gestures:
            if g["gesture"] == start_lab and armed:
                bounds.append(g["start"])
                armed = end_labs is None
            if end_labs and g["gesture"] in end_labs:
                armed = True
        bounds.append(self.n)
        out = []
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            segs = [s for s in self.mp_segments if b0 <= s["start"] < b1]
            if segs:
                out.append(segs)
        return out


def _read_transcript(path):
    segs = []
    if not os.path.exists(path):
        return segs
    lines = open(path).read().strip().split("\n")
    if lines and not lines[0].strip()[:1].isdigit():
        lines = lines[1:]  # skip header row (MP transcripts have one, gestures don't)
    for ln in lines:
        parts = ln.strip().split(" ", 2)
        if len(parts) < 3:
            continue
        segs.append((int(parts[0]), int(parts[1]), parts[2].strip()))
    return segs


def load_trial(subject, trial, root=None):
    root = root or DATA_ROOT
    name = f"{TASK}_{subject}_{trial}"
    kin_df = pd.read_csv(os.path.join(root, "kinematics", name + ".csv"))
    kin = {}
    for arm, cols in ARM_COLS.items():
        kin[arm] = dict(
            pos=kin_df[cols["pos"]].to_numpy(float),
            vel=kin_df[cols["vel"]].to_numpy(float),
            ori=quat.normalize(kin_df[cols["ori"]].to_numpy(float)),
            grip=kin_df[cols["grip"]].to_numpy(float).ravel(),
        )
    n = len(kin_df)

    # MP transcript with active-arm resolution via L/R transcripts
    base = _read_transcript(os.path.join(root, "motion_primitives_baseline", name + ".txt"))
    left = _read_transcript(os.path.join(root, "motion_primitives_L", name + ".txt"))
    right = _read_transcript(os.path.join(root, "motion_primitives_R", name + ".txt"))

    def active_arm(start, stop):
        # which arm transcript is non-Idle over [start, stop]?
        def busy(segs):
            for s0, s1, lab in segs:
                if s1 >= start and s0 <= stop and not lab.startswith("Idle"):
                    return True
            return False
        l, r = busy(left), busy(right)
        if l and not r:
            return "L"
        if r and not l:
            return "R"
        return None  # both or neither -> decide later by motion energy

    mp_segments = []
    for s0, s1, lab in base:
        m = map_mp_label(lab)
        if m is None:
            continue
        mp_name, arm_hint = m
        s1c = min(s1, n - 1)
        arm = arm_hint if arm_hint in ("L", "R") else active_arm(s0, s1c)
        if arm is None:
            # fall back: arm with larger displacement over the segment
            dl = np.linalg.norm(np.diff(kin["L"]["pos"][s0:s1c + 1], axis=0), axis=1).sum()
            dr = np.linalg.norm(np.diff(kin["R"]["pos"][s0:s1c + 1], axis=0), axis=1).sum()
            arm = "L" if dl >= dr else "R"
        mp_segments.append(dict(start=s0, stop=s1c, mp=mp_name,
                                mp_idx=MP_TO_IDX[mp_name], arm=arm))

    arm_segments = {"L": [], "R": []}
    for arm_key, raw_segs in (("L", left), ("R", right)):
        for s0, s1, lab in raw_segs:
            m = map_mp_label(lab)
            if m is None:
                continue
            s1c = min(s1, n - 1)
            if s1c <= s0:
                continue
            arm_segments[arm_key].append(dict(
                start=s0, stop=s1c, mp=m[0], mp_idx=MP_TO_IDX[m[0]],
                arm=arm_key))

    gestures = []
    has_success = _CFG["has_success"]
    for s0, s1, lab in _read_transcript(os.path.join(root, "gestures", name + ".txt")):
        parts = lab.split()
        gestures.append(dict(start=s0, stop=min(s1, n - 1), gesture=parts[0],
                             success=((len(parts) > 1 and parts[1] == "True")
                                      if has_success else True)))

    return Trial(subject, trial, kin, mp_segments, gestures,
                 arm_segments=arm_segments)


def list_trials(root=None):
    """(subject, trial) pairs that have both kinematics and an MP transcript."""
    root = root or DATA_ROOT
    files = sorted(glob.glob(os.path.join(root, "kinematics", "*.csv")))
    out = []
    for f in files:
        stem = os.path.basename(f)[:-4]          # <Task>_S01_T01
        s, t = stem.split("_")[-2:]
        if not os.path.exists(os.path.join(root, "motion_primitives_baseline",
                                           stem + ".txt")):
            continue                             # unlabelled trial
        out.append((s, t))
    return out


def load_all(root=None, verbose=False):
    root = root or DATA_ROOT
    trials = {}
    for s, t in list_trials(root):
        trials[f"{s}_{t}"] = load_trial(s, t, root)
        if verbose:
            print("loaded", s, t)
    return trials


def loso_folds(trials):
    """Leave-One-Super-trial-Out: fold i tests on trial T0(i+1) of every subject."""
    tnums = sorted({t.trial for t in trials.values()})
    folds = []
    for tn in tnums:
        test = [k for k, t in trials.items() if t.trial == tn]
        train = [k for k in trials if k not in test]
        folds.append(dict(test=sorted(test), train=sorted(train)))
    return folds


EXPERTISE_FILE = os.path.join(_ROOT, "subject_expertise.txt")


def expertise_ranking(trials):
    """Subject expertise groups.

    Uses the ground-truth labels in subject_expertise.txt when present. That
    file follows the DESK/JIGSAWS numbering S2..S9; each task declares the
    offset to its own COMPASS subject ids (Peg-Transfer S01..S08 -> offset 1,
    Suturing S02..S09 -> offset 0). Falls back to a trial-duration proxy
    (fastest = expert) otherwise.
    """
    off = _CFG["expertise_off"]
    if os.path.exists(EXPERTISE_FILE):
        groups = {}
        for ln in open(EXPERTISE_FILE).read().strip().split("\n"):
            if ":" not in ln:
                continue
            name, lvl = ln.split(":")
            k = int(name.strip().lstrip("S"))
            groups[f"S{k - off:02d}"] = lvl.strip().lower()
        present = {t.subject for t in trials.values()}
        if groups and present <= set(groups):
            return groups
    subs = {}
    for t in trials.values():
        subs.setdefault(t.subject, []).append(t.n)
    order = sorted(subs, key=lambda s: np.mean(subs[s]))  # fastest first
    groups = {}
    for i, s in enumerate(order):
        groups[s] = "expert" if i < 2 else ("intermediate" if i < 6 else "novice")
    return groups


# neutral command: zero translation, identity delta-quaternion, zero gripper
NEUTRAL_CMD = np.array([0, 0, 0, 0, 0, 0, 1, 0] * 2, dtype=float)


def command_norm_max(trials, keys):
    """Per-axis maximum |command - neutral| across the given trials.

    Used for d_k normalization in the adaptive timer (eq. 1); magnitudes are
    measured relative to the neutral command so the delta-quaternion w axis
    (constant ~1) does not saturate d_k. Returns (16,) maxima.
    """
    mx = np.zeros(16)
    for k in keys:
        c = np.abs(trials[k].commands - NEUTRAL_CMD)
        mx = np.maximum(mx, np.percentile(c, 99.9, axis=0))  # robust max
    mx[mx < 1e-9] = 1e-9
    return mx

"""Rigid scene shifts for the simulator released in cccat6/ASCII_Art_VLA (diagnostics.zip).

The authors' code is imported from ASCII_VLA_DIAG and is not modified or copied here.
A shift moves every entity (gripper, objects, goals, obstacles, teacher waypoints) by the same
integer (dx, dy) in pixels BEFORE the environment is built, so rendering, collision geometry and
success checks all agree. The character raster and the action grid stay fixed.
"""
import copy, os, sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, os.environ["ASCII_VLA_DIAG"])

import sim_env.env as _envmod
from ascii_encoder import encode_ascii
from sim_env.env import Env2D
from sim_env.data_gen import build_chat_messages, teacher_arm  # noqa: F401
from sim_env.validator import (extract_action, is_unreachable_action,  # noqa: F401
                               unreachable_action_kind)

CONDITIONS = {"x0": (0, 0), "x5": (5, 0), "x10": (10, 0), "x15": (15, 0), "x20": (20, 0),
              "d5": (5, 5), "d10": (10, 10)}
SAFE = 2  # SAFE_MARGIN_PX in the simulator
_real_generate = _envmod.generate_multi_scene


def generate_scene(category, seed):
    """Scene dict exactly as Env2D.reset(seed) would build it."""
    box = {}

    def spy(rng, cfg):
        box["scene"] = _real_generate(rng, cfg)
        return box["scene"]

    env = Env2D(display_scale=0.1)
    env.arm_config = {"reachability": category, "undefined_obstacle_count_min": 0}
    _envmod.generate_multi_scene = spy
    try:
        env.reset("arm", seed=seed)
    finally:
        _envmod.generate_multi_scene = _real_generate
    return copy.deepcopy(box["scene"])


def shift_scene(scene, dx, dy):
    s = copy.deepcopy(scene)
    mv = lambda p: (float(p[0]) + dx, float(p[1]) + dy)
    s["gripper"] = mv(s["gripper"])
    for key in ("objects", "goals", "obstacles"):
        for e in s.get(key) or []:
            e["pos"] = mv(e["pos"])
    s["detour_vias"] = [None if v is None else mv(v) for v in s.get("detour_vias") or []]
    for step in s.get("plan") or []:
        if step.get("target") is not None:
            step["target"] = mv(step["target"])
    if (dx, dy) != (0, 0):
        s["teacher_replay_actions"] = []
    return s


def in_bounds(scene):
    """All task-relevant centres stay where the simulator lets the gripper go."""
    r = float(scene.get("gripper_radius", 70)) + SAFE
    pts = [scene["gripper"]] + [e["pos"] for k in ("objects", "goals") for e in scene.get(k) or []]
    return all(r <= x <= 1920 - r and r <= y <= 1080 - r for x, y in pts)


def make_env(scene, category):
    env = Env2D(display_scale=0.1)
    env.arm_config = {"reachability": category, "undefined_obstacle_count_min": 0}
    env._task = "arm"
    env._holding = False
    env._info = {"success": False, "collision": False}
    env._build_arm(copy.deepcopy(scene))
    return env


def ascii_of(env):
    return encode_ascii(env.get_frame_rgb(), 96, 54)


def messages(env, history, art, fmt="single"):
    """single: the released build_chat_messages, used by the authors' diagnostics.
    multi: exactly the message list in the released train.jsonl (four user turns)."""
    m = build_chat_messages(env.instruction, history, input_mode="ascii", ascii_size=(96, 54), ascii_art=art)
    if fmt == "single":
        return m
    # the diagnostics builder adds these two hints; the released training prompts do not contain them
    for extra in (" Only choose UNREACHABLE when you can clearly verify missing targets/objects or no feasible path.",
                  "\n- If uncertain, prefer MOVE/GRIP over UNREACHABLE guesses"):
        assert extra in m[0]["content"]
        m[0]["content"] = m[0]["content"].replace(extra, "")
    head, rest = m[1]["content"].split("\nASCII_SIZE:", 1)
    size, rest = rest.split("\nASCII_ART:", 1)
    art_part, hist = rest.split("\nHISTORY_ACTS:", 1)
    return [m[0]] + [{"role": "user", "content": c} for c in
                     (head, "ASCII_SIZE:" + size, "ASCII_ART:" + art_part, "HISTORY_ACTS:" + hist)]


def teacher_solves(env, max_steps=30):
    for _ in range(max_steps):
        act = teacher_arm(env).act
        if not act or is_unreachable_action(act):
            return False
        _, done, info = env.step(act)
        if done:
            return bool(info.get("success"))
    return False

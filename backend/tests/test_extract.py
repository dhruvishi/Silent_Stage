import numpy as np

from silent_stage.extract import to_body_space


def _frame(hands=(), turn=0.0):
    """A fake MediaPipe result: shoulders 0.4 m apart, arms hanging."""
    world = np.zeros((33, 3))
    world[11] = [0.2, -0.5, turn]  # left shoulder (MediaPipe: y down)
    world[12] = [-0.2, -0.5, -turn]
    world[13] = [0.25, -0.2, 0]
    world[14] = [-0.25, -0.2, 0]
    world[15] = [0.27, 0.05, 0]
    world[16] = [-0.27, 0.05, 0]
    image = np.zeros((33, 3))
    image[:, 2] = 1.0
    image[15, :2] = [0.66, 0.75]
    image[16, :2] = [0.34, 0.75]
    image[23, 2] = image[24, 2] = 0.1  # hips not visible
    hand_world = np.zeros((21, 3))
    hand_world[:, 1] = np.linspace(0, 0.08, 21)
    return {
        "pose": image,
        "pose_world": world,
        "hands": [np.array([[x, 0.75]] * 21) for x in hands],
        "hands_world": [hand_world for _ in hands],
    }


def test_to_body_space_normalises_and_assigns_hands():
    raw = [_frame(hands=[0.34]), {"pose": None, "pose_world": None, "hands": [], "hands_world": []}, _frame(hands=[0.66, 0.35])]
    frames = to_body_space(raw)
    assert len(frames) == 3  # the missing frame is interpolated
    pose = np.array(frames[0]["pose"])
    # Shoulders one unit apart, centred, signer's left on +x, y up.
    assert np.allclose(pose[1], [0.5, 0, 0], atol=1e-3)
    assert np.allclose(pose[2], [-0.5, 0, 0], atol=1e-3)
    assert pose[5][1] < -1.0  # wrists below the shoulders
    # The hand next to the right wrist belongs to the right arm and stays attached.
    right = np.array(frames[0]["right"])
    assert np.allclose(right[0], pose[6], atol=1e-3)
    assert right[20][1] < right[0][1]  # fingers hang down
    assert frames[2]["left"] is not None and frames[2]["right"] is not None
    # Hips fall back to the rest pose when not visible.
    assert pose[7][1] < -1.0


def test_turned_signer_keeps_scale():
    frames = to_body_space([_frame(turn=0.15)])
    pose = np.array(frames[0]["pose"])
    assert abs(np.linalg.norm(pose[1] - pose[2]) - 1.0) < 1e-3

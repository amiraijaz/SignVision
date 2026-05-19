"""Smoke tests for the dataset shape and translation table.

Run:
    pytest tests/
"""

import os
import numpy as np

DATA_ROOT = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'MP_Data')
ACTIONS = [
    'Good morning', 'How are you', 'I am fine', 'Thank you',
    'What is your name', 'Nice to meet you', 'Can you help me', 'Listen to me',
]
EXPECTED_DIM = 1662  # pose 33*4 + face 468*3 + 2 hands 21*3


def test_all_classes_present():
    for action in ACTIONS:
        assert os.path.isdir(os.path.join(DATA_ROOT, action)), f"missing class folder: {action}"


def test_keypoint_shape():
    sample = os.path.join(DATA_ROOT, 'Good morning', '0', '0.npy')
    arr = np.load(sample)
    assert arr.shape == (EXPECTED_DIM,), f"expected ({EXPECTED_DIM},), got {arr.shape}"
    assert arr.dtype.kind in ('f',), f"expected float dtype, got {arr.dtype}"


def test_sequence_length():
    seq_dir = os.path.join(DATA_ROOT, 'Good morning', '0')
    frames = [f for f in os.listdir(seq_dir) if f.endswith('.npy')]
    assert len(frames) == 40, f"expected 40 frames per sequence, got {len(frames)}"


def test_translation_table_covers_all_actions():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from translations import URDU_TABLE
    for a in ACTIONS:
        assert a in URDU_TABLE, f"no Urdu mapping for: {a}"
        assert URDU_TABLE[a], f"empty Urdu mapping for: {a}"

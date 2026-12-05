"""Explicit engineered input ablation for LS20's remaining-step display."""
import numpy as np

NORMALIZATION='ls20-step-meter-zero-v1'
SHARED_NORMALIZATION='fixed-bottom-window-zero-v1'


def normalize_policy_input(frames, metadata):
    mode=metadata.get('input_normalization')
    if mode is None:return frames
    if mode==SHARED_NORMALIZATION:return normalize_step_meter(frames)
    if mode!=NORMALIZATION or metadata.get('game')!='ls20-9607627b':
        raise ValueError('Unknown or wrong-game input normalization')
    return normalize_step_meter(frames)


def normalize_step_meter(frames):
    a=np.asarray(frames)
    if a.shape[-2:]!=(64,64):raise ValueError('Expected 64x64 frames')
    a=a.copy();a[...,61:63,13:55]=0
    return a

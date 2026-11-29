# SPDX-FileCopyrightText: None
#
# SPDX-License-Identifier: CC0-1.0
import numpy as np
from scipy.signal import resample
import sounddevice

from .utils import normalize

__all__ = ['convert_for_sounddevice', 'play_sound']


def convert_for_sounddevice(sound, samplerate:float, mode:str='clip', device:int|None=None):
    if mode == 'clip':
        funnel = lambda a: np.clip(a, -1., 1.)
    elif mode == 'normalize':
        funnel = lambda a: normalize(a, scale=1.)
    else:
        raise RuntimeError(f"Mode '{mode}' not supported")

    dev_samplerate = 44100.
    if device is not None:
        try:
            dev_samplerate = sounddevice.query_devices(device)['default_samplerate']
        except sounddevice.PortAudioError:
            # Invalid device number ignored, fallback to default sample rate
            pass

    if samplerate != dev_samplerate:
        num_samples = int(len(sound) * dev_samplerate / samplerate)
        sound = resample(sound, num_samples)
    return (32768 * funnel(sound)).astype(np.int16)


def play_sound(sound, samplerate, mode:str='clip', blocking:bool=False, device:int|None=None):
    sounddevice.play(convert_for_sounddevice(sound, samplerate, mode, device),
                     blocking=blocking,
                     device=device)

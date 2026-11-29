# SPDX-FileCopyrightText: 2026 Stackoverflow user J0ANMM <https://stackoverflow.com/a/67939368>
#
# SPDX-License-Identifier: CC-BY-SA-4.0

import sys,tty,os,termios

from pynput.keyboard import Key, KeyCode


class SingleKeyInput:
    """
    Set stdin to CBREAK mode to read individual key presses.
    """
    def __init__(self):
        self._old_settings = termios.tcgetattr(sys.stdin)
        self._fd = sys.stdin.fileno()

    def __enter__(self):
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_settings)
        if exc_type in (KeyboardInterrupt, SystemExit):
            return True  # suppress
        return False

    def get(self):
        while True:
            b = os.read(self._fd, 3).decode()
            if len(b) == 3:
                k = ord(b[2])
            elif len(b) == 2:
                # skip Fn keys
                continue
            else:
                k = ord(b)
            key_mapping = {
                127: Key.backspace,
                10: Key.enter,
                32: Key.space,
                9: Key.tab,
                27: Key.esc,
                65: Key.up,
                66: Key.down,
                67: Key.right,
                68: Key.left
            }
            return key_mapping.get(k, KeyCode(char=chr(k)))
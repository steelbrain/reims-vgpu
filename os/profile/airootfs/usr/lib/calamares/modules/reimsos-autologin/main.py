#!/usr/bin/env python3
"""The users page's "Log in automatically without asking for the password", for ly.

The page puts the user's name in global storage (autoLoginUser) where the box is ticked, and
Calamares's displaymanager module sets the login manager up from it, for the login managers it
knows. ly, Reims OS's, is none of them (cachyos-calamares 3.4.2-10), so with that module alone the
box does nothing. This one, right after it, names the user and the sway session in the installed
system's /etc/ly/config.ini: ly logs in with them once as it starts, and shows its login after a
logout. With the box unticked, its default, it changes nothing.
"""
import os
import re

import libcalamares

# /usr/share/wayland-sessions/sway.desktop, as ly names a session.
SESSION = "sway"


def pretty_name():
    return "Setting up the login"


def set_key(text, key, value):
    """ly's configuration with `key` at `value`, in place of its line, or at the end."""
    line = "{} = {}".format(key, value)
    text, n = re.subn(r"^[ \t]*{}[ \t]*=.*$".format(key), line, text, flags=re.M)
    return text if n else text.rstrip("\n") + "\n" + line + "\n"


def run():
    user = libcalamares.globalstorage.value("autoLoginUser")
    if not user:
        return None
    path = os.path.join(libcalamares.globalstorage.value("rootMountPoint"), "etc/ly/config.ini")
    try:
        with open(path) as f:
            text = f.read()
        text = set_key(text, "auto_login_session", SESSION)
        text = set_key(text, "auto_login_user", user)
        with open(path, "w") as f:
            f.write(text)
    except OSError as e:
        # The person then logs in by the password: no reason to end the install.
        libcalamares.utils.warning("no automatic login: {!s}".format(e))
    return None

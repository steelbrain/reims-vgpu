#!/usr/bin/env python3
"""The installed system's user, `reims`, and the computer's name, `reims-os`, which the installer
does not ask for. It does what the job of Calamares's users page does (cachyos-calamares
3.4.2-10), whose page this installer leaves out: the user with its groups, no password for it and
root's account locked, sudo for the wheel group, /etc/hostname and /etc/hosts; and it stores the
two names where that page does, for the steps after it that read them (networkcfg, and ${USER} in
shellprocess's commands). shellprocess@reimsos-no-password, later, has nothing ask for a password.
"""
import os

import libcalamares

USER = "reims"
HOST = "reims-os"
# CachyOS's groups for its users page (users.conf), and kvm, which owns /dev/udmabuf, through
# which a VM's memory reaches the GPU without a copy. systemd's rules give that node to the kvm
# group and to the user at the screen's seat alone, so a VM started over SSH, or once the seat
# moved, had no access to it (migration 0002 of reimsos-settings adds the accounts of a system
# installed before this).
GROUPS = ("kvm", "wheel", "rfkill", "sys", "users", "lp", "video", "network", "storage", "audio",
          "nopasswdlogin")
HOSTS = """# Host addresses
127.0.0.1  localhost
127.0.1.1  {}
::1        localhost ip6-localhost ip6-loopback
ff02::1    ip6-allnodes
ff02::2    ip6-allrouters
""".format(HOST)


def pretty_name():
    return "Setting up the user"


def write(root, path, text, mode):
    path = os.path.join(root, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def run():
    storage = libcalamares.globalstorage
    storage.insert("username", USER)
    storage.insert("hostname", HOST)
    commands = [["groupadd", "--force", "--system", group] for group in GROUPS]
    commands += [
        ["useradd", "--create-home", "--user-group", "--uid", "1000", "--shell", "/bin/bash",
         "--key", "HOME_MODE=0700", "--groups", ",".join(GROUPS), USER],
        ["passwd", "--delete", USER],
        ["passwd", "--delete", "--lock", "root"],
    ]
    for command in commands:
        status = libcalamares.utils.target_env_call(command)
        if status != 0:
            return ("The user was not made", "{} ended with {}".format(" ".join(command), status))
    root = storage.value("rootMountPoint")
    try:
        write(root, "etc/sudoers.d/10-installer", "%wheel ALL=(ALL) ALL\n", 0o440)
        write(root, "etc/hostname", HOST + "\n", 0o644)
        write(root, "etc/hosts", HOSTS, 0o644)
    except OSError as e:
        return ("The computer was not named", str(e))
    return None

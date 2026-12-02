# Connect a wired iPad on Windows

Use a USB data cable to give a running x86-64 macOS VM one iPad (7th generation,
USB ID `05ac:12ab`). The iPad belongs to the VM for this session. Keep it in
normal mode, unlocked, and connected directly to Windows.

## Set up once

1. Install Reims on x86-64 Windows. For an existing install, run `reims-ctl update`
   and restart the VM to use the QEMU build with USB redirection. Make sure Windows
   can see the iPad through Apple's USB driver.
2. Install PowerShell 7 and 64-bit Windows Python 3.10 or newer. In an ordinary
   PowerShell window, create a Python environment and install PyUSB.

   ```powershell
   py -3 -m venv "$env:LOCALAPPDATA\Reims\ipad-python"
   $env:REIMS_CTL_IPAD_PYTHON = "$env:LOCALAPPDATA\Reims\ipad-python\Scripts\python.exe"
   & $env:REIMS_CTL_IPAD_PYTHON -m pip install PyUSB==1.3.1
   ```

3. From the official release, download `libusb-win32-bin-1.4.0.2.zip` and
   extract it. Use its `bin\amd64` folder, which contains the signed `libusb0.sys`
   and its matching `libusb0.dll`. [libusb-win32 1.4.0.2 release](https://github.com/mcuee/libusb-win32/releases/tag/release_1.4.0.2)

## Connect and disconnect

In an ordinary PowerShell window, use your VM name and the folder you extracted.
The example uses a VM named `mac`.

```powershell
$env:REIMS_CTL_IPAD_PYTHON = "$env:LOCALAPPDATA\Reims\ipad-python\Scripts\python.exe"
reims-ctl usb mac ipad --driver-dir "$HOME\Downloads\libusb-win32-bin-1.4.0.2\bin\amd64"
```

Windows prompts for administrator approval for the temporary driver change.
Keep the command running while using the iPad. In macOS, look for the iPad in
Finder under **Locations**. If Finder or the iPad asks for trust, confirm on
both devices.

Press **Ctrl+C** in PowerShell and wait for the command to finish restoring
Windows access. Stopping the VM or unplugging the cable also ends the session.
To reconnect, plug the iPad back in and run the same command. Use
`REIMS_CTL_IPAD_DRIVER_DIR` to remember the driver folder for the current
shell, or `--python EXE` to select a different Python environment.

If Windows shut down during a driver change, reconnect the iPad and start a
new session to replay its saved recovery record. To restore Windows access
without starting a session, open an elevated PowerShell 7 window and run the
installed recovery script. For the default Reims data directory, use
`pwsh -File "$HOME\.local\share\reims-ctl\scripts\windows-ipad\driver-session.ps1" -Recover`.

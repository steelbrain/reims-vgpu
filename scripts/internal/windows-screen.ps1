# Whether the Windows test machine's screen is on, and it on for a capture or a timing. While the
# screen sleeps a Vulkan window is missing from every capture of it and its frames come at a third
# of their rate (docs/lessons.md), so nothing that captures or times a window there starts before
# this says "on".
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/internal/windows-screen.ps1 [-Keep MARK]
#
# Prints on, dimmed or off, as Windows tells its power settings' listeners, and exits 0 where the
# screen is on, else 1. With -Keep it first moves the pointer a pixel and back, as a hand would,
# writes what the screen then is into the file MARK, and, where that is on, asks Windows to keep it
# on and stays until it is stopped. It changes no setting. It needs the signed-in session, where
# potluck's jobs run.
param([string]$Keep = "")
$ErrorActionPreference = "Stop"
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Threading;
public static class Screen {
  delegate uint Told(IntPtr context, uint type, IntPtr setting);
  [StructLayout(LayoutKind.Sequential)] struct Listener { public Told told; public IntPtr context; }
  [DllImport("powrprof.dll")] static extern uint PowerSettingRegisterNotification(ref Guid setting, uint flags, ref Listener listener, out IntPtr handle);
  [DllImport("powrprof.dll")] static extern uint PowerSettingUnregisterNotification(IntPtr handle);
  [DllImport("user32.dll")] static extern void mouse_event(uint flags, int dx, int dy, uint data, UIntPtr extra);
  [DllImport("kernel32.dll")] static extern uint SetThreadExecutionState(uint flags);
  // GUID_CONSOLE_DISPLAY_STATE: a listener is told the screen's state as it registers.
  public static string State() {
    int state = -1; var known = new ManualResetEvent(false); IntPtr handle;
    // A POWERBROADCAST_SETTING: a GUID, the data's length, the data.
    var listener = new Listener { told = (c, t, s) => { state = Marshal.ReadInt32(s, 20); known.Set(); return 0; } };
    var setting = new Guid("6fe69556-704a-47a0-8f24-c28d936fda47");
    if (PowerSettingRegisterNotification(ref setting, 2, ref listener, out handle) != 0) return "unknown";
    known.WaitOne(5000); PowerSettingUnregisterNotification(handle); GC.KeepAlive(listener.told);
    return state == 0 ? "off" : state == 1 ? "on" : state == 2 ? "dimmed" : "unknown";
  }
  public static void Move() { mouse_event(1, 1, 0, 0, UIntPtr.Zero); mouse_event(1, -1, 0, 0, UIntPtr.Zero); }
  // ES_CONTINUOUS | ES_DISPLAY_REQUIRED, for this thread's life.
  public static void Hold() { SetThreadExecutionState(0x80000002); }
}
"@
if ($Keep) {
  for ($i = 0; $i -lt 10; $i++) { [Screen]::Move(); Start-Sleep -Milliseconds 1000; $state = [Screen]::State(); if ($state -eq "on") { break } }
  if ($state -eq "on") { [Screen]::Hold() }
  [IO.File]::WriteAllText($Keep, $state)
  $state
  while ($state -eq "on") { Start-Sleep -Seconds 60 }
  exit 1
}
$state = [Screen]::State()
$state
exit [int]($state -ne "on")

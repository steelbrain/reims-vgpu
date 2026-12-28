# Let an AI client use a VM

`reims-ctl mcp-server` lets an AI client that speaks the Model Context Protocol (MCP) see your VMs'
screens, use their mouse and keyboard, and start and stop them.

The client can do in a VM what you can do at its screen. That includes what the VM reaches: your
network, and any account you are signed in to there. Use a VM made for it if that worries you.

## Set it up

Most clients take a list of servers in JSON, and start this one themselves:

```json
{
  "mcpServers": {
    "reims-ctl": { "command": "reims-ctl", "args": ["mcp-server", "mac"] }
  }
}
```

`mac` is the name of the VM the client may use. Name more than one if you like. With no name it may
use them all. If the client can't find `reims-ctl`, give its full path, which `which reims-ctl`
prints (`where.exe reims-ctl` on Windows).

## What it can do

| Tools | What they do |
|---|---|
| `list_vms`, `vm_status` | say which VMs there are and how they are |
| `start_vm`, `stop_vm`, `suspend_vm`, `resume_vm` | the same as the commands of those names. In an Intel Mac guest `start_vm` answers with a picture once macOS shows its login window or desktop, or after 45 seconds unless told otherwise |
| `checkpoint`, `list_checkpoints`, `go_back` | keep a running VM as it is, with its open apps, name those kept, and put it back to one later. What it was before going back is kept too, until the client goes back again |
| `screenshot` | a picture of a display, at the size the client asks for, or of one part of it. It can also save one to a new PNG file |
| `click`, `move`, `drag`, `scroll` | the mouse, at a spot of a picture the client was given |
| `type_text`, `press_keys` | the keyboard: text, single keys and shortcuts |
| `wait` | waits for what comes later, such as a download's end: until the screen shows something new and stands still |
| `find` | finds a button, an icon or a word from an earlier picture again, wherever it is now, or waits until it comes or goes. It can watch for several, and ends at the first |
| `send_files` | gives the VM copies of files the client names, on a read-only disc that shows up in Finder |
| `receive_files` | saves files of the VM in a folder the client names: it gives macOS an empty disk, and saves what was copied to it once it is ejected |
| `do` | several of the steps above in one call, with one picture at the end |
| `record` | records the screen to a new file, up to a minute, without sound. `do` can record its steps too |
| `vm_logs` | the end of a VM's log, with your user name, home folder, addresses and serial numbers replaced |

Checkpoints and `suspend_vm` work on Linux with an AMD or Intel GPU, for Intel Mac guests and, on an
x86-64 computer, for arm64 guests, and
[known issues](known-issues.md#some-vms-cant-be-suspended) lists what can keep a VM from being
saved. The VM stands still while a checkpoint is taken: 11 to 13 seconds, measured, for one with 6 GB
of memory and little open. A slow disk, or one that other programs keep busy, makes it longer: up to
100 seconds, measured beside a build.

It can't make a VM, change its settings, or delete a VM or a checkpoint that you or the client took,
and it can't run a command on your computer. `reims-ctl snapshot delete` deletes a checkpoint while the VM is shut down. The
only files the server writes are new pictures and recordings, and what `receive_files` takes out of
the VM, where the client says; it replaces none. What comes out of a VM is as trustworthy as what
runs in it: open it as you would a download. The only files the server reads are those the client
names for `send_files`, each by itself: it takes no folder.

`stop_vm` asks macOS to shut down and never cuts its power. macOS lets your apps ask about unsaved
work first, and takes no such request at its login window, a locked screen or Setup Assistant. The
client can then have it shut down without asking. What wasn't saved is lost, so the client is told
to ask you first where someone is logged in.

## Good to know

- **You share the mouse and keyboard.** If you use the VM's window while the client works, you can
  disturb each other, and so can two clients that use one VM. After each action the client gets a
  new picture, so it can see what happened, and is told which parts of the screen changed, or that
  nothing did.
- **An action answers once you could see what it did**: the screen has changed and then stood still
  for a second, or only a part of it goes on changing, as a video does. That takes 2 seconds where
  nothing changes and 20 at most, and the client can ask not to wait.
- **A client can give up on a long call**, and some do after a minute. The server tells a client that
  asks for it every 10 seconds that the call goes on.
- **Text is typed as on a US keyboard.** If the VM uses another keyboard layout, some characters come
  out different, and the client is told to choose U.S. or ABC in macOS's input menu. That menu is
  near the right end of the menu bar once macOS has more than one layout. Accented letters such as
  é, ü and ñ work, and so do ß, € and curly quotes: a Mac's U.S. keyboard has them on Option. Text
  with any other character, such as ő or an emoji, isn't typed at all, and the client is told which
  one.
- **macOS may change what is typed**, as it does when you type: in TextEdit, "not saved yet" became
  "Not saved yet". To keep text as it is typed, turn off "Capitalize words automatically", "Correct
  spelling automatically", "Use smart quotes and dashes" and "Add period with double-space" in the
  VM's System Settings, under Keyboard > Input Sources > Edit.
- **Scrolling follows macOS's natural scrolling**, which is on unless you turned it off. With it off
  in the VM, pages scroll the other way. The wheel goes up and down only, not sideways.
- **What the VM shows can mislead the client.** A web page or a mail can hold text written to make an
  AI do something. The server tells the client not to follow it, but can't make sure of that.

## The same from a terminal

Each has a command, for scripts and for trying things out:

```sh
reims-ctl screenshot mac --max-width 1280 -o screen.png
reims-ctl click mac 640 400 --size 1280x720    # a spot of a 1280x720 picture of the display
reims-ctl click mac 640 400 --display 1        # on the VM's second display
reims-ctl drag mac 100,100 400,300
reims-ctl scroll mac 640 400 --down 5
reims-ctl find mac button.png --seconds 60     # waits for what the picture shows, prints its middle
reims-ctl type mac "hello"
reims-ctl key mac cmd+space
reims-ctl send mac notes.txt photos.zip        # copies of them, on a disc in Finder
reims-ctl receive mac ~/from-mac               # an empty disk in Finder; once ejected, again to save
reims-ctl record mac --seconds 20 -o demo.png  # an animated PNG: open it in a browser
reims-ctl wait mac settle --seconds 30         # until the screen stands still
```

`reims-ctl click --help` and the others say what else they take.

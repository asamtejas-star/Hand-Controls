# Hand Controls

Control your PC's volume with hand gestures in front of the webcam.

## Gestures

| Gesture | Action |
|---|---|
| **Pinch** your thumb and index fingertips together (really touching: press them together), then **move your hand up / down**. The other fingers can be curled or straight up like an OK sign | Volume up / down, like a slider (2% per small move; one hand-length is about 20%) |
| **Flick your hand sideways, fast**: start it in front of your face (an usher) or flat under your chin (flip it up and out); the hand can be open or relaxed mid-flick. For about a second after a skip, flicking the other way has to be much harder, so swinging your hand back to where it started doesn't undo the skip (after a next or a previous) | Right = next track, left = previous track |
| **Two fingers up, held together, palm toward the camera**, hold for about 0.2 s (a V does nothing) | Play / pause. Two fingers turned sideways or showing their back (resting along your cheek, say) are ignored |

A fist does nothing: the mute gesture is switched off (see the end of this page). Turning the volume up still unmutes if Windows is muted.

Play/pause needs the hand held still for the moment, so itching or fidgeting doesn't trigger them.

When you're up off your seat, further back in the room, your hands look small to the camera and are ignored, so moving around doesn't skip songs or change the volume.

Holding your hand up *in front of* your face is fine: everything works. The app tells the difference by size. A hand held out toward the camera looks bigger next to your face than one actually touching it. The top bar shows this as "hand/face": below 0.75 counts as touching.

When a pinch or two-finger gesture *starts* with your hand touching your head (face, chin, cheek, temples, hair), tucked under your jaw, on the side of your neck or resting on your shoulder, it's ignored while the hand is there, and the hand is drawn greyed out. A gesture started away from your face keeps working if your hand moves into that zone while you're doing it. Flicks aren't blocked by the face at all: they can start or end over your face or under your chin. Only a hand moving about while covering your face the whole time doesn't skip.

A hand that's busy with something (scrolling a phone, say) doesn't play/pause. Fingers working at a phone keep shifting shape many times a second, and two fingers formed straight out of that are ignored and drawn greyed out; hold the gesture again once the hand has settled.

Every action pops up at the bottom of the screen, like Windows' own volume flyout, even while the window is hidden in the tray.

Your pointing finger doesn't have to be dead straight. A slight bend is fine, as long as it clearly sticks out further than your other fingers.

**Both hands:** each hand is followed on its own, so the two can do different things at once (pinch the volume with one while flicking tracks with the other). If both hands do the *same* thing (both making the two-finger sign, both flicking), it only counts once: the hand that started first wins.

## Run

Open **Hand Controls** from the Start menu or the Desktop shortcut. It's installed for your user as `%LOCALAPPDATA%\Programs\Hand Controls\Hand Controls.exe`.

Closing the window with **X** hides it to the system tray: gestures keep working with the window closed. Click the tray icon (in the ^ overflow by the clock) to show the window again, or right-click it to pause gestures or **Quit**. Opening the app again while it's in the tray just brings the window back. **q** in the window quits fully.

**Which device the volume controls:** right-click the tray icon → **Volume device**, and pick an output (speakers, headphones, …) or **Windows default**. The choice is remembered (in `%APPDATA%\Hand Volume\settings.json`); if that device is unplugged, the Windows default is used until it's back. Play/pause and track skips go to whatever is playing, as before.

To rebuild and reinstall after changing the code, run this from this folder (it also recreates the shortcuts):

```
powershell -ExecutionPolicy Bypass -File install.ps1
```

Or run straight from source:

```
run.bat
```

Options (pass them after `run.bat` or `python -m handvolume`):

- `--step 5`: volume change per step, in %
- `--deg-per-step 45`: degrees of circling per step (a higher number means less sensitive)
- `--camera 1`: use a different webcam
- `--no-preview`: run with no window; prints each event
- `--dry-run`: don't touch the real system volume

In the window: **space** pauses gestures, **R** starts / stops recording a clip, **q** quits, **X** hides to the tray.

**Recording clips (for tuning the tracking):** press **R** in the window (or right-click the tray icon → **Record a clip**), do the movements, then press **R** again. A red **REC** timer shows while it records; it stops by itself after 2 minutes. Each clip saves two files in `Documents\Hand Controls clips`: an `.mp4` of the camera picture and a `.json` of what was tracked each frame (hand landmarks, which gestures fired), which the tests can replay. They stay on your PC.

## Setup (already done here)

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The hand model (`models/hand_landmarker.task`) downloads automatically on the first run.

## Layout

- `handvolume/gestures.py`: gesture recognition. Pure logic with no camera or OS calls; this is the part to port when it becomes an app.
- `handvolume/tracker.py`: MediaPipe hand landmark detection
- `handvolume/volume.py`: Windows volume (pycaw) and media keys, plus a dummy backend
- `handvolume/ui.py`: the preview window's overlay (status, volume panel, hints)
- `install.ps1`, `assets/`: app build, install and icon
- `handvolume/app.py`: main loop and command-line options
- `tests/`: gesture tests built from synthetic hand movements, plus replays of hand tracking recorded from your own clips in `tests/data/` (`.venv\Scripts\python -m pytest tests`)

## Switched-off gestures

**Older skips** are still in the code, switched off in `GestureConfig`: turning the open hand at the wrist (`flick_roll`), only flicks away from the body counting (`flick_outward_only`), and an open palm only (`flick_any_shape` off).

**Mute** is still in the code, switched off in `GestureConfig` (`fist_mute`). With it on, holding a fist with its front (curled fingers) toward the camera for about 0.2 s mutes / unmutes; a fist turned sideways (chin resting on it) or showing its back is ignored, and so is one formed while fumbling with a phone or touching your face.

Three earlier volume gestures are still in the code too, switched off the same way, so the pinch is the only volume control:

- `circle_volume`: point and circle clockwise or counter-clockwise. It includes the blur handling tuned on your recorded clip.
- `claw_dial`: twist a wide claw hand like a knob.
- `finger_tilt`: tilt a straight finger right or left and hold.

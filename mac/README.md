# Facer for Mac

A local viewer for Facer scan folders on macOS 14 or later. This XcodeGen project builds independently of the phone project. It compiles the same Fusion sources, ModelStore and saved-frame mesh code. The FACER_VIEWER build condition suppresses camera and color cache writes to the original scans.

## Build and run

From the mac directory with Xcode and XcodeGen installed, run

```sh
xcodegen
xcodebuild -project FacerMac.xcodeproj -scheme FacerMac -configuration Release \
  -destination platform=macOS -derivedDataPath build build
open build/Build/Products/Release/Facer.app
```

Use Release for interactive performance on large meshes. Regenerate the Xcode project after adding files.

## Explore

Open a trusted, extracted Facer scan directory or its parent with ⌘O, or drag the directory onto the window. ⌘R rescans the folder. The last folder and favorite paths are stored in Mac preferences. Moving the files changes their paths.

- Drag to orbit. Shift-drag or right-drag to pan. Pinch or scroll to zoom. Double-click or press ⌘0 to reset.
- Use Play for continuous rotation. Toggle the library with ⌃⌘S and inspector with ⌘I.
- Clay and Coverage use the saved model. Color starts automatically if a photo cache is present. Older scans can take longer to align when you choose Color. Computed colors remain in memory for the selected scan.
- Depth Frames opens the middle frame. Scrub or use the arrows to compare frames in Clay or Color. Scans without a saved model open directly in this mode.
- Export saves a PNG of the viewport, the model in STL or Facer PLY format, or a single depth frame as a colored PLY. The model PLY stores geometry and confidence, without the displayed photo texture.

The prototype does not reconstruct missing models, edit scans, unpack ZIPs or sync iCloud data. Library discovery lives in FacerMac/Library.swift.

## Expressions

Select a saved model and choose an expression in the inspector (⌘I). Drag Intensity to blend it with the captured face; Neutral returns to the scan. The first use loads Color if needed, because the lips and lids are traced in the photo, then fits the face (about 0.3 s) and keeps the fit for the current model.

The Mouth sliders open the jaw and move each lip. Show control points shows the handles the rig moves. Drag one to move it in the plane facing the camera; its displacement in millimetres appears at the top right. Double-click a handle to return it to rest. An expression is one displacement per handle (`Expression.handles()` in Expressions.swift).

PNG captures the viewport. STL and PLY always export the original, unposed geometry.

## Talking and singing

Under Perform, choose an audio file, or drop one on the window. The model speaks or sings it, lit as a game character (the Character view). A song with instruments works less well than a vocal-only track; use Vocal Track… to play the full song while a separate vocal file drives the mouth. Idle motion adds blinks, glances and head sway while nothing plays.

**Record a Line** uses the microphone selected in System Settings › Sound. Click Done and the model says the line (five minutes at most). The take goes to a scratch file that is deleted once it has been analyzed; after that it is only in memory, until you load something else or leave the model. macOS asks for microphone access the first time, and may ask again after a rebuild because the app is signed ad hoc.

How it works (the code is in `../ios/Character`, shared with the phone app; FaceActor runs it):

- **Rig** (Features, Mouth, Field): the lip line and lid edges are traced in the photo color, and the mesh is cut there. Poses are computed on the CPU, about 1 ms each for 61,000 vertices: handles, then lids sliding over the eyeball, then the jaw turning on its hinge.
- **Added parts** (MouthParts, Puppet): the scan holds nothing inside the mouth, so teeth, gums and tongue are generic. The eyeballs are separate, with the iris painted from the photo.
- **Lip sync** (Speech, Performer): a small neural network turns 24 frequency bands into 15 mouth shapes every 10 ms, on the Mac, with no download. It was trained only on macOS system voices. With three voices held out of training, it named the right shape in 58% (Daniel), 72% (Samantha) and 91% (Reed) of frames. It has not been measured on real speech or singing.

`visemes/` holds the training scripts, run in the order words.py, gen.sh, align.py, train.py. `feat.py` must stay identical to the features in Speech.swift.

To render test poses, or a 30 frames/s video from an audio file, without opening the window:

```sh
build/Build/Products/Release/Facer.app/Contents/MacOS/Facer --mouth-check SCAN_DIR OUT_DIR [AUDIO [SECONDS]]
```

Limits: hair is one solid surface, the light from the scan is baked into the photo color, and the rig has been tuned and checked on one scan only. Incomplete scans or strong head turns can prevent a good fit.

## Cloned voices

Open **Voice** in the inspector, type a line, and the model says it in a cloned voice. This uses Google's Gemini 3.8 Flash TTS and your own API key, from a Google project with billing turned on. In December 2026 Google charged about $0.0135 per minute of speech, listed to become $0.027 on January 1, 2027.

- **Key**: kept in the login Keychain, not synced, and sent only to Google in a request header. Redirects are refused. Because the app is signed ad hoc, macOS can ask for Keychain access again after a rebuild.
- **New voice**: one person records 10 to 30 seconds, then the consent sentence shown. Google compares the two and stores the voice in your project, so every device using that project lists it. Google deletes a voice after a year without use.
- **On this Mac**: clips and, if you leave the switch on, the two recordings, in `~/Library/Application Support/Facer/Voices`. The recordings are left out of backups and let you make a voice again.
- **At Google**: the voice, and what you type. Requests ask Google not to store the text and audio in your project; it still keeps a copy for 55 days to check for abuse.

The code is `VoiceCloud`, `VoiceStudio`, `VoicePanel` and `KeyStore` in `../ios/Character`. It has been tested only against a stand-in for Google, and the lip sync has not been measured on these voices.

## Walking

With a saved model selected, click the walking figure in the toolbar or **Start Walking** in the inspector. The scan's head gets a generated body and walks on an open floor (about 1 s to build, 0.2 s after that).

- W A S D or the arrow keys walk, relative to the camera. Hold Shift to run. Drag to look around; scroll or pinch to move closer.
- Expressions, Perform and Record a Line keep working while the character walks.
- Clay, Color, Coverage or another scan ends the walk and puts the bust back.

How it works (`FacerMac/Walker`):

- **Bust**: finds how far down the scan is solidly captured on each side of the neck, cuts it there, and measures the outer surface and garment color at the cut.
- **Garments, Surface**: jacket, trousers, shoes and hands are distance functions turned into one mesh of about 207,000 vertices. The jacket continues the measured surface, which hides the join. Nothing is downloaded, and the body is not a measurement of the person: it is always 1.80 m tall in the same clothes, colored from the scan.
- **Gait**: no recorded animation. A planted foot stays where it landed, the other swings to where the body will need it, and the legs, hips, spine and arms follow. Walking is 1.35 m/s at 114 steps/min, running 3.7 m/s at 168.
- **Body, Stage**: skinning on the CPU (about 3 ms per frame), sun shadow, floor and the follow camera.

To check it without opening the window, or to drive the real window with key events (the scan must be in the last opened folder):

```sh
Facer --walk-check SCAN_DIR OUT_DIR gait|stills|walk|run|video|speed
Facer --walk-app-check SCAN_DIR OUT_DIR [AUDIO]
```

`gait` prints foot slip, ground penetration and leg overreach. All three should be within 1 mm (or 1 mm/s) of zero at 120, 60 and 30 updates/s.

Limits: the floor is flat with nothing to bump into, the hair and hood are rigid, the head does not receive the body's shadow, and the scan's own ragged edge shows at the collar up close. A scan that covers only part of the head is refused.

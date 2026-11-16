# Meeting Recorder

A small Mac menu-bar app that records your meetings, transcribes them on your Mac, and writes meeting notes as Markdown files.

You press **Ctrl+Option+R** to start recording and press it again to stop. The app records your microphone ("Me") and your Mac's sound output, which is the other side of the call ("Them"). It then writes a transcript on your Mac. When you pick a summary template from the menu, it asks a Claude model on AWS Bedrock to turn the transcript into notes.

## What it does not do

- It runs only on Macs with Apple Silicon (M1 or newer). It has only been tested on macOS 26 (Tahoe) on an M3 Pro.
- Summaries use AWS Bedrock only. You need your own AWS account with access to a Claude model. There is no other AI provider option.
- It labels speech only as "Me" or "Them". It does not tell different remote people apart.
- It is not live captioning. The transcript is made after you stop recording.
- Transcription is set to English.

## How it works

1. You press Ctrl+Option+R (or choose **Start Recording** in the menu). You can do this from any app.
2. The app records two tracks with built-in macOS audio capture (no extra audio drivers): your microphone and the system audio.
3. You press Ctrl+Option+R again to stop.
4. Transcription starts by itself, on your Mac. It uses the Whisper large-v3 speech model (through mlx-whisper) and skips silent parts.
5. The transcript is saved as `transcript.md`. Only after it is safely written are the audio files deleted.
6. The menu-bar icon changes to a clipboard. You open the menu and pick a summary template.
7. The transcript text and the template instructions are sent to AWS Bedrock. The result is saved as `summary.md` next to the transcript.

## What stays on your Mac and what uses the internet

| What | Where it happens |
|---|---|
| Audio recording | On your Mac. Audio never leaves it. |
| Transcription | On your Mac. |
| Audio files | Deleted after the transcript is written. |
| Speech model download | Internet, once: about 3 GB from Hugging Face on the first transcription. Later runs make a small check against huggingface.co. |
| Summary | Internet: the **transcript text** and the template are sent to AWS Bedrock. |
| Setup | Internet: downloading the tools and Python packages. |

Nothing else is sent anywhere. The app has no telemetry.

## What you need before starting

- A Mac with Apple Silicon (M1 or newer). Tested on macOS 26 (Tahoe).
- An AWS account with Bedrock access to a Claude model, and credentials for it (an AWS profile or access keys).
- About 4 GB of free disk space for the speech model, plus about 1 GB for the Python packages.
- Apple's Command Line Tools, Homebrew, Python 3.13 from Homebrew, uv and git. The setup steps below install all of them. (git comes with the Command Line Tools.)

## Setup

If you have home-brew python and other things installed already you can skip some of these steps. 
These steps are designed for non-technical person to build. Do these steps in order. Each command goes in Terminal. Copy the whole line inside the grey box, paste it into Terminal, and press Return.

### 1. Open Terminal

Press **Cmd+Space**, type `Terminal`, and press Return. A window with a text prompt opens.

### 2. Install Apple's Command Line Tools

```bash
xcode-select --install
```

A window asks if you want to install the tools. Click **Install** and wait until it finishes. If Terminal says they are already installed, go on to the next step.

### 3. Install Homebrew

Homebrew is a tool that installs other software. The app has been tested with Homebrew's Python.

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

It asks for your Mac login password (nothing appears while you type; that is normal). At the end it prints **Next steps** with two or three commands. Copy and run those commands too, so Terminal can find `brew`. Then check:

```bash
brew --version
```

You should see a version number.

### 4. Install Python 3.13

```bash
brew install python@3.13
```

This installs Python 3.13 under `/opt/homebrew`.

### 5. Install uv

uv installs the project's Python packages. This is the official installer from the uv documentation:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

When it finishes, **close Terminal and open a new window** so it finds `uv`. Then check:

```bash
uv --version
```

You should see a version number.

### 6. Choose a folder for the project

This example uses a folder called `Projects` in your home folder:

```bash
mkdir -p ~/Projects && cd ~/Projects
```

Choose the folder carefully. The app runs from this folder, so if you move or rename it later, you have to build the app again (step 10).

### 7. Download the project

Download a copy of this repository from GitHub:

```bash
git clone https://github.com/jgentsch11/meeting-recorder.git
```

Because the repository is private, git may ask you to sign in to GitHub. A new folder with the repository's name appears.

### 8. Go into the project folder and install the packages

```bash
cd meeting-recorder
```

```bash
uv sync --python /opt/homebrew/opt/python@3.13/bin/python3.13
```

This creates a `.venv` folder inside the project and downloads the Python packages into it. It takes a minute or two. It should end without an error.

### 9. Create a signing certificate (one time)

Without this, macOS treats every new build as a new app and asks for all permissions again. With it, macOS should keep your permissions when you rebuild.

1. Press **Cmd+Space**, type `Keychain Access`, and press Return.
2. In the menu bar at the top, click **Keychain Access**, then **Certificate Assistant**, then **Create a Certificate…**
3. In **Name**, type exactly: `MeetingRecorder Local`
4. Set **Identity Type** to **Self Signed Root**.
5. Set **Certificate Type** to **Code Signing**.
6. Click **Create**. If a warning about a self-signed certificate appears, click **Continue**. Then click **Done**.

Keychain Access may show the new certificate as "not trusted". That is fine; signing still works.

### 10. Build the app

In Terminal, still inside the project folder:

```bash
CODESIGN_IDENTITY="MeetingRecorder Local" scripts/build_app.sh
```

This builds `dist/MeetingRecorder.app` inside the project folder. The last lines should say `built …/dist/MeetingRecorder.app (signed with: MeetingRecorder Local)`.

The first time, a window may ask to allow `codesign` to use the key. Type your Mac login password and click **Always Allow**. (It may ask more than once during one build.)

If the build says it cannot find the identity, open Keychain Access, double-click the **MeetingRecorder Local** certificate, open the **Trust** section, set **Code Signing** to **Always Trust**, close the window (enter your password), and run the build again.

### 11. Set up your AWS Bedrock settings

Create the settings folder, copy the example file into it, and make it private to your user:

```bash
mkdir -p ~/Library/Application\ Support/MeetingRecorder
cp bedrock.env.example ~/Library/Application\ Support/MeetingRecorder/bedrock.env
chmod 600 ~/Library/Application\ Support/MeetingRecorder/bedrock.env
```

Open it in TextEdit:

```bash
open -t ~/Library/Application\ Support/MeetingRecorder/bedrock.env
```

Fill in these lines (remove the `#` at the start of any line you use) and save:

- `BEDROCK_MODEL_ID=` the inference profile ID of the Claude model you want to use. It starts with `us.`, `eu.` or `global.` (or is the full ARN). A plain model ID without that prefix does not work. Find it in the AWS console under **Amazon Bedrock > Inference profiles** in your region, or ask your AWS administrator. If you have the AWS CLI, the example file shows a command that lists them. I used us.anthropic.claude-sonnet-5-5 at time of building.
- `AWS_REGION=` the region of that inference profile, for example the region you use in the AWS console.
- Credentials, **one** of these:
  - `AWS_PROFILE=` the name of a profile in `~/.aws/config` (for example an SSO profile; run `aws sso login` when it expires), **or**
  - `AWS_ACCESS_KEY_ID=` and `AWS_SECRET_ACCESS_KEY=`, plus `AWS_SESSION_TOKEN=` if your keys are temporary.

If `AWS_PROFILE` is set, the keys are ignored. The app reads this file again before every summary, so you can paste fresh credentials at any time without restarting the app. Never put this file in the project folder or in git.

Note: `~/Library` is hidden in Finder. To see the folder, use the `open` command above, or in Finder press **Cmd+Shift+G** and paste `~/Library/Application Support/MeetingRecorder`.

### 12. Start the app

Still inside the project folder:

```bash
open dist/MeetingRecorder.app
```

A microphone icon appears in the menu bar at the top right of your screen. There is no Dock icon and no window.

If the project folder is inside your Documents folder, macOS first asks whether MeetingRecorder may access Documents. Click **Allow**. The app waits until you answer.

### 13. Grant permissions on the first recording

Press **Ctrl+Option+R** to start a test recording. macOS asks for:

- **Microphone**: click **Allow**.
- **System Audio Recording**: click **Allow**.

While the app records, macOS shows an orange dot (microphone) and a purple indicator (system audio) in the menu bar. That is macOS and cannot be hidden.

Play some audio, say something, then press Ctrl+Option+R again to stop. The first transcription downloads the speech model (about 3 GB), so it takes longer than usual.

### 14. Optional: start the app when you log in

1. Open **System Settings > General > Login Items & Extensions**.
2. Under **Open at Login**, click **+**.
3. In the file window, press **Cmd+Shift+G**, paste the path to the project's `dist` folder (for example `~/Projects/meeting-recorder/dist`), and press Return.
4. Select the **MeetingRecorder.app** and click **Open**.

## Using it

### Start and stop

Press **Ctrl+Option+R** anywhere, or click the menu-bar icon and choose **Start Recording** / **Stop Recording**. While the recorder is starting, the same shortcut cancels.

The microphone is whatever input is selected in **System Settings > Sound > Input**. The app has no setting of its own for it.

### Menu-bar icons

| Icon | Meaning |
|---|---|
| Microphone | Idle, ready to record |
| Circle with dots | Starting the recorder |
| Filled record circle | Recording |
| Hourglass | Finishing the recording, transcribing or summarizing |
| Clipboard with list | A transcript is ready: pick a template |
| Warning triangle | The last job failed (details in the menu) |

The first line of the menu always says what the app is doing.

### Pick a template

When a transcript is ready, open the menu. Under **Summarize … meeting with:** click a template, for example **General Meeting**. The icon shows the hourglass while the summary is written.

- **Skip summary** keeps the transcript and writes no summary.
- **Open folder** opens the meeting's folder in Finder.
- **Summarize again with…**: under **Recent meetings**, open a meeting and pick a template. The same template replaces `summary.md`. A different template writes a second file, `summary-<template-file-name>.md`.
- **Retry transcription** or **Retry summary** appears when a step failed. Fix the cause (see Troubleshooting), then click it. A failed transcription keeps the audio, so nothing is lost.

You can record a new meeting while an earlier one is still being transcribed.

### Where the files go

| What | Where |
|---|---|
| Finished meetings | `~/Documents/MeetingNotes/<date>_<time>_meeting/` with `transcript.md` and `summary.md` |
| Audio while waiting for transcription | `~/Library/Application Support/MeetingRecorder/recordings/` (deleted after transcription) |
| Log file | `~/Library/Logs/MeetingRecorder/app.log` |
| Speech model | `~/.cache/huggingface/hub/` |

To open them:

```bash
open ~/Documents/MeetingNotes
open ~/Library/Logs/MeetingRecorder/app.log
```

### Quit

Click the menu-bar icon and choose **Quit** or control + Option + R.

## Customising

### Add a summary template

Templates are the `.md` files in the project's `templates/` folder. Each one has a short header and then the instructions for the model. Create a new file, for example `templates/one-on-one.md`:

```markdown
---
name: One-on-One
order: 30
description: Short notes for a 1:1 meeting
---
Write meeting notes with exactly these sections:

## Summary
2-4 sentences.

## Action Items
A bulleted list. Start each item with its owner ("Me" or "Them").
```

- `name` is the label in the menu. `order` sets the position (lower numbers first). `description` is shown when you hover over it.
- The new template appears the next time you open the menu. No rebuild or restart is needed.
- Files whose names start with `_` are not templates.
- The two included templates are `general-meeting.md` and `cohesity-gaia-discovery.md` (a sales-discovery example for one specific product; you can delete it or use it as a model).

### Names and jargon

Edit `vocabulary.txt` in the project folder. Put one term per line. You can list known misspellings after a colon, for example `Kubernetes: Cooper Netties`. Lines starting with `#` are comments. The terms help Whisper spell names correctly and fix near misses. Changes apply to the next transcription.

### Competitor check

A template with the header line `competitor_scan: true` checks its summary against the names in `templates/_competitors.txt` (one name per line). If a name shows up, the app asks the model once more to leave it out. If it is still there, the summary gets a warning at the top. The included list is empty.

### Notes folder

To save meetings somewhere else, create `~/Library/Application Support/MeetingRecorder/settings.env` with one line, for example:

```
NOTES_DIR=~/Notes/Meetings
```

## Troubleshooting

**No menu-bar icon.** Start the app with `open dist/MeetingRecorder.app`, not with Python. If the project is in Documents, look for a Documents access prompt (it may be behind other windows); the app waits for it. Check **System Settings > Menu Bar** and make sure MeetingRecorder is allowed in the menu bar.

**The app starts and closes at once.** Only one copy can run at a time. A second copy exits immediately. Look for the icon of the first copy, or check Activity Monitor for MeetingRecorder.

**The "Them" side of the transcript is empty, although audio was playing.** Open **System Settings > Privacy & Security > Screen & System Audio Recording**, and under **System Audio Recording Only** make sure MeetingRecorder is turned on.

**macOS asks for all permissions again after a rebuild.** The app was built without the certificate. Do step 9 if needed, and always build with `CODESIGN_IDENTITY="MeetingRecorder Local" scripts/build_app.sh`. You have to grant the permissions once more after the first signed build.

**The app stopped working after you moved or renamed the project folder.** The app uses the project folder and its `.venv` directly. Build it again in the new location (step 10). Also rebuild if you deleted and recreated `.venv`.

**The first transcription is very slow.** The first run downloads the speech model (about 3 GB). Later runs start much faster.

**The summary failed.** The menu shows a short message. Fix the cause, then click **Retry summary**. You do not need to restart the app after editing `bedrock.env`.

| Menu message | What to do |
|---|---|
| Missing BEDROCK_MODEL_ID (or AWS_REGION) in bedrock.env | Fill in the missing line in `bedrock.env` (step 11). |
| No AWS credentials: set keys or AWS_PROFILE in bedrock.env | Add a profile or access keys. |
| AWS credentials expired or invalid: refresh bedrock.env | Paste fresh keys (and session token). |
| AWS SSO session expired: run aws sso login | Run `aws sso login` in Terminal. |
| AWS_PROFILE not found in ~/.aws/config | Check the profile name. |
| BEDROCK_MODEL_ID must be an inference profile ID (us./eu./global.), not a base model ID | Use the inference profile ID, not the plain model ID. |
| BEDROCK_MODEL_ID not found in AWS_REGION: check both | The ID and region do not match. |
| No Bedrock access to this model: check IAM and model access | Your AWS user or role is not allowed to use this model. Ask your AWS administrator. |
| Bedrock busy or unavailable: retry later / Bedrock timed out: retry summary | Try again later. |
| Cannot reach Bedrock: check network and AWS_REGION | Check your internet connection and the region. |
| Transcript has no speech: nothing to summarize | Nothing was recorded. Check the microphone and permissions. |
| Bedrock rejected the request: see the log (or other "see the log" messages) | Open the log file for details. |

For anything else, look at the log: `open ~/Library/Logs/MeetingRecorder/app.log`.

## Privacy and consent

Recording a call may require telling the other participants or getting their consent, depending on where you and they are and on your employer's rules. Check what applies to you before you record.

## Developer notes

- Run the tests: `uv run python -m unittest discover -s tests -t .`
- `uv run python -m app` runs the app from Terminal without building, but on macOS 26 it gets **no menu-bar icon**. Use it only for debugging. It cannot run while the built app is running.
- `dist/MeetingRecorder.app` is a py2app alias-mode bundle: it runs the code and `.venv` in the project folder, so code, template and vocabulary changes need no rebuild. The capture helper (`helper/`, Swift) is built and copied in by `scripts/build_app.sh`.
- Layout: `app/` (menu-bar app, recorder, transcription, summary), `helper/` (Swift audio capture tool, see `helper/README.md`), `scripts/` (app build), `templates/` (summary templates), `tests/`, `vocabulary.txt`, `bedrock.env.example`.

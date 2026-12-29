# MotherBrain

A language model you own end to end: a sparse mixture-of-experts transformer,
a tokenizer it learns from your own text, a training loop, an incremental
patching system that versions every new thing it learns, and an HTTP server
that any IDE can talk to.

```
mb console    tell it what to do, interactively
mb status     what is on disk, and what to run next
mb bootstrap  fresh clone -> a loaded model, in one command
mb scale      what a configuration costs, before you build it
mb feed       put information in
mb prepare    learn a vocabulary from it
mb train      train the base model            -> v0
mb patch      learn new information           -> v1, v2, v3 ...
mb versions   the lineage
mb checkout   go back to any earlier version
mb chat       talk to it locally
mb export     write a shareable model file
mb cert       make a TLS certificate
mb serve      expose it to every IDE you own
```

## Start it

One word, from a fresh clone, with nothing set up:

```bash
./START                     # Linux, macOS, Termux
START                       # Windows (or double-click START.bat)
```

Double-clicking works too: `START.command` on macOS, `START.bat` on Windows.

The first run installs (once, a few minutes - torch is large), then starts
the board and dials you straight into it. Every run after that goes straight
to the board. There is no environment to activate and no flags to remember.

Anything you pass goes through to `mb start`:

```bash
./START --no-call           # just the board, no dialler
./START --open              # let the whole network call in
./START --port 2323         # a port that needs no privilege
./START --help              # everything else
```

`--open` is worth reading about in [Security](#security) before you use it:
telnet has no encryption and never did.

## Which Windows

The floor is set by Python and PyTorch, not by this code, so it is worth
stating exactly rather than claiming "Windows".

| | host the board | dial in | why |
| --- | --- | --- | --- |
| Windows 11 | yes | in colour | |
| Windows 10 | yes | in colour | ANSI in the console arrived in build 10586 |
| Windows 8.1 / 8 | no | **plain text** | PyTorch wheels need Windows 10 or newer |
| Windows 7 | no | no | Python 3.9 is the last version that supports it, and this needs 3.10 |

Dialling in is pure standard library - no PyTorch, no model - so an old
machine can be a terminal for a board hosted somewhere newer:

```
mb call <the machine running the board> --port 2323
```

On a console that cannot interpret ANSI, the client strips the escape
sequences instead of printing them: the board arrives monochrome and plain
rather than as a screenful of `[0;33m`. It says so once when it connects.

## Install

If you would rather install without starting anything - or `./START` failed
and you want to see why - that step on its own is:

```bash
sh scripts/install.sh       # handles the usual install failures
```

It installs the **CPU build of PyTorch by default** and only reaches for the
CUDA one when it finds a working NVIDIA GPU. That matters more than it sounds:
on x86_64 Linux, PyPI's `torch` depends on the whole CUDA runtime, which is
about **5.5GB installed** and useless without the card. It is the most common
reason an install fails — the disk fills, or the download never finishes.

The script checks free disk before downloading anything rather than after, and
names what went wrong when something does:

| variable | effect |
| --- | --- |
| `MB_CUDA=1` | force the CUDA build (needs ~6.5GB free) |
| `MB_CPU_ONLY=1` | force the CPU build (~1.5GB) |
| `PYTHON=python3.12` | use a specific interpreter |
| `VENV=/path/to/env` | put the environment somewhere else |

If your network blocks `download.pytorch.org`, where the CPU wheels live, the
script says so instead of quietly installing the 5.5GB build. Install torch
however you can and re-run it — it sees torch is present and skips that step.

or, if your Python is not externally managed:

```bash
pip install -e .
```

Either installs the dependencies **and** the `mb` command, so every example below
works from any directory. Without it you would get `No module named
motherbrain` outside the repository root.

```bash
pip install -e ".[dev]"      # plus pytest and httpx, to run the tests
```

`mb` finds your corpus and checkpoints by walking up from the current directory
for a workspace, the way git finds `.git`, so it works from a subdirectory too.
Override with `--corpus`/`--run`, or point everything at one directory with
`--workspace` (or `MB_WORKSPACE`).

**A clone is already runnable.** The base weights and every patch are
committed, so there is nothing to train and nothing to download:

```bash
git clone https://github.com/samus0123/MotherBrain
cd MotherBrain
sh scripts/install.sh
mb status          # READY — loaded v3
mb gui             # or: mb console, or: mb serve
```

`mb bootstrap` is only for starting a *new* lineage from your own corpus.

### If it will not start

Run the diagnostic and read the first two sections:

```bash
sh scripts/doctor.sh
```

It reports the branch, whether the files exist, the Python version, the
virtual environment, the dependencies, and then tries to start.

**The most common cause is the branch.** `main` holds only a LICENSE and a
README, so a plain `git clone` produces a directory with nothing to run in it:

```bash
git fetch origin
git checkout claude/massive-parameter-llm-mcs613
```

### If `pip install -e .` fails

Three causes account for almost all of it, and none are about this project.

**`error: externally-managed-environment`** — Debian 12+, Ubuntu 23.04+ and
Termux's proot images mark the system Python as managed by the OS (PEP 668), so
pip refuses to install into it. Use a virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
```

`scripts/install.sh` does exactly that, and checks the other two causes before
downloading several hundred megabytes to discover them.

**`No matching distribution found for torch`** — PyTorch publishes wheels only
for certain Python versions and platforms. A very new Python (3.14+) usually
has no wheel yet, and neither does Termux's own Python, which is why the
Android instructions install into a proot distro rather than Termux directly.
Check with `python3 -VV`, and install an older Python if needed:

```bash
apt install python3.12 python3.12-venv
PYTHON=python3.12 scripts/install.sh
```

**`No module named venv`** — `apt install python3-venv`.

**It downloads gigabytes, or runs out of disk.** On Linux x86_64, `pip install
torch` pulls the CUDA runtime — around 2.5GB — even with no GPU present. For a
CPU-only machine, ask for the CPU build instead:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

That is about a tenth of the size. ARM64 machines, phones included, get a
CPU-only wheel from PyPI anyway and need no flag.

**Running it needs only torch and numpy.** fastapi, uvicorn and pydantic are
imported only by `mb serve`, so a machine that cannot install a web stack can
still run the console:

```bash
pip install torch numpy
python3 -m motherbrain.cli console
```

You do not have to install the package at all. From the repository root,
everything works as a module once the dependencies are present:

```bash
pip install -r requirements.txt      # or: apt install python3-torch python3-numpy
python3 -m motherbrain.cli console
```

That is the same program; `mb` is only a shortcut that works from any
directory.

## Quick start

Already installed, and want the pieces rather than `./START`:

```bash
mb start                        # board + browser front-end + dial in
mb bbs                          # just the board
mb call localhost --port 2323   # just the dialler
```

Or to train one from your own text instead of using the shipped v5:

```bash
mb feed ./my-notes ./src        # anything textual
mb prepare --vocab-size 4096
mb train --preset micro --steps 400 --batch-size 16 --seq-len 256
mb chat --prompt "hello"
mb serve            # 127.0.0.1 by default
```

## The opening menu

```
What would you like to do?

  1  Tell MotherBrain what kind of program to make    (text or voice)
  2  Tell MotherBrain what to do                      (text or voice)
  3  Teach MotherBrain something new
  4  Apply new knowledge as a patch (update)
  5  Run the GUI                                      (a window, not this)

choose [1-5, default 2]
```

All three faces open on the same four things to do — the terminal
(`mb console`), the window (`mb gui`), and the browser (`mb serve`, then `/`).
The terminal carries a fifth: it is the only one of the three that can hand
you a window, so option 5 opens one.

**1 — what kind of program to make.** Describe it in plain words. The
description becomes a docstring and its own words become the function name,
because a base model continues context and cannot be told what to write. You
get the code, then choose whether to save it and whether to run it. It is
plausible Python, not working Python: read it first.

**2 — what to do.** An instruction: `make`, `run`, `write`, `find`, `delete`,
`list`, or `sh` for any shell command. Anything the command table does not
recognise is a prompt, and the model continues it. Parsing is deterministic —
the model is never asked to interpret an instruction.

Options 1 and 2 each ask **text or voice**, and only when the machine can
actually do voice. Where it cannot, they say why and use text. Teaching and
patching never ask, because they are not conversations.

**3 — teach it something new.** Type, paste, or give a path. This *stores* it.
The model is unchanged, and the console says so rather than leaving the
impression that feeding was enough.

**4 — apply new knowledge as a patch.** This is where text on disk becomes
part of the model: new experts are trained on it, the parameter count grows,
and the version ascends.

```
v1 -> v2
  applied    1 document(s), 20 tokens
  grew       28.32M -> 37.76M (+9,440,264 parameters)
  loss       3.685 -> 0.090 on the new material
  in effect  the model now serving is v2
```

Learning and applying are separate steps because they are separate things.

**5 — run the GUI.** The same four things, in a window instead of this
terminal. `mb console --mode gui` goes straight there, and so does `mb gui`.
The console hands over rather than running both: whatever the window returns
is what the command returns. On a machine with no display or no Tkinter it
falls back to the browser, as `mb gui` does.

Applying also writes the merged model to `models/motherbrain.pt`. What makes
an ascent durable in the repository, though, is the **patch** in
`runs/default/patches/` — about 19MB, and committed. A merged model passed
GitHub's 100MB limit at v3 and was never coming back under it, so the base is
committed once and each version is committed as its patch. A clone rebuilds
the current version from the two.

## Text, voice, or teach it something

Both consoles ask how you want to start: **text**, **voice**, or **teach it**
— feed it something before you begin.

Choosing to teach it takes the information first, then offers to learn it
immediately, because the gap between those two is the thing people most often
miss: feeding stores text in the corpus, and a patch is what puts it into the
weights.

```
text, voice, or feed it something? [text] feed
Paste or type what MotherBrain should learn.
A file or directory path works too. Blank line to finish.

  the deploy key rotates on Fridays

added 1 document(s), 33 characters. 1 waiting to be learned.
learn it now? this grows the model [Y/n]
```

Say yes and it grows a version before dropping you at the prompt; say no and it
stays in the corpus until you run `/grow`.

In the browser, voice is real: recognition and synthesis come from the
browser's own Web Speech API, so there is no dependency and no service of ours
in the loop — audio stays between you and the browser, which asks for
microphone permission itself. Press **speak** (or hold ctrl), say a prompt or
an instruction, and replies are read back. Typing keeps working throughout.

The two halves are detected separately, because they are separate: Firefox can
speak but not listen, so it is offered voice-out with dictation disabled rather
than a promise it cannot keep. A browser with neither gets the option greyed
out and told why.

```bash
mb console                 # asks
mb console --mode feed     # straight to feeding
mb console --mode text     # skips the question
mb console --mode voice
```

In the terminal there is no equivalent guarantee — voice needs a microphone, an
audio stack, and software to drive them — so `mb console` detects what is
actually installed (`say`, `espeak-ng`, `pyttsx3`, `SpeechRecognition`) and
falls back to typing with the reason printed:

```
voice is unavailable here: no speech synthesis (install espeak-ng, or
pyttsx3); no speech recognition (pip install SpeechRecognition PyAudio)
using text.
```

None of that is installed as a dependency. Speech is optional, and a model you
can only talk to would be worse than one you can also type at.

## Making it do things

The console does more than print. In the terminal:

```
> /make a script that renames files -> tools/rename.py
────────────────────────────────────────────────────────────
def make_script_renames(
    path: str,
    ...
────────────────────────────────────────────────────────────
written to tools/rename.py
run it? it was written by a 25M model [y/N] y
running tools/rename.py ...
────────────────────────────────────────────────────────────
SyntaxError: unterminated triple-quoted string literal
────────────────────────────────────────────────────────────
exit code 1  (it failed, which is usual for code this model writes)
```

| command | what it does |
|---|---|
| `/make <what> [-> file]` | writes a program, saves it, offers to run it |
| `/run <file>` | runs a python file and shows its output |
| `/write <file> [text]` | writes a file, asking for the text if not given |
| `/find <pattern>` | searches the files here |
| `/sh <command>` | runs a shell command, after confirming |
| `/delete <file>` | deletes a file, after confirming |
| `/ls [dir]` | lists files |
| `/cat <file>` | shows a file |
| `/see <image> [prompt]` | looks at an image |

Choosing option 1 or 2 opens with what you can ask for, rather than a bare
prompt:

```
Tell me what to do. For example:

  make a script that renames files      write code, save it, run it
  write notes.txt                       create a file
  find TODO                             search the files here
  run script.py                         run it and show the output
  list files                            what is here
  sh git status                         any shell command
  <anything else>                       the model continues it
```

Plain English works for all of them — "search for TODO", "remove old.txt",
"list files". Anything the table does not cover is treated as a prompt and
continued by the model.

**Two things are worth being exact about.**

*The model does not choose the action.* Your command does. MotherBrain is a
base model over source code: it cannot follow an instruction, so `/make` uses
it for the one thing it can do — continue text — and everything else is
ordinary Python doing what you asked. A console that claimed the model decided
would be theatre.

*These never work over the network.* `/make`, `/run`, `/ls` and `/cat` write
files and execute code. In your own terminal that is no more than your shell
already allows. Reached over HTTP it would be remote code execution against
whoever is serving the model, so the server refuses them outright rather than
guarding them — there is no configuration of that which is safe to expose.

## Telling it what to do

`mb console`, or the page `mb serve` puts at `/`, is one place to type both
prompts and instructions:

```
> how big are you
  version      v1
  parameters   25.18M total · 15.75M active/token
  shape        8 layers · d_model 384 · 1 experts/layer
  pending      1 document(s) not yet learned

> learn that the deploy key rotates on Fridays
added 44 characters; 1 document(s) waiting. run /grow to learn them.

> grow
v1 -> v2: 25.18M -> 34.62M params, loss 3.402 -> 0.094

> def softmax(x, axis=-1):
    if not isinstance(x, np.ndarray):
        return x.shape[0]
    return x
```

Commands are `/learn`, `/grow`, `/train`, `/versions`, `/version`, `/checkout`,
`/status`, `/scale`, `/export`, `/help`; a fixed set of plain phrasings mean
the same things ("learn that …", "grow yourself", "how big are you", "list
versions", "roll back to 1"). Anything unrecognised is treated as a prompt and
completed by the model.

**The parsing is a lookup table, not the model.** MotherBrain is a base
language model trained on source code: it completes text and cannot follow
instructions. A console that claimed to understand them would be theatre. So
the table is small, literal, and refuses rather than guesses - `/checkout`
without a version is an error, and "learning rates matter" is a prompt, not an
instruction to learn something.

## Windows 10 and 11

Open PowerShell in the folder you want it in, then:

```powershell
git clone https://github.com/samus0123/MotherBrain
cd MotherBrain
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
powershell -ExecutionPolicy Bypass -File scripts\gui.ps1
```

`-ExecutionPolicy Bypass` is needed because Windows refuses to run downloaded
scripts by default. It applies to that one command and changes nothing
permanently.

Windows needs less care than Linux does. The python.org installer includes
Tkinter, so the window opens with nothing extra, and PyPI's torch wheel for
Windows does not drag in the CUDA runtime the way the Linux one does — no
5.5GB surprise. The one thing that does go wrong is Python not being on PATH:
tick **"Add python.exe to PATH"** during setup, or the scripts cannot find it.

After that, either of these works from the MotherBrain folder:

```powershell
.venv\Scripts\mb.exe gui        # the window
.venv\Scripts\mb.exe console    # the terminal
.venv\Scripts\mb.exe serve      # then open http://127.0.0.1:8000
```

If something fails, `scripts\doctor.ps1` reports what is missing.

## Starting the window

```bash
mb gui
```

It opens a window where it can, and where it cannot — no Tkinter, no display,
SSH, a headless box — it serves the same four options to your browser and
opens it for you. There is no machine where this prints an error instead of
giving you a MotherBrain. `--web` skips straight to the browser; `--no-web`
insists on a window and fails if there is not one.

If you would rather see what is wrong than have it worked around:

```bash
sh scripts/gui.sh
```

That checks the four things that stop `mb gui` working and says which one it
is: a checkout older than the window command (it updates itself), MotherBrain
not installed, Tkinter missing — Debian, Ubuntu and Kali ship it separately as
`python3-tk` — or no display, which is SSH without X forwarding or a headless
machine. In that last case it points you at `mb serve` and a browser.

`mb gui` directly works too, once those are in place.

## Reaching it from another machine

```bash
mb gui --network
```

It serves the same four options to your network and prints an address you can
type into a phone or another laptop, with a key already in the link:

```
  on this machine   http://127.0.0.1:8000?key=jsk4VpIL...
  from anywhere     http://192.168.1.42:8000?key=jsk4VpIL...

  key               jsk4VpIL...
  generated for this run, and already in the links above.
  it is not saved: the next run makes a new one.
```

The key is generated rather than demanded. Refusing outright teaches people to
pass `--insecure`, which is worse than handing them a good key — so the
friendly path is the safe one and there is nothing to choose between.
`--api-key` sets your own, `--host` picks an interface, and `--insecure`
allows no key at all, deliberately.

It is **plaintext**. Anything fed or generated crosses the network in the
clear, key included. On a network you do not control, run `mb cert` and serve
with `mb serve --tls-cert --tls-key` instead.

## How do I run it?

Two commands, from a clean clone. The weights are committed, so there is
nothing to train first:

```bash
pip install -e .        # installs deps and the `mb` command
mb                      # the menu; or mb gui, or mb bbs
```

`mb` with no command opens the console menu. So does `python -m motherbrain`,
which needs nothing installed at all — useful on a machine you have just
copied the directory to.

| command | what you get |
| --- | --- |
| `mb` / `mb console` | the five options, in this terminal |
| `mb gui` | a desktop window: the same options as buttons, voice, images |
| `mb bbs` | a 1980s bulletin board, on telnet. `telnet 127.0.0.1 23` |
| `mb serve` | HTTP for your IDEs, and a browser console at `/` |
| `mb infer` | many prompts at once, batched, with the throughput printed |
| `mb doors` | the board's ten door games, at your own keyboard |
| `mb start` | the board, the browser front-end, and a call, in one command |
| `mb call` | a telnet client, for machines that ship without one |
| `mb usb` | the whole thing, portable, on a drive |
| `mb languages` | which programming languages it has actually read |
| `mb self` | what it can establish about itself, and what it cannot |
| `mb chat` | one prompt, one completion, nothing else |
| `mb status` | what is on disk and what to run next |

On Windows the same four, without installing:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
powershell -ExecutionPolicy Bypass -File scripts\gui.ps1     # the window
powershell -ExecutionPolicy Bypass -File scripts\bbs.ps1     # the board
```

`mb bootstrap` is a different thing: it starts a **new** lineage from your own
corpus, replacing the committed one. You want it only if you are training your
own base rather than continuing this one.

A freshly bootstrapped model is barely trained and will emit mostly whitespace
and fragments — `mb chat` frames its output and reports a token count so you
can tell it ran rather than failed, and warns when the step count is too low
to expect anything coherent. `mb train --steps 2000 --resume` is what fixes
that.

## How do I load it?

Run `mb status` — it inspects what is on disk and tells you which situation
you are in and what to run next.

**On a machine that has already trained:**

```bash
mb chat      # loads the current version, interactively
mb serve     # loads it and serves it to your IDEs
```

Both load the *current version*: the base checkpoint with patches 1..N applied.
`mb checkout v1` changes which version that is.

**On a fresh clone, `mb console` and `mb chat` just work.** The clone carries
`models/motherbrain.pt`, and both fall back to it when there is no training
checkpoint — so a clone runs the trained model without training anything.

`mb train`, `mb patch` and `mb grow` do need a checkpoint, because they
continue training rather than only running the model.

**If you want to train your own base,** `checkpoint.pt` holds the
weights and is far too large to commit, so a clone carries the code, the
tokenizer, the manifest and the patches — but no base model. One command fixes
that:

```bash
mb bootstrap        # feed -> prepare -> train -> ready
```

Or download the `motherbrain-base-checkpoint` artifact from a CI run into
`runs/default/`, which gives you the exact base the committed patches belong to.

Loading a lineage against the wrong base is refused rather than silently
applied, and training a new base drops the patches that no longer apply:

```
note: dropped 3 patch(es) trained against the previous base checkpoint:
      v1 (500af452), v2 (859de298), v3 (989d8cdc)
```

## Sharing a trained model

A training checkpoint carries optimizer state, weighs several times what the
weights alone do, and loads through pickle. `mb export` writes the model
instead: fp16 weights with the config and tokenizer embedded as JSON.

```bash
mb export --out models/motherbrain-15m.pt
mb chat --model models/motherbrain-15m.pt      # runs it directly
```

The result is roughly a sixth the size of the checkpoint, self-contained, and
loads under `torch.load(weights_only=True)` — no code executes when you open
one, which is what makes it safe to hand to someone else. This is also how a
trained model survives a machine: checkpoints are gitignored, exports are
small enough to keep.

## Running it from your own drive

MotherBrain does not have to live in a checkout. `mb workspace` copies a
complete, self-contained one onto any disk — the base the patches apply to,
the patches, the manifest, the tokenizer, and a merged model of the current
version:

```bash
mb workspace /media/usb/MotherBrain
```

```
workspace  /media/usb/MotherBrain
  models/motherbrain-base.pt                       50.6 MB
  runs/default/versions.json                        0.0 MB
  runs/default/patches/0001-e22273f6.pt            18.9 MB
  runs/default/patches/0002-f487c08f.pt            18.9 MB
  runs/default/patches/0003-c1dce65e.pt            18.9 MB
  models/motherbrain.pt                           107.2 MB
  total                                           214.7 MB
```

The corpus is left behind unless you pass `--with-corpus`; it is the largest
thing here and is only needed to *learn* something new, not to run. Then point
anything at it:

```bash
mb gui       --workspace /media/usb/MotherBrain
mb console   --workspace /media/usb/MotherBrain
mb serve     --workspace /media/usb/MotherBrain --host 0.0.0.0
```

or set it once, and every command follows:

```bash
export MB_WORKSPACE=/media/usb/MotherBrain     # Windows: setx MB_WORKSPACE ...
```

**Hosting from the drive.** `mb serve --host 0.0.0.0` makes it reachable from
every machine on your network, and it will refuse to do that without an API
key unless you insist:

```bash
MB_API_KEY=$(openssl rand -hex 32) mb serve \
    --workspace /media/usb/MotherBrain --host 0.0.0.0
```

Patches applied while serving are written back to the drive, so the drive
holds the lineage and the checkout is not involved at all. Add `--tls-cert`
and `--tls-key` (see **Serving over HTTPS**) before letting it off your own
network — without them, everything fed and generated crosses in the clear.

A model resolves against the run directory's own neighbourhood first, so a
workspace on a drive always loads *that* drive's model, never whichever
checkout you happened to type the command from.

## How do I feed it new information?

Four ways, all landing in the same corpus and all producing a new version.

**1. The command line.** Files, whole directories, or literal text:

```bash
mb feed ./docs ./notes.md "The deploy key rotates on Fridays."
mb patch --steps 150      # -> v1
```

**2. Over HTTP, from anywhere:**

```bash
curl -X POST http://your-host:8000/feed \
  -H 'Content-Type: application/json' \
  -d '{"text": "Postgres runs on port 6543 in staging."}'
```

With the server started normally (auto-patch on), that is the whole procedure.
The text is queued, and once feeding goes quiet the model trains a patch and
promotes itself to the next version without being asked.

**3. The web UI.** Open `http://your-host:8000`, use the **Feed** tab.

**4. Git.** Commit a file to `corpus/inbox/` and the CI pipeline does the rest —
see below.

Feeding stores text. *Training* is what absorbs it; with auto-patch on, the
second follows the first by itself.

## Sight

MotherBrain reads images as well as text. The transformer consumes a sequence
of vectors: text becomes vectors by looking words up in a table, and an image
becomes vectors by cutting it into square patches and projecting each one.
After that the model cannot tell them apart — one sequence, two sources.

```bash
mb chat --image photo.png --prompt "the picture shows"
```

or in the console:

```
> /see photo.png what is in it
looking at photo.png (64 patches) ...
```

The encoder is its own small vision transformer rather than extra layers of
the language model, so an image is understood before it is handed over. Its
parameters are counted exactly, like everything else:

```
  sight                48 layers x 4096, 448px in 784 patches (9.754B params)
```

Two properties worth stating:

* **Sight is additive.** With `vision_layers = 0` there is no tower, no extra
  parameters, and the forward pass is exactly what it was. A text-only model is
  untouched by any of this, and a test asserts it.
* **Sight is not free the way experts are.** Only `n_experts_per_token` experts
  run for a token, but *every* parameter of the vision tower runs for every
  image. Growing the experts costs nothing per token; growing the eyes costs
  the full amount.

The `mother` preset now sees at a matching scale — 448px in 784 patches through
a 48-layer tower, 9.75B parameters of sight inside 1157T total. `micro-vision`
is the same idea small enough to train here.

**The honest gap:** the architecture is built and tested, and the committed
model has no vision tower because training one needs image-text pairs, which
this project has none of. `mb chat --image` against a text-only model says so
rather than pretending. Feeding it paired data and training the tower is real
work that has not been done.

## Growing as it learns

By default every patch makes the model **larger**. New experts are appended to
every feed-forward layer, only those are trained, and the parameter count rises
with each version and never falls:

```bash
mb feed "the deploy key rotates on Fridays"
mb patch                       # -> v1, and the model is bigger than it was
```

```
v0 -> v1   patch 4f2a91c0
  learned      1 docs, 48 tokens
  grew         +1 expert(s) per layer, +9,437,184 parameters
  size         15.74M -> 25.17M
```

Two properties make that safe rather than merely impressive:

* **Growth is a no-op at birth.** A new expert's output projection starts at
  zero and its router bias at -1e9, so it cannot be selected and contributes
  nothing. The grown model computes exactly what it did before, bit for bit -
  learning a new fact cannot silently damage what was already known. Training
  is the only thing that makes it diverge.
* **Compute does not grow with it.** Only `n_experts_per_token` experts run for
  any token, so a model that has grown through fifty versions costs the same
  per token as it did at version one. That is precisely why the parameter count
  can be allowed to run away, and it is the same mechanism behind the `mother`
  preset's quadrillion parameters.

A dense model has no experts to append to, so the first patch converts its
feed-forward layers into MoE layers: the existing dense FFN becomes an
always-on shared expert, which preserves its behaviour exactly, and the new
routed experts are added alongside.

`mb patch --mode lora` keeps the old behaviour - a low-rank delta that teaches
the model something new without changing its size - when growth is not wanted.
`--grow N` adds N experts per layer instead of one.

## Versions

New information never retrains the model from scratch. It trains a **patch**: a
small low-rank delta, learned while the existing weights stay frozen. Applying
a patch mints the next sequential version.

```
v0  base checkpoint          (mb train)
v1  = v0 + patch-0001        the operating notes you fed it
v2  = v1 + patch-0002        the API docs you fed it next
```

```bash
mb versions
mb checkout v1     # any earlier version, exactly
```

A LoRA patch is under a megabyte. A growth patch is not: it carries whole new
experts, so against the 15.7M model it is 19MB at half precision and gets
larger as the model does. Patch binaries are therefore kept out of git -
committing one per version is unbounded - while `versions.json`, the record of
what was learned and how much the model grew, is small and does live there.
The distributable artifact is the exported current model in `models/`.

A patch is a delta against *particular* weights, so the manifest records a
fingerprint of the base checkpoint it was built on. Loading a lineage whose
base does not match refuses loudly instead of applying deltas to the wrong
weights, and retraining the base drops the now-meaningless patches and says so.
This matters in practice: the base checkpoint is too large to commit, so a CI
run that rebuilds it from scratch produces different weights than your laptop
did, and without the fingerprint the committed patches would be applied to it
silently.

Three details make this work rather than merely run:

* **Replay.** Training only on new text makes a model forget the old text. Each
  patch trains on a mixture of the new information and a sample of everything
  before it.
* **A frozen, byte-level vocabulary.** New information can use words the base
  corpus never contained, with no vocabulary surgery and no unknown tokens.
* **Base fingerprinting.** Patches are refused unless the base they were
  trained against is the one loaded.

Observed on the run in this repository — 2 documents, 252 tokens, rank 8,
224k trainable parameters, 150 steps, about a minute on 4 CPU cores:

```
v0 -> v1   loss on the new material 6.25 -> 1.26

  prompt: "The mother preset has"
  v0:  " a string of the\n#      "
  v1:  " 1157\ntrillion total parameters and acti"
```

## Use it from your IDE

MotherBrain speaks the two protocols editors already support, so no editor
needs a MotherBrain-specific plugin — you point it at a base URL.

```bash
mb serve --host 0.0.0.0 --port 8000
```

| Protocol | Base URL | Endpoints |
|---|---|---|
| OpenAI | `http://host:8000/v1` | `/models`, `/chat/completions`, `/completions`, `/embeddings` |
| Ollama | `http://host:8000` | `/api/tags`, `/api/chat`, `/api/generate`, `/api/embeddings` |

Streaming works in both framings. The model reports itself as `motherbrain`.
Set `--api-key` and it accepts either `X-API-Key` or `Authorization: Bearer`,
which is what OpenAI-compatible clients send.

**Continue (VS Code, JetBrains)** — `~/.continue/config.json`:

```json
{ "models": [{ "title": "MotherBrain", "provider": "openai",
               "model": "motherbrain", "apiBase": "http://host:8000/v1",
               "apiKey": "your-key" }],
  "tabAutocompleteModel": { "title": "MotherBrain", "provider": "openai",
                            "model": "motherbrain",
                            "apiBase": "http://host:8000/v1" } }
```

**Zed** — `settings.json`:

```json
{ "language_models": { "openai": { "api_url": "http://host:8000/v1",
                                   "available_models": [
                                     { "name": "motherbrain",
                                       "max_tokens": 2048 }] } } }
```

**Cline / Roo / Kilo (VS Code)** — provider *OpenAI Compatible*,
base URL `http://host:8000/v1`, model `motherbrain`.

**Anything that supports Ollama** (JetBrains AI Assistant, Obsidian, many
others) — point the Ollama host at `http://host:8000`; `/api/tags` advertises
`motherbrain:latest`.

**Neovim / Emacs** — any OpenAI-compatible plugin (avante, gp.nvim, gptel):
set the base URL to `http://host:8000/v1`.

**aider, llm, the openai SDK:**

```bash
aider --openai-api-base http://host:8000/v1 --openai-api-key x --model motherbrain
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://host:8000/v1", api_key="your-key")
print(client.chat.completions.create(model="motherbrain",
      messages=[{"role": "user", "content": "hello"}]).choices[0].message.content)
```

Editors cancel in-flight completions on nearly every keystroke, so the server
never holds a lock across a response; abandoned streams cannot wedge it, and
concurrent requests are served in parallel.

## Serving over HTTPS

Generate a certificate and serve TLS. Anything fed over a plaintext connection
crosses the network in the clear — including the API key — so use HTTPS for
anything that leaves the machine.

```bash
mb cert --host your-hostname-or-ip
mb serve --host 0.0.0.0 \
  --tls-cert certs/server.crt --tls-key certs/server.key \
  --api-key "$(python -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  --allow-path ./corpus
```

`mb cert` writes a self-signed pair (key mode 600) and prints its SHA-256 so
clients can pin it. A self-signed certificate encrypts the link but does not
prove identity: clients will warn, and `curl` needs `-k` or `--cacert`. For a
public hostname use a real certificate (Let's Encrypt) or put MotherBrain
behind a reverse proxy that terminates TLS.

Point IDEs at `https://host:8443/v1` rather than `http://`.

## Security

There is no such thing as 100% secure, and any component that claims it is
lying to you. What MotherBrain does is close the holes this design actually
has, and fail closed rather than open:

| Control | Behaviour |
|---|---|
| Path ingestion | `/feed` accepts a filesystem path only inside `--allow-path` roots. **Off entirely by default.** |
| Credential files | `.ssh`, `.env`, `.netrc`, `*.key`, `*.pem` and friends are refused even inside an allowed root. |
| Authentication | `--api-key`, compared in constant time, accepted as `X-API-Key` or `Authorization: Bearer`. |
| Public bind | Binding a non-loopback interface **without** a key is refused outright unless you pass `--insecure`. |
| Default bind | `127.0.0.1`. Exposing the server is a deliberate act. |
| Transport | `--tls-cert`/`--tls-key`; a plaintext public bind warns loudly. |
| Rate limiting | Token bucket per client address, `--rate-limit` (default 120/min). |
| Body size | Requests over 8MB rejected with 413; `/feed` text capped separately. |
| Headers | `nosniff`, `DENY` framing, `no-referrer`, `no-store`. |
| CORS | Credentials never accepted cross-origin; restrict with `--allow-origin`. |
| Secrets in git | `certs/`, `*.key`, `*.pem` are gitignored. |

The sharpest edge is the first row, and it is worth being explicit about why.
`/feed` reads files into the corpus; the corpus is training data; training data
can be recovered through generation. An unrestricted path parameter is
therefore not merely a file read — it is a file read whose output can be
extracted later by anyone allowed to prompt the model. That is why path
ingestion is disabled by default and confined to an allowlist when enabled.

What is still on you:

* **Trust the weights you load.** `torch.load` on a base *checkpoint* uses
  Python pickle and can execute code, because checkpoints carry config
  objects. Patches and `mb export` files both load with `weights_only=True`
  and are safe to accept from elsewhere; raw checkpoints are not, so only
  load ones you produced or trust.
* **Anything you feed can come back out.** Do not feed secrets to a model that
  other people may prompt.
* **A self-signed certificate is not identity.** Pin the fingerprint, or use a
  real CA.
* **Auto-patch means untrusted input becomes training data.** With `/feed` open
  to a network, whoever can reach it can steer the model. Keep the API key
  secret, or run with `--no-auto-patch` and patch deliberately.
* Rate limiting is per process and in memory; it is not a substitute for a
  real gateway if you are genuinely exposed to the internet.

## Running it on Windows

Windows 10 and 11 both work; nothing here is version-specific. Install Python
from python.org (tick **Add python.exe to PATH**), then in PowerShell:

```powershell
git clone https://github.com/samus0123/MotherBrain
cd MotherBrain
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

`start.ps1` is the Windows twin of `start.sh`: it fetches the code if missing,
finds a Python (`py -3`, `python`, `python3`), creates `.venv`, installs, and
launches — stopping at whichever step fails and naming it. If it will not
start, `scripts\doctor.ps1` reports the branch, files, Python, virtual
environment and dependencies in one go.

By hand:

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .
.venv\Scripts\mb console
```

`\Scripts\` rather than `/bin/` is the only path difference from Linux.

**Voice works with nothing installed.** Windows ships System.Speech, which
MotherBrain reaches through PowerShell, so option 2 reads replies aloud out of
the box. Dictation still needs `pip install SpeechRecognition PyAudio`; the
browser console at `/` has both through Chrome or Edge and needs neither.

**Use Windows Terminal** rather than the old `cmd.exe` window. The console asks
for UTF-8 so it will not crash on the legacy code page, but box-drawing
characters may render as `?` there.

**PyTorch's default Windows wheel is CPU-only**, about 200MB, so the 2.5GB
CUDA download that Linux x86_64 pulls is not a concern and no `MB_CPU_ONLY`
flag is needed.

**`mb cert` needs openssl**, which Windows does not ship. Either
`winget install ShiningLight.OpenSSL`, or use Git Bash which includes it, or
supply your own certificate. The command says so rather than failing opaquely.
Note also that the private key it writes cannot be locked down with `chmod` on
Windows — its permissions are whatever the folder grants.

**WSL** works too, and there the Linux instructions apply unchanged.

I have no Windows machine, so unlike the Linux path these are not verified end
to end: the encoding fix and the speech detection are covered by tests, and the
PowerShell scripts are written carefully but untested on real Windows.

## Running it on Termux (Android)

PyTorch publishes no Termux-native wheels, so install into a proot distro,
where the ordinary Linux aarch64 wheels work:

```bash
pkg install proot-distro
proot-distro install debian
proot-distro login debian

apt update && apt install -y python3 python3-pip python3-venv git
git clone <this-repo> && cd MotherBrain
scripts/install.sh
.venv/bin/mb console
```

`python3-venv` matters: Debian's proot image marks its Python as externally
managed, so installing without a virtual environment fails with
`externally-managed-environment`. The script creates one.

The clone already contains a trained model, so there is nothing to train
before it will answer:

```bash
.venv/bin/mb chat --model models/motherbrain.pt --prompt "def softmax(x):"
```

For voice, serve it and open the page in Chrome on the phone — Android Chrome
supports the Web Speech API, while the Termux terminal has no speech backends:

```bash
.venv/bin/mb serve --host 0.0.0.0
```

Then reach it at `http://localhost:8000` from the phone's browser, or from
anything on the same network. Training on a phone is realistic only for the
`micro` preset; a phone is a fine place to *serve* and *feed*, and a poor place
to train.

If that is more trouble than it is worth, the simpler answer is that MotherBrain
is already a network service: run `mb serve` on a real machine and use Termux
purely as a client (`curl`, or any OpenAI-compatible app).

## Learning automatically, through CI/CD

`.github/workflows/apply-information.yml` closes the loop. Commit a file to
`corpus/inbox/`, or paste text into the Actions **Run workflow** box, and the
pipeline feeds it, trains the patch, mints the next version, commits the patch
plus `versions.json`, and moves the source file to `corpus/learned/`.

Because patches are small, **the model's version history is the git history** —
one commit per version, each with the information that produced it. Runs are
serialised by a concurrency group, so versions stay strictly sequential.

The base checkpoint is cached rather than committed; the first run trains it.

## Scale

MotherBrain is a mixture-of-experts model, which is what lets the parameter
count grow without per-token compute growing with it. Total parameters scale
with the expert count; only `n_experts_per_token` of them run for any token.

```
$ mb scale --preset mother
  total parameters     1157T  (1,156,907,161,374,720)
  active per token     6.93T  (0.599% of total)
```

| preset | total | active/token | note |
|---|---|---|---|
| `micro` | 5.5M | 5.5M | trains on a laptop in minutes |
| `small` | 32M | 32M | |
| `small-moe` | 170M | 67M | |
| `medium` | 2.4B | 491M | one good GPU |
| `large` | 147B | 16.8B | multi-GPU |
| `titan` | 5.6T | 209B | cluster |
| `leviathan` | 137T | 2.7T | |
| `mother` | 1157T | 6.9T | larger than any model ever trained |

`configs/mother.json` is the committed definition of that model. The shape is
not just arithmetic: one attention block at mother's true width instantiates
here as 922,746,880 real parameters and runs a real forward pass, matching the
analytic prediction exactly (`tests/` asserts both). What needs a datacenter is
assembling 160 layers of them alongside 2048 experts apiece.

`mb scale` prints the arithmetic honestly, including what it would actually
take:

```
  weights+optimizer need ~16,196,700 GB, so ~202,459 80GB GPUs just to hold it.
  a compute-optimal run is ~138.6T tokens, ~4,001,691,400 GPU-hours.
  on 202,459 GPUs at full utilisation that is ~2.3 years of wall-clock training.
```

So: the architecture and the accounting are real and the counts are exact —
`tests/` verifies the analytic formula against actually-instantiated models.
Training the largest presets is a datacenter procurement problem, not a
software one. Everything up to `medium` trains on hardware you have.

For the practical inverse — the largest model your actual hardware can hold —
ask it directly:

```bash
mb scale --fit-gpus 8              # largest config that fits on 8 x 80GB
mb scale --fit-gpus 1 --gpu-gb 24  # ...or on one 24GB card
```

It grows the expert count until the weights plus optimizer state stop fitting,
steps down to a smaller shape when the requested one cannot fit at all, and
says plainly when nothing fits rather than returning a configuration that does
not.

```
              1 x 24GB   medium-fit-1x24gb        1.321B
              8 x 80GB   large-fit-8x80gb         42.73B
           1024 x 80GB   titan-fit-1024x80gb       5.62T
```

## Architecture

Decoder-only transformer, in the shape current frontier models use:

* RMSNorm, pre-norm residual blocks
* Rotary position embeddings (RoPE)
* Grouped-query attention (`n_kv_heads` ≤ `n_heads`), with a KV cache
* SwiGLU feed-forwards
* Sparse MoE with top-k routing, optional always-on shared experts, and a
  load-balancing plus router z-loss so routing does not collapse
* Byte-level BPE tokenizer trained on your corpus — no unknown tokens, ever
* Weight tying, GPT-2 style depth-scaled initialisation

## Layout

```
motherbrain/
  config.py      shapes, presets, exact parameter accounting, feasibility
  tokenizer.py   byte-level BPE, trained incrementally on your corpus
  model.py       the transformer
  data.py        ingestion, corpus on disk, memory-mapped token streams
  train.py       training loop, checkpoints, resume
  patches.py     patches, replay, sequential versions
  growth.py      adding experts so each version is larger than the last
  server.py      HTTP API, auto-patcher, web UI
  api_compat.py  OpenAI and Ollama protocol surfaces
  security.py    path confinement, auth, rate limiting, exposure checks
  commands.py    parsing what you tell it to do
  voice.py       speech backends for the terminal, and what to say without one
  vision.py      the image encoder, and how a picture becomes tokens
  cli.py         the mb command line
configs/         mother.json, and the model actually being trained
tests/           49 tests
.github/workflows/apply-information.yml   the automatic learning pipeline
```

## The trained model

`models/motherbrain.pt` is a real trained model, committed to this repository.
A clone can run it immediately:

```bash
mb chat --model models/motherbrain.pt --prompt "def softmax(x, axis=-1):"
```

It is v1: a 15.7M-parameter base trained for 4,000 steps (24.6M tokens) on a
53.2M-token corpus of Python source, grown to 25.18M parameters by one growth
patch. 56.8MB of fp16 weights against a 181MB training checkpoint, loaded with
`weights_only=True` so opening it executes no code.

```
step   200   val loss 5.94   perplexity 381
step  1000   val loss 4.48   perplexity  89
step  2000   val loss 3.29   perplexity  27
step  3600   val loss 2.80   perplexity  16.4   <- best
step  4000   val loss 2.82   perplexity  16.7
```

A 23x improvement in validation perplexity, on a held-out split. What it
writes:

```python
    if not isinstance(x, np.ndarray):
        return x.shape[0]
    return x


def _to_int(
```

Syntactically valid, idiomatic Python: a type guard, correct returns, correct
spacing before a new definition. What it does not write is *correct* code, and
at this size it will not. It is a real language model that has learned the
shape of Python from 53M tokens; it is not a coding assistant. Scale and
corpus are the only cure, and `mb train` is how you apply them.

## Starting it

One command:

```bash
mb start
```

That starts the board on telnet's own port 23 (stepping down to 2323 where
that needs privilege), serves it to a browser on 8080, and dials in. You get
a login prompt: type `NEW` the first time.

```bash
mb start --open        # anyone on your network can call, and a new caller
                       # can read, post, download and upload straight away
mb start --no-call     # start it and leave it running
```

`--open` says what it means before it does it: telnet is plaintext, so
everything typed and everything generated crosses the network in the clear.
Applying a patch stays the sysop's key either way.

**On a phone.** `mb start` prints a browser address. Open it and the whole
board is there — tap a menu line to choose it, and the button bar plus your
own keyboard for the rest. The page is a relay, not a second implementation:
it carries the same bytes the telnet socket carries, and a tap is sent as
the same mouse report a desktop terminal sends, which the board resolves
through the hotspot table every screen already builds.

**With a mouse.** Any terminal with mouse reporting — most of them — lets you
click the menu entries directly. Same mechanism.

**From a USB drive.** `mb usb /media/usb` puts the whole thing on a stick:
model, board, file area, and Python's own cache, with nothing written to the
computer you plug it into. See `START HERE.txt` on the drive, which is also
honest about the one thing it cannot do — open by itself on insert, which
Windows disabled for removable media in 2011 and no file on a drive can turn
back on.

## The bulletin board

`mb bbs` answers telnet on port 23 with MotherBrain as a 1980s BBS. The main
menu is the console's, unchanged; around it is the board.

```bash
mb bbs                    # loopback, port 23 (needs root, see below)
mb bbs --port 2323        # no privilege needed
sh scripts/bbs.sh 2323    # the same, and it explains itself if it cannot

telnet 127.0.0.1 2323     # then call it
```

Port 23 is privileged on every Unix and needs an elevated prompt on Windows.
Three ways up, best first: use `--port 2323`; give your Python the capability
(`sudo setcap 'cap_net_bind_service=+ep' "$(readlink -f "$(which python3)")"`);
or run the board as root. `scripts/bbs.sh` and `scripts/bbs.ps1` print
whichever of those applies to the machine you are on.

| key | what it is |
| --- | --- |
| `1`–`5` | the five things MotherBrain does. The console's menu, in order |
| `C` | chat, with every answer labelled computed / known / from state / generated |
| `T` | teleconference: rooms across nodes, `/join /who /me /ask` |
| `D` | five doors: HAMURABI, GUESS, THE MAZE, THE ORACLE, TURING |
| `F` | the file area, over real XMODEM — or base64 for a plain telnet |
| `M` `O` | message base and the one-liner wall |
| `A` | the gallery: a picture in ANSI, and what the perception tower makes of it |
| `S` `W` `L` `P` | system info, who is online, last callers, page the sysop |
| `!` | settings — including a baud rate, if you want 2400 back |

It is graphical the way a board was: sixteen colours and the IBM PC's block
glyphs. A period client that announces itself (SyncTERM, NetRunner, mTelnet)
gets code page 437; anything else gets UTF-8. Window size and terminal type
come from the protocol, so the screens are drawn to the width you actually
have.

**TURING** is the door worth playing. It answers your question twice — once
from what MotherBrain can actually establish about itself, once by generating
— and asks which is which. The generated one reads better every time. That is
the whole problem with a model this size presented as an assistant, and
playing it is faster than being told.

**What a caller cannot do** is anything that touches the machine the board
runs on. Running programs, reading files and shell commands are refused
outright — the same set `mb serve` refuses, for the same reason. Applying a
patch (option 4) trains the model and is the sysop's key alone. Telnet is
plaintext and always was, so the board binds loopback unless `--password` is
given, and going wider goes through the same gate `mb serve` uses.

Measured: 120 callers logged in in 2.6 seconds and the board answered the next
request instantly. The sockets were never the problem — the model is, which is
what `mb infer` is about.

## Inference

`mb chat` is one prompt for a person to watch appear. `mb infer` is the other
job: many prompts through the model as fast as the arithmetic allows.

```bash
mb infer "def add(" "class Widget" --max-tokens 40
mb infer --file prompts.txt --batch-size 16 --json
printf 'def a(\ndef b(\n' | mb infer --repeat 10      # a benchmark
```

Prompts are left-padded to a common width and a mask keeps each row from
attending to the padding beside it. RoPE needs no adjustment for that padding
because it encodes relative position — shifting a whole row by the same amount
leaves every difference between its positions unchanged.

Measured on this 52.2M model, on a CPU, eight prompts of 32 tokens each:

```
one at a time :  256 tokens in 2.06s   (124.5 tokens/s)
batched       :  256 tokens in 0.41s   (617.8 tokens/s)   5.0x
```

The output is identical either way, and a test asserts that under greedy
decoding — an inference path that is quick and disagrees with the model it is
serving is not serving that model.

The board uses the same engine. Requests arriving close together are run
together, so several callers cost about what one costs. The window it waits
scales with how long the last batch took: two per cent of a generation to
halve the number of generations is a trade worth making, and on a fast device
it stays near zero by itself. What it does not yet do is admit a new request
into a batch already running — that is the next real gain, and it is not here.

## Natural language

A 52M base model trained on source code cannot answer a question. Sampled
freely it produces fluent English about nothing, which is the worst failure
available to a chat box: it looks exactly like an answer.

So it does not sample. `motherbrain/nlp.py` reads the sentence and composes a
reply out of something that is actually true, in this order:

| source | what it means |
| --- | --- |
| `COMPUTED` | arithmetic, done exactly. `what is 144 / 12` → `12` |
| `FROM ITS OWN STATE` | its version, size, senses — read off disk |
| `KNOWN` | something it was told, and what follows from it |
| `QUOTED` | sentences it has actually read, word for word |
| `NOT KNOWN` | and saying so is the answer |

The tagger is rule-based — the closed classes listed in full, then suffix
rules — because a statistical tagger trained on nothing is worse than a table
and a table can be read. The composer handles agreement, articles and number,
so what comes out is a sentence: `it is` / `they are` / `I am`, `a modem` /
`an hour` / `a user`.

Quoting is grounded in an inverted index over the corpus — 181,692 sentences,
built once in about eight seconds, queried in single-digit milliseconds. It
quotes rather than paraphrases, because paraphrasing is where a retrieval
system starts inventing, and it needs two content words in common before it
will offer a sentence at all: one word in common is a coincidence.

The last row is the important one. `what is a blorptrix` gets:

```
[NOT KNOWN] - and saying so is the answer.
  I do not know. Nothing I have been told settles blorptrix, and I will
  not make something up to fill the gap. Teach me with "blorptrix is ..."
  and I will keep it.
```

Nothing is appended to that. Following an admission with fluent prose takes
it back, and the prose is the part people remember. The one place the raw
model still speaks is THE ORACLE door, where showing what it does unaided is
the entire point.

All four faces — terminal, window, browser (`POST /ask`) and the board — go
through this one pipeline, so they cannot drift into disagreeing about what
is true.

## Programming languages

It reads 82 of them — from Python and C through Haskell, COBOL, Fortran,
Erlang and Solidity — and `mb languages` prints which ones it has actually
been given rather than which ones it could take:

```
MotherBrain reads 82 languages. It has been given 13 of them.

  Python             11,960 document(s)    178,252,882 chars  ████████████████
  C                   9,880 document(s)     54,775,446 chars  ██████
  ...
```

Teaching it more is a corpus problem, not a model problem:

```bash
mb feed --path /some/source/tree     # read it
mb patch                             # learn it
```

Reading is not learning. A document in the corpus changes nothing until a
patch is applied, and the two are separate steps because they are separate
things.

## What it knows about itself

`mb self`, or `S` on the board. It is not consciousness — nothing in
MotherBrain experiences anything, and no amount of code would change that.
It is the other thing the phrase means for software: a system that holds an
accurate model of itself and can answer from it.

**What it is made of.** Walked from the live module tree, not read off the
config — those have disagreed here before, when a patch added experts and a
config-derived count went on describing the model it was built from. Every
parameter is attributed:

```
  embedding        6,291,456   12.0%  ██
                16,384 tokens x 384, and the same matrix writes the output back out (tied)
  experts         28,311,552   54.2%  █████████████
                3 per mixture layer on 8 of 8 layers, 1 of them run per token
  perception       5,021,184    9.6%  ██
  total           52,222,872
```

**How it works.** It ships its own source and can open it. Asked how it does
arithmetic, it finds `motherbrain/logic.py` and reads out what that file says
about itself — which cannot go stale, and cannot be a plausible invention
about a codebase the model has never seen.

**Where it came from.** Every version, what each patch cost and what it
bought, from v0's 18.9M to v5's 52.2M.

**What it is bad at.** Measured, beside the chance rate, with a verdict that
follows from the number: `sight 22.7% (7x chance) — above chance, and wrong
most of the time`. That rule lives in one place so no screen can drift into
optimism.

**What it does not know.** Every question it could not answer is written
down, counted, and reported back. Ask it about a word that does not exist and
it says so; ask it later what it gets wrong and that question is in the list.
That is the part that makes this more than a status page — a system that
cannot tell you where it fell short has a brochure, not a model of itself.

None of it is generated. A test asserts the self-report never reaches for the
sampler, because a model of yourself assembled by a sampler is not a model of
yourself.

## Honest limits

* The committed model is 25.18M parameters (a 15.7M base plus one growth
  patch), trained on CPU for under one epoch.
  It writes plausible Python structure, not working programs, and it is not a
  chatbot - it will not answer general questions. Scale and corpus are the only
  cure, and both are yours to choose.
* Chat formatting uses `<user>`/`<assistant>` markers. A base model trained on
  raw text follows them loosely; feed it transcripts in that shape and it
  learns to.
* `/v1/completions` accepts `suffix` but conditions only on the prefix — real
  fill-in-the-middle needs FIM training, which is not implemented.

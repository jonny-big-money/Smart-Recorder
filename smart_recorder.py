1 import os, subprocess, sys
2 PACKAGES = ["numpy", "onnxruntime", "opencv-python", "soundfile",
  "sounddevice"]
3 subprocess.run([sys.executable, "-m", "pip", "install", "-q",
  "--disable-pip-version-check", *PACKAGES])
4 import collections, queue, threading, time, urllib.request, zipfile
5 import cv2, numpy as np, onnxruntime, soundfile
6 MODEL_URL = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/
  lesson-plan-assets/M6_model_silero_vad-3183.zip"
7 HERE = os.path.dirname(os.path.abspath(__file__))
8 MODEL = os.path.join(HERE, "models", "silero_vad", "silero_vad.onnx")
9 if not os.path.exists(MODEL):
10   zipfile.ZipFile(urllib.request.urlretrieve(MODEL_URL)[0]).extractall
    (os.path.join(HERE, "models"))
11 RATE, FRAME = 16000, 512
12 START, STOP, HOLD = 0.5, 0.35, 6
13 FILE = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else
  None
14 TEST = "--test" in sys.argv
15 options = onnxruntime.SessionOptions()
16 options.intra_op_num_threads = 1                       # the model is tiny:
  one core is plenty
17 vad = onnxruntime.InferenceSession(MODEL, options)
18 state = {"memory": np.zeros((2, 1, 128), np.float32), "before": np.zeros
  (64, np.float32), "speaking": False, "hold": 0,
19     "kept": [], "pieces": 0, "frames": 0, "chances": collections.deque
    ([0.0] * 150, maxlen=150), "saved": "", "running": True}
20 def sounds(path):                                     # the microphone, or a
  recording (--file): one frame at a time
21   if path:
22     audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
23     audio = np.interp(np.arange(0, len(audio), rate / RATE), np.arange
      (len(audio)), audio.mean(1)).astype(np.float32)
24     for i in range(0, len(audio) - FRAME + 1, FRAME):
25       yield audio[i:i + FRAME]
26       time.sleep(0 if TEST else FRAME / RATE)
27     return
28   import sounddevice
29   heard = queue.Queue()
30   with sounddevice.InputStream(samplerate=RATE, channels=1,
    blocksize=FRAME, callback=lambda data, *rest: heard.put(data[:, 0].copy
    ())):
31     while state["running"]:
32       yield heard.get()                               # the next 32 ms from
      the microphone (one arrives every 32 ms)
33 def speech_chance(frame):                             # the AI part: 32 ms
  of sound in, the chance that it is speech out
34   x = np.concatenate([state["before"], frame])[None]  # the model also
  sees the last 64 numbers of the frame before
35   state["before"] = frame[-64:]
36   chance, state["memory"] = vad.run(None, {"input": x, "state": state
    ["memory"], "sr": np.array(RATE, np.int64)})
37   return float(chance[0][0])
38 def decide(chance, was_speaking):                     # turns the chance
  into a yes or no for this frame
39   voice = chance > START or (was_speaking and chance > STOP)
40   state["hold"] = HOLD if voice else state["hold"] - 1
41   return state["hold"] > 0
42 def listen():                                         # runs in the
  background: keeps only the frames with speech
43   just_before = collections.deque(maxlen=HOLD)       # the last 0.2 s, so
  the first sound of a word is not cut off
44   try:
45     for frame in sounds(FILE):
46       was_speaking, chance = state["speaking"], speech_chance(frame)
47       state["speaking"] = decide(chance, was_speaking)
48       if state["speaking"]:
49         state["kept"] += ([] if was_speaking else list
          (just_before)) + [frame]
50   state["pieces"] += state["speaking"] and not was_speaking
51   just_before.append(frame)
52   state["chances"].append(chance)
53   state["frames"] += 1
54   if TEST and state["frames"] % 16 == 0:
55     print("%5.1f s  chance %.2f  %-9s  kept %4.1f s" % (state
      ["frames"] * FRAME / RATE, max(list(state["chances"]))
      [-16:],
56         "RECORDING" if state["speaking"] else "waiting", len
        (state["kept"]) * FRAME / RATE))
57   finally:
58     state["running"] = False
59 def report(write=False):                              # how much was heard,
  kept and removed; write=True also saves the file
60   if write and state["kept"]:
61     soundfile.write(os.path.join(HERE, "smart_recording.wav"), np.
      concatenate(state["kept"]), RATE)
62     state["saved"] = "Saved smart_recording.wav"
63 listened, kept = state["frames"] * FRAME / RATE, len(state["kept"]) *
  FRAME / RATE
64 return "Listened %.1f s   kept %.1f s in %d pieces   removed %.1f s of
  silence" % (listened, kept, state["pieces"], listened - kept)
65 if TEST:
66   listen()
67   print(report(write=True), state["saved"])
68   sys.exit()
69 worker = threading.Thread(target=listen, daemon=True)
70 worker.start()
71 FONT, WHITE = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
72 while state["running"]:
73   view = np.full((420, 760, 3), 30, np.uint8)
74   cv2.circle(view, (55, 100), 28, (40, 40, 220) if state["speaking"]
  else (90, 90, 90), -1)
75   cv2.putText(view, "Recording..." if state["speaking"] else "Waiting
  for a voice", (100, 112), FONT, 1.0, WHITE, 2)
76   for level, colour in ((START, (60, 60, 230)), (STOP, (0, 165, 255))):
    cv2.line(view, (20, 320 - int(160 * level)), (740, 320 - int(160 *
      level)), colour, 1)

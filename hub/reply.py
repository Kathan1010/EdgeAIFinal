"""
hub/reply.py -- the short reply for the owner: a small language model if one is running, else a template.

The language model runs OFFLINE on your laptop with Ollama (https://ollama.com):
    ollama pull qwen2.5:0.5b        (about 400 MB, once)
Ollama then serves it at http://localhost:11434. Nothing leaves the laptop.

Improve this file: the prompt, the model, what happens when the model is slow or says something odd.
"""
import os
import time

import requests

# Our choice: the template by default. It can only say what the board decided, so it cannot invent a
# name, a reason or a promise. Set HUB_LM=qwen2.5:0.5b to try the language model.
LM = os.environ.get("HUB_LM", "none")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")

TIMEOUT_S = float(os.environ.get("HUB_LM_TIMEOUT", "5"))   # past this, the template answers instead
BACKOFF_S = 60          # after the language model fails or times out, use the template for this long,
_lm_down_until = 0.0    # so one slow model cannot make every later reply wait

TEMPLATES = {
    "visitor": "Someone is at the door (visitor {visitors} today).",
    "ring": "Your visitor is asking you to come to the door.",
    "message": "Your visitor wants to leave a message.",
    "cancel": "The visitor cancelled; nothing to do.",
    "urgent": "URGENT: a visitor needs you at the door now.",
    # the board sometimes hears a tilt that was not there, so say how to undo it
    "dnd_on": "Do not disturb is ON: rings and messages are held, urgent still gets through. Not you? Tilt the doorbell again.",
    "dnd_off": "Do not disturb is OFF. Held while it was on: {held}.",
    "held_ring": "Held, do not disturb is on: a visitor asked you to come to the door.",
    "held_message": "Held, do not disturb is on: a visitor wants to leave a message.",
}

PROMPT = ("You are a smart doorbell talking to the owner of the house. Write ONE short, friendly sentence "
          "(at most 20 words) about this event. Event: {action} (detected from {cause}). "
          "Visitors today: {visitors}. Battery: {battery}. Do not invent anything else.")


def make_reply(action, cause, days_left, visitors, key=None, held=0):
    """Returns (reply, source, milliseconds). `key` picks the template (defaults to the action);
    `held` is how many rings and messages were held during this do not disturb."""
    if key == "held": key = f"held_{action}"
    battery = f"about {days_left:.0f} days left" if days_left is not None else "unknown"
    t0 = time.perf_counter()
    global _lm_down_until
    if LM.lower() != "none" and key not in ("dnd_on", "dnd_off", "held_ring", "held_message") and time.monotonic() >= _lm_down_until:
        try:
            r = requests.post(f"{OLLAMA}/api/generate", timeout=TIMEOUT_S, json=dict(
                model=LM, prompt=PROMPT.format(action=action, cause=cause, visitors=visitors, battery=battery),
                stream=False, options=dict(num_predict=40, temperature=0.3)))
            r.raise_for_status()
            text = r.json().get("response", "").strip().split("\n")[0]
            if text:
                return text, f"language model {LM}", round((time.perf_counter() - t0) * 1000, 1)
        except Exception:
            _lm_down_until = time.monotonic() + BACKOFF_S
    text = TEMPLATES.get(key or action, "Something happened at the door.").format(visitors=visitors, held=held)
    text += f" Battery: {battery}." + (" Please charge it soon." if days_left is not None and days_left < 14 else "")
    return text, "template", round((time.perf_counter() - t0) * 1000, 1)

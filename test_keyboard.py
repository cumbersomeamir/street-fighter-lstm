#!/usr/bin/env python3
"""Test keyboard input to verify it works"""

import time
import sys
from control.game_input import GameInputHandler

print("Testing keyboard input...")
print("Make sure the game or a text editor is focused!")
print("Waiting 3 seconds for you to focus the target window...")
time.sleep(3)

handler = GameInputHandler()

print("\nTesting 'j' key (punch)...")
for i in range(3):
    handler.send_action("punch", debug=True)
    time.sleep(0.5)

print("\nTesting 'k' key (kick)...")
for i in range(3):
    handler.send_action("kick", debug=True)
    time.sleep(0.5)

print(f"\n✓ Total inputs sent: {handler.input_count}")
print("Did you see the keys being typed? If not:")
print("1. Check macOS Accessibility permissions: System Settings > Privacy > Accessibility")
print("2. Make sure Python/Terminal has 'Control your computer' permission")
print("3. Try restarting after granting permissions")


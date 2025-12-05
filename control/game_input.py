"""
Game input layer for sending keyboard inputs to Street Fighter.
"""

import time
import sys
import subprocess
import config

# Try pynput first, fallback to osascript on macOS
try:
    from pynput.keyboard import Key, Controller as KeyboardController
    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False
    print("⚠ pynput not available, using osascript for key input")


class GameInputHandler:
    """Handles game input with cooldown to prevent spamming."""
    
    def __init__(self):
        """Initialize keyboard controller."""
        if PYNPUT_AVAILABLE:
            try:
                self.keyboard = KeyboardController()
                self.use_pynput = True
            except Exception as e:
                print(f"⚠ pynput initialization failed: {e}")
                print("⚠ Falling back to osascript method")
                self.use_pynput = False
        else:
            self.use_pynput = False
        
        self.last_input_time = {}
        self.cooldown_ms = config.INPUT_COOLDOWN_MS
        self.input_count = 0  # Track inputs sent for debugging
        
        if not self.use_pynput and sys.platform == 'darwin':
            print("ℹ Using osascript for keyboard input (requires game window to be focused)")
    
    def _send_key_pynput(self, key: str):
        """Send key using pynput."""
        try:
            self.keyboard.press(key)
            time.sleep(0.03)  # Hold key longer for game input
            self.keyboard.release(key)
            return True
        except Exception as e:
            print(f"⚠ pynput key send error: {e}")
            return False
    
    def _send_key_osascript(self, key: str):
        """Send key using osascript (macOS)."""
        try:
            # Convert special keys
            key_map = {
                'j': 'j',
                'k': 'k',
                ' ': 'space',
                'return': 'return',
                'enter': 'return'
            }
            
            key_code = key_map.get(key.lower(), key.lower())
            
            script = f'''
            tell application "System Events"
                key code (key code of character "{key_code}")
            end tell
            '''
            
            # Alternative simpler method
            subprocess.run(
                ['osascript', '-e', f'tell application "System Events" to keystroke "{key_code}"'],
                stderr=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                timeout=0.5
            )
            return True
        except Exception as e:
            return False
    
    def send_action(self, action: str, debug=False):
        """
        Send keyboard inputs for the given action.
        
        Args:
            action: Action name ('idle', 'punch', 'kick')
            debug: Print debug info
        """
        if action not in config.ACTION_TO_KEYS:
            return
        
        keys = config.ACTION_TO_KEYS[action]
        
        # Skip idle actions
        if not keys:
            return
        
        # Check cooldown
        current_time = time.time() * 1000  # Convert to milliseconds
        last_time = self.last_input_time.get(action, 0)
        
        if current_time - last_time < self.cooldown_ms:
            if debug:
                remaining = self.cooldown_ms - (current_time - last_time)
                print(f"⏱ Cooldown: {remaining:.0f}ms remaining for {action}")
            return
        
        # Send key presses
        success = False
        for key in keys:
            if self.use_pynput:
                success = self._send_key_pynput(key)
            else:
                success = self._send_key_osascript(key)
            
            if success:
                self.input_count += 1
                if debug:
                    print(f"✓ Sent key '{key}' for action '{action}' (total: {self.input_count})")
        
        # Update last input time
        self.last_input_time[action] = current_time
        return success
    
    def reset(self):
        """Reset input state."""
        self.last_input_time.clear()


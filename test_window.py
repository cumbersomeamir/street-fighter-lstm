#!/usr/bin/env python3
"""Simple test to verify OpenCV window can open on macOS"""

import cv2
import numpy as np
import time

print("Testing OpenCV window...")
print("You should see a test window with colored rectangles")

# Create test image
img = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.rectangle(img, (50, 50), (590, 430), (0, 255, 0), 3)
cv2.putText(img, "OPENCV WINDOW TEST", (100, 240), 
           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.putText(img, "If you see this, OpenCV works!", (80, 280), 
           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

# Create window
cv2.namedWindow("TEST WINDOW", cv2.WINDOW_NORMAL)
cv2.imshow("TEST WINDOW", img)
cv2.waitKey(1000)  # Wait 1 second

print("✓ Window created - did you see it?")
print("Press any key in the window to continue, or wait 5 seconds...")

start = time.time()
while time.time() - start < 5:
    key = cv2.waitKey(100) & 0xFF
    if key != 255:  # Any key pressed
        print(f"✓ Key pressed: {key}")
        break
    cv2.imshow("TEST WINDOW", img)

cv2.destroyAllWindows()
print("Test complete")


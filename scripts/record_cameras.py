import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
import tyro

from gello.cameras.realsense_camera import RealSenseCamera, get_device_ids


@dataclass
class Args:
    base_camera_id: Optional[str] = None
    wrist_camera_id: Optional[str] = None
    output_dir: str = "recordings"
    duration: int = 600  # 10 minutes in seconds

def main(args: Args):
    try:
        available_devices = get_device_ids()
    except Exception as e:
        print(f"Error getting device IDs: {e}")
        available_devices = []

    print(f"Available devices: {available_devices}")

    base_id = args.base_camera_id
    wrist_id = args.wrist_camera_id

    if base_id is None and wrist_id is None:
        if len(available_devices) >= 2:
            print("No camera IDs provided, using the first two found devices.")
            # We assume the user wants the first two if not specified
            base_id = available_devices[0]
            wrist_id = available_devices[1]
        elif len(available_devices) == 1:
            print("Only one device found. Treating it as base camera.")
            base_id = available_devices[0]
        else:
            print("No devices found.")
            return

    cameras: Dict[str, RealSenseCamera] = {}
    writers: Dict[str, cv2.VideoWriter] = {}

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Helper to initialize camera
    def init_camera(name: str, device_id: Optional[str]):
        if device_id:
            print(f"Initializing {name} camera: {device_id}")
            try:
                cam = RealSenseCamera(device_id=device_id)
                cameras[name] = cam

                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                filename = os.path.join(args.output_dir, f'{name}_{device_id}.mp4')
                # 640x480 is the default resolution in RealSenseCamera
                writers[name] = cv2.VideoWriter(filename, fourcc, 30.0, (640, 480))
                print(f"Recording {name} camera to {filename}")
            except Exception as e:
                print(f"Failed to initialize {name} camera ({device_id}): {e}")

    init_camera('base', base_id)
    init_camera('wrist', wrist_id)

    if not cameras:
        print("No cameras initialized. Exiting.")
        return

    start_time = time.time()
    print(f"Starting recording for {args.duration} seconds...")

    frame_count = 0
    try:
        while time.time() - start_time < args.duration:
            for name, cam in cameras.items():
                try:
                    # RealSenseCamera.read() returns (image, depth) in RGB
                    image, _ = cam.read()

                    # Convert RGB back to BGR for OpenCV VideoWriter
                    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    writers[name].write(image_bgr)
                except Exception as e:
                    print(f"Error reading/writing frame for {name}: {e}")

            frame_count += 1
            if frame_count % 300 == 0: # Print status roughly every 10 seconds (assuming 30fps)
                elapsed = time.time() - start_time
                print(f"Recorded {int(elapsed)} / {args.duration} seconds")

    except KeyboardInterrupt:
        print("Recording interrupted by user.")
    finally:
        for name, writer in writers.items():
            writer.release()
            print(f"Closed writer for {name}")
        print("Recording finished.")

if __name__ == "__main__":
    tyro.cli(main)

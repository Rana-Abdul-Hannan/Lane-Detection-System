# BSAI-23065
# Rana Abdul Hannan
# Assignment Number 4

import argparse
import os
import sys

from lane_detector import LaneDetector 

def main():

    parser = argparse.ArgumentParser(description="Lane Detection System for Self-Driving Cars")

    parser.add_argument(
        '--input_folder',
        type=str,
        required=True,
        help='lane-detection-Rana-Abdul-Hannan\\images'
    )
    parser.add_argument(
        '--output_folder',
        type=str,
        required=True,
        help='lane-detection-Rana-Abdul-Hannan\\results'
    )

    args = parser.parse_args()
    
    if not os.path.exists(args.output_folder):
        os.makedirs(args.output_folder)
        print(f"Created output folder: {args.output_folder}")

    print(f"\n--- Lane Detection Pipeline Started ---")
    
    detector = LaneDetector(args.input_folder, args.output_folder)
    detector.run_pipeline()
    
    print(f"--- Pipeline Finished ---\n")


if __name__ == '__main__':
    try:
        import numpy as np 
    except ImportError:
        print("Error: NumPy library is required for array operations. Please install it.")
        sys.exit(1)
        
    main()
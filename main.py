#!/usr/bin/env python3
"""
ANPR System Main Execution Script - No TensorFlow Version
========================================================

This script runs the complete ANPR pipeline on your images.
Uses OpenCV + scikit-learn approach.

Usage: python main.py

Author: Your Name
Date: 2025
"""

import os
import sys
import cv2
import json
import argparse
from pathlib import Path
import numpy as np

# Import our ANPR system
from anpr_system import ANPRSystem

def create_directory_structure():
    """Create necessary directories if they don't exist"""
    directories = [
        'data/test_images',
        'data/characters',
        'models/saved_models',
        'models/pretrained',
        'results/predictions',
        'results/visualizations',
        'results/processed_images',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def setup_character_folders():
    """Create folders for character training data"""
    characters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    
    for char in characters:
        char_dir = f"data/characters/{char}"
        Path(char_dir).mkdir(parents=True, exist_ok=True)
    
    print("✓ Created character training folders (A-Z, 0-9)")

def process_single_image(anpr_system, image_path, output_dir):
    """Process a single image"""
    print(f"\n{'='*50}")
    print(f"Processing: {os.path.basename(image_path)}")
    print(f"{'='*50}")
    
    try:
        # Process the image
        results = anpr_system.process_image_complete(image_path)
        
        if results:
            print(f"\n🎉 SUCCESS! Found {len(results)} plate(s):")
            for i, result in enumerate(results):
                status = "✅ VALID" if result.get('is_valid_format', False) else "⚠️  CHECK"
                print(f"  Plate {i+1}: '{result['plate_text']}' (confidence: {result['confidence']:.2f}) {status}")
                print(f"           Characters: {result['num_characters']}, Coordinates: {result['coordinates']}")
            
            # Visualize results
            result_image = anpr_system.visualize_results(image_path, results)
            
            # Save processed image
            output_path = os.path.join(output_dir, f"processed_{os.path.basename(image_path)}")
            cv2.imwrite(output_path, result_image)
            print(f"\n💾 Saved result image: {output_path}")
            
            return results
        else:
            print("\n❌ No plates detected in this image")
            print("💡 Try with:")
            print("   - Higher resolution image")
            print("   - Better lighting")
            print("   - Clearer plate view")
            return []
            
    except Exception as e:
        print(f"\n❌ ERROR processing {image_path}:")
        print(f"   {str(e)}")
        import traceback
        traceback.print_exc()
        return []

def process_batch_images(input_folder, output_folder):
    """Process all images in a folder"""
    print(f"\n🔄 BATCH PROCESSING")
    print(f"{'='*50}")
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    
    # Initialize ANPR system
    anpr_system = ANPRSystem()
    
    # Supported image extensions
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # Find all images
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(input_folder).glob(f"*{ext}"))
        image_files.extend(Path(input_folder).glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"❌ No image files found in {input_folder}")
        print(f"💡 Supported formats: {', '.join(image_extensions)}")
        return
    
    print(f"📊 Found {len(image_files)} images to process")
    
    # Process each image
    all_results = []
    successful_detections = 0
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_path.name}")
        results = process_single_image(anpr_system, str(image_path), output_folder)
        
        if results:
            successful_detections += len(results)
            all_results.extend(results)
    
    # Save all results to JSON
    results_file = os.path.join("results/predictions", "batch_results.json")
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"🎊 BATCH PROCESSING COMPLETE!")
    print(f"{'='*60}")
    print(f"📊 Images processed: {len(image_files)}")
    print(f"📊 Total plates detected: {len(all_results)}")
    print(f"📊 Success rate: {successful_detections}/{len(image_files)} images had detections")
    print(f"📄 Detailed results saved: {results_file}")
    print(f"🖼️  Processed images saved: {output_folder}")

def demo_mode():
    """Run demo with sample processing"""
    print(f"\n🚀 ANPR SYSTEM DEMO MODE")
    print(f"{'='*50}")
    print("Looking for images in your folders...")
    
    # Initialize system
    anpr_system = ANPRSystem()
    
    # Check for existing images
    test_folders = [
        ("data/test_images", "Test images"),
        ("data/Indian_Number_Plates", "Indian number plates"),
        ("data/number_plate_images_ocr", "OCR images"),
        ("annotations/Annotations", "Annotated images")
    ]
    
    images_found = False
    
    for folder, description in test_folders:
        if os.path.exists(folder):
            # Look for image files
            image_files = []
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                image_files.extend(list(Path(folder).glob(f"*{ext}")))
                image_files.extend(list(Path(folder).glob(f"*{ext.upper()}")))
            
            if image_files:
                print(f"✅ Found {len(image_files)} images in: {folder} ({description})")
                
                # Process first few images as demo
                demo_images = image_files[:2]  # First 2 images
                
                for img_path in demo_images:
                    results = process_single_image(anpr_system, str(img_path), "results/processed_images")
                
                images_found = True
                break
    
    if not images_found:
        print("❌ No images found in any test folders!")
        print("\n💡 To use the demo:")
        print("1. Add vehicle images to one of these folders:")
        for folder, description in test_folders:
            print(f"   - {folder} (for {description})")
        print("2. Run: python main.py --mode demo")
        print("\n📝 Supported formats: .jpg, .jpeg, .png, .bmp")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="ANPR System - Number Plate Recognition (OpenCV + scikit-learn)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode demo                    # Run demo with existing images
  python main.py --setup                       # Setup directory structure only
  python main.py --mode single --input car.jpg # Process single image
  python main.py --mode batch --input data/    # Process folder of images
        """)
    
    parser.add_argument("--mode", choices=["demo", "batch", "single"], default="demo",
                       help="Processing mode (default: demo)")
    parser.add_argument("--input", type=str, help="Input image or folder path")
    parser.add_argument("--output", type=str, default="results/processed_images", 
                       help="Output folder (default: results/processed_images)")
    parser.add_argument("--setup", action="store_true", help="Setup directory structure only")
    
    args = parser.parse_args()
    
    print("🚗 ANPR SYSTEM - OpenCV + scikit-learn")
    print("🚀 Fast, Simple, Effective Number Plate Recognition")
    print("=" * 60)
    
    # Setup directory structure
    create_directory_structure()
    setup_character_folders()
    
    if args.setup:
        print("\n✅ Directory structure created successfully!")
        print("\n📝 Next steps:")
        print("1. Add your vehicle images to 'data/test_images/' folder")
        print("2. Make sure OpenCV is installed: pip install opencv-python")
        print("3. Run the system: python main.py --mode demo")
        print("\n💡 The system uses traditional computer vision + machine learning")
        print("   No deep learning frameworks required!")
        return
    
    # Create output directory
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    # Run based on mode
    if args.mode == "demo":
        demo_mode()
        
    elif args.mode == "batch":
        if not args.input:
            print("❌ Please specify input folder with --input")
            print("Example: python main.py --mode batch --input data/test_images/")
            return
        if not os.path.exists(args.input):
            print(f"❌ Input folder not found: {args.input}")
            return
        process_batch_images(args.input, args.output)
        
    elif args.mode == "single":
        if not args.input:
            print("❌ Please specify input image with --input")
            print("Example: python main.py --mode single --input car.jpg")
            return
        if not os.path.exists(args.input):
            print(f"❌ Image not found: {args.input}")
            return
            
        anpr_system = ANPRSystem()
        process_single_image(anpr_system, args.input, args.output)
    
    print("\n✅ ANPR System execution completed!")
    print(f"📁 Check results in: {args.output}")

if __name__ == "__main__":
    main()
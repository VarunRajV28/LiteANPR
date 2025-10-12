import cv2
import numpy as np
import easyocr
import imutils
import argparse
import os
from pathlib import Path
import time


def visualize_image(img, title="Image", save_path=None):
    """Display or save image"""
    if save_path:
        cv2.imwrite(save_path, img)
    else:
        try:
            cv2.imshow(title, img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def detect_plate(image_path, output_dir="output", show_steps=False, verbose=True):
    """
    Detect and read license plate from image
    
    Args:
        image_path: Path to input image
        output_dir: Directory to save output images
        show_steps: Whether to show intermediate processing steps
        verbose: Print detailed processing steps
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    if verbose:
        print(f"[INFO] Processing: {image_path}")
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    if verbose:
        print(f"[INFO] Image size: {img.shape[1]}x{img.shape[0]}")
    
    # Step 1: Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if show_steps:
        visualize_image(gray, "Grayscale", os.path.join(output_dir, "1_grayscale.jpg"))
    
    # Step 2: Apply bilateral filter
    bfilter = cv2.bilateralFilter(gray, 11, 17, 17)
    if show_steps:
        visualize_image(bfilter, "Bilateral Filter", os.path.join(output_dir, "2_bilateral.jpg"))
    
    # Step 3: Edge detection
    edged = cv2.Canny(bfilter, 30, 200)
    if show_steps:
        visualize_image(edged, "Edge Detection", os.path.join(output_dir, "3_edges.jpg"))
    
    # Step 4: Find contours
    keypoints = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(keypoints)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    
    # Step 5: Find rectangular contour (license plate)
    location = None
    for i, contour in enumerate(contours):
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4:
            location = approx
            break
    
    if location is None:
        # Try with relaxed parameters
        for i, contour in enumerate(contours):
            approx = cv2.approxPolyDP(contour, 15, True)
            if len(approx) == 4:
                location = approx
                break
    
    if location is None:
        raise Exception("Could not detect license plate in the image!")
    
    # Step 6: Create mask and extract plate region
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [location], 0, 255, -1)
    new_image = cv2.bitwise_and(img, img, mask=mask)
    
    if show_steps:
        visualize_image(new_image, "Masked Image", os.path.join(output_dir, "4_masked.jpg"))
    
    # Step 7: Crop the license plate region
    (x, y) = np.where(mask == 255)
    (x1, y1) = (np.min(x), np.min(y))
    (x2, y2) = (np.max(x), np.max(y))
    
    cropped_image = gray[x1:x2+1, y1:y2+1]
    
    # Resize if image is too small (helps OCR)
    min_width = 200
    if cropped_image.shape[1] < min_width:
        scale_factor = min_width / cropped_image.shape[1]
        new_width = int(cropped_image.shape[1] * scale_factor)
        new_height = int(cropped_image.shape[0] * scale_factor)
        cropped_image = cv2.resize(cropped_image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    # Apply preprocessing for better OCR
    cropped_image = cv2.equalizeHist(cropped_image)
    _, cropped_image = cv2.threshold(cropped_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    if show_steps:
        visualize_image(cropped_image, "Cropped Plate", os.path.join(output_dir, "5_cropped.jpg"))
    
    # Step 8: OCR - Read text from the cropped image
    if verbose:
        print("[INFO] Running OCR...")
    
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    result = reader.readtext(cropped_image)
    
    if not result:
        return None
    
    # Extract text and confidence
    text = result[0][1]
    confidence = result[0][2]
    
    # Step 9: Draw results on original image
    output_img = img.copy()
    
    # Draw rectangle around plate
    cv2.drawContours(output_img, [location], -1, (0, 255, 0), 3)
    
    # Put text above the plate
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_position = (location[0][0][0], location[0][0][1] - 10)
    
    # Add background rectangle for text
    text_size = cv2.getTextSize(text, font, 1, 2)[0]
    cv2.rectangle(output_img, 
                  (text_position[0] - 5, text_position[1] - text_size[1] - 5),
                  (text_position[0] + text_size[0] + 5, text_position[1] + 5),
                  (0, 0, 0), -1)
    
    # Put text
    cv2.putText(output_img, text, text_position, font, 1, (0, 255, 0), 2, cv2.LINE_AA)
    
    # Save final result
    output_path = os.path.join(output_dir, "final_result.jpg")
    cv2.imwrite(output_path, output_img)
    
    return {
        'text': text,
        'confidence': confidence,
        'location': location.reshape(-1, 2).tolist(),
        'output_path': output_path
    }


def find_all_images(directory):
    """Find all image files in a directory"""
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    images = []
    
    directory = Path(directory)
    if directory.exists():
        for ext in image_extensions:
            images.extend(directory.glob(f'*{ext}'))
            images.extend(directory.glob(f'*{ext.upper()}'))
    
    return sorted(images)


def process_batch(input_dir, output_base_dir="results/debug", show_steps=False):
    """Process all images in a directory"""
    
    images = find_all_images(input_dir)
    
    if not images:
        print(f"[ERROR] No images found in {input_dir}")
        return []
    
    print(f"\n{'='*70}")
    print(f"Found {len(images)} image(s) to process")
    print(f"{'='*70}\n")
    
    results = []
    successful = 0
    failed = 0
    
    start_time = time.time()
    
    for idx, image_path in enumerate(images, 1):
        print(f"\n[{idx}/{len(images)}] Processing: {image_path.name}")
        print("-" * 70)
        
        # Create output directory for this image
        image_name = image_path.stem
        output_dir = os.path.join(output_base_dir, image_name)
        
        try:
            result = detect_plate(str(image_path), output_dir, show_steps, verbose=False)
            
            if result:
                successful += 1
                
                # CLEAR PLATE NUMBER OUTPUT
                print(f"\n┌{'─'*68}┐")
                print(f"│ 🚗 LICENSE PLATE DETECTED: {result['text']:<43} │")
                print(f"│ ✓  Confidence: {result['confidence']:.1%}{' '*50} │")
                print(f"└{'─'*68}┘\n")
                
                results.append({
                    'image': image_path.name,
                    'status': 'SUCCESS',
                    'plate_number': result['text'],
                    'confidence': result['confidence'],
                    'output_dir': output_dir
                })
            else:
                failed += 1
                print("[FAILED] ✗ No text detected\n")
                results.append({
                    'image': image_path.name,
                    'status': 'FAILED',
                    'reason': 'No text detected',
                    'output_dir': output_dir
                })
                
        except Exception as e:
            failed += 1
            print(f"[ERROR] ✗ {str(e)}\n")
            results.append({
                'image': image_path.name,
                'status': 'ERROR',
                'reason': str(e),
                'output_dir': output_dir
            })
    
    # Summary
    elapsed_time = time.time() - start_time
    
    print(f"\n{'='*70}")
    print("BATCH PROCESSING SUMMARY")
    print(f"{'='*70}")
    print(f"Total images:     {len(images)}")
    print(f"✓ Successful:     {successful}")
    print(f"✗ Failed:         {failed}")
    print(f"⏱ Time elapsed:   {elapsed_time:.2f} seconds")
    print(f"⌀ Avg per image:  {elapsed_time/len(images):.2f} seconds")
    print(f"{'='*70}\n")
    
    # Results table
    print("DETECTED LICENSE PLATES:")
    print(f"{'='*70}")
    
    for result in results:
        if result['status'] == 'SUCCESS':
            plate = result['plate_number']
            conf = result['confidence']
            img = result['image']
            print(f"  {img:<35} → {plate:<20} ({conf:.0%})")
        else:
            reason = result.get('reason', 'Unknown')
            print(f"  {result['image']:<35} → FAILED: {reason}")
    
    print(f"{'='*70}\n")
    
    # Save summary to file
    summary_file = os.path.join(output_base_dir, "batch_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("BATCH PROCESSING SUMMARY\n")
        f.write("="*70 + "\n")
        f.write(f"Total images:     {len(images)}\n")
        f.write(f"Successful:       {successful}\n")
        f.write(f"Failed:           {failed}\n")
        f.write(f"Time elapsed:     {elapsed_time:.2f} seconds\n")
        f.write(f"Avg per image:    {elapsed_time/len(images):.2f} seconds\n")
        f.write("="*70 + "\n\n")
        f.write("DETECTED LICENSE PLATES:\n")
        f.write("="*70 + "\n")
        for result in results:
            if result['status'] == 'SUCCESS':
                f.write(f"{result['image']:<35} -> {result['plate_number']:<20} ({result['confidence']:.0%})\n")
            else:
                f.write(f"{result['image']:<35} -> FAILED: {result.get('reason', 'Unknown')}\n")
        f.write("="*70 + "\n")
    
    print(f"[INFO] Summary saved to: {summary_file}")
    print(f"[INFO] All results saved to: {output_base_dir}\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='License Plate Detection and Recognition')
    parser.add_argument('--input', type=str, help='Path to input directory containing images')
    parser.add_argument('--output', type=str, default='results/debug', help='Output base directory')
    parser.add_argument('--show-steps', action='store_true', help='Save intermediate processing steps')
    parser.add_argument('--single', type=str, help='Process a single image instead of batch')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("LICENSE PLATE DETECTION AND RECOGNITION SYSTEM")
    print("="*70)
    
    try:
        if args.single:
            # Process single image
            output_dir = os.path.join(args.output, Path(args.single).stem)
            result = detect_plate(args.single, output_dir, args.show_steps)
            
            if result:
                print("\n" + "╔" + "═"*68 + "╗")
                print(f"║ 🚗 LICENSE PLATE DETECTED: {result['text']:<42} ║")
                print(f"║ ✓  Confidence: {result['confidence']:.1%}{' '*49} ║")
                print(f"║ 📁 Output: {result['output_path']:<52} ║")
                print("╚" + "═"*68 + "╝\n")
            else:
                print("\n[ERROR] ✗ Failed to detect license plate text\n")
        else:
            # Process batch
            if not args.input:
                print("[ERROR] Please provide --input directory or --single image")
                return 1
            process_batch(args.input, args.output, args.show_steps)
    
    except Exception as e:
        print(f"\n[ERROR] {str(e)}\n")
        return 1
    
    return 0


if __name__ == '__main__':
    import sys
    
    # If no arguments provided, use default path
    if len(sys.argv) == 1:
        print("\n" + "="*70)
        print("LICENSE PLATE RECOGNITION - RUNNING WITH DEFAULT PATH")
        print("="*70 + "\n")
        
        # Default path
        default_input = r"C:\Users\dines\Projects\APNR\data\test_images"
        default_output = "results"
        
        if not os.path.exists(default_input):
            print(f"[ERROR] Default directory not found: {default_input}")
            print("\nUSAGE EXAMPLES:")
            print("-" * 70)
            print("# Process all images in a directory:")
            print("  python script.py --input data/test_images --output results")
            print("\n# Process with intermediate steps saved:")
            print("  python script.py --input data/test_images --show-steps")
            print("\n# Process a single image:")
            print("  python script.py --single path/to/image.jpg")
            print("-" * 70 + "\n")
            sys.exit(1)
        
        print(f"[INFO] Input directory: {default_input}")
        print(f"[INFO] Output directory: {default_output}")
        print(f"[INFO] Show steps: Yes\n")
        
        # Override sys.argv to simulate command line arguments
        sys.argv = ['script.py', '--input', default_input, '--output', default_output, '--show-steps']
        sys.exit(main())
    else:
        sys.exit(main())
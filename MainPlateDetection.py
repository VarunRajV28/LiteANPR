import cv2
import numpy as np
import easyocr
import imutils
import argparse
import os
from pathlib import Path
import time


def visualize_image(img, title="Image", save_path=None):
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
    
    os.makedirs(output_dir, exist_ok=True)
    
    if verbose:
        print(f"[INFO] Processing: {image_path}")
    
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    if verbose:
        print(f"[INFO] Image size: {img.shape[1]}x{img.shape[0]}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if show_steps:
        visualize_image(gray, "Grayscale", os.path.join(output_dir, "1_grayscale.jpg"))
    
    bfilter = cv2.bilateralFilter(gray, 11, 17, 17)
    if show_steps:
        visualize_image(bfilter, "Bilateral Filter", os.path.join(output_dir, "2_bilateral.jpg"))
    
    edged = cv2.Canny(bfilter, 30, 200)
    if show_steps:
        visualize_image(edged, "Edge Detection", os.path.join(output_dir, "3_edges.jpg"))
    
    keypoints = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(keypoints)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    
    location = None
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        
        if len(approx) == 4:
            (x, y, w, h) = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)
            if aspect_ratio > 2.5 and aspect_ratio < 5.0:
                location = approx
                break
    
    if location is None:
        raise Exception("Could not detect a license plate-like contour in the image!")
    
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [location], 0, 255, -1)
    
    if show_steps:
        masked_display = cv2.bitwise_and(img, img, mask=mask)
        visualize_image(masked_display, "Masked Image", os.path.join(output_dir, "4_masked.jpg"))
    
    (x, y) = np.where(mask == 255)
    (x1, y1) = (np.min(x), np.min(y))
    (x2, y2) = (np.max(x), np.max(y))
    
    cropped_image = gray[x1:x2+1, y1:y2+1]
    
    cropped_image = cv2.adaptiveThreshold(
        cropped_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    
    if show_steps:
        visualize_image(cropped_image, "Cropped & Preprocessed Plate", os.path.join(output_dir, "5_cropped_preprocessed.jpg"))
    
    if verbose:
        print("[INFO] Running OCR...")
    
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    
    result = reader.readtext(
        cropped_image, 
        allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-'
    )
    
    if not result:
        return None
    
    text = ""
    confidence_scores = []
    
    if result:
        text = ' '.join([res[1] for res in result]).upper()
        confidence_scores = [res[2] for res in result]
        
        text = ''.join(char for char in text if char in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-').replace(" ", "")

    if not text:
        return None
        
    avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
    
    output_img = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    rect = cv2.minAreaRect(location)
    box = cv2.boxPoints(rect)
    box = np.intp(box)
    x_coords = [p[0] for p in box]
    y_coords = [p[1] for p in box]
    text_x = min(x_coords)
    text_y = min(y_coords) - 15

    cv2.putText(output_img, text, (text_x, text_y), font, 1, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(output_img, text, (text_x, text_y), font, 1, (0, 255, 0), 2, cv2.LINE_AA)
    
    cv2.drawContours(output_img, [location], -1, (0, 255, 0), 3)
    
    output_path = os.path.join(output_dir, "final_result.jpg")
    cv2.imwrite(output_path, output_img)
    
    return {
        'text': text,
        'confidence': avg_confidence,
        'location': location.reshape(-1, 2).tolist(),
        'output_path': output_path
    }


def find_all_images(directory):
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    images = []
    
    directory = Path(directory)
    if directory.exists():
        for ext in image_extensions:
            images.extend(directory.glob(f'*{ext}'))
            images.extend(directory.glob(f'*{ext.upper()}'))
    
    return sorted(images)


def process_batch(input_dir, output_base_dir="results/debug", show_steps=False):
    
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
        
        image_name = image_path.stem
        output_dir = os.path.join(output_base_dir, image_name)
        
        try:
            result = detect_plate(str(image_path), output_dir, show_steps, verbose=False)
            
            if result and result['text']:
                successful += 1
                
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
    
    elapsed_time = time.time() - start_time
    total_images = len(images) if images else 1

    print(f"\n{'='*70}")
    print("BATCH PROCESSING SUMMARY")
    print(f"{'='*70}")
    print(f"Total images:   {total_images}")
    print(f"✓ Successful:   {successful}")
    print(f"✗ Failed:       {failed}")
    print(f"⏱ Time elapsed: {elapsed_time:.2f} seconds")
    print(f"⌀ Avg per image:  {elapsed_time/total_images:.2f} seconds")
    print(f"{'='*70}\n")
    
    print("DETECTED LICENSE PLATES:")
    print(f"{'='*70}")
    
    for res in results:
        if res['status'] == 'SUCCESS':
            print(f"  {res['image']:<35} → {res['plate_number']:<20} ({res['confidence']:.0%})")
        else:
            print(f"  {res['image']:<35} → FAILED: {res.get('reason', 'Unknown')}")
    
    print(f"{'='*70}\n")
    
    summary_file = os.path.join(output_base_dir, "batch_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\nBATCH PROCESSING SUMMARY\n" + "="*70 + "\n")
        f.write(f"Total images:   {total_images}\nSuccessful:     {successful}\nFailed:         {failed}\n")
        f.write(f"Time elapsed:   {elapsed_time:.2f} seconds\nAvg per image:  {elapsed_time/total_images:.2f} seconds\n")
        f.write("="*70 + "\n\nDETECTED LICENSE PLATES:\n" + "="*70 + "\n")
        for res in results:
            if res['status'] == 'SUCCESS':
                f.write(f"{res['image']:<35} -> {res['plate_number']:<20} ({res['confidence']:.0%})\n")
            else:
                f.write(f"{res['image']:<35} -> FAILED: {res.get('reason', 'Unknown')}\n")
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
        elif args.input:
            process_batch(args.input, args.output, args.show_steps)
        else:
            print("\n[ERROR] No input specified. Please provide an image or directory.")
            print("\nUSAGE EXAMPLES:")
            print("-" * 70)
            print("# Process a single image:")
            print("  python your_script_name.py --single path/to/image.jpg")
            print("\n# Process all images in a directory:")
            print("  python your_script_name.py --input path/to/images --output results")
            print("-" * 70 + "\n")
            return 1

    except Exception as e:
        print(f"\n[CRITICAL ERROR] {str(e)}\n")
        return 1
    
    return 0


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) == 1:
        print("\n" + "="*70)
        print("NO ARGUMENTS GIVEN - RUNNING WITH DEFAULT HARDCODED PATH")
        print("="*70 + "\n")
        
        default_input = r"C:\Users\varun\Documents\DIP\DIP_CASE_STUDY\ANPR\data\test_images"
        default_output = "results"
        
        if not os.path.exists(default_input):
            print(f"[ERROR] Default directory not found: {default_input}")
            print("\nPlease edit the script to point to your image directory or provide a path using command line arguments.")
            sys.exit(1)
        
        print(f"[INFO] Input directory: {default_input}")
        print(f"[INFO] Output directory: {default_output}")
        print(f"[INFO] Show steps: Yes\n")
        
        sys.argv = ['script.py', '--input', default_input, '--output', default_output, '--show-steps']
        sys.exit(main())
    else:

        sys.exit(main())
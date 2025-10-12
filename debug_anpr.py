import cv2
import numpy as np
import os

def robust_anpr(image_path):
    """Robust ANPR - Combines color, morphology, and contour checks"""
    
    print(f"🔍 Processing: {image_path}")
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print("❌ Could not load image")
        return
    
    # Crop lower half of the image (common plate region)
    img_h, img_w, _ = image.shape
    crop_y_offset = img_h // 2  # Store offset for later coordinate adjustment
    crop = image[crop_y_offset:img_h, :]
    
    # Convert to HSV for color filtering
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    
    # White/yellow plate thresholds (tune as needed)
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 60, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    
    lower_yellow = np.array([15, 100, 100])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    mask = cv2.bitwise_or(mask_white, mask_yellow)
    
    # Morphology to connect edges (reduced kernel size for better precision)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    morph = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    morph = cv2.dilate(morph, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Found {len(contours)} contours")
    
    potential_plates = []
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1000:  # ignore tiny regions
            continue
        x, y, box_w, box_h = cv2.boundingRect(cnt)
        aspect_ratio = box_w / box_h
        rectangularity = area / (box_w * box_h)
        
        # Check if it matches plate characteristics
        if 2 <= aspect_ratio <= 7 and rectangularity > 0.6:
            # Adjust y coordinate back to original image coords
            adjusted_y = y + crop_y_offset
            potential_plates.append((x, adjusted_y, box_w, box_h))
            print(f"  ✓ Plate candidate: area={area:.0f}, AR={aspect_ratio:.2f}, rect={rectangularity:.2f}")
    
    # Draw detected plates
    result = image.copy()
    for i, (x, y, box_w, box_h) in enumerate(potential_plates):
        cv2.rectangle(result, (x, y), (x+box_w, y+box_h), (0, 255, 0), 2)
        cv2.putText(result, f"Plate {i+1}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Save results
    output_dir = "results/debug"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save main result
    cv2.imwrite(f"{output_dir}/robust_result.jpg", result)
    
    # Save intermediate debug images
    cv2.imwrite(f"{output_dir}/1_crop.jpg", crop)
    cv2.imwrite(f"{output_dir}/2_mask.jpg", mask)
    cv2.imwrite(f"{output_dir}/3_morph.jpg", morph)
    
    print(f"✅ Detection saved: {output_dir}/robust_result.jpg")
    print(f"📊 Debug images saved in {output_dir}/")
    
    if potential_plates:
        print(f"🎯 {len(potential_plates)} potential plate(s) detected")
    else:
        print("❌ No plates detected. Try tuning color thresholds or aspect ratio.")
    
    return potential_plates

if __name__ == "__main__":
    import sys
    image_path = sys.argv[1] if len(sys.argv) > 1 else "data/test_images/image.png"
    robust_anpr(image_path)